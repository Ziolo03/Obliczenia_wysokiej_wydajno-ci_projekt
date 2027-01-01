#include "wspolne.h"

#include <utility>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace sssp
{
namespace
{
void require(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error("TEST: " + message);
    }
}

std::vector<Dist> independent_floyd(const Graph& g, Vertex source)
{
    std::vector<std::vector<Dist>> d(g.n, std::vector<Dist>(g.n, INF));
    for (Vertex u = 0; u < g.n; ++u)
    {
        d[u][u] = 0;
        for (Offset e = g.row[u]; e < g.row[u + 1]; ++e)
        {
            d[u][g.col[e]] = std::min(d[u][g.col[e]], static_cast<Dist>(g.weight[e]));
        }
    }
    for (Vertex k = 0; k < g.n; ++k)
    {
        for (Vertex u = 0; u < g.n; ++u)
        {
            for (Vertex v = 0; v < g.n; ++v)
            {
                if (d[u][k] < INF && d[k][v] < INF)
                {
                    d[u][v] = std::min(d[u][v], d[u][k] + d[k][v]);
                }
            }
        }
    }
    return d[source];
}
} // namespace

void self_test(bool require_cuda)
{
    std::string reason;
    bool gpu = cuda_available(reason);
    if (require_cuda && !gpu)
    {
        throw std::runtime_error("CUDA tests required: " + reason);
    }
    std::vector<Graph> cases;
    cases.push_back(make_graph(1, {}, "singleton"));
    cases.push_back(make_graph(6,
                               {{0, 1, 7}, {0, 1, 2}, {1, 2, 4}, {0, 2, 6}, {2, 2, 1}, {3, 4, 1}},
                               "disconnected-parallel-selfloop-ties"));
    cases.push_back(make_graph(
        5, {{0, 1, 4}, {1, 2, 4}, {0, 2, 15}, {2, 3, 1}, {0, 3, 30}, {3, 4, 4}, {1, 4, 25}},
        "delta-reinsertion-and-boundary"));
    cases.push_back(make_graph(4, {{0, 1, 4000000000U}, {1, 2, 4000000000U}, {2, 3, 4000000000U}},
                               "64-bit-distance"));
    std::mt19937 rng(173);
    for (unsigned seed = 0; seed < 8; ++seed)
    {
        std::vector<Edge> edges;
        Vertex n = 8 + seed;
        for (Vertex u = 0; u < n; ++u)
        {
            for (Vertex v = 0; v < n; ++v)
            {
                if (u != v && rng() % 5 == 0)
                {
                    edges.push_back({u, v, static_cast<Weight>(1 + rng() % 37)});
                }
            }
        }
        cases.push_back(make_graph(n, edges, "random-test-" + std::to_string(seed)));
    }
    // Wiele krawedzi do jednego celu: test blokad CPU i atomicMin na GPU.
    std::vector<Edge> competing_edges;
    for (unsigned index = 0; index < 10000; ++index)
    {
        competing_edges.push_back({0, 1, 1 + index % 997});
    }
    competing_edges.push_back({1, 2, 7});
    cases.push_back(make_graph(3, competing_edges, "competing-parallel-edges"));
    size_t checks = 0;
    const Algorithm algorithms[] = {Algorithm::Dijkstra, Algorithm::DijkstraInOut,
                                    Algorithm::BellmanFord, Algorithm::Delta};
    for (const auto& graph : cases)
        for (Vertex source : std::vector<Vertex>{0, graph.n-1})
        {
            const auto expected = independent_floyd(graph, source);
            const auto heap = dijkstra_cpu_heap(graph, source, Options{});
            verify(expected, heap.distances, graph.name);
            verify(expected, dijkstra_cpu_scan(graph, source, Options{}).distances, graph.name);
            checks += 2;
            for (Algorithm algorithm : algorithms)
            {
                Options options;
                const auto cpu = run_cpu(graph, source, algorithm, options);
                verify(expected, cpu.distances, graph.name+"/"+algorithm_name(algorithm)+"/cpu");
                ++checks;
                if (gpu)
                    for (Mode mode : {Mode::Hybrid, Mode::Gpu})
                        for (Launch launch : {Launch{32,0}, Launch{128,2}, Launch{256,0}})
                        {
                            options.launch = launch;
                            const auto result = run_cuda(graph, source, algorithm, mode, options);
                            verify(expected, result.distances,
                                graph.name+"/"+algorithm_name(algorithm)+"/"+mode_name(mode));
                            if (algorithm == Algorithm::Dijkstra)
                                require(result.rounds == heap.rounds, "classic settled vertex count");
                            if (algorithm == Algorithm::DijkstraInOut)
                                require(result.rounds == cpu.rounds, "IN/OUT phase count in all modes");
                            ++checks;
                        }
            }
            for (Dist delta : {1ULL,4ULL,7ULL,10000000000ULL})
            {
                Options options;
                options.delta = delta;
                verify(expected, run_cpu(graph, source, Algorithm::Delta, options).distances, "delta CPU");
                ++checks;
                if (gpu)
                    for (Mode mode : {Mode::Hybrid,Mode::Gpu})
                    {
                        verify(expected, run_cuda(graph, source, Algorithm::Delta, mode, options).distances, "delta CUDA");
                        ++checks;
                    }
            }
            if (gpu)
                for (double share : {0.1,0.5,0.9})
                {
                    Options options;
                    options.cpu_share = share;
                    verify(expected, run_cuda(graph, source, Algorithm::BellmanFord, Mode::Hybrid, options).distances, "BF share");
                    ++checks;
                }
        }
    if (gpu)
    {
        for (Vertex n : {1100U,15000U})
        {
            const auto graph = random_graph(n,12,77+n);
            const auto expected = dijkstra_cpu_heap(graph,0,Options{}).distances;
            Options options;
            options.launch = {128,1};
            for (Algorithm algorithm : algorithms)
            {
                verify(expected,run_cuda(graph,0,algorithm,Mode::Gpu,options).distances,"multiblock/grid-stride");
                ++checks;
            }
        }
        const auto graph = make_graph(5,{{0,1,9},{0,1,2},{1,2,3},{2,3,4},{3,4,1},{0,4,25}},"counters");
        Options options;
        options.stats = true;
        const auto expected = dijkstra_cpu_heap(graph,0,options);
        for (Algorithm algorithm : {Algorithm::Dijkstra, Algorithm::DijkstraInOut})
            for (Mode mode : {Mode::Cpu,Mode::Hybrid,Mode::Gpu})
            {
                const auto result = mode == Mode::Cpu ? run_cpu(graph,0,algorithm,options)
                    : run_cuda(graph,0,algorithm,mode,options);
                verify(expected.distances,result.distances,"counters");
                require(result.relaxations==expected.relaxations,"relaxed outgoing edge count");
                ++checks;
            }
    }
    require(tsplib_distance({0, 0}, {3, 4}, "EUC_2D") == 5, "EUC_2D");
    require(tsplib_distance({0, 0}, {1, 1}, "CEIL_2D") == 2, "CEIL_2D");
    require(tsplib_distance({0, 0}, {3, 4}, "ATT") == 2, "ATT");
    require(tsplib_distance({38.24, 20.42}, {39.57, 26.15}, "GEO") == 509,
            "GEO reference pair from ulysses16");
    bool rejected = false;
    try
    {
        make_graph(2, {{0, 1, 0}});
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    require(rejected, "reject zero weight");
    auto tmp = std::filesystem::temp_directory_path() /
               ("sssp-tests-" + std::to_string(Clock::now().time_since_epoch().count()) + ".tsp");

    struct Remove
    {
        std::filesystem::path p;

        ~Remove()
        {
            std::error_code e;
            std::filesystem::remove(p, e);
        }
    } cleanup{tmp};

    {
        std::ofstream f(tmp);
        f << "NAME: fixture\nTYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: "
             "EUC_2D\nNODE_COORD_SECTION\n3 3 4\n1 0 0\n4 6 8\n2 0 4\nEOF\n";
    }
    auto complete = load_graph(tmp.string(), "complete", 1),
         sparse = load_graph(tmp.string(), "knn", 1);
    require(complete.m() == 12, "TSPLIB complete arc count");
    require(sparse.m() <= complete.m(), "sparse graph bound");
    auto reached = run_cpu(sparse, 0, Algorithm::Dijkstra, Options{}).distances;
    require(std::find(reached.begin(), reached.end(), INF) == reached.end(),
            "kNN+MST connectivity");
    {
        std::ofstream f(tmp);
        f << "NAME: bad\nTYPE: TSP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: GEO\nNODE_COORD_SECTION\n1 0 "
             "0\n1 1 1\nEOF\n";
    }
    rejected = false;
    try
    {
        load_graph(tmp.string(), "complete", 1);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    require(rejected, "reject duplicate TSPLIB IDs");
    std::cout << "PASS: " << checks
              << " distance-vector comparisons against independent Floyd-Warshall/heap, plus "
                 "metric/parser/validation tests.\n";
    if (!gpu)
    {
        std::cout << "SKIP CUDA tests: " << reason << '\n';
    }
    else
    {
        std::cout << "CUDA tests executed on " << cuda_identity() << '\n';
    }
}
} // namespace sssp
