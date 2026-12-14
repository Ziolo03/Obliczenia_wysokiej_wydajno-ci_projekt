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
    // Ta sama implementacja GPU jest sprawdzana z dwiema konfiguracjami.
    const std::vector<std::pair<Mode, Launch>> gpu_configurations = {
        {Mode::Hybrid, {256, 0}}, {Mode::Gpu, {256, 0}}, {Mode::Gpu, {128, 2}}};
    size_t checks = 0;
    for (auto& g : cases)
    {
        for (Vertex source : std::vector<Vertex>{0, g.n - 1})
        {
            auto expected = independent_floyd(g, source);
            Options opt;
            auto heap_reference = dijkstra_cpu_heap(g, source, opt);
            verify(expected, heap_reference.distances, g.name);
            verify(expected, dijkstra_cpu_scan(g, source, opt).distances, g.name);
            checks += 2;
            for (Algorithm algorithm : {Algorithm::DijkstraMin, Algorithm::DijkstraRelax,
                                        Algorithm::DijkstraBoth})
            {
                for (int threads : {1, 4})
                {
                    opt.cpu_threads = threads;
                    Result result = run_cpu(g, source, algorithm, opt);
                    verify(expected, result.distances, g.name);
                    require(result.cpu_threads_used == threads, "actual OpenMP team size");
                    ++checks;
                }
            }
            verify(expected, run_cpu(g, source, Algorithm::BellmanFord, opt).distances, g.name);
            ++checks;
            for (Dist delta : {1ULL, 4ULL, 7ULL, 64ULL, 10000000000ULL})
            {
                opt.delta = delta;
                verify(expected, run_cpu(g, source, Algorithm::Delta, opt).distances, g.name);
                ++checks;
            }
            if (gpu)
            {
                opt.delta = 4;
                for (double share : {0.1, 0.2, 0.5, 0.9})
                {
                    opt.cpu_share = share;
                    auto result = run_cuda(g, source, Algorithm::DijkstraBoth, Mode::Hybrid, opt);
                    verify(expected, result.distances, g.name + "/dijkstra-both-hybrid");
                    require(result.rounds == heap_reference.rounds, "hybrid processed vertices");
                    require(result.cpu_threads_used == opt.cpu_threads, "hybrid OpenMP team");
                    ++checks;
                }
                opt.cpu_share = 0.2;
                for (Launch launch : {Launch{32, 0}, Launch{128, 2},
                                      Launch{256, 0}, Launch{512, 4}})
                {
                    opt.launch = launch;
                    auto result = run_cuda(g, source, Algorithm::DijkstraBoth, Mode::Gpu, opt);
                    verify(expected, result.distances, g.name + "/dijkstra-both");
                    require(result.rounds == heap_reference.rounds,
                            "Dijkstra-both processed vertices, including disconnected graphs");
                    ++checks;
                }
                for (Algorithm algorithm : {Algorithm::DijkstraMin, Algorithm::DijkstraRelax})
                {
                    for (const auto& [mode, launch] : gpu_configurations)
                    {
                        opt.launch = launch;
                        auto result = run_cuda(g, source, algorithm, mode, opt);
                        verify(expected, result.distances,
                               g.name + "/" + algorithm_name(algorithm) + "/" + mode_name(mode));
                        require(result.rounds == heap_reference.rounds,
                                "Dijkstra processed vertices, including disconnected graphs");
                        ++checks;
                    }
                }
                for (const auto& [mode, launch] : gpu_configurations)
                {
                    opt.launch = launch;
                    verify(expected,
                           run_cuda(g, source, Algorithm::BellmanFord, mode, opt).distances,
                           g.name);
                    ++checks;
                    for (Dist delta : {1ULL, 4ULL, 7ULL, 64ULL, 10000000000ULL})
                    {
                        opt.delta = delta;
                        verify(expected, run_cuda(g, source, Algorithm::Delta, mode, opt).distances,
                               g.name);
                        ++checks;
                    }
                }
            }
        }
    }
    // Check genuine cross-block reductions, grid-stride traversal and all launch candidates.
    if (gpu)
    {
        auto g = random_graph(1100, 12, 77);
        Options opt;
        auto reference = run_cpu(g, 0, Algorithm::DijkstraMin, opt, true).distances;
        for (Launch cfg : std::vector<Launch>{{128, 2}, {256, 0}, {512, 4}})
        {
            opt.launch = cfg;
            for (auto alg : {Algorithm::DijkstraMin, Algorithm::DijkstraRelax, Algorithm::DijkstraBoth,
                             Algorithm::BellmanFord, Algorithm::Delta})
            {
                verify(reference, run_cuda(g, 0, alg, Mode::Gpu, opt).distances, "multi-block");
                ++checks;
            }
        }
        auto strided = random_graph(15000, 12, 17321);
        auto strided_reference = run_cpu(strided, 0, Algorithm::DijkstraMin, opt, true).distances;
        opt.launch = {128, 1};
        for (auto alg : {Algorithm::DijkstraMin, Algorithm::DijkstraBoth, Algorithm::BellmanFord, Algorithm::Delta})
        {
            verify(strided_reference, run_cuda(strided, 0, alg, Mode::Gpu, opt).distances,
                   "capped grid-stride traversal");
            ++checks;
        }
        auto tiny = make_graph(4, {{0, 1, 4}, {1, 2, 4}, {2, 3, 4}}, "stats");
        opt.delta = 4;
        opt.stats = true;
        for (auto alg : {Algorithm::DijkstraMin, Algorithm::DijkstraRelax, Algorithm::DijkstraBoth,
                         Algorithm::BellmanFord, Algorithm::Delta})
        {
            auto cpu = run_cpu(tiny, 0, alg, opt, alg == Algorithm::DijkstraBoth);
            auto device = run_cuda(tiny, 0, alg, Mode::Gpu, opt);
            require(cpu.relaxations == device.relaxations, "diagnostic relaxation count");
            ++checks;
        }
    }
    if (gpu)
    {
        auto duplicates = make_graph(5, {{0, 1, 9}, {0, 1, 2}, {1, 2, 3},
                                         {2, 3, 4}, {3, 4, 1}, {0, 4, 25}}, "both-stats");
        Options options;
        options.stats = true;
        auto reference = dijkstra_cpu_heap(duplicates, 0, options);
        for (Mode mode : {Mode::Cpu, Mode::Hybrid, Mode::Gpu})
        {
            auto result = mode == Mode::Cpu
                ? run_cpu(duplicates, 0, Algorithm::DijkstraBoth, options)
                : run_cuda(duplicates, 0, Algorithm::DijkstraBoth, mode, options);
            verify(reference.distances, result.distances, "both counters");
            require(result.relaxations == reference.relaxations, "both candidate count");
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
    auto reached = run_cpu(sparse, 0, Algorithm::DijkstraMin, Options{}, true).distances;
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
