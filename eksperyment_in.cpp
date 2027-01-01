#include "dijkstra_in.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace sssp
{
namespace
{
InResult run(const Graph& graph, Vertex source, const std::string& variant, bool diagnostic)
{
    if (variant == "in-cpu")
        return dijkstra_in_cpu(graph, source, diagnostic);
    if (variant == "inout-cpu")
        return dijkstra_in_cpu(graph, source, diagnostic, true);
    if (variant == "in-hybrid")
        return dijkstra_in_cuda(graph, source, Mode::Hybrid, diagnostic);
    if (variant == "inout-hybrid")
        return dijkstra_in_cuda(graph, source, Mode::Hybrid, diagnostic, false, true);
    if (variant == "in-dense-hybrid" || variant == "inout-dense-hybrid")
    {
        const bool use_out = variant == "inout-dense-hybrid";
        return dijkstra_in_cuda(graph, source, Mode::Hybrid, diagnostic, false, use_out, true);
    }
    if (variant == "in-packed-hybrid" || variant == "inout-packed-hybrid")
    {
        const bool use_out = variant == "inout-packed-hybrid";
        return dijkstra_in_cuda(graph, source, Mode::Hybrid, diagnostic, false, use_out, false, true);
    }
    if (variant == "in-gpu")
        return dijkstra_in_cuda(graph, source, Mode::Gpu, diagnostic);
    if (variant == "in-gpu-1block")
        return dijkstra_in_cuda(graph, source, Mode::Gpu, diagnostic, true);
    InResult result;
    const Options options;
    if (variant == "heap-cpu")
        result.timing = run_cpu(graph, source, Algorithm::DijkstraRelax, options, true);
    else if (variant == "relax-cpu")
        result.timing = run_cpu(graph, source, Algorithm::DijkstraRelax, options);
    else if (variant == "relax-hybrid")
        result.timing = run_cuda(graph, source, Algorithm::DijkstraRelax, Mode::Hybrid, options);
    else if (variant == "relax-gpu")
        result.timing = run_cuda(graph, source, Algorithm::DijkstraRelax, Mode::Gpu, options);
    else if (variant == "both-gpu")
        result.timing = run_cuda(graph, source, Algorithm::DijkstraBoth, Mode::Gpu, options);
    else
        throw std::runtime_error("Unknown IN experiment variant: " + variant);
    return result;
}

int test()
{
    std::string reason;
    if (!cuda_available(reason))
        throw std::runtime_error("IN CUDA tests required: " + reason);
    // Najwieksza legalna waga nie moze zostac pomylona z brakiem krawedzi.
    const Dist maximum_weight = std::numeric_limits<Weight>::max();
    const Graph limits = make_graph(3, {{0,1,static_cast<Weight>(maximum_weight)}}, "minima-limits");
    if (in_minimum_weights(limits) != std::vector<Dist>{INF,maximum_weight,INF} ||
        in_minimum_outgoing_weights(limits) != std::vector<Dist>{maximum_weight,INF,INF})
        throw std::runtime_error("Incorrect empty-range or UINT32_MAX edge minimum.");
    std::vector<Graph> graphs;
    graphs.push_back(make_graph(1, {}, "singleton"));
    graphs.push_back(make_graph(5, {}, "isolated"));
    graphs.push_back(make_graph(6, {{0,1,7},{0,1,2},{1,2,4},{0,2,6},{2,2,1},{3,4,1}}, "parallel-ties-disconnected"));
    graphs.push_back(make_graph(4, {{0,1,4000000000U},{1,2,4000000000U},{2,3,4000000000U}}, "distance-64bit"));
    graphs.push_back(make_graph(6, {{0,1,100},{0,2,105},{0,3,109},{1,2,10},{2,3,10},{3,4,2}}, "safe-IN-group"));
    // W fazie 2 wezel 2 spelnia tylko OUT, a wezel 5 tylko IN.
    graphs.push_back(make_graph(6, {{0,1,10},{0,2,12},{0,5,30},{1,3,10},{2,3,20},{4,2,1}},
                               "in-only-and-out-only"));
    std::vector<Edge> chain;
    for (Vertex v = 0; v < 39; ++v)
        chain.push_back({v, v+1, 1});
    graphs.push_back(make_graph(40, chain, "one-vertex-per-phase"));
    std::mt19937 random(51973);
    for (unsigned index = 0; index < 60; ++index)
    {
        const Vertex n = 2 + index % 20;
        std::vector<Edge> edges;
        for (Vertex u = 0; u < n; ++u)
            for (Vertex v = 0; v < n; ++v)
                if (random() % (index % 2 ? 2 : 5) == 0)
                {
                    edges.push_back({u,v,1+random()%103});
                    if (random()%9==0)
                        edges.push_back({u,v,1+random()%103});
                }
        graphs.push_back(make_graph(n, edges, "random-IN-"+std::to_string(index)));
    }
    std::mt19937 dense_random(81457);
    for (Vertex n : {2U,3U,8U,17U})
    {
        std::vector<Edge> edges;
        for (Vertex u = 0; u < n; ++u)
            for (Vertex v = 0; v < n; ++v)
                if (u != v)
                    edges.push_back({u,v,1+dense_random()%100000});
        graphs.push_back(make_graph(n, edges, "complete-test-"+std::to_string(n)));
    }
    graphs.push_back(make_graph(2, {{0,1,std::numeric_limits<Weight>::max()},{1,0,17}},
                               "complete-max-weight"));
    std::vector<Edge> unordered;
    for (Vertex u = 0; u < 5; ++u)
        for (int v = 4; v >= 0; --v)
            if (u != static_cast<Vertex>(v))
                unordered.push_back({u,static_cast<Vertex>(v),1+dense_random()%103});
    graphs.push_back(make_graph(5, unordered, "unordered-complete"));
    graphs.push_back(make_graph(3, {{0,1,7},{0,1,3},{1,0,9},{1,2,2},{2,0,8},{2,1,4}},
                               "duplicate-instead-of-full"));
    std::mt19937 symmetric_random(150623);
    for (Vertex n : {2U,3U,4U,8U,17U,33U,65U})
    {
        std::vector<Edge> edges;
        for (Vertex u = 0; u < n; ++u)
            for (Vertex v = u + 1; v < n; ++v)
            {
                const Weight weight = 1 + symmetric_random() % 100003;
                edges.push_back({u,v,weight});
                edges.push_back({v,u,weight});
            }
        graphs.push_back(make_graph(n, edges, "symmetric-complete-"+std::to_string(n)));
    }
    const Weight largest = std::numeric_limits<Weight>::max();
    graphs.push_back(make_graph(3, {{0,1,largest},{0,2,largest},{1,0,largest},
                                   {1,2,largest},{2,0,largest},{2,1,largest}},
                               "symmetric-complete-max-weight"));
    graphs.push_back(make_graph(3, {{0,2,8},{0,1,3},{1,2,4},{1,0,3},{2,1,4},{2,0,8}},
                               "unordered-symmetric-complete"));
    // Roznica dopiero w ostatniej parze: trzeba sprawdzic cala macierz.
    graphs.push_back(make_graph(3, {{0,1,3},{0,2,8},{1,0,3},{1,2,4},{2,0,8},{2,1,5}},
                               "last-pair-asymmetric"));
    size_t comparisons = 0;
    for (const auto& graph : graphs)
        for (Vertex source : std::vector<Vertex>{0, graph.n-1})
        {
            // Niezalezny Floyd-Warshall z dodatnimi wagami i suma Dist.
            std::vector<std::vector<Dist>> matrix(graph.n, std::vector<Dist>(graph.n, INF));
            for (Vertex u = 0; u < graph.n; ++u)
            {
                matrix[u][u] = 0;
                for (Offset edge = graph.row[u]; edge < graph.row[u+1]; ++edge)
                    matrix[u][graph.col[edge]] = std::min(matrix[u][graph.col[edge]], static_cast<Dist>(graph.weight[edge]));
            }
            for (Vertex k = 0; k < graph.n; ++k)
                for (Vertex u = 0; u < graph.n; ++u)
                    for (Vertex v = 0; v < graph.n; ++v)
                        if (matrix[u][k] < INF && matrix[k][v] < INF)
                            matrix[u][v] = std::min(matrix[u][v], matrix[u][k]+matrix[k][v]);
            const auto reference = dijkstra_cpu_heap(graph, source, Options{});
            verify(matrix[source], reference.distances, "IN heap reference");
            ++comparisons;
            const auto cpu = dijkstra_in_cpu(graph, source, true);
            for (const std::string variant : {"in-cpu", "in-hybrid", "in-gpu", "in-gpu-1block"})
            {
                auto result = run(graph, source, variant, true);
                verify(matrix[source], result.timing.distances, graph.name+"/"+variant);
                if (result.groups != cpu.groups || result.groups.size() != result.timing.rounds)
                    throw std::runtime_error("IN phase groups differ: " + variant);
                const size_t reachable = std::count_if(matrix[source].begin(), matrix[source].end(),
                                                       [](Dist distance) { return distance < INF; });
                if (std::accumulate(result.groups.begin(), result.groups.end(), size_t{0}) != reachable)
                    throw std::runtime_error("IN settled count differs from reachability.");
                ++comparisons;
                // Sprawdzamy takze sciezke bez diagnostycznego zapisu grup.
                verify(matrix[source], run(graph, source, variant, false).timing.distances, variant);
                ++comparisons;
            }
            const auto inout_cpu = dijkstra_in_cpu(graph, source, true, true);
            // Niezaleznie sprawdzamy oczekiwany wybor zapisu trojkatnego i kazda wage.
            bool expected_packed = has_complete_ordered_csr(graph);
            std::vector<std::vector<Weight>> edge_weights(graph.n, std::vector<Weight>(graph.n, 0));
            for (Vertex u = 0; u < graph.n; ++u)
                for (Offset edge = graph.row[u]; edge < graph.row[u+1]; ++edge)
                    edge_weights[u][graph.col[edge]] = graph.weight[edge];
            for (Vertex u = 0; u < graph.n; ++u)
                for (Vertex v = u + 1; v < graph.n; ++v)
                    expected_packed = expected_packed && edge_weights[u][v] == edge_weights[v][u];
            std::vector<Weight> packed_weights{123};
            if (pack_symmetric_complete_weights(graph, packed_weights) != expected_packed)
                throw std::runtime_error("Packed symmetry/layout validation differs.");
            if (expected_packed)
            {
                size_t index = 0;
                for (Vertex u = 0; u < graph.n; ++u)
                    for (Vertex v = u + 1; v < graph.n; ++v)
                        if (packed_weights.at(index++) != edge_weights[u][v])
                            throw std::runtime_error("Incorrect packed edge order or value.");
                if (packed_weights.size() != index)
                    throw std::runtime_error("Incorrect packed weight count.");
            }
            else if (!packed_weights.empty())
                throw std::runtime_error("Rejected graph left partial packed data.");
            for (const std::string variant : {"in-packed-hybrid", "inout-packed-hybrid"})
            {
                const auto& groups = variant == "inout-packed-hybrid" ? inout_cpu.groups : cpu.groups;
                const auto result = run(graph, source, variant, true);
                verify(matrix[source], result.timing.distances, graph.name+"/"+variant);
                if (result.packed_used != expected_packed || result.dense_used != expected_packed ||
                    result.groups != groups || result.groups.size() != result.timing.rounds)
                    throw std::runtime_error("Packed backend or phase groups differ: " + variant);
                ++comparisons;
                verify(matrix[source], run(graph, source, variant, false).timing.distances, variant);
                ++comparisons;
            }
            for (const std::string variant : {"in-dense-hybrid", "inout-dense-hybrid"})
            {
                const bool use_out = variant == "inout-dense-hybrid";
                const auto& groups = use_out ? inout_cpu.groups : cpu.groups;
                const bool expected_dense = has_complete_ordered_csr(graph);
                if (graph.name.rfind("complete-", 0) == 0 && !expected_dense)
                    throw std::runtime_error("Complete ordered graph was not recognized.");
                if ((graph.name == "unordered-complete" || graph.name == "duplicate-instead-of-full") && expected_dense)
                    throw std::runtime_error("Invalid complete layout was accepted.");
                auto result = run(graph, source, variant, true);
                verify(matrix[source], result.timing.distances, graph.name+"/"+variant);
                if (result.dense_used != expected_dense || result.groups != groups ||
                    result.groups.size() != result.timing.rounds)
                    throw std::runtime_error("Dense backend or groups differ: " + variant);
                ++comparisons;
                verify(matrix[source], run(graph, source, variant, false).timing.distances, variant);
                ++comparisons;
            }
            if (graph.name == "in-only-and-out-only" && source == 0 &&
                (cpu.groups != std::vector<Vertex>{1,2,2} ||
                 inout_cpu.groups != std::vector<Vertex>{1,3,1}))
                throw std::runtime_error("Expected union of IN-only and OUT-only vertices.");
            for (const std::string variant : {"inout-cpu", "inout-hybrid"})
            {
                auto result = run(graph, source, variant, true);
                verify(matrix[source], result.timing.distances, graph.name+"/"+variant);
                if (result.groups != inout_cpu.groups || result.groups.size() != result.timing.rounds)
                    throw std::runtime_error("IN OR OUT phase groups differ: " + variant);
                const size_t reachable = std::count_if(matrix[source].begin(), matrix[source].end(),
                                                       [](Dist distance) { return distance < INF; });
                if (std::accumulate(result.groups.begin(), result.groups.end(), size_t{0}) != reachable)
                    throw std::runtime_error("IN OR OUT settled count differs from reachability.");
                ++comparisons;
                verify(matrix[source], run(graph, source, variant, false).timing.distances, variant);
                ++comparisons;
            }
        }
    std::cout << "IN_TEST_PASS comparisons=" << comparisons << " CUDA=true\n";
    return 0;
}
} // namespace

int run_in_experiment(int argc, char* argv[])
{
    if (argc < 3 || argc > 5)
        throw std::runtime_error("Usage: program.exe eksperyment-in <analiza|test|variant> [graph.tsp [diag|profil]]");
    const std::string variant = argv[2];
    if (variant == "test")
        return test();
    Graph graph = load_graph(argc >= 4 ? argv[3] : "gr666.tsp", "complete", 8);
    const bool diagnostic = variant == "analiza" || (argc == 5 && std::string(argv[4]) == "diag");
    const bool profile = argc == 5 && std::string(argv[4]) == "profil";
    if (argc == 5 && !diagnostic && !profile)
        throw std::runtime_error("Expected diag or profil.");
    const auto reference = dijkstra_cpu_heap(graph, 0, Options{});
    const std::string chosen = variant == "analiza" ? "in-cpu" : variant;
    auto warmup = run(graph, 0, chosen, diagnostic);
    verify(reference.distances, warmup.timing.distances, "IN warmup");
    if (profile)
        cuda_profile(true);
    auto measured = run(graph, 0, chosen, diagnostic);
    if (profile)
        cuda_profile(false);
    verify(reference.distances, measured.timing.distances, "IN measured");
    std::cout << std::setprecision(10) << "RESULT variant=" << chosen << " n=" << graph.n
              << " arcs=" << graph.m() << " total_ms=" << measured.timing.total_ms
              << " solve_ms=" << measured.timing.solve_ms
              << " preprocessing_ms=" << measured.preprocessing_ms
              << " phases=" << measured.timing.rounds << " correct=true"
              << " dense_used=" << measured.dense_used
              << " validation_ms=" << measured.validation_ms
              << " packed_used=" << measured.packed_used
              << " packing_ms=" << measured.packing_ms << '\n';
    if (diagnostic)
    {
        std::ofstream output("grupy_"+chosen+".csv");
        output << "phase,group_size,cumulative\n";
        Vertex cumulative = 0;
        for (size_t phase = 0; phase < measured.groups.size(); ++phase)
        {
            cumulative += measured.groups[phase];
            output << phase+1 << ',' << measured.groups[phase] << ',' << cumulative << '\n';
        }
        if (!output)
            throw std::runtime_error("Cannot write phase CSV.");
    }
    return 0;
}
} // namespace sssp
