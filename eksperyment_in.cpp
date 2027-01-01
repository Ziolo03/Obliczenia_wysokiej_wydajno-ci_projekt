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
    if (variant == "cpu")
        return dijkstra_inout_cpu(graph, source, diagnostic);
    const bool staged = variant == "gpu-staged" || variant == "csr-gpu-staged" || variant == "packed-gpu-staged";
    const bool persistent = variant == "gpu-persistent" || variant == "csr-gpu-persistent" || variant == "packed-gpu-persistent";
    const bool gpu = staged || persistent || variant == "gpu" || variant == "csr-gpu" || variant == "packed-gpu";
    if (!gpu && variant != "cpu+gpu" && variant != "csr-hybrid" && variant != "packed-hybrid")
        throw std::runtime_error("Unknown IN/OUT variant: " + variant);
    const InOutStorage storage = variant.rfind("csr-", 0) == 0 ? InOutStorage::Csr
                               : variant.rfind("packed-", 0) == 0 ? InOutStorage::Packed
                               : InOutStorage::Automatic;
    const InOutExecution execution = staged ? InOutExecution::Staged
                                   : persistent ? InOutExecution::Persistent
                                   : InOutExecution::Automatic;
    return dijkstra_inout_cuda(graph, source, gpu ? Mode::Gpu : Mode::Hybrid,
                              Options{}, diagnostic, storage, execution);
}

int test()
{
    std::string reason;
    if (!cuda_available(reason))
        throw std::runtime_error("IN/OUT CUDA tests required: "+reason);
    const Dist maximum_weight = std::numeric_limits<Weight>::max();
    const auto limits=make_graph(3,{{0,1,static_cast<Weight>(maximum_weight)}},"limits");
    if (in_minimum_weights(limits)!=std::vector<Dist>{INF,maximum_weight,INF} ||
        in_minimum_outgoing_weights(limits)!=std::vector<Dist>{maximum_weight,INF,INF})
        throw std::runtime_error("Incorrect empty range or maximum edge weight.");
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
    size_t comparisons=0;
    for (const auto& graph : graphs)
        for (Vertex source : std::vector<Vertex>{0,graph.n-1})
        {
            std::vector<std::vector<Dist>> matrix(graph.n,std::vector<Dist>(graph.n,INF));
            for (Vertex u=0;u<graph.n;++u)
            {
                matrix[u][u]=0;
                for (Offset edge=graph.row[u];edge<graph.row[u+1];++edge)
                    matrix[u][graph.col[edge]]=std::min(matrix[u][graph.col[edge]],static_cast<Dist>(graph.weight[edge]));
            }
            for (Vertex k=0;k<graph.n;++k)
                for (Vertex u=0;u<graph.n;++u)
                    for (Vertex v=0;v<graph.n;++v)
                        if (matrix[u][k]<INF && matrix[k][v]<INF)
                            matrix[u][v]=std::min(matrix[u][v],matrix[u][k]+matrix[k][v]);
            verify(matrix[source],dijkstra_cpu_heap(graph,source,Options{}).distances,"heap/Floyd");
            ++comparisons;
            const auto cpu=dijkstra_inout_cpu(graph,source,true);
            const size_t reachable=std::count_if(matrix[source].begin(),matrix[source].end(),
                [](Dist value){return value<INF;});
            const bool ordered=has_complete_ordered_csr(graph);
            bool symmetric=ordered;
            for (Vertex u=0;u<graph.n;++u)
                for (Vertex v=u+1;v<graph.n;++v)
                    if (ordered && graph.weight[graph.row[u]+v-1]!=graph.weight[graph.row[v]+u])
                        symmetric=false;
            std::vector<Weight> packed;
            if (pack_symmetric_complete_weights(graph,packed)!=symmetric)
                throw std::runtime_error("Incorrect symmetric backend validation.");
            if (symmetric)
            {
                size_t index=0;
                for (Vertex u=0;u<graph.n;++u)
                    for (Vertex v=u+1;v<graph.n;++v)
                        if (packed.at(index++)!=graph.weight[graph.row[u]+v-1])
                            throw std::runtime_error("Incorrect packed weight.");
                if (index!=packed.size())
                    throw std::runtime_error("Incorrect packed count.");
            }
            for (const std::string variant : {"cpu","cpu+gpu","gpu","csr-hybrid","csr-gpu","packed-hybrid","packed-gpu",
                "gpu-staged","csr-gpu-staged","packed-gpu-staged",
                "gpu-persistent","csr-gpu-persistent","packed-gpu-persistent"})
            {
                const auto result=run(graph,source,variant,true);
                verify(matrix[source],result.timing.distances,graph.name+"/"+variant);
                if (result.groups!=cpu.groups || result.groups.size()!=result.timing.rounds ||
                    std::accumulate(result.groups.begin(),result.groups.end(),size_t{0})!=reachable)
                    throw std::runtime_error("IN/OUT phase groups differ: "+variant);
                if (variant!="cpu")
                {
                    const bool pack=variant.rfind("packed-",0)==0;
                    const bool csr=variant.rfind("csr-",0)==0;
                    if (result.packed_used!=(pack && symmetric) ||
                        result.dense_used!=(pack ? symmetric : (!csr && ordered)))
                        throw std::runtime_error("Incorrect selected representation: "+variant);
                }
                const bool staged = variant.find("staged") != std::string::npos;
                const bool gpu = variant == "gpu" || variant.find("gpu-") != std::string::npos ||
                                 variant == "csr-gpu" || variant == "packed-gpu";
                if (result.persistent_used != (gpu && !staged))
                    throw std::runtime_error("Unexpected persistent/staged execution: " + variant);
                ++comparisons;
                verify(matrix[source],run(graph,source,variant,false).timing.distances,variant);
                ++comparisons;
            }
            if (graph.name=="in-only-and-out-only" && source==0 && cpu.groups!=std::vector<Vertex>{1,3,1})
                throw std::runtime_error("Expected IN-only and OUT-only union.");
        }
    // Wieksza siatka: sprawdzenie ograniczenia do rezydentnych blokow i grid-stride.
    const auto large = random_graph(50000, 4, 12517);
    Options large_options;
    large_options.launch.block = 1024;
    const auto expected = dijkstra_cpu_heap(large, 0, Options{});
    const auto cpu_groups = dijkstra_inout_cpu(large, 0, true);
    const auto cooperative = dijkstra_inout_cuda(large, 0, Mode::Gpu, large_options, true,
        InOutStorage::Csr, InOutExecution::Persistent);
    verify(expected.distances, cooperative.timing.distances, "resident-grid-cap");
    if (!cooperative.persistent_used || cooperative.groups != cpu_groups.groups ||
        cooperative.grid_blocks < 1 ||
        cooperative.grid_blocks > cuda_effective_grid(large.n, large_options.launch))
        throw std::runtime_error("Cooperative grid cap or phase groups differ.");
    ++comparisons;
    std::cout << "COOPERATIVE_GRID_CHECK requested_grid=" << cuda_effective_grid(large.n, large_options.launch)
              << " actual_grid=" << cooperative.grid_blocks << " correct=true\n";
    bool rejected = false;
    try
    {
        dijkstra_inout_cuda(graphs.front(), 0, Mode::Hybrid, Options{}, false,
            InOutStorage::Automatic, InOutExecution::Persistent);
    }
    catch (const std::exception&) { rejected = true; }
    if (!rejected)
        throw std::runtime_error("Persistent execution in hybrid mode was not rejected.");
    std::cout << "INOUT_TEST_PASS comparisons=" << comparisons << " CUDA=true graphs=" << graphs.size() << '\n';
    return 0;
}
} // namespace

int run_in_experiment(int argc,char* argv[])
{
    if (argc<3 || argc>5)
        throw std::runtime_error("Usage: program.exe eksperyment-inout <test|cpu|cpu+gpu|gpu|csr-hybrid|csr-gpu|packed-hybrid|packed-gpu|gpu-staged|gpu-persistent> [graph.tsp [diag|profil]]");
    const std::string variant=argv[2];
    if (variant=="test")
        return test();
    const bool diagnostic=argc==5 && std::string(argv[4])=="diag";
    const bool profile=argc==5 && std::string(argv[4])=="profil";
    if (argc==5 && !diagnostic && !profile)
        throw std::runtime_error("Expected diag or profil.");
    const auto graph=load_graph(argc>=4 ? argv[3] : "gr666.tsp","complete",8);
    const auto reference=dijkstra_cpu_heap(graph,0,Options{});
    verify(reference.distances,run(graph,0,variant,diagnostic).timing.distances,"warmup");
    if (profile) cuda_profile(true);
    const auto measured=run(graph,0,variant,diagnostic);
    if (profile) cuda_profile(false);
    verify(reference.distances,measured.timing.distances,"measured");
    std::cout << std::setprecision(10) << "RESULT variant=" << variant << " n=" << graph.n
        << " arcs=" << graph.m() << " total_ms=" << measured.timing.total_ms
        << " solve_ms=" << measured.timing.solve_ms << " preprocessing_ms=" << measured.preprocessing_ms
        << " phases=" << measured.timing.rounds << " correct=true dense_used=" << measured.dense_used
        << " validation_ms=" << measured.validation_ms << " packed_used=" << measured.packed_used
        << " packing_ms=" << measured.packing_ms
        << " persistent_used=" << measured.persistent_used
        << " grid=" << measured.grid_blocks << '\n';
    if (diagnostic)
    {
        std::ofstream output("grupy_"+variant+".csv");
        output << "phase,group_size,cumulative\n";
        Vertex cumulative=0;
        for (size_t phase=0;phase<measured.groups.size();++phase)
        {
            cumulative+=measured.groups[phase];
            output << phase+1 << ',' << measured.groups[phase] << ',' << cumulative << '\n';
        }
        if (!output) throw std::runtime_error("Cannot write phase CSV.");
    }
    return 0;
}
} // namespace sssp
