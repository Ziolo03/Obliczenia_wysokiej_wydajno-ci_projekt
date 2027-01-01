#pragma once
#include "wspolne.h"

namespace sssp
{
// Dijkstra fazowa z alternatywa dwoch statycznych kryteriow: IN lub OUT.
enum class InOutStorage { Automatic, Csr, Packed };
enum class InOutExecution { Automatic, Staged, Persistent };

struct InResult
{
    Result timing;
    std::vector<Vertex> groups;
    double preprocessing_ms = 0;
    double validation_ms = 0;
    bool dense_used = false;
    double packing_ms = 0;
    bool packed_used = false;
    bool persistent_used = false;
    int grid_blocks = 0;
};

std::vector<Dist> in_minimum_weights(const Graph& graph);
std::vector<Dist> in_minimum_outgoing_weights(const Graph& graph);
bool has_complete_ordered_csr(const Graph& graph);
bool pack_symmetric_complete_weights(const Graph& graph, std::vector<Weight>& packed);
InResult dijkstra_inout_cpu(const Graph& graph, Vertex source, bool diagnostic = false);
InResult dijkstra_inout_cuda(const Graph& graph, Vertex source, Mode mode,
                            const Options& options, bool diagnostic = false,
                            InOutStorage storage = InOutStorage::Automatic,
                            InOutExecution execution = InOutExecution::Automatic);
int run_in_experiment(int argc, char* argv[]);
} // namespace sssp
