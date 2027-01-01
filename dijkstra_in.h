#pragma once
#include "wspolne.h"

namespace sssp
{
// Osobny eksperyment: Dijkstra fazowa ze statycznym kryterium IN.
// Zwykla tabela pieciu algorytmow pozostaje bez zmian.
struct InResult
{
    Result timing;
    std::vector<Vertex> groups;
    double preprocessing_ms = 0;
    double validation_ms = 0;
    bool dense_used = false;
    // Obejmuje sprawdzenie ukladu i symetrii oraz zbudowanie polowy macierzy.
    double packing_ms = 0;
    bool packed_used = false;
};

std::vector<Dist> in_minimum_weights(const Graph& graph);
std::vector<Dist> in_minimum_outgoing_weights(const Graph& graph);
bool has_complete_ordered_csr(const Graph& graph);
bool pack_symmetric_complete_weights(const Graph& graph, std::vector<Weight>& packed);
InResult dijkstra_in_cpu(const Graph& graph, Vertex source, bool diagnostic = false,
                         bool use_out = false);
InResult dijkstra_in_cuda(const Graph& graph, Vertex source, Mode mode,
                          bool diagnostic = false, bool single_block = false,
                          bool use_out = false, bool dense_requested = false,
                          bool packed_requested = false);
int run_in_experiment(int argc, char* argv[]);
} // namespace sssp
