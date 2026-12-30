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
};

std::vector<Dist> in_minimum_weights(const Graph& graph);
std::vector<Dist> in_minimum_outgoing_weights(const Graph& graph);
InResult dijkstra_in_cpu(const Graph& graph, Vertex source, bool diagnostic = false,
                         bool use_out = false);
InResult dijkstra_in_cuda(const Graph& graph, Vertex source, Mode mode,
                          bool diagnostic = false, bool single_block = false,
                          bool use_out = false);
int run_in_experiment(int argc, char* argv[]);
} // namespace sssp
