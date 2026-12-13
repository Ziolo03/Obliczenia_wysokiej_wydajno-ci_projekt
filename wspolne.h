#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace sssp
{
// Podstawowe typy liczbowe. GPU wymaga unsigned long long dla atomicMin.
using Dist = unsigned long long;
using Vertex = std::uint32_t;
using Weight = std::uint32_t;
using Offset = unsigned long long;
constexpr Dist INF = std::numeric_limits<Dist>::max() / 4;

struct Edge
{
    Vertex u, v;
    Weight w;
};

struct Point
{
    double x = 0, y = 0;
};

struct Graph
{
    Vertex n = 0;
    std::string name, provenance;
    // CSR krawedzi wychodzacych: przedzial [row[v], row[v+1]) w col/weight.
    std::vector<Offset> row;
    std::vector<Vertex> col;
    std::vector<Weight> weight;
    // CSR krawedzi wchodzacych, potrzebny w wariancie pull Bellmana-Forda.
    std::vector<Offset> inrow;
    std::vector<Vertex> incol;
    std::vector<Weight> inweight;
    std::vector<Point> points;

    Offset m() const
    {
        return static_cast<Offset>(col.size());
    }
};
enum class Algorithm
{
    DijkstraMin,
    DijkstraRelax,
    BellmanFord,
    Delta
};
enum class Mode
{
    Cpu,
    Hybrid,
    Gpu,
    Tuned
};

struct Launch
{
    int block = 256;
    int grid_mult = 0;
}; // 0: fixed, hardware-independent grid limit

struct Options
{
    Dist delta = 64;
    double cpu_share = 0.2;
    int cpu_threads = 4;
    Launch launch;
    bool stats = false;
};

struct Result
{
    std::vector<Dist> distances;
    double setup_ms = 0, solve_ms = 0, readback_ms = 0, total_ms = 0;
    // An event interval includes device idle periods and CPU/GPU coordination, not just kernels.
    double device_timeline_ms = 0;
    Dist rounds = 0, relaxations = 0, buckets = 0;
    int cpu_threads_used = 1;
};

using Clock = std::chrono::steady_clock;

inline double elapsed(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline Dist add_distance(Dist d, Weight w)
{
    return d >= INF || d > INF - w ? INF : d + w;
}

Graph make_graph(Vertex n, const std::vector<Edge>& edges, const std::string& name = "graph");
Graph load_graph(const std::string& file, const std::string& topology, unsigned k);
Graph random_graph(Vertex n, unsigned degree, std::uint64_t seed);
Dist tsplib_distance(const Point& a, const Point& b, const std::string& type);
Result run_cpu(const Graph&, Vertex, Algorithm, const Options&, bool heap = false);
Result dijkstra_cpu_scan(const Graph&, Vertex, const Options&);
Result dijkstra_cpu_heap(const Graph&, Vertex, const Options&);
Result dijkstra_cpu_parallel_min(const Graph&, Vertex, const Options&);
Result dijkstra_cpu_parallel_relax(const Graph&, Vertex, const Options&);
Result bellman_ford_cpu(const Graph&, Vertex, const Options&);
Result delta_stepping_cpu(const Graph&, Vertex, const Options&);
Result run_cuda(const Graph&, Vertex, Algorithm, Mode, const Options&);
bool cuda_available(std::string& reason);
void cuda_profile(bool start);
std::string cuda_identity();
int cuda_effective_grid(Vertex n, const Launch&);
void verify(const std::vector<Dist>& expected, const std::vector<Dist>& actual,
            const std::string& label);
void self_test(bool require_cuda);
std::string algorithm_name(Algorithm);
std::string mode_name(Mode);
bool is_dijkstra(Algorithm algorithm);

// Obsluga pomiarow konsolowych; implementacja w pomiary.cpp.
Launch tune_configuration(Algorithm algorithm, const Options& options, std::ostream& tuning_csv);
void print_benchmark(const Graph& graph, Vertex source, Algorithm algorithm, Mode mode,
                     const Options& options, unsigned repetitions,
                     const std::vector<Dist>& reference, std::ostream& summary_csv,
                     std::ostream& raw_csv);
} // namespace sssp
