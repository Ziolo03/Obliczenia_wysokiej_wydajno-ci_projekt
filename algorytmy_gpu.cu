#include "wspolne.h"
#include "dijkstra_in.h"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cmath>
#include <optional>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace sssp
{
namespace
{
void checked(cudaError_t code, const char* expression, int line)
{
    if (code != cudaSuccess)
    {
        throw std::runtime_error(std::string("CUDA line ") + std::to_string(line) + " (" +
                                 expression + "): " + cudaGetErrorString(code));
    }
}

#define CUDA(call) checked((call), #call, __LINE__)
#define LAUNCHED() CUDA(cudaGetLastError())

// Bufor w pamieci GPU. Konstruktor alokuje pamiec, destruktor ja zwalnia.
// upload/download jawnie oznaczaja przesylanie danych CPU <-> GPU.
template <class T> struct Buffer
{
    T* p = nullptr;
    size_t n;

    explicit Buffer(size_t size) : n(size)
    {
        CUDA(cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(1, n) * sizeof(T)));
    }

    ~Buffer()
    {
        if (p)
        {
            cudaFree(p);
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const T* src)
    {
        if (n)
        {
            CUDA(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void download(T* dst) const
    {
        if (n)
        {
            CUDA(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void zero()
    {
        if (n)
        {
            CUDA(cudaMemset(p, 0, n * sizeof(T)));
        }
    }
};

struct Event
{
    cudaEvent_t e{};

    Event()
    {
        CUDA(cudaEventCreate(&e));
    }

    ~Event()
    {
        cudaEventDestroy(e);
    }
};

// Jeden kierunek list sasiedztwa CSR skopiowany do pamieci karty.
struct DeviceCsr
{
    Buffer<Offset> row;
    Buffer<Vertex> col;
    Buffer<Weight> w;

    DeviceCsr(const std::vector<Offset>& offsets, const std::vector<Vertex>& vertices,
              const std::vector<Weight>& weights)
        : row(offsets.size()), col(vertices.size()), w(weights.size())
    {
        row.upload(offsets.data());
        col.upload(vertices.data());
        w.upload(weights.data());
    }
};

struct DeviceGraph
{
    std::optional<DeviceCsr> outgoing, incoming;

    explicit DeviceGraph(const Graph& g, bool copy_outgoing = true, bool copy_incoming = true)
    {
        if (copy_outgoing)
        {
            outgoing.emplace(g.row, g.col, g.weight);
        }
        if (copy_incoming)
        {
            incoming.emplace(g.inrow, g.incol, g.inweight);
        }
    }
};

struct Key
{
    Dist value;
    Vertex vertex;
};

__host__ __device__ Key better(Key a, Key b)
{
    return b.value < a.value || (b.value == a.value && b.vertex < a.vertex) ? b : a;
}

__device__ Dist plus(Dist a, Weight w)
{
    return a >= INF || a > INF - w ? INF : a + w;
}

// Kernel: kazdy watek inicjalizuje przypisane mu wierzcholki.
__global__ void initialize(Dist* d, unsigned char* used, int* pending, int* members, Vertex n,
                           Vertex source)
{
    for (Offset v = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        d[v] = v == source ? 0 : INF;
        used[v] = 0;
        pending[v] = v == source;
        members[v] = 0;
    }
}

// Kazdy blok redukcji sklada sie z pelnych warpow (32 do 1024 watkow).
__device__ Key warp_minimum(Key best)
{
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
    {
        Key other;
        other.value = __shfl_down_sync(0xffffffffU, best.value, offset);
        other.vertex = __shfl_down_sync(0xffffffffU, best.vertex, offset);
        best = better(best, other);
    }
    return best;
}

// Wynik calego bloku jest dostepny w watku 0.
__device__ Key block_minimum(Key best)
{
    __shared__ Key warp_minima[32];
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned warp = threadIdx.x / warpSize;
    best = warp_minimum(best);
    if (lane == 0)
    {
        warp_minima[warp] = best;
    }
    __syncthreads();

    if (warp == 0)
    {
        best = lane < blockDim.x / warpSize ? warp_minima[lane] : Key{INF, 0xffffffffU};
        best = warp_minimum(best);
    }
    return best;
}

// Pierwszy etap redukcji: kazdy blok znajduje swoje lokalne minimum.
// kind=0: minimum odleglosci Dijkstry; kind=1: najmniejszy kubelek Delta-stepping.
__global__ void find_min(const Dist* d, const unsigned char* used, const int* pending, Vertex n,
                         Dist delta, int kind, Key* partial)
{
    Key best{INF, 0xffffffffU};
    for (Offset v = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        if ((kind == 0 && !used[v]) || (kind == 1 && pending[v]))
        {
            Key candidate{kind == 0 ? d[v] : d[v] / delta, static_cast<Vertex>(v)};
            best = better(best, candidate);
        }
    }
    best = block_minimum(best);
    if (threadIdx.x == 0)
    {
        partial[blockIdx.x] = best;
    }
}

// WERSJA 2 Dijkstry: minimum na GPU liczy dokladnie JEDEN watek.
// Rownolegla bedzie dopiero relaksacja krawedzi.
__global__ void find_min_serial(const Dist* distances, unsigned char* visited,
                                Vertex vertex_count, Key* output)
{
    Key minimum0{INF, 0xffffffffU};
    Key minimum1{INF, 0xffffffffU};
    Key minimum2{INF, 0xffffffffU};
    Key minimum3{INF, 0xffffffffU};
    const Vertex grouped_count = vertex_count - vertex_count % 4;
    Vertex vertex = 0;
    for (; vertex < grouped_count; vertex += 4)
    {
        // Niezalezne odczyty i akumulatory pozwalaja przeplatac instrukcje jednego watku.
        const Dist distance0 = distances[vertex];
        const Dist distance1 = distances[vertex + 1];
        const Dist distance2 = distances[vertex + 2];
        const Dist distance3 = distances[vertex + 3];
        const unsigned char visited0 = visited[vertex];
        const unsigned char visited1 = visited[vertex + 1];
        const unsigned char visited2 = visited[vertex + 2];
        const unsigned char visited3 = visited[vertex + 3];
        if (!visited0)
            minimum0 = better(minimum0, Key{distance0, vertex});
        if (!visited1)
            minimum1 = better(minimum1, Key{distance1, vertex + 1});
        if (!visited2)
            minimum2 = better(minimum2, Key{distance2, vertex + 2});
        if (!visited3)
            minimum3 = better(minimum3, Key{distance3, vertex + 3});
    }
    Key nearest = better(better(minimum0, minimum1), better(minimum2, minimum3));
    for (; vertex < vertex_count; ++vertex)
    {
        if (!visited[vertex])
        {
            nearest = better(nearest, Key{distances[vertex], vertex});
        }
    }
    *output = nearest;
    // Oznaczamy wynik tutaj, bez uruchamiania osobnego kernela mark_used.
    if (nearest.value < INF)
    {
        visited[nearest.vertex] = 1;
    }
}

// Drugi etap redukcji: jeden blok laczy minima wszystkich blokow.
// visited == nullptr dla Delta-stepping, ktory nie uzywa zbioru odwiedzonych.
__global__ void finish_min(const Key* partial, int count, Key* output, unsigned char* visited)
{
    Key best{INF, 0xffffffffU};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
    {
        best = better(best, partial[i]);
    }
    best = block_minimum(best);
    if (threadIdx.x == 0)
    {
        *output = best;
        if (visited != nullptr && best.value < INF)
        {
            visited[best.vertex] = 1;
        }
    }
}

// Dijkstra-min: jeden watek przechodzi kolejno przez krawedzie wybranego wierzcholka.
__global__ void dijkstra_relax_serial(const Offset* row, const Vertex* col, const Weight* weight,
                                      Dist* distances, const Key* chosen, Dist* count, bool stats)
{
    const Key key = *chosen;
    if (key.value >= INF)
    {
        return;
    }
    const Offset begin = row[key.vertex];
    const Offset end = row[key.vertex + 1];
    for (Offset edge = begin; edge < end; ++edge)
    {
        const Vertex target = col[edge];
        const Dist candidate = plus(key.value, weight[edge]);
        if (candidate < distances[target])
        {
            distances[target] = candidate;
        }
    }
    if (stats)
    {
        *count += end - begin;
    }
}

// Dijkstra: watki dziela krawedzie JEDNEGO wybranego wierzcholka.
// atomicMin zabezpiecza tez przypadek krawedzi rownoleglych.
__global__ void dijkstra_relax(const Offset* row, const Vertex* col, const Weight* w, Dist* d,
                               const Key* chosen, Dist* count, bool stats)
{
    Key key = *chosen;
    if (key.value >= INF)
    {
        return;
    }
    Vertex u = key.vertex;
    for (Offset e = row[u] + static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < row[u + 1]; e += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        if (stats)
        {
            atomicAdd(count, 1ULL);
        }
        atomicMin(d + col[e], plus(key.value, w[e]));
    }
}


// Jeden blok moze bezpiecznie synchronizowac wszystkie watki obu etapow.
__device__ Key minimum_in_block(const Dist* distances, const unsigned char* visited,
                                Vertex begin, Vertex n)
{
    Key best{INF, 0xffffffffU};
    for (Offset vertex = static_cast<Offset>(begin) + threadIdx.x; vertex < n;
         vertex += blockDim.x)
    {
        if (!visited[vertex])
            best = better(best, Key{distances[vertex], static_cast<Vertex>(vertex)});
    }
    return block_minimum(best);
}

__global__ void dijkstra_both_persistent(const Offset* row, const Vertex* col, const Weight* weight,
                                        Dist* distances, unsigned char* visited, Vertex n,
                                        Dist* count, bool stats)
{
    __shared__ Key chosen;
    for (Vertex iteration = 0; iteration < n; ++iteration)
    {
        Key best = minimum_in_block(distances, visited, 0, n);
        if (threadIdx.x == 0)
            chosen = best;
        __syncthreads();
        if (chosen.value >= INF)
            return;
        if (threadIdx.x == 0)
            visited[chosen.vertex] = 1;
        for (Offset edge = row[chosen.vertex] + threadIdx.x; edge < row[chosen.vertex + 1];
             edge += blockDim.x)
        {
            atomicMin(distances + col[edge], plus(chosen.value, weight[edge]));
            if (stats)
                atomicAdd(count, 1ULL);
        }
        // Zapisy odleglosci musza byc widoczne przed nastepnym wyborem minimum.
        __syncthreads();
    }
}

// GPU posiada cele [begin,n). Po relaksacji zwraca minimum do nastepnego kroku.
__global__ void dijkstra_hybrid_step(const Offset* row, const Vertex* col, const Weight* weight,
                                    Dist* distances, unsigned char* visited, Vertex begin, Vertex n,
                                    Key* selected, Dist* count, bool stats)
{
    const Key chosen = *selected;
    if (threadIdx.x == 0 && chosen.vertex >= begin)
        visited[chosen.vertex] = 1;
    for (Offset edge = row[chosen.vertex] + threadIdx.x; edge < row[chosen.vertex + 1];
         edge += blockDim.x)
    {
        atomicMin(distances + col[edge], plus(chosen.value, weight[edge]));
        if (stats)
            atomicAdd(count, 1ULL);
    }
    __syncthreads();
    Key best = minimum_in_block(distances, visited, begin, n);
    if (threadIdx.x == 0)
        *selected = best;
}

// Bellman-Ford: jeden watek oblicza next[v] z krawedzi wchodzacych do v.
// Wszystkie odczyty sa z prev. Nie ma wspolbieznych zapisow do next[v].
__global__ void bellman_pull(const Offset* row, const Vertex* col, const Weight* w,
                             const Dist* prev, Dist* next, Vertex begin, Vertex n, int* changed,
                             Dist* count, bool stats)
{
    for (Offset v = begin + static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        Dist best = prev[v];
        for (Offset e = row[v]; e < row[v + 1]; ++e)
        {
            if (stats)
            {
                atomicAdd(count, 1ULL);
            }
            Dist x = plus(prev[col[e]], w[e]);
            if (x < best)
            {
                best = x;
            }
        }
        next[v] = best;
        if (best < prev[v])
        {
            atomicExch(changed, 1);
        }
    }
}

// Delta-stepping: GPU wybiera aktywne wierzcholki aktualnego kubelka.
__global__ void select_bucket(const Dist* d, int* pending, int* active, int* members, Vertex n,
                              const Key* bucket, Dist delta, int* any)
{
    Dist index = bucket->value;
    for (Offset v = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        int take = pending[v] && d[v] / delta == index;
        active[v] = take;
        if (take)
        {
            pending[v] = 0;
            members[v] = 1;
            atomicExch(any, 1);
        }
    }
}

// Delta-stepping: selected wskazuje aktywny zbior, light wybiera rodzaj krawedzi.
// Czytamy prev, a konkurujace poprawy next sa chronione atomicMin.
__global__ void delta_relax(const Offset* row, const Vertex* col, const Weight* w, const Dist* prev,
                            Dist* next, const int* selected, Vertex n, Dist delta, bool light,
                            Dist* count, bool stats)
{
    for (Offset u = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; u < n;
         u += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        if (selected[u])
        {
            Dist du = prev[u];
            for (Offset e = row[u]; e < row[u + 1]; ++e)
            {
                if ((static_cast<Dist>(w[e]) <= delta) == light)
                {
                    if (stats)
                    {
                        atomicAdd(count, 1ULL);
                    }
                    atomicMin(next + col[e], plus(du, w[e]));
                }
            }
        }
    }
}

// Dopiero po zakonczeniu calego kernela relaksacji zapisujemy nowe odleglosci.
__global__ void apply_changes(Dist* d, const Dist* next, int* pending, Vertex n)
{
    for (Offset v = static_cast<Offset>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        if (next[v] < d[v])
        {
            pending[v] = 1;
        }
        d[v] = next[v];
    }
}

int grid_size(Vertex n, const Launch& launch, const cudaDeviceProp& prop)
{
    unsigned long long required =
        (static_cast<unsigned long long>(n) + launch.block - 1) / launch.block;
    unsigned long long cap = launch.grid_mult ? static_cast<unsigned long long>(launch.grid_mult) *
                                                    prop.multiProcessorCount
                                              : 4096;
    return static_cast<int>(std::max(1ULL, std::min(required, cap)));
}

// Eksperyment IN: osobne kernele nie zmieniaja dotychczasowych algorytmow.
__global__ void in_initialize(Dist* distances, unsigned char* settled, Vertex n, Vertex source)
{
    for (Offset v = blockIdx.x * static_cast<Offset>(blockDim.x) + threadIdx.x;
         v < n; v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        distances[v] = v == source ? 0 : INF;
        if (settled)
            settled[v] = 0;
    }
}

__global__ void in_select(const Dist* distances, unsigned char* settled,
                          const Dist* minimum_incoming, const Key* minimum, Vertex n,
                          Key* selected, Vertex* count)
{
    const Dist m = minimum->value;
    for (Offset v = blockIdx.x * static_cast<Offset>(blockDim.x) + threadIdx.x;
         v < n; v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        if (!settled[v] && distances[v] < INF && distances[v] - m <= minimum_incoming[v])
        {
            const Vertex index = atomicAdd(count, 1U);
            selected[index] = Key{distances[v], static_cast<Vertex>(v)};
            settled[v] = 1;
        }
    }
}

// Identyczna relaksacja grupy dla selekcji CPU i GPU. Klucze sa migawka fazy.
__global__ void in_relax_group(const Offset* row, const Vertex* col, const Weight* weight,
                               Dist* distances, const Key* selected, const Vertex* device_count,
                               Vertex cpu_count)
{
    const Vertex count = device_count ? *device_count : cpu_count;
    for (Offset index = blockIdx.x; index < count; index += gridDim.x)
    {
        const Key key = selected[index];
        for (Offset edge = row[key.vertex] + threadIdx.x; edge < row[key.vertex + 1];
             edge += blockDim.x)
        {
            atomicMin(distances + col[edge], plus(key.value, weight[edge]));
        }
    }
}

// Pelny uporzadkowany graf: jeden watek jest wlascicielem odleglosci celu.
// Czyta migawke grupy, wiec nie czyta odleglosci zmienianych przez inne watki.
__global__ void in_relax_complete(const Weight* weight, Dist* distances,
                                  const Key* selected, Vertex count, Vertex n)
{
    for (Offset v = blockIdx.x * static_cast<Offset>(blockDim.x) + threadIdx.x;
         v < n; v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        Dist best = distances[v];
        for (Vertex index = 0; index < count; ++index)
        {
            const Key key = selected[index];
            if (key.vertex != v)
            {
                const Offset edge = static_cast<Offset>(key.vertex) * (n - 1) + v -
                                    (v > key.vertex ? 1 : 0);
                best = min(best, plus(key.value, weight[edge]));
            }
        }
        distances[v] = best;
    }
}

// Graf pelny i symetryczny: jedna waga dla pary, nadal jeden watek na cel.
// Indeks gornego trojkata jest taki sam dla u->v oraz v->u.
__global__ void in_relax_packed_complete(const Weight* weight, Dist* distances,
                                         const Key* selected, Vertex count, Vertex n)
{
    for (Offset v = blockIdx.x * static_cast<Offset>(blockDim.x) + threadIdx.x;
         v < n; v += static_cast<Offset>(gridDim.x) * blockDim.x)
    {
        Dist best = distances[v];
        for (Vertex index = 0; index < count; ++index)
        {
            const Key key = selected[index];
            if (key.vertex != v)
            {
                const Offset a = min(static_cast<Offset>(key.vertex), v);
                const Offset b = max(static_cast<Offset>(key.vertex), v);
                const Offset edge = a * (2 * static_cast<Offset>(n) - a - 1) / 2 + b - a - 1;
                best = min(best, plus(key.value, weight[edge]));
            }
        }
        distances[v] = best;
    }
}

// Kontrola dodatkowa: caly IN w jednym bloku, bez powrotow po kazdej fazie.
// Bariera bloku jest poprawna, ale ogranicza ten wariant do jednego SM.
__global__ void in_persistent(const Offset* row, const Vertex* col, const Weight* weight,
                              Dist* distances, unsigned char* settled, const Dist* minimum_incoming,
                              Key* selected, Vertex n, Vertex* phase_count, Vertex* group_sizes)
{
    __shared__ Dist minimum;
    __shared__ Vertex count;
    Vertex phase = 0;
    while (true)
    {
        Key best{INF, 0xffffffffU};
        for (Offset v = threadIdx.x; v < n; v += blockDim.x)
        {
            if (!settled[v])
                best = better(best, Key{distances[v], static_cast<Vertex>(v)});
        }
        best = block_minimum(best);
        if (threadIdx.x == 0)
        {
            minimum = best.value;
            count = 0;
        }
        __syncthreads();
        if (minimum == INF)
            break;
        for (Offset v = threadIdx.x; v < n; v += blockDim.x)
        {
            const bool take = !settled[v] && distances[v] < INF &&
                              distances[v] - minimum <= minimum_incoming[v];
            selected[v] = Key{take ? distances[v] : INF, static_cast<Vertex>(v)};
            if (take)
            {
                settled[v] = 1;
                atomicAdd(&count, 1U);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && group_sizes)
            group_sizes[phase] = count;
        for (Vertex v = 0; v < n; ++v)
        {
            const Key key = selected[v];
            if (key.value < INF)
            {
                for (Offset edge = row[v] + threadIdx.x; edge < row[v + 1]; edge += blockDim.x)
                    atomicMin(distances + col[edge], plus(key.value, weight[edge]));
            }
        }
        __syncthreads();
        ++phase;
    }
    if (threadIdx.x == 0)
        *phase_count = phase;
}


// Blokady chronia rownolegle krawedzie do tego samego celu po stronie CPU.
struct VertexLocks
{
    std::vector<omp_lock_t> locks;
    explicit VertexLocks(Vertex n) : locks(n)
    {
        for (auto& lock : locks)
            omp_init_lock(&lock);
    }
    ~VertexLocks()
    {
        for (auto& lock : locks)
            omp_destroy_lock(&lock);
    }
};

Result dijkstra_both_hybrid(const Graph& graph, Vertex source, const Options& options)
{
    auto start = Clock::now();
    Result result;
    result.distances.resize(graph.n);
    {
        // Staly udzial dotyczy liczby wierzcholkow docelowych.
        Vertex split = graph.n < 2 ? 0 : std::max<Vertex>(1, std::min<Vertex>(
            graph.n - 1, static_cast<Vertex>(graph.n * options.cpu_share)));
        std::vector<Edge> cpu_edges, gpu_edges;
        for (Vertex u = 0; u < graph.n; ++u)
        {
            for (Offset edge = graph.row[u]; edge < graph.row[u + 1]; ++edge)
            {
                Edge entry{u, graph.col[edge], graph.weight[edge]};
                if (entry.v < split)
                    cpu_edges.push_back(entry);
                else
                    gpu_edges.push_back(entry);
            }
        }
        Graph cpu_graph = make_graph(graph.n, cpu_edges, "cpu-owned-targets");
        Graph gpu_graph = make_graph(graph.n, gpu_edges, "gpu-owned-targets");
        DeviceGraph device_graph(gpu_graph);
        Buffer<Dist> distances(graph.n), relaxation_count(1);
        Buffer<unsigned char> visited(graph.n);
        Buffer<int> pending(graph.n), members(graph.n);
        Buffer<Key> selected(1);
        std::vector<Dist> cpu_distances(split, INF);
        std::vector<unsigned char> cpu_visited(split, 0);
        VertexLocks vertex_locks(split);
        if (source < split)
            cpu_distances[source] = 0;
        Key cpu_min{source < split ? 0ULL : INF, source};
        Key gpu_min{source >= split ? 0ULL : INF, source};
        Event event_start, event_end;
        omp_set_dynamic(0);
        relaxation_count.zero();
        CUDA(cudaDeviceSynchronize());
        auto setup_end = Clock::now();
        result.setup_ms = elapsed(start, setup_end);
        CUDA(cudaEventRecord(event_start.e));
        initialize<<<1, options.launch.block>>>(distances.p, visited.p, pending.p, members.p,
                                                graph.n, source);
        LAUNCHED();
        for (Vertex iteration = 0; iteration < graph.n; ++iteration)
        {
            const Key chosen = better(cpu_min, gpu_min);
            if (chosen.value >= INF)
                break;
            ++result.rounds;
            if (chosen.vertex < split)
                cpu_visited[chosen.vertex] = 1;
            selected.upload(&chosen);
            dijkstra_hybrid_step<<<1, options.launch.block>>>(
                device_graph.outgoing->row.p, device_graph.outgoing->col.p,
                device_graph.outgoing->w.p, distances.p,
                visited.p, split, graph.n, selected.p, relaxation_count.p, options.stats);
            LAUNCHED();
            cpu_min = {INF, 0xffffffffU};
            Dist cpu_relaxations = 0;
#pragma omp parallel num_threads(options.cpu_threads) reduction(+ : cpu_relaxations)
            {
                if (omp_get_thread_num() == 0)
                    result.cpu_threads_used = omp_get_num_threads();
#pragma omp for schedule(static)
                for (std::int64_t edge = static_cast<std::int64_t>(cpu_graph.row[chosen.vertex]);
                     edge < static_cast<std::int64_t>(cpu_graph.row[chosen.vertex + 1]); ++edge)
                {
                    Vertex target = cpu_graph.col[edge];
                    Dist candidate = add_distance(chosen.value, cpu_graph.weight[edge]);
                    omp_set_lock(&vertex_locks.locks[target]);
                    cpu_distances[target] = std::min(cpu_distances[target], candidate);
                    omp_unset_lock(&vertex_locks.locks[target]);
                    if (options.stats)
                        ++cpu_relaxations;
                }
                Key local{INF, 0xffffffffU};
#pragma omp for schedule(static) nowait
                for (std::int64_t vertex = 0; vertex < split; ++vertex)
                {
                    if (!cpu_visited[vertex])
                        local = better(local, Key{cpu_distances[vertex], static_cast<Vertex>(vertex)});
                }
#pragma omp critical(dijkstra_hybrid_minimum)
                cpu_min = better(cpu_min, local);
            }
            result.relaxations += cpu_relaxations;
            selected.download(&gpu_min);
        }
        CUDA(cudaEventRecord(event_end.e));
        CUDA(cudaEventSynchronize(event_end.e));
        auto solve_end = Clock::now();
        result.solve_ms = elapsed(setup_end, solve_end);
        float interval = 0;
        CUDA(cudaEventElapsedTime(&interval, event_start.e, event_end.e));
        result.device_timeline_ms = interval;
        CUDA(cudaMemcpy(result.distances.data() + split, distances.p + split,
                        (graph.n - split) * sizeof(Dist), cudaMemcpyDeviceToHost));
        std::copy(cpu_distances.begin(), cpu_distances.end(), result.distances.begin());
        if (options.stats)
        {
            Dist gpu_relaxations = 0;
            relaxation_count.download(&gpu_relaxations);
            result.relaxations += gpu_relaxations;
        }
        result.readback_ms = elapsed(solve_end, Clock::now());
    }
    result.total_ms = elapsed(start, Clock::now());
    return result;
}

Vertex split_vertices(const Graph& g, double share)
{
    if (g.n < 2)
    {
        return 0; // Degenerate singleton has no relaxation rounds.
    }
    auto target = static_cast<Offset>(std::ceil(static_cast<double>(g.m()) * share));
    auto it = std::lower_bound(g.inrow.begin(), g.inrow.end(), target);
    Vertex split = static_cast<Vertex>(std::min<size_t>(it - g.inrow.begin(), g.n - 1));
    return std::max<Vertex>(1, split);
}
} // namespace

bool cuda_available(std::string& reason)
{
    int count = 0;
    auto code = cudaGetDeviceCount(&count);
    if (code != cudaSuccess)
    {
        reason = cudaGetErrorString(code);
        cudaGetLastError();
        return false;
    }
    if (!count)
    {
        reason = "No CUDA device found.";
        return false;
    }
    reason.clear();
    return true;
}

std::string cuda_identity()
{
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    int driver = 0, runtime = 0;
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::ostringstream s;
    s << p.name << ";cc=" << p.major << '.' << p.minor << ";SM=" << p.multiProcessorCount
      << ";VRAM=" << p.totalGlobalMem << ";driver=" << driver << ";runtime=" << runtime;
    return s.str();
}

int cuda_effective_grid(Vertex n, const Launch& launch)
{
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    return grid_size(n, launch, p);
}

Result run_cuda(const Graph& graph, Vertex source, Algorithm algorithm, Mode mode,
                const Options& options)
{
    if (source >= graph.n || !options.delta || options.delta >= INF)
    {
        throw std::runtime_error("Invalid source or delta.");
    }
    if (options.launch.block < 32 || options.launch.block > 1024 ||
        (options.launch.block & (options.launch.block - 1)) || options.launch.grid_mult < 0 ||
        options.launch.grid_mult > 64)
    {
        throw std::runtime_error("Invalid CUDA launch configuration.");
    }
    if (!(options.cpu_share > 0 && options.cpu_share < 1))
    {
        throw std::runtime_error("CPU share must be strictly between zero and one.");
    }
    bool hybrid = mode == Mode::Hybrid;
    bool parallel_minimum = algorithm == Algorithm::DijkstraMin ||
                            algorithm == Algorithm::DijkstraBoth;
    bool hybrid_min = hybrid && algorithm == Algorithm::DijkstraMin;
    bool hybrid_relax = hybrid && algorithm == Algorithm::DijkstraRelax;
    if (mode == Mode::Cpu)
    {
        throw std::runtime_error("Mode is incompatible with algorithm.");
    }
    CUDA(cudaSetDevice(0));
    cudaDeviceProp device_properties{};
    CUDA(cudaGetDeviceProperties(&device_properties, 0));
    if (options.launch.block > device_properties.maxThreadsPerBlock)
    {
        throw std::runtime_error("Block exceeds device limit.");
    }
    if (algorithm == Algorithm::DijkstraBoth && hybrid)
    {
        if (options.cpu_threads < 1 || options.cpu_threads > 256)
            throw std::runtime_error("Invalid CPU thread count.");
        return dijkstra_both_hybrid(graph, source, options);
    }
    auto start = Clock::now();
    Result result;
    result.distances.resize(graph.n);
    {
        // Hybryda min relaksuje krawedzie na CPU. GPU potrzebuje tylko
        // odleglosci i visited, wiec nie alokujemy ani nie kopiujemy jej CSR.
        std::optional<DeviceGraph> device_graph;
        if (!hybrid_min)
        {
            // Hybrydy relax/delta czytaja tylko krawedzie wychodzace,
            // a Bellman-Ford (pull) tylko wchodzace. Pozostale tryby bez zmian.
            const bool copy_outgoing = !(hybrid && algorithm == Algorithm::BellmanFord);
            const bool copy_incoming = !(hybrid_relax || (hybrid && algorithm == Algorithm::Delta));
            device_graph.emplace(graph, copy_outgoing, copy_incoming);
        }
        int grid_blocks = algorithm == Algorithm::DijkstraBoth
                              ? 1 : grid_size(graph.n, options.launch, device_properties),
            threads_per_block = options.launch.block;
        Buffer<Dist> distances(graph.n), next_distances(graph.n), relaxation_count(1);
        Buffer<unsigned char> device_visited(graph.n);
        Buffer<int> pending(graph.n), active(graph.n), members(graph.n), changed_flag(1);
        Buffer<Key> block_minima(grid_blocks), selected_minimum(1);
        Event event_start, event_end;
        relaxation_count.zero();
        CUDA(cudaDeviceSynchronize());
        auto setup_end = Clock::now();
        result.setup_ms = elapsed(start, setup_end);
        CUDA(cudaEventRecord(event_start.e));
        initialize<<<grid_blocks, threads_per_block>>>(distances.p, device_visited.p, pending.p,
                                                       members.p, graph.n, source);
        LAUNCHED();
        // Wynik zostaje na GPU. Odczyt na CPU wykonujemy tylko tam, gdzie jest potrzebny.
        auto launch_parallel_minimum = [&](int kind)
        {
            find_min<<<grid_blocks, threads_per_block>>>(distances.p, device_visited.p, pending.p,
                                                         graph.n, options.delta, kind,
                                                         block_minima.p);
            LAUNCHED();
            finish_min<<<1, threads_per_block>>>(block_minima.p, grid_blocks, selected_minimum.p,
                                                kind == 0 ? device_visited.p : nullptr);
            LAUNCHED();
        };
        // Dijkstra-min i Dijkstra-relax rownolegla jeden etap, Dijkstra-both oba.
        if (algorithm == Algorithm::DijkstraBoth)
        {
            dijkstra_both_persistent<<<1, threads_per_block>>>(
                device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                device_graph->outgoing->w.p, distances.p,
                device_visited.p, graph.n, relaxation_count.p, options.stats);
            LAUNCHED();
        }
        else if (is_dijkstra(algorithm))
        {
            std::vector<Dist> cpu_distances(graph.n, INF);
            cpu_distances[source] = 0;
            std::vector<unsigned char> cpu_visited(graph.n, 0);
            for (Vertex iteration = 0; iteration < graph.n; ++iteration)
            {
                Key key{INF, 0xffffffffU};
                if (hybrid_relax)
                {
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        if (!cpu_visited[v] && cpu_distances[v] < key.value)
                        {
                            key = {cpu_distances[v], v};
                        }
                    }
                    if (key.value >= INF)
                    {
                        break;
                    }
                    cpu_visited[key.vertex] = 1;
                    selected_minimum.upload(&key);
                }
                else
                {
                    if (hybrid_min)
                    {
                        distances.upload(cpu_distances.data());
                    }
                    if (parallel_minimum)
                    {
                        launch_parallel_minimum(0);
                    }
                    else
                    {
                        find_min_serial<<<1, 1>>>(distances.p, device_visited.p, graph.n,
                                                  selected_minimum.p);
                        LAUNCHED();
                    }
                    // Hybryda potrzebuje minimum do relaksacji na CPU.
                    // GPU wykonuje n iteracji w tym samym strumieniu:
                    // minimum -> relaksacja -> kolejne minimum, bez odczytu po kazdej iteracji.
                    // Dla INF kernel relaksacji nic nie robi, takze w grafie niespojnym.
                    if (hybrid_min)
                    {
                        selected_minimum.download(&key);
                        if (key.value >= INF)
                        {
                            break;
                        }
                    }
                }
                if (hybrid)
                {
                    ++result.rounds;
                }
                if (hybrid_min)
                {
                    for (Offset e = graph.row[key.vertex]; e < graph.row[key.vertex + 1]; ++e)
                    {
                        if (options.stats)
                        {
                            ++result.relaxations;
                        }
                        auto v = graph.col[e];
                        cpu_distances[v] =
                            std::min(cpu_distances[v], add_distance(key.value, graph.weight[e]));
                    }
                }
                else
                {
                    if (algorithm == Algorithm::DijkstraMin)
                    {
                        // WERSJA 1 GPU: relaksacja jest celowo SEKWENCYJNA na GPU.
                        dijkstra_relax_serial<<<1, 1>>>(
                            device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                            device_graph->outgoing->w.p, distances.p,
                            selected_minimum.p, relaxation_count.p, options.stats);
                    }
                    else
                    {
                        // Dijkstra-relax i Dijkstra-both relaksuja krawedzie ROWNOLEGLE.
                        dijkstra_relax<<<grid_blocks, threads_per_block>>>(
                            device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                            device_graph->outgoing->w.p, distances.p,
                            selected_minimum.p, relaxation_count.p, options.stats);
                    }
                    LAUNCHED();
                    if (hybrid_relax)
                    {
                        distances.download(cpu_distances.data());
                    }
                }
            }
            if (hybrid_min)
            {
                distances.upload(cpu_distances.data());
            }
        }
        // BELLMAN-FORD: dwubuforowe rundy, opcjonalnie podzial CPU/GPU.
        else if (algorithm == Algorithm::BellmanFord)
        {
            Vertex split = hybrid ? split_vertices(graph, options.cpu_share) : 0;
            std::vector<Dist> previous_cpu_distances(graph.n, INF), next_cpu_distances(graph.n);
            previous_cpu_distances[source] = 0;
            for (Vertex round = 0; round + 1 < graph.n; ++round)
            {
                changed_flag.zero();
                ++result.rounds;
                bellman_pull<<<grid_blocks, threads_per_block>>>(
                    device_graph->incoming->row.p, device_graph->incoming->col.p,
                    device_graph->incoming->w.p, distances.p,
                    next_distances.p, split, graph.n, changed_flag.p, relaxation_count.p,
                    options.stats);
                LAUNCHED();
                int changed = 0;
                if (hybrid)
                {
                    // CPU prefix runs while the already-launched GPU suffix is in progress.
                    for (Vertex v = 0; v < split; ++v)
                    {
                        Dist best = previous_cpu_distances[v];
                        for (Offset e = graph.inrow[v]; e < graph.inrow[v + 1]; ++e)
                        {
                            if (options.stats)
                            {
                                ++result.relaxations;
                            }
                            best =
                                std::min(best, add_distance(previous_cpu_distances[graph.incol[e]],
                                                            graph.inweight[e]));
                        }
                        next_cpu_distances[v] = best;
                    }
                    CUDA(cudaMemcpy(next_cpu_distances.data() + split, next_distances.p + split,
                                    (graph.n - split) * sizeof(Dist), cudaMemcpyDeviceToHost));
                    CUDA(cudaMemcpy(next_distances.p, next_cpu_distances.data(),
                                    split * sizeof(Dist), cudaMemcpyHostToDevice));
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        changed |= previous_cpu_distances[v] != next_cpu_distances[v];
                    }
                    previous_cpu_distances.swap(next_cpu_distances);
                }
                else
                {
                    changed_flag.download(&changed);
                }
                std::swap(distances.p, next_distances.p);
                if (!changed)
                {
                    break;
                }
            }
        }
        // DELTA-STEPPING: kubelek i aktywne zbiory na CPU, relaksacje na GPU.
        else if (hybrid)
        {
            std::vector<Dist> cpu_distances(graph.n, INF), next_cpu_distances(graph.n);
            cpu_distances[source] = 0;
            std::vector<int> waiting(graph.n, 0), selected(graph.n, 0), all_members(graph.n, 0);
            waiting[source] = 1;
            while (true)
            {
                Dist bucket = INF;
                for (Vertex v = 0; v < graph.n; ++v)
                {
                    if (waiting[v])
                    {
                        bucket = std::min(bucket, cpu_distances[v] / options.delta);
                    }
                }
                if (bucket == INF)
                {
                    break;
                }
                ++result.buckets;
                std::fill(all_members.begin(), all_members.end(), 0);
                auto relax = [&](const std::vector<int>& selection, bool light)
                {
                    active.upload(selection.data());
                    CUDA(cudaMemcpy(next_distances.p, distances.p, graph.n * sizeof(Dist),
                                    cudaMemcpyDeviceToDevice));
                    delta_relax<<<grid_blocks, threads_per_block>>>(
                        device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                        device_graph->outgoing->w.p, distances.p,
                        next_distances.p, active.p, graph.n, options.delta, light,
                        relaxation_count.p, options.stats);
                    LAUNCHED();
                    next_distances.download(next_cpu_distances.data());
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        if (next_cpu_distances[v] < cpu_distances[v])
                        {
                            waiting[v] = 1;
                        }
                    }
                    cpu_distances.swap(next_cpu_distances);
                    std::swap(distances.p, next_distances.p);
                };
                while (true)
                {
                    bool any = false;
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        selected[v] = waiting[v] && cpu_distances[v] / options.delta == bucket;
                        if (selected[v])
                        {
                            waiting[v] = 0;
                            all_members[v] = 1;
                            any = true;
                        }
                    }
                    if (!any)
                    {
                        break;
                    }
                    ++result.rounds;
                    relax(selected, true);
                }
                relax(all_members, false);
            }
        }
        // DELTA-STEPPING: rowniez wybor kubelka i aktywnych zbiorow na GPU.
        else
        {
            while (true)
            {
                // Delta-stepping nadal wybiera na CPU, kiedy zakonczyc przetwarzanie kubelkow.
                launch_parallel_minimum(1);
                Key key{};
                selected_minimum.download(&key);
                if (key.value >= INF)
                {
                    break;
                }
                ++result.buckets;
                members.zero();
                while (true)
                {
                    changed_flag.zero();
                    select_bucket<<<grid_blocks, threads_per_block>>>(
                        distances.p, pending.p, active.p, members.p, graph.n, selected_minimum.p,
                        options.delta, changed_flag.p);
                    LAUNCHED();
                    int any = 0;
                    changed_flag.download(&any);
                    if (!any)
                    {
                        break;
                    }
                    ++result.rounds;
                    CUDA(cudaMemcpy(next_distances.p, distances.p, graph.n * sizeof(Dist),
                                    cudaMemcpyDeviceToDevice));
                    delta_relax<<<grid_blocks, threads_per_block>>>(
                        device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                        device_graph->outgoing->w.p, distances.p,
                        next_distances.p, active.p, graph.n, options.delta, true,
                        relaxation_count.p, options.stats);
                    LAUNCHED();
                    apply_changes<<<grid_blocks, threads_per_block>>>(distances.p, next_distances.p,
                                                                      pending.p, graph.n);
                    LAUNCHED();
                }
                CUDA(cudaMemcpy(next_distances.p, distances.p, graph.n * sizeof(Dist),
                                cudaMemcpyDeviceToDevice));
                delta_relax<<<grid_blocks, threads_per_block>>>(
                    device_graph->outgoing->row.p, device_graph->outgoing->col.p,
                    device_graph->outgoing->w.p, distances.p,
                    next_distances.p, members.p, graph.n, options.delta, false, relaxation_count.p,
                    options.stats);
                LAUNCHED();
                apply_changes<<<grid_blocks, threads_per_block>>>(distances.p, next_distances.p,
                                                                  pending.p, graph.n);
                LAUNCHED();
            }
        }
        CUDA(cudaEventRecord(event_end.e));
        CUDA(cudaEventSynchronize(event_end.e));
        auto solve_end = Clock::now();
        result.solve_ms = elapsed(setup_end, solve_end);
        float interval = 0;
        CUDA(cudaEventElapsedTime(&interval, event_start.e, event_end.e));
        result.device_timeline_ms = interval;
        distances.download(result.distances.data());
        if (is_dijkstra(algorithm) && !hybrid)
        {
            // Kazdy wierzcholek o skonczonej odleglosci zostal przetworzony raz.
            // Liczymy je po koncowym odczycie, bez dodatkowego transferu licznika.
            result.rounds = static_cast<Dist>(std::count_if(
                result.distances.begin(), result.distances.end(), [](Dist d) { return d < INF; }));
        }
        if (options.stats)
        {
            Dist device_count = 0;
            relaxation_count.download(&device_count);
            result.relaxations += device_count;
        }
        result.readback_ms = elapsed(solve_end, Clock::now());
    } // buffer allocation, transfer and teardown are included in total_ms
    result.total_ms = elapsed(start, Clock::now());
    return result;
}
InResult dijkstra_in_cuda(const Graph& graph, Vertex source, Mode mode,
                          bool diagnostic, bool single_block, bool use_out, bool dense_requested,
                          bool packed_requested)
{
    if (source >= graph.n || (mode != Mode::Hybrid && mode != Mode::Gpu) ||
        (single_block && mode != Mode::Gpu) || (use_out && mode != Mode::Hybrid) ||
        ((dense_requested || packed_requested) && mode != Mode::Hybrid))
        throw std::runtime_error("Invalid IN source or mode.");
    CUDA(cudaSetDevice(0));
    cudaDeviceProp properties{};
    CUDA(cudaGetDeviceProperties(&properties, 0));
    const auto start = Clock::now();
    InResult result;
    {
        bool dense = false;
        bool packed = false;
        std::vector<Weight> packed_weights;
        if (packed_requested)
        {
            const auto packing_start = Clock::now();
            packed = pack_symmetric_complete_weights(graph, packed_weights);
            result.packing_ms = elapsed(packing_start, Clock::now());
            result.packed_used = packed;
            dense = packed;
            result.dense_used = dense;
        }
        else if (dense_requested)
        {
            const auto validation_start = Clock::now();
            dense = has_complete_ordered_csr(graph);
            result.validation_ms = elapsed(validation_start, Clock::now());
            result.dense_used = dense;
        }
        const auto minimum_incoming = in_minimum_weights(graph);
        const auto minimum_outgoing = use_out ? in_minimum_outgoing_weights(graph)
                                             : std::vector<Dist>{};
        result.preprocessing_ms = elapsed(start, Clock::now());
        std::optional<DeviceCsr> csr;
        std::optional<Buffer<Weight>> dense_weights;
        if (dense)
        {
            const auto& weights = packed ? packed_weights : graph.weight;
            dense_weights.emplace(weights.size());
            dense_weights->upload(weights.data());
        }
        else
            csr.emplace(graph.row, graph.col, graph.weight);
        Buffer<Dist> distances(graph.n);
        Buffer<Key> selected(graph.n);
        result.timing.distances.resize(graph.n);
        std::optional<Buffer<unsigned char>> settled;
        std::optional<Buffer<Dist>> incoming;
        std::optional<Buffer<Key>> partial, minimum;
        std::optional<Buffer<Vertex>> count, group_sizes;
        std::vector<Dist> cpu_distances;
        std::vector<unsigned char> cpu_settled;
        std::vector<Key> cpu_selected;
        const int threads = 256;
        const int grid = grid_size(graph.n, Launch{}, properties);
        if (mode == Mode::Hybrid)
        {
            cpu_distances.assign(graph.n, INF);
            cpu_distances[source] = 0;
            cpu_settled.assign(graph.n, 0);
            cpu_selected.reserve(graph.n);
        }
        else
        {
            settled.emplace(graph.n);
            incoming.emplace(graph.n);
            incoming->upload(minimum_incoming.data());
            count.emplace(1);
            if (!single_block)
            {
                partial.emplace(grid);
                minimum.emplace(1);
            }
            else if (diagnostic)
                group_sizes.emplace(graph.n);
        }
        if (diagnostic)
            result.groups.reserve(graph.n);
        CUDA(cudaDeviceSynchronize());
        const auto setup_end = Clock::now();
        result.timing.setup_ms = elapsed(start, setup_end);
        in_initialize<<<grid, threads>>>(distances.p, settled ? settled->p : nullptr, graph.n, source);
        LAUNCHED();
        if (single_block)
        {
            in_persistent<<<1, threads>>>(csr->row.p, csr->col.p, csr->w.p, distances.p,
                settled->p, incoming->p, selected.p, graph.n, count->p,
                group_sizes ? group_sizes->p : nullptr);
            LAUNCHED();
            Vertex phases = 0;
            count->download(&phases);
            result.timing.rounds = phases;
            if (diagnostic)
            {
                result.groups.resize(phases);
                CUDA(cudaMemcpy(result.groups.data(), group_sizes->p, phases * sizeof(Vertex),
                                cudaMemcpyDeviceToHost));
            }
        }
        else
        {
            while (true)
            {
                Vertex group_size = 0;
                if (mode == Mode::Hybrid)
                {
                    Dist m = INF;
                    Dist outgoing_bound = INF;
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        if (!cpu_settled[v])
                        {
                            m = std::min(m, cpu_distances[v]);
                            // OUT: najmniejszy koszt wyjscia z dowolnego wezla frontu.
                            if (use_out && cpu_distances[v] < INF && minimum_outgoing[v] < INF)
                            {
                                const Dist bound = cpu_distances[v] > INF - minimum_outgoing[v]
                                                       ? INF : cpu_distances[v] + minimum_outgoing[v];
                                outgoing_bound = std::min(outgoing_bound, bound);
                            }
                        }
                    }
                    if (m == INF)
                        break;
                    cpu_selected.clear();
                    for (Vertex v = 0; v < graph.n; ++v)
                    {
                        if (!cpu_settled[v] && cpu_distances[v] < INF &&
                            (cpu_distances[v] - m <= minimum_incoming[v] ||
                             (use_out && cpu_distances[v] <= outgoing_bound)))
                        {
                            cpu_settled[v] = 1;
                            cpu_selected.push_back(Key{cpu_distances[v], v});
                        }
                    }
                    group_size = static_cast<Vertex>(cpu_selected.size());
                    CUDA(cudaMemcpy(selected.p, cpu_selected.data(), group_size * sizeof(Key),
                                    cudaMemcpyHostToDevice));
                }
                else
                {
                    count->zero();
                    find_min<<<grid, threads>>>(distances.p, settled->p, nullptr, graph.n, 1, 0, partial->p);
                    LAUNCHED();
                    finish_min<<<1, threads>>>(partial->p, grid, minimum->p, nullptr);
                    LAUNCHED();
                    in_select<<<grid, threads>>>(distances.p, settled->p, incoming->p, minimum->p,
                                                 graph.n, selected.p, count->p);
                    LAUNCHED();
                }
                // Taka sama siatka w obu trybach, bez strojenia pod karte.
                // Kazdy blok obsluguje kolejne wierzcholki wybranej grupy.
                if (packed)
                    in_relax_packed_complete<<<grid, threads>>>(dense_weights->p, distances.p,
                                                                selected.p, group_size, graph.n);
                else if (dense)
                    in_relax_complete<<<grid, threads>>>(dense_weights->p, distances.p,
                                                         selected.p, group_size, graph.n);
                else
                    in_relax_group<<<grid, threads>>>(csr->row.p, csr->col.p, csr->w.p, distances.p,
                        selected.p, count ? count->p : nullptr, group_size);
                LAUNCHED();
                if (mode == Mode::Hybrid)
                    distances.download(cpu_distances.data());
                else
                {
                    // CPU sprawdza tylko zakonczenie; nie wyznacza minimum ani grupy.
                    count->download(&group_size);
                    if (group_size == 0)
                        break;
                }
                ++result.timing.rounds;
                if (diagnostic)
                    result.groups.push_back(group_size);
            }
        }
        result.timing.solve_ms = elapsed(setup_end, Clock::now());
        distances.download(result.timing.distances.data());
    } // Total zawiera przygotowanie minIncoming, transfery i zwalnianie zasobow.
    result.timing.total_ms = elapsed(start, Clock::now());
    return result;
}

void cuda_profile(bool start)
{
    if (start)
    {
        CUDA(cudaProfilerStart());
    }
    else
    {
        CUDA(cudaProfilerStop());
    }
}
} // namespace sssp
