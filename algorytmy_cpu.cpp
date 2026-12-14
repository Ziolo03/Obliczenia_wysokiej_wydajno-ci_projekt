#include "wspolne.h"

#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <omp.h>

namespace sssp
{

// Dijkstra: zwykla wersja z liniowym szukaniem najmniejszej odleglosci.
Result dijkstra_cpu_scan(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    std::vector<bool> visited(graph.n, false);

    for (Vertex iteration = 0; iteration < graph.n; ++iteration)
    {
        Vertex nearest_vertex = graph.n;
        Dist nearest_distance = INF;

        // Wybieramy nieodwiedzony wierzcholek o najmniejszej odleglosci.
        for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        {
            if (!visited[vertex] && result.distances[vertex] < nearest_distance)
            {
                nearest_vertex = vertex;
                nearest_distance = result.distances[vertex];
            }
        }

        // Pozostale wierzcholki sa nieosiagalne ze zrodla.
        if (nearest_vertex == graph.n)
        {
            break;
        }

        visited[nearest_vertex] = true;
        ++result.rounds;

        // Relaksujemy krawedzie wychodzace z wybranego wierzcholka.
        for (Offset edge = graph.row[nearest_vertex]; edge < graph.row[nearest_vertex + 1]; ++edge)
        {
            Vertex neighbour = graph.col[edge];
            Dist candidate = add_distance(nearest_distance, graph.weight[edge]);

            if (candidate < result.distances[neighbour])
            {
                result.distances[neighbour] = candidate;
            }

            if (options.stats)
            {
                ++result.relaxations;
            }
        }
    }

    return result;
}

// Dijkstra z kopcem: dodatkowy punkt odniesienia i wynik wzorcowy do weryfikacji.
Result dijkstra_cpu_heap(const Graph& graph, Vertex source, const Options& options)
{
    typedef std::pair<Dist, Vertex> QueueEntry;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> queue;

    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    queue.push(QueueEntry(0, source));

    while (!queue.empty())
    {
        QueueEntry entry = queue.top();
        queue.pop();
        Dist current_distance = entry.first;
        Vertex vertex = entry.second;

        // W kopcu moze zostac wpis sprzed poprawienia odleglosci.
        if (current_distance != result.distances[vertex])
        {
            continue;
        }

        ++result.rounds;

        for (Offset edge = graph.row[vertex]; edge < graph.row[vertex + 1]; ++edge)
        {
            Vertex neighbour = graph.col[edge];
            Dist candidate = add_distance(current_distance, graph.weight[edge]);

            if (candidate < result.distances[neighbour])
            {
                result.distances[neighbour] = candidate;
                queue.push(QueueEntry(candidate, neighbour));
            }

            if (options.stats)
            {
                ++result.relaxations;
            }
        }
    }

    return result;
}

// WERSJA 1: rownolegle minimum, sekwencyjna relaksacja.
Result dijkstra_cpu_parallel_min(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    std::vector<unsigned char> visited(graph.n, 0);
    omp_set_dynamic(0);

    for (Vertex iteration = 0; iteration < graph.n; ++iteration)
    {
        Vertex nearest_vertex = graph.n;
        Dist nearest_distance = INF;

        // Tylko ten etap jest rownolegly. Koniec regionu synchronizuje watki.
#pragma omp parallel num_threads(options.cpu_threads)
        {
            if (omp_get_thread_num() == 0)
            {
                result.cpu_threads_used = omp_get_num_threads();
            }
            Vertex local_vertex = graph.n;
            Dist local_distance = INF;

#pragma omp for schedule(static) nowait
            for (int vertex = 0; vertex < static_cast<int>(graph.n); ++vertex)
            {
                if (!visited[vertex] && result.distances[vertex] < local_distance)
                {
                    local_vertex = static_cast<Vertex>(vertex);
                    local_distance = result.distances[vertex];
                }
            }

#pragma omp critical(dijkstra_minimum)
            {
                if (local_distance < nearest_distance ||
                    (local_distance == nearest_distance && local_vertex < nearest_vertex))
                {
                    nearest_vertex = local_vertex;
                    nearest_distance = local_distance;
                }
            }
        }

        if (nearest_vertex == graph.n)
        {
            break;
        }
        visited[nearest_vertex] = 1;
        ++result.rounds;

        // Po dolaczeniu wszystkich watkow relaksujemy krawedzie SEKWENCYJNIE.
        for (Offset edge = graph.row[nearest_vertex]; edge < graph.row[nearest_vertex + 1]; ++edge)
        {
            Vertex neighbour = graph.col[edge];
            Dist candidate = add_distance(nearest_distance, graph.weight[edge]);
            result.distances[neighbour] = std::min(result.distances[neighbour], candidate);
            if (options.stats)
            {
                ++result.relaxations;
            }
        }
    }
    return result;
}

// WERSJA 2: sekwencyjne minimum, rownolegla relaksacja.
Result dijkstra_cpu_parallel_relax(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    std::vector<unsigned char> visited(graph.n, 0);

    // Osobny zamek na cel zabezpiecza krawedzie rownolegle do tego samego sasiada.
    std::vector<omp_lock_t> locks(graph.n);
    for (Vertex vertex = 0; vertex < graph.n; ++vertex)
    {
        omp_init_lock(&locks[vertex]);
    }
    omp_set_dynamic(0);

    for (Vertex iteration = 0; iteration < graph.n; ++iteration)
    {
        Vertex nearest_vertex = graph.n;
        Dist nearest_distance = INF;

        // Minimum celowo wybiera JEDEN watek.
        for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        {
            if (!visited[vertex] && result.distances[vertex] < nearest_distance)
            {
                nearest_vertex = vertex;
                nearest_distance = result.distances[vertex];
            }
        }
        if (nearest_vertex == graph.n)
        {
            break;
        }
        visited[nearest_vertex] = 1;
        ++result.rounds;
        Dist round_relaxations = 0;

#pragma omp parallel num_threads(options.cpu_threads) reduction(+ : round_relaxations)
        {
            if (omp_get_thread_num() == 0)
            {
                result.cpu_threads_used = omp_get_num_threads();
            }
#pragma omp for schedule(static)
            for (std::int64_t edge = static_cast<std::int64_t>(graph.row[nearest_vertex]);
                 edge < static_cast<std::int64_t>(graph.row[nearest_vertex + 1]); ++edge)
            {
                Vertex neighbour = graph.col[edge];
                Dist candidate = add_distance(nearest_distance, graph.weight[edge]);
                omp_set_lock(&locks[neighbour]);
                if (candidate < result.distances[neighbour])
                {
                    result.distances[neighbour] = candidate;
                }
                omp_unset_lock(&locks[neighbour]);
                if (options.stats)
                {
                    ++round_relaxations;
                }
            }
        }
        result.relaxations += round_relaxations;
    }

    for (Vertex vertex = 0; vertex < graph.n; ++vertex)
    {
        omp_destroy_lock(&locks[vertex]);
    }
    return result;
}


// Oba etapy rownolegle w jednym zespole OpenMP utrzymywanym przez cala petle.
Result dijkstra_cpu_parallel_both(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    std::vector<unsigned char> visited(graph.n, 0);
    std::vector<omp_lock_t> locks(graph.n);
    for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        omp_init_lock(&locks[vertex]);
    using Candidate = std::pair<Dist, Vertex>;
    std::vector<Candidate> minima(options.cpu_threads, {INF, graph.n});
    Candidate chosen{INF, graph.n};
    Dist round_relaxations = 0;
    omp_set_dynamic(0);

#pragma omp parallel num_threads(options.cpu_threads)
    {
#pragma omp single
        result.cpu_threads_used = omp_get_num_threads();
        for (Vertex iteration = 0; iteration < graph.n; ++iteration)
        {
            Candidate local{INF, graph.n};
#pragma omp for schedule(static) nowait
            for (int vertex = 0; vertex < static_cast<int>(graph.n); ++vertex)
            {
                if (!visited[vertex])
                    local = std::min(local, Candidate{result.distances[vertex], vertex});
            }
            minima[omp_get_thread_num()] = local;
#pragma omp barrier
#pragma omp single
            {
                chosen = {INF, graph.n};
                for (int thread = 0; thread < result.cpu_threads_used; ++thread)
                    chosen = std::min(chosen, minima[thread]);
                round_relaxations = 0;
                if (chosen.first < INF)
                {
                    visited[chosen.second] = 1;
                    ++result.rounds;
                }
            }
            if (chosen.first >= INF)
                break;
#pragma omp for schedule(static) reduction(+ : round_relaxations)
            for (std::int64_t edge = static_cast<std::int64_t>(graph.row[chosen.second]);
                 edge < static_cast<std::int64_t>(graph.row[chosen.second + 1]); ++edge)
            {
                Vertex target = graph.col[edge];
                Dist candidate = add_distance(chosen.first, graph.weight[edge]);
                omp_set_lock(&locks[target]);
                result.distances[target] = std::min(result.distances[target], candidate);
                omp_unset_lock(&locks[target]);
                if (options.stats)
                    ++round_relaxations;
            }
#pragma omp single
            result.relaxations += round_relaxations;
        }
    }
    for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        omp_destroy_lock(&locks[vertex]);
    return result;
}

// Bellman-Ford: odczyt z poprzedniej rundy, zapis do osobnego bufora.
Result bellman_ford_cpu(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;
    std::vector<Dist> next_distances(graph.n, INF);

    for (Vertex round = 0; round + 1 < graph.n; ++round)
    {
        bool changed = false;
        ++result.rounds;

        for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        {
            Dist best_distance = result.distances[vertex];

            // Wariant pull: przegladamy krawedzie WCHODZACE do vertex.
            for (Offset edge = graph.inrow[vertex]; edge < graph.inrow[vertex + 1]; ++edge)
            {
                Vertex predecessor = graph.incol[edge];
                Dist candidate = add_distance(result.distances[predecessor], graph.inweight[edge]);

                if (candidate < best_distance)
                {
                    best_distance = candidate;
                }

                if (options.stats)
                {
                    ++result.relaxations;
                }
            }

            next_distances[vertex] = best_distance;

            if (best_distance != result.distances[vertex])
            {
                changed = true;
            }
        }

        result.distances.swap(next_distances);

        if (!changed)
        {
            break;
        }
    }

    return result;
}

// Relaksacja lekkich albo ciezkich krawedzi wybranego zbioru wierzcholkow.
// Czytamy stare odleglosci; poprawy trafiaja do next_distances.
void relax_delta_edges_cpu(const Graph& graph, const std::vector<Dist>& distances,
                           std::vector<Dist>& next_distances, const std::vector<bool>& selected,
                           bool light_edges, const Options& options, Result& result)
{
    for (Vertex vertex = 0; vertex < graph.n; ++vertex)
    {
        if (!selected[vertex])
        {
            continue;
        }

        for (Offset edge = graph.row[vertex]; edge < graph.row[vertex + 1]; ++edge)
        {
            bool is_light = graph.weight[edge] <= options.delta;

            if (is_light != light_edges)
            {
                continue;
            }

            Vertex neighbour = graph.col[edge];
            Dist candidate = add_distance(distances[vertex], graph.weight[edge]);

            if (candidate < next_distances[neighbour])
            {
                next_distances[neighbour] = candidate;
            }

            if (options.stats)
            {
                ++result.relaxations;
            }
        }
    }
}

Result delta_stepping_cpu(const Graph& graph, Vertex source, const Options& options)
{
    Result result;
    result.distances.assign(graph.n, INF);
    result.distances[source] = 0;

    // pending: czeka na przetworzenie; active: biezaca lekka faza;
    // members: wystapil w dowolnej fazie aktualnego kubelka.
    std::vector<bool> pending(graph.n, false);
    std::vector<bool> active(graph.n, false);
    std::vector<bool> members(graph.n, false);
    std::vector<Dist> next_distances(graph.n, INF);
    pending[source] = true;

    while (true)
    {
        Dist bucket_index = INF;

        for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        {
            if (pending[vertex])
            {
                Dist index = result.distances[vertex] / options.delta;
                bucket_index = std::min(bucket_index, index);
            }
        }

        if (bucket_index == INF)
        {
            break;
        }

        ++result.buckets;
        std::fill(members.begin(), members.end(), false);

        // Lekkie krawedzie moga ponownie wypelnic ten sam kubelek.
        while (true)
        {
            bool has_active_vertices = false;

            for (Vertex vertex = 0; vertex < graph.n; ++vertex)
            {
                active[vertex] =
                    pending[vertex] && result.distances[vertex] / options.delta == bucket_index;

                if (active[vertex])
                {
                    pending[vertex] = false;
                    members[vertex] = true;
                    has_active_vertices = true;
                }
            }

            if (!has_active_vertices)
            {
                break;
            }

            ++result.rounds;
            next_distances = result.distances;
            relax_delta_edges_cpu(graph, result.distances, next_distances, active, true, options,
                                  result);

            for (Vertex vertex = 0; vertex < graph.n; ++vertex)
            {
                if (next_distances[vertex] < result.distances[vertex])
                {
                    pending[vertex] = true;
                }
            }

            result.distances.swap(next_distances);
        }

        // Ciezkie krawedzie dopiero po zamknieciu wszystkich lekkich faz.
        next_distances = result.distances;
        relax_delta_edges_cpu(graph, result.distances, next_distances, members, false, options,
                              result);

        for (Vertex vertex = 0; vertex < graph.n; ++vertex)
        {
            if (next_distances[vertex] < result.distances[vertex])
            {
                pending[vertex] = true;
            }
        }

        result.distances.swap(next_distances);
    }

    return result;
}

// Wspolne wywolanie dla pomiarow i testow.
Result run_cpu(const Graph& graph, Vertex source, Algorithm algorithm, const Options& options,
               bool use_heap)
{
    if (source >= graph.n || options.delta == 0 || options.delta >= INF ||
        options.cpu_threads < 1 || options.cpu_threads > 256 ||
        graph.n > static_cast<Vertex>(std::numeric_limits<int>::max()))
    {
        throw std::runtime_error("Invalid source or delta.");
    }

    Clock::time_point start = Clock::now();
    Result result;

    switch (algorithm)
    {
    case Algorithm::DijkstraMin:
        if (use_heap)
        {
            result = dijkstra_cpu_heap(graph, source, options);
        }
        else
        {
            result = dijkstra_cpu_parallel_min(graph, source, options);
        }
        break;
    case Algorithm::DijkstraRelax:
        if (use_heap)
        {
            result = dijkstra_cpu_heap(graph, source, options);
        }
        else
        {
            result = dijkstra_cpu_parallel_relax(graph, source, options);
        }
        break;
    case Algorithm::DijkstraBoth:
        result = use_heap ? dijkstra_cpu_heap(graph, source, options)
                          : dijkstra_cpu_parallel_both(graph, source, options);
        break;
    case Algorithm::BellmanFord:
        result = bellman_ford_cpu(graph, source, options);
        break;
    case Algorithm::Delta:
        result = delta_stepping_cpu(graph, source, options);
        break;
    }

    result.solve_ms = elapsed(start, Clock::now());
    result.total_ms = result.solve_ms;
    return result;
}

void verify(const std::vector<Dist>& expected, const std::vector<Dist>& actual,
            const std::string& label)
{
    if (expected.size() != actual.size())
    {
        throw std::runtime_error(label + ": different result sizes.");
    }

    for (std::size_t vertex = 0; vertex < expected.size(); ++vertex)
    {
        if (expected[vertex] != actual[vertex])
        {
            throw std::runtime_error(label + ": incorrect distance at vertex " +
                                     std::to_string(vertex));
        }
    }
}

std::string algorithm_name(Algorithm algorithm)
{
    switch (algorithm)
    {
    case Algorithm::DijkstraMin:
        return "dijkstra-min";
    case Algorithm::DijkstraRelax:
        return "dijkstra-relax";
    case Algorithm::DijkstraBoth:
        return "dijkstra-both";
    case Algorithm::BellmanFord:
        return "bellman-ford";
    case Algorithm::Delta:
        return "delta";
    }
    return "unknown";
}

std::string mode_name(Mode mode)
{
    switch (mode)
    {
    case Mode::Cpu:
        return "cpu";
    case Mode::Hybrid:
        return "cpu+gpu";
    case Mode::Gpu:
        return "gpu";
    }
    return "unknown";
}

bool is_dijkstra(Algorithm algorithm)
{
    return algorithm == Algorithm::DijkstraMin || algorithm == Algorithm::DijkstraRelax ||
           algorithm == Algorithm::DijkstraBoth;
}

} // namespace sssp
