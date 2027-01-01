#include "dijkstra_in.h"
#include <stdexcept>

namespace sssp
{
std::vector<Dist> in_minimum_weights(const Graph& graph)
{
    std::vector<Dist> minimum(graph.n, INF);
    for (Vertex v = 0; v < graph.n; ++v)
    {
        if (graph.inrow[v] != graph.inrow[v + 1])
        {
            // Redukcja wag 32-bitowych; zapis wyniku 64-bitowego tylko raz na wierzcholek.
            const auto first = graph.inweight.begin() + graph.inrow[v];
            const auto last = graph.inweight.begin() + graph.inrow[v + 1];
            minimum[v] = static_cast<Dist>(*std::min_element(first, last));
        }
    }
    return minimum;
}

std::vector<Dist> in_minimum_outgoing_weights(const Graph& graph)
{
    std::vector<Dist> minimum(graph.n, INF);
    for (Vertex u = 0; u < graph.n; ++u)
    {
        if (graph.row[u] != graph.row[u + 1])
        {
            const auto first = graph.weight.begin() + graph.row[u];
            const auto last = graph.weight.begin() + graph.row[u + 1];
            minimum[u] = static_cast<Dist>(*std::min_element(first, last));
        }
    }
    return minimum;
}

// Pozwala wyliczac pozycje wagi bez przesylania row/col na GPU.
// Nie zakladamy symetrii wag; sprawdzamy pelny, uporzadkowany graf bez petli.
bool has_complete_ordered_csr(const Graph& graph)
{
    if (!graph.n || graph.row.size() != static_cast<size_t>(graph.n) + 1)
        return false;
    const Offset degree = graph.n - 1;
    const Offset edges = static_cast<Offset>(graph.n) * degree;
    if (graph.col.size() != edges || graph.weight.size() != edges || graph.row[graph.n] != edges)
        return false;
    for (Vertex u = 0; u < graph.n; ++u)
    {
        const Offset begin = static_cast<Offset>(u) * degree;
        if (graph.row[u] != begin)
            return false;
        for (Vertex index = 0; index < degree; ++index)
        {
            const Vertex expected = index < u ? index : index + 1;
            if (graph.col[begin + index] != expected)
                return false;
        }
    }
    return true;
}

// Jedna waga dla pary u < v, w kolejnosci gornego trojkata bez przekatnej.
// Graf z roznymi wagami u->v i v->u musi zachowac ogolna reprezentacje.
bool pack_symmetric_complete_weights(const Graph& graph, std::vector<Weight>& packed)
{
    packed.clear();
    if (!has_complete_ordered_csr(graph))
        return false;
    const Offset pairs = static_cast<Offset>(graph.n) * (graph.n - 1) / 2;
    packed.resize(static_cast<size_t>(pairs));
    Offset index = 0;
    for (Vertex u = 0; u < graph.n; ++u)
    {
        for (Vertex v = u + 1; v < graph.n; ++v)
        {
            const Weight forward = graph.weight[graph.row[u] + v - 1];
            const Weight backward = graph.weight[graph.row[v] + u];
            if (forward != backward)
            {
                packed.clear();
                return false;
            }
            packed[index++] = forward;
        }
    }
    return true;
}

InResult dijkstra_inout_cpu(const Graph& graph, Vertex source, bool diagnostic)
{
    if (source >= graph.n)
        throw std::runtime_error("IN: source outside graph.");
    const auto start = Clock::now();
    InResult result;
    {
        const auto minimum_incoming = in_minimum_weights(graph);
        const auto minimum_outgoing = in_minimum_outgoing_weights(graph);
        result.preprocessing_ms = elapsed(start, Clock::now());
        auto& distances = result.timing.distances;
        distances.assign(graph.n, INF);
        distances[source] = 0;
        std::vector<unsigned char> settled(graph.n, 0);
        std::vector<Vertex> selected;
        selected.reserve(graph.n);
        if (diagnostic)
            result.groups.reserve(graph.n);
        const auto setup_end = Clock::now();
        result.timing.setup_ms = elapsed(start, setup_end);
        while (true)
        {
            Dist minimum = INF;
            Dist outgoing_bound = INF;
            for (Vertex v = 0; v < graph.n; ++v)
            {
                if (!settled[v])
                {
                    minimum = std::min(minimum, distances[v]);
                    if (distances[v] < INF && minimum_outgoing[v] < INF)
                    {
                        const Dist bound = distances[v] > INF - minimum_outgoing[v]
                                               ? INF : distances[v] + minimum_outgoing[v];
                        outgoing_bound = std::min(outgoing_bound, bound);
                    }
                }
            }
            if (minimum == INF)
                break;
            selected.clear();
            for (Vertex v = 0; v < graph.n; ++v)
            {
                // d[v] >= minimum: odejmowanie unika przepelnienia m + minIncoming.
                if (!settled[v] && distances[v] < INF &&
                    (distances[v] - minimum <= minimum_incoming[v] ||
                     distances[v] <= outgoing_bound))
                {
                    settled[v] = 1;
                    selected.push_back(v);
                }
            }
            if (diagnostic)
                result.groups.push_back(static_cast<Vertex>(selected.size()));
            ++result.timing.rounds;
            for (Vertex u : selected)
            {
                for (Offset edge = graph.row[u]; edge < graph.row[u + 1]; ++edge)
                {
                    Vertex v = graph.col[edge];
                    distances[v] = std::min(distances[v], add_distance(distances[u], graph.weight[edge]));
                    if (diagnostic)
                        ++result.timing.relaxations;
                }
            }
        }
        result.timing.solve_ms = elapsed(setup_end, Clock::now());
    } // Koszt przygotowania i zwalniania buforow nalezy do Total.
    result.timing.total_ms = elapsed(start, Clock::now());
    return result;
}
} // namespace sssp
