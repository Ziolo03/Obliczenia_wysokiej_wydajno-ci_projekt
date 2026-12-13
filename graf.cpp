#include "wspolne.h"
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace sssp
{
namespace
{
std::string trim(std::string s)
{
    auto b = s.find_first_not_of(" \t\r\n"), e = s.find_last_not_of(" \t\r\n");
    return b == std::string::npos ? "" : s.substr(b, e - b + 1);
}

Weight checked_weight(Dist w)
{
    if (w == 0 || w > std::numeric_limits<Weight>::max())
    {
        throw std::runtime_error("Edge weights must be positive 32-bit integers; zero distances "
                                 "are rejected, not modified.");
    }
    return static_cast<Weight>(w);
}
} // namespace

// Budowa obu kierunkow CSR z jednej listy krawedzi.
Graph make_graph(Vertex n, const std::vector<Edge>& edges, const std::string& name)
{
    if (!n)
    {
        throw std::runtime_error("Graph must contain at least one vertex.");
    }
    Graph g;
    g.n = n;
    g.name = name;
    g.row.assign(static_cast<size_t>(n) + 1, 0);
    g.inrow = g.row;
    for (auto e : edges)
    {
        if (e.u >= n || e.v >= n || !e.w)
        {
            throw std::runtime_error("Invalid endpoint or nonpositive weight.");
        }
        ++g.row[e.u + 1];
        ++g.inrow[e.v + 1];
    }
    std::partial_sum(g.row.begin(), g.row.end(), g.row.begin());
    std::partial_sum(g.inrow.begin(), g.inrow.end(), g.inrow.begin());
    g.col.resize(edges.size());
    g.weight.resize(edges.size());
    g.incol.resize(edges.size());
    g.inweight.resize(edges.size());
    auto out = g.row, in = g.inrow;
    for (auto e : edges)
    {
        auto i = out[e.u]++, j = in[e.v]++;
        g.col[i] = e.v;
        g.weight[i] = e.w;
        g.incol[j] = e.u;
        g.inweight[j] = e.w;
    }
    return g;
}

// Wagi zgodne z metryka z naglowka TSPLIB; GEO to stopnie i minuty.
Dist tsplib_distance(const Point& a, const Point& b, const std::string& type)
{
    double dx = a.x - b.x, dy = a.y - b.y, d = 0;
    if (type == "GEO")
    {
        auto rad = [](double x)
        {
            double deg = std::trunc(x);
            return 3.141592 * (deg + 5.0 * (x - deg) / 3.0) / 180.0;
        };
        double x1 = rad(a.x), y1 = rad(a.y), x2 = rad(b.x), y2 = rad(b.y);
        double q1 = std::cos(y1 - y2), q2 = std::cos(x1 - x2), q3 = std::cos(x1 + x2);
        d = std::floor(6378.388 *
                           std::acos(std::clamp(0.5 * ((1 + q1) * q2 - (1 - q1) * q3), -1.0, 1.0)) +
                       1.0);
    }
    else if (type == "EUC_2D")
    {
        d = std::floor(std::hypot(dx, dy) + 0.5);
    }
    else if (type == "CEIL_2D")
    {
        d = std::ceil(std::hypot(dx, dy));
    }
    else if (type == "ATT")
    {
        double r = std::sqrt((dx * dx + dy * dy) / 10.0);
        d = std::floor(r + 0.5);
        if (d < r)
        {
            ++d;
        }
    }
    else
    {
        throw std::runtime_error("Supported TSPLIB metrics: GEO, EUC_2D, CEIL_2D, ATT. Received: " +
                                 type);
    }
    if (!std::isfinite(d) || d < 0 || d > std::numeric_limits<Weight>::max())
    {
        throw std::runtime_error("Invalid or oversized TSPLIB distance.");
    }
    return static_cast<Dist>(d);
}

// Wczytanie danych i utworzenie grafu; nie jest czescia pomiaru algorytmow.
Graph load_graph(const std::string& file, const std::string& topology, unsigned k)
{
    std::ifstream f(file);
    if (!f)
    {
        throw std::runtime_error("Cannot open input: " + file);
    }
    std::string line, first;
    while (std::getline(f, line))
    {
        first = trim(line);
        if (!first.empty() && first[0] != '#')
        {
            break;
        }
    }
    if (first.empty())
    {
        throw std::runtime_error("Empty input.");
    }
    f.clear();
    f.seekg(0);
    // Edge-list format: N M followed by M directed arcs, zero-based endpoints.
    if (first[0] >= '0' && first[0] <= '9')
    {
        if (topology != "complete")
        {
            throw std::runtime_error(
                "Topology transformation is only available for TSPLIB coordinates.");
        }
        std::uint64_t nn, mm;
        std::istringstream h(first);
        std::string extra;
        if (!(h >> nn >> mm) || h >> extra || !nn || nn > std::numeric_limits<Vertex>::max())
        {
            throw std::runtime_error("Invalid N M header.");
        }
        std::vector<Edge> edges;
        std::getline(f, line); // consume header from original stream (comments handled below)
        f.clear();
        f.seekg(0);
        bool header = false;
        while (std::getline(f, line))
        {
            line = trim(line);
            if (line.empty() || line[0] == '#')
            {
                continue;
            }
            if (!header)
            {
                header = true;
                continue;
            }
            std::istringstream s(line);
            std::uint64_t u, v, w;
            if (!(s >> u >> v >> w) || s >> extra || u >= nn || v >= nn)
            {
                throw std::runtime_error("Invalid edge-list row.");
            }
            edges.push_back({static_cast<Vertex>(u), static_cast<Vertex>(v), checked_weight(w)});
        }
        if (edges.size() != mm)
        {
            throw std::runtime_error("Edge count differs from header.");
        }
        auto g = make_graph(static_cast<Vertex>(nn), edges, file);
        g.provenance = "directed-edge-list";
        return g;
    }
    Vertex n = 0;
    std::string name = file, type, problem;
    std::vector<Point> pts;
    std::vector<bool> seen;
    bool coords = false;
    size_t count = 0;
    while (std::getline(f, line))
    {
        line = trim(line);
        if (line.empty())
        {
            continue;
        }
        if (line == "EOF")
        {
            break;
        }
        if (line == "NODE_COORD_SECTION")
        {
            if (!n || coords)
            {
                throw std::runtime_error("Missing DIMENSION or duplicate coordinate section.");
            }
            pts.resize(n);
            seen.assign(n, false);
            coords = true;
            continue;
        }
        if (coords)
        {
            std::istringstream s(line);
            std::uint64_t id;
            Point p;
            std::string extra;
            if (!(s >> id >> p.x >> p.y) || s >> extra || id < 1 || id > n || !std::isfinite(p.x) ||
                !std::isfinite(p.y) || seen[id - 1])
            {
                throw std::runtime_error("Invalid/duplicate coordinate row.");
            }
            if (type == "GEO" && (std::abs(p.x) > 90 || std::abs(p.y) > 180 ||
                                  std::abs(p.x - std::trunc(p.x)) >= 0.60 ||
                                  std::abs(p.y - std::trunc(p.y)) >= 0.60))
            {
                throw std::runtime_error("Invalid GEO DDD.MM coordinate.");
            }
            pts[id - 1] = p;
            seen[id - 1] = true;
            ++count;
            continue;
        }
        auto pos = line.find(':');
        if (pos == std::string::npos)
        {
            continue;
        }
        auto key = trim(line.substr(0, pos)), value = trim(line.substr(pos + 1));
        if (key == "NAME")
        {
            name = value;
        }
        else if (key == "TYPE")
        {
            problem = value;
        }
        else if (key == "DIMENSION")
        {
            auto x = std::stoull(value);
            if (!x || x > std::numeric_limits<Vertex>::max())
            {
                throw std::runtime_error("Invalid DIMENSION.");
            }
            n = static_cast<Vertex>(x);
        }
        else if (key == "EDGE_WEIGHT_TYPE")
        {
            type = value;
        }
    }
    if (problem != "TSP" || !coords || count != n)
    {
        throw std::runtime_error("Expected a complete TYPE TSP coordinate instance.");
    }
    if (type != "GEO" && type != "EUC_2D" && type != "CEIL_2D" && type != "ATT")
    {
        throw std::runtime_error("Unsupported EDGE_WEIGHT_TYPE: " + type);
    }
    auto distance = [&](Vertex a, Vertex b)
    { return checked_weight(tsplib_distance(pts[a], pts[b], type)); };
    std::vector<Edge> edges;
    if (topology == "complete")
    {
        if (static_cast<unsigned long long>(n) * (n - 1) > 100000000ULL)
        {
            throw std::runtime_error(
                "Complete graph exceeds 100M arcs. Choose --topology knn or a smaller input.");
        }
        edges.reserve(static_cast<size_t>(n) * (n - 1));
        for (Vertex u = 0; u < n; ++u)
        {
            for (Vertex v = u + 1; v < n; ++v)
            {
                auto w = distance(u, v);
                edges.push_back({u, v, w});
                edges.push_back({v, u, w});
            }
        }
    }
    else if (topology == "knn")
    {
        if (!k)
        {
            throw std::runtime_error("--k must be positive.");
        }
        std::set<std::pair<Vertex, Vertex>> pairs;
        auto insert = [&](Vertex a, Vertex b)
        {
            if (a > b)
            {
                std::swap(a, b);
            }
            pairs.emplace(a, b);
        };
        for (Vertex u = 0; u < n; ++u)
        {
            std::vector<std::pair<Weight, Vertex>> candidates;
            for (Vertex v = 0; v < n; ++v)
            {
                if (v != u)
                {
                    candidates.emplace_back(distance(u, v), v);
                }
            }
            auto take = std::min<size_t>(k, candidates.size());
            std::partial_sort(candidates.begin(), candidates.begin() + take, candidates.end());
            for (size_t j = 0; j < take; ++j)
            {
                insert(u, candidates[j].second);
            }
        }
        // Dense Prim on the ORIGINAL complete distance graph: guarantees connectivity without
        // inventing coordinates.
        std::vector<Dist> best(n, INF);
        std::vector<Vertex> parent(n, 0);
        std::vector<bool> used(n, false);
        best[0] = 0;
        for (Vertex iter = 0; iter < n; ++iter)
        {
            Vertex u = n;
            for (Vertex v = 0; v < n; ++v)
            {
                if (!used[v] && (u == n || best[v] < best[u]))
                {
                    u = v;
                }
            }
            used[u] = true;
            if (iter)
            {
                insert(u, parent[u]);
            }
            for (Vertex v = 0; v < n; ++v)
            {
                if (!used[v])
                {
                    auto w = distance(u, v);
                    if (w < best[v])
                    {
                        best[v] = w;
                        parent[v] = u;
                    }
                }
            }
        }
        for (auto p : pairs)
        {
            auto w = distance(p.first, p.second);
            edges.push_back({p.first, p.second, w});
            edges.push_back({p.second, p.first, w});
        }
    }
    else
    {
        throw std::runtime_error("--topology must be complete or knn.");
    }
    auto g = make_graph(n, edges, name);
    g.points = std::move(pts);
    g.provenance = "TSPLIB:" + type + ":" + topology +
                   (topology == "knn" ? ":k=" + std::to_string(k) + ":MST" : "");
    return g;
}

// Generator uzywany do testow i strojenia, oddzielnie od badanego gr202.
Graph random_graph(Vertex n, unsigned degree, std::uint64_t seed)
{
    if (!n)
    {
        throw std::runtime_error("Random graph must be nonempty.");
    }
    std::mt19937_64 rng(seed);
    std::vector<Edge> edges;
    for (Vertex u = 0; u < n; ++u)
    {
        std::unordered_set<Vertex> targets;
        if (n > 1)
        {
            targets.insert((u + 1) % n);
        }
        auto wanted = std::min<std::uint64_t>(degree, n - 1);
        while (targets.size() < wanted)
        {
            auto v = static_cast<Vertex>(rng() % n);
            if (v != u)
            {
                targets.insert(v);
            }
        }
        // Stable ordering makes the generated CSR reproducible across standard library
        // implementations.
        std::vector<Vertex> sorted(targets.begin(), targets.end());
        std::sort(sorted.begin(), sorted.end());
        for (auto v : sorted)
        {
            edges.push_back({u, v, static_cast<Weight>(1 + rng() % 1000)});
        }
    }
    auto g =
        make_graph(n, edges, "synthetic_" + std::to_string(n) + "_seed_" + std::to_string(seed));
    g.provenance = "synthetic-not-TSPLIB";
    return g;
}
} // namespace sssp
