#include "wspolne.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace sssp
{

double median(std::vector<double> values)
{
    if (values.empty())
    {
        throw std::runtime_error("Brak pomiarow do obliczenia mediany.");
    }

    std::sort(values.begin(), values.end());
    std::size_t middle = values.size() / 2;

    if (values.size() % 2 == 0)
    {
        return (values[middle - 1] + values[middle]) / 2.0;
    }

    return values[middle];
}

// Zwykly wybor CPU albo CUDA. Brak parsera trybow i zewnetrznych konfiguracji.
Result run_variant(const Graph& graph, Vertex source, Algorithm algorithm, Mode mode,
                   const Options& options)
{
    if (mode == Mode::Cpu)
    {
        return run_cpu(graph, source, algorithm, options);
    }

    return run_cuda(graph, source, algorithm, mode, options);
}

Launch tune_configuration(Algorithm algorithm, const Options& options, std::ostream& tuning_csv)
{
    std::vector<Graph> training_graphs;
    std::vector<Launch> candidates;

    if (is_dijkstra(algorithm))
    {
        training_graphs.push_back(random_graph(128, 12, 900001));
        training_graphs.push_back(random_graph(256, 20, 900002));
        candidates = {{256, 0}, {64, 0}, {128, 0}, {512, 0}};
    }
    else
    {
        training_graphs.push_back(random_graph(8192, 12, 900001));
        training_graphs.push_back(random_graph(32768, 20, 900002));
        candidates = {{256, 0}, {128, 2}, {128, 4}, {256, 2}, {256, 4}, {512, 2}, {512, 4}};
    }

    std::vector<std::vector<Dist>> references;
    for (const Graph& graph : training_graphs)
    {
        Result reference = run_cpu(graph, 0, Algorithm::DijkstraMin, options, true);
        references.push_back(reference.distances);
    }

    std::cout << "Strojenie: " << algorithm_name(algorithm)
              << " (oddzielne grafy syntetyczne)...\n";

    double best_score = std::numeric_limits<double>::infinity();
    Launch best_configuration;

    for (const Launch& configuration : candidates)
    {
        Options candidate_options = options;
        candidate_options.launch = configuration;
        candidate_options.stats = false;
        double score = 0.0;

        for (std::size_t graph_index = 0; graph_index < training_graphs.size(); ++graph_index)
        {
            const Graph& graph = training_graphs[graph_index];
            const std::vector<Dist>& reference = references[graph_index];

            Result warmup = run_cuda(graph, 0, algorithm, Mode::Gpu, candidate_options);
            verify(reference, warmup.distances, "strojenie - rozgrzewka");

            std::vector<double> times;
            for (unsigned repetition = 0; repetition < 3; ++repetition)
            {
                Result result = run_cuda(graph, 0, algorithm, Mode::Gpu, candidate_options);
                verify(reference, result.distances, "strojenie");
                times.push_back(result.solve_ms);
            }

            double median_time = median(times);
            score += median_time;

            tuning_csv << algorithm_name(algorithm) << ',' << graph.n << ',' << configuration.block
                       << ',' << configuration.grid_mult << ',' << median_time << '\n';
        }

        if (score < best_score)
        {
            best_score = score;
            best_configuration = configuration;
        }
    }

    std::cout << "  block=" << best_configuration.block
              << ", grid_mult=" << best_configuration.grid_mult << '\n';
    return best_configuration;
}

void print_benchmark(const Graph& graph, Vertex source, Algorithm algorithm, Mode mode,
                     const Options& options, unsigned repetitions,
                     const std::vector<Dist>& reference, std::ostream& summary_csv,
                     std::ostream& raw_csv)
{
    if (repetitions == 0)
    {
        throw std::runtime_error("Liczba powtorzen musi byc dodatnia.");
    }

    Options timed_options = options;
    timed_options.stats = false;

    std::string label = mode_name(mode);
    // Rozgrzewka i sprawdzenie wyniku sa poza zapisywanymi pomiarami.
    Result warmup = run_variant(graph, source, algorithm, mode, timed_options);
    verify(reference, warmup.distances, label);

    std::vector<double> total_times;
    std::vector<double> solve_times;

    for (unsigned repetition = 0; repetition < repetitions; ++repetition)
    {
        Result result = run_variant(graph, source, algorithm, mode, timed_options);
        verify(reference, result.distances, label);

        total_times.push_back(result.total_ms);
        solve_times.push_back(result.solve_ms);

        raw_csv << std::setprecision(10) << algorithm_name(algorithm) << ',' << label << ','
                << repetition << ',' << result.total_ms << ',' << result.solve_ms << ",true\n";
    }

    // Liczniki wlaczamy w osobnym przebiegu, aby nie zaburzaly czasow.
    Options diagnostic_options = options;
    diagnostic_options.stats = true;
    Result diagnostic = run_variant(graph, source, algorithm, mode, diagnostic_options);
    verify(reference, diagnostic.distances, label);

    double total_median = median(total_times);
    double solve_median = median(solve_times);
    int block = 0;
    int grid = 0;

    if (mode != Mode::Cpu)
    {
        block = options.launch.block;
        grid = cuda_effective_grid(graph.n, options.launch);
    }

    std::cout << std::left << std::fixed << std::setprecision(4) << std::setw(22)
              << algorithm_name(algorithm) << std::setw(16) << label << std::setw(16)
              << total_median << std::setw(16) << solve_median << "OK\n";

    summary_csv << std::setprecision(10) << algorithm_name(algorithm) << ',' << label << ','
                << total_median << ',' << solve_median << ',' << block << ',' << grid << ','
                << (mode == Mode::Cpu      ? diagnostic.cpu_threads_used
                    : mode == Mode::Hybrid ? 1
                                           : 0)
                << ',' << diagnostic.rounds << ',' << diagnostic.buckets << ','
                << diagnostic.relaxations << ",true\n";
}

} // namespace sssp
