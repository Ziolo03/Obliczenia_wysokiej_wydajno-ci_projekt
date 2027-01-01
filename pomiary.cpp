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
        grid = diagnostic.gpu_grid_used > 0 ? diagnostic.gpu_grid_used
             : algorithm == Algorithm::Dijkstra && mode == Mode::Gpu ? 1
             : cuda_effective_grid(graph.n, options.launch);
    }

    std::cout << std::left << std::fixed << std::setprecision(4) << std::setw(22)
              << algorithm_name(algorithm) << std::setw(16) << label << std::setw(16)
              << total_median << std::setw(16) << solve_median << "OK\n";

    summary_csv << std::setprecision(10) << algorithm_name(algorithm) << ',' << label << ','
                << total_median << ',' << solve_median << ',' << block << ',' << grid << ','
                << (mode == Mode::Cpu      ? diagnostic.cpu_threads_used
                    : mode == Mode::Hybrid ? diagnostic.cpu_threads_used
                                           : 0)
                << ',' << diagnostic.rounds << ',' << diagnostic.buckets << ','
                << diagnostic.relaxations << ",true\n";
}

} // namespace sssp
