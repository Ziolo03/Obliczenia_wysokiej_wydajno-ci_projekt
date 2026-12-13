#include "wspolne.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

using namespace sssp;

const Vertex SOURCE_VERTEX = 0;
const unsigned REPETITIONS = 5;
const int CPU_THREADS = 4;
const Dist DELTA = 64;

// Pierwsza iteracja projektu: dane, CPU i sprawdzanie poprawnosci.
int run_program(int argc, char* argv[])
{
    try
    {
        if (argc == 2 && std::string(argv[1]) == "test")
        {
            self_test(false);
            return 0;
        }
        if (argc > 2)
        {
            throw std::runtime_error("Uruchom: program.exe [plik.tsp]");
        }

        std::string input_file = argc == 2 ? argv[1] : "gr666.tsp";
        Graph graph = load_graph(input_file, "complete", 8);
        if (SOURCE_VERTEX >= graph.n)
        {
            throw std::runtime_error("Zrodlo jest poza grafem.");
        }

        Options options;
        options.delta = DELTA;
        options.cpu_threads = CPU_THREADS;
        Result reference = run_cpu(graph, SOURCE_VERTEX, Algorithm::DijkstraMin, options, true);

        std::ofstream summary("wyniki_cpu.csv");
        std::ofstream raw("pomiary_cpu.csv");
        if (!summary || !raw)
        {
            throw std::runtime_error("Nie mozna zapisac wynikow.");
        }
        summary << "algorytm,mediana_total_ms,cpu_threads,poprawny\n";
        raw << "algorytm,powtorzenie,total_ms,poprawny\n";
        std::cout << "Etap CPU. Graf: " << graph.name << ", N=" << graph.n << ", luki=" << graph.m()
                  << '\n';

        const Algorithm algorithms[] = {Algorithm::DijkstraMin, Algorithm::DijkstraRelax,
                                        Algorithm::BellmanFord, Algorithm::Delta};

        for (Algorithm algorithm : algorithms)
        {
            Result warmup = run_cpu(graph, SOURCE_VERTEX, algorithm, options);
            verify(reference.distances, warmup.distances, "rozgrzewka CPU");
            std::vector<double> times;
            int threads_used = 1;

            for (unsigned repetition = 0; repetition < REPETITIONS; ++repetition)
            {
                Result result = run_cpu(graph, SOURCE_VERTEX, algorithm, options);
                verify(reference.distances, result.distances, algorithm_name(algorithm));
                times.push_back(result.total_ms);
                threads_used = result.cpu_threads_used;
                raw << std::setprecision(10) << algorithm_name(algorithm) << ',' << repetition
                    << ',' << result.total_ms << ",true\n";
            }
            std::sort(times.begin(), times.end());
            double median = times[times.size() / 2];
            std::cout << std::left << std::setw(22) << algorithm_name(algorithm) << std::fixed
                      << std::setprecision(4) << median << " ms; OK\n";
            summary << std::setprecision(10) << algorithm_name(algorithm) << ',' << median << ','
                    << threads_used << ",true\n";
        }
        if (!summary || !raw)
        {
            throw std::runtime_error("Blad zapisu wynikow.");
        }
        std::cout << "Zapisano wyniki_cpu.csv i pomiary_cpu.csv.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Blad: " << error.what() << '\n';
        return 1;
    }
}

// Przy dwukliku Windows tworzy dla programu osobna konsole.
// Czekamy tylko wtedy, gdy jestesmy jej jedynym procesem.
// Przy uruchomieniu z PowerShella/CMD terminal nalezy tez do powloki,
// wiec program konczy sie normalnie i nie blokuje kolejnych polecen.
void wait_before_closing_console()
{
#ifdef _WIN32
    DWORD console_processes[2];
    DWORD process_count = GetConsoleProcessList(console_processes, 2);

    if (process_count == 1)
    {
        std::cout << "\nNacisnij Enter, aby zamknac program..." << std::flush;
        std::cin.get();
    }
#endif
}

int main(int argc, char* argv[])
{
    int exit_code = run_program(argc, argv);
    wait_before_closing_console();
    return exit_code;
}
