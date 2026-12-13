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

// USTAWIENIA EKSPERYMENTU. Zmieniasz je tutaj, przed kompilacja programu.
const Vertex SOURCE_VERTEX = 0; // 0 oznacza punkt nr 1 w pliku TSPLIB.
const unsigned REPETITIONS = 5; // Poza tym jest jedno uruchomienie rozgrzewkowe.
const int CPU_THREADS = 4;      // Tylko rownolegly etap obu wersji Dijkstry na CPU.
const Dist DELTA = 64;
const double CPU_SHARE = 0.20;                 // Czesc pracy CPU w hybrydzie Bellmana-Forda.
const std::string GRAPH_TOPOLOGY = "complete"; // "complete" albo "knn".
const unsigned NEIGHBOURS = 8;                 // Uzywane tylko dla "knn".

int run_program(int argc, char* argv[])
{
    try
    {
        // Testy sa opcjonalne: program.exe test.
        if (argc == 2 && std::string(argv[1]) == "test")
        {
            self_test(true);
            return 0;
        }

        if (argc > 2)
        {
            std::cerr << "Uruchom: program.exe [plik.tsp]\n";
            return 1;
        }

        std::string input_file = "gr666.tsp";
        if (argc == 2)
        {
            input_file = argv[1];
        }

        Graph graph = load_graph(input_file, GRAPH_TOPOLOGY, NEIGHBOURS);
        if (SOURCE_VERTEX >= graph.n)
        {
            throw std::runtime_error("Wierzcholek zrodlowy jest poza grafem.");
        }

        Options options;
        options.delta = DELTA;
        options.cpu_share = CPU_SHARE;
        options.cpu_threads = CPU_THREADS;

        std::cout << "Najkrotsze sciezki: Dijkstra, Bellman-Ford, Delta-stepping\n";
        std::cout << "Graf: " << graph.name << ", wierzcholki: " << graph.n
                  << ", luki: " << graph.m() << '\n';
        std::cout << "Zrodlo: " << SOURCE_VERTEX << ", delta: " << DELTA
                  << ", liczba pomiarow: " << REPETITIONS << ", watki CPU Dijkstry: " << CPU_THREADS
                  << "\n\n";

        // Obliczamy wzorcowa tablice odleglosci. Kazdy wariant bedzie z nia porownany.
        Result reference_result =
            run_cpu(graph, SOURCE_VERTEX, Algorithm::DijkstraMin, options, true);

        std::string gpu_error;
        bool gpu_available = cuda_available(gpu_error);
        if (gpu_available)
        {
            std::cout << "GPU: " << cuda_identity() << "\n\n";
        }
        else
        {
            std::cout << "GPU niedostepne: " << gpu_error << '\n';
            std::cout << "Wykonuje tylko wersje CPU.\n\n";
        }

        // Dwie wersje Dijkstry sa osobnymi pozycjami eksperymentu.
        const Algorithm algorithms[] = {Algorithm::DijkstraMin, Algorithm::DijkstraRelax,
                                        Algorithm::BellmanFord, Algorithm::Delta};
        const unsigned ALGORITHM_COUNT = 4;

        // Kazda wersja ma wlasne strojenie na niezaleznych grafach.
        Launch tuned_configurations[ALGORITHM_COUNT];
        std::ofstream tuning_csv("strojenie.csv");
        if (!tuning_csv)
        {
            throw std::runtime_error("Nie mozna zapisac strojenie.csv.");
        }
        tuning_csv << "algorytm,wierzcholki,block,grid_mult,mediana_solve_ms\n";

        if (gpu_available)
        {
            for (unsigned index = 0; index < ALGORITHM_COUNT; ++index)
            {
                tuned_configurations[index] =
                    tune_configuration(algorithms[index], options, tuning_csv);
            }
        }

        std::ofstream summary_csv("wyniki.csv");
        std::ofstream raw_csv("pomiary.csv");
        if (!summary_csv || !raw_csv)
        {
            throw std::runtime_error("Nie mozna zapisac plikow z wynikami.");
        }

        summary_csv << "algorytm,wariant,mediana_total_ms,mediana_solve_ms,"
                    << "block,effective_grid,cpu_threads,rundy,kubelki,relaksacje,poprawny\n";
        raw_csv << "algorytm,wariant,powtorzenie,total_ms,solve_ms,poprawny\n";

        std::cout << "\nDijkstra-min: rownolegle minimum, sekwencyjna relaksacja.\n"
                  << "Dijkstra-relax: sekwencyjne minimum, rownolegla relaksacja.\n\n";
        std::cout << std::left << std::setw(22) << "Algorytm / wersja" << std::setw(16) << "Wariant"
                  << std::setw(16) << "Caly czas [ms]" << std::setw(16) << "Solve [ms]"
                  << "Wynik\n";
        std::cout << std::string(78, '-') << '\n';

        // Kopiec jest tylko wzorcem poprawnosci, nie dodatkowym wierszem tabeli.
        for (unsigned index = 0; index < ALGORITHM_COUNT; ++index)
        {
            Algorithm algorithm = algorithms[index];

            print_benchmark(graph, SOURCE_VERTEX, algorithm, Mode::Cpu, options, REPETITIONS,
                            reference_result.distances, summary_csv, raw_csv);

            if (!gpu_available)
            {
                continue;
            }

            print_benchmark(graph, SOURCE_VERTEX, algorithm, Mode::Hybrid, options, REPETITIONS,
                            reference_result.distances, summary_csv, raw_csv);
            print_benchmark(graph, SOURCE_VERTEX, algorithm, Mode::Gpu, options, REPETITIONS,
                            reference_result.distances, summary_csv, raw_csv);

            Options tuned_options = options;
            tuned_options.launch = tuned_configurations[index];
            print_benchmark(graph, SOURCE_VERTEX, algorithm, Mode::Tuned, tuned_options,
                            REPETITIONS, reference_result.distances, summary_csv, raw_csv);
        }

        if (!summary_csv || !raw_csv || !tuning_csv)
        {
            throw std::runtime_error("Blad zapisu wynikow.");
        }

        std::cout << "\nZapisano wyniki.csv, pomiary.csv oraz strojenie.csv.\n";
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
