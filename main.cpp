#include "wspolne.h"
#include "dijkstra_in.h"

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

Algorithm parse_algorithm(const std::string& name)
{
    if (name == "dijkstra-min")
        return Algorithm::DijkstraMin;
    if (name == "dijkstra-relax")
        return Algorithm::DijkstraRelax;
    if (name == "dijkstra-both")
        return Algorithm::DijkstraBoth;
    if (name == "bellman-ford")
        return Algorithm::BellmanFord;
    if (name == "delta")
        return Algorithm::Delta;
    throw std::runtime_error("Nieznany algorytm: " + name);
}

// CPU wymaga wielu wykonan: pojedynczy przebieg jest zbyt krotki
// dla profilera probkujacego. Nie zmieniamy samego algorytmu.
int run_cpu_profile(int argc, char* argv[])
{
    if (argc < 3 || argc > 5)
        throw std::runtime_error(
            "Uzycie: program.exe profil-cpu <algorytm> [plik.tsp [sekundy:1-60]]");

    Algorithm algorithm = parse_algorithm(argv[2]);
    unsigned seconds = 10;
    if (argc == 5)
    {
        std::string argument = argv[4];
        unsigned value = 0;
        if (argument.empty() || argument.size() > 2)
            throw std::runtime_error("Czas profilowania musi wynosic 1-60 sekund.");
        for (char digit : argument)
        {
            if (digit < '0' || digit > '9')
                throw std::runtime_error("Czas profilowania musi wynosic 1-60 sekund.");
            value = value * 10 + static_cast<unsigned>(digit - '0');
        }
        if (value < 1 || value > 60)
            throw std::runtime_error("Czas profilowania musi wynosic 1-60 sekund.");
        seconds = value;
    }

    Graph graph = load_graph(argc >= 4 ? argv[3] : "gr666.tsp", GRAPH_TOPOLOGY, NEIGHBOURS);
    Options options;
    options.delta = DELTA;
    options.cpu_threads = CPU_THREADS;
    Result reference = dijkstra_cpu_heap(graph, SOURCE_VERTEX, options);
    Result warmup = run_cpu(graph, SOURCE_VERTEX, algorithm, options);
    verify(reference.distances, warmup.distances, "Rozgrzewka CPU");

    std::cout << "Profil CPU: " << algorithm_name(algorithm) << ", n=" << graph.n
              << ", watki=" << warmup.cpu_threads_used << ", czas pracy >= " << seconds
              << " s\n";
    // uProf probkuje caly proces, takze przygotowanie i kontrole wynikow.
    // Raport funkcji pozwala odroznic te koszty od badanego algorytmu.
    std::cout << "Profilowanie calego procesu: bez --start-paused.\n" << std::flush;
    unsigned long long runs = 0;
    double work_ms = 0;
    while (work_ms < seconds * 1000.0)
    {
        auto start = Clock::now();
        Result result = run_cpu(graph, SOURCE_VERTEX, algorithm, options);
        work_ms += elapsed(start, Clock::now());
        verify(reference.distances, result.distances, "Profil CPU");
        ++runs;
    }
    std::cout << "Wyniki poprawne: " << runs << " wykonan, praca CPU " << work_ms
              << " ms. To material do probkowania, a nie benchmark czasu.\n";
    return 0;
}

// Jedno wykonanie do Nsight. Rozgrzewka i kontrola poprawnosci
// sa poza zakresem cudaProfilerStart/cudaProfilerStop.
int run_profile(int argc, char* argv[])
{
    if (argc < 4 || argc > 6)
    {
        throw std::runtime_error(
            "Uzycie: program.exe profil <dijkstra-min|dijkstra-relax|dijkstra-both|bellman-ford|delta> "
            "<cpu|cpu+gpu|gpu> [plik.tsp [rozmiar_bloku]]");
    }

    Algorithm algorithm = parse_algorithm(argv[2]);

    Mode mode;
    const std::string selected_mode = argv[3];
    if (selected_mode == "cpu")
        mode = Mode::Cpu;
    else if (selected_mode == "cpu+gpu")
        mode = Mode::Hybrid;
    else if (selected_mode == "gpu")
        mode = Mode::Gpu;
    else
        throw std::runtime_error("Nieznany wariant: " + selected_mode);

    Graph graph = load_graph(argc >= 5 ? argv[4] : "gr666.tsp", GRAPH_TOPOLOGY, NEIGHBOURS);
    if (SOURCE_VERTEX >= graph.n)
        throw std::runtime_error("Wierzcholek zrodlowy jest poza grafem.");

    Options options;
    if (argc == 6)
    {
        if (mode != Mode::Gpu && mode != Mode::Hybrid)
            throw std::runtime_error("Reczny rozmiar bloku wymaga trybu gpu lub cpu+gpu.");

        const std::string argument = argv[5];
        int block = 32;
        while (block <= 1024 && argument != std::to_string(block))
            block *= 2;
        if (block > 1024)
            throw std::runtime_error("Dozwolone rozmiary bloku: 32, 64, 128, 256, 512, 1024.");
        options.launch.block = block;
    }
    options.delta = DELTA;
    options.cpu_share = CPU_SHARE;
    options.cpu_threads = CPU_THREADS;
    std::string reason;
    const bool gpu_available = cuda_available(reason);
    if (mode != Mode::Cpu && !gpu_available)
        throw std::runtime_error("GPU niedostepne: " + reason);

    Result reference = run_cpu(graph, SOURCE_VERTEX, algorithm, options, true);
    auto run = [&]() {
        return mode == Mode::Cpu ? run_cpu(graph, SOURCE_VERTEX, algorithm, options)
                                 : run_cuda(graph, SOURCE_VERTEX, algorithm, mode, options);
    };
    Result warmup = run();
    verify(reference.distances, warmup.distances, "Rozgrzewka");
    std::cout << "Profil: " << algorithm_name(algorithm) << " / " << mode_name(mode)
              << ", n=" << graph.n << ", m=" << graph.m()
              << ", block=" << options.launch.block << ", grid_mult=" << options.launch.grid_mult
              << '\n' << std::flush;

    if (gpu_available)
        cuda_profile(true);
    Result result = run();
    if (gpu_available)
        cuda_profile(false);

    verify(reference.distances, result.distances, "Profil");
    std::cout << "Wynik poprawny. Total: " << result.total_ms
              << " ms, solve: " << result.solve_ms << " ms.\n"
              << "Czasy podczas profilowania moga zawierac narzut Nsight.\n";
    return 0;
}

int run_program(int argc, char* argv[])
{
    try
    {
        if (argc >= 2 && std::string(argv[1]) == "eksperyment-in")
            return run_in_experiment(argc, argv);
        if (argc >= 2 && std::string(argv[1]) == "profil-cpu")
            return run_cpu_profile(argc, argv);
        if (argc >= 2 && std::string(argv[1]) == "profil")
        {
            return run_profile(argc, argv);
        }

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

        // Trzy wersje Dijkstry sa osobnymi pozycjami eksperymentu.
        const Algorithm algorithms[] = {Algorithm::DijkstraMin, Algorithm::DijkstraRelax, Algorithm::DijkstraBoth,
                                        Algorithm::BellmanFord, Algorithm::Delta};
        const unsigned ALGORITHM_COUNT = 5;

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
                  << "Dijkstra-relax: sekwencyjne minimum, rownolegla relaksacja.\n"
                  << "Dijkstra-both: rownolegle minimum i relaksacja.\n\n";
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
        }

        if (!summary_csv || !raw_csv)
        {
            throw std::runtime_error("Blad zapisu wynikow.");
        }

        std::cout << "\nZapisano wyniki.csv oraz pomiary.csv.\n";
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
    // Profiler zarzadza procesem; nie czekamy w nim na nacisniecie Enter.
    if (!(argc >= 2 && (std::string(argv[1]) == "profil" ||
                       std::string(argv[1]) == "eksperyment-in" ||
                       std::string(argv[1]) == "profil-cpu")))
    {
        wait_before_closing_console();
    }
    return exit_code;
}
