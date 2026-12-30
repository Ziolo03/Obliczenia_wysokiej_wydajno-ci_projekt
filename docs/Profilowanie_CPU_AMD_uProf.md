# Profilowanie CPU w AMD uProf

AMD uProf 5.3.521 jest zainstalowany w:
C:\Program Files\AMD\AMDuProf.

Badany procesor: AMD Ryzen 5 3600, 6 rdzeni / 12 procesorów logicznych.
System: Windows 10 22H2. Wybrano wersję 5.3, która oficjalnie obsługuje ten system.

## Co dodano do programu

Polecenie:

    .\program.exe profil-cpu dijkstra-min ..\UProf_profilowanie\baseline_001\gr1000_test.tsp 10

Nazwy algorytmów: dijkstra-min, dijkstra-relax, dijkstra-both, bellman-ford, delta.
Ostatni parametr oznacza minimalny łączny czas powtarzanych wywołań CPU, w sekundach
(1-60, domyślnie 10). Program wczytuje graf raz, oblicza wzorzec z kopcem,
wykonuje rozgrzewkę, następnie powtarza wybrany algorytm i sprawdza każdą tablicę
odległości względem wzorca. Wyłącza liczniki stats.

Tryb służy zbieraniu próbek, a jego czas nie jest wynikiem benchmarku. Właściwe
porównania czasu nadal korzystają z Total pojedynczego wywołania. CPU Dijkstry
używa 4 wątków OpenMP w swoich równoległych etapach; Bellman-Ford i Delta CPU są
sekwencyjne. Tryb profil-cpu nie uruchamia CUDA ani rozgrzewki GPU.

## Zakres profilu

uProf próbkuje cały proces, od uruchomienia do zakończenia. W profilu są też parser,
budowa grafu, wzorzec, rozgrzewka i kontrole wyników. Raport funkcji pozwala je
odróżnić od właściwego algorytmu. Długi powtarzany etap obliczeń zapewnia wiele próbek.

Nie stosujemy --start-paused: uProf zgłasza, że ta opcja jest niezgodna ze
śledzeniem współbieżności wątków (--thread). Końcowy program nie wymaga nagłówków,
bibliotek ani API AMD do kompilacji.

## Kompilacja z symbolami

Zachowano kompilację zoptymalizowaną: C++17, /O2, /MT i OpenMP. Dodano /Zi i /Zo
oraz opcje linkera /DEBUG /INCREMENTAL:NO /OPT:REF /OPT:ICF. Powstają program.exe
oraz odpowiadający mu program.pdb. Zachowujemy je razem; PDB innego EXE nie jest
wiarygodnym źródłem symboli.

Lokalna komenda kompilacji jest zachowana poza repo:
work/build-uprof.cmd oraz UProf_profilowanie/baseline_001/kompilacja.cmd.txt.
Nie dodajemy do repo skryptu KOMPILUJ.cmd.

## Uruchomienie profilera

PowerShell uruchomiony jako administrator, z katalogu SSSP_konsola:

    $uprof = 'C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe'
    $graf = '..\UProf_profilowanie\baseline_001\gr1000_test.tsp'
    & $uprof collect --config tbp --call-graph-mode fpo --call-graph-type user --call-graph-depth 64 --thread thread=concurrency -o '..\UProf_profilowanie\nowa_sesja' .\program.exe profil-cpu dijkstra-min $graf 10

Nowy katalog wyników powinien mieć osobną nazwę. Profilowanie wątków wymaga
uprawnień administratora. Nie uruchamiamy kilku obciążających pomiarów równocześnie.

Raport, gdy katalog kolekcji to nowa_sesja:

    & $uprof report -i '..\UProf_profilowanie\nowa_sesja' --detail -g --group-by thread --inline --disasm --symbol-path '.' --src-path '.' --report-output '..\UProf_profilowanie\nowa_sesja_raport.csv'

W GUI AMDuProf.exe otwieramy plik session.uprof z katalogu odpowiedniej sesji.
Gotowe poprawne sesje baseline_001 mają nazwy cpu_dijkstra-min,
cpu_dijkstra-relax, cpu_dijkstra-both, cpu_bellman-ford i cpu_delta.

## Na co patrzymy

| Widok lub metryka | Do czego służy |
|---|---|
| CPU_TIME i Function Hotspots | Wskazują funkcje, w których procesor spędza najwięcej próbkowanego czasu. |
| Self / exclusive | Próbki samej funkcji, bez funkcji przez nią wywołanych. |
| Inclusive / stos wywołań | Koszt funkcji razem z jej wywołaniami. Nie sumujemy nakładających się kosztów rodzica i dziecka. |
| Call Graph, Top-down / Bottom-up | Pokazują, z której ścieżki wywołań pochodzi koszt. |
| Thread Concurrency / Timeline | Pokazują wykonujące się wątki i okresy oczekiwania; pomagają ocenić podział pracy. |
| Source / Assembly | Pozwalają przejść do linii C++ lub instrukcji z próbkami. Optymalizacja może połączyć lub przenieść instrukcje. |
| Moduły OpenMP i systemowe | Oddzielają algorytm od biblioteki vcomp140.dll i systemu. Duży udział biblioteki wymaga sprawdzenia stosów i osi czasu. |

CPU_TIME to wynik próbkowania, przy interwale 1 ms w konfiguracji tbp. Suma czasu
CPU wielu wątków może być większa od czasu zegarowego procesu. Próbki czasu CPU
nie są bezpośrednio czasem oczekiwania: do oczekiwania służą dane harmonogramu
i widoki wątków. Nie nazywamy każdej próbki z OpenMP barierą bez analizy stosu.

## Dostępność liczników na tej maszynie

uProf wykrywa Hyper-V w partycji hosta. Polecenie info --system zgłasza
Core PMC: No oraz IBS: No, a próbna kolekcja assess kończy się komunikatem:
Core PMC counters are not available.

Działają profile czasowe TBP, stosy, symbole programu i współbieżność wątków.
Nie mamy tutaj pomiarów IPC/CPI, chybień cache ani opóźnień IBS. Ich brak nie
oznacza zera. Nie zmieniano Hyper-V, VBS, ustawień bezpieczeństwa ani BIOS.
Nowe szczegółowe widoki potoku dla nowszych architektur nie są obietnicą
wszystkich tych samych liczników na Ryzen 5 3600 (Zen 2).

## Archiwum i poprawność

Przed zmianą zachowano źródła i EXE w baseline_001/przed. Końcowy stan i PDB są
w baseline_001/po; manifesty zapisują SHA-256. Poprawne profile zaczynają się
od cpu_. Próby z wcześniejszą obsługą API i niedostępnymi licznikami nie są
podstawą wniosków; ich logi zachowano do diagnostyki.

Polecenia, logi, surowe sesje i raporty CSV są w lokalnym katalogu
UProf_profilowanie/baseline_001, obok repo. Nie są automatycznie publikowane w Git.
Przed optymalizacją CPU oceniamy konkretne hotspoty i hipotezę. Dopiero potem
zmieniamy kod algorytmu, sprawdzamy odległości i porównujemy profil oraz Total.

Źródła:

- https://www.amd.com/en/developer/uprof/uprof-archives.html
- https://docs.amd.com/r/en-US/63856-uProf-release-notes/3.-Supported-Operating-Systems
- https://docs.amd.com/r/en-US/57368-uProf-user-guide/6.5.1.-Generating-Debug-Information-on-Windows
- Lokalna pomoc zainstalowanego uProf: bin/Help/text/AMDuProf_Collect_Help.txt
  oraz AMDuProf_Report_Help.txt.
