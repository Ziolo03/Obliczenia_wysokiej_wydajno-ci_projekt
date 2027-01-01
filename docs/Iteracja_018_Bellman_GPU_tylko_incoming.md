# Iteracja 018 — Bellman–Ford GPU: tylko wchodzący CSR

Zostawiamy zmianę: na tym samym pełnym grafie 1000 wierzchołków mediana pełnego czasu spadła z **9,9136 do 5,4917 ms**, czyli o **44,60%** (1,81×). Nowa wersja wygrała w **20/20 parach**. To optymalizacja przygotowania danych, bez zmiany algorytmu lub kerneli.

## Problem, metryka i zmiana w kodzie

Kernel `bellman_pull` przypisuje wątek do wierzchołka docelowego i przegląda jego krawędzie **wchodzące**: `incoming->row`, `incoming->col`, `incoming->w`. CPU tworzył jednak na karcie także `outgoing`, którego ten wariant nie odczytywał. Nsight Systems pokazał sześć kopii grafu H→D o łącznym rozmiarze 16 000 016 B, podczas gdy same trzy kernele zajmowały około 0,235 ms. Był to zbędny koszt transferu i zarządzania pamięcią.

W `algorytmy_gpu.cu`, w `run_cuda`:

```cpp
// Przed: pomijamy outgoing tylko w hybrydzie Bellmana–Forda.
const bool copy_outgoing = !(hybrid && algorithm == Algorithm::BellmanFord);

// Po: żaden wariant CUDA Bellmana–Forda nie potrzebuje outgoing.
const bool copy_outgoing = algorithm != Algorithm::BellmanFord;
```

`DeviceGraph` nie tworzy teraz trzech buforów wychodzącego CSR dla GPU Bellmana–Forda. Pozostaje kompletne CSR wchodzące; nie usuwamy krawędzi grafu. Zbiory `row`, `col`, `w` jednego kierunku zajmują `1001*8 + 999000*4 + 999000*4 = 8 000 008 B`. Każdy z nich odpowiada jednej alokacji, kopii H→D i późniejszemu zwolnieniu.

Nie zmieniono kerneli, warunku zakończenia, dwóch buforów odległości ani przesyłania flagi zmian. CPU i hybryda Bellmana–Forda zachowują poprzednie działanie (hybryda już nie przesyłała `outgoing`). Dijkstra, IN/OUT i Delta-stepping mają poprzednie ustawienia.

## Warunki i granice pomiaru

- Ten sam plik `gr1000_test.tsp` w archiwum iteracji: 1000 wierzchołków, pełny graf nieskierowany, 999 000 łuków, źródło 0. Dane GEO gr666 rozszerzone do 1000 punktów, bez zmiany grafu między próbami.
- SHA-256 grafu: `f323c9c47d213a7a4ecf175d20e8703bb5ad768a147dd4f73d84b56fd5bd2928`.
- NVIDIA GeForce RTX 4070, 46 SM; AMD Ryzen 5 3600. Blok 256, siatka 4 bloków, `grid_mult=0`, liczniki diagnostyczne algorytmu wyłączone. Brak dodatkowego strojenia parametrów.
- Obie wersje skompilowano od nowa przez CMD, tym samym nvcc i flagami (`-O3 -lineinfo -arch=sm_89`, MSVC `/O2 /MT /openmp`). Polecenie w `kompilacja.cmd.txt`.
- 20 par pomiarów bez zewnętrznego profilera, kolejność przed/po odwracana co parę. Każdy proces: niezależny wynik CPU, zweryfikowana rozgrzewka i zweryfikowana próba mierzona. Zachowano wszystkie wyniki, bez odrzucania skrajnych prób.
- `Total` obejmuje utworzenie wyniku i buforów, alokacje, transfer grafu, synchronizacje, obliczenia, odczyt i zwolnienie zasobów. Granice stopera zachowano: wspólne wczytanie i zbudowanie grafu, wynik referencyjny, rozgrzewka oraz `cudaSetDevice`/`cudaGetDeviceProperties` są przed nim. To pełny koszt metody po rozgrzaniu kontekstu, a nie czas od uruchomienia procesu.
- `solve` to pomocniczy czas od zakończenia przygotowania do końca obliczeń/synchronizacji; nie jest całym kosztem GPU. Nie wyprowadzamy z jego niewielkiej różnicy wniosku o przyspieszeniu niezmienionego kernela.
- Osobno trzy pary śladów Nsight Systems i trzy pary Nsight Compute (obie rundy `bellman_pull`). Wyniki czasowe profilera nie zastępują powyższych pomiarów bez profilera.

## Pełne czasy

| Miara, mediana 20 prób na wersję | Przed | Po |
|---|---:|---:|
| Pełny czas metody `Total` [ms] | 9,9136 | 5,4917 |
| Część obliczeniowa `solve` [ms] | 0,6049 | 0,5738 |
| Minimum `Total` [ms] | 9,1895 | 5,1103 |
| Maksimum `Total` [ms] | 11,1497 | 6,1375 |
| Q1 `Total` [ms] | 9,5882 | 5,2741 |
| Q3 `Total` [ms] | 10,0773 | 5,6070 |

Mediana oszczędności w parach: 4,2988 ms. Surowe wyniki: `pomiary/czasy_pary.csv` w archiwum iteracji.

## Nsight Systems: co zniknęło

Czasy w tej sekcji są medianami sum z trzech osobnych śladów na wersję.

| Miara | Przed | Po |
|---|---:|---:|
| Dane grafu H→D [B] | 16 000 016 | 8 000 008 |
| Kopie grafu H→D | 6 | 3 |
| Czas kopii grafu na GPU [ms] | 5,9636 | 2,6861 |
| Czas CPU w API kopii grafu [ms] | 6,8839 | 3,1545 |
| Odczyty flagi zmian | 2 × 4 B | 2 × 4 B |
| Końcowy odczyt odległości | 8000 B | 8000 B |
| Kernele | initialize + 2 × bellman_pull | initialize + 2 × bellman_pull |
| Suma czasu kerneli [ms] | 0,2353 | 0,2196 |

| CUDA API | Wywołania przed | Wywołania po | Czas API przed [ms] | Czas API po [ms] |
|---|---:|---:|---:|---:|
| `cudaMalloc` | 16 | 13 | 0,4549 | 0,3133 |
| `cudaFree` | 16 | 13 | 0,8420 | 0,4357 |
| `cudaMemcpy` | 9 | 6 | 7,3376 | 3,6670 |
| `cudaLaunchKernel` | 3 | 3 | 0,0628 | 0,0525 |
| `cudaMemset` | 3 | 3 | 0,0162 | 0,0143 |

Czas CPU w kopiującym API może zawierać oczekiwanie; nie sumujemy go z nakładającym się czasem kopii GPU. Osobne mediany składników również nie muszą sumować się do mediany całości. Koszt inicjalizacji rejestracji profilera w `cudaProfilerStart` (setki ms w śladzie) jest poza stoperem metody i nie jest wąskim gardłem badanego algorytmu.

We wszystkich śladach Systems wystąpiło ogólne ostrzeżenie „Not all CUDA events might have been collected.” Zachowano je w `diagnostyka.csv`. Kontrola liczności kerneli, kopii, bajtów i alokacji zgadza się z kodem we wszystkich sześciu śladach; nie wnioskujemy o niewidocznych zdarzeniach. Czasy profilera traktujemy jako diagnostykę, a decyzję o zysku opieramy na niezależnych pełnych czasach.

## Nsight Compute: obliczenia pozostały takie same

Osobne mediany trzech odczytów dla każdej rundy `bellman_pull`. Surowe nazwy i jednostki metryk są w JSON oraz eksportach CSV; porównanie w `pomiary/compute_porownanie.csv`.

| Runda | Metryka | Przed | Po |
|---|---|---:|---:|
| 1 | Liczba bloków | 4,000 | 4,000 |
| 1 | Wątki/blok | 256,000 | 256,000 |
| 1 | Rejestry/wątek | 38,000 | 38,000 |
| 1 | Achieved occupancy [%] | 16,354 | 16,564 |
| 1 | SM throughput [%] | 1,494 | 1,504 |
| 1 | Aktywne wątki/warp | 31,250 | 31,250 |
| 1 | Model sektorów L2 / ideał | 7,173 | 7,173 |
| 2 | Liczba bloków | 4,000 | 4,000 |
| 2 | Wątki/blok | 256,000 | 256,000 |
| 2 | Rejestry/wątek | 38,000 | 38,000 |
| 2 | Achieved occupancy [%] | 16,542 | 16,404 |
| 2 | SM throughput [%] | 1,516 | 1,492 |
| 2 | Aktywne wątki/warp | 31,250 | 31,250 |
| 2 | Model sektorów L2 / ideał | 7,174 | 7,174 |

Occupancy to `sm__warps_active.avg.pct_of_peak_sustained_active`, a wykorzystanie SM to `sm__throughput.avg.pct_of_peak_sustained_elapsed`. Obydwie miary pozostały na podobnym poziomie. Rejestry, siatka, liczba bloków i instrukcyjny podział pracy nie zmieniły się. Średnia aktywnych wątków to `thread_inst_executed / inst_executed`; stosunek sektorów L2 to `memory_l2_theoretical_sectors_global / memory_l2_theoretical_sectors_global_ideal` — jest modelem dostępu do pamięci, nie obietnicą siedmiokrotnego przyspieszenia.

Nie przypisujemy niewielkich zmian procentów occupancy lub czasu kerneli nowej metodzie obliczeń: kod kerneli jest identyczny. Osiągnięty zysk wynika z usunięcia nieużywanego kierunku grafu i jego obsługi. Słabe wykorzystanie całej karty przy czterech blokach pozostaje osobnym ograniczeniem, którego ta iteracja nie rozwiązuje.

## Poprawność i zachowanie wersji

Obie wersje uruchomiły pełne istniejące testy:

- `program.exe test`: 1184 porównania pełnych wektorów odległości z niezależnym Floydem–Warshallem/heap oraz dodatkowe testy walidacji i parsera. Log potwierdza wykonanie testów CUDA na RTX 4070.
- `program.exe eksperyment-inout test`: 4537 porównań, 84 grafy, `CUDA=true`, także kontrola limitu siatki kooperatywnej 49→46.
- Razem **5721 porównań na wersję**, 11 442 dla obu, bez błędów. Dodatkowo każda próba i rozgrzewka na grafie 1000 weryfikowała cały wynik względem CPU. W Compute obie rundy poprawne, w Systems liczba wywołań `bellman_pull` wynosi 2 w każdym śladzie.

Archiwum lokalne `outputs/Nsight_profilowanie/iteration_018` zawiera `przed/` i `po/` (źródła, pliki EXE/PDB z osobnych kompilacji), `zastany/` (wcześniejszy plik wykonywalny), `zmiana.patch`, manifest z hashami, logi testów i kompilacji, wszystkie czasy, ślady `.nsys-rep`/SQLite i `.ncu-rep` oraz eksporty liczników. Pełne argumenty wywołań są zapisane obok logów jako `*_command.json`; skrypty są w `skrypty/`.

Odtworzenie pojedynczego uruchomienia z katalogu projektu (CMD, ścieżka do grafu względem `SSSP_konsola`):

```cmd
program.exe profil bellman-ford gpu "..\Nsight_profilowanie\iteration_018\gr1000_test.tsp" 256
program.exe test
program.exe eksperyment-inout test
```

**Decyzja:** zostawiamy zmianę. Usuwa połowę danych grafu przesyłanych na kartę i trzy zbędne pary alokacja/zwolnienie, zachowuje poprawność oraz daje stabilne skrócenie pełnego czasu na badanej instancji. Nie poprawia occupancy i nie wymaga zmiany parametrów pod kartę. PDF pozostawiono bez zmian.
