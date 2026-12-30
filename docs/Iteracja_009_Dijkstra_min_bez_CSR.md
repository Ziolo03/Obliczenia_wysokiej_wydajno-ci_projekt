# Iteracja 9: Dijkstra-min CPU+GPU bez struktury grafu na GPU

## Wynik i decyzja

Usunięcie zbędnego CSR wraz z jego alokacją skróciło medianę pełnego Total
z 108,651 do 101,143 ms, czyli o 6.91%. Nowa wersja była szybsza w
14 z 15 par. Zmianę zachowujemy: usuwa dane nieużywane
przez GPU, zachowuje poprawność i daje powtarzalną korzyść pełnego czasu w tej serii.

To wynik na jednej instancji, a nie deklaracja przewagi GPU nad CPU.
Nie badano tutaj innych rozmiarów ani podziałów algorytmu.

## Co zmieniono i dlaczego

W hybrydzie Dijkstra-min GPU wybiera minimum z tablicy odległości i odwiedzenia.
CPU relaksuje krawędzie, korzystając z grafu w swojej pamięci. Kernele tej
hybrydy nie czytają tablic row/col/weight ani inrow/incol/inweight.

Dotychczas wspólny run_cuda bezwarunkowo tworzył DeviceGraph, alokował sześć
tablic i kopiował oba kierunki CSR. Teraz DeviceGraph jest opcjonalny.
Dla hybrydy min nie jest tworzony. Pozostałe ścieżki nadal go tworzą i odwołują
się do jego tablic. Definicje kerneli obliczeniowych pozostały takie same.

Badana zmiana obejmuje zarówno kopiowanie, jak i alokację/zwolnienie zbędnego CSR.
Zysku nie przypisujemy wyłącznie samej transmisji PCIe. Nie dodano flagi
distances_changed ani grafów CUDA; wymiana danych w pętli pozostaje taka sama.

## Warunki i protokół

- 1000 wierzchołków, 999 000 łuków, gr666 rozszerzone punktami syntetycznymi.
- Identyczny plik wejściowy z SHA-256 w manifest.json, źródło 0, blok 256.
- Dijkstra-min / cpu+gpu, Ryzen 5 3600 i RTX 4070.
- Obie wersje skompilowane od nowa identyczną komendą: C++17, /O2, /MT,
  OpenMP, /Zi, /Zo, CUDA -O3 i -lineinfo. Komenda zachowana w archiwum.
- 15 par bez profilera, kolejność przed/po przeplatana między parami.
  Każdy proces oblicza wzorzec, wykonuje rozgrzewkę, a następnie jedno
  wywołanie z pomiarem. Zachowano wszystkie 30 prób.
- Po trzy ślady Nsight Systems na wersję, również ze zmienianą kolejnością.
  Zakres cudaProfilerApi obejmuje jedno wywołanie metody.

Total z run_cuda obejmuje przygotowanie właściwe metodzie, alokacje, transfery,
obliczenia i koordynację, odczyt oraz zwolnienie buforów. Wczytanie wspólnego
grafu, wzorzec i rozgrzewka są poza tym czasem. Zachowano istniejącą granicę
zegara: cudaSetDevice i cudaGetDeviceProperties są przed jego początkiem.
Solve jest pomocniczym przedziałem obejmującym również koordynację CPU-GPU.

## Pomiary bez profilera

| Metryka | Przed, pełny CSR | Po, bez CSR na GPU |
|---|---:|---:|
| Total, mediana [ms] | 108,651 | 101,143 |
| Total, minimum [ms] | 105,892 | 99,757 |
| Total, maksimum [ms] | 119,458 | 113,838 |
| Total, Q1 [ms] | 107,690 | 100,121 |
| Total, Q3 [ms] | 113,053 | 102,835 |
| Solve, mediana [ms] | 100,723 | 100,415 |

Różnica median Total wynosi 7,508 ms (6.91%).
Mediana oszczędności liczona osobno w parach wynosi
7,929 ms; mediana procentowej redukcji w parach
to 7.29%. To dwa różne sposoby podsumowania,
dlatego ich wartości nie muszą być identyczne.

Zakresy prób częściowo się pokrywają, ale w 14/15 par nowa wersja była szybsza.
Jednej niekorzystnej pary ani skrajnych prób nie usuwano.

## Nsight Systems

Czasy to mediany trzech sum z zakresu, liczby i bajty są zgodne we wszystkich
trzech śladach każdej wersji.

| Metryka | Przed | Po |
|---|---:|---:|
| Kopie struktury grafu H→D | 6 | 0 |
| Bajty struktury grafu H→D | 16 000 016 | 0 |
| CPU w API kopii grafu [ms] | 6,177 | 0 |
| Zdarzenia kopii grafu GPU [ms] | 5,264 | 0 |
| cudaMalloc, liczba | 16 | 10 |
| cudaFree, liczba | 16 | 10 |
| CPU w cudaMalloc [ms] | 0,568 | 0,178 |
| CPU w cudaFree [ms] | 0,933 | 0,280 |
| cudaMemcpy, wszystkie wywołania | 2008 | 2002 |
| Wszystkie uruchomienia kerneli | 2001 | 2001 |
| Suma czasu kerneli [ms] | 3,263 | 3,278 |

Pozostałe kopie:

| Dane | Przed | Po |
|---|---:|---:|
| H→D: odległości w pętli i końcowe wyrównanie stanu | 1001 kopii / 8 008 000 B | 1001 kopii / 8 008 000 B |
| D→H: minima i końcowy wynik | 1001 kopii / 24 000 B | 1001 kopii / 24 000 B |
| Wszystkie bajty H→D | 24 008 016 | 8 008 000 |

Liczba kerneli: initialize 1, find_min 1000, finish_min 1000, po obu stronach.
Nie zmieniono pracy kerneli, więc ta iteracja nie jest optymalizacją occupancy.

## Interpretacja

Poprawa dotyczy przygotowania i zwalniania zasobów. Mediana Solve pozostała
bliska 100 ms. Usunięcie grafu nie zmieniło 1000 zależnych kroków algorytmu
ani częstotliwości wymiany minimów i odległości.

W aktualnych śladach CPU spędza na odczytach pętli i wyniku
95,616 ms przed oraz
99,741 ms po.
Wartości z osobnych śladów podlegają zmienności. Ten wzrost nie przeczy
spadkowi pełnego czasu w oddzielnej serii bez profilera.
API obejmuje również oczekiwanie na GPU; nie dodajemy tych czasów do kerneli
i nie traktujemy ich różnicy jako samego kosztu transmisji.

Koszt usuniętych kopii grafu i dodatkowych alokacji/zwolnień jest zgodny
z obserwowanym kierunkiem poprawy Total. Zmiana jest uzasadniona, lecz nie
rozwiązuje głównego ograniczenia dalszej części hybrydy: częstej koordynacji.

## Poprawność i zakres

Obie wersje przeszły po 1223 porównania tablic odległości z niezależnym
Floydem-Warshallem / Dijkstrą z kopcem oraz kontrole parsera, metryk i walidacji.
Wykonano testy CUDA. Wszystkie 30 mierzonych wywołań i ich 30 rozgrzewek
dały odległości zgodne ze wzorcem.

Testy obejmują pozostałe algorytmy i tryby, w tym grafy niespójne,
krawędzie równoległe i duże odległości. W części tych ścieżek zmienił się
jedynie zapis dostępu do opcjonalnego DeviceGraph.

Nsight na Windows nie zawsze przekazuje wyjście konsoli programu do logu;
poprawność opiera się na logach testów i serii bez profilera. Liczby kerneli,
kopii, bajtów i alokacji zweryfikowano w SQLite. Korelacje kopii CPU/GPU
sprawdzono przez correlationId. Diagnostyka profilerów jest zachowana w CSV.
Nsight zgłosił we wszystkich śladach ostrzeżenie „Not all CUDA events might
have been collected”. Liczby zarejestrowanych kerneli i kopii zgadzają się
z oczekiwaną liczbą wywołań w tym zakresie; ostrzeżenie pozostaje ograniczeniem
profilowania, a główny wynik czasu pochodzi z oddzielnej serii bez profilera.

## Archiwum

Pełne archiwum znajduje się lokalnie w outputs/Nsight_profilowanie/iteration_009:

- przed/ i po/: źródła, EXE, PDB z identycznej kompilacji porównawczej.
- zastany/: EXE i PDB z folderu programu przed rozpoczęciem iteracji.
- zmiana.patch, manifest.json i kompilacja.cmd.txt.
- pomiary/czasy.csv, pary.csv, logi testów i wszystkich wywołań.
- pomiary/*.nsys-rep, *.sqlite, *_command.json, api.csv, kopie.csv, kernele.csv.
- podsumowanie.json z medianami, rozrzutem i pełnymi licznikami.

Archiwum zawiera też informację o roboczych zmianach istniejących przed tą
iteracją. Wersja przed nie jest utożsamiana wyłącznie z HEAD repozytorium.
