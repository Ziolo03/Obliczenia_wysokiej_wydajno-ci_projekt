# Iteracja 10: jeden potrzebny kierunek CSR w trzech hybrydach

## Cel i zakres

Porównano Dijkstra-relax, Bellmana–Forda i Delta-stepping w trybie CPU+GPU
przed i po usunięciu nieużywanego kierunku grafu z pamięci GPU.
Wersja przed zawiera już zmianę iteracji 9 (brak grafu na GPU w hybrydzie
Dijkstra-min), a także wcześniejsze robocze zmiany programu. Stan Git sprzed
tej iteracji jest zachowany w archiwum. Nie utożsamiamy wersji przed z HEAD.

## Zmiana w kodzie i jej uzasadnienie

W algorytmy_gpu.cu wydzielono DeviceCsr, który posiada trzy bufory jednego
kierunku CSR. DeviceGraph ma opcjonalne outgoing oraz incoming. Pominięcie
kierunku oznacza brak jego trzech alokacji, kopii H→D i późniejszych zwolnień.

| Hybryda | Potrzebny CSR na GPU | Usunięty CSR z GPU |
|---|---|---|
| Dijkstra-relax | wychodzący | wchodzący |
| Bellman–Ford | wchodzący | wychodzący |
| Delta-stepping | wychodzący | wchodzący |

Dijkstra-relax: CPU wybiera minimum, GPU relaksuje krawędzie wychodzące
wybranego wierzchołka. Kernel dijkstra_relax czyta tylko outgoing.

Bellman–Ford: CPU oblicza prefiks celów, GPU pozostałe cele. Kernel bellman_pull
czyta poprzednie odległości źródeł krawędzi wchodzących do swojego celu.
Zachowano cały kierunek wchodzący, również listy celów CPU. Ograniczenie go
do części GPU byłoby oddzielną zmianą, wymagającą poprawienia indeksowania.

Delta-stepping: CPU wybiera kubełki i maski aktywnych wierzchołków, GPU
relaksuje ich krawędzie wychodzące, osobno lekkie i ciężkie. Kernel delta_relax
czyta tylko outgoing. Kierunek wchodzący nie uczestniczy w obliczeniach.

CPU nadal posiada pełny Graph. Nie zmieniono podziału pracy, relaksacji,
doboru kubełków, masek ani wymiany odległości w pętli. Wszystkie definicje
kerneli __global__ są identyczne przed i po (porównanie podczas przygotowania
kompilacji). W innych trybach, które dotąd kopiowały oba kierunki, nadal
kopiowane są oba; zmieniła się organizacja hostowego właściciela buforów.
Hybryda Dijkstra-min nadal nie tworzy grafu na GPU.

## Protokół

- Graf pełny: 1000 wierzchołków i 999 000 łuków; ten sam gr1000_test.tsp
  co w iteracji 9, oparty na gr666 i dodatkowych punktach syntetycznych.
- Źródło 0, blok 256, delta 64, udział CPU Bellmana–Forda 0,20.
- Ryzen 5 3600 i NVIDIA GeForce RTX 4070; kompilacja C++17, /O2, /MT,
  OpenMP, /Zi, /Zo, CUDA -O3, -lineinfo, sm_89. Te same flagi obu wersji.
- 15 par na algorytm bez profilera: 90 mierzonych wywołań łącznie.
  Rotowano kolejność algorytmów i przeplatano kolejność wersji w parach.
  Każdy proces przygotowywał wzorzec, wykonywał jedną rozgrzewkę i jedno
  mierzone wywołanie. Nie usuwano prób skrajnych ani niekorzystnych.
- Nsight Systems: trzy ślady na algorytm i wersję, 18 śladów łącznie;
  zakres cudaProfilerApi obejmuje jedno wywołanie metody po rozgrzewce.

Główna metryka Total obejmuje alokacje, transfer grafu i buforów, obliczenia,
koordynację CPU–GPU, odczyt wyniku i zwolnienie zasobów. Wspólne wczytanie
i utworzenie grafu w RAM, wzorzec i rozgrzewka są poza tym zakresem.
Zachowano istniejącą granicę zegara: cudaSetDevice i cudaGetDeviceProperties
są przed początkiem Total. Nie jest to pomiar zimnego startu całego procesu.
Solve służy wyłącznie jako pomocniczy przekrój, także z oczekiwaniem CPU–GPU.

## Pełne czasy bez profilera

| Algorytm | Total przed, mediana [ms] | Total po, mediana [ms] | Redukcja mediany | Po szybciej w parach |
|---|---:|---:|---:|---:|
| Dijkstra-relax | 126,223 | 122,236 | 3,16% | 10/15 |
| Bellman–Ford | 9,212 | 5,567 | 39,57% | 15/15 |
| Delta-stepping | 122,567 | 121,258 | 1,07% | 11/15 |

Redukcję obliczono z różnicy dwóch median. Mediana różnic w parach to osobna
statystyka; jest zachowana w podsumowanie.json i nie jest z nią utożsamiana.

| Algorytm / wersja | Total min–max [ms] | Q1–Q3 [ms] | Solve, mediana [ms] |
|---|---:|---:|---:|
| Dijkstra-relax / przed | 103,926–164,671 | 122,151–132,854 | 116,370 |
| Dijkstra-relax / po | 102,839–136,423 | 114,581–130,017 | 117,657 |
| Bellman–Ford / przed | 8,646–10,359 | 9,111–9,739 | 0,917 |
| Bellman–Ford / po | 5,198–6,986 | 5,396–5,787 | 0,901 |
| Delta-stepping / przed | 103,002–136,618 | 117,385–127,520 | 114,211 |
| Delta-stepping / po | 104,903–143,429 | 113,072–124,889 | 116,172 |

## Nsight Systems: transfer i alokacje

Poniższe liczby i bajty są identyczne we wszystkich trzech śladach każdej
konfiguracji. Nie są to szacunki z wielkości wektorów.

| Metryka w każdym z trzech algorytmów | Przed | Po |
|---|---:|---:|
| Kopie grafu H→D | 6 | 3 |
| Bajty grafu H→D | 16 000 016 | 8 000 008 |
| Wszystkie cudaMalloc | 16 | 13 |
| Wszystkie cudaFree | 16 | 13 |

Zmniejszono transfer i rozmiar danych CSR na GPU o 50%. Dotyczy to struktury
grafu, nie wszystkich transferów ani całej pamięci procesu.

Czasy poniżej są medianami sum z trzech osobnych śladów. Czasy CPU w API
obejmują też oczekiwanie; nie sumujemy ich z czasami GPU.

| Algorytm / wersja | CPU w kopiach grafu [ms] | Kopie grafu na GPU [ms] | CPU w cudaMalloc [ms] | CPU w cudaFree [ms] |
|---|---:|---:|---:|---:|
| Dijkstra-relax / przed | 6,276 | 5,361 | 0,499 | 0,868 |
| Dijkstra-relax / po | 3,064 | 2,654 | 0,345 | 0,594 |
| Bellman–Ford / przed | 6,242 | 5,311 | 0,445 | 0,776 |
| Bellman–Ford / po | 3,207 | 2,735 | 0,341 | 0,505 |
| Delta-stepping / przed | 6,401 | 5,286 | 0,467 | 0,814 |
| Delta-stepping / po | 3,030 | 2,682 | 0,282 | 0,517 |

## Operacje pozostałe w pętli

| Algorytm / wersja | Wszystkie cudaMemcpy | Uruchomienia kerneli | Suma czasu kerneli [ms] |
|---|---:|---:|---:|
| Dijkstra-relax / przed | 2007 | 1001 | 1,454 |
| Dijkstra-relax / po | 2004 | 1001 | 1,432 |
| Bellman–Ford / przed | 11 | 3 | 0,229 |
| Bellman–Ford / po | 8 | 3 | 0,202 |
| Delta-stepping / przed | 1423 | 473 | 58,899 |
| Delta-stepping / po | 1420 | 473 | 59,013 |

| Algorytm | Pozostałe kopie (przed = po) | Liczba | Bajty |
|---|---|---:|---:|
| Dijkstra-relax | Device-to-Host | 1001 | 8008000 |
| Dijkstra-relax | Host-to-Device | 1000 | 16000 |
| Bellman–Ford | Device-to-Host | 3 | 20800 |
| Bellman–Ford | Host-to-Device | 2 | 3200 |
| Delta-stepping | Device-to-Device | 472 | 3776000 |
| Delta-stepping | Device-to-Host | 473 | 3784000 |
| Delta-stepping | Host-to-Device | 472 | 1888000 |

Liczba kerneli każdego typu oraz liczby i bajty kopii pętli i wyniku są
identyczne przed i po. Zniknęły wyłącznie trzy kopie przygotowania grafu.
W Dijkstra-relax nadal wysyłamy minimum i odbieramy odległości na każdym kroku.
W Bellmanie–Fordzie nadal wymieniamy części odległości po rundzie.
W Delta-stepping nadal wysyłamy maskę, kopiujemy odległości D→D i odbieramy
odległości po fazie. Te operacje mogą nadal ograniczać pełny czas.

## Wnioski i decyzja

Zmianę zachowujemy we wszystkich trzech hybrydach: usuwa dane, których żaden
kernel danej hybrydy nie czyta, zmniejsza pamięć CSR i liczbę operacji
przygotowania, a testy potwierdzają zachowanie wyników.

Bellman–Ford ma w tej serii największą względną poprawę pełnego czasu.
Jego etap obliczeń jest krótki, dlatego przygotowanie grafu ma duży udział.
W Dijkstra-relax i Delta-stepping poprawa mediany jest mniejsza, a rozrzut
pomiarów znaczny. Nie deklarujemy dla nich stabilnego przyspieszenia każdego
wywołania. Potwierdzona korzyść to mniejszy transfer, mniejszy rozmiar CSR
i mniej alokacji; wymiana danych podczas obliczeń pozostała.

Ta iteracja nie poprawia sposobu używania SM ani occupancy kerneli.
Do badania transferu, alokacji i oczekiwania użyto Nsight Systems;
nie wykonano nowej serii Nsight Compute dla identycznych kerneli.
Nie porównywano tutaj przewagi GPU nad CPU ani innych rozmiarów grafu.

## Poprawność i ograniczenia

Obie wersje przeszły po 1223 porównania tablic odległości z niezależnym
Floydem–Warshallem / Dijkstrą z kopcem oraz kontrole parsera, metryk i walidacji.
Testy CUDA zostały wykonane. Zestaw obejmuje pozostałe algorytmy i tryby,
grafy niespójne, krawędzie równoległe i duże odległości.
Wszystkie 90 mierzonych wywołań i 90 rozgrzewek serii bez profilera dały
odległości zgodne ze wzorcem.

Liczby alokacji, zwolnień, kerneli, kopii i bajtów sprawdzono w SQLite.
Kopie CPU/GPU powiązano przez correlationId i sprawdzono zgodność ich liczby
z cudaMemcpy w API. Diagnostyka profilerów jest zachowana w diagnostyka.csv;
ewentualne ostrzeżenia nie są pomijane. Główny wynik Total pochodzi z serii
bez profilera, a nie z wykonania z narzutem zbierania śladu.

## Odtworzenie i archiwum

Archiwum lokalne: outputs/Nsight_profilowanie/iteration_010.

- przed/ i po/: źródła, plik danych gr666, świeżo skompilowane EXE i PDB.
- zastany/: EXE/PDB programu sprzed rozpoczęcia iteracji.
- gr1000_test.tsp, manifest.json: parametry i SHA-256 źródeł oraz binariów.
- zmiana.patch, kompilacja.cmd.txt i pomiary/kompilacja_*.log.
- pomiary/czasy.csv, pary.csv, testy_*.log i logi wszystkich prób.
- pomiary/*.nsys-rep, *.sqlite, *_command.json, api.csv, kopie.csv, kernele.csv.
- podsumowanie.json: mediany, rozrzut, statystyki par i wyniki profilowania.

Przykład uruchomienia z katalogu archiwum:

    po/program.exe profil bellman-ford cpu+gpu gr1000_test.tsp 256

Analogicznie użyj dijkstra-relax lub delta; przed/program.exe uruchamia
zachowaną wersję sprzed tej zmiany.


## Zarejestrowane ostrzeżenia Nsight

- Not all CUDA events might have been collected.

Liczby zarejestrowanych kerneli i kopii zgadzają się z liczbą wywołań
w badanym zakresie. Ostrzeżenia pozostają ograniczeniem profilu.
