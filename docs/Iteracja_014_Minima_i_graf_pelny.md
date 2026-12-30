# Iteracja 14: szybsze minima CPU i reprezentacja pełnego grafu

## Wynik i decyzja

Sprawdzono dwie niezależnie zachowane zmiany. A: szybsze przygotowanie
kryteriów na CPU, przy niezmienionym kodzie CUDA. B: dodatkowy backend dla
pełnego uporządkowanego CSR, który przesyła tylko wagi i relaksuje cele bez atomików.

Obie zmiany łącznie skróciły medianę pełnego Total:

- IN: 16,164 → 13,233 ms,
  o 18.14%, wygrane 20/20 rund.
- IN lub OUT: 17,456 → 12,424 ms,
  o 28.83%, wygrane 20/20 rund.

Największą korzyść dla IN lub OUT dało przygotowanie minimów: mediana
preprocessing_ms spadła z 4,523
do 0,515 ms. Zachowujemy zmianę A
w ogólnych funkcjach przygotowania IN. Zmiana B pozostaje osobnym wariantem
z walidacją i automatycznym powrotem do CSR dla innych układów danych.

Najniższy czas w całym zestawieniu nadal ma CPU z kopcem. Dotychczasowa
Dijkstra-both GPU także jest szybsza od badanych hybryd. Wynik pokazuje
przyspieszenie tych implementacji CPU+GPU, nie ogólną przewagę hybrydy nad GPU.

## Dlaczego te zmiany

W iteracji 13 dla IN lub OUT przygotowanie kryteriów zajmowało około 4,7 ms,
a relaksacje GPU znacznie poniżej 1 ms. Dodatkowe przygotowanie OUT zjadało
oszczędność na fazach. Dlatego pierwsza zmiana dotyczyła CPU.
W nowych profilach bazowych tego samego badania przygotowanie IN lub OUT
ma medianę 4,523 ms,
a sam transfer struktury grafu na GPU około 2,7 ms. To uzasadnia osobne
sprawdzenie zmniejszenia reprezentacji grafu zamiast kolejnej zmiany synchronizacji.

## Zmiana A: minimum na 32-bitowych wagach

W dijkstra_in.cpp dotychczasowe redukcje zapisywały 64-bitowy wynik do elementu
wektora przy każdej krawędzi. Teraz std::min_element znajduje minimum
w 32-bitowym zakresie Weight, a wynik jest konwertowany do Dist i zapisywany
raz na wierzchołek. Pozwala to użyć zoptymalizowanej implementacji biblioteki
standardowej. Nie przypisujemy wyniku konkretnym instrukcjom SIMD bez analizy kodu maszynowego.

Pusty zakres nadal daje INF. Największa legalna waga UINT32_MAX pozostaje
legalną wagą, a nie znacznikiem braku krawędzi. W teście sprawdzono obie sytuacje.
Złożoność O(E), wartości kryteriów, grupy i kernele CUDA nie zmieniają się.
Nie dodano flag CPU/GPU zależnych od konkretnego modelu sprzętu.

## Zmiana B: tylko wagi i jeden właściciel celu

Na CPU sprawdzamy, czy CSR jest pełny, bez pętli i z kolumnami w kolejności
rosnących identyfikatorów z pominięciem źródła. Sprawdzana jest liczba
krawędzi, wszystkie offsety oraz każdy identyfikator celu. Nie wystarcza sam
stopień n-1: test z duplikatem zamiast brakującej krawędzi musi zostać odrzucony.

W poprawnym układzie pozycja wagi krawędzi u→v, dla u != v, wynosi:

    u * (n - 1) + v - (v > u ? 1 : 0)

GPU dostaje istniejący wektor wag, bez budowania nowej macierzy i bez
przesyłania row oraz col. Nie zakładamy symetrii wag: kompletne grafy skierowane
z różnymi wagami w obu kierunkach też są poprawne.

Kernel in_relax_complete przypisuje jeden cel jednemu wątkowi. Wątek czyta
własną starą odległość oraz migawkę kluczy grupy i wybiera najlepszą drogę
przez źródła tej grupy. Zapisuje tylko distances[v]. Dzięki temu nie ma
konkurujących zapisów ani atomicMin, a odległości źródeł nie są czytane
z równolegle modyfikowanej tablicy. Dla n=1 pomijamy krawędź do siebie i nie
czytamy pustego wektora wag.

Jeśli walidacja zawiedzie, ta sama funkcja wraca do ogólnego CSR i starego
kernela z atomicMin. Obsługa grafów niespójnych, niepełnych, nieuporządkowanych,
z pętlami i krawędziami równoległymi pozostaje poprawna. Wynik zawiera dense_used,
co pozwala sprawdzić, czy rzeczywiście użyto nowego backendu.

Walidację, przygotowanie minimów, alokacje, transfery i zwalnianie zasobów
wliczamy do Total. Validation_ms jest częścią preprocessing_ms, nie dodatkowym
czasem do dodania. Nie amortyzowano przygotowania między wywołaniami.

Zmiana B obejmuje razem reprezentację wag i nowy sposób relaksacji.
Nie badano oddzielnie ich wkładu do Total, więc nie przypisujemy całego
przyspieszenia samemu usunięciu atomików.

## Protokół

- Graf pełny 1000 wierzchołków, 999 000 łuków, źródło 0; ten sam
  gr1000_test.tsp co wcześniej, SHA-256 w manifest.json.
- Ryzen 5 3600 i RTX 4070; stałe 256 wątków w bloku i cztery bloki,
  bez dobierania parametrów pod kartę i bez zmiany zegarów lub ustawień systemu.
- Trzy świeże kompilacje: przed, minima i po. Identyczne flagi C++17,
  /O2, /MT, OpenMP, /Zi, /Zo, CUDA -O3, -lineinfo, sm_89.
- 20 rund po osiem wariantów: 160 pomiarów bez profilera. Rotowana kolejność
  i odwracanie kierunku kolejności. Zachowano wszystkie próby.
- Każdy proces przygotowuje wzorzec z kopcem, wykonuje rozgrzewkę i jedno
  mierzone wywołanie. Weryfikuje oba wyniki.
- Nsight Systems: po trzy udane ślady dla sześciu hybryd, 18 łącznie,
  w oddzielnej serii po pomiarach bez profilera. Dwa punkty odniesienia
  CPU/GPU zebrano tylko w serii czasowej.

Total obejmuje pełny koszt metody od grafu gotowego w RAM do wyniku i zwolnienia
zasobów. Wspólne wczytanie i utworzenie grafu, wzorzec i rozgrzewka są poza
zakresem. Jak wcześniej cudaSetDevice i cudaGetDeviceProperties są przed
zegarem Total. Nie jest to pomiar zimnego startu całego procesu.

Porównujemy czasy z tej samej nowej serii, a nie z poprzednich sesji.
Punkt odniesienia GPU-both używa wcześniejszej reprezentacji i kosztu przygotowania;
nie przenoszono na niego kompaktowego backendu z tej iteracji.

## Mediany czasu bez profilera

| Wariant | Total [ms] | Solve [ms] | Przygotowanie [ms] | W tym walidacja [ms] |
|---|---:|---:|---:|---:|
| IN przed | 16,164 | 9,532 | 2,260 | 0,000 |
| IN lub OUT przed | 17,456 | 8,477 | 4,523 | 0,000 |
| IN: szybkie minima | 14,701 | 10,106 | 0,244 | 0,000 |
| IN lub OUT: szybkie minima | 13,140 | 8,444 | 0,515 | 0,000 |
| IN: szybkie minima + pełny graf | 13,233 | 9,910 | 0,791 | 0,542 |
| IN lub OUT: szybkie minima + pełny graf | 12,424 | 8,689 | 1,060 | 0,537 |
| CPU z kopcem | 1,611 | 1,611 | 0,000 | 0,000 |
| Dotychczasowa Dijkstra-both GPU | 10,853 | 2,655 | 0,000 | 0,000 |

## Rozrzut i porównania w rundach

| Wariant | Total min–max [ms] | Q1–Q3 [ms] |
|---|---:|---:|
| IN przed | 15,674–17,917 | 15,980–16,950 |
| IN lub OUT przed | 16,668–19,179 | 16,887–17,997 |
| IN: szybkie minima | 13,522–19,115 | 13,859–15,387 |
| IN lub OUT: szybkie minima | 12,591–21,440 | 12,777–14,930 |
| IN: szybkie minima + pełny graf | 12,291–15,546 | 12,987–14,009 |
| IN lub OUT: szybkie minima + pełny graf | 11,407–14,503 | 11,813–13,121 |
| CPU z kopcem | 1,587–1,862 | 1,601–1,633 |
| Dotychczasowa Dijkstra-both GPU | 10,187–12,161 | 10,596–11,117 |

| Porównanie | Nowy wariant szybszy | Mediana oszczędności w rundzie [ms] |
|---|---:|---:|
| IN przed → IN: szybkie minima | 18/20 | 1,927 |
| IN lub OUT przed → IN lub OUT: szybkie minima | 19/20 | 3,962 |
| IN: szybkie minima → IN: szybkie minima + pełny graf | 17/20 | 1,042 |
| IN lub OUT: szybkie minima → IN lub OUT: szybkie minima + pełny graf | 19/20 | 1,005 |
| IN przed → IN: szybkie minima + pełny graf | 20/20 | 2,955 |
| IN lub OUT przed → IN lub OUT: szybkie minima + pełny graf | 20/20 | 5,052 |

Różnica median i mediana różnic w rundach są różnymi statystykami.
Dodatkowy zysk B jest mniejszy od zysku A dla IN lub OUT. Zakresy prób
się pokrywają; nie obiecujemy przyspieszenia każdego pojedynczego wywołania.

## Nsight Systems: potwierdzone liczby

Liczby i bajty są zgodne we wszystkich trzech śladach każdej konfiguracji.
IN zachowało 94 fazy, IN lub OUT 82 fazy. Wszystkie listy rozmiarów grup są
identyczne między trzema wersjami odpowiedniego kryterium.

| Wariant | Kernele | cudaMemcpy | cudaMalloc / cudaFree | Struktura grafu: kopie / bajty |
|---|---:|---:|---:|---:|
| IN przed | 95 | 192 | 5 / 5 | 3 / 8000008 |
| IN lub OUT przed | 83 | 168 | 5 / 5 | 3 / 8000008 |
| IN: szybkie minima | 95 | 192 | 5 / 5 | 3 / 8000008 |
| IN lub OUT: szybkie minima | 83 | 168 | 5 / 5 | 3 / 8000008 |
| IN: szybkie minima + pełny graf | 95 | 190 | 3 / 3 | 1 / 3996000 |
| IN lub OUT: szybkie minima + pełny graf | 83 | 166 | 3 / 3 | 1 / 3996000 |

Liczba i bajty transferów pętli są niezmienione przez A i B dla danego kryterium:
IN wysyła 94 listy grup i odbiera 95 tablic odległości (z wynikiem końcowym),
IN lub OUT odpowiednio 82 i 83. Łącznie listy grup mają 16 000 B.
Odczyty odległości to 760 000 B dla IN i 664 000 B dla IN lub OUT.
Backend B usuwa dwie alokacje i dwie początkowe kopie, nie zależności między fazami.

## Nsight Systems: czasy

To mediany trzech sum z odpowiednich zakresów, oddzielne od czasów bez profilera.
Czasy CPU w API obejmują oczekiwanie; nie sumujemy ich z czasami operacji GPU.

| Wariant | Kopia grafu na GPU [ms] | CPU w kopii grafu [ms] | Relaksacje GPU [ms] | CPU w odczytach odległości [ms] |
|---|---:|---:|---:|---:|
| IN przed | 2,771 | 3,261 | 0,471 | 8,844 |
| IN lub OUT przed | 2,690 | 3,260 | 0,398 | 7,549 |
| IN: szybkie minima | 2,595 | 2,960 | 0,351 | 8,711 |
| IN lub OUT: szybkie minima | 2,618 | 2,978 | 0,334 | 8,400 |
| IN: szybkie minima + pełny graf | 1,569 | 1,248 | 0,317 | 9,430 |
| IN lub OUT: szybkie minima + pełny graf | 1,580 | 1,220 | 0,386 | 9,052 |

Nie wszystkie czasy GPU spadły. Dla IN lub OUT nowy kernel bez atomików
nie ma niższej sumy czasu niż kernel po samej zmianie A. Korzyść B oceniamy
jako cały backend: mniejszy transfer i mniej zasobów, przy doliczonym sprawdzeniu
układu. Nie deklarujemy poprawy occupancy ani wyników liczników atomików:
nie wykonywano nowej serii Nsight Compute.

## Poprawność

- Przed: 1223 dotychczasowe i 1742 porównania fazowej Dijkstry.
- Po A: 1223 i 1742 porównania oraz test pustych minimów i UINT32_MAX.
- Po A+B: 1223 i 2516 porównań oraz te same testy granic minimów.
- Łącznie 9669 porównań, testy CUDA wykonane we wszystkich trzech wersjach.
- Nowy zestaw po B obejmuje 74 grafy i dwa źródła. Porównuje odległości
  z niezależnym Floydem–Warshallem i kopcem, grupy z CPU oraz faktycznie wybrany backend.
- Pełne uporządkowane grafy z losowymi, niesymetrycznymi wagami oraz
  graf z UINT32_MAX naprawdę wykonują nowy kernel. Graf pełny w innej kolejności
  i graf z duplikatem zamiast brakującej krawędzi muszą wrócić do CSR.
- Zachowano przypadki niespójne, bez krawędzi, singleton, pętle, krawędzie
  równoległe, remisy, długie odległości 64-bitowe i grafy losowe.
- Wszystkie 160 mierzonych wywołań i 160 rozgrzewek dało poprawny wynik.

Definicje starych kerneli są identyczne we wszystkich wersjach; A nie zmienia
w ogóle algorytmy_gpu.cu. Nowy kernel B ma jeden zapisujący wątek na cel i nie
zawiera atomicMin. To własność kodu i podziału pracy, nie pomiar licznika Nsight Compute.

Kopie skorelowano z API przez correlationId; sprawdzono liczby i bajty
w SQLite. Nsight zgłosił ostrzeżenia „Not all CUDA events might have been collected”.
Oczekiwane liczby operacji są zgodne; diagnostyka jest zachowana w CSV.

Jeden proces testowy zatrzymał się po zakończeniu rejestracji i utworzeniu
raportu. Zweryfikowano jego ścieżkę i argumenty, zakończono tylko ten proces,
zachowano ślad w pomiary/failed_captures i powtórzono tę próbę profilowania.
Nie użyto przerwanego śladu w medianach. Seria bez profilera nie była zmieniana.

## Zachowane pliki i odtworzenie

Archiwum lokalne: outputs/Nsight_profilowanie/iteration_014.

- przed/: stan roboczy po iteracji 13, nie utożsamiany z HEAD repozytorium.
- minima/: kod i świeża kompilacja po samej zmianie A.
- po/: kod i świeża kompilacja po A+B.
- zastany/: EXE/PDB z folderu programu przed rozpoczęciem zadania.
- gr1000_test.tsp, manifest.json, kompilacja.cmd.txt, logi kompilacji,
  zmiana_A_minima.patch i zmiana_B_pelny_graf.patch.
- pomiary/czasy.csv, pary.csv, testy_*.log, grupy CSV dla sześciu hybryd.
- pomiary/*.nsys-rep, *.sqlite, *_command.json, api.csv, kopie.csv,
  kernele.csv i diagnostyka.csv. Nieudana próba profilera jest osobno.
- raport.md i podsumowanie.json z medianami i pełnym rozrzutem.

Program.exe w głównym folderze jest kompilacją po A+B. Ogólne in-hybrid
i inout-hybrid używają szybkich minimów. Backend kompaktowy wybiera się jawnie:

    po/program.exe eksperyment-in in-dense-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in inout-dense-hybrid gr1000_test.tsp

Przykłady wersji porównawczych z katalogu archiwum:

    przed/program.exe eksperyment-in inout-hybrid gr1000_test.tsp
    minima/program.exe eksperyment-in inout-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in test

Polecenie diag dopisane na końcu zapisuje grupy i pokazuje dense_used;
validation_ms jest raportowane także bez diagnostyki. Zwykła tabela pięciu
algorytmów konsolowych pozostaje bez zmian.
