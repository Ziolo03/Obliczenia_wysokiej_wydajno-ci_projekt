# Iteracja 13: IN lub OUT w hybrydzie CPU+GPU

## Wynik i decyzja

Wdrożono osobny wariant inout-hybrid, pozostawiając in-hybrid jako dotychczasowe
IN. Zachowano też źródła i binaria sprzed iteracji. GPU relaksuje grupę tym
samym kernelem; CPU wybiera teraz wierzchołki spełniające IN albo OUT.

Na grafie 1000 liczba faz spadła z 94 do 82, liczba kerneli z 95 do 83,
a kopiowań z 192 do 168. To potwierdzone ograniczenie komunikacji.
Nie uzyskano jednak przyspieszenia pełnego wywołania w tej serii:
mediana Total wyniosła 26,896 ms przed i 27,368 ms po (+1.75%).
Nowy wariant wygrał 12 z 30 par, zakresy pomiarów
znacznie się pokrywają. Nie deklarujemy ani stabilnego zysku, ani uniwersalnej
regresji tej wielkości. Wariant pozostaje eksperymentalny i nie zastępuje IN.

Główne ograniczenie: dodatkowe przygotowanie minOutgoing na CPU równoważy
oszczędność czasu faz. Obserwacja samego Solve lub liczby transferów dałaby
niepełny wniosek. Decyzję opieramy na Total wraz z całym przygotowaniem.

## Implementacja

Przygotowanie minIncoming pozostało takie samo. Dla nowego wariantu CPU
dodatkowo wyznacza minOutgoing[u], czyli minimalną wagę krawędzi wychodzącej
z u; dla braku krawędzi przyjmuje INF. Oba przejścia po krawędziach są
wykonywane w każdym wywołaniu i wliczane do Total i preprocessing_ms.

Na początku fazy CPU oblicza:

    m = min d[u] po niezatwierdzonych wierzchołkach z d[u] < INF
    L = min (d[u] + minOutgoing[u]) po tych samych kandydatach

Do grupy trafia niezatwierdzony v z d[v] < INF, dla którego zachodzi:

    IN:  d[v] - m <= minIncoming[v]
    LUB
    OUT: d[v] <= L

Odejmowanie w IN jest bezpieczne, ponieważ d[v] >= m. Sumowanie w OUT
jest nasycane do INF, aby uniknąć przepełnienia. Wierzchołek bez krawędzi
wychodzących nie obniża L. Gdy wszystkie takie minima są INF, OUT może
zatwierdzić pozostałe osiągalne wierzchołki: nie ma już drogi poprawy przez
wyjście z frontu. Nie wybieramy wierzchołków o odległości INF.

Obliczenie L połączono z istniejącym skanem minimum na CPU. Po wyborze grupy
przesyłana jest jej migawka kluczy (odległość, ID), wykonywany kernel
in_relax_group i odczytywana tablica odległości. Nie zmieniono atomicMin,
konfiguracji siatki, układu CSR ani kolejności transferów.

To statyczne kryteria Crausera połączone alternatywą, zachowujące label-setting
i dokładne odległości. Nie jest to dowolne zwiększanie grup.
Podstawa: [Kainer i Träff, 2019, kryteria statyczne, równania 4–5](https://arxiv.org/pdf/1903.12085).

Zmiany w plikach:

- dijkstra_in.h: opcjonalny parametr use_out, domyślnie false.
- dijkstra_in.cpp: minOutgoing i CPU-owa implementacja odniesienia IN lub OUT.
- algorytmy_gpu.cu: dodatkowy warunek wyboru grup wyłącznie w hybrydzie.
- eksperyment_in.cpp: warianty inout-hybrid i inout-cpu oraz testy.

IN na CPU i GPU, dwie wcześniejsze Dijkstry, Bellman–Ford i Delta-stepping
pozostają dostępne. Wariant GPU IN lub OUT nie został dodany w tej iteracji;
przekazanie use_out dla Mode::Gpu jest odrzucane. Definicje wszystkich kerneli
__global__ są identyczne przed i po, co sprawdzono przed kompilacją.
Nie powrócono do przypiętych buforów ani asynchronicznych kopii z iteracji 12.

## Protokół

- Ten sam gr1000_test.tsp co w iteracjach 9–12: 1000 wierzchołków,
  999 000 łuków, pełny graf GEO, źródło 0. SHA-256 w manifest.json.
- Ryzen 5 3600 i RTX 4070, 256 wątków w bloku, cztery bloki relaksacji.
- Przed: świeża kompilacja stanu sprzed zmian, polecenie in-hybrid.
  Po: świeża kompilacja nowego stanu, polecenie inout-hybrid.
- Identyczne flagi: C++17, /O2, /MT, OpenMP, /Zi, /Zo, CUDA -O3,
  -lineinfo, sm_89. Komenda i logi zachowane w archiwum.
- 30 par bez profilera, 60 pomiarów. Naprzemienna kolejność daje po 15
  uruchomień obu porządków. Nie odrzucano skrajnych ani niekorzystnych prób.
- Każdy proces przygotowuje wzorzec z kopcem, wykonuje rozgrzewkę
  i jedno mierzone wywołanie; sprawdza poprawność obu wyników.
- Po trzy ślady Nsight Systems każdej wersji, z przeplataną kolejnością.
  Zakres cudaProfilerApi obejmuje jedno wywołanie po rozgrzewce.

Total obejmuje przygotowanie kryteriów, alokacje, transfer grafu i buforów,
obliczenia, koordynację, końcowy odczyt i zwolnienie zasobów. Nie amortyzowano
minOutgoing ani kopiowania grafu między wywołaniami. Wczytanie wspólnego grafu
do RAM, wzorzec i rozgrzewka są poza pomiarem. Jak wcześniej cudaSetDevice
i cudaGetDeviceProperties są przed początkiem zegara Total.

Starszych czasów z iteracji 11/12 nie użyto do obliczania poprawy: obie
wersje zmierzono ponownie w jednej serii. Czasy w kolejnych sesjach są zmienne.

## Grupy

| Metryka | IN | IN lub OUT |
|---|---:|---:|
| Fazy | 94 | 82 |
| Średnia wielkość grupy | 10,638 | 12,195 |
| Mediana wielkości grupy | 11,000 | 12,000 |
| Najmniejsza grupa | 1 | 1 |
| Największa grupa | 22 | 25 |
| Zatwierdzone wierzchołki | 1000 | 1000 |

Liczba faz zmalała o 12,8%. Pełne listy grup są w pomiary/przed/ i pomiary/po/.
IN w nowym pliku EXE nadal daje te same 94 grupy co zachowana wersja sprzed
zmian. CPU i hybryda IN lub OUT dają identyczne 82 grupy.

## Pełne czasy bez profilera

| Metryka [ms] | IN, przed | IN lub OUT, po |
|---|---:|---:|
| Total, mediana | 26,896 | 27,368 |
| Total, minimum | 19,816 | 21,611 |
| Total, maksimum | 34,300 | 46,255 |
| Total, Q1 | 23,338 | 25,509 |
| Total, Q3 | 29,194 | 29,678 |
| Solve, mediana | 16,648 | 14,454 |
| Przygotowanie kryteriów, mediana | 2,378 | 4,717 |

Nowy wariant wygrał 12/30 par. Mediana różnic
po-przed w parach wyniosła +0,548 ms;
różnica median Total +0,472 ms. To różne statystyki. Rozrzut jest duży,
dlatego nie ogłaszamy pewnego pogorszenia o dokładnie podany procent.

Mediana Solve spadła o około 2,194 ms, ale mediana przygotowania wzrosła
o około 2,339 ms. Są to pomocnicze przekroje; nie sumujemy niezależnych
median jako dokładnego bilansu całego wywołania. Główny Total nie zyskał.

## Nsight Systems

Liczby i bajty są zgodne we wszystkich trzech śladach każdej wersji.

| Metryka | IN | IN lub OUT |
|---|---:|---:|
| Inicjalizacja, kernele | 1 | 1 |
| Relaksacja, kernele | 94 | 82 |
| Wszystkie uruchomienia kerneli | 95 | 83 |
| Wszystkie cudaMemcpy | 192 | 168 |
| cudaMalloc / cudaFree na GPU | 5 / 5 | 5 / 5 |
| Graf H→D: kopie / bajty | 3 / 8 000 008 | 3 / 8 000 008 |
| Lista grup H→D: kopie / bajty | 94 / 16 000 | 82 / 16 000 |
| Odległości i wynik D→H: kopie / bajty | 95 / 760 000 | 83 / 664 000 |

Tablica minOutgoing pozostaje na CPU, nie zwiększa transferu grafu.
Łączna liczba przesłanych kluczy grup nadal wynosi 1000. Oszczędzono
12 wysłań listy i 12 odczytów odległości. Końcowy odczyt pozostawiono.

Czasy poniżej to mediany trzech sum z odpowiednich zakresów. API obejmuje
również oczekiwanie; nie sumujemy go z czasem kerneli lub kopii GPU.
Nie odejmujemy czasów profilu od Total z osobnej serii bez profilera.

| Metryka [ms] | IN | IN lub OUT |
|---|---:|---:|
| CPU we wszystkich cudaMemcpy | 26,327 | 24,741 |
| CPU w odczytach odległości i wyniku | 19,587 | 18,345 |
| Te same transfery D→H na GPU | 0,222 | 0,349 |
| CPU w cudaLaunchKernel | 1,081 | 1,100 |
| Suma czasu relaksacji na GPU | 0,526 | 0,709 |

Mniej uruchomień nie oznacza automatycznie krótszego łącznego czasu GPU:
w tej serii profili suma czasu relaksacji wzrosła, choć definicja kernela
i liczba relaksowanych krawędzi nie zmieniły się. Podział na grupy jest inny.
Nie ustalano dokładnej przyczyny wzrostu przez Nsight Compute i nie
przypisujemy go bez pomiarów np. konkretnej przyczynie konfliktów atomików.
Potwierdzonym wynikiem tej iteracji jest redukcja liczby operacji, nie
przyspieszenie wszystkich metryk ani pełnego wywołania.

## Poprawność

- Przed: 1223 dotychczasowe i 1188 porównań IN, testy CUDA wykonane.
- Po: 1223 dotychczasowe i 1742 porównania IN / IN lub OUT,
  testy CUDA wykonane. Razem w obu wersjach: 5376 porównań.
- Rozszerzony zestaw obejmuje 67 grafów i dwa źródła. Wzorce:
  niezależny Floyd–Warshall i kopiec. Sprawdzane są odległości,
  rozmiary grup, liczba faz i liczba zatwierdzonych względem osiągalności.
- Testy obejmują singleton, brak krawędzi, grafy niespójne, liście bez
  wyjścia, krawędzie równoległe, pętle, remisy, długie odległości 64-bitowe,
  łańcuch i grafy losowe, z diagnostyką i bez.
- Nowy celowany przypadek ma w drugiej fazie wierzchołek tylko-IN
  i drugi tylko-OUT. Oczekuje grup IN [1,2,2] oraz IN lub OUT [1,3,1],
  zabezpieczając przed użyciem AND lub zastąpieniem IN samym OUT.
- Wszystkie 60 mierzonych wywołań oraz 60 rozgrzewek dało poprawny wynik.

Liczby kerneli, kopii, bajtów i alokacji sprawdzono w SQLite. Zdarzenia
kopii skorelowano z API przez correlationId. Nsight zgłosił we wszystkich
śladach ostrzeżenie „Not all CUDA events might have been collected”.
Oczekiwane liczby operacji są zgodne; diagnostyka jest zachowana w CSV.

## Zachowane pliki i odtworzenie

Archiwum lokalne: outputs/Nsight_profilowanie/iteration_013.

- przed/ i po/: źródła oraz świeżo skompilowane EXE/PDB obu wersji.
- zastany/: EXE/PDB sprzed rozpoczęcia zadania.
- gr1000_test.tsp, manifest.json z SHA-256, zmiana.patch,
  kompilacja.cmd.txt i logi kompilacji.
- pomiary/czasy.csv, pary.csv, testy_*.log, grupy CSV przed i po.
- pomiary/*.nsys-rep, *.sqlite, *_command.json, api.csv, kopie.csv,
  kernele.csv i diagnostyka.csv.
- raport.md oraz podsumowanie.json.

Program.exe w głównym folderze zawiera obie hybrydy. Przykłady z katalogu archiwum:

    po/program.exe eksperyment-in in-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in inout-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in inout-cpu gr1000_test.tsp diag
    po/program.exe eksperyment-in test

Przed/program.exe uruchamia poprzedni kod IN. Normalna tabela pięciu
algorytmów pozostaje bez zmian. IN lub OUT nie jest promowane do roli
domyślnej szybszej metody na podstawie tych wyników.
