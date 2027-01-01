# Iteracja 15: jedna waga na nieskierowaną parę wierzchołków

## Wynik i decyzja

Dodano osobne warianty in-packed-hybrid i inout-packed-hybrid. Na pełnym,
symetrycznym grafie przesyłają na GPU górny trójkąt macierzy wag, bez przekątnej:
wagę A-B przechowujemy tylko raz, zarówno dla odczytu A→B, jak i B→A.
Dotychczasowe in-dense-hybrid i inout-dense-hybrid pozostały dostępne i niezmienione.

Zmniejszenie transferu i tablicy wag na GPU o 50% zostało potwierdzone.
Nie uzyskano jednak potwierdzonego zysku pełnego czasu pojedynczego wywołania.
Pakowanie, sprawdzenie struktury i symetrii kosztują około 2,35-2,39 ms,
co w tym protokole równoważy korzyść z mniejszej kopii.

Nowa reprezentacja pozostaje opcjonalnym eksperymentem oszczędzającym pamięć GPU.
Nie zastępuje poprzedniej jako szybszy wariant. Nie zmieniono domyślnej tabeli
pięciu algorytmów, podziału CPU/GPU, kryteriów IN/OUT ani rozmiaru bloku.

## Pełne czasy bez profilera

Każda konfiguracja ma 20 prób. Pokazujemy mediany całej serii, zachowując
również wszystkie skrajne i niekorzystne wyniki. "Przed" i "po" to świeże
kompilacje i świeże pomiary z jednej serii, bez porównywania czasów z innych sesji.

| Kryterium | Przed [ms] | Jedna waga na parę [ms] | Zmiana mediany | Nowy szybszy w rundzie |
|---|---:|---:|---:|---:|
| IN | 13,947 | 15,072 | +8.06% | 7/20 |
| IN lub OUT | 13,046 | 13,263 | +1.66% | 10/20 |

Dla IN nowy wariant ma wyższą medianę, choć zakresy prób się pokrywają.
Dla IN lub OUT różnica jest niewielka, a wygrane są podzielone 10/20.
Nie ogłaszamy stabilnego pogorszenia o dokładnie podany procent ani przyspieszenia.
Mediana różnic w rundach jest osobną statystyką, a nie różnicą median:

- IN: mediana oszczędności w parach (przed minus po) = -0,445 ms.
- IN lub OUT: mediana oszczędności w parach (przed minus po) = 0,044 ms.

| Wariant | Total [ms] | Solve [ms] | Przygotowanie łącznie [ms] | Samo pakowanie ze sprawdzeniami [ms] |
|---|---:|---:|---:|---:|
| IN: poprzedni pełny zapis | 13,947 | 10,504 | 0,899 | 0,000 |
| IN lub OUT: poprzedni pełny zapis | 13,046 | 9,319 | 1,165 | 0,000 |
| IN: jedna waga na parę | 15,072 | 10,844 | 2,669 | 2,386 |
| IN lub OUT: jedna waga na parę | 13,263 | 8,967 | 2,814 | 2,353 |

Przygotowanie obejmuje minima IN/OUT oraz odpowiednią kontrolę reprezentacji.
W nowej wersji packing_ms obejmuje walidację pełnego uporządkowanego CSR,
alokację tablicy CPU, sprawdzenie wszystkich par symetrii i zapis górnego trójkąta.
Jest podzbiorem preprocessing_ms i Total; nie dodajemy tych kolumn drugi raz.
validation_ms jest osobnym zegarem dawnego wariantu dense (około 0,6 ms),
a w packed wynosi 0, ponieważ ta praca znajduje się w packing_ms.
Nie oznacza to pominięcia walidacji. Nie sumujemy niezależnych median jako bilansu Total.

| Wariant | Minimum-maksimum Total [ms] | Q1-Q3 [ms] |
|---|---:|---:|
| IN: poprzedni pełny zapis | 12,537-17,581 | 13,470-15,130 |
| IN lub OUT: poprzedni pełny zapis | 11,978-14,489 | 12,638-13,536 |
| IN: jedna waga na parę | 13,445-17,262 | 14,355-16,291 |
| IN lub OUT: jedna waga na parę | 12,151-16,091 | 12,587-13,780 |

## Co zmieniono w kodzie

### CPU: przygotowanie zapisu bez duplikatów

Funkcja pack_symmetric_complete_weights w dijkstra_in.cpp:

1. Sprawdza pełny, uporządkowany CSR bez pętli i brakujących/zdublowanych sąsiadów.
2. Dla każdej pary u < v sprawdza, czy w(u,v) == w(v,u).
3. Zapisuje jedną wagę tej pary do nowej tablicy, w kolejności:

       (0,1), (0,2), ..., (0,n-1), (1,2), ..., (n-2,n-1)

Nie usuwamy odwrotnych przejść z grafu. Zmieniamy wyłącznie ich reprezentację:
oba kierunki czytają tę samą wagę. Wagi nadal są 32-bitowe, odległości 64-bitowe.

Koszt przygotowania i zwolnienia nowej tablicy jest wewnątrz mierzonego Total.
Nie zakładamy symetrii na podstawie samej liczby krawędzi. Przy niepasującym
grafie nowy wariant bezpiecznie wraca do ogólnego CSR i kernela in_relax_group.
Dotyczy to grafu skierowanego z niesymetrycznymi wagami, niepełnego, z duplikatami
oraz pełnego, lecz nieuporządkowanego. Flaga packed_used pokazuje faktyczny wybór.

Wspólny obiekt Graph na CPU nadal zawiera pierwotne CSR potrzebne pozostałym
algorytmom i przygotowaniu minimów. Nie przebudowano całego projektu na zapis
trójkątny. Podczas nowego wywołania CPU ma dodatkowy bufor około 2 MB.
Oszczędność 50% dotyczy wag przesyłanych i przechowywanych na GPU, nie całego RAM.

### GPU: odczyt wspólnej wagi dla obu kierunków

Nowy kernel in_relax_packed_complete zachowuje jednego właściciela celu:
jeden wątek odpowiada za distances[v], przegląda migawkę wybranej grupy
i zapisuje najlepszy wynik. Nie używa atomicMin, tak samo jak wcześniejszy dense.

Dla u != v oblicza:

    a = min(u, v)
    b = max(u, v)
    index = a * (2*n - a - 1) / 2 + (b - a - 1)

Pierwszy składnik omija wcześniejsze wiersze górnego trójkąta, drugi wskazuje
element bieżącego wiersza. Zamiana u i v nie zmienia indeksu.
Arytmetyka indeksu używa 64-bitowego Offset, z konwersją przed mnożeniem.
Przekątna jest pomijana, bo nie przechowujemy krawędzi wierzchołka do siebie.

Bezpieczeństwo równoległości jest takie samo jak wcześniej: wątek czyta własną
odległość i niezmienne pary (ID, odległość) wybranej grupy. Nie odczytuje
odległości źródeł zmienianych przez inne wątki podczas kernela.

### CPU/GPU w każdej fazie

CPU nadal oblicza m oraz próg OUT, wybiera grupę spełniającą IN lub OUT,
zatwierdza ją i wysyła jej klucze. GPU wykonuje relaksację i odsyła tablicę
odległości. Nie wprowadzono przypiętej pamięci, async, streamów ani CUDA Graphs.
Zmiana reprezentacji nie zmniejsza liczby synchronizacji między fazami.

## Nsight Systems: liczby i bajty

Zebrano po trzy ślady każdej z czterech konfiguracji: 12 raportów i eksportów SQLite.
Zgodność liczby operacji i bajtów sprawdzono w każdym śladzie przez correlationId.

| Metryka | Przed | Jedna waga na parę |
|---|---:|---:|
| Wagi grafu na GPU | 999 000 | 499 500 |
| Bajty początkowej kopii grafu H→D | 3 996 000 | 1 998 000 |
| Początkowe kopie grafu | 1 | 1 |
| cudaMalloc / cudaFree | 3 / 3 | 3 / 3 |
| Fazy IN | 94 | 94 |
| Fazy IN lub OUT | 82 | 82 |
| Wszystkie kernele IN / IN lub OUT | 95 / 83 | 95 / 83 |
| Wszystkie cudaMemcpy IN / IN lub OUT | 190 / 166 | 190 / 166 |

Wagi zajmują 3,996 MB przed i 1,998 MB po (MB dziesiętne).
Poza nimi nadal istnieją tablica odległości i bufor grupy.
Listy grup mają łącznie 16 000 B w obu wersjach. IN odbiera 95 tablic odległości
(760 000 B z końcowym odczytem), a IN lub OUT 83 (664 000 B).
Te transfery pętli nie zmieniły liczby ani rozmiaru.

## Nsight Systems: czasy

Poniższe wartości są medianami trzech sum z profilera, oddzielnymi od serii Total.
CPU w cudaMemcpy może czekać na kernel i zakończenie wcześniejszych operacji.
Nie sumujemy czasu API CPU z czasem GPU jako niezależnych kosztów.

| Wariant | Kopia grafu na GPU [ms] | CPU w kopii grafu [ms] | Suma relaksacji GPU [ms] | CPU w odczytach odległości [ms] |
|---|---:|---:|---:|---:|
| IN: poprzedni pełny zapis | 1,653 | 1,202 | 0,389 | 9,875 |
| IN lub OUT: poprzedni pełny zapis | 1,562 | 1,122 | 0,277 | 8,297 |
| IN: jedna waga na parę | 0,602 | 0,149 | 0,315 | 9,374 |
| IN lub OUT: jedna waga na parę | 0,602 | 0,159 | 0,310 | 8,694 |

Mniejsza kopia grafu rzeczywiście trwa krócej: około 0,602 ms zamiast 1,56-1,65 ms.
To poprawa transferu, ale nie dowód przyspieszenia całego algorytmu.
Pakowanie i sprawdzenie symetrii na CPU zwiększa przygotowanie z około
0,90/1,16 ms do 2,67/2,81 ms (odpowiednio IN / IN lub OUT).

Nie wszystkie czasy kerneli się poprawiły. Dla IN lub OUT suma relaksacji
w tych śladach wzrosła z około 0,277 do 0,310 ms. Zmienia się indeksowanie
i wzorzec dostępu do wag; bez analizy liczników nie przypisujemy różnicy
konkretnemu mechanizmowi pamięci. Dla IN suma spadła, lecz Total nie zyskał.

Największy pozostający zakres API obejmuje odczyty odległości i oczekiwanie
na wyniki kolejnych faz: około 8-10 ms pod profilerem. Ten eksperyment go
nie usuwa, bo CPU nadal potrzebuje zaktualizowanych odległości do kolejnej grupy.
Nie traktujemy całego czasu w cudaMemcpy jako czasu przesyłania bajtów po PCIe.
Nie wykonano nowej serii Nsight Compute i nie deklarujemy poprawy occupancy,
przepustowości DRAM ani liczby transakcji pamięci na podstawie samych bajtów H→D.

## Poprawność

- Przed: 1223 porównania głównego zestawu i 2516 fazowej Dijkstry (3739 łącznie).
- Po: 1223 porównania głównego zestawu i 3528 fazowej Dijkstry (4751 łącznie).
- Łącznie 8490 porównań obu kompilacji; testy CUDA rzeczywiście wykonane.
- Zestaw po zmianie obejmuje 84 grafy i dwa źródła, odniesienie do niezależnego
  Floyda-Warshalla i Dijkstry z kopcem, zgodność grup z CPU i faktyczny wybór backendu.
- Dodano pełne symetryczne grafy o rozmiarach 2, 3, 4, 8, 17, 33 i 65,
  największą wagę UINT32_MAX oraz przypadek asymetrii dopiero w ostatniej parze.
- Każda spakowana waga i kolejność par są sprawdzane niezależnie na CPU.
  Symetryczny singleton poprawnie nie odczytuje pustej tablicy wag.
- Pozostają testy grafów skierowanych, nieuporządkowanych, niepełnych,
  niespójnych, pętli, krawędzi równoległych i odległości przekraczających 32 bity.
- Na grafie 1000 listy rozmiarów wszystkich grup są identyczne przed/po:
  94 IN i 82 IN lub OUT. Wszystkie 80 wywołań mierzonych i 80 rozgrzewek
  sprawdzono względem wyniku CPU z kopcem.
- Wszystkie stare definicje kerneli pozostały identyczne; dodano jeden nowy kernel.

## Protokół i granica pomiaru

Ten sam gr1000_test.tsp co w iteracji 14, źródło 0, 1000 wierzchołków,
999 000 łuków odpowiadających 499 500 parom nieskierowanym. SHA-256 w manifest.json.
CPU Ryzen 5 3600 i GPU RTX 4070; blok 256 wątków, cztery bloki, bez nowego strojenia.

Obie wersje skompilowano przez cmd.exe z identycznymi flagami: C++17, /O2,
/MT, /openmp, /Zi, /Zo, CUDA -O3, -lineinfo, sm_89. Architektura i flagi są
dotychczasowe, bez zmiany między wersjami. Komenda kompilacji jest zachowana.

20 rund x 4 warianty = 80 wywołań bez profilera, rotowana i odwracana kolejność.
Każdy proces wykonuje ten sam niezależny wzorzec, rozgrzewkę i jedno mierzone wywołanie.
Total obejmuje przygotowanie kryteriów, kontrolę reprezentacji, pakowanie,
alokacje CPU/GPU, transfery, obliczenia, koordynację, końcowy odczyt i zwolnienie
zasobów. Wczytanie wspólnego grafu z pliku i wzorzec są poza pomiarem,
tak jak wcześniej. Dotychczasowe cudaSetDevice/GetDeviceProperties są przed zegarem.
Nie amortyzowano pakowania ani transferu między wywołaniami.

Pierwszy start Nsight został zablokowany w ograniczonym środowisku i nie
wytworzył śladu. Po sprawdzeniu PID, ścieżki i argumentów zatrzymano tylko ten
proces, zachowano jego logi w failed_captures i powtórzono serię poza sandboxem.
W poprawnej rejestracji Nsight na Windows nie przekazuje stdout programu,
mimo show-output=true; zachowano komunikaty końca zakresu i eksporty SQLite.
Wyniki poprawności są zapisane osobno w uruchomieniach diagnostycznych i czasowych.
Ostrzeżenia profilera są zachowane w diagnostyka.csv. Nie usuwano żadnej próby czasowej.

## Uruchamianie i zachowane wersje

Z folderu SSSP_konsola, z właściwą ścieżką do grafu:

    program.exe eksperyment-in inout-dense-hybrid ..\Nsight_profilowanie\iteration_015\gr1000_test.tsp
    program.exe eksperyment-in inout-packed-hybrid ..\Nsight_profilowanie\iteration_015\gr1000_test.tsp
    program.exe eksperyment-in in-packed-hybrid ..\Nsight_profilowanie\iteration_015\gr1000_test.tsp
    program.exe eksperyment-in test

diag dopisane na końcu zapisuje grupy. packed_used=1 potwierdza nową reprezentację;
packed_used=0 oznacza bezpieczny powrót do CSR. dense_used=1 przy packed oznacza
pełny backend wagowy, nie podwójną tablicę wag. packing_ms raportuje koszt przygotowania.

Archiwum lokalne outputs/Nsight_profilowanie/iteration_015 zawiera:

- przed/: poprzednie źródła i świeżą kompilację starego wariantu;
- zastany/: EXE/PDB z folderu programu przed rozpoczęciem zadania;
- po/: nowe źródła i kompilację ze wszystkimi dotychczasowymi i nowymi wariantami;
- gr1000_test.tsp, manifest.json z SHA-256, kompilacja.cmd.txt i zmiana.patch;
- pomiary/czasy.csv, pary.csv, testy i grupy, 12 nsys-rep/SQLite, API, kopie i kernele;
- raport.md, podsumowanie.json oraz kopie skryptów pomiarowych i raportujących.

Poprzedni kod i warianty pozostają dostępne. Nowy EXE w SSSP_konsola udostępnia
oba zapisy jako osobne polecenia. Nie zmieniono PDF i nie wykonano commita ani push.

## Odpowiedź do obrony

"W grafie nieskierowanym obie strony połączenia mają tę samą wagę, więc
sprawdziłem zapis jednej wagi na parę. Nsight potwierdził o połowę mniej
bajtów grafu i krótszą kopię na GPU. Pełny czas nie zyskał, bo w każdym
wywołaniu dochodzi przygotowanie i weryfikacja nowej tablicy na CPU.
Zachowałem tę wersję jako oszczędzającą pamięć, lecz nie zastąpiłem nią
poprzedniej jako szybszą. Sam spadek transferu nie wystarcza do takiej decyzji."
