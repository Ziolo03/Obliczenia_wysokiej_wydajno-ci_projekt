# Iteracja 17: wieloblokowy persistent IN lub OUT na GPU

## Wynik i decyzja

Wdrożono opcjonalnie wybierany, wieloblokowy kernel inout_persistent z cooperative
launch i barierami całej siatki. W obsługiwanym trybie GPU jest teraz wybierany
automatycznie. Dawny przebieg z wieloma kernelami pozostaje dostępny jako gpu-staged;
gpu-persistent wymusza nowy backend. Nie dodano trzeciej Dijkstry ani nowych
wierszy głównej tabeli: nadal cztery algorytmy i trzy tryby.

Na tym samym grafie 1000 mediana pełnego Total spadła
12,832 → 4,634 ms, czyli o 63.89% (około 2.77 razy krótszy czas).
Nowa wersja wygrała 20/20 par z poprzednią. Zachowujemy zmianę jako domyślną
organizację IN lub OUT GPU przy dostępności poprawnego cooperative launch.

To poprawa wykonania tego samego algorytmu, nie zmiana kryteriów ani danych.
CPU i hybryda nadal działają jak wcześniej. PDF pozostawiono bez zmian.

## Wąskie gardło przed zmianą

Diagnoza na stanie 715105e wykazała 415 uruchomień kerneli, 83 odczyty
licznika grupy i duże przerwy między małymi obliczeniami. Zwykła Dijkstra
wykonywała całą pętlę wewnątrz jednego kernela, dlatego liczba faz 82 versus
1000 nie była porównaniem liczby zleceń GPU. W IN lub OUT samą arytmetykę
ograniczała organizacja i częste powroty do hosta.

## Co zmieniono w kodzie

### Pętla wykonuje się w jednym wieloblokowym kernelu

1. Każdy blok wyznacza lokalne minima dla m oraz L.
2. grid.sync zapewnia ukończenie i widoczność wszystkich minimów blokowych.
3. Blok 0 łączy minima, zapisuje m i L i zeruje licznik grupy.
4. Po barierze wszystkie bloki wybierają grupę warunkiem IN LUB OUT.
5. Kolejna bariera gwarantuje kompletną, niezmienną migawkę kluczy grupy.
6. Bloki relaksują grupę. Po barierze wolno obliczyć następną fazę.
7. Brak skończonych niezatwierdzonych odległości kończy pętlę wspólnie
   dla całej siatki. CPU odczytuje stan i odległości dopiero po kernelu.

Zachowano te same statyczne minima IN/OUT, nasycanie sum do INF oraz
64-bitowe odległości i indeksy. W pełnym zapisie jeden wątek jest właścicielem
celu, więc zapisuje distances[v] bez atomika. W ogólnym CSR konkurujące źródła
nadal używają atomicMin. Obsługiwany jest także wcześniejszy zapis pakowany.

### Poprawna synchronizacja i limit bloków

Użyto cooperative_groups::this_grid().sync i cudaLaunchCooperativeKernel.
Samo __syncthreads nie synchronizuje różnych bloków. Wszystkie wątki
uczestniczą w każdej barierze całej siatki, a warunek końca jest wspólny.
Powtórne użycie współdzielonej pamięci redukcji ma dodatkowe bariery bloku.

Kod sprawdza cooperativeLaunch i cudaOccupancyMaxActiveBlocksPerMultiprocessor.
Siatka jest ograniczana do liczby bloków mogących jednocześnie rezydować na GPU;
zapobiega to niepoprawnemu cooperative launch. Nie dobieramy najlepszego bloku
ani parametrów pod kartę: domyślny blok nadal ma 256 wątków, dla grafu 1000
pozostały cztery bloki, tak samo jak przed zmianą.

Tryb Automatic przy braku możliwości cooperative launch zachowuje stary
przebieg. Wymuszony Persistent wymaga wsparcia i zgłasza błąd, zamiast udawać,
że go użył. Obsłużono także błąd braku wsparcia lub zbyt dużej siatki w launch
dla Automatic. result.persistent_used pokazuje faktyczny wybór.

Test na grafie 50 000 przy bloku 1024 żądał 49 bloków i faktycznie użył 46,
z poprawnymi odległościami i grupami. W CSV effective_grid raportuje rzeczywistą
siatkę, również po takim ograniczeniu, zamiast samej wartości żądanej.

Podstawa API i gwarancji synchronizacji:
https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html

## Pełne czasy bez profilera

20 rund, pięć konfiguracji w rotowanej kolejności: 100 mierzonych wywołań.
Każda konfiguracja wystąpiła cztery razy na każdej z pięciu pozycji.
Każdy proces wykonał jedną rozgrzewkę i niezależnie zweryfikował oba wyniki
względem CPU z kopcem. Zachowano wszystkie próby i skrajne wyniki.

| Wariant | Total, mediana [ms] | Solve, mediana [ms] | Min-max Total [ms] | Q1-Q3 [ms] |
|---|---:|---:|---:|---:|
| IN lub OUT GPU przed | 12,832 | 8,757 | 11,621-13,935 | 12,368-13,136 |
| IN lub OUT GPU persistent | 4,634 | 0,796 | 4,445-7,435 | 4,556-5,054 |
| Stary przebieg w nowym EXE | 12,512 | 8,718 | 11,678-19,646 | 12,069-12,882 |
| Zwykła Dijkstra GPU | 6,637 | 2,112 | 6,344-8,320 | 6,570-6,737 |
| Zwykła Dijkstra CPU | 1,753 | 1,753 | 1,718-1,848 | 1,732-1,770 |

| Porównanie | Persistent szybszy w rundzie | Mediana oszczędności w parach [ms] |
|---|---:|---:|
| IN lub OUT GPU przed → persistent | 20/20 | 7,973 |
| Stary przebieg w nowym EXE → persistent | 20/20 | 7,850 |
| Zwykła Dijkstra GPU → persistent | 19/20 | 2,085 |
| Zwykła Dijkstra CPU → persistent | 0/20 | -2,865 |

Kontrola gpu-staged w nowym EXE potwierdza podobny koszt starej organizacji,
bez odwoływania się do czasów z innych sesji. Nowy IN lub OUT ma w tej serii
także niższą medianę niż zwykła Dijkstra GPU: 4,634 versus
6,637 ms, wygrane 19/20 par.
CPU z kopcem nadal ma niższą medianę (1,753 ms),
więc nie ogłaszamy przewagi GPU nad CPU ani nad innymi algorytmami.

Total obejmuje przygotowanie kryteriów i reprezentacji, kontrolę cooperative
launch, alokacje, transfery, obliczenia, odczyt stanu i wyniku oraz zwolnienie
zasobów roboczych. Wczytanie wspólnego grafu z pliku, wynik referencyjny,
rozgrzewka i dotychczasowe cudaSetDevice/GetDeviceProperties są przed pomiarem.
Nie amortyzowano grafu ani zasobów między wywołaniami. Nie dodajemy median
poszczególnych zakresów jako dokładnego bilansu całego Total.

## Nsight Systems: liczby i bajty

Po trzy nowe ślady każdej wersji. Liczby sprawdzono w każdym eksporcie SQLite,
kopie skorelowano z API przez correlationId.

| Metryka | Przed | Persistent |
|---|---:|---:|
| Niepuste fazy / grupy | 82 | 82 |
| Bloki głównego kernela relaksującego | 4 | 4 |
| Wątki na blok | 256 | 256 |
| Wszystkie uruchomienia kerneli | 415 | 2 |
| Odczyty licznika w pętli | 83 | 0 |
| Wszystkie cudaMemcpy | 87 | 5 |
| Wszystkie cudaMemset | 83 | 0 |
| cudaMalloc / cudaFree | 11 / 11 | 9 / 9 |
| Początkowe kopie H→D | 3 | 3 |
| Początkowe bajty H→D | 4 012 000 | 4 012 000 |

Przed: in_initialize 1, inout_find_bounds 83, finish_min 166,
inout_select 83 i in_relax_complete 82. Po: in_initialize 1 i inout_persistent 1.
API po zmianie to jedno cudaLaunchKernel i jedno cudaLaunchCooperativeKernel.
Nie wolno liczyć tylko cudaLaunchKernel i twierdzić, że zniknął kernel inicjalizacji.

Dane początkowe nadal mają 3 996 000 B wag i po 8000 B dwóch tablic minimów.
Przed CPU odbierał 83x4 B licznika oraz 8000 B odległości. Po odbiera raz
24 B końcowego InOutState i raz 8000 B odległości. Końcowy odczyt stanu
zastępuje odczyty po fazach, lecz nie znikają wszystkie odczyty GPU→CPU.
W diagnostyce dodatkowo odbiera się grupy; nie włączano jej podczas benchmarku.

## Nsight Systems: czasy

To mediany trzech sum lub zakresów pod profilerem, oddzielne od serii Total.
Czas API może obejmować oczekiwanie i nakładać się z pracą GPU.

| Metryka [ms] | Przed | Persistent |
|---|---:|---:|
| Suma czasu wszystkich kerneli | 0,836 | 0,662 |
| CPU we wszystkich API launch | 1,872 | 0,048 |
| GPU: początkowe kopie danych | 1,594 | 1,565 |
| CPU we wszystkich cudaMemcpy | 10,776 | 2,955 |
| Od inicjalizacji do końcowego odbioru | 11,052 | 0,769 |
| Przerwy bez zarejestrowanej pracy procesu GPU | 10,089 | 0,103 |

Czas CPU w 83 odczytach licznika wynosił
8,642 ms. Po zmianie
takich odczytów nie ma. Jeden końcowy odczyt stanu trwał na CPU
0,774 ms, głównie
czekając na cały kernel; sama jego kopia na GPU trwała około
0,001 ms.

W zakresie inicjalizacja→wynik udział przerw bez zarejestrowanej pracy CUDA
badanego procesu spadł z
91.29% do
13.45%.
To długość zakresu minus unia przedziałów kerneli, kopii i memset,
a nie globalny sprzętowy licznik bezczynności GPU. Nie opisuje innych procesów.

Główny oczekiwany efekt jest potwierdzony: zniknęły wielokrotne uzgodnienia
z hostem i duże przerwy między małymi zadaniami. Transfer początkowy się
zasadniczo nie zmienił. Mniej alokacji wynika z zastąpienia buforów m/L/licznika
jednym stanem pętli. Suma czasu kerneli również spadła, ale główny zysk
całości pochodzi z organizacji wykonania.

Systems rejestruje również duży koszt cudaProfilerStart podczas rozpoczęcia
pomiaru. To narzut profilera poza zegarem metody; nie dopisujemy go do Total.

## Nsight Compute: occupancy i zasoby

Trzy próbki starej fazy 40 (pięć kerneli) i trzy całego nowego persistent.
Nie porównujemy ich czasu wykonania jako identycznej ilości pracy:
persistent obejmuje wszystkie 82 fazy. Czasy pełnej metody pod Compute
zawierają replay i nie służą benchmarkowi. Poniżej mediany próbek liczników.

| Kernel | Bloki | Wątki/blok | Osiągnięta occupancy [%] | Teoretyczna occupancy [%] | Rejestry/wątek | SM throughput [%] |
|---|---:|---:|---:|---:|---:|---:|
| inout_find_bounds | 4 | 256 | 15,299 | 100,000 | 31 | 0,794 |
| finish_min | 1 | 256 | 13,887 | 100,000 | 20 | 0,169 |
| inout_select | 4 | 256 | 13,258 | 100,000 | 22 | 0,216 |
| in_relax_complete | 4 | 256 | 16,545 | 100,000 | 28 | 0,838 |
| inout_persistent | 4 | 256 | 16,681 | 100,000 | 39 | 0,816 |

Nowy kernel ma 39 rejestrów na wątek i osiągniętą occupancy około 16,68%.
To nie duży skok względem starej relaksacji. Duże przyspieszenie nie wymagało
zwiększenia occupancy: usunięto przede wszystkim przerwy i pracę hosta w pętli.
Cztery bloki nadal mogą wykorzystać najwyżej cztery z 46 SM naraz.
Pozostają koszty początkowe, transfer grafu i ograniczona wielkość zadania.
Nie twierdzimy, że nowy kernel wypełnia całą kartę albo kończy wszystkie możliwości optymalizacji.

## Poprawność

- Przed: 1184 porównania głównego zestawu i 2520 IN lub OUT, razem 3704.
- Po: 1184 porównania głównego zestawu i 4537 IN lub OUT, razem 5721.
- Łącznie 9425 porównań obu kompilacji, plus walidacje parametrów i minimów.
- Nowy zestaw obejmuje 84 grafy i dwa źródła z niezależnym Floydem-Warshallem
  i kopcem. Sprawdza odległości, grupy, liczbę osiągalnych oraz faktyczny backend.
- Sprawdzono Automatic, jawny Staged i Persistent dla pełnego, CSR i pakowanego
  zapisu, zarówno z diagnostyką, jak i bez. Wymuszony persistent rzeczywiście
  musiał się wykonać, a nie przejść po cichu na stary kod.
- Testy obejmują puste zakresy, singleton, nieosiągalne wierzchołki, grafy
  skierowane, pętle, duplikaty, remisy, UINT32_MAX i odległości 64-bitowe.
- Dodatkowy graf 50 000 potwierdził poprawność grid-stride i rezydentnej siatki
  ograniczonej z 49 do 46 bloków. Wymuszony persistent w hybrydzie jest odrzucany.
- Graf 1000 zachował identyczne 82 grupy przed, po, w starym przebiegu nowego EXE,
  w jawnie wymuszonym persistent oraz na CPU i w hybrydzie.
- Sprawdzono bloki 32, 128, 512 i 1024 oraz domyślne 256.
- Wszystkie 100 mierzonych wywołań i 100 rozgrzewek dało poprawny wynik.
- Osobne końcowe uruchomienie głównego programu: 12 poprawnych wierszy,
  60 poprawnych prób, effective_grid=4 i 82 fazy dla IN lub OUT GPU.
- Wszystkie sześć ukończonych przebiegów Compute potwierdziło poprawny wynik.

## Protokół, archiwum i odtworzenie

Ten sam gr1000_test.tsp, źródło 0, RTX 4070 / Ryzen 5 3600. Obie wersje
świeżo skompilowano przez cmd.exe z identycznymi dotychczasowymi flagami:
C++17, /O2, /MT, /openmp, /Zi, /Zo, CUDA -O3, -lineinfo, sm_89.
Nie wprowadzono nowych flag strojenia GPU. Polecenie i logi kompilacji są zachowane.
Nagłówek Cooperative Groups zgłasza ostrzeżenie o tradycyjnym preprocesorze MSVC;
kompilacja zakończyła się poprawnie, a ostrzeżenia nie ukrywano.

Sześć śladów Systems ma diagnostykę "Not all CUDA events might have been collected".
Sprawdzono oczekiwane liczby operacji i bajtów w każdym śladzie. Brak tabeli
memset po zmianie oznacza brak takich zdarzeń, nie błąd eksportu.
Stdout celu na Windows może nie przechodzić przez Systems; program sam
weryfikuje wynik, a osobne testy, diagnostyka i benchmark zachowują potwierdzenia.
Compute uruchomiono jako administrator, bez stałej zmiany ustawień sterownika.

Archiwum lokalne outputs/Nsight_profilowanie/iteration_017:

- przed/: stare źródła i świeża kompilacja; zastany/: EXE/PDB sprzed zadania.
- po/: nowa kompilacja i źródła; manifest.json i zmiana.patch.
- pomiary/: pełne surowe czasy, pary, grupy, testy, sześć nsys-rep/SQLite,
  sześć ncu-rep, CSV metryk, wszystkie logi i argumenty poleceń.
- osobna tabela końcowa służy tylko walidacji interfejsu; nie jest mieszana z serią 20 rund.
- raport.md, podsumowanie.json i kopie skryptów.

Z folderu SSSP_konsola w PowerShell:

    $graf = '..\Nsight_profilowanie\iteration_017\gr1000_test.tsp'
    .\program.exe profil dijkstra-inout gpu $graf
    .\program.exe eksperyment-inout gpu-staged $graf
    .\program.exe eksperyment-inout gpu-persistent $graf diag
    .\program.exe test
    .\program.exe eksperyment-inout test

Domyślne gpu wybiera nowy persistent, jeśli jest obsługiwany. Stara wersja
pozostaje w EXE jako jawny backend i w archiwum jako osobne źródła/EXE.
Nie zmieniono PDF i nie wykonano commita/push w ramach tego zadania.
