# Iteracja 12: przypięte bufory i asynchroniczny transport faz IN CPU+GPU

## Wynik i decyzja

Hipoteza nie potwierdziła się. Mediana pełnego Total wzrosła z 23,440
do 34,697 ms, czyli o 48.02%. Nowa wersja była wolniejsza
we wszystkich 15 parach. Odległości i wszystkie 94 grupy pozostały poprawne.

Odrzucamy tę implementację jako optymalizację dla badanej konfiguracji.
W folderze programu przywrócono algorytmy_gpu.cu oraz świeżo skompilowane
EXE/PDB wersji przed. Zachowano implementację po, poprzednią wersję,
kompilacje, surowe pomiary i profile. To uzasadniona pomiarem odrzucona iteracja.

## Hipoteza i zmiana w kodzie

Profil z iteracji 11 pokazał duży czas CPU wewnątrz blokujących odczytów
odległości i krótki czas samych transferów na GPU. Postanowiono sprawdzić,
czy koszt obsługi faz ograniczą przypięte bufory i jedna synchronizacja fazy.
Sam profil nie dowodził, że przyczyną oczekiwania jest pamięć stronicowana.

Przed: std::vector z odległościami i listą grupy; cudaMemcpy H→D,
kernel w domyślnym strumieniu, cudaMemcpy D→H w każdej fazie.

Po: dwa bufory CPU alokowane raz na wywołanie cudaMallocHost, jeden
cudaStreamNonBlocking i sekwencja w tym samym strumieniu:

    CPU wybiera grupę
    cudaMemcpyAsync: lista grupy CPU → GPU
    in_relax_group: relaksacja
    cudaMemcpyAsync: odległości GPU → CPU
    cudaStreamSynchronize
    CPU wybiera następną grupę

Inicjalizacja odległości korzysta z tego samego strumienia. CPU nie odczytuje
odległości i nie zmienia listy, zanim synchronizacja zakończy całą fazę.
Bufory mają stałe adresy. Nie dodano pośredniego kopiowania listy przez CPU.
RAII zwalnia strumień przed buforami; na ścieżce wyjątku czeka na pracę w toku.
Na normalnej ścieżce nie wykonuje dodatkowej synchronizacji przy niszczeniu.

Wszystkie definicje kerneli __global__ są identyczne przed i po, co sprawdzono
skryptem przed kompilacją. Nie zmieniono kryterium IN, podziału pracy,
układu CSR, konfiguracji bloków ani końcowego odczytu wyniku. Nie zastosowano
CUDA Graphs. Pozostałe algorytmy i tryby nie tworzą nowych zasobów przypiętych.

## Warunki i protokół

- Ten sam graf co w iteracji 11: 1000 wierzchołków, 999 000 łuków,
  plik gr1000_test.tsp z SHA-256 w manifest.json, źródło 0.
- Ryzen 5 3600 i RTX 4070, 256 wątków w bloku, cztery bloki relaksacji.
- Obie wersje skompilowano od nowa identycznymi flagami: C++17, /O2, /MT,
  OpenMP, /Zi, /Zo, CUDA -O3, -lineinfo, sm_89.
- 15 par bez profilera; kolejność przed/po przeplatana między parami.
  Każdy proces tworzy wzorzec z kopcem, wykonuje rozgrzewkę i jedno mierzone
  wywołanie. Zachowano wszystkie 30 pomiarów, również skrajne.
- Po trzy profile Nsight Systems obu wersji, również ze zmienianą kolejnością;
  zakres cudaProfilerApi obejmuje jedno wywołanie metody po rozgrzewce.

Główna metryka Total obejmuje przygotowanie minIncoming, potrzebne alokacje,
transfer grafu, obliczenia i oczekiwanie, końcowy odczyt oraz zwolnienie
buforów, pamięci przypiętej i strumienia. Nie amortyzowano tych kosztów
między wywołaniami. Wczytanie wspólnego grafu do RAM, wzorzec i rozgrzewka
są poza pomiarem. Zachowano dotychczasową granicę zegara:
cudaSetDevice i cudaGetDeviceProperties są przed początkiem Total.

Porównujemy dwie wersje w tej nowej serii. Mediana wersji przed nie musi
być identyczna z 19,971 ms z wcześniejszej sesji; nie użyto tamtej wartości
jako podstawy oceny tej zmiany.

## Pełne czasy bez profilera

| Metryka | Przed | Po |
|---|---:|---:|
| Total, mediana [ms] | 23,440 | 34,697 |
| Total, minimum [ms] | 19,775 | 31,667 |
| Total, maksimum [ms] | 33,541 | 43,660 |
| Total, Q1 [ms] | 22,289 | 32,953 |
| Total, Q3 [ms] | 26,450 | 36,617 |
| Solve, mediana [ms] | 14,819 | 21,917 |
| minIncoming, mediana [ms] | 2,343 | 2,361 |

Różnica median Total: +11,256 ms. Mediana różnic liczona w parach
to +9,508 ms. Są to różne statystyki.
Przegrane nowej wersji: 15/15. Solve również wzrósł, więc regresji nie
wyjaśnia wyłącznie koszt utworzenia i zwolnienia zasobów.

## Nsight Systems: liczby operacji i bajty

Liczby poniżej są zgodne we wszystkich trzech śladach każdej wersji.

| Metryka | Przed | Po |
|---|---:|---:|
| Fazy IN | 94 | 94 |
| Kernele inicjalizacji | 1 | 1 |
| Kernele relaksacji | 94 | 94 |
| Rzeczywiste zdarzenia transferów GPU | 192 | 192 |
| cudaMemcpy | 192 | 4 |
| cudaMemcpyAsync | 0 | 188 |
| cudaStreamSynchronize | 0 | 94 |
| cudaMalloc / cudaFree na GPU | 5 / 5 | 5 / 5 |
| cudaMallocHost / cudaFreeHost | 0 / 0 | 2 / 2 |
| Utworzenie / zniszczenie strumienia | 0 / 0 | 1 / 1 |
| Graf H→D: kopie / bajty | 3 / 8 000 008 | 3 / 8 000 008 |
| Lista grup H→D: kopie / bajty | 94 / 16 000 | 94 / 16 000 |
| Odległości D→H z końcowym wynikiem: kopie / bajty | 95 / 760 000 | 95 / 760 000 |

Po zmianie w każdej fazie występują dwie kopie asynchroniczne. Trzy kopie
CSR i końcowy odczyt nadal są zwykłymi cudaMemcpy. Bufory przypięte zajmują
łącznie 24 000 B (1000 odległości i 1000 kluczy); nie są tworzone w pętli.

## Nsight Systems: czasy

Czasy to mediany trzech sum z odpowiednich zakresów. Czas CPU w API zawiera
oczekiwanie na pracę i jej obsługę; nie dodajemy go do czasu kerneli GPU.

| Metryka [ms] | Przed | Po |
|---|---:|---:|
| CPU w odczytach D→H (pętla i wynik) | 16,235 | 0,450 |
| Te same transfery D→H na GPU | 0,236 | 0,227 |
| CPU w cudaStreamSynchronize | 0 | 24,052 |
| CPU w kopiach pętli i wyniku + synchronizacja strumienia | 16,839 | 25,119 |
| Kernele relaksacji na GPU, suma | 0,621 | 0,647 |
| CPU w cudaMallocHost, dwa wywołania | 0 | 0,665 |
| CPU w cudaFreeHost, dwa wywołania | 0 | 1,173 |
| Nowe API cyklu życia pamięci przypiętej i strumienia, suma | 0 | 1,806 |

Łączny czas kopii i oczekiwania policzono najpierw wewnątrz pojedynczego
śladu, a dopiero potem medianę. Nie jest to suma niezależnych median.

## Interpretacja i granice wniosku

Spadek czasu CPU w wywołaniach kopiowania był pozorną poprawą z punktu
widzenia całego programu: znaczna część oczekiwania znalazła się teraz
w cudaStreamSynchronize, a jego łączny koszt okazał się większy. Nie usunięto
zależności CPU od odległości po każdej fazie ani liczby tych zależności.

Faktyczny czas transferów D→H i kerneli pozostał niewielki. Doszły mierzalne
koszty nowych zasobów. Profil nie wystarcza do przypisania dokładnej
przyczyny wolniejszych synchronizacji konkretnej warstwie sterownika lub
systemu operacyjnego; tego nie zbadano. Nie zakładamy, że pamięć przypięta
i kopiowanie asynchroniczne są zawsze wolniejsze. Wynik dotyczy tej
implementacji, konfiguracji i pojedynczego wywołania z pełnym kosztem.

Decyzję o odrzuceniu opieramy na Total i 15/15 przegranych, a nie na
pojedynczej metryce cudaMemcpy. Nie zmieniamy sposobu grupowania IN.

## Poprawność i zachowanie wersji

Obie wersje przeszły po 1223 dotychczasowe i 1188 nowe porównania
poprawności, z wykonaniem testów CUDA: razem 4822 porównania. Nowe testy
korzystają z niezależnego Floyda–Warshalla i kopca, obejmują 66 grafów,
dwa źródła, IN CPU, CPU+GPU i dwa warianty GPU, z diagnostyką i bez.
Obejmują grafy niespójne, bez krawędzi, singleton, krawędzie równoległe,
pętle, remisy, długie odległości 64-bitowe i grafy losowe.

Na grafie 1000 wszystkie 94 grupy są identyczne przed i po. Wszystkie
30 mierzonych wywołań i 30 rozgrzewek dało poprawny wynik. Zmiana spełniła
warunek poprawności, ale nie warunek poprawy wydajności.

Kopie CPU/GPU skorelowano przez correlationId; liczby i bajty sprawdzono
w SQLite, w tym 188 cudaMemcpyAsync i 94 synchronizacje po zmianie.
Nsight zgłosił we wszystkich śladach ostrzeżenie „Not all CUDA events might
have been collected”. Oczekiwane liczby operacji są zgodne; ostrzeżenia
zachowano w diagnostyka.csv. Główne czasy pochodzą z serii bez profilera.

Archiwum lokalne: outputs/Nsight_profilowanie/iteration_012.

- przed/ i po/: źródła i świeżo skompilowane EXE/PDB obu wersji.
- zastany/: EXE/PDB z folderu programu przed rozpoczęciem zadania.
- manifest.json, zmiana.patch, kompilacja.cmd.txt i logi kompilacji.
- pomiary/czasy.csv, pary.csv, testy_*.log, przed/ i po/ z grupami CSV.
- pomiary/*.nsys-rep, *.sqlite, *_command.json, api.csv, kopie.csv,
  kernele.csv, os_czasu.csv i diagnostyka.csv.
- podsumowanie.json i raport.md.

Testowaną zmianę zachowano również w repozytorium jako plik
docs/Iteracja_012_IN_async.patch obok tego opisu. Przywrócenie pliku
algorytmy_gpu.cu nastąpiło ze źródeł przed tej iteracji, nie przez reset
repozytorium: zachowano wcześniejsze zmiany użytkownika.

Przykład odtworzenia z katalogu archiwum:

    przed/program.exe eksperyment-in in-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in in-hybrid gr1000_test.tsp

Po jest zachowaną wolniejszą implementacją eksperymentalną. Program.exe
w głównym folderze SSSP_konsola odpowiada szybszej wersji przed.
