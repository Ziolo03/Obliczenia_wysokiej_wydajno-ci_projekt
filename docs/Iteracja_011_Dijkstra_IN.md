# Iteracja 11: fazowa Dijkstra z kryterium IN

## Wynik i decyzja

Na tym samym pelnym grafie 1000 wierzcholkow statyczne IN dalo 94 fazy
zamiast 1000 pojedynczych zatwierdzen. Grupa ma srednio 10,638 wierzcholka,
mediane 11,000, minimum 1 i maksimum 22.
Tylko 2 fazy byly jednoelementowe. Zatwierdzono lacznie 1000
wierzcholkow. CPU, hybryda i obie implementacje GPU uzyskaly identyczny ciag grup
oraz poprawne odleglosci.

Mediana pelnego czasu hybrydy spadla z 143,648 do 19,971 ms:
przyspieszenie 7,193 raza, redukcja 86.10%.
Nowa hybryda byla szybsza od starej w 15/15 rund.

Nie uzyskano jednak najlepszego czasu calego zestawienia. Dotychczasowa
Dijkstra-both GPU i CPU z kopcem pozostaly szybsze od hybrydy IN.
Roznice IN CPU+GPU wobec IN GPU sa male wzgledem rozrzutu. Zachowujemy IN
jako osobny eksperyment pokazujacy ograniczenie komunikacji przez grupowanie,
bez zastepowania dotychczasowych metod i bez deklaracji ogolnej przewagi CPU+GPU.

## Co sprawdzono najpierw

Najpierw wykonano pilot CPU na dokladnie tym samym gr1000_test.tsp, zrodlo 0.
Wynik porownano z Dijkstra z kopcem, a wszystkie rozmiary grup zapisano w CSV.
Dopiero po uzyskaniu 94 faz przygotowano implementacje CUDA i porownanie czasu.
Czas jednorazowego pilota nie jest benchmarkiem uzytym do koncowych wnioskow.

## Kryterium IN i poprawny podzial pracy

Przed obliczeniami wyznaczamy minIncoming[v], czyli minimalna wage krawedzi
wchodzacej do v; dla braku krawedzi przyjmujemy INF. Obliczenie kosztuje O(E)
i jest za kazdym razem doliczane do Total. GPU w nowych wariantach otrzymuje
tylko wychodzacy CSR; CPU moze korzystac z istniejacego w RAM kierunku wchodzacego.

Niech m bedzie minimum aktualnych odleglosci wsrod niezatwierdzonych
wierzcholkow. Do grupy trafiaja niezatwierdzone wierzcholki z d[v] < INF,
spelniajace d[v] <= m + minIncoming[v]. W kodzie zapisano rownowazne
d[v] - m <= minIncoming[v], aby uniknac przepelnienia dodawania; d[v] >= m.
Zatwierdzamy cala grupe, a nastepnie relaksujemy jej krawedzie.

To statyczne kryterium IN Crausera: wierzcholki grupy maja juz poprawne
odleglosci, zatem mozna rozpatrzyc je w tej samej fazie. Nie jest to dowolne
wybranie najblizszych 10 lub 20 wierzcholkow ani zmiana delta-stepping.
Zachowuje label-setting i relaksacje krawedzi wychodzacych kazdego osiagalnego
wierzcholka raz. Podstawa: [Kainer i Traeff, 2019, rownanie 4](https://arxiv.org/pdf/1903.12085).

CPU+GPU: CPU wyznacza minimum, bezpieczna grupe i jej migawke (odleglosc, ID).
Na GPU przesylamy liste grupy, uruchamiamy jedna relaksacje i odbieramy tablice
odleglosci. Migawka zapobiega odczytywaniu zmienianych odleglosci zrodel przez
rownolegle watki. Konkurujace poprawy celow sa chronione atomicMin.

GPU wielokernelowe: minimum i grupe oblicza GPU. Ta sama funkcja relaksacji
i taka sama siatka jak w hybrydzie przetwarzaja grupe. CPU odbiera tylko
licznik rozmiaru grupy, zeby rozpoznac zakonczenie; nie wyznacza grupy ani minimum.
Ostatnia pusta faza sprawdzajaca koniec jest wliczona w czas i liczbe kerneli.

GPU jednoblokowe: cala petla IN, wybor i relaksacje pozostaja w jednym kernelu.
Bariera bloku zapewnia kolejnosc faz. Wariant wykorzystuje jeden SM;
nie przedstawiamy go jako najlepszego mozliwego wykorzystania calej karty.

We wszystkich wariantach IN minIncoming obliczane jest w przygotowaniu na CPU
i jest wliczone w Total. Oznaczenie GPU dotyczy wyboru grup i relaksacji,
nie wyeliminowania kazdej czynnosci przygotowawczej hosta.

## Parametry i protokol czasow

- 1000 wierzcholkow, 999 000 lukow, zrodlo 0, graf pelny GEO z iteracji 9/10.
- Ryzen 5 3600 i RTX 4070; stale 256 watkow w bloku. Wersje wieloblokowe IN
  uzywaja ceil(n/256) blokow (4 dla tego grafu). Bez strojenia konfiguracji.
- 15 rund dla 9 wariantow: 135 pomiarow bez profilera. Rotowana kolejnosc
  i odwracanie kierunku kolejnosci, wszystkie proby zachowane.
- Kazdy proces wczytuje graf, oblicza wzorzec z kopcem, wykonuje jedna
  rozgrzewke, a nastepnie mierzone wywolanie. Oba wyniki sa sprawdzane.
- Wszystkie warianty uruchomiono z tej samej kompilacji porownawczej.
  Stare metody zachowaly swoje algorytmy i granice zegarow.
- Total obejmuje przygotowanie IN, potrzebne alokacje, transfery, obliczenia,
  odczyt i zwalnianie zasobow. Wczytanie wspolnego grafu do RAM, wzorzec
  i rozgrzewka sa poza pomiarem. CUDA SetDevice/GetDeviceProperties pozostaja
  przed zegarem, jak w dotychczasowym run_cuda.
- Nie amortyzowano przygotowania IN lub transferu grafu miedzy wywolaniami.

## Pelne czasy (ms)

| Wariant | Total, mediana | Min-max | Q1-Q3 | Solve, mediana | Przygotowanie minIncoming, mediana |
|---|---:|---:|---:|---:|---:|
| CPU: Dijkstra z kopcem (punkt odniesienia) | 1,470 | 1,404-2,727 | 1,439-1,714 | 1,470 | 0,000 |
| Dotychczasowa Dijkstra-relax CPU (4 watki) | 9,152 | 7,396-11,351 | 8,676-9,615 | 9,152 | 0,000 |
| Dotychczasowa Dijkstra-relax CPU+GPU | 143,648 | 136,825-220,269 | 140,929-154,251 | 138,158 | 0,000 |
| Dotychczasowa Dijkstra-relax GPU | 66,693 | 62,340-89,609 | 64,962-75,012 | 54,796 | 0,000 |
| Dotychczasowa Dijkstra-both GPU (jeden blok) | 15,589 | 13,250-26,077 | 14,596-18,508 | 2,818 | 0,000 |
| IN CPU (jeden watek) | 2,880 | 2,752-4,511 | 2,827-3,048 | 2,172 | 0,696 |
| IN CPU+GPU | 19,971 | 17,039-27,020 | 18,958-21,521 | 11,303 | 2,298 |
| IN GPU (wiele kerneli, stop sprawdzany na CPU) | 21,575 | 18,878-32,419 | 20,058-26,500 | 13,068 | 2,299 |
| IN GPU (jeden blok, cala petla na GPU) | 20,744 | 16,421-28,940 | 18,726-22,277 | 10,911 | 2,302 |

Solve i Total pochodza z tych samych metod, ale maja rozne zakresy.
Decyzje opieramy na Total. Nie porownujemy czasu ze starej iteracji 10
z nowym czasem z innego dnia: stara hybryde zmierzono ponownie w tej serii.

## Liczba faz i grupy

| Liczba wierzcholkow w grupie | Liczba faz |
|---|---:|
| 1 | 2 |
| 2 | 2 |
| 4 | 7 |
| 5 | 3 |
| 6 | 7 |
| 7 | 5 |
| 8 | 8 |
| 9 | 5 |
| 10 | 7 |
| 11 | 7 |
| 12 | 7 |
| 13 | 7 |
| 14 | 4 |
| 15 | 6 |
| 16 | 6 |
| 17 | 6 |
| 18 | 2 |
| 19 | 1 |
| 22 | 2 |

Pelna kolejnosc 94 grup jest w pomiary/grupy_in-cpu.csv oraz pozostalych
trzech plikach grupy_in-*.csv. Dla CPU+GPU rozmiar przeslanej listy wszystkich
grup sumuje sie do 1000 kluczy: tyle samo ID/odleglosci co dla pojedynczych
krokow, lecz w 94 paczkach zamiast 1000.

## Nsight Systems: kontrola mechanizmu

Zebrano po jednym dodatkowym sladzie czterech wariantow, poza glowna seria
czasowa. Te slady sluza potwierdzeniu liczby operacji, nie ocenie rozrzutu.

| Wariant | Kernele | cudaMemcpy | cudaMalloc / cudaFree | D->H petli i wyniku: kopie / bajty |
|---|---:|---:|---:|---:|
| Dotychczasowa Dijkstra-relax CPU+GPU | 1001 | 2004 | 13 / 13 | 1001 / 8008000 |
| IN CPU+GPU | 95 | 192 | 5 / 5 | 95 / 760000 |
| IN GPU (wiele kerneli, stop sprawdzany na CPU) | 381 | 100 | 10 / 10 | 96 / 8380 |
| IN GPU (jeden blok, cala petla na GPU) | 2 | 6 | 8 / 8 | 2 / 8004 |

Hybryda zmniejszyla odczyty odleglosci z 1001 do 95 (94 fazy i odczyt koncowy),
liczbe kerneli z 1001 do 95 oraz wszystkie wywolania cudaMemcpy z 2004 do 192.
Graf wychodzacy przesylany jest raz, tak jak po iteracji 10. W nowej funkcji
alokowane sa tylko potrzebne bufory (5 zamiast ogolnych 13 starej sciezki),
wiec roznicy czasu nie przypisujemy wylacznie kryterium lub transferom.

W obu IN GPU dochodzi transfer 8000 B tablicy minIncoming; nie dodano
pelnego wchodzacego CSR. W GPU wielokernelowym sa 94 fazy robocze i jeden
test pustej grupy, po cztery kernele. GPU jednoblokowe wykonuje inicjalizacje
i jeden dluzszy kernel. Wszystkie te koszty sa wliczone.

## Co mozna wywnioskowac

1. Grupowanie daje na tej instancji znacznie wieksze porcje relaksacji
   i mniej zaleznosci CPU-GPU. To konkretna, zmierzona korzysc wobec starej hybrydy.
2. CPU w IN wykonuje rzeczywisty wybor bezpiecznych grup. Nie dzielimy grafu
   arbitralnie procentami i nie synchronizujemy sie po kazdym wierzcholku.
3. Lepsza mediana IN CPU+GPU niz IN GPU w tej serii nie dowodzi stabilnej
   przewagi CPU: zakresy prob sie pokrywaja, a liczby wygranych rund to
   9/15 wobec wielu kerneli GPU i 10/15 wobec jednego bloku GPU.
4. Dotychczasowa Dijkstra-both GPU ma nizszy Total mimo kopiowania obu
   kierunkow grafu; nie odchudzano jej przygotowania w tym eksperymencie.
5. CPU z kopcem pozostaje najszybszym punktem odniesienia. Hybryda IN jest
   ciekawszym podzialem niz dawna hybryda, ale nie jest najlepszym rozwiazaniem
   badanego zadania. Nie rozciagamy wynikow na inne grafy ani zrodla.

## Poprawnosc i zapis wersji

- Dotychczasowy zestaw: 1223 porownania i wykonane testy CUDA.
- Nowy zestaw: 1188 porownan (66 grafow, dwa zrodla, niezalezny Floyd-Warshall,
  kopiec oraz cztery IN z diagnostyka i bez). Sprawdzono rowniez identycznosc
  grup, liczbe faz i zgodnosc liczby zatwierdzonych z osiagalnoscia.
- Grafy testowe: pojedynczy wezel, brak krawedzi, grafy niespojne,
  petle, krawedzie rownolegle, remisy, wagi 32-bitowe z odlegloscia 64-bitowa,
  lancuch z pojedynczym wierzcholkiem na faze oraz 60 grafow losowych.
- Wszystkie 135 koncowych pomiarow i ich rozgrzewki daly poprawne odleglosci.
- Liczniki kopii i kerneli sprawdzono w SQLite, kopie skorelowano z API.
  Nsight zglosil ostrzezenie o mozliwym niekompletnym zebraniu zdarzen CUDA;
  oczekiwane liczby operacji sa zgodne. Diagnostyka jest zachowana w CSV.

Archiwum: outputs/Nsight_profilowanie/iteration_011. Przed/ zawiera stare
zrodla i EXE/PDB z iteracji 10. Po/ zawiera nowa kompilacje i wszystkie zrodla.
Manifest zawiera parametry i SHA-256. Prototyp_pomiaru/ oraz seria_wstepna/
zachowuja odrzucony pomiar, w ktorym dodatkowy wzorzec z kopcem nie mial zegara.
Nie uzyto tej serii w tabelach; poprawiono wywolanie na run_cpu(..., true)
i powtorzono cala serie. Pilot CPU i jego CSV sa zachowane osobno.

Nowe pliki dijkstra_in.h, dijkstra_in.cpp i eksperyment_in.cpp obsluguja
osobny tryb tego samego programu konsolowego. Defaultowa tabela metod pozostaje
bez zmian. Main.cpp ma tylko wejscie do eksperymentu, a algorytmy_gpu.cu
dodatkowe funkcje IN obok dotychczasowych kerneli. Flagi i lista plikow
kompilacji sa w kompilacja.cmd.txt; nowe CPP trzeba dolaczyc do kompilacji.

Przyklady uruchomienia z katalogu archiwum:

    po/program.exe eksperyment-in analiza gr1000_test.tsp
    po/program.exe eksperyment-in in-hybrid gr1000_test.tsp
    po/program.exe eksperyment-in in-gpu gr1000_test.tsp
    po/program.exe eksperyment-in in-gpu-1block gr1000_test.tsp
    po/program.exe eksperyment-in test

Diag dopisane na koncu polecenia wariantu zapisuje rozmiary grup do CSV;
profil obejmuje jedno wywolanie przez cudaProfilerStart/Stop. Normalny pomiar
nie zapisuje rozmiarow grup, aby ograniczyc dodatkowy koszt diagnostyki.
