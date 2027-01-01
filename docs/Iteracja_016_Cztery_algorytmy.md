# Iteracja 16: dwie Dijkstry, cztery algorytmy, trzy tryby

## Aktualny zakres

Program konsolowy ma dokładnie cztery pozycje algorytmiczne:

| Algorytm / nazwa polecenia | CPU | CPU+GPU | GPU |
|---|---|---|---|
| Zwykła Dijkstra / `dijkstra` | tak | tak | tak |
| Dijkstra IN lub OUT / `dijkstra-inout` | tak | tak | tak |
| Bellman-Ford / `bellman-ford` | tak | tak | tak |
| Delta-stepping / `delta` | tak | tak | tak |

Domyślna tabela ma 12 wierszy. Przy pięciu powtórzeniach pomiary.csv zawiera
60 prób. Wszystkie odległości są sprawdzane względem CPU z kopcem.

Min/relax/both nie są już pozycjami aktywnego programu ani nazwami algorytmów
w parserze. Wycofano także samo IN z listy wariantów. Historyczne źródła, EXE,
raporty i poprzedni PDF zachowano w lokalnym archiwum iteration_016/przed.
Starsze raporty docs/Iteracja_009...015 opisują stan w chwili danego eksperymentu;
ich komendy i liczby algorytmów nie definiują bieżącego interfejsu programu.

## Zwykła Dijkstra

- CPU: sekwencyjna implementacja z kopcem. To implementacja mierzona i wzorzec
  kontroli wyników. Liniowy skan CPU pozostaje wyłącznie pomocniczą kontrolą w testach.
- CPU+GPU: CPU wybiera jeden niezatwierdzony wierzchołek ze skanu odległości,
  wysyła (ID, odległość); GPU relaksuje jego krawędzie i odsyła odległości.
  To prosty punkt odniesienia z komunikacją po każdym kroku, bez podziału 20/80.
- GPU: jeden blok utrzymuje całą pętlę minimum/relaksacja. Wątki współpracują
  w obu etapach, bariera bloku rozdziela etapy. CPU odbiera końcowy wynik.
  Jest to mechanizm dawnego persistent both, a nie osobna trzecia Dijkstra.

Zasada algorytmu jest wspólna: jeden zatwierdzony wierzchołek na krok.
Różne struktury (kopiec/skan) są jawnie opisane; nie udajemy identycznej
złożoności wszystkich implementacji. Usunięto trzy dawne funkcje OpenMP CPU,
jednowątkowe kernele dawnych min/relax i pomocniczą hybrydę both z podziałem celów.

## Dijkstra IN lub OUT

W każdym z trzech trybów stosujemy dokładnie tę samą alternatywę kryteriów:

    m = min d[u] po niezatwierdzonych
    L = min (d[u] + minOutgoing[u]) po niezatwierdzonych osiągalnych
    IN(v):  d[v] - m <= minIncoming[v]
    OUT(v): d[v] <= L
    wybierz v, jeżeli IN(v) LUB OUT(v), przy d[v] < INF

- CPU wybiera i relaksuje grupę na procesorze.
- CPU+GPU: CPU oblicza m, L i grupę; GPU relaksuje grupę. Po fazie host
  odbiera tablicę odległości i podejmuje następny wybór.
- GPU: karta oblicza m, L, wybiera grupę i ją relaksuje. CPU w pętli odczytuje
  tylko rozmiar grupy do sterowania zakończeniem. Nie wybiera członków grupy.
  Odległości pozostają na GPU do końcowego odczytu.

Nowo uzupełniono GPU o OUT: stary eksperyment GPU implementował tylko IN.
inout_find_bounds wyznacza minima bloków dla m i L. Dwa wywołania finish_min
łączą wyniki. inout_select zapisuje grupę według IN lub OUT. Migawka kluczy
pozostaje niezmienna podczas relaksacji. Powtórne użycie pamięci współdzielonej
w redukcji jest rozdzielone barierą bloku; kolejne etapy są osobnymi kernelami.

Statyczne minima wag i reprezentacja grafu są przygotowywane na CPU i wliczane
w koszty wywołania, również w trybie GPU. Tryb GPU nie oznacza braku hosta.

## Reprezentacje nie są dodatkowymi algorytmami

Domyślnie IN lub OUT wybiera zapis samych wag dla pełnego uporządkowanego CSR,
a dla innych grafów używa zwykłego CSR. Dotyczy to hybrydy i GPU.
Pozostają szybkie minima CPU i kernel z jednym właścicielem odległości celu.

Pakowany zapis jednej wagi na nieskierowaną parę jest opcjonalny. Nie stał się
domyślny: iteracja 15 potwierdziła mniejszy transfer, ale nie zysk pełnego Total.
Sprawdzenie układu i symetrii chroni grafy skierowane. Niepasujący graf wraca do CSR.

Polecenie eksperyment-inout umożliwia kontrolowanie zapisu i diagnostykę
tego samego algorytmu. Nie dodaje kolejnej pozycji do głównej tabeli.

## Bellman-Ford i Delta-stepping

Oba nadal mają CPU, CPU+GPU i GPU. Ich obliczenia nie zostały zastąpione
Dijkstrą ani pominięte. Zachowano dwubuforowe rundy Bellmana-Forda oraz
domykanie lekkich faz i ciężkie relaksacje Delta-stepping.

Hybryda Bellmana-Forda liczy prefiks celów na CPU, sufiks na GPU i wymienia
wyniki po rundzie. Granicę ustala skumulowana liczba krawędzi i cpu_share=0,2.
Hybryda Delta-stepping steruje kubełkami na CPU, a relaksuje aktywne zbiory na GPU.
Zachowano ograniczenie do potrzebnego kierunku CSR dla tych hybryd.

## Poprawność i interfejs

- Świeża kompilacja przez cmd.exe z dotychczasowymi flagami.
- 1184 porównania głównego zestawu z niezależnym Floydem-Warshallem/kopcem,
  dodatkowo testy metryk, parsera i walidacji parametrów.
- 2520 porównań IN lub OUT na 84 grafach i dwóch źródłach. Obejmują CPU,
  hybrydę i GPU oraz zapis automatyczny, wymuszony CSR i pakowany, z diagnostyką i bez.
- Łącznie 3704 porównania; CUDA rzeczywiście wykonana na RTX 4070.
- Sprawdzono grafy niespójne, pętle, równoległe krawędzie, remisy, UINT32_MAX,
  odległości 64-bitowe, pełne niesymetryczne i nieuporządkowane grafy.
- Na grafie 1000 wszystkie trzy tryby IN lub OUT mają identyczne 82 fazy
  i listy rozmiarów grup, zgodne z iteracją 15.
- Główne uruchomienie na grafie 1000: dokładnie 12 poprawnych wierszy wyników
  oraz 60 poprawnych prób przy pięciu powtórzeniach.
- Sprawdzono wszystkie 12 wejść profil, cztery wejścia profil-cpu dla uProf
  oraz parametr bloków 32 i 512 dla GPU IN lub OUT. Zestaw testowy dodatkowo
  obejmuje redukcje między blokami i ograniczone pętle grid-stride.

To aktualizacja zakresu i uzupełnienie poprawnego wykonania GPU. Nie wykonano
nowej serii Nsight Systems/Compute ani badania przyspieszenia względem iteracji 15.
Czasy z funkcjonalnego uruchomienia nie służą ogłoszeniu nowej optymalizacji.
Historycznych metryk nie przypisujemy nowym kernelom GPU IN lub OUT.

## Aktualne polecenia

Z folderu SSSP_konsola, w PowerShell:

    $graf = '..\Nsight_profilowanie\iteration_016\gr1000_test.tsp'
    .\program.exe $graf
    .\program.exe profil dijkstra cpu $graf
    .\program.exe profil dijkstra cpu+gpu $graf
    .\program.exe profil dijkstra gpu $graf
    .\program.exe profil dijkstra-inout cpu $graf
    .\program.exe profil dijkstra-inout cpu+gpu $graf
    .\program.exe profil dijkstra-inout gpu $graf 256
    .\program.exe profil bellman-ford cpu+gpu $graf
    .\program.exe profil delta gpu $graf
    .\program.exe profil-cpu dijkstra-inout $graf 10
    .\program.exe test
    .\program.exe eksperyment-inout test

Reprezentacje tego samego IN lub OUT:

    .\program.exe eksperyment-inout cpu+gpu $graf diag
    .\program.exe eksperyment-inout gpu $graf diag
    .\program.exe eksperyment-inout csr-hybrid $graf
    .\program.exe eksperyment-inout packed-hybrid $graf
    .\program.exe eksperyment-inout packed-gpu $graf

Domyślny plik pozostaje gr666.tsp; graf 1000 wybieramy ścieżką. Polecenie
profil wyznacza zakres dla zewnętrznego Nsight, ale samo go nie uruchamia.

## Zachowane pliki

Archiwum lokalne: outputs/Nsight_profilowanie/iteration_016.

- przed/: cały wcześniejszy kod, EXE/PDB i docs z poprzednim PDF.
- po/: bieżące źródła i świeża kompilacja.
- pomiary/: logi kompilacji, testów, trzech list grup, tabela 12 wyników,
  60 prób CSV oraz sprawdzenia wejść profil/uProf.
- gr1000_test.tsp, kompilacja.cmd.txt, manifest.json i zmiana.patch.
- PDF i jego generator są materiałem lokalnym, bez commita/push.

Nowy przewodnik ma 21 stron. Najpierw opisuje aktualne cztery algorytmy i
ich tryby, a dopiero potem historię zmian i odrzuconych wariantów.
