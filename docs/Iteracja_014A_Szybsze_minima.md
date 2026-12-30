# Iteracja 14A: szybsze przygotowanie minimów na CPU

## Problem i zmiana

Przygotowanie minIncoming i minOutgoing ograniczało korzyść z grupowania
IN lub OUT. Poprzedni kod dla każdej krawędzi konwertował wagę do Dist
i aktualizował 64-bitowy element wektora minimów.

Teraz std::min_element redukuje zakres wag Weight (32 bity), a wynik
konwertujemy do Dist i zapisujemy raz na wierzchołek. Puste zakresy
nadal dają INF. UINT32_MAX pozostaje legalną wagą, co sprawdza nowy
test graniczny wraz z przypadkiem bez krawędzi.

Złożoność O(E), wartości kryteriów i grupy są niezmienione. Nie zmieniono
kerneli CUDA, transferów ani konfiguracji siatki. Nie wprowadzono ustawień
CPU lub GPU zależnych od konkretnego modelu. Nie przypisujemy poprawy
konkretnym instrukcjom SIMD bez analizy kodu maszynowego.

## Wyniki samej zmiany A

Pełny graf 1000 wierzchołków, 999 000 łuków, źródło 0. Po 20 prób
w tej samej serii, z rotacją i odwracaniem kolejności wariantów. Wszystkie
próby zachowane. Pełny Total obejmuje przygotowanie, alokacje, transfery,
obliczenia, odczyt i zwolnienie zasobów. Wspólne wczytanie grafu do RAM,
wzorzec i rozgrzewka są poza pomiarem.

| Hybryda | Total przed [ms] | Total po [ms] | Przygotowanie przed [ms] | Przygotowanie po [ms] | Wygrane rundy |
|---|---:|---:|---:|---:|---:|
| IN | 16,164 | 14,701 | 2,260 | 0,244 | 18/20 |
| IN lub OUT | 17,456 | 13,140 | 4,523 | 0,515 | 19/20 |

To mediany osobnych zakresów; nie sumujemy ich jako dokładnego bilansu
Total. Rozrzut jest zachowany w lokalnym podsumowaniu i surowych CSV.

## Walidacja i Nsight

Obie wersje przeszły po 1223 dotychczasowe i 1742 porównania fazowej
Dijkstry, z wykonaniem testów CUDA. Po zmianie sprawdzono także INF
dla pustych list i poprawną obsługę największej wagi 32-bitowej.
Odległości porównywano z niezależnym Floydem–Warshallem i kopcem.

Definicje kerneli oraz liczby operacji są niezmienione, co potwierdzają
po trzy ślady Nsight Systems dla każdej hybrydy i wersji:

| Metryka | IN przed = po | IN lub OUT przed = po |
|---|---:|---:|
| Fazy | 94 | 82 |
| Uruchomienia kerneli | 95 | 83 |
| Wszystkie cudaMemcpy | 192 | 168 |
| Transfer struktury grafu | 8 000 008 B | 8 000 008 B |
| Alokacje GPU | 5 | 5 |

Zysk dotyczy przygotowania CPU. Nie przedstawiamy zmienności czasu tych
samych kerneli między profilami jako efektu optymalizacji GPU. Czasy CPU
w API obejmują oczekiwanie i nie są sumowane z czasem operacji GPU.
Nsight zgłaszał ostrzeżenia o możliwych brakach zdarzeń; oczekiwane liczby
kopii i kerneli sprawdzono w SQLite i są zgodne.

## Decyzja i odtworzenie

Zachowujemy zmianę w ogólnych funkcjach przygotowania IN. Nie wymaga
pełnego lub uporządkowanego grafu i nie dodaje założeń o symetrii wag.

Lokalne archiwum: outputs/Nsight_profilowanie/iteration_014.
Przed/ zawiera wersję bazową, minima/ stan po samej zmianie A,
a po/ późniejszy, oddzielny backend dla grafu pełnego.
Przykłady z katalogu archiwum:

    przed/program.exe eksperyment-in inout-hybrid gr1000_test.tsp
    minima/program.exe eksperyment-in inout-hybrid gr1000_test.tsp

Manifest zachowuje SHA-256 źródeł i pliku danych. Pomiary tej zmiany są
w pomiary/czasy.csv jako old-in, old-inout, min-in i min-inout;
profile, komendy i logi są w tym samym katalogu. Zmiana kodu A jest też
zapisana w zmiana_A_minima.patch. Wnioski dotyczą tej maszyny i grafu.
