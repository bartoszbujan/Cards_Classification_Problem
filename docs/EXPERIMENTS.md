# Rejestr eksperymentów

Każdy przebieg treningu lub ewaluacji, którego wynik jest gdzieś cytowany, ma tu wpis
(sekcja 14.4 planu). Pełna konfiguracja, opis środowiska i metryki są w katalogu przebiegu
w `experiments/`; wagi nie trafiają do repozytorium.

Wyniki eksperymentów porównawczych (E1–E12) są raportowane jako średnia ± odchylenie
standardowe z 3 ziaren. Pojedyncze przebiegi kontrolne (np. z Fazy 4) mają jedno ziarno
i nie służą do porównań.

## Przebiegi

| ID | Data | Badana zmienna | Kluczowy wynik | Wniosek | Katalog |
|---|---|---|---|---|---|
| F4-T9 | 2026-12-17 | — (pierwszy pełny trening, przebieg kontrolny) | val_acc 94,3%, val_loss 0,957 (najlepsza epoka 41/48, early stopping); czas 313 s | pipeline treningowy działa; parametry startowe dają użyteczny model | `experiments/2026-12-17_f4-t9_resnet18_s42/` |

## F4-T9 — pierwszy pełny trening

**Cel:** sprawdzenie całego łańcucha (dane → augmentacja → model → pętla) na pełnym zbiorze
i pomiar czasu treningu. Kryterium: dokładność walidacyjna wyraźnie powyżej losowej
(1/52 ≈ 1,9%).

**Konfiguracja:** `configs/classifier/resnet18.yaml` — ResNet18 z wagami ImageNet,
wejście 160×224, augmentacja `full`, AdamW (LR 1e-4, weight decay 1e-4), cosine annealing,
label smoothing 0,1, warm-up 3 epoki z zamrożonym kręgosłupem (LR 1e-3), early stopping
po `val_loss` z cierpliwością 7, AMP, batch 64, ziarno 42. Zbiór `classification_v1`:
5623 obrazy treningowe, 1214 walidacyjnych. Zbiór testowy nieużyty.

**Wynik:**

| | wartość |
|---|---|
| Dokładność walidacyjna (najlepsza epoka wg `val_loss`) | 94,3% (epoka 41) |
| Najwyższa dokładność walidacyjna w przebiegu | 94,6% (epoka 48) |
| Dokładność treningowa (ostatnia epoka) | 99,9% |
| Liczba epok | 48 (early stopping) |
| Czas treningu | 313 s; epoka po odmrożeniu ok. 5–6 s, pierwsza ok. 42 s |
| GPU | NVIDIA GeForce RTX 3060 Ti, AMP |

**Obserwacje:**

- Różnica ok. 5 pp między dokładnością treningową a walidacyjną — model w dużym stopniu
  zapamiętuje zbiór treningowy; do sprawdzenia w E4 (augmentacja) i E8 (rozdzielczość).
- Warm-up z zamrożonym kręgosłupem dał po 3 epokach 36% dokładności walidacyjnej,
  pierwsza epoka po odmrożeniu — 69%. Przydatność warm-upu do oceny w E2.
- `val_loss` poprawiała się niemal do końca; harmonogram cosine obniża LR do zera, więc
  limit epok ogranicza dalszą naukę.
- Wcześniejszy przebieg z tą samą konfiguracją i ziarnem (odrzucony z powodu błędnej
  flagi `dirty` w `environment.json`) dał 94,4% w epoce 47/50 — różnica wynika
  z niedeterministycznych operacji na GPU (sekcja 14.2 planu).

### Ewaluacja na zbiorze walidacyjnym i analiza pomyłek (F4-T11)

`python scripts/evaluate.py --run experiments/2026-12-17_f4-t9_resnet18_s42` — wyniki
w `metrics/eval_val.json`, `per_class_val.csv`, `predictions_val.csv`, wykresy w `plots/`.

| Metryka (val, n = 1214) | Wartość |
|---|---|
| Accuracy | 94,3% |
| Macro-F1 | 0,943 |
| Top-3 accuracy | 97,8% |
| Dokładność figury | 96,2% |
| Dokładność koloru | 97,8% |
| Dokładność barwy (czerwona / czarna) | 98,8% |
| Pomyłki koloru | 27: w obrębie barwy 12, poprzez barwę 15 |
| Najsłabsze klasy (F1) | Q♦ 0,846, K♠ 0,875, 5♦ 0,878, J♠ 0,880 |

**Wnioski:**

- Brak wzorców wskazujących na błąd mapowania etykiet: przekątna macierzy 52×52 czysta,
  pomyłki rozproszone, bez przesunięcia klas.
- Figura: najczęstsze pomyłki J→K (4) i 5→3 (3) — figury różniące się tylko literą
  indeksu i cyfry o podobnym kształcie. Hipoteza 6↔9 z sekcji 10.4 — tylko 1 przypadek
  (6♣→9♣).
- Kolor: pomyłki poprzez barwę (15) dotyczą głównie kart o nietypowej kolorystyce —
  czarne kiery, złote lub konturowe symbole, czarne tło. Model opiera rozpoznanie
  koloru częściowo na barwie symbolu.
- Najsłabsze klasy to głównie figury (Q, K, J), przy liczności zbliżonej do pozostałych
  klas — słabość nie wynika z liczby przykładów.
- Na 7 z 69 błędów model był pewny ≥ 0,7; część z nich to błędy zbioru, nie modelu
  (niżej).
- 84 poprawne predykcje mają pewność < 0,5 — zaniżona pewność przy label smoothing 0,1;
  materiał do kalibracji (F8, E9).

**Podejrzane obrazy w zbiorze walidacyjnym** (przegląd błędów z najwyższą pewnością;
ścieżki względem katalogu zbioru, czyli w podziale autora — w `classification_v1` obrazy
należą do `val`):

| Plik | Etykieta | Obserwacja |
|---|---|---|
| `train/ace of spades/120.jpg` | A♠ | na obrazie as kier — prawdopodobny błąd etykiety |
| `train/seven of diamonds/077.jpg` | 7♦ | indeks z symbolem kier — prawdopodobny błąd etykiety |
| `train/two of spades/098.jpg` | 2♠ | czarne symbole w kształcie karo — niejednoznaczne |
| `train/king of spades/146.jpg` | K♠ | cztery króle na jednym obrazie — nie jest wycinkiem karty |
| `train/ten of diamonds/067.jpg` | 10♦ | koszulka z nadrukiem dwóch karo — nie jest kartą |

Ok. 5 z 1214 obrazów (0,4%) — zgodne z górnym oszacowaniem z audytu F2 (0 błędów
w próbie 100, czyli do ok. 3% przy 95% ufności).

**Decyzja: zbiór `classification_v1` pozostaje bez zmian.** Uzasadnienie:

- obrazy znaleziono wyłącznie wśród błędów modelu, więc ich usunięcie usunęłoby część
  błędów przy zachowaniu wszystkich trafień i zawyżyło wynik (selekcja danych pod wynik);
  rzetelne czyszczenie wymagałoby niezależnego przeglądu całego zbioru,
- wpływ na dokładność to najwyżej ok. 0,4 pp,
- w eksperymentach porównawczych wszystkie warianty są oceniane na tych samych obrazach,
  więc różnice między wariantami pozostają bez zmian.

Wadliwe obrazy są opisywane jako ograniczenie zbioru publicznego.
