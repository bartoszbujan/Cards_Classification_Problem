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
