# Rejestr eksperymentów

Każdy przebieg treningu lub ewaluacji, którego wynik jest gdzieś cytowany, ma tu wpis
(sekcja 14.4 planu). Pełna konfiguracja, opis środowiska i metryki są w katalogu przebiegu
w `experiments/`; wagi nie trafiają do repozytorium.

Wyniki eksperymentów porównawczych (E1–E12) są raportowane jako średnia ± odchylenie
standardowe z 3 ziaren. Pojedyncze przebiegi kontrolne (np. z Fazy 4) mają jedno ziarno
i nie służą do porównań.

**Źródła liczb.** Źródło wyników podaje akapit „Źródło” albo ścieżka przy tabeli. W E1–E8 średnie są
w `tables/wyniki.csv` eksperymentu, a listę przebiegów podaje `wyniki.sources.json`; liczby błędów pochodzą
z `metrics/predictions_*.csv`, a przebieg uczenia z `metrics/training_log.csv` tych przebiegów. Przedziały ufności
dla własnych zdjęć liczy `scripts/report_own.py`. Dopisek „niezapisane w repozytorium” oznacza pomiar, po którym
została tylko liczba w tym pliku; przed użyciem w pracy trzeba go powtórzyć. Większość takich pomiarów z F5–F8
powtórzono 2026-12-30: `python scripts/repeat_measurements.py`, wyniki w `experiments/f5-f8_repeat/`. Stan sprzed
zmian odtwarzają dawne wagi i ustawienia w obecnym kodzie.

## Przebiegi

| ID | Data | Badana zmienna | Kluczowy wynik | Wniosek | Katalog |
|---|---|---|---|---|---|
| F4-T9 | 2026-12-17 | — (pierwszy pełny trening, przebieg kontrolny) | val_acc 94,3%, val_loss 0,957 (najlepsza epoka 41/48, early stopping); czas 313 s | pipeline treningowy działa; parametry startowe dają użyteczny model | `experiments/2026-12-17_f4-t9_resnet18_s42/` |
| F5-T5 | 2026-12-18 | — (pierwszy trening detektora, przebieg kontrolny) | val: P 0,999, R 1,000, mAP50 1,000, mAP50-95 0,877 (najlepsza epoka 63/83, early stopping); czas 3209 s | detektor działa; zbiór walidacyjny nasycony — mAP50 nie różnicuje modeli | `experiments/2026-12-18_f5-t5_yolo-n_s42/` |
| F5-T7 | 2026-12-19 | — (kontrola własnych metryk detekcji względem Ultralytics) | mAP50 i mAP50-95 zgodne do 4 miejsc po przecinku na `val` i `test` | do porównań używane są `YoloDetector` i `metrics_det.py` | `experiments/f5-f8_repeat/ultralytics_metrics.json` |
| F5-T8 | 2026-12-19 | przykłady negatywne w scenach syntetycznych (v3 zamiast v2) | 36 własnych zdjęć: 77/79 kart jak wcześniej, fałszywe detekcje 27 → 2; val: mAP50 1,000, mAP50-95 0,874 (v2: 0,878) | fałszywe detekcje prawie zniknęły bez utraty recall; wachlarz bez zmian | `experiments/2026-12-19_f5-t8_yolo-n-v3_s42/` |
| F5-T9 | 2026-12-19 | rozmiar detektora: YOLO26n kontra YOLO26s | mAP50-95 0,874 / 0,888; własne zdjęcia: po 77/79 kart, fałszywe 2 / 1; czas na CPU 28 / 65 ms, na GPU ok. 8 ms dla obu | wybrany wariant `n` | `experiments/2026-12-19_f5-t9_yolo-s-v3_s42/` |
| F6-T5 | 2026-12-20 | — (przebieg kontrolny całego pipeline'u, zbiór detekcyjny val) | 317/317 kart znalezionych, 273 poprawnie rozpoznane (86,1%); bez prostowania 259 (81,7%) | pipeline działa; prostowana tylko 36% kart | `experiments/2026-12-20_f6-t5_pipeline-val/` |
| F7-T10 | 2026-12-22 | zbiór: publiczny kontra własny (jedno ziarno, przebieg kontrolny) | klasyfikator: publiczny test 94,4%, własne całe karty 534/534, zasłonięte 22/30; cały potok: całe 523/534 (97,9%), zasłonięte 7/30 | klasyczne talie rozpoznawane bezbłędnie z dobrych wycinków; słabe miejsca to prostowanie i karty zasłonięte | `experiments/2026-12-17_f4-t9_resnet18_s42/`, `experiments/2026-12-22_f7-t10_pipeline-own/` |
| F7-T12 | 2026-12-22 | detektor z narożnikami karty (a), dodatkowe wachlarze w scenach (b) | własny `test`: zasłonięte 7/30 → 21/30, całe 523/534 → 530/534; czas 143 → 57 ms | główną przyczyną błędów na zasłoniętych kartach były narożniki; do systemu wybrany wariant b | `experiments/2026-12-22_f7-t12a_yolo-n-pose-v3_s42/`, `experiments/2026-12-22_f7-t12b_yolo-n-pose-v4_s42_2/`, `experiments/2026-12-22_f7-t12_pipeline-own/`, `experiments/2026-12-22_f7-t12_pipeline-val/` |
| F7-T13 | 2026-12-23 | sceny z losowym kierunkiem pochylenia i ogniskową; orientacja karty według proporcji 63x88 | zdjęcia pod kątem (S16): 42/52 → 50/52, mediana błędu narożników 4,9% → 1,4%; publiczny `val`: 306 → 312 z 317; własny `test`: całe 530 → 534 z 534, zasłonięte 21 → 19 z 30 | dwie przyczyny: stały kierunek perspektywy w scenach i zły wybór krótszego boku karty; obie poprawki w systemie | `experiments/2026-12-23_f7-t13_yolo-n-pose-tilt_s42/`, `experiments/2026-12-23_f7-t13_pipeline-own/` |
| F8-T1…T5 | 2026-12-23 | kalibracja (T) i próg pewności; maksimum softmax kontra margines (jedno ziarno, wstępny wynik E9) | `val`: T = 0,6232, ECE 0,150 → 0,015; margines ≥ 0,91: pokrycie 84,2%, dokładność przyjętych 99,0%; `test`: 82,3% i 99,1% | model zaniża pewność; cel 99% osiągnięty, ale przy pokryciu poniżej 90% | `experiments/2026-12-17_f4-t9_resnet18_s42/` |
| F8-T6 | 2026-12-23 | próg pewności w całym potoku (jedno ziarno, przebieg kontrolny) | własny `test`: całe 533/534 pewne, wszystkie poprawne; zasłonięte 1/30 pewna; obie fałszywe detekcje niepewne | żaden błąd nie przechodzi jako pewny; ceną są karty zasłonięte | `experiments/2026-12-23_f8-t6_pipeline/` |
| F8-T7 | 2026-12-23 | ostrzeżenia o nakładaniu i ucięciu kart (przebieg kontrolny) | własny `test`: ostrzeżenie o nakładaniu przy 28/28 zasłoniętych i 2/522 leżących osobno | ostrzeżenia działają, statusu karty nie zmieniają | `experiments/f5-f8_repeat/warnings.json` |
| F8-T8 | 2026-12-23 | trudne scenariusze P5–P8 na 16 nowych zdjęciach (jeden pomiar) | 30 kart pewnych, wszystkie poprawne; rewersy, jokery, pilot i pudełko: 17 detekcji, żadna pewna | kryterium P7 i P8 spełnione | `experiments/2026-12-23_f8-t8_scenarios/` |
| E1 (F9-T3) | 2026-12-28 | architektura klasyfikatora, 3 modele × 3 ziarna | `val`: ResNet18 94,2 ± 0,3%, MobileNetV3-Small 80,7 ± 0,4%, SimpleCNN 68,8 ± 1,8%; `test`: 94,3 / 78,9 / 67,0% | hipoteza potwierdzona; ResNet18 pozostaje modelem produkcyjnym | `experiments/e01/` |
| E2 (F9-T4) | 2026-12-29 | punkt startu ResNet18 (od zera, zamrożony, fine-tuning) × 100% i 25% danych × 3 ziarna | `val`, 100%: 94,4 ± 0,1 / 52,3 ± 0,3 / 94,2 ± 0,3%; 25%: 75,9 ± 0,8 / 38,9 ± 1,0 / 78,1 ± 0,4% | hipoteza potwierdzona częściowo: fine-tuning uczy się szybciej i wygrywa przy 25% danych, przy pełnym zbiorze nie poprawia dokładności na `val` | `experiments/e02/` |
| E3 (F9-T5) | 2026-12-30 | struktura wyjścia: 52 klasy (A), dwa modele 13 + 4 (B), dwie głowy (C) × 3 ziarna | `val`: 94,2 ± 0,3 / 96,7 ± 0,2 / 96,0 ± 0,1%; `test`: 94,3 / 97,0 / 96,2% | dekompozycja pomaga; hipoteza potwierdzona częściowo: C lepszy od A przy tym samym koszcie, ale B lepszy od C przy ok. dwukrotnym koszcie | `experiments/e03/` |
| E4 (F9-T6) | 2026-12-30 | augmentacja: brak, geometryczna, fotometryczna, pełna, pełna z odbiciem × 3 ziarna | `val`: 85,2 ± 1,2 / 92,0 ± 0,7 / 89,3 ± 0,2 / 94,2 ± 0,3 / 92,5 ± 0,2%; `test`: 83,8 / 91,9 / 88,7 / 94,3 / 92,3% | pełny zestaw najlepszy, odbicie szkodzi (−1,7 pp na `val`); hipoteza potwierdzona częściowo: geometryczna daje więcej, ale fotometryczna nie pomaga na własnych całych kartach | `experiments/e04/` |
| E8 (F9-T7) | 2026-12-30 | rozdzielczość wejścia 64×46, 96×69, 128×91, 160×114, 224×160, 320×229 × 3 ziarna | `val`: 72,9 / 78,6 / 83,3 / 88,9 / 94,2 / 96,1%; `test`: 69,1 / 76,1 / 80,9 / 87,1 / 94,3 / 96,1%; CPU: 4,9 → 19,6 ms na kartę | 320×229 wyraźnie najlepsze (+1,9 pp na `val` wobec 224×160, czas na CPU 1,7 raza dłuższy); hipoteza potwierdzona częściowo: przyrost maleje powyżej 224×160, ale nagłego progu nie ma | `experiments/e08/` |
| F10-T1 | 2026-12-30 | — (metryka end-to-end na obecnej konfiguracji, przebieg kontrolny) | publiczny `val`: 307/317 kart poprawnych i przyjętych (96,8%), 9 odrzuconych, 1 błędna, 0 pominiętych | metryka zgodna z wynikami F8-T6 | `experiments/f10-t1_e2e-val/` |
| E5 (F10-T2) | 2026-12-30 | korekcja perspektywy: P z korekcją, B bez korekcji (uczony na symulowanych wycinkach z ramki) × 3 ziarna | własne całe karty: `tune` 100 / 100%, `test` 100 / 99,9%; zasłonięte w całym potoku (`test`): 62,2 / 22,2%; prostowanie droższe o 0,4 ms na kartę | hipoteza niepotwierdzona dla całych kart; reguła wskazuje wariant bez korekcji, ale nie obejmuje kart zasłoniętych, na których korekcja wyraźnie pomaga; wybór w F10-T10 | `experiments/e05/` |
| E7 (F10-T3) | 2026-12-30 | detektor: YOLO kontra konturowy (obecny i dostrojony na `tune`), w podziale na warunki | własne zdjęcia, recall: YOLO 99,7%, konturowy 70,0%, dostrojony 81,7%; publiczny `test`: 99,7 / 7,9 / 18,7%; cały potok: 94,6 / 69,5 / 79,9% | klasyczne CV wystarcza na ciemnym tle przy kartach rozdzielonych, także w słabym świetle; zawodzi na jasnym i wzorzystym tle oraz przy kartach nachodzących | `experiments/e07/` |
| F10-T4 | 2026-12-30 | — (trening modelu jednoetapowego do E6: YOLO26n z 52 klasami, jedno ziarno) | `val`, mAP50: zdjęcia 94,3%, sceny 95,4%; samo położenie 100,0 / 98,9%; `tune`: 127/132 kart poprawnie; 98 min | model gotowy do porównania; myli głównie kartę, nie położenie | `experiments/2026-12-30_e06_yolo-n-cards_s42/` |
| E6 (F10-T5) | 2026-12-30 | architektura: dwuetapowa (obecny potok) kontra jednoetapowa (YOLO z 52 klasami), jedno ziarno | własne zdjęcia, end-to-end: 94,6 / 98,7% (p < 0,001); całe karty 99,3 / 99,0%, zasłonięte 3,3 / 93,3%; publiczny `test`: 98,1 / 98,7%; CPU: 121 / 28 ms na zdjęcie; trening: 117 / 98 min | hipoteza potwierdzona tylko co do szybkości; według reguły lepszy jest system jednoetapowy, przewaga pochodzi z kart zasłoniętych; system bez zmian do F10-T10 | `experiments/e06/` |
| E6b (F10-T5b) | 2026-12-31 | dane treningowe klasyfikatora: publiczne wycinki kontra te same i karty ze scen, także zasłonięte (jedno ziarno) | S17, karty zasłonięte, end-to-end: obecny 52,5%, douczony 77,5%, jednoetapowy 85,0%; całe własne: 99,7 / 100 / 99,0%; klasyfikator na publicznym `test`: 94,4 → 96,7% | według reguły o wyniku E6 zadecydowały dane; pozostała różnica to karty, których detektor nie znalazł | `experiments/e06b/` |
| E9 (F10-T6) | 2026-12-31 | kalibracja i próg pewności: klasyfikator obecny i douczony (E6b), rozrzut na trzech ziarnach z E1 | `val`, ECE przed → po: 0,150 → 0,015 i 0,108 → 0,010; pokrycie przy co najmniej 99% poprawnych: 84,2% i 93,3% | obecny: margines ≥ 0,91; douczony: maksimum softmax ≥ 0,91; żaden rewers, joker ani przedmiot nie przeszedł jako pewny | `experiments/e09/` |
| E10 (F10-T7) | 2026-12-31 | odporność na światło, kąt i zasłonięcia: zdjęcia własne oraz zdjęcia S01 i sceny pogarszane obliczeniowo | granica (poniżej 90% kart pewnych i poprawnych), douczony / jednoetapowy: pochylenie 75° / 60°; światło 64 razy słabsze: nie osiągnięto / 64; widoczna część karty: 80–90% (trwale 40–50%) / 30–40% | dwuetapowy lepiej znosi kąt, jednoetapowy zasłonięcia; CLAHE i balans bieli nie pomagają | `experiments/e10/` |

## F4-T9 — pierwszy pełny trening

**Źródło:** `experiments/2026-12-17_f4-t9_resnet18_s42/`. Wynik wcześniejszego, odrzuconego przebiegu:
niezapisany w repozytorium.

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
  zapamiętuje zbiór treningowy. E4 i E8 to potwierdziły: augmentacja i większe wejście podnoszą wynik na `val`,
  ale dokładność treningowa pozostaje bliska 100%.
- Warm-up z zamrożonym kręgosłupem dał po 3 epokach 36% dokładności walidacyjnej,
  pierwsza epoka po odmrożeniu — 69%. Przydatności samego
  warm-upu nie sprawdzono osobno: w E2 zmieniał się razem z punktem startu i LR.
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

## F5-T5 — pierwszy trening detektora YOLO

**Źródło:** `experiments/2026-12-18_f5-t5_yolo-n_s42/metrics/`.

**Cel:** wytrenowanie detektora jednoklasowego („karta”) na danych rzeczywistych
i syntetycznych oraz sprawdzenie krzywych uczenia. Kryterium: metryki zapisane, krzywe bez
oznak rozbieżności.

**Konfiguracja:** `configs/detector/yolo_n.yaml` — YOLO26n z wagami COCO, Ultralytics
8.4.236, obraz 640, batch 16, SGD (lr0 0,01, momentum 0,937), early stopping po fitness
Ultralytics (0,1·mAP50 + 0,9·mAP50-95) z cierpliwością 20, AMP, ziarno 42. Augmentacje:
bez odbić, obrotu i perspektywy (geometrię dają sceny syntetyczne), `hsv_h` 0,01, mozaika
wyłączana w ostatnich 10 epokach, albumentations bez `ToGray`. Zbiór treningowy:
302 zdjęcia rzeczywiste (`detection_v1`, 1320 kart) + 5000 scen `synthetic/v2`
(25 983 karty). Walidacja: 65 zdjęć rzeczywistych (317 kart). Zbiór testowy nieużyty.

**Wynik** (walidacja najlepszych wag osobnym przebiegiem):

| | wartość |
|---|---|
| Precision | 0,999 |
| Recall | 1,000 |
| mAP50 | 1,000 |
| mAP50-95 | 0,877 |
| Najlepsza epoka | 63 z 83 (early stopping) |
| Czas treningu | 3209 s (ok. 39 s na epokę z walidacją) |
| GPU | NVIDIA GeForce RTX 3060 Ti, AMP |

**Obserwacje:**

- Recall 1,000 i mAP50 ≥ 0,9999 już po pierwszej epoce; w żadnej epoce recall nie spadł
  poniżej 0,996, a mAP50 poniżej 0,9998. Zbiór walidacyjny jest dla
  detektora zbyt łatwy: 4 serie zdjęć, w większości te same karty kier (9–K) na jasnym,
  jednolitym tle. mAP50 i recall nie odróżnią na nim wariantów (F5-T9, E12); jedyną
  różnicującą metryką jest mAP50-95, czyli dokładność dopasowania ramek.
- mAP50-95 rośnie z 0,818 (epoka 1) do ok. 0,87 około epoki 35, dalej się stabilizuje
  (0,857–0,878). Strata treningowa maleje do końca, strata walidacyjna (`val/box_loss`)
  osiąga minimum w epoce 46 i dalej nie spada — model zaczyna dopasowywać się do zbioru
  treningowego, bez rozbieżności.
- Przegląd detekcji na obrazach walidacyjnych: wszystkie karty wykryte, ramki dopasowane,
  także przy kartach nachodzących na siebie.
- Ocena przydatności detektora wymaga trudniejszych danych: zbioru testowego (F5-T7/F5-T8)
  i własnych zdjęć w warunkach z E7 i E10.

## F5-T7 — zgodność metryk detekcji z Ultralytics

**Źródło:** porównanie w `experiments/f5-f8_repeat/ultralytics_metrics.json`, metryki `YoloDetector`
w `boxes_val.json` i `boxes_test.json` w tym samym katalogu (`scripts/benchmark_detector.py`, wagi z F5-T5).

Sprawdzenie modułu `evaluation/metrics_det.py` na wagach z F5-T5; nie jest to wynik E7.
Obie implementacje dostały te same predykcje (próg pewności 0,001):

| zbiór | wejście | mAP50 własne / Ultralytics | mAP50-95 własne / Ultralytics |
|---|---|---|---|
| val (65 zdjęć, 317 kart) | 672 px | 1,0000 / 1,0000 | 0,8775 / 0,8775 |
| val | 640 px | 1,0000 / 1,0000 | 0,8771 / 0,8771 |
| test (75 zdjęć, 315 kart) | 672 px | 1,0000 / 1,0000 | 0,8590 / 0,8590 |
| test | 640 px | 1,0000 / 1,0000 | 0,8631 / 0,8631 |

- Walidacja Ultralytics przy `imgsz: 640` domyślnie (`rect=True`) powiększa wejście do
  672 px, a `YoloDetector` pracuje na 640 px. Metryki z treningu i z pipeline'u nie są więc
  liczone na tym samym wejściu; do porównań używany jest `YoloDetector` i `metrics_det.py`.
- Precision i recall w raporcie Ultralytics są podane dla progu o najwyższym F1, własne —
  dla progu z konfiguracji (0,25).
- `YoloDetector` przy progu 0,25: val — 317/317 kart, 4 fałszywe detekcje; test — 315/315
  kart, 1 fałszywa detekcja; mAP50-95 0,878 (val) i 0,863 (test).
- Zbiór testowy jest nasycony tak samo jak walidacyjny (tylko 4 niezależne sceny). Nie
  rozstrzyga o przydatności detektora w trudnych warunkach — do tego potrzebne są własne
  zdjęcia (E7, E10).

## F5-T8 — analiza błędów detekcji na własnych zdjęciach

**Źródło:** trening w `experiments/2026-12-19_f5-t8_yolo-n-v3_s42/`, metryki `val` modelu z v3
w `experiments/2026-12-19_f5-t9_yolo-s-v3_s42/metrics/benchmark_gpu.json`. Metryki `val` modelu
z v2 w `experiments/f5-f8_repeat/boxes_val.json`. Ręczne zliczenia na 36 zdjęciach: niezapisane w repozytorium.

36 własnych zdjęć (talia Bicycle, 79 kart) zrobionych pod kątem trudnych przypadków.
Zdjęcia służą do strojenia, więc nie wejdą do zbioru testowego. Trafienia policzono ręcznie
na obrazach z naniesionymi ramkami (bez anotacji, więc bez mAP); YOLO26n z F5-T5, próg
pewności 0,25; detektor konturowy z `configs/detector/contour.yaml`.

| grupa | zdjęcia | karty | YOLO: znalezione | YOLO: fałszywe | kontury: znalezione | kontury: fałszywe |
|---|---|---|---|---|---|---|
| 01 karty osobno, ciemne tło | 5 | 18 | 18 | 0 | 18 | 0 |
| 02 karty stykające się | 4 | 8 | 8 | 0 | 0 | 2 (pary sklejone) |
| 03 karty nachodzące, wachlarz | 5 | 15 | 13 | 0 | 0 | 1 (para sklejona) |
| 04 karty ucięte kadrem | 3 | 6 | 6 | 0 | 6 | 0 |
| 05 tło wzorzyste i białe | 4 | 4 | 4 | 23 | 0 | 0 |
| 06 słabe światło | 4 | 4 | 4 | 0 | 4 | 0 |
| 07 odblask | 4 | 8 | 8 | 0 | 8 | 0 |
| 08 duży kąt | 3 | 4 | 4 | 0 | 4 | 0 |
| 09 12 kart z większej odległości | 1 | 12 | 12 | 0 | 12 | 0 |
| 10 przedmioty podobne do kart | 3 | 0 | — | 4 | — | 3 |
| **razem** | **36** | **79** | **77** | **27** | **52** | **6** |

Kategorie błędów YOLO:

- **Wzorzyste tło** (23 fałszywe, 2 zdjęcia): jasne prostokątne pola papieru prezentowego
  z czerwonym wzorem, pewność do 0,90. Hipoteza: w danych treningowych jasny prostokąt
  z czerwonymi lub czarnymi znakami to zawsze karta.
- **Przedmioty podobne do kart** (4 fałszywe, 3 zdjęcia): wizytówka 0,95, pudełko po kartach
  0,93 i 0,85, pudełko z figurką 0,87. Hipoteza: brak w treningu prostokątnych obiektów
  niebędących kartami.
- **Wachlarz** (2 pominięte z 7 kart): karty z widocznym tylko wąskim paskiem; jedna
  wykryta poniżej progu (0,10). Hipoteza: generator scen odrzuca karty zasłonięte w ponad 50%.
- **Biała karta na białym tle:** wykryta, ale z pewnością 0,40 w jednym z dwóch zdjęć.

Wnioski:

- Próg pewności nie rozwiązuje problemu: fałszywe detekcje mają pewność do 0,95,
  a prawdziwa karta na białym tle 0,40. Próg 0,5 zostawia 20 z 27 fałszywych i gubi tę kartę.
- Detektor konturowy działa tylko dla kart rozdzielonych na ciemnym tle; stykające się
  i nachodzące skleja albo odrzuca, na jasnym i wzorzystym tle nie znajduje żadnej.
- Ograniczenia: mała próba, wszystkie zdjęcia poza grupą 05 mają ciemne tło,
  a fałszywe detekcje na tle pochodzą z jednego wzoru.

### Ponowny trening na scenach v3

Konfiguracja jak w F5-T5, zmieniony tylko zbiór syntetyczny: `v3` zamiast `v2` (przedmioty bez
ramek, tła we wzory, sceny bez kart, zasłonięcie do 75%; opis w `DATASET.md`). Early stopping
po 63 epokach, najlepsza 43; czas 2259 s.

| | model z v2 (F5-T5) | model z v3 |
|---|---|---|
| własne zdjęcia: znalezione karty | 77/79 | 77/79 |
| własne zdjęcia: fałszywe detekcje | 27 | 2 |
| — tło wzorzyste | 23 | 0 |
| — przedmioty podobne do kart | 4 | 2 |
| karta na białym tle (IMG_1653), pewność | 0,40 | 0,80 |
| val, próg 0,25: precision / recall | 0,988 / 1,000 | 0,994 / 1,000 |
| val: mAP50 / mAP50-95 | 1,000 / 0,878 | 1,000 / 0,874 |

Metryki val liczone przez `YoloDetector` i `metrics_det.py` (wejście 640 px).

- Obie pozostałe fałszywe detekcje to pudełko po kartach Bicycle z dużym znakiem pik (0,60 i 0,43).
- Najniższa pewność prawdziwej karty to 0,70, a najwyższa fałszywej 0,60 — na tej próbie
  progi się rozdzielają, w modelu z v2 się nie rozdzielały. Próg zostaje 0,25: rozstrzygnie
  go większy zbiór własny, a nie zdjęcia użyte do poprawiania danych.
- Wachlarz bez zmian: 5 z 7 kart, te same dwie pominięte. Zwiększenie dopuszczalnego
  zasłonięcia nie wystarczyło; losowe ułożenie kart nie odtwarza regularnego wachlarza.
- mAP50-95 niższe o 0,005 (przed zaokrągleniem); nie wiadomo, czy to różnica istotna (jedno ziarno).
- Ograniczenia: wzory i przedmioty w v3 powstały po obejrzeniu tych samych 36 zdjęć, więc
  poprawa na nich jest optymistyczna. Trzy zmiany wprowadzono razem, ich wpływ nie jest
  rozdzielony. Potwierdzenie — na własnym zbiorze testowym (F7).

## F5-T9 — wariant `s` kontra `n`

**Źródło:** `experiments/2026-12-19_f5-t9_yolo-s-v3_s42/metrics/` (`benchmark_gpu.json`, `benchmark_cpu.json`,
`summary.json`), dla `n` także `experiments/2026-12-19_f5-t8_yolo-n-v3_s42/metrics/summary.json`. Zliczenia
na 36 zdjęciach i powtórzony pomiar na GPU: niezapisane w repozytorium.

Oba modele uczone na tych samych danych (rzeczywiste + `v3`) i z tą samą konfiguracją; różnią
się tylko wagami startowymi (`yolo_s.yaml`, zgodność pilnowana testem). Metryki i czas:
`scripts/benchmark_detector.py`, zbiór val (65 zdjęć 640×640, 317 kart), próg 0,25.

| | YOLO26n | YOLO26s |
|---|---|---|
| parametry | 2,53 mln | 9,95 mln |
| epoki (najlepsza / wszystkie) | 43 / 63 | 43 / 63 |
| czas treningu | 2259 s | 3504 s |
| val: precision / recall | 0,994 / 1,000 | 0,997 / 1,000 |
| val: mAP50 / mAP50-95 | 1,000 / 0,874 | 1,000 / 0,888 |
| 36 własnych zdjęć: znalezione karty | 77/79 | 77/79 |
| 36 własnych zdjęć: fałszywe detekcje | 2 | 1 |
| najwyższa pewność fałszywej / najniższa prawdziwej | 0,60 / 0,70 | 0,80 / 0,71 |
| czas detekcji, RTX 3060 Ti: mediana / p95 | 8,2 / 11,0 ms | 8,0 / 10,9 ms |
| czas detekcji, CPU: mediana / p95 | 27,8 / 32,4 ms | 65,4 / 72,8 ms |

Czas dotyczy całego `YoloDetector.detect` dla jednego obrazu, bez wczytania pliku; 325 pomiarów
po rozgrzewce. Pomiar na GPU powtórzony w odwrotnej kolejności modeli dał to samo
(8,2 ms dla `n`, 7,9 ms dla `s`).

- **Decyzja: wariant `n`.** Wariant `s` nie znajduje więcej kart — w wachlarzu pomija te same
  dwie — a na CPU jest 2,4 raza wolniejszy i ma 4 razy więcej parametrów.
- `s` dokładniej wyznacza ramki (mAP50-95 wyższe o 0,014), ale ramka służy tylko do wycięcia
  karty z marginesem, więc według planu (10.1) nie jest to kryterium wyboru.
- Oba modele mylą się na tym samym przedmiocie, pudełku po kartach Bicycle.
- Na GPU czas jest praktycznie równy. Prawdopodobnie przy pojedynczym małym obrazie przeważa
  narzut poza samą siecią; nie zostało to zmierzone osobno.
- Ograniczenia: jedno ziarno na wariant, nasycony zbiór val, mała próba własnych zdjęć. Jeśli
  własny zbiór testowy (F7) pokaże braki `n`, wagi `s` są gotowe do porównania.

## F6-T5 — kontrola całego pipeline'u

**Źródło:** pierwszy wariant (YOLO + prostowanie) w `experiments/2026-12-20_f6-t5_pipeline-val/`. Pozostałe
warianty, przyczyny braku prostowania i próby z innymi progami: `experiments/f5-f8_repeat/rectification.json`.

`python scripts/evaluate_pipeline.py`, konfiguracja `configs/pipeline/default.yaml` (YOLO26n
z F5-T8, ResNet18 z F4-T9), zbiór detekcyjny v1, podział val: 65 zdjęć, 317 kart, IoU 0,5.

| wariant | znalezione | poprawne | trafność wśród znalezionych | fałszywe detekcje | wyprostowane |
|---|---|---|---|---|---|
| YOLO + prostowanie | 317 | 273 | 86,1% | 2 | 36,0% |
| YOLO bez prostowania | 317 | 259 | 81,7% | 2 | 0% |
| kontury + prostowanie | 53 | 48 | 90,6% | 9 | 100% |

- W pierwszym wariancie karty wyprostowane: 108/114 (94,7%), pozostałe: 165/203 (81,3%). To nie
  jest czysty efekt prostowania, bo kontur łatwiej znaleźć na łatwiejszych zdjęciach.
- Błędy to głównie karty obrócone, rozpoznawane z cropu z ramki. Najczęstsze: 9♥→10♥ (8),
  J♥→K♥ (4), Q♥→J♦ (4).
- Powód braku prostowania (205 detekcji, pierwszy wariant): najczęściej największy kontur jest
  niepodobny do czworokąta (118) albo obejmuje cały wycinek (53), czyli karta nieoddzielona od tła lub sąsiada;
  30 ma proporcje poza zakresem.
- Złagodzenie progu proporcji do 1,0 daje 278 poprawnych (42,3% wyprostowanych), IoU 0,7 - 272.
  Progów nie zmieniono.
- Ograniczenia: val to 4 serie zdjęć, w większości te same karty kier; obrazy są rozciągnięte
  do 640x640, co zmienia proporcje kart. Na tym podziale wybierano epokę detektora.

## F7-T10 — pierwsza ewaluacja na zbiorze własnym

**Źródło:** klasyfikator w `experiments/2026-12-17_f4-t9_resnet18_s42/metrics/`, potok
w `experiments/2026-12-22_f7-t10_pipeline-own/`. Kontrola wyniku 100% (wycinki liczone od nowa,
obrót o 90°, szary obraz): `experiments/f5-f8_repeat/perfect_score.json`.

Model ResNet18 z F4-T9 i potok z `configs/pipeline/default.yaml`, bez żadnych zmian ustawień.
Podziały: `own_crops_v1.json`, `own_scenes_v1.json`. W nawiasach 95% przedział ufności (Wilson).

### Klasyfikator

| Zbiór | Poprawne |
|---|---|
| publiczny `test` | 1122/1189 (94,4%; 92,9–95,5%) |
| własny `test`, karty całe | 534/534 (100%; 99,3–100%) |
| — w tym S12 (Piatnik) | 52/52 (100%; 93,1–100%) |
| własny `test`, karty zasłonięte | 22/30 (73,3%; 55,6–85,8%) |
| `tune`, karty całe | 60/60 (100%; 94,0–100%) |
| `tune`, karty zasłonięte | 19/20 (95,0%; 76,4–99,1%) |

### Cały potok

| Zbiór, sesja | Znalezione | Poprawne ze wszystkich | Wyprostowane | Fałszywe |
|---|---|---|---|---|
| S01, S02, S04 | 156/156 | 156/156 | 156/156 | 0 |
| S05 (jasne tło) | 52/52 | 49/52 (94,2%) | 4/52 | 1 |
| S06 (wzorzyste tło) | 52/52 | 49/52 (94,2%) | 17/52 | 4 |
| S07 (15–30°) | 52/52 | 50/52 (96,2%) | 50/52 | 0 |
| S08 (30–45°) | 52/52 | 51/52 (98,1%) | 45/52 | 0 |
| S09 (> 45°) | 52/52 | 50/52 (96,2%) | 35/52 | 0 |
| S10 (1–10 kart) | 54/54 | 54/54 | 54/54 | 0 |
| S11, karty całe | 12/12 | 12/12 | 7/12 | 0 |
| S12 (Piatnik) | 52/52 | 52/52 | 52/52 | 0 |
| **test, karty całe** | 534/534 | **523/534 (97,9%; 96,3–98,8%)** | 420/534 | 5 |
| **test, karty zasłonięte** (S11) | 25/30 | **7/30 (23,3%; 11,8–40,9%)** | 12/25 | — |
| tune, karty całe | 60/60 | 59/60 (98,3%; 91,1–99,7%) | 52/60 | 1 |
| tune, karty zasłonięte (S14) | 16/20 | 3/20 (15,0%; 5,2–36,0%) | 6/16 | — |

- Wynik na własnych całych kartach jest wyższy niż na zbiorze publicznym. Publiczny test zawiera
  wiele nietypowych, ozdobnych talii i to one dominują wśród błędów; Bicycle i Piatnik mają
  klasyczny wygląd.
- Potok na całych kartach: wyprostowane 418/420 poprawnych, niewyprostowane 105/114. To nie jest
  czysty efekt prostowania, bo kontur łatwiej znaleźć na łatwiejszych zdjęciach.
- Karty zasłonięte: z wycinków z ręcznych narożników poprawne 22/30, z potoku 7/30. Większość straty
  powstaje więc przed klasyfikatorem, w detekcji i wyznaczaniu narożników.
- Kontrola wyniku 100%: osobna ścieżka kodu, z wycinkami liczonymi od nowa ze zdjęć i w losowej
  kolejności, też daje 534/534; po obrocie wycinka o 90° jest 299/534, a dla jednolitego
  szarego obrazu 11/534.
- Ograniczenia: jedno ziarno; dwie klasyczne talie; karty z jednego zdjęcia mają wspólne warunki,
  więc przedziały ufności są zbyt optymistyczne; wycinki z ręcznych narożników są lepsze niż z potoku.
- Zbiór testowy posłużył tylko do pomiaru. Punktem wyjścia dla zmian w F7-T12 jest `tune`.

Odtworzenie: `scripts/evaluate.py --split-file data/splits/own_crops_v1.json --split test`,
`scripts/evaluate_pipeline.py --split-file data/splits/own_scenes_v1.json --split test`, tabele:
`scripts/report_own.py`.

## F7-T12 — karty nachodzące i obrócone

**Źródło:** wariant b w `experiments/2026-12-22_f7-t12_pipeline-own/` i `experiments/2026-12-22_f7-t12_pipeline-val/`,
stan „przed” na własnych zdjęciach w `experiments/2026-12-22_f7-t10_pipeline-own/`. Wyniki potoku dla wariantu a,
błędy narożników i sceny `v4_val`: `experiments/f5-f8_repeat/variants_f7_t12.json`; klasyfikator na ręcznych narożnikach
i idealnej ramce: `manual_corners.json` w tym samym katalogu.

### Przyczyna błędów (pomiar na `tune`, 20 kart zasłoniętych)

- Detektor znajdował 16 z 20 kart, ale żadna nie miała narożników z błędem poniżej 5% przekątnej.
- Klasyfikator na ręcznych narożnikach: 19/20, na wycinku z idealnej ramki bez prostowania: 3/20.
- Kontur w ramce nie pokaże zasłoniętego rogu, dlatego narożniki przewiduje teraz sieć
  (YOLO26n-pose, 4 punkty). Klasyfikator pozostał bez zmian.

### Zmiany mierzone osobno

Wariant a: nowy model na scenach `v3`. Wariant b: ten sam model, dodatkowo 2000 scen z wachlarzami
(`v4_fans`). Oba po 100 epok, ziarno 42, najlepsza epoka 100.

| Pomiar | przed (F5-T8) | a | b |
|---|---|---|---|
| `tune`, całe, poprawne | 59/60 | 60/60 | 60/60 |
| `tune`, zasłonięte, poprawne | 3/20 (15%; 5–36%) | 12/20 (60%; 39–78%) | **14/20 (70%; 48–85%)** |
| `tune`, zasłonięte, znalezione | 16/20 | 15/20 | 15/20 |
| `tune`, fałszywe detekcje | 1 | 0 | 0 |
| publiczny `val`, znalezione / poprawne (z 317) | 317 / 273 | 317 / 306 | 317 / 306 |
| publiczny `val`, fałszywe detekcje | 2 | 3 | 5 |
| sceny `v4_val`, zasłonięte, znalezione (z 1221) | 1008 | 936 | 976 |
| sceny `v4_val`, zasłonięte, błąd narożników < 5% (z 1221) | 5 | 742 | 833 |
| sceny `v4_val`, fałszywe detekcje | 20 | 33 | 24 |

Warunki przyjęte przed treningiem (zasłonięte co najmniej 10/20, całe co najmniej 59/60, najwyżej
1 fałszywa detekcja na `tune`, 317/317 kart na `val`) spełniły oba warianty. Wybrany b. Różnica
a–b na `tune` to 2 karty, więc sama nie rozstrzyga; na scenach syntetycznych b też jest lepszy.

### Pomiar końcowy na `test` (jednorazowy, wariant b)

| Zbiór | przed | po |
|---|---|---|
| karty całe, poprawne | 523/534 (97,9%; 96,3–98,8%) | **530/534 (99,3%; 98,1–99,7%)** |
| karty całe, znalezione | 534/534 | 531/534 |
| karty zasłonięte, poprawne | 7/30 (23,3%; 11,8–40,9%) | **21/30 (70,0%; 52,1–83,3%)** |
| karty zasłonięte, znalezione | 25/30 | 26/30 |
| fałszywe detekcje | 5 | 8 |
| całe, błąd narożników < 5% | 396/534 | 415/534 |
| zasłonięte, błąd narożników < 5% | 0/30 | 25/30 |
| mediana czasu na zdjęcie (GPU) | 143 ms | 57 ms |

Sesje S01–S08 i S10–S12: wszystkie całe karty poprawne. S09 (> 45°): 48/52, wcześniej 50/52.

### Ograniczenia

- **Zdjęcia pod kątem.** Narożniki są przekoszone: mediana błędu 5,0% (S07), 7,7% (S08) i 6,0%
  (S09) wobec 1,5–2,3% w pozostałych sesjach. Klasyfikator w większości to znosi. W S09 trzy
  nieostre karty z dalszego rzędu nie zostały znalezione, choć poprzedni detektor je znajdował.
  `tune` nie zawiera zdjęć pod kątem, więc przy wyborze modelu nie było tego widać.
- **Wzorzyste tło (S06).** 7 fałszywych detekcji zamiast 4, wszystkie z pewnością detekcji do 0,42;
  pewność klasyfikacji do 0,26. Próg jest przedmiotem fazy 8.
- Zasłonięte: z 9 błędnych kart 4 nie zostały znalezione, 5 źle sklasyfikowanych.
- Jedno ziarno; małe liczby kart zasłoniętych (20 i 30); narożniki uczone tylko na scenach
  syntetycznych. Po pomiarze na `test` nic nie zmieniano.

Odtworzenie: `scripts/train_detector.py --config configs/detector/yolo_n_pose_fans.yaml`,
`scripts/evaluate_pipeline.py --split-file data/splits/own_scenes_v1.json --split test`,
`scripts/evaluate_corners.py --split test`. Poprzedni detektor: `detector.name: yolo`.

## F7-T13 — zdjęcia pod kątem

**Źródło:** wyniki potoku na `test`, S16, `val`, `tune` i S15 (stan końcowy) w `experiments/2026-12-23_f7-t13_pipeline-own/`,
trening w `experiments/2026-12-23_f7-t13_yolo-n-pose-tilt_s42/`. W `experiments/f5-f8_repeat/`:
błędy narożników, S15 przed zmianami i warianty orientacji (`variants_f7_t13.json`), ogniskowa (`focal.json`), zdjęcia
obrócone i zbieżność (`direction.json`). Niezapisane w repozytorium: zmiany obrazu S15 (zmniejszenie, przycięcie,
rozmycie, rozjaśnienie), wybór pewniejszej z dwóch klasyfikacji i próba 24 obrotów sceny.

### Ogniskowa w scenach syntetycznych

Sceny treningowe mają ogniskową 1,5 boku obrazu. Aparat telefonu (26 mm w przeliczeniu na 35 mm) ma
ok. 0,75 dłuższego boku, więc przy tym samym pochyleniu daje ok. 2 razy silniejszą zbieżność
perspektywy. Detektor z F7-T12 bez zmian, po 150 scen na wariant, stałe pochylenie, to samo ziarno.

| Pochylenie | całe, mediana błędu: 1,5 / 0,75 | całe, błąd < 2%: 1,5 / 0,75 | zasłonięte, mediana błędu: 1,5 / 0,75 |
|---|---|---|---|
| 0° (kontrola) | 1,0% / 1,0% | 223/229 / 223/229 | 2,5% / 2,5% |
| 22° | 0,9% / 1,5% | 258/267 / 197/277 | 2,0% / 3,7% |
| 37° | 0,9% / 2,0% | 332/354 / 204/415 | 1,9% / 4,7% |
| 45° | 0,9% / 2,3% | 428/451 / 178/474 | 1,9% / 5,1% |

- Samo pochylenie nie pogarsza narożników, dopóki ogniskowa jest taka jak w treningu.
- Krótsza ogniskowa zwiększa błąd, tym bardziej, im większe pochylenie.
- Na własnych zdjęciach błąd jest większy (S07-S09: 5,0-7,7%), więc ogniskowa wyjaśnia tylko jego
  część. Główną przyczynę pokazała dopiero sesja S15 (niżej).

Odtworzenie: `scripts/generate_synthetic.py --count 150 --name focal_f075_t37 --seed 300000
--focal 0.75 --tilt 37 37`, `scripts/evaluate_corners.py --scenes data/synthetic/focal_f075_t37`.

### Główna przyczyna: stały kierunek pochylenia w scenach

Punkt wyjścia na S15 (`tune_angle`, 6 zdjęć, 52 karty, detektor z F7-T12): znalezione 52/52, błąd
narożników < 2%: 0/52, < 5%: 27/52, mediana 4,8%, bez fałszywych detekcji.

Zbieżność boków to logarytm stosunku długości przeciwległych boków karty. Nachylenie 1 oznacza, że
detektor odtwarza ją w całości, wartość ujemna, że widzi perspektywę w przeciwną stronę.

| Obrazy | mediana błędu | nachylenie zbieżności |
|---|---|---|
| S15 bez zmian | 4,8% | -0,48 |
| S15 obrócone o 180° | **1,7%** | **+0,79** |
| S15 obrócone o 90° / 270° | 4,8% / 5,4% | -0,06 / +0,10 |
| S15: dokładne zmniejszenie, przycięcie do kart, rozmycie, rozjaśnienie (niezapisane) | 4,4-5,0% | od -0,46 do -0,55 |
| sceny syntetyczne (ogniskowa 1,5, pochylenie 37°, 80 scen, całe karty) | 0,9% | +0,99 |
| te same sceny obrócone o 180° | 4,3% | -0,48 |

- `camera_homography` obraca stół, a dopiero potem pochyla kamerę wokół poziomej osi obrazu. Dalsza
  część stołu jest więc w każdej scenie na dole obrazu (sprawdzone dla 24 obrotów). Na zdjęciach robionych
  zwykłym sposobem jest u góry.
- Detektor nauczył się stałego kierunku perspektywy zamiast odczytywać go z obrazu.
- Zdjęcia z góry (`tune`) nie zależą od obrotu: 1,6% i 1,5%.
- Kąt >45° był planowany na ok. 55°, wyszło 44-47° (policzone z narożników).
- Sesja S16 (`test_angle`) nie była używana.

### Detektor uczony na scenach v5

`configs/detector/yolo_n_pose_tilt.yaml`: losowy kierunek pochylenia i ogniskowa 0,7-1,6, poza danymi
wszystko jak w F7-T12 (wariant b). 100 epok, 6684 s, najlepsza epoka 100. Obie zmiany scen w jednym
treningu, więc ich wpływ nie jest rozdzielony. Mierzone na tych samych zdjęciach:

| Pomiar | F7-T12 | v5 |
|---|---|---|
| S15, mediana błędu narożników | 4,8% | **1,4%** |
| S15, błąd < 2% / < 5% (z 52) | 0 / 27 | 35 / 48 |
| S15, znalezione / poprawne (z 52) | 52 / 45 | 52 / 44 |
| `tune`, całe: poprawne, mediana błędu | 60/60, 1,6% | 60/60, 1,1% |
| `tune`, zasłonięte: znalezione / poprawne (z 20) | 15 / 14 | 15 / 14 |
| `tune`, zasłonięte: błąd < 5% (z 20) | 15 | 11 |
| publiczny `val`, znalezione / poprawne (z 317) | 317 / 306 | 317 / 312 |
| publiczny `val`, fałszywe detekcje | 5 | 0 |

Na S15 obróconych o 90, 180 i 270° mediana błędu wynosi teraz 1,3-1,6%, więc kierunek nie ma znaczenia.

### Karty obrócone o 90° przed klasyfikacją

Mimo lepszych narożników liczba poprawnych kart na S15 nie wzrosła. Na wycinkach z ręcznych narożników
klasyfikator ma 52/52. `order_corners` przyjmuje, że krótszy bok na zdjęciu to krótszy bok karty, a przy
dużym kącie jest odwrotnie: 19 z 52 kart było prostowanych z obrotem o 90°, w tym wszystkie 8 błędnych.

| Wybór orientacji | S15 (z 52) | `tune` (z 75 znalezionych) | `val` (z 317) |
|---|---|---|---|
| krótszy bok na zdjęciu (przed zmianą) | 44 | 74 | 312 |
| pewniejsza z dwóch klasyfikacji (niezapisane) | 52 | 71 | nie mierzono |
| lepsze dopasowanie do karty 63x88, ogniskowa 0,75 / 1,0 / 1,5 | 49 / 51 / 51 | 74 / 74 / 74 | 312 / 312 / 312 |

Dopasowanie geometryczne nie zepsuło żadnej karty. Do potoku weszło z ogniskową 1,0
(`geometry.rectify.orient_focal`), bo na dowolnym zdjęciu ogniskowa nie jest znana.

### Pomiar końcowy na S16 (jednorazowy)

Sesja nie służyła do żadnej decyzji; trzy warianty ustalone przed pomiarem. 52 całe karty na 6 zdjęciach.

| Pomiar | przed (F7-T12) | nowy detektor | nowy detektor i orientacja |
|---|---|---|---|
| poprawne | 42/52 (80,8%; 68,1–89,2%) | 40/52 (76,9%; 63,9–86,3%) | **50/52 (96,2%; 87,0–98,9%)** |
| w tym pochylenie 22-23° / 38-39° / 44-46° | 18/18, 13/17, 11/17 | 18/18, 12/17, 10/17 | 18/18, 16/17, 16/17 |
| znalezione | 52/52 | 52/52 | 52/52 |
| mediana błędu narożników | 4,9% | 1,4% | 1,4% |
| błąd < 2% / < 5% | 1 / 28 | 39 / 51 | 39 / 51 |
| fałszywe detekcje | 0 | 0 | 0 |

- Sam nowy detektor nie zwiększa liczby poprawnych kart; dopiero właściwa orientacja daje efekt.
- Dwa pozostałe błędy mają niską pewność: 2♦ jako A♦ (0,28) i 3♦ jako 4♦ (0,25).
- Po pomiarze na S16 nic nie zmieniano.

### Kontrola na `test` (S01-S12)

Sprawdzenie, czy nic się nie pogorszyło, a nie ślepy pomiar: wyniki S07-S09 z F7-T12 były powodem
tego zadania. Konfiguracja była już ustalona i po pomiarze nic nie zmieniano.

| Pomiar | F7-T12 | F7-T13 |
|---|---|---|
| całe, poprawne | 530/534 (99,3%; 98,1–99,7%) | **534/534 (100%; 99,3–100%)** |
| całe, znalezione | 531/534 | 534/534 |
| całe, błąd narożników < 5% | 415/534 | 523/534 |
| zasłonięte, poprawne | 21/30 (70,0%; 52,1–83,3%) | 19/30 (63,3%; 45,5–78,1%) |
| zasłonięte, znalezione | 26/30 | 28/30 |
| zasłonięte, błąd narożników < 5% | 25/30 | 14/30 |
| fałszywe detekcje | 8 | 2 (S06) |

- S09 (43-46°): 48/52 → 52/52. Pozostałe sesje miały już komplet całych kart.
- Karty zasłonięte: narożniki są wyraźnie mniej dokładne, tak samo jak na `tune`. Spadek liczby
  poprawnych (2 karty) mieści się w przedziale ufności, ale kierunek jest zgodny z narożnikami.

### Ograniczenia

- 6 zdjęć, jedna talia, tło i lampa jak w S15; pochylenie najwyżej 47°, choć planowane było ok. 55°.
- Losowy kierunek i losowa ogniskowa weszły w jednym treningu, więc ich wpływ nie jest rozdzielony.
- Spadła dokładność narożników kart zasłoniętych (błąd < 5%: `tune` 15 → 11 z 20, `test` 25 → 14
  z 30). Przyczyna niezbadana.

Odtworzenie: `scripts/evaluate_pipeline.py --split-file data/splits/own_scenes_v2.json --split test_angle`,
`scripts/evaluate_corners.py --split test_angle`. Wyniki: `experiments/2026-12-23_f7-t13_pipeline-own/`.

## F8-T1…F8-T5 — kalibracja i próg pewności

**Źródło:** `experiments/2026-12-17_f4-t9_resnet18_s42/metrics/`.

**Cel:** wiarygodna miara pewności i próg, przy którym dokładność przyjętych rozpoznań wynosi co najmniej
99% (materiał do E9, pełne opracowanie w F10-T6). Klasyfikator z F4-T9, bez ponownego treningu.

**Procedura:** T z minimalizacji NLL na `val` (1214 obrazów). Progi 0,50–0,99 co 0,01; wybrany najniższy, od
którego każdy wyższy też spełnia cel. Reguły ustalone przed wyborem progu: margines zastępuje maksimum,
jeśli daje pokrycie większe co najmniej o 1 pp.

### Kalibracja

| `val` | przed | po (T = 0,6232) |
|---|---|---|
| dokładność | 94,3% | 94,3% |
| średnia pewność | 79,4% | 94,2% |
| ECE (10 koszyków) | 0,150 | 0,015 |
| NLL | 0,402 | 0,263 |

- Hipoteza E9 o przesadnej pewności się nie potwierdza: model pewność zaniża. Prawdopodobna przyczyna to
  label smoothing 0,1 w treningu (niesprawdzone osobnym treningiem).

### Miara i próg (`val`)

| Miara | AURC | Próg | Pokrycie | Dokładność przyjętych (95% CI) | Błędy przyjęte |
|---|---|---|---|---|---|
| maksimum softmax | 0,00738 | 0,94 | 82,8% | 99,2% (98,4–99,6%) | 8 |
| **margines dwóch najlepszych** | 0,00699 | **0,91** | **84,2%** | 99,0% (98,2–99,5%) | 10 |

- Margines wybrany zgodnie z regułą, ale przewaga jest krucha: maksimum z progiem 0,93 przyjmuje tyle samo
  obrazów z 11 błędami zamiast 10 i tylko przez to nie spełnia celu. Obie krzywe prawie się pokrywają.

### Jednorazowe sprawdzenie progu

| Zbiór | n | Dokładność bez progu | ECE przed → po | Pokrycie | Dokładność przyjętych (95% CI) | Błędy przyjęte |
|---|---|---|---|---|---|---|
| publiczny `test` | 1189 | 94,4% | 0,162 → 0,011 | 82,3% | 99,1% (98,3–99,5%) | 9 |
| własny, całe karty | 534 | 100% | 0,088 → 0,003 | 99,8% | 100% (99,3–100%) | 0 |
| własny, pod kątem | 52 | 100% | 0,112 → 0,009 | 96,2% | 100% (92,9–100%) | 0 |
| własny, zasłonięte | 30 | 73,3% | 0,412 → 0,191 | 16,7% | 100% (56,6–100%) | 0 |

- Hipoteza o pokryciu powyżej 90% nie potwierdza się na zbiorze publicznym; na własnych całych kartach tak.
- Zasłonięte: odrzucone wszystkie 8 błędów, ale też 17 z 22 poprawnych.

### Ograniczenia

- Dolna granica przedziału ufności jest poniżej 99%, więc cel jest spełniony dla oszacowania punktowego.
- Własne wycinki mają ręczne narożniki; wynik całego potoku jest w F8-T6.
- Próg dobrany na kartach nie mówi nic o rewersach i innych przedmiotach (F8-T8).
- Jedno ziarno.

Odtworzenie: `scripts/calibrate.py` i `scripts/select_threshold.py` z `--run`; wyniki w `metrics/calibration_val.json`,
`threshold_val.json`, `threshold_val.csv` i `threshold_verify.json`.

## F8-T6 — próg pewności w całym potoku

**Źródło:** `experiments/2026-12-23_f8-t6_pipeline/`.

**Cel:** sprawdzenie statusu `pewna` / `niepewna` po detekcji i prostowaniu, z progiem ustalonym w F8-T4
(margines 0,91). Po pomiarze nic nie zmieniano.

| Zbiór | Karty | Rozpoznane poprawnie bez progu | Pewne | Błędne wśród pewnych |
|---|---|---|---|---|
| publiczny `val` | 317 | 312 | 308 | 1 (błąd anotacji) |
| własny `test`, całe | 534 | 534 | 533 (99,8%; 98,9–100%) | 0 |
| własny `test`, zasłonięte | 30 | 19 | 1 (3,3%; 0,6–16,7%) | 0 |
| własny pod kątem (S16) | 52 | 50 | 49 (94,2%; 84,4–98,0%) | 0 |
| `tune`, całe / zasłonięte | 60 / 20 | 60 / 14 | 60 / 1 | 0 |
| `tune` pod kątem (S15) | 52 | 51 | 48 | 0 |

- Obie fałszywe detekcje z S06 mają status `niepewna`.
- Próg praktycznie wyłącza rozpoznawanie kart zasłoniętych: z 19 poprawnych pewna jest 1. Dla nich
  użytkownik dostaje dwie hipotezy.
- Jedyna pewna pomyłka na `val` (`train/images/IMG_20220316_161523`, margines 0,997) to błąd anotacji:
  na zdjęciu jest 10♥, a etykieta to 10♦. Zbiór pozostaje bez zmian.
- Czasy w `summary.json` zmierzono przy obciążonym komputerze i nie nadają się do porównań
  (na własnym `test` 147 ms na zdjęcie wobec 63 ms w F7-T13).

Odtworzenie: `scripts/evaluate_pipeline.py`, dla zdjęć własnych z `--split-file data/splits/own_scenes_v2.json`.

## F8-T7 — ostrzeżenia o położeniu kart

**Źródło:** liczby kart znalezionych i niepewnych w `experiments/2026-12-23_f8-t6_pipeline/own_test/`. Liczby ostrzeżeń
i pomiary użyte do doboru progów: `experiments/f5-f8_repeat/warnings.json`.

Progi dobrane na `tune` i publicznym `val`: nakładanie obrysów powyżej 0,03 pola mniejszej karty (karty osobno: 0,
zasłonięte: co najmniej 0,048), odległość ramki od krawędzi najwyżej 0,002 boku obrazu (ucięte: do 0,0007,
najbliższa cała: 0,0022). Ostrzeżenia nie zmieniają statusu karty.

| Własny `test` | Znalezione | Ostrzeżenie o nakładaniu | Niepewne |
|---|---|---|---|
| zasłonięte | 28 | 28 | 27 |
| całe, na wierzchu wachlarza (S11) | 12 | 12 | 0 |
| całe, osobno | 522 | 2 | 1 |
| fałszywe detekcje | 2 | 2 | 2 |

- Karta na wierzchu wachlarza też dostaje ostrzeżenie, bo z obrysów nie wiadomo, która leży wyżej.
- Uciętych kart w zbiorze własnym nie ma; próg krawędzi oparty jest na 13 kartach z `val`.
- Filtr proporcji ramek pominięty: obie pozostałe fałszywe detekcje są niepewne, a filtr mógłby odrzucać
  karty pod kątem. F8-T8 potwierdziło, że nie jest potrzebny.

## F8-T8 — scenariusze praktyczne P5–P8

**Źródło:** `experiments/2026-12-23_f8-t8_scenarios/`. Zawartość zdjęć (prawdziwe karty i przedmioty): opisana tylko tutaj.

16 nowych zdjęć (iPhone 15, czarne tło), nieużytych do doboru niczego. Zawartość zdjęć spisana przed uruchomieniem
systemu; po pomiarze nic nie zmieniano.

| Scenariusz | Zdjęcia | Karty lub przedmioty | Wynik |
|---|---|---|---|
| P5, słabe światło | 3 | 12 kart | 12 pewnych i poprawnych, bez ostrzeżeń |
| P6, duży kąt | 3 | 12 kart | 9 pewnych i poprawnych, 3 niepewne (najlepsza hipoteza błędna) |
| P7, rewersy | 4 | 10 rewersów, 4 karty | rewersy: 10 niepewnych; karty: 4 pewne i poprawne |
| P8, przedmioty | 4 | pilot, kubek, pudełko, notes, 2 karty | kubek i notes niewykryte; pilot (2 detekcje) i pudełko niepewne; karty: 2 pewne i poprawne |
| jokery | 1 | 4 jokery | 4 niepewne |
| karta ucięta | 1 | 3 karty | 3 pewne i poprawne, ucięta z ostrzeżeniem „karta poza kadrem” |

- Żadna z 30 pewnych kart nie jest błędna, a z 17 detekcji czegoś innego niż karta z talii 52 żadna nie jest
  pewna. Największy margines wśród nich to 0,48 (joker), daleko od progu 0,91.
- P6: pochylenie oszacowane z wykrytych narożników to ok. 60–75°. Trzy błędne hipotezy mają margines 0,68, 0,83
  i 0,86, więc zapas do progu jest tu mały.
- P6: na jednym zdjęciu dwie karty leżące blisko siebie dostały błędne ostrzeżenie o nachodzeniu, bo przy tak
  dużym kącie narożniki są niedokładne.
- P5: telefon wydłużył naświetlanie i karty pozostały czytelne (ISO 1000–2500), więc próg jasności nie został
  osiągnięty. Scenariusz nie sprawdza zdjęć naprawdę niedoświetlonych.
- Filtr proporcji ramek niepotrzebny: jedyny wydłużony przedmiot (pilot) jest niepewny.
- Mała próba (16 zdjęć, jedno tło), więc wynik potwierdza działanie, ale nie służy do szacowania odsetka błędów.

Zdjęć nie ma w repozytorium.

## E1 — porównanie architektur klasyfikatora

**Hipoteza:** modele pretrenowane (ResNet18, MobileNetV3-Small) osiągną wyższą dokładność niż własna sieć uczona
od zera, przy tym samym zbiorze i budżecie epok.

**Konfiguracja:** `configs/experiments/e01_architectures.yaml`; ziarna 42, 43, 44; limit 50 epok, early stopping
z cierpliwością 7, augmentacja `full`, wejście 160×224. Protokół uczenia zależy od punktu startu: SimpleCNN ma
LR 1e-3, modele pretrenowane LR 1e-4 i 3 epoki warm-upu samej głowy. Wariant wybrany na `val`, `test` tylko raportowany.

**Wynik** (średnia ± odchylenie standardowe z próby; źródło: `experiments/e01/tables/wyniki.csv`):

| | SimpleCNN | ResNet18 | MobileNetV3-Small |
|---|---|---|---|
| Dokładność `val` [%] | 68,8 ± 1,8 | 94,2 ± 0,3 | 80,7 ± 0,4 |
| Macro-F1 `val` | 0,681 ± 0,018 | 0,942 ± 0,003 | 0,807 ± 0,004 |
| Dokładność `test` [%] | 67,0 ± 1,3 | 94,3 ± 0,3 | 78,9 ± 0,3 |
| Macro-F1 `test` | 0,664 ± 0,015 | 0,942 ± 0,003 | 0,789 ± 0,003 |
| Czas na kartę, GPU / CPU [ms] | 1,05 / 3,08 | 2,56 / 9,77 | 4,16 / 3,70 |
| Czas treningu [s], ziarna 43 i 44 | 207 ± 3 | 221 ± 18 | 204 ± 16 |
| Parametry [mln] | 0,40 | 11,20 | 1,57 |

**Wnioski:**

- Hipoteza potwierdzona: oba modele pretrenowane są lepsze od SimpleCNN o więcej niż rozrzut między ziarnami.
- Przewagi ResNet18 nad SimpleCNN nie można przypisać wagom z ImageNetu: w E2 ResNet18 uczony od zera
  osiągnął na `val` 94,4 ± 0,1%. Dla MobileNetV3-Small tego nie sprawdzano.
- ResNet18 ma na `val` 13,5 pp przewagi nad MobileNetV3-Small i pozostaje modelem produkcyjnym.
- MobileNetV3-Small jest szybszy od ResNet18 tylko na CPU (2,6 raza). Na GPU, przy jednej karcie naraz, jest
  wolniejszy mimo 7 razy mniejszej liczby parametrów.
- SimpleCNN nie zdążyła się douczyć: po 50 epokach ma ok. 60% na zbiorze treningowym, a najlepsze epoki to 48–50.
  Wynik dotyczy tego budżetu epok, a nie możliwości sieci.
- Dokładność MobileNetV3-Small na `val` prawie nie rośnie od ok. 30. epoki, więc limit epok nie jest głównym
  ograniczeniem.

**Ograniczenia:**

- LR i warm-up różnią się między modelem uczonym od zera a pretrenowanymi, a LR nie był strojony osobno dla żadnego
  z nich. Porównanie obejmuje więc architekturę razem z jej protokołem uczenia.
- Czas treningu podany bez ziarna 42: te przebiegi trwały ok. 3 razy dłużej, bo liczyły się przy otwartych programach.
- Czas inferencji mierzony raz (250 klasyfikacji na wariant i urządzenie); porównywalny tylko w obrębie tego pomiaru.

## E2 — transfer learning a uczenie od zera

**Hipoteza:** start z wag ImageNetu znacząco przyspieszy zbieżność i podniesie końcową dokładność, szczególnie przy
mniejszym zbiorze treningowym.

**Konfiguracja:** `configs/experiments/e02_transfer_learning.yaml`; ResNet18, ziarna 42, 43, 44, augmentacja `full`,
wejście 160×224. LR 1e-3 przy uczeniu od zera i samej głowy; fine-tuning z LR 1e-4 po warm-upie głowy z LR 1e-3.
Fine-tuning na 100% danych to przebiegi ResNet18 z E1. Podzbiór 25% ma 1422 obrazy (21–42 na klasę), ten sam dla
wszystkich ziaren. Epoka ma wtedy 22 kroki zamiast 87, dlatego limit epok, cierpliwość i warm-up są 4 razy dłuższe
(200, 28 i 12), a liczba kroków uczenia podobna.

**Wynik** (średnia ± odchylenie standardowe z próby; źródło: `experiments/e02/tables/wyniki.csv`):

| | Od zera | Zamrożony kręgosłup | Fine-tuning |
|---|---|---|---|
| 100%: dokładność `val` [%] | 94,4 ± 0,1 | 52,3 ± 0,3 | 94,2 ± 0,3 |
| 100%: dokładność `test` [%] | 93,3 ± 0,7 | 47,9 ± 0,4 | 94,3 ± 0,3 |
| 100%: epoka zbieżności | 33,7 ± 3,1 | 34,7 ± 2,9 | 25,7 ± 1,5 |
| 25%: dokładność `val` [%] | 75,9 ± 0,8 | 38,9 ± 1,0 | 78,1 ± 0,4 |
| 25%: dokładność `test` [%] | 73,0 ± 1,1 | 35,4 ± 0,6 | 75,9 ± 0,2 |
| 25%: epoka zbieżności | 129,0 ± 11,3 | 49,3 ± 6,4 | 111,0 ± 12,3 |

Epoka zbieżności to pierwsza epoka z dokładnością na `val` najwyżej 1 pp poniżej maksimum danego przebiegu. Epok przy
100% i 25% danych nie należy porównywać wprost, bo mają różną liczbę kroków.

**Wnioski:**

- Hipoteza potwierdzona częściowo. Przy pełnym zbiorze fine-tuning nie daje wyższej dokładności na `val`
  (94,2 wobec 94,4%). Na `test` jest lepszy o 1,0 pp, ale przy trzech ziarnach i takim rozrzucie to za mało,
  żeby uznać różnicę za pewną.
- Przy 25% danych fine-tuning wygrywa o 2,2 pp na `val` i 2,9 pp na `test`; na obu zbiorach najsłabsze ziarno
  fine-tuningu jest lepsze od najlepszego ziarna uczenia od zera. Przewaga rośnie więc, gdy danych jest mniej.
- Fine-tuning uczy się szybciej: przy 100% danych przekracza 80% na `val` w 5.–6. epoce, a uczenie od zera
  w 12.–13. (próg 80% wybrany po obejrzeniu krzywych, tylko do opisu).
- Zamrożony kręgosłup nie wystarcza. Przy 100% danych także na zbiorze treningowym ma tylko ok. 60%, więc
  ogranicza go nie przeuczenie, lecz same cechy z ImageNetu połączone z liniową głową.
- Ilość danych znaczy więcej niż punkt startu: ograniczenie zbioru do 25% kosztuje na `val` 16,1 pp przy
  fine-tuningu i 18,5 pp przy uczeniu od zera.
- Modelem produkcyjnym pozostaje ResNet18 po fine-tuningu: uczy się szybciej i nie jest gorszy przy pełnym zbiorze.

**Ograniczenia:**

- LR nie był strojony dla żadnego wariantu, a punkt startu zmienia się razem z protokołem uczenia (LR, warm-up).
- Uczenie od zera ani razu nie zakończyło się przez early stopping, a najlepsze epoki leżą blisko limitu
  (48–49 z 50, 177–187 z 200), więc dłuższy trening mógłby jeszcze nieco poprawić jego wynik.
- Przy zamrożonym kręgosłupie i 25% danych early stopping po `val_loss` zatrzymał trening, choć dokładność na `val`
  jeszcze rosła (do ok. 42%).
- Jeden podzbiór 25%, więc odchylenie nie obejmuje wpływu doboru obrazów.

## E3 — dekompozycja karty na figurę i kolor

**Hipoteza:** model z dwiema głowami (C) przewyższy zarówno klasyfikator 52 klas (A), jak i dwa niezależne modele (B),
bo wykorzystuje strukturę problemu bez podwajania kosztu inferencji.

**Konfiguracja:** `configs/experiments/e03_decomposition.yaml`; wszędzie ResNet18 po fine-tuningu, ziarna 42, 43, 44,
ten sam zbiór, augmentacja i protokół uczenia. A to przebiegi z E1. B to model figury i model koloru uczone osobno,
złożone w parę dla każdego ziarna. W C straty obu głów mają wagi 1:1, bez strojenia. W B i C kartę wyznacza
najlepsza figura i najlepszy kolor.

**Reguła wyboru ustalona przed wynikami:** B albo C może zastąpić A tylko wtedy, gdy na `val` jego najsłabsze ziarno
jest lepsze od najlepszego ziarna A.

**Wynik** (średnia ± odchylenie standardowe z próby; źródła: `experiments/e03/tables/wyniki.csv`,
`experiments/e03/inference_time.json`):

| | A (52 klasy) | B (dwa modele) | C (dwie głowy) |
|---|---|---|---|
| `val`: karta [%] | 94,2 ± 0,3 | 96,7 ± 0,2 | 96,0 ± 0,1 |
| `val`: figura / kolor [%] | 96,1 / 97,6 | 98,1 / 98,4 | 97,5 / 98,3 |
| `val`: iloczyn figury i koloru [%] | 93,8 ± 0,5 | 96,6 ± 0,1 | 95,8 ± 0,1 |
| `test`: karta [%] | 94,3 ± 0,3 | 97,0 ± 0,3 | 96,2 ± 0,3 |
| `test`: figura / kolor [%] | 96,3 / 97,4 | 98,2 / 98,5 | 97,9 / 98,1 |
| `test`: iloczyn figury i koloru [%] | 93,8 ± 0,3 | 96,8 ± 0,3 | 96,0 ± 0,3 |
| Czas na kartę, GPU / CPU [ms] | 2,71 / 10,77 | 4,62 / 21,08 | 2,74 / 10,78 |
| Czas treningu [s], ziarna 43 i 44 | 221 ± 18 | 427 ± 6 | 252 ± 1 |
| Parametry [mln] | 11,20 | 22,36 | 11,19 |

**Wnioski:**

- Dekompozycja pomaga. B i C spełniają regułę wyboru: najsłabsze ziarna mają na `val` 96,5% i 95,9%,
  a najlepsze ziarno A 94,6%.
- Hipoteza potwierdzona częściowo. C jest lepszy od A o 1,8 pp przy takim samym czasie i liczbie parametrów,
  ale to B jest najdokładniejszy: ma 0,7 pp przewagi nad C na `val` i 0,8 pp na `test`, w każdym ziarnie.
- Ceną B jest dwa razy więcej parametrów, dwa razy dłuższy czas na CPU i 1,7 raza dłuższy na GPU.
- Zysk pochodzi głównie z figury: na `val`, łącznie z trzech ziaren, liczba błędów figury spada ze 143 (A) do 68 (B)
  i 90 (C), a koloru z 88 do 58 i 63. Pomyłka J → K, w A 11 razy, w B nie występuje.
- W B dokładność karty jest zgodna z iloczynem dokładności składowych: w żadnym ziarnie różnica nie przekracza
  ok. 0,3 pp. Rzeczywista jest zawsze trochę wyższa, bo błędy figury i koloru częściej, niż wynikałoby z przypadku,
  dotyczą tych samych zdjęć (1–4 takie zdjęcia na zbiór, przy niezależności oczekiwane mniej niż jedno).

**Decyzja:** w systemie i jako punkt odniesienia w E4 i E8 zostaje na razie A. Wybór modelu produkcyjnego nastąpi
w F10-T10, po sprawdzeniu B i C na własnych zdjęciach.

**Możliwe wyjaśnienie** (niesprawdzone osobno): przy podziale na 13 i 4 klasy na jedną klasę przypada średnio 4 i 13
razy więcej obrazów niż przy 52 klasach.

**Ograniczenia:**

- W A figura i kolor są odczytane z najlepszej karty, a nie z sumy prawdopodobieństw po kartach.
- B dostaje dwa razy więcej obliczeń treningowych, a LR i wagi strat nie były strojone dla żadnego wariantu.
- Modele figury i C mają najlepsze epoki 48–49 z 50, więc dłuższy trening mógłby jeszcze nieco poprawić ich wynik.
- Temperatura i próg pewności z F8 dotyczą modelu A. Zmiana modelu wymaga powtórzenia kalibracji i doboru progu.
- Wyniki dotyczą zbioru publicznego; na własnych zdjęciach B i C nie były sprawdzane.

## E4 — wpływ augmentacji

**Hipoteza:** augmentacja geometryczna da największy przyrost, a fotometryczna pomoże głównie na własnych zdjęciach.
Odbicie lustrzane dodane do pełnego zestawu pogorszy wynik, bo lustrzane indeksy nie występują na kartach.

**Konfiguracja:** `configs/experiments/e04_augmentation.yaml`; ResNet18 z 52 klasami, ziarna 42, 43, 44, protokół
uczenia jak w E1. Zmienia się tylko polityka z `configs/augmentation/`. Pełny zestaw to przebiegi z E1. Własne zdjęcia:
`own_crops_v2.json`, wycinki z ręcznych narożników.

**Reguła ustalona przed wynikami:** różnica jest wyraźna, gdy na `val` najsłabsze ziarno jednego wariantu jest lepsze
od najlepszego ziarna drugiego. `test` i własne zdjęcia są tylko raportowane.

**Wynik** (dokładność [%], średnia ± odchylenie standardowe z próby; źródło: `experiments/e04/tables/wyniki.csv`):

| | Brak | Geometryczna | Fotometryczna | Pełna | Pełna z odbiciem |
|---|---|---|---|---|---|
| `val` | 85,2 ± 1,2 | 92,0 ± 0,7 | 89,3 ± 0,2 | 94,2 ± 0,3 | 92,5 ± 0,2 |
| `val`: figura / kolor | 88,9 / 94,0 | 94,5 / 96,8 | 92,3 / 96,0 | 96,1 / 97,6 | 94,8 / 96,9 |
| `test` | 83,8 ± 1,3 | 91,9 ± 0,4 | 88,7 ± 0,8 | 94,3 ± 0,3 | 92,3 ± 0,4 |
| Własne, całe karty (534) | 98,7 ± 0,0 | 100,0 ± 0,0 | 98,8 ± 0,1 | 100,0 ± 0,0 | 100,0 ± 0,0 |
| Własne, pod kątem (52) | 97,4 ± 1,1 | 100,0 ± 0,0 | 98,1 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 |
| Własne, zasłonięte (30) | 56,7 ± 6,7 | 64,4 ± 1,9 | 71,1 ± 3,8 | 70,0 ± 5,8 | 60,0 ± 3,3 |

**Wnioski:**

- Augmentacja jest potrzebna: pełny zestaw daje na `val` 9,0 pp więcej niż jej brak i jest wyraźnie lepszy od każdego
  innego wariantu.
- Hipoteza potwierdzona częściowo. Sama geometryczna daje na `val` +6,8 pp, a sama fotometryczna +4,1 pp i różnica
  między nimi jest wyraźna. Fotometryczna nie pomogła natomiast na własnych całych kartach: 20 błędów wobec 21 bez
  augmentacji (łącznie z trzech ziaren, na 1602 klasyfikacje).
- Odbicie lustrzane szkodzi: −1,7 pp na `val` i −2,0 pp na `test`; najlepsze ziarno z odbiciem ma na `val` 92,7%,
  a najsłabsze bez odbicia 94,0%. Potwierdza to decyzję z sekcji 6.2 planu.
- Odbicie pogarsza nie tylko figury. Na `val` liczba błędów figury rośnie ze 143 do 191, a koloru z 88 do 113, choć
  same symbole kolorów są symetryczne. Przyczyny wzrostu błędów koloru nie sprawdzano.
- Własne całe karty nie rozróżniają trzech najlepszych wariantów: każdy ma 100%. Szkodliwości odbicia na nich nie widać.
- Każdy wariant, także pełny, osiąga na zbiorze treningowym co najmniej 99,6%. Augmentacja zmniejsza różnicę między
  zbiorem treningowym a `val`, ale jej nie usuwa.

**Odwrócony as pik.** Na własnych całych kartach wszystkie błędy wariantów bez augmentacji geometrycznej to A♠
rozpoznany jako A♥, zawsze na odwróconej karcie: duży pik do góry nogami przypomina serce. Sprawdzono to osobnym
pomiarem, już po obejrzeniu wyników (`experiments/e04/rotation_180.json`):

- Po obrocie wycinków o 180° model bez augmentacji (ziarno 42) rozpoznaje poprawnie wszystkie 7 dawniej błędnych A♠,
  a myli 3 dawniej poprawne.
- Na `val` obrót obniża wynik o 4,5 pp bez augmentacji i o 3,4 pp przy samej fotometrycznej. W wariantach z obrotem
  o 180° w treningu spadek wynosi najwyżej 0,5 pp.

**Decyzja:** pełna augmentacja zostaje w systemie i jako punkt odniesienia w E8.

**Ograniczenia:**

- Pełny zestaw zawiera też cutout, którego nie ma w wariantach częściowych, więc jego przewagi nad nimi nie można
  rozdzielić na poszczególne transformacje.
- Kart zasłoniętych jest 30 z jednej sesji; jedna karta to 3,3 pp, więc kolejność wariantów na nich jest niepewna.
- Bez augmentacji early stopping po `val_loss` kończył trening wcześniej (17–39 epok), a rozrzut między ziarnami jest
  największy.
- Własne zdjęcia to głównie jedna talia, a A♠ występuje w `test` 10 razy.

## E8 — rozdzielczość wejścia

**Hipoteza:** istnieje próg rozdzielczości, poniżej którego indeks narożny przestaje być czytelny i dokładność
gwałtownie spada; powyżej niego przyrosty są niewielkie, a koszt rośnie kwadratowo.

**Konfiguracja:** `configs/experiments/e08_resolution.yaml`; ResNet18 z 52 klasami, ziarna 42, 43, 44, pełna
augmentacja, protokół uczenia jak w E1. Zmienia się tylko `input.size`. 224×160 to przebiegi z E1.

**Reguła ustalona przed wynikami:** wskazać najmniejszy rozmiar, który na `val` nie jest wyraźnie gorszy od
najlepszego. Wariant jest wyraźnie gorszy, gdy jego najlepsze ziarno przegrywa z najsłabszym ziarnem lepszego.

**Wynik** (średnia ± odchylenie standardowe z próby; źródła: `experiments/e08/tables/wyniki.csv`,
`experiments/e08/inference_time.json`):

| Wysokość × szerokość | 64×46 | 96×69 | 128×91 | 160×114 | 224×160 | 320×229 |
|---|---|---|---|---|---|---|
| Dokładność `val` [%] | 72,9 ± 2,1 | 78,6 ± 0,2 | 83,3 ± 0,9 | 88,9 ± 0,5 | 94,2 ± 0,3 | 96,1 ± 0,1 |
| `val`: figura / kolor [%] | 78,8 / 86,0 | 83,1 / 91,5 | 86,9 / 93,8 | 92,1 / 95,5 | 96,1 / 97,6 | 97,5 / 98,4 |
| Dokładność `test` [%] | 69,1 ± 2,0 | 76,1 ± 0,4 | 80,9 ± 0,3 | 87,1 ± 0,4 | 94,3 ± 0,3 | 96,1 ± 0,3 |
| Własne, całe karty [%] | 99,8 ± 0,2 | 99,9 ± 0,1 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 |
| Czas na kartę, GPU / CPU [ms] | 2,28 / 4,86 | 2,34 / 5,83 | 2,46 / 6,96 | 2,52 / 8,22 | 2,58 / 11,51 | 2,86 / 19,58 |
| Pamięć GPU, inferencja [MB] | 62,7 | 62,9 | 62,9 | 63,1 | 63,5 | 64,5 |
| Indeks narożny, wysokość [px] | ok. 9 | ok. 14 | ok. 18 | ok. 23 | ok. 32 | ok. 46 |

Wysokość indeksu przeliczona z sekcji 1.2a planu (ok. 20 px przy karcie o wysokości 140 px), nie zmierzona.
Obejmuje figurę razem z symbolem koloru.

**Wnioski:**

- Według reguły wskazany jest rozmiar 320×229: jego najsłabsze ziarno ma na `val` 96,1%, a najlepsze ziarno 224×160
  94,6%. Przewaga średniej to 1,9 pp na `val` i na `test`.
- Hipoteza potwierdzona częściowo. Powyżej 224×160 przyrost maleje, ale nagłego progu nie ma: od 64×46 do 224×160
  każdy kolejny rozmiar daje 4,7–5,7 pp.
- Koszt rośnie wolniej, niż zakładano. Między skrajnymi rozmiarami liczba pikseli rośnie 25 razy, a czas na CPU
  4 razy. Na GPU, przy jednej karcie naraz, różnica to 0,6 ms. Pamięć prawie się nie zmienia, bo dominują wagi.
- Przejście z 224×160 na 320×229 wydłuża czas na CPU 1,7 raza, a na GPU o 0,3 ms.
- Zmniejszanie obrazu zaciera kształt symbolu koloru: przy 64×46 na `val` 72% błędów koloru to pomyłki w obrębie
  barwy (♥/♦ i ♠/♣), a przy 224×160 50%. Wśród figur najczęściej mylone są wtedy J, Q i K.
- Własne całe karty prawie nie zależą od rozdzielczości: nawet przy 64×46 są 3 błędy na 1602 klasyfikacje z trzech
  ziaren. Wynik na klasycznych taliach nie mówi więc, jaka rozdzielczość jest potrzebna dla nietypowych.

**Możliwe wyjaśnienie przewagi 320×229** (niesprawdzone osobno): obrazy publiczne mają 224×224 px, więc szerokość 160
zmniejsza je w poziomie, a 229 już nie. W pionie obraz jest tylko powiększony, ale sieć dostaje większe mapy cech.
Tych dwóch przyczyn eksperyment nie rozdziela.

**Decyzja:** w systemie zostaje na razie 224×160. 320×229 jest kandydatem w F10-T10, razem z wariantami B i C z E3;
łącznego działania obu zmian nie sprawdzano. Zmiana wymaga nowych wag, kalibracji, progu i większego wycinka
po prostowaniu.

**Ograniczenia:**

- Największy sprawdzony rozmiar jest najlepszy, więc eksperyment nie pokazuje, gdzie wzrost się kończy.
- Przy 320×229 żaden trening nie zakończył się przez early stopping, a najlepsze epoki to 47–50 z 50, więc dłuższy
  mógłby jeszcze nieco poprawić wynik. Trening trwa ok. 430 s wobec 221 s przy 224×160.
- Przy 64×46 trening z ziarnem 43 zatrzymał się już po 23 epokach (70,5% na `val`), stąd duży rozrzut.
- Rozmycie w augmentacji jest podane w pikselach, więc na małych obrazach działa względnie mocniej i może zaniżać
  ich wynik.
- Własne wycinki mają 224×160 px, więc przy 320×229 są tylko powiększane. Zysku z większego wycinka prostowanego
  wprost ze zdjęcia nie sprawdzano.
- Czas mierzony raz (250 klasyfikacji na wariant i urządzenie).

## Podsumowanie eksperymentów klasyfikacji (E1–E4, E8)

Wszystkie na zbiorze `classification_v1`, po 3 ziarna, wybór na `val`. Punkt odniesienia to ten sam ResNet18
(52 klasy, pełna augmentacja, 224×160): 94,2 ± 0,3% na `val`, 94,3 ± 0,3% na `test`.

| Eksperyment | Hipoteza | Ocena | Najważniejszy wynik (`val`) |
|---|---|---|---|
| E1 | modele pretrenowane lepsze od własnej sieci | potwierdzona | ResNet18 94,2%, MobileNetV3-Small 80,7%, SimpleCNN 68,8% |
| E2 | wagi ImageNetu przyspieszają uczenie i podnoszą wynik | potwierdzona częściowo | 100% danych: 94,2% wobec 94,4% od zera; 25% danych: 78,1% wobec 75,9% |
| E3 | dwie głowy lepsze od 52 klas i od dwóch modeli | potwierdzona częściowo | 52 klasy 94,2%, dwa modele 96,7%, dwie głowy 96,0% |
| E4 | geometryczna daje najwięcej, fotometryczna pomaga na własnych zdjęciach, odbicie szkodzi | potwierdzona częściowo | bez augmentacji 85,2%, pełna 94,2%, z odbiciem 92,5% |
| E8 | istnieje próg rozdzielczości, powyżej którego zysk jest mały | potwierdzona częściowo | 64×46 72,9%, 224×160 94,2%, 320×229 96,1% |

**Wspólne wnioski:**

- Najwięcej kosztują braki w danych i obrazie: wejście 64×46 (−21,3 pp), 25% danych (−16,1 pp) i brak augmentacji
  (−9,0 pp). Podział na figurę i kolor oraz większe wejście dają po ok. 2 pp ponad punkt odniesienia.
- Punkt odniesienia nie jest najlepszym znalezionym rozwiązaniem. Wyraźnie lepsze na `val` są warianty B i C z E3
  oraz 320×229 z E8.
- `test` daje tę samą kolejność wariantów co `val`, z wyjątkiem E2 przy 100% danych: tam na `val` minimalnie lepsze
  jest uczenie od zera, a na `test` fine-tuning.
- Własne całe karty nie nadają się do wyboru modelu: ResNet18 z pełną augmentacją ma na nich 100% już od 128×91.

**Kandydaci do F10-T10:**

| Kandydat | `val` [%] | `test` [%] | Czas na CPU względem punktu odniesienia |
|---|---|---|---|
| B: dwa modele, 224×160 | 96,7 ± 0,2 | 97,0 ± 0,3 | 2,0 raza dłuższy |
| C: dwie głowy, 224×160 | 96,0 ± 0,1 | 96,2 ± 0,3 | taki sam |
| 52 klasy, 320×229 | 96,1 ± 0,1 | 96,1 ± 0,3 | 1,7 raza dłuższy |

**Czego nie sprawdzono:**

- Dekompozycji razem z wejściem 320×229; zysków nie można po prostu dodać.
- Wariantów B i C na własnych zdjęciach oraz żadnego z kandydatów w całym potoku.
- Kalibracji i progu dla kandydatów; obecne wartości dotyczą modelu z F4-T9.
- LR i wag strat nie strojono w żadnym eksperymencie.

**Czasy.** Ten sam przebieg ResNet18 ma na GPU 2,56, 2,71 i 2,58 ms, a na CPU 9,77, 10,77 i 11,51 ms odpowiednio
w E1, E3 i E8. Czasy w milisekundach można porównywać tylko w obrębie jednego eksperymentu, dlatego w tabeli
kandydatów są stosunki.

## F9-T9 — analiza błędów klasyfikacji

Odpowiedzi na pytania z sekcji 10.4 planu, z zapisanych predykcji E3 (po 3 ziarna, bez nowych treningów). Szczegółowo
wariant A (52 klasy, model używany w systemie); B (dwa modele) i C (dwie głowy) dla porównania. Wzorce szukane na
`val`, sprawdzane na `test`. Liczby błędów są sumą z 3 ziaren, więc jeden obraz może dać do 3 błędów.

Źródło: `experiments/f9-t9_errors/` (`python scripts/analyze_errors.py`). Macierz 52×52:
`plots/pomylki_karty_a.pdf`; macierze 13×13 i 4×4 są w `experiments/e03/plots/`.

### 1. Które pary mylą się najczęściej

- **Figury:** na `val` J/K (14 błędów, 7 obrazów), 3/5 (13, 7 obrazów) i 5/6 (9, 6 obrazów); na `test` 3/5 (10),
  2/3 (8) i 8/9 (8). Na obu zbiorach powtarza się tylko 3/5. J/K to głównie J♠/K♠: 9 z 10 błędów tej pary
  pochodzi z 3 obrazów z waletem w koronie albo o nietypowym rysunku.
- **Karty:** żadna para nie dominuje; najczęstsza (J♠/K♠) to 10 z 211 błędów na `val`.

| Hipoteza | Błędy `val` | Błędy `test` | Dla porównania | Ocena |
|---|---|---|---|---|
| 6/9 | 4 | 7 | średnio 1,8 i 1,7 na parę figur | częstsze niż średnio, ale nie główne |
| Q/K | 7 | 6 | jak wyżej | częstsze niż średnio, ale nie główne |
| ♠/♣ | 21 | 12 | średnio 11 i 10,5 na parę o różnej barwie | niepotwierdzona: na `val` tyle samo ma ♥/♠ (21), na `test` ♥/♠ ma więcej (19) |
| ♥/♦ | 23 | 38 | jak wyżej | potwierdzona |

### 2. Figura czy kolor

| Wariant, zbiór | Błędy | Tylko figura | Tylko kolor | Oba | Kolor: ta sama barwa / inna barwa |
|---|---|---|---|---|---|
| A, `val` | 211 | 123 | 68 | 20 | 44 / 44 |
| A, `test` | 204 | 112 | 72 | 20 | 50 / 42 |
| B, `val` | 121 | 63 | 53 | 5 | 35 / 23 |
| B, `test` | 108 | 56 | 45 | 7 | 28 / 24 |
| C, `val` | 146 | 83 | 56 | 7 | 36 / 27 |
| C, `test` | 136 | 69 | 60 | 7 | 39 / 28 |

- Częściej myli się figura. Obie części naraz są błędne tylko w ok. 10% pomyłek A; przy losowej błędnej karcie
  byłoby to 71% (36 z 51). Model zwykle odczytuje więc poprawnie jedną z dwóch części.
- Ok. połowa pomyłek koloru A zostaje w obrębie barwy, a przy losowym kolorze byłaby to jedna trzecia. Barwa pomaga,
  ale druga połowa pomyłek ją przekracza, co pasuje do obrazów z symbolami w nietypowej barwie (niżej).
- B i C mają mniej błędów figury i koloru niż A, a najmocniej ubywa pomyłek obu części naraz.

### 3. Czy są klasy systematycznie słabe

- Odsetki błędów klas na `val` i `test` prawie się nie wiążą (korelacja rang 0,12). Najsłabsza na `val` 5♦ (20%) ma
  na `test` 8%. Wyjątkiem jest 3♥: 19% na obu zbiorach, ale to tylko 5 i 4 różne obrazy.
- Związek z liczbą obrazów treningowych (82–134 na klasę) jest słaby: −0,13 na `val` i −0,25 na `test`. Dla B i C
  korelacje mieszczą się między −0,04 a 0,09.
- Klasa ma 18–29 obrazów, więc jeden stale błędny obraz to ok. 3–6 pp. Ranking klas zależy głównie od tego, jakie
  obrazy do nich trafiły.

### Obrazy błędne we wszystkich ziarnach

Na `val` 88 obrazów jest błędnych w co najmniej jednym ziarnie, z czego **52 w każdym**; na `test` 43 z 95. Te 52 obrazy
dają 156 z 211 błędów. Większość błędów wynika więc z konkretnych obrazów, a nie z losowości treningu. Przyczyny
przypisane po obejrzeniu (`categories.csv`):

| Przyczyna | Obrazy | Przykład |
|---|---|---|
| nietypowa talia (rysunek, układ symboli, krój cyfr) | 24 | walet w koronie → K♠; trójka z pięcioma symbolami → 5♥ |
| nietypowa barwa symboli | 10 | czerwone trefle → 7♥; kiery jako czarne kontury → 6♠ |
| karta obrócona w kadrze | 7 | 2♣ → 5♣ |
| błąd etykiety | 5 | as kier opisany jako A♠ |
| brak pojedynczej karty | 3 | wachlarz siódemek, cztery króle, koszulka z nadrukiem |
| nieczytelny indeks | 2 | blady indeks i dziury w karcie → 8♥ |
| bez widocznej przyczyny | 1 | 9♥ → 9♦ |

- **Symbole:** pomyłki 3 → 5 i J → K wskazują, że model korzysta z liczby symboli i rysunku, a nie tylko z indeksu.
  To wniosek z przykładów, bez osobnego pomiaru.
- **Obrót:** augmentacja obejmuje obroty do ±10° i o 180°, a te karty są obrócone mocniej. W systemie wycinek jest
  wcześniej prostowany, więc ta przyczyna dotyczy głównie zbioru publicznego.
- **Etykiety:** we wszystkich 5 przypadkach każde ziarno A podaje kartę widoczną na obrazie. Z poprawnymi etykietami
  wynik A na `val` byłby wyższy o 0,4 pp. Etykiety zostają bez zmian (decyzja z F4-T11).
- **B i C:** z 52 obrazów B stale myli 20, a C 27. Wśród nich są wszystkie błędne etykiety i obrazy bez pojedynczej karty.
  Z 24 obrazów nietypowych talii B stale myli 7, a C 9.

### 4. Warunki zdjęcia

Zbiór publiczny nie ma opisu oświetlenia ani kąta, więc zależność sprawdzona jest na własnych wycinkach (model A):

| Zbiór | Wycinki | Błędy (3 ziarna) | Korelacja rang p(poprawnej karty) z: kątem / jasnością / ostrością |
|---|---|---|---|
| całe karty, S01–S12 | 534 | 0 z 1602 | −0,03 / 0,00 / 0,09 |
| pod kątem, S16 | 52 | 0 z 156 | −0,16 / −0,02 / 0,25 |
| zasłonięte, S11 | 30 | 27 z 90 | −0,02 / 0,01 / 0,13 |

- Przy całych kartach błędów nie ma, więc zależności błędów od warunków nie da się policzyć. Widać tylko spadek
  pewności przy dużym kącie: wszystkie 9 wycinków z p(poprawnej karty) poniżej 0,83 ma kąt co najmniej 59,8°.
  Najniższa wartość to 0,47. Wpływu jasności nie widać.
- Błędy na własnych zdjęciach pojawiają się dopiero przy zasłonięciu ok. połowy karty.

### Ograniczenia

- Przyczyny to ocena wzrokowa, przypisana jednemu obrazowi po jednej. Kategoria „karta obrócona” została dodana
  dopiero po obejrzeniu obrazów. Obrazy z `test` nie były oglądane.
- Pary liczone są na kilku obrazach, więc kolejność par może się zmienić na innym zbiorze.
- Kąt i ostrość na własnych zdjęciach zmieniają się razem (dalsze karty są nieostre), a zasłonięte karty pochodzą
  z jednej sesji.
- Zbiór jest oznaczony jako CC0, ale część obrazów ma znaki wodne banków zdjęć, więc ich pochodzenie jest niepewne.
  Plansza z przykładami nie jest dołączona do repozytorium; skrypt odtwarza ją w `results/thesis_figures/`.

## F10-T1 — metryka end-to-end

**Źródło:** `experiments/f10-t1_e2e-val/`, pola `e2e` i `latency_ms` w `summary.json`.

**Cel:** sprawdzenie metryki z sekcji 10.3 planu na znanym wyniku. Pomiar kontrolny na publicznym `val`,
bez zmian w konfiguracji systemu.

Karta z anotacji trafia do jednej z czterech grup, więc udziały sumują się do 100%:

| Wynik karty | Warunek | Liczba (z 317) | Udział |
|---|---|---|---|
| **poprawna** (dokładność end-to-end) | wykryta, dobra klasa, powyżej progu | 307 | **96,8%** (94,3–98,3%) |
| błędna przyjęta | wykryta, zła klasa, powyżej progu | 1 | 0,3% |
| odrzucona | wykryta, poniżej progu | 9 | 2,8% |
| pominięta | niewykryta przy IoU 0,5 | 0 | 0,0% |

- Fałszywe detekcje (tu 0) nie odpowiadają żadnej karcie, dlatego są liczone osobno.
- Bez progu poprawnych jest 312 z 317, więc próg odrzuca 5 dobrych rozpoznań. Jedyna błędna przyjęta karta
  to błąd anotacji opisany w F8-T6.
- Czas na obraz (GPU, 64 obrazy): mediana 39 ms, 95. percentyl 54 ms. Skalowanie wejścia i NMS wchodzą w czas
  detekcji, a normalizacja wycinków w czas klasyfikacji; osobno nie są mierzone.

Odtworzenie: `python scripts/evaluate_pipeline.py --split val --output experiments/f10-t1_e2e-val`.

## E5 — wpływ korekcji perspektywy

**Źródło:** `experiments/e05/` (`tables/`, `cards.csv`, `pipeline_cards.csv`, `time.json`, `decision.json`).

**Hipoteza:** korekcja perspektywy poprawi dokładność, a przyrost będzie rósł wraz z kątem obserwacji karty.

**Warianty** (`configs/experiments/e05_rectification.yaml`, ResNet18, ziarna 42, 43, 44):

- **P** — z korekcją: przebiegi z E1, wycinki wyprostowane.
- **B** — bez korekcji: te same obrazy publiczne, ale jako symulowane wycinki z ramki (`classification/box_crop.py`): obrót
  0–360°, kąt 0–75°, tła jak w scenach dla detektora. Tak samo przekształcony jest `val`, stały w każdej epoce.
- **P→crop** — modele P na wycinkach z ramki: skutek wyłączenia korekcji bez ponownego treningu.

**Reguła ustalona przed wynikami:** decyzja na całych kartach `tune` i `tune_angle` (112). Korekcja zostaje, jeśli jej
najsłabsze ziarno jest lepsze od najlepszego B; bez wyraźnej różnicy decyduje koszt czasu. `test` tylko raportowany.

**Klasyfikator na ręcznych narożnikach i ramkach** (dokładność [%], średnia ± odchylenie z 3 ziaren):

| Własne karty | n | P | B | P→crop |
|---|---|---|---|---|
| **strojenie, razem** | 112 | 100,0 ± 0,0 | 100,0 ± 0,0 | 82,4 ± 2,2 |
| `test` + `test_angle`, 0–15° | 98 | 100,0 ± 0,0 | 100,0 ± 0,0 | 97,3 ± 1,6 |
| — 15–30° | 274 | 100,0 ± 0,0 | 100,0 ± 0,0 | 92,8 ± 0,2 |
| — 30–45° | 104 | 100,0 ± 0,0 | 100,0 ± 0,0 | 92,0 ± 2,0 |
| — >45° | 110 | 100,0 ± 0,0 | 99,7 ± 0,5 | 77,3 ± 0,9 |
| zasłonięte, `tune` | 20 | 90,0 ± 5,0 | 40,0 ± 0,0 | 16,7 ± 2,9 |
| zasłonięte, `test` | 30 | 71,1 ± 3,8 | 25,6 ± 13,5 | 15,6 ± 1,9 |

Przedziały ufności i wyniki według sesji: `tables/kat.csv`, `tables/sesje.csv`.

**Cały potok** (karty wykryte i poprawne ze wszystkich, bez progu pewności, bo 0,91 dotyczy tylko obecnych wag):

| Własne karty | n | P | B | P→crop |
|---|---|---|---|---|
| `tune` | 60 | 100,0 ± 0,0 | 100,0 ± 0,0 | 92,2 ± 2,5 |
| `tune_angle` (S15) | 52 | 97,4 ± 1,1 | 100,0 ± 0,0 | 75,6 ± 1,1 |
| `test` | 534 | 99,9 ± 0,1 | 100,0 ± 0,0 | 93,7 ± 0,6 |
| `test_angle` (S16) | 52 | 96,2 ± 0,0 | 99,4 ± 1,1 | 61,5 ± 1,9 |
| zasłonięte, `tune` | 20 | 66,7 ± 2,9 | 26,7 ± 2,9 | 10,0 ± 0,0 |
| zasłonięte, `test` | 30 | 62,2 ± 1,9 | 22,2 ± 5,1 | 11,1 ± 6,9 |

W wariancie P wyprostowana została każda znaleziona karta (100%).

**Czas na kartę** (mediana z 71 kart × 5 powtórzeń, RTX 3060 Ti, 20 wywołań rozgrzewki przed każdą serią):

| Etap | P | B |
|---|---|---|
| przygotowanie wycinka | 3,8 ms | 3,4 ms |
| klasyfikacja, GPU / CPU | 2,6 / 10,6 ms | 2,6 / 10,9 ms |

**Wnioski:**

- Hipoteza niepotwierdzona dla całych kart: sieć uczona na kartach pochylonych radzi sobie z perspektywą sama. Różnicy nie ma
  w żadnym przedziale kąta (jedyny błąd B to 1 z 330 klasyfikacji powyżej 45°).
- W całym potoku na zdjęciach pod kątem P myli 1–2 karty z 52, a B najwyżej 1. Na ręcznych narożnikach P nie myli żadnej,
  więc te błędy pochodzą z niedokładnych narożników detektora. Różnica to pojedyncze karty.
- Korekcji nie można po prostu wyłączyć: model P na wycinkach z ramki traci tym więcej, im większy kąt (do 22,7 pp).
- Karty zasłonięte: korekcja pomaga wyraźnie, w potoku 62,2 wobec 22,2% na `test`. Możliwa przyczyna:
  w ramce widać także karty sąsiednie. Nie sprawdzono tego osobnym pomiarem.

**Decyzja według reguły:** brak wyraźnej różnicy, więc rozstrzyga czas, a wariant bez korekcji jest szybszy o 0,4 ms
na kartę. Reguła nie obejmowała kart zasłoniętych; ich przewaga w P została zauważona po obejrzeniu wyników. Konfiguracja
pozostaje bez zmian do F10-T10.

**Ograniczenia:**

- Oba warianty osiągają na całych kartach ok. 100%, więc zbiór nie pokaże małej różnicy między nimi.
- Symulacja nie zawiera sąsiednich kart, cieni ani silnej nieostrości. Słaby wynik B na kartach zasłoniętych może częściowo
  wynikać z braku sąsiednich kart w treningu; nie sprawdzono tego.
- B uczył się przez pełne 50 epok, a najlepsza epoka to średnio 48, więc dłuższy trening mógłby go poprawić. Trwał też dłużej (ok. 13,5 min).
- Kart zasłoniętych jest 30 i 20, każda grupa z jednej sesji. Czas dotyczy dużych zdjęć z telefonu.

Odtworzenie: `scripts/run_experiment.py`, potem `scripts/evaluate_rectification.py` (`cards`, `pipeline`, `time`, `report`).

## E7 — detektor konturowy a YOLO

**Źródło:** `experiments/e07/` (`tables/warunki.csv`, `nachodzace.csv`, `potok.csv`, `strojenie.csv`, `time.json`).

**Hipoteza:** detektor konturowy dorówna YOLO w warunkach kontrolowanych (jednolite tło, dobre światło, karty rozdzielone),
a wyraźnie ustąpi przy tle jasnym lub wzorzystym, słabym świetle i kartach nachodzących.

**Detektory:** YOLO z potoku (`yolo_corners`), konturowy z ustawieniami startowymi (`contour.yaml`) i dostrojony
(`contour_tuned.yaml`). Strojenie: 80 zestawów (sposób progowania, domknięcie, filtry proporcji i dopasowania) na S13–S15,
wybór według F1. F1 na `tune` wzrosło z 0,683 do 0,901. Filtry kształtu dodano do siatki po pierwszym przebiegu na `tune`,
bo dolna granica proporcji 1,15 odrzucała 12 z 52 kart z S15.

**Reguła ustalona przed wynikami:** klasyczne CV wystarcza, gdy recall i precision dostrojonego detektora konturowego są
najwyżej 5 pp niższe niż YOLO.

**Recall w podziale na warunki** (IoU 0,5; w nawiasie znalezione karty):

| Warunki | Sesja | YOLO | Konturowy | Dostrojony | Wystarcza |
|---|---|---|---|---|---|
| odniesienie: ciemne tło, lampa | S01 | 100% (52/52) | 100% | 100% (52/52) | tak |
| inna talia | S12 | 100% (52/52) | 100% | 100% (52/52) | tak |
| różna liczba kart | S10 | 100% (54/54) | 100% | 100% (54/54) | tak |
| flesz | S02 | 100% (52/52) | 100% | 100% (52/52) | tak |
| słabe światło | S04 | 100% (52/52) | 100% | 100% (52/52) | tak |
| jasne tło | S05 | 100% (52/52) | 0% | 15,4% (8/52) | nie |
| wzorzyste tło | S06 | 100% (52/52) | 9,6% | 63,5% (33/52) | nie |
| kąt 15–30° | S07 | 100% (52/52) | 96,2% | 100% (52/52) | tak |
| kąt 30–45° | S08 | 100% (52/52) | 86,5% | 92,3% (48/52) | nie |
| kąt >45° | S09 | 100% (52/52) | 67,3% | 75,0% (39/52) | nie |
| kąt 15–60° | S16 | 100% (52/52) | 65,4% | 100% (52/52) | tak |
| karty nachodzące | S11 | 95,2% (40/42) | 0% | 21,4% (9/42) | nie |
| **własne razem** | | **99,7%** (614/616) | 70,0% | **81,7%** (503/616) | nie |
| publiczny `test` | | 99,7% (314/315) | 7,9% | 18,7% (59/315) | nie |

| Razem | YOLO | Konturowy | Dostrojony |
|---|---|---|---|
| własne: precision / F1 / mAP@50 | 99,7% / 0,997 / 0,999 | 99,8% / 0,823 / 0,713 | 99,2% / 0,896 / 0,841 |
| publiczny `test`: precision / F1 / mAP@50 | 98,7% / 0,992 / 0,990 | 67,6% / 0,142 / 0,073 | 79,7% / 0,303 / 0,244 |
| własne: dokładność end-to-end (z progiem 0,91) | 94,6% (92,6–96,2%) | 69,5% (65,7–73,0%) | 79,9% (76,5–82,8%) |
| czas na zdjęcie, CPU | 26 ms | 9 ms | 54–55 ms |
| czas na zdjęcie, GPU | 11–12 ms | — | — |

**Wnioski:**

- Hipoteza potwierdzona częściowo. Na ciemnym tle przy kartach rozdzielonych oba detektory znajdują wszystkie karty. Słabe
  światło nie przeszkodziło konturowemu: karty nadal wyraźnie odcinają się od ciemnego tła.
- O wyniku decyduje kontrast karty z tłem i rozdzielenie kart. Na jasnym tle dostrojony detektor znajduje 8 z 52 kart, a przy
  kartach nachodzących 9 z 42, bo kontur obejmuje kilka kart naraz. Żadna z tych 9 nie przeszła potem progu pewności.
- Fałszywych detekcji jest mało w każdym wariancie na własnych zdjęciach (1–4). Konturowy głównie pomija karty.
- Konturowy z ustawieniami startowymi jest ok. trzy razy szybszy od YOLO na CPU, ale dostrojony już dwa razy wolniejszy.
- W całym potoku YOLO daje 94,6% wobec 79,9%. Z 31 kart odrzuconych przez próg 27 pochodzi z sesji kart nachodzących.

**Decyzja:** detektor produkcyjny bez zmian; ostateczny wybór w F10-T10.

**Ograniczenia:**

- Straty na S08 i S09 nie świadczą o granicy samej metody. Na sprawdzonym zdjęciu z S09 kontury kart były poprawne,
  a odrzucił je filtr największej proporcji (2,2): karty leżące bokiem mają pod dużym kątem proporcję do 3,3. Na `tune`
  takich kart nie było, a po obejrzeniu wyników testu ustawień nie zmieniano.
- `tune` nie ma jasnego ani wzorzystego tła, więc strojenie nie przygotowało detektora na S05 i S06.
- Każde warunki to jedna sesja i 42–54 karty (np. dla 52/52 przedział ufności to 93,1–100%).
- Pewność detektora konturowego to dopasowanie do czworokąta, a nie prawdopodobieństwo, więc mAP@50 ma dla niego mniejsze
  znaczenie. Do mAP filtr dopasowania był wyłączony, a YOLO miało próg 0,001.
- Czas mierzono na dużych zdjęciach z telefonu; konturowy z 16 wątkami OpenCV, jak przy użyciu bez YOLO.

Ilustracje: `plots/recall_warunki`, `plots/przyklady_bledow` (zielone: znalezione, niebieskie: pominięte, czerwone: fałszywe).
Odtworzenie: `scripts/compare_detectors.py` (`tune`, `evaluate`, `time`, `report`).

## F10-T4 — detektor jednoetapowy z 52 klasami

**Źródło:** `experiments/2026-12-30_e06_yolo-n-cards_s42/` (`metrics/summary.json`, `val_split.json`, `tune_cards.csv`).
Odtworzenie: `scripts/export_cards.py`, `scripts/train_detector.py`, `scripts/evaluate_card_detector.py`.

**Cel:** model, który jednym przebiegiem podaje położenie i kartę, do porównania z systemem dwuetapowym (E6, F10-T5).

**Trening:** YOLO26n, wejście 640, ziarno 42. Obrazy, ramki, augmentacja i optymalizator takie jak w detektorze
produkcyjnym (F7-T13): 302 zdjęcia, 5000 scen `v5` i 2000 scen `v5_fans`. Różnice: etykieta karty zamiast jednej klasy,
brak narożników. W danych treningowych jest od 421 (AD) do 1172 (10D) wystąpień karty.

**Walidacja** (położenie: te same detekcje oceniane bez sprawdzania, która to karta):

| Zbiór | Obrazy / karty | mAP50 | mAP50-95 | mAP50 położenia | mAP50-95 położenia |
|---|---|---|---|---|---|
| zdjęcia (`val`) | 65 / 317 | 94,3% | 88,4% | 100,0% | 88,8% |
| sceny (`v5_val`) | 400 / 2042 | 95,4% | 88,2% | 98,9% | 91,5% |

**Własne zdjęcia `tune`** (próg pewności 0,25, jak w detektorze produkcyjnym):

| Zbiór | Karty | Znalezione | Poprawnie nazwane | Nadmiarowe detekcje |
|---|---|---|---|---|
| S13, S14 | 80 | 80 | 79 | 3 |
| S15 (pod kątem) | 52 | 52 | 48 | 0 |

- Pomyłki dotyczą sąsiednich wartości (4D/5D, 9C/8C, 4S/5S, 2H/3H) i koloru figury (QH/QD).
- Wszystkie 3 nadmiarowe detekcje to druga etykieta na znalezionej już karcie (IoU co najmniej 0,89). W F10-T5 trzeba
  zostawić jedną, najpewniejszą kartę na ramkę, inaczej model jednoetapowy będzie miał sztuczne fałszywe detekcje.

**Ograniczenia:**
- Jedno ziarno, więc rozrzut między treningami nie jest znany.
- Na zdjęciach `val` jest tylko 21 z 52 kart, część w kilku egzemplarzach; mAP jest średnią po klasach, więc pojedyncza
  pomyłka na rzadkiej karcie mocno go zmienia.
- Najlepsza była ostatnia, setna epoka. W ostatnich 10 epokach mAP50-95 rosło już tylko z 88,1 do 88,4%, więc
  dłuższy trening mógłby dać niewielką poprawę. Detektor produkcyjny miał ten sam limit.
- Sceny zawierają karty zasłonięte do 75%, których czasem nie da się rozpoznać.
- Wejście 640: model widzi zmniejszone zdjęcie, a system dwuetapowy wycina kartę z pełnego.

## E6 — architektura jedno- i dwuetapowa

**Źródło:** `experiments/e06/` (`tables/wyniki.csv`, `pary.csv`, `threshold.json`, `time.json`, `decision.json`,
`same_threshold_source.json`). Odtworzenie: `scripts/compare_architectures.py`.

**Hipoteza:** system jednoetapowy będzie szybszy, ale mniej dokładny od dwuetapowego.

**Systemy:**
- dwuetapowy: obecny potok (YOLO z narożnikami, prostowanie, ResNet18, próg marginesu 0,91),
- jednoetapowy: YOLO z 52 klasami (F10-T4), próg pewności 0,69; z dwóch nazw tej samej karty zostaje pewniejsza.

**Próg jednoetapowego** miał pochodzić z publicznego `val`. Model ma tam tylko 2 niezgodności na 317 kart i obie są błędami
anotacji, więc progu nie dało się wyznaczyć. Przed użyciem zbiorów testowych zmieniono zbiór na `tune` i `tune_angle`
(132 karty), z tą samą regułą: najniższy próg, od którego co najmniej 99% przyjętych kart jest poprawnych.

**Reguła ustalona przed wynikami:** lepszy jest system o istotnie wyższej dokładności end-to-end na własnych zdjęciach
(test McNemara, p < 0,05); bez istotnej różnicy lepszy jest szybszy na CPU.

**Wyniki z progiem** (D: dwuetapowy, J: jednoetapowy; w kolumnach liczby kart):

| Zbiór | Karty | D end-to-end | J end-to-end | D błędne / odrzucone / pominięte | J błędne / odrzucone / pominięte | p |
|---|---|---|---|---|---|---|
| własne razem | 616 | 94,6% (92,6–96,2) | **98,7%** (97,5–99,3) | 0 / 31 / 2 | 4 / 4 / 0 | < 0,001 |
| własne, całe | 586 | 99,3% | 99,0% | 0 / 4 / 0 | 3 / 3 / 0 | 0,75 |
| własne, zasłonięte | 30 | 3,3% | 93,3% | 0 / 27 / 2 | 1 / 1 / 0 | < 0,001 |
| publiczny `test` | 315 | 98,1% | 98,7% | 0 / 5 / 1 | 0 / 4 / 0 | 0,69 |

Fałszywe detekcje na własnych zdjęciach: 2 i 5, żadna nie przeszła progu.

**Bez progu** (każda znaleziona karta przyjęta): własne razem 97,9 / 99,2% (p = 0,08), całe 99,7 / 99,5%, zasłonięte
63,3 / 93,3% (p = 0,01), publiczny `test` 99,4 / 99,7%.

**Kontrola wykonana po wynikach:** progi obu systemów dobrane tą samą regułą na tym samym zbiorze `tune` (D: 0,20, J: 0,69).
Własne razem: 97,4 / 98,7%, p = 0,12; błędnie przyjęte 5 i 4 karty. Istotność różnicy w tabeli głównej zależy więc od progu
0,91 dobranego na innym zbiorze. Wskazanie reguły się nie zmienia, bo wtedy rozstrzyga czas.

**Czas na zdjęcie** (mediana, 20 zdjęć × 5; drugi pomiar różnił się o mniej niż 10%):

| Urządzenie | Karty na zdjęciu | Dwuetapowy | Jednoetapowy |
|---|---|---|---|
| CPU | wszystkie | 121 ms | 28 ms |
| CPU | 2–5 | 77 ms | 28 ms |
| CPU | 8–9 | 128 ms | 28 ms |
| GPU | wszystkie | 46 ms | 11 ms |

**Czas treningu:** dwuetapowy 117 min (detektor 111, klasyfikator 5), jednoetapowy 98 min.

**Wnioski:**
- Hipoteza potwierdzona tylko w części o szybkości. Według reguły lepszy jest system jednoetapowy.
- Na kartach leżących osobno oba systemy są równie dokładne. Przewaga pochodzi z kart zasłoniętych (S11).
  Prawdopodobna przyczyna: YOLO uczyło się na scenach z zasłoniętymi kartami, a klasyfikator na wycinkach całych kart.
  Nie sprawdzono tego osobnym treningiem.
- System dwuetapowy z obecnym progiem nie podał żadnej błędnej karty jako pewnej, jednoetapowy podał cztery
  (trzy razy sąsiednia figura: walet jako król lub dama), z pewnością od 0,72 do 0,96.
- Czas systemu dwuetapowego rośnie z liczbą kart, jednoetapowego nie.

**Ograniczenia:**
- Jedno ziarno na system; test parami nie obejmuje rozrzutu między treningami.
- Karty z jednego zdjęcia nie są w pełni niezależne, a zasłoniętych jest tylko 30, na 12 zdjęciach z jednej sesji.
- Próg jednoetapowego dobrano na własnych zdjęciach, dwuetapowego na publicznych (stąd kontrola wyżej).
- Dane treningowe systemów się różnią: klasyfikator widział dodatkowo publiczne zdjęcia pojedynczych kart, ale nie karty
  zasłonięte. Wynik dotyczy całych systemów, a nie samej architektury.
- Część poprawek systemu dwuetapowego (F7-T12, F7-T13) powstała po analizie błędów na własnych zdjęciach.

**Decyzja:** system bez zmian. Wybór architektury produkcyjnej należy do F10-T10.

## E6b — wpływ danych treningowych klasyfikatora na wynik E6

**Źródło:** `experiments/e06b/` (`tables/wyniki.csv`, `pary.csv`, `thresholds.json`, `decision.json`), trening
`experiments/2026-12-31_e06b_resnet18-scenes_s42/`. Odtworzenie: `scripts/export_scene_crops.py`,
`scripts/train_classifier.py`, `scripts/compare_scene_training.py`.

**Pytanie:** w E6 system jednoetapowy wygrał dzięki kartom zasłoniętym. YOLO uczyło się na scenach z takimi kartami,
a klasyfikator tylko na całych. Czy różnica zniknie, gdy klasyfikator zobaczy te same karty?

**Trening:** ten sam ResNet18, ustawienia, augmentacja i ziarno (42). Do 5623 publicznych wycinków dodano 34 701 kart ze
scen `v5` i `v5_fans` (ponad połowa zasłonięta), wyprostowanych tą samą funkcją co w potoku, z narożnikami przesuniętymi
losowo (odchylenie 1,5% przekątnej). Do wyboru epoki: publiczny `val` i karty z `v5_val`. Czas 24 min, 50 epok.

**Test:** nowa sesja S17, 12 zdjęć, 40 kart zasłoniętych i 12 całych, zrobiona po E6. Pomysł na E6b powstał po obejrzeniu
wyników S11, więc S11 jest tu tylko wynikiem dodatkowym.

**Progi** wszystkich systemów z `tune` i `tune_angle`, tą samą regułą (99% poprawnych wśród przyjętych): obecny 0,20,
douczony 0 (przyjmuje każdą kartę, bo na `tune` nie zrobił błędu), jednoetapowy 0,69.

**Reguła ustalona przed wynikami:** zadecydowały dane, jeśli na zasłoniętych kartach douczony system jest istotnie lepszy od
obecnego (test McNemara, p < 0,05) i najwyżej 10 pp gorszy od jednoetapowego.

**Dokładność end-to-end z progiem** (w nawiasie błędne / odrzucone / pominięte):

| Zbiór | Karty | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|---|
| **S17, zasłonięte** | 40 | 52,5% (4 / 6 / 9) | **77,5%** (0 / 0 / 9) | 85,0% (2 / 3 / 1) |
| S11, zasłonięte | 30 | 53,3% (4 / 8 / 2) | 90,0% (1 / 0 / 2) | 93,3% (1 / 1 / 0) |
| własne, całe (bez S17) | 586 | 99,7% (1 / 1 / 0) | 100% (0 / 0 / 0) | 99,0% (3 / 3 / 0) |
| publiczny `test` | 315 | 99,0% (1 / 1 / 1) | 99,7% (0 / 0 / 1) | 98,7% (0 / 4 / 0) |

Wszystkie 12 całych kart z S17 rozpoznał każdy system. Na S17 (zasłonięte) douczony wobec obecnego: p = 0,002; wobec
jednoetapowego: p = 0,51. Sam klasyfikator na publicznym `test` (1189 wycinków): 94,4 → 96,7%.

**Bez progu** na S17 (zasłonięte): 55,0 / 77,5 / 92,5%; douczony wobec jednoetapowego p = 0,07.

**Wnioski:**
- Oba warunki reguły są spełnione: o wyniku E6 w dużej mierze zadecydowały dane, a nie liczba etapów.
- Douczony klasyfikator rozpoznał poprawnie wszystkie 31 zasłoniętych kart S17, które dostał. Cała pozostała strata to
  9 z 40 kart, których nie znalazł detektor z narożnikami. YOLO z 52 klasami nie znalazło jednej.
- Karty całe nie straciły (100% wobec 99,7%), więc douczony klasyfikator jest kandydatem do F10-T10.

**Ograniczenia:**
- Z progiem różnica do jednoetapowego wynosi 7,5 pp, ale bez progu 15 pp. Wniosek o zrównaniu systemów dotyczy pracy
  z progiem; sam detektor dwuetapowego pozostaje słabszy na mocno nachodzących kartach.
- 40 kart zasłoniętych i jedno ziarno: brak istotnej różnicy nie dowodzi równości.
- Próg 0 oznacza, że douczony system nie odrzuca niczego, także fałszywych detekcji (2 na własnych zdjęciach,
  4 na publicznym `test`). Przed użyciem w systemie próg trzeba dobrać tak, żeby je odsiewał.
- Wszystkie wachlarze S17 mają podobny kierunek i światło, zbliżone do S11.

**Decyzja:** system bez zmian do F10-T10.

## E9 — kalibracja i próg pewności

**Źródło:** `experiments/e09/` (`selection.json`, `crops.csv`, `scenarios.csv`, `tables/`). Odtworzenie:
`scripts/report_calibration.py select`, `verify`, `report`. Wcześniejsze pomiary obecnego klasyfikatora: F8-T1…F8-T8.

**Reguły bez zmian względem F8:** temperatura i próg z publicznego `val` (1214 obrazów); próg najniższy z 0,50–0,99, od którego
co najmniej 99% przyjętych jest poprawnych; margines zamiast maksimum tylko przy pokryciu większym o co najmniej 1 pp.
Progu poniżej 0,50 nie dopuszczono, bo `val` nie zawiera rewersów ani przedmiotów.

### Wybór na `val`

| | Obecny | Douczony (E6b) | Obecny przepis, 3 ziarna z E1 |
|---|---|---|---|
| dokładność bez progu | 94,3% | 96,5% | 94,0–94,6% |
| temperatura | 0,6232 | 0,6798 | 0,619–0,638 |
| średnia pewność przed kalibracją | 79,4% | 85,8% | 79,1–79,8% |
| ECE przed → po | 0,150 → 0,015 | 0,108 → 0,010 | 0,142–0,150 → 0,009–0,016 |
| NLL przed → po | 0,402 → 0,263 | 0,260 → 0,165 | 0,398–0,404 → 0,261–0,273 |
| wybrana miara | margines | maksimum | maksimum (każde ziarno) |
| próg | **0,91** | **0,91** | 0,92–0,96 |
| pokrycie | 84,2% | 93,3% | 80,5–85,9% |
| dokładność przyjętych (95% CI) | 99,0% (98,2–99,5%) | 99,0% (98,3–99,5%) | 99,0–99,2% |
| błędy przyjęte | 10 | 11 | 8–10 |

Dla douczonego margines daje próg 0,85 i pokrycie 94,0%, czyli tylko o 0,7 pp więcej. Równość progów 0,91 jest przypadkowa:
dotyczą różnych miar.

### Sprawdzenie na wycinkach (dokładność bez progu / pokrycie / błędy przyjęte)

| Zbiór | n | Obecny | Douczony |
|---|---|---|---|
| publiczny `test` | 1189 | 94,4% / 82,3% / 9 | 96,7% / 92,4% / 9 |
| własne, całe | 534 | 100% / 99,8% / 0 | 100% / 100% / 0 |
| własne, pod kątem | 52 | 100% / 96,2% / 0 | 100% / 100% / 0 |
| S17, całe | 12 | 100% / 100% / 0 | 100% / 100% / 0 |
| S11, zasłonięte | 30 | 73,3% / 16,7% / 0 | 100% / 100% / 0 |
| S17, zasłonięte | 40 | 82,5% / 12,5% / 1 | 100% / 100% / 0 |

### Cały system z tymi progami (przeliczone rozpoznania z E6b)

| Zbiór | Karty | Obecny: poprawne (błędne / odrzucone / pominięte) | Douczony |
|---|---|---|---|
| S17, zasłonięte | 40 | 5,0% (0 / 29 / 9) | 77,5% (0 / 0 / 9) |
| S11, zasłonięte | 30 | 3,3% (0 / 27 / 2) | 90,0% (0 / 1 / 2) |
| własne bez S17 | 616 | 94,6% (0 / 31 / 2) | 99,5% (0 / 1 / 2) |
| publiczny `test` | 315 | 98,1% (0 / 5 / 1) | 99,0% (0 / 2 / 1) |

Wszystkie 6 fałszywych detekcji (2 na własnych zdjęciach, 4 na publicznych) oba systemy odrzuciły. Wszystkie 12 całych kart z S17
oba rozpoznały.

### Rewersy, jokery i przedmioty (16 zdjęć z F8-T8)

| | Obecny | Douczony |
|---|---|---|
| karty: pewne i poprawne / pewne i błędne / niepewne (z 33) | 30 / 0 / 3 | 31 / 0 / 2 |
| inne przedmioty uznane za pewne (z 17) | 0 | 0 |

Najwyższa pewność czegoś innego niż karta z talii 52 to u douczonego 0,78 (joker). Przy progu 0,50 trzy z 17 takich detekcji
przeszłyby jako pewne.

### Ocena hipotezy

- **Przesadna pewność: nie.** Każdy z pięciu modeli zaniża pewność (T < 1), prawdopodobnie przez label smoothing w treningu
  (niesprawdzone osobno).
- **Kalibracja pomaga: tak.** ECE maleje ok. 10 razy, a rozpoznania się nie zmieniają.
- **99% przy pokryciu powyżej 90%:** obecny nie (84,2%), douczony tak (`val` 93,3%, `test` 92,4%).
- **Miara niepewności prawie nie ma znaczenia:** różnice pokrycia do 1,4 pp, a wybór zmienia się między ziarnami.

### Ograniczenia

- Dolna granica przedziału ufności jest poniżej 99%, więc cel jest spełniony tylko dla oszacowania punktowego.
- Próg zależy od ziarna (0,92–0,96 dla tej samej miary), dlatego należy do konkretnych wag, a nie do architektury.
- Douczony klasyfikator ma jedno ziarno. Zbiory testowe były już używane wcześniej.
- W `val` są tylko całe karty. Innych przedmiotów jest 17, więc zerowa liczba pomyłek nie wyklucza ich w użyciu.

**Decyzja:** system bez zmian do F10-T10. Kandydat: douczony klasyfikator, T = 0,6798, maksimum softmax ≥ 0,91.
Próg 0 z E6b służył tylko porównaniu systemów i nie jest propozycją do użycia.

## E10 — odporność na światło, kąt i zasłonięcia

**Źródło:** `experiments/e10/` (`tables/zdjecia.csv`, `poziomy.csv`, `granice.csv`, `poprawianie.csv`, `symulacja_kata.csv`; `time.json`).
Odtworzenie: `scripts/generate_synthetic.py --config configs/data/synthetic_e10.yaml --count 800 --name e10` i
`scripts/evaluate_robustness.py` (`check`, `stress`, `enhance`, `time`, `report`).

**Systemy i progi:** dwuetapowy obecny (margines ≥ 0,91), dwuetapowy douczony (maksimum ≥ 0,91), jednoetapowy (≥ 0,69).

**Reguły ustalone przed wynikami:** granica to pierwszy poziom, przy którym mniej niż 90% kart jest pewnych i poprawnych.
CLAHE lub balans bieli jest kandydatem tylko wtedy, gdy przesuwa granicę i nie psuje żadnej karty na oryginalnych zdjęciach.

### Prawdziwe zdjęcia (karty pewne i poprawne)

| Warunki | Karty | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|---|
| lampa / flesz / przyciemnione (S01, S02, S04) | po 52 | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 98,1 / 100% |
| tło jasne / wzorzyste (S05, S06) | po 52 | 100 / 100% | 100 / 100% | 100 / 100% |
| kąt 0–15° | 111 | 100% | 100% | 99,1% |
| kąt 15–30° | 275 | 100% | 100% | 100% |
| kąt 30–45° | 102 | 100% | 100% | 99,0% |
| kąt powyżej 45° | 110 | 96,4% | 100% | 96,4% |
| 1–2 / 5 / 8–10 kart osobno | 9 / 15 / 550 | 100 / 100 / 99,3% | 100 / 100 / 100% | 100 / 100 / 98,9% |
| zasłonięte S11 / S17 | 30 / 40 | 3,3 / 5,0% | 90,0 / 77,5% | 93,3 / 85,0% |

Kąt pochodzi z ręcznych narożników i dotyczy pojedynczej karty. Żaden system nie pominął karty leżącej osobno.
Na S11 i S17 recall detekcji wynosi 93,3 i 77,5% (dwuetapowy) oraz 100 i 97,5% (jednoetapowy).
Porównanie z korekcją perspektywy i bez niej jest w E5.

Prawdziwe zdjęcia nie wyznaczają granicy dla światła ani kąta, dlatego dalej zdjęcia S01 pogarszano obliczeniowo.

### Granica: światło (S01, 52 karty na poziom, rozdzielczość zmniejszona o połowę)

| Światło słabsze | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|
| 4–32 razy | 100% | 100% | 98,1–100% |
| 64 razy | 96,2% | 100% | 76,9% |

Dominanta ciepła i zimna, stosunek czerwonego do niebieskiego do 8 razy: dwuetapowe 100%, jednoetapowy co najmniej 98,1%.
Granicy nie osiągnięto w żadnym systemie.

### Granica: kąt (S01, dwa kierunki pochylenia, 104 karty na poziom)

| Pochylenie | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|
| 50° | 96,2% | 98,1% | 97,1% |
| 60° | 96,2% | 98,1% | **80,8%** |
| 70° | 91,3% | 99,0% | 46,2% |
| 75° | **51,9%** | **54,8%** | 20,2% |
| 80° | 12,5% | 19,2% | 2,9% |

Od 75° dwuetapowe przestają działać głównie przez detektor, który nie znajduje 41 ze 104 kart. Jednoetapowy karty znajduje,
ale nie jest ich pewny; błędne przyjmuje od 60° (4 na 104).

**Sprawdzenie symulacji** (warunek: różnica najwyżej 5 pp): symulowane 25, 35 i 45° wobec prawdziwych S07, S08 i S09 różnią się
o najwyżej 2,9 pp, a mediany pewności o najwyżej 0,01. Wyniki są tam bliskie 100%, więc potwierdza to metodę tylko do ok. 45°.

### Granica: zasłonięcie (800 scen z generatora, 2360 kart)

| Widoczna część | Karty | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|---|
| 90–100% | 814 | 98,3% | 99,9% | 99,4% |
| 80–90% | 50 | **54,0%** | **88,0%** | 98,0% |
| 70–80% | 62 | 59,7% | 100% | 98,4% |
| 60–70% | 71 | 33,8% | 100% | 100% |
| 50–60% | 154 | 11,0% | 97,4% | 97,4% |
| 40–50% | 263 | 9,5% | 89,0% | 94,3% |
| 30–40% | 311 | 0,6% | 42,4% | **88,1%** |
| 20–30% | 374 | 0,0% | 28,3% | 72,5% |
| 10–20% | 261 | 0,0% | 16,1% | 33,0% |

- Douczony formalnie przekracza granicę już przy 80–90%. To 6 kart z 50, wszystkie odrzucone, żadna przyjęta błędnie. Po obejrzeniu:
  w każdej w wycinku widać też indeks karty leżącej wyżej. Trwale spada poniżej 90% od 40–50%.
- Poniżej 50% ogranicza go detektor: przy 30–40% znajduje 45% kart, a znalezione są rozpoznawane w 97,9%.
- Jednoetapowy znajduje tam 98,4% kart, ale przyjmuje więcej błędnych: 10 z 311, przy 10–20% widocznej karty 19 z 261
  (douczony 0 i 1).

### CLAHE i balans bieli

| Na oryginalnych zdjęciach testowych (668 kart): stracone / zyskane | Obecny | Douczony | Jednoetapowy |
|---|---|---|---|
| CLAHE | 1 / 1 | 1 / 1 | 10 / 1 |
| balans bieli | 1 / 1 | 2 / 2 | 4 / 1 |

Żadna metoda nie przesuwa granicy i każda psuje pojedyncze karty, więc według reguły żadna nie jest kandydatem do F10-T10.

### Czas przetwarzania a liczba kart

Mediana na zdjęcie [ms], 21 zdjęć × 5 powtórzeń, RTX 3060 Ti, bez wczytywania pliku:

| Karty na zdjęciu | 1 | 2 | 5 | 9–10 | Przyrost na kartę |
|---|---|---|---|---|---|
| dwuetapowy, GPU | 21,7 | 27,2 | 45,4 | 53,0 | 3,8 |
| dwuetapowy, CPU | 48,1 | 60,4 | 94,0 | 130,5 | 10,3 |
| jednoetapowy, GPU | 10,5 | 10,6 | 10,2 | 10,3 | 0 |
| jednoetapowy, CPU | 28,4 | 28,2 | 28,5 | 27,8 | 0 |

Zmierzono system douczony; obecny ma tę samą budowę. Drugi pomiar zaraz po pierwszym dał mediany różne o najwyżej 13%.
Przyrost to nachylenie dopasowanej prostej. W tle było otwarte środowisko programistyczne, przy obciążeniu GPU 0–2%.

### Ocena hipotez

- **E10a, światło najbardziej psuje rozpoznanie koloru: nie.** Kolor nie ucierpiał przy żadnej dominancie. Jedyny wyraźny spadek
  (jednoetapowy, światło 64 razy słabsze) dotyczy figury: 87,8%, a koloru 98,0%.
- **E10b, dokładność maleje wraz z kątem: tak, ale dopiero powyżej 50–70°**, zależnie od systemu.
- **E10c, przy zasłonięciach spada recall, a klasyfikacja znalezionych kart pozostaje dobra:** tak dla douczonego,
  nie dla obecnego.
- **E10c, czas rośnie liniowo z liczbą kart:** w dwuetapowym rośnie, ale na GPU nierówno (od 5 do 9–10 kart wolniej niż od 2 do 5).
  W jednoetapowym nie zależy od liczby kart.

### Ograniczenia

- Pogarszanie obliczeniowe pomija nieostrość głębi, odblaski i pracę automatyki telefonu. W F8-T8 przy prawdziwych 60–75° obecny
  system był pewny i poprawny dla 9 z 12 kart.
- Sceny z generatora składają się z tych samych wycinków kart co dane treningowe, więc granice zasłonięcia są raczej optymistyczne.
- Jedna talia. Przy 52 kartach jedna karta to 1,9%, więc próg „powyżej 1% błędnych pewnych” przekracza już pojedyncza pomyłka.
- W przedziałach 60–90% widocznej części jest po 50–71 kart.
