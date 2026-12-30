# Rozpoznawanie kart do gry — system Computer Vision / AI

[![testy](https://github.com/bartoszbujan/Cards_Classification_Problem/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/bartoszbujan/Cards_Classification_Problem/actions/workflows/tests.yml)

Projekt inżynierski realizujący temat **„Zastosowanie narzędzi sztucznej inteligencji do
klasyfikacji kart do gry"** (Polsko-Japońska Akademia Technik Komputerowych).

> **Status: ukończone Fazy 1–9; następna — Faza 10.**
> Faza 1: środowisko, szkielet pakietu `cardvision`, moduł etykiet i narzędzia
> reprodukowalności. Faza 2: zbiory publiczne pobrane, zaudytowane i oczyszczone,
> podziały train / val / test rozłączne na poziomie kopii obrazów i serii zdjęć,
> z weryfikacją braku przecieku (sekcja 9, [DATASET.md](docs/DATASET.md)). Faza 3:
> wczytywanie obrazów, preprocessing, detektor konturowy, prostowanie perspektywy
> i kontrola jakości wycinków — karty da się wycinać bez modelu uczonego (sekcja 10).
> Faza 4: klasyfikator ResNet18, 94,3% na zbiorze walidacyjnym. Faza 5: detektor YOLO26n
> uczony także na scenach syntetycznych. Faza 6: pełny pipeline, komenda `predict.py`,
> wydania z wagami i danymi, automatyczne testy. Faza 7: własny zbiór testowy; karty leżące
> osobno: 534 z 534 rozpoznane, częściowo zasłonięte: 19 z 30, zdjęcia pod kątem: 50 z 52.
> Faza 8: skalibrowana pewność i próg; niepewna karta nie jest podawana jako rozpoznana
> ([EXPERIMENTS.md](docs/EXPERIMENTS.md)). Faza 9: eksperymenty klasyfikacji (E1–E4, E8)
> i analiza błędów; podział na figurę i kolor (96,7%) oraz większe wejście (96,1%) dają na
> zbiorze walidacyjnym więcej niż obecny model, wybór nastąpi w Fazie 10. GUI i pozostałe
> eksperymenty z sekcji 10 opisują stan docelowy.

---

## 1. O czym jest ten projekt

System wykrywa karty do gry leżące na płaskiej powierzchni na obrazie z pliku, wycina je,
prostuje perspektywicznie i klasyfikuje do jednej z 52 klas, podając **skalibrowaną miarę
pewności**. Rozpoznania niepewne są jawnie oznaczane jako odrzucone, a nie zgadywane.

Zadanie jest nietypowo trudne w jednym konkretnym miejscu: informacja odróżniająca dwie
karty (indeks narożny, np. `Q♠` kontra `Q♣`) zajmuje kilka procent powierzchni obrazu karty,
a pary takie jak `6`/`9` czy `♠`/`♣` różnią się drobnym szczegółem kształtu. To wyznacza
wymagania co do rozdzielczości wejścia, polityki augmentacji i korekcji perspektywy — i te
wymagania są w projekcie **mierzone, a nie zakładane**.

**Praca jest zbudowana wokół dwunastu eksperymentów porównawczych, a nie wokół jednego
wytrenowanego modelu.** Każda decyzja projektowa — architektura, rozdzielczość, augmentacja,
próg pewności — ma być poparta pomiarem na wspólnym zbiorze testowym.

Klasyczne CV nie jest w tym projekcie odrzucone, lecz **świadomie użyte jako punkt
odniesienia**: eksperyment E7 porównuje detektor konturowy z siecią neuronową na tym samym
zbiorze testowym, dzięki czemu sięgnięcie po narzędzia AI jest uzasadnione pomiarem, a nie
założeniem — zob. [PROJECT_PLAN.md, sekcja 1.3](docs/PROJECT_PLAN.md#13-dlaczego-to-jest-problem-ai-a-nie-tylko-cv).

### Co wyróżnia ten plan

1. **Audyt danych z wykrywaniem przecieku** przed pierwszym treningiem — chroni przed
   wynikami zawyżonymi przez duplikaty i przez klatki z tej samej sesji po obu stronach podziału.
2. **Próg pewności wyznaczony z krzywej ryzyko–pokrycie**, a nie przyjęty arbitralnie
   (typowe „0,5, bo tak").
3. **Pomiar domain gap (E11)** — zamienia główne ograniczenie strategii danych (trening na
   danych publicznych, użycie na własnych zdjęciach) w wynik naukowy.

### Czego projekt świadomie nie obejmuje

Rozpoznawania rewersów (mają być wykrywane i odrzucane jako nierozpoznawalne), kart
trzymanych w dłoni, jokerów i talii nietypowych, analizy strumienia wideo i pracy z kamerą
na żywo, śledzenia kart w czasie, logiki reguł gry, wdrożenia mobilnego.

---

## 2. Cele

**Inżynierskie (C1–C9):** wczytywanie obrazu z pliku lub katalogu, detekcja wszystkich kart
w kadrze, normalizacja geometryczna wycinków, klasyfikacja do 52 klas, skalibrowana pewność
z odrzucaniem, obsługa wielu kart i częściowych zasłonięć, zmierzony czas przetwarzania
jednego obrazu `[DO ZMIERZENIA]`, GUI z historią, **odmowa odpowiedzi zamiast zgadywania**.

**Badawcze (B1–B8):** porównanie co najmniej trzech architektur klasyfikatora, wpływ
dekompozycji problemu, wpływ korekcji perspektywy, porównanie architektury jedno-
i dwuetapowej, transfer learning kontra uczenie od zera, próg pewności wyznaczony z danych,
pomiar domain gap, analiza błędów na macierzy pomyłek.

**Metodologiczne (M1–M4):** odtwarzalność każdego przebiegu z zapisanej konfiguracji
i ziarna, zbiór testowy nietykany podczas strojenia, podział wykluczający przeciek
informacji, każda liczba w pracy pochodząca z zapisanego uruchomienia.

Pełne tabele celów: [PROJECT_PLAN.md, sekcja 2](docs/PROJECT_PLAN.md#2-cele-projektu).

---

## 3. Architektura

Pipeline **dwuetapowy**: detektor odpowiada wyłącznie na pytanie *gdzie jest karta*,
klasyfikator na pytanie *jaka to karta*.

```
obraz (plik / katalog)
   → preprocessing
   → detekcja kart (YOLO, 1 klasa | detektor konturowy)
   → wycięcie
   → korekcja perspektywy (opcjonalna)
   → klasyfikacja (52 klasy)
   → kalibracja pewności i decyzja accept / reject
   → agregacja wyników
   → GUI / CLI / JSON
```

Dlaczego dwuetapowo: detektor uczy się jednej klasy o bardzo wyrazistym kształcie, więc jest
tani w trenowaniu i odporny; klasyfikator dostaje wycinek o znormalizowanej geometrii, więc
pracuje w wyższej efektywnej rozdzielczości niż ta, którą karta zajmowała w oryginalnym
kadrze. Alternatywy — YOLO z 52 klasami oraz czysto klasyczny detektor konturowy — **nie są
odrzucone deklaratywnie, lecz pozostają w projekcie jako punkty odniesienia mierzone
w E6 i E7**.

Detektor, klasyfikator i korekcja perspektywy są wymienne z poziomu pliku konfiguracyjnego,
dzięki czemu przeprowadzenie eksperymentu porównawczego nie wymaga zmian w kodzie.

Uzasadnienie wyboru wraz z porównaniem odrzuconych alternatyw:
[PROJECT_PLAN.md, sekcja 3](docs/PROJECT_PLAN.md#3-analiza-i-wybór-architektury).

---

## 4. Strategia danych

Trzy źródła o **rozdzielnych rolach** — to najważniejsza decyzja metodologiczna projektu:

| Źródło | Udział | Rola | Uzasadnienie |
|---|---|---|---|
| Zbiory publiczne | ~80% | trening i walidacja | gotowe i liczne, pozwalają zacząć bez czekania na własne zdjęcia |
| Dane syntetyczne (kompozycja scen) | ~15% | **wyłącznie trening detektora** | dowolnie wiele scen wielokartowych z darmową i idealnie dokładną anotacją |
| Własne zdjęcia | ~5% | **wyłącznie zbiór testowy** | mierzą to, co naprawdę interesujące: skuteczność w warunkach docelowych |

Dane syntetyczne powstają przez złożenie: wycinek karty o znanej etykiecie + losowe tło +
losowa homografia + losowe oświetlenie + losowe przesłonięcie. Bounding box wynika
z przekształcenia narożników tą samą homografią, więc anotacja jest darmowa i dokładna.
Ceną jest brak realizmu (odblaski, szum sensora, cienie kontaktowe) oraz ryzyko, że model
nauczy się artefaktów generatora — dlatego dane syntetyczne **nigdy nie trafiają do zbioru
testowego**, a ich rzeczywista wartość jest przedmiotem osobnego eksperymentu (E12).

**Dwie zasady, bez których wyniki byłyby nieprawdziwe:**
- podział train/val/test jest rozłączny **na poziomie sesji zdjęciowej**, nie pojedynczego
  zdjęcia — zdjęcia z jednej sesji są do siebie bardzo podobne, a rozdzielenie ich
  między trening i test zawyża wynik,
- przed pierwszym treningiem wykonywany jest **audyt zbioru** (duplikaty perceptualne,
  rozkład klas, poprawność etykiet), którego raport trafia do `docs/DATASET.md`.

Szczegóły: [PROJECT_PLAN.md, sekcja 5](docs/PROJECT_PLAN.md#5-dataset).

---

## 5. Część eksperymentalna

Zasady wspólne: **jedna zmienna niezależna** na eksperyment, **wspólny zbiór testowy**
w obrębie eksperymentu, zapisane ziarno losowe, a tam gdzie spodziewane różnice są małe
(E1, E3, E4) — **trzy powtórzenia z różnymi ziarnami** i raportowanie średniej wraz
z odchyleniem standardowym. Bez tego nie da się odróżnić rzeczywistej przewagi od szumu.

### 5.1 Klasyfikator

**E1 — Porównanie architektur klasyfikatora.**
Trzy modele (własna SimpleCNN, ResNet18, MobileNetV3-Small) na identycznym zbiorze, podziale
i budżecie epok; 3 modele × 3 ziarna = 9 przebiegów. Mierzona jest nie tylko dokładność, lecz
także czas inferencji i liczba parametrów. Wynik jest podstawą wyboru modelu produkcyjnego —
wskazuje najlepszy stosunek jakości do kosztu, a nie po prostu najwyższą liczbę.

**E2 — Transfer learning kontra uczenie od zera.**
ResNet18 w trzech wariantach inicjalizacji: od zera, z zamrożonym backbone'em i z pełnym
fine-tuningiem. Eksperyment powtarzany dodatkowo na 25% zbioru treningowego, żeby zmierzyć,
jak przewaga transfer learningu zależy od ilości danych. Prezentacja obejmuje krzywe uczenia,
bo istotna jest nie tylko wartość końcowa, ale też szybkość zbieżności.

**E3 — Dekompozycja problemu: 52 klasy kontra figura + kolor.**
Porównanie trzech struktur wyjścia: jeden klasyfikator 52-klasowy, dwa niezależne modele
(13 figur + 4 kolory) oraz multi-head ze wspólnym backbone'em i dwiema głowami. Hipoteza
mówi, że wygra multi-head, ponieważ wykorzystuje strukturę problemu bez podwajania kosztu
inferencji. Przy okazji weryfikowane jest przewidywanie, że w wariancie z dwoma modelami
dokładność karty jest w przybliżeniu iloczynem dokładności składowych.

**E4 — Wpływ augmentacji danych.**
Pięć zestawów: brak, tylko geometryczne, tylko fotometryczne, pełny zestaw oraz — celowo —
pełny zestaw **z błędnie włączonym odbiciem lustrzanym**. Wyniki raportowane osobno na
zbiorze publicznym i własnym, bo augmentacja fotometryczna powinna pomagać przede wszystkim
tam, gdzie oświetlenie różni się od treningowego. Wariant z odbiciem jest w planie po to, by
empirycznie potwierdzić decyzję o jego wykluczeniu — lustrzana karta to obiekt, który
w rzeczywistości nie istnieje.

**E5 — Wpływ korekcji perspektywy.**
Ten sam model oceniany z prostowaniem wycinka i bez niego, z rozbiciem wyników według
przedziałów kąta obserwacji (0–15°, 15–30°, 30–45°, powyżej 45°). Oczekiwany jest przyrost
rosnący wraz z kątem. **Wynik negatywny jest tu w pełni akceptowalny** — pod warunkiem
podania kosztu czasowego, który dzięki rezygnacji z korekcji zostaje zaoszczędzony.

**E8 — Wpływ rozdzielczości wejściowej klasyfikatora.**
Sześć rozdzielczości od 64×46 do 320×229 przy niezmienionym protokole treningu. Hipoteza
zakłada istnienie progu, poniżej którego indeks narożny przestaje być czytelny i dokładność
gwałtownie spada, a powyżej którego przyrosty są niewielkie przy kwadratowo rosnącym koszcie
obliczeniowym. Wynik daje jawny kompromis jakość–szybkość i domyka analizę rozmiaru indeksu
z rozdziału wprowadzającego.

### 5.2 Architektura systemu

**E6 — Architektura jednoetapowa kontra dwuetapowa.**
YOLO z 52 klasami trenowany na tym samym zbiorze detekcyjnym i porównany z pełnym
pipeline'em dwuetapowym na tym samym zbiorze testowym, przy pomiarze dokładności end-to-end
i czasu przetwarzania obrazu. To **najważniejszy eksperyment z punktu widzenia rozdziału o projekcie systemu**:
uzasadnia kluczową decyzję architektoniczną pomiarem, a nie deklaracją.

**E7 — Detektor klasyczny kontra uczony.**
Detektor konturowy (OpenCV) kontra YOLO, z wynikami rozbitymi według warunków akwizycji.
Hipoteza: metoda klasyczna dorówna sieci na jednolitym tle przy dobrym świetle, ale wyraźnie
ustąpi na tle wzorzystym i przy kartach nachodzących. Jest to bezpośrednia, empiryczna
odpowiedź na pytanie, czy uczenie maszynowe jest w tym zadaniu w ogóle potrzebne.

### 5.3 Niezawodność i odporność

**E9 — Kalibracja i wyznaczenie progu pewności.**
Pomiar błędu kalibracji (ECE) surowego softmaksu, zastosowanie temperature scalingu
i wyznaczenie progu akceptacji z krzywej ryzyko–pokrycie. Porównywane są dwie miary pewności:
maksimum softmaksu oraz margines między dwoma najlepszymi klasami. Wynikiem jest **konkretna,
uzasadniona wartość progu** używana w wersji produkcyjnej — np. najniższy próg dający
dokładność warunkową ≥ 99% przy pokryciu powyżej 90%.

**E10 — Odporność systemu (rodzina trzech eksperymentów).**
Wszystkie oceniane na własnym zbiorze testowym, z grupowaniem wyników według metadanych
sesji. *E10a — oświetlenie*: lampa z cieniem, flesz, przyciemnione; hipoteza mówi, że
spadnie przede wszystkim dokładność **koloru**, a nie figury, bo rozróżnienie
czerwony–czarny zależy od barwy światła (sprawdzane jest też, czy CLAHE i korekta balansu
bieli to niwelują). *E10b — kąt obserwacji*: wyznaczenie granicy stosowalności systemu.
*E10c — liczba kart i przesłonięcia*: układy 1/2/5/10 kart oraz karty nachodzące, z pomiarem
recallu detekcji i czasu przetwarzania obrazu.

### 5.4 Dane

**E11 — Domain gap: dane publiczne kontra własne.**
Model uczony wyłącznie na danych publicznych oceniany jest równolegle na publicznym i własnym
zbiorze testowym; różnica między tymi wynikami **jest** miarą domain gap. Drugi wariant
sprawdza, czy dostrojenie na niewielkiej próbce własnych zdjęć (rozłącznej z testem na
poziomie sesji) tę różnicę likwiduje. Eksperyment zamienia główne ograniczenie przyjętej
strategii danych w wynik ilościowy.

**E12 — Dane syntetyczne kontra rzeczywiste.**
Trzy treningi detektora o **zrównanej liczbie obrazów**: na danych tylko rzeczywistych, tylko
syntetycznych i mieszanych — wszystkie oceniane na rzeczywistym zbiorze testowym. Hipoteza:
mieszanka poprawi recall na scenach wielokartowych, a wariant czysto syntetyczny wyraźnie
odstanie, bo model nauczy się artefaktów generatora zamiast cech kart. Wynikiem jest
praktyczna odpowiedź na pytanie, czy napisanie generatora opłaca się bardziej niż ręczne
fotografowanie układów.

### 5.5 Priorytety

| Priorytet | Eksperymenty | Uzasadnienie |
|---|---|---|
| Krytyczne | E1, E3, E4, E9 | podstawa rozdziału eksperymentalnego |
| Bardzo ważne | E2, E5, E11 | uzasadniają kluczowe decyzje projektowe |
| Ważne | E6, E7, E8 | uzasadniają architekturę i wybór technologii |
| Uzupełniające | E10a–c, E12 | rozdział o odporności i ograniczeniach; wymagają własnego zbioru |

Minimalny zestaw dający wartościową pracę: **E1–E5 oraz E9** — sześć eksperymentów
wykonalnych wyłącznie na danych publicznych.

Pełne karty eksperymentów (hipoteza, zmienne, wykonanie, sposób prezentacji):
[PROJECT_PLAN.md, sekcja 11](docs/PROJECT_PLAN.md#11-eksperymenty).

---

## 6. Stos technologiczny

| Obszar | Wybór |
|---|---|
| Język | Python 3.12 |
| Uczenie głębokie | PyTorch |
| Detekcja | Ultralytics YOLO (wariant `n`) — licencja AGPL-3.0 |
| Klasyczne CV | OpenCV |
| Augmentacja | Albumentations |
| Metryki | scikit-learn |
| Wykresy | Matplotlib |
| GUI | PySide6 (Qt, LGPL) |
| Testy | pytest |

Świadomie odrzucone jako nieuzasadniona złożoność w projekcie tej skali: PyTorch Lightning,
Weights & Biases, Hydra, DVC, Docker. Każdy wybór i każde odrzucenie jest uzasadnione
porównaniem z alternatywami w [PROJECT_PLAN.md, sekcja 4](docs/PROJECT_PLAN.md#4-technologie).

---

## 7. Struktura repozytorium

```
├── README.md            ten plik
├── configs/             wszystkie parametry systemu (YAML)
├── data/                dane — poza gitem, oprócz splits/ i metadata/
├── docs/                dokumentacja i tekst pracy inżynierskiej
├── examples/            przykładowe zdjęcia do szybkiego sprawdzenia systemu
├── experiments/         wyniki przebiegów: config + metryki + wykresy
├── models/              wagi modeli (poza gitem)
├── scripts/             punkty wejścia CLI
├── src/cardvision/      kod źródłowy (pakiet instalowalny)
└── tests/               testy jednostkowe i integracyjne
```

Pełny opis wraz z uzasadnieniem:
[PROJECT_PLAN.md, sekcja 13](docs/PROJECT_PLAN.md#13-struktura-repozytorium).

---

## 8. Plan realizacji

14 faz realizowanych (Faza 12 wyłączona z zakresu), zadania rozbite na porcje 1–4 h.
**Kamień milowy w Fazie 6** — po jej zakończeniu istnieje działający system end-to-end,
a wszystko dalsze (eksperymenty, kalibracja, GUI, ewaluacja) jest jego ulepszaniem, a nie
warunkiem, żeby cokolwiek w ogóle zadziałało.

| Fazy | Zawartość |
|---|---|
| 1–2 | środowisko, pozyskanie i **audyt danych**, podziały |
| 3–5 | geometria i korekcja perspektywy, klasyfikator, detektor i generator scen |
| 6 | **integracja pipeline'u end-to-end — kamień milowy** |
| 7–9 | własny zbiór testowy, kalibracja i próg pewności, eksperymenty E1–E9 |
| 10–11 | eksperymenty E10–E12, GUI (tryb obrazu) |
| 12 | ~~tryb kamery i czas rzeczywisty~~ — wyłączone z zakresu |
| 13–15 | ewaluacja końcowa, analiza błędów, redakcja pracy |

Harmonogram zadaniowy: [PROJECT_PLAN.md, sekcje 14–20](docs/PROJECT_PLAN.md).

---

## 9. Dane

Zbiory danych nie są przechowywane w repozytorium (rozmiar i licencje). Repozytorium
zawiera natomiast wszystko, co pozwala odtworzyć je dokładnie w tej samej postaci:
opis pochodzenia z sumami kontrolnymi (`data/metadata/sources.md`), skrypt pobierający
(`scripts/download_data.py`), listę wykluczonych plików (`data/metadata/exclusions.csv`)
oraz listy plików podziałów train/val/test (`data/splits/`). Do uruchomienia demonstracji systemu dane nie są potrzebne;
wymaga ich wyłącznie odtworzenie treningu i wyników eksperymentów.

### Użyte zbiory

| Zbiór | Rola | Źródło | Licencja | Wersja |
|---|---|---|---|---|
| Cards Image Dataset-Classification (Gerry) | klasyfikacja | [Kaggle](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) | CC0: Public Domain | stan z 2022-11-17 |
| poker cards (roboflow-jvuqo) | detekcja | [Roboflow Universe](https://universe.roboflow.com/roboflow-jvuqo/poker-cards-fmjio) | CC BY 4.0 | wersja 3, eksport YOLOv8 |

Uzasadnienie wyboru i odrzuceni kandydaci: [DATASET.md](docs/DATASET.md).

### Pobranie

**1. Zbiór klasyfikacyjny (Kaggle)** — pobierany automatycznie przez API Kaggle, co wymaga
darmowego konta:

1. Na kaggle.com: *Settings → API → Create New Token*.
2. Zapisać token w pliku `%USERPROFILE%\.kaggle\access_token` (token w nowym formacie)
   albo pobrany plik `kaggle.json` w `%USERPROFILE%\.kaggle\kaggle.json` (format starszy).
3. Uruchomić:

```bash
python scripts/download_data.py classification
```

Zbiór klasyfikacyjny jest dostępny tylko na Kaggle: część obrazów ma znaki wodne banków zdjęć,
więc mimo licencji CC0 repozytorium nie udostępnia jego kopii.

**2. Zbiór detekcyjny (Roboflow)** — najprościej z wydania repozytorium, bez konta (ok. 20 MB):

```bash
python scripts/download_data.py detection --source release
```

Skrypt sprawdza SHA-256 przed rozpakowaniem; inna suma kończy się błędem. Pobranie ze źródła
oryginalnego wymaga zalogowania, dlatego archiwum pobiera się wtedy ręcznie:

1. Otworzyć stronę zbioru, zalogować się, wybrać **wersję 3**.
2. *Download Dataset* → format **YOLOv8** → *Download zip to computer*.
3. Wskazać pobrane archiwum skryptowi:

```bash
python scripts/download_data.py detection --archive "poker cards.v3i.yolov8.zip"
```

Skrypt kopiuje archiwum do `data/raw/archives/`, rozpakowuje je do `data/raw/<zbiór>/`,
liczy SHA-256 i liczbę plików, ostrzega, gdy archiwum różni się od użytego w pracy, oraz zapisuje
wpis w `data/metadata/sources.md`. Istniejących
danych nie nadpisuje bez opcji `--force`.

### Weryfikacja

Suma SHA-256 wypisana przez skrypt musi być identyczna z zapisaną poniżej i w
`data/metadata/sources.md` — oznacza to bit w bit te same dane, na których powstały wyniki
w pracy. Inna suma oznacza, że autor zbioru zmienił jego zawartość; wyników nie należy
wtedy uznawać za porównywalne.

| Archiwum | SHA-256 |
|---|---|
| `cards-image-datasetclassification.zip` | `f824641f1cedc5fa9996342cd09b0314de26a5f3fd34fc1e9103197bbd50ac63` |
| `poker cards.v3i.yolov8.zip` | `c3a210f45945d459fd5db17196628bd48e19f7eda3149599f63fc985d0d7b5f7` |

Opcja `--archive` działa dla obu zbiorów, więc można też użyć kopii archiwum z innego nośnika.

### Audyt, podziały i ich weryfikacja

Pliki podziałów są w repozytorium, więc do treningu wystarczy pobranie danych. Poniższe
komendy pozwalają odtworzyć podziały i sprawdzić ich rozłączność:

```bash
python scripts/audit_dataset.py classification --clean   # raport w data/interim/audit/
python scripts/build_splits.py classification            # data/splits/classification_v1.json
python scripts/build_splits.py detection                 # data/splits/detection_v1.json
python scripts/build_train_subset.py --fraction 0.25     # data/splits/classification_v1_train25.json
python scripts/verify_splits.py classification           # kod wyjścia 1 = przeciek
python scripts/verify_splits.py detection
```

| Zbiór | train | val | test | Jednostka podziału |
|---|---|---|---|---|
| klasyfikacyjny (po wykluczeniach) | 5623 | 1214 | 1189 | grupa kopii jednego obrazu |
| detekcyjny | 302 | 65 | 75 | seria zdjęć |

Metoda, wyniki audytu i decyzje: [DATASET.md](docs/DATASET.md).

---

## 10. Uruchomienie

> Instalacja, pobranie wag i danych, rozpoznawanie kart na zdjęciach i testy działają już
> teraz; GUI i eksperymenty powstaną w kolejnych fazach.

```bash
# instalacja
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# weryfikacja środowiska
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# pobranie danych (sekcja 9)
python scripts/download_data.py classification

# wycinanie kart bez modelu uczonego: detektor konturowy + prostowanie perspektywy;
# wycinki, obrazy z konturami i summary.csv w data/interim/preview/
python scripts/preview_cards.py data/own/decks --recursive

# pobranie wag modeli z wydania repozytorium
python scripts/download_models.py

# rozpoznanie kart na przykładowych zdjęciach
python scripts/predict.py --input examples

# rozpoznanie kart na zdjęciu
python scripts/predict.py --input obraz.jpg --config configs/pipeline/default.yaml

# aplikacja GUI
python scripts/run_app.py

# uruchomienie eksperymentu
python scripts/run_experiment.py --config configs/experiments/e01_architectures.yaml

# testy
pytest
```

Po każdym wypchnięciu zmian GitHub Actions instaluje projekt na czystej maszynie z Linuksem,
bez GPU, uruchamia testy i rozpoznaje karty na zdjęciach z `examples/`.

---

## 11. Dokumentacja

| Plik | Zawartość |
|---|---|
| [PROJECT_PLAN.md](docs/PROJECT_PLAN.md) | pełny plan projektu: architektura, dane, eksperymenty, 15 faz z zadaniami |
| [TASKS.md](docs/TASKS.md) | rozpiska zadań wszystkich faz: cel, kroki, kryterium ukończenia |
| [THESIS_GUIDELINES.md](docs/THESIS_GUIDELINES.md) | wymogi uczelni dotyczące formy i formatowania pracy |
| [DATASET.md](docs/DATASET.md) | opis talii, wybór zbiorów publicznych, audyt i czyszczenie danych, podziały train / val / test i dowód ich rozłączności |
| `docs/EXPERIMENTS.md` | rejestr przeprowadzonych eksperymentów i wniosków — powstaje wraz z eksperymentami |
| `docs/Zastosowanie narzędzi...docx` | tekst pracy inżynierskiej |

---

## 12. Zasady projektu

1. **Żadnych wymyślonych wyników.** Każda liczba w pracy ma pokrycie w zapisanym katalogu
   eksperymentu. Wartości nieznane są oznaczane jako `[DO ZMIERZENIA]`.
2. **Zbiór testowy używany raz**, na końcu — nigdy do strojenia parametrów.
3. **Podziały danych rozłączne na poziomie sesji zdjęciowej**, nie pojedynczego zdjęcia —
   inaczej wyniki są zawyżone przez przeciek informacji.
4. **Zero magicznych liczb w kodzie** — wszystkie parametry pochodzą z plików konfiguracyjnych.
5. **Wyniki negatywne są pełnoprawnymi wynikami** i trafiają do pracy tak samo jak pozytywne.

---

## Licencja

Kod i wagi modeli: AGPL-3.0 (plik `LICENSE`). Licencja wynika z użycia Ultralytics YOLO, którego
warunki obejmują także wytrenowane modele. Zbiory danych mają własne licencje (sekcja 9).

## Autor

Bartosz Bujanowicz — praca inżynierska, PJATK.
