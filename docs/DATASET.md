# DATASET.md — dane projektu

Opis danych używanych w projekcie: talie własne (`F1-T6`), wybór zbiorów publicznych
(`F2-T1`), ich audyt i ręczny przegląd (`F2-T4`, `F2-T5`), czyszczenie (`F2-T6`), podziały
train / val / test (`F2-T7`) oraz dowód ich rozłączności (`F2-T8`). Ostatnia sekcja opisuje
odtworzenie zbioru od zera.

---

## Talie

Weryfikacja wykonana 2026-12-13 na podstawie zdjęć referencyjnych
(`data/own/decks/talia_1/`, `data/own/decks/talia_2/`; poza repozytorium) i oględzin talii.

### Zestawienie

| Cecha | Talia 1 | Talia 2 |
|---|---|---|
| Nazwa | Piatnik „Wheels" Bridge Cards, nr 1392 | Bicycle Standard (Rider Back), 808 |
| Producent | Piatnik, Wiedeń (Austria) | The United States Playing Card Company (USA) |
| Rozmiar | bridge — wg opakowania; nominalnie ok. 57×89 mm, proporcja ok. 1 : 1,56 | poker („Standard Size" na opakowaniu) — nominalnie 63×88 mm, proporcja ok. 1 : 1,40 |
| Indeksy narożne | **we wszystkich czterech rogach**; cyfry wąskie, bezszeryfowe, litery A/K szeryfowe | **w dwóch rogach** (lewy górny, prawy dolny); krój standardowy dla talii pokerowych |
| Kolory indeksów | dwa (czerwony, czarny) | dwa (czerwony, czarny) |
| Figury | dwugłowe, własny wzór producenta, w ramce | dwugłowe, wzór standardowy USPCC, w ramce |
| As pik | duży znak z logo producenta i napisami | duży ozdobny znak z napisem „Bicycle 808" i danymi producenta |
| Powierzchnia | papierowa, drobna faktura widoczna w świetle bocznym | papierowa, tłoczona faktura (powłoka producenta) widoczna w świetle bocznym |
| Rewers | wzór „Wheels" (motyw kół) — wg opakowania | wzór „Rider Back" (motyw kół) |
| Kompletność | 52 karty + 2 jokery | 52 karty + 2 jokery |
| Stan | nowa, karty proste, bez zagięć | nowa, karty proste, bez zagięć |

Wymiary pochodzą z oznaczeń na opakowaniach i wartości nominalnych dla danego formatu.
Dla talii 1 przyjęto nominalne wymiary formatu bridge; talia służy wyłącznie do testów,
więc dokładny pomiar nie wpływa na żadną decyzję projektową.

### Ocena według listy kontrolnej (sekcja 5.7)

| Cecha | Talia 1 (Piatnik) | Talia 2 (Bicycle) |
|---|---|---|
| Rozmiar poker 63×88 mm | **nie** — bridge, węższa | tak |
| Krój anglo-amerykański, indeksy standardowe | częściowo — indeksy w czterech rogach, inny krój cyfr | tak |
| Dwa kolory indeksów | tak | tak |
| Symetria obrotu o 180° | jak w talii 2 — zob. niżej | figury i indeksy tak; nie wszystkie karty w całości — zob. niżej |
| Standardowa powłoka papierowa | tak | tak |

### Symetria obrotu o 180°

Sprawdzono na zdjęciach szóstek, dziewiątek, dziesiątek, asów i królów obu talii.

- **Symetryczne:** figury (dwugłowe), indeksy narożne (w obu taliach rozmieszczone
  symetrycznie względem środka karty), karty o parzystej liczbie oczek (np. 6, 10).
- **Niesymetryczne:**
  - karty o nieparzystej liczbie oczek, łącznie z asami — środkowe oczko (np. w 9 lub
    pojedynczy znak asa) jest skierowane w jedną stronę, więc po obrocie wskazuje
    w przeciwną; dotyczy to kier, pik i trefl (znak karo jest symetryczny sam w sobie),
  - asy pik w obu taliach (logo i napisy producenta) oraz as kier w talii 1 (logo i napis).

**Wniosek dla augmentacji (sekcja 6.2):** obrót o 180° pozostaje dozwolony, ale z innego
powodu niż zakładał plan. Plan uzasadniał go pełną symetrią kart, a ta nie zachodzi dla
wszystkich kart. Właściwe uzasadnienie: karta leżąca na stole może być ułożona w obu
orientacjach, a korekcja perspektywy ustawia ją pionowo, lecz nie rozróżnia góry od dołu.
Obraz obrócony o 180° jest więc dokładnie tym, co system zobaczy dla odwróconej karty —
augmentacja odwzorowuje rzeczywistą zmienność, a nie zakłada symetrii.

### Rola talii w projekcie

- **Talia główna: talia 2 (Bicycle).** Spełnia całą listę kontrolną: format poker,
  standardowe indeksy, dwa kolory. Ten typ talii dominuje w danych publicznych, więc
  pomiar domain gap (E11) nie jest zawyżany przez sam krój talii.
- **Talia druga: talia 1 (Piatnik)** — wyłącznie w zbiorze testowym. Różni się proporcjami,
  rozmieszczeniem i krojem indeksów oraz wzorem figur, dlatego nadaje się do pomiaru
  generalizacji międzytaliowej — **rozszerzenie X3 jest wykonalne**.

### Konsekwencje dla dalszych faz

1. **Normalizacja geometryczna (F3).** Proporcje kart różnią się (ok. 1 : 1,40 wobec
   1 : 1,56). Prostowanie do jednego rozmiaru kanonicznego zniekształci jedną z talii;
   trzeba zdecydować, czy proporcja wycinka jest stała, czy wynika z wykrytego prostokąta.
2. **Rozpoznawanie 6 i 9.** Oba indeksy różnią się wyłącznie orientacją znaku, a w talii 1
   każdy indeks występuje także w odwróconym położeniu (cztery rogi). Klasyfikator musi
   korzystać z położenia indeksu względem symbolu koloru lub z liczby oczek — para 6/9
   jest kandydatem do analizy w macierzy pomyłek (sekcja 10.4).
3. **Jokery** w obu taliach są poza zakresem klasyfikacji. Mogą posłużyć jako przykłady
   kart, które system powinien odrzucić (E9).
4. **Rewersy** obu talii mają motyw kół — przydatne do scenariusza P7 (rewers wykryty
   i odrzucony).
5. **Odblaski.** Zdjęcia referencyjne wykonano w świetle dziennym; silnych odblasków nie
   zaobserwowano. Odporność na odblaski lampy zostanie sprawdzona na zdjęciach z F7
   i odnotowana w `sessions.csv`.

---

## Zbiory publiczne — wybór (`F2-T1`)

Przegląd wykonany 2026-12-13 na Kaggle i Roboflow Universe według kryteriów z sekcji 5.2
planu (licencja → brak augmentacji → standardowa talia → rozdzielczość → zrównoważenie).
Dane o zbiorach z Kaggle odczytano z metadanych zbioru (API Kaggle), dane o zbiorach
z Roboflow — ze stron projektów i podglądu obrazów. Liczby podane przez autorów zostaną
sprawdzone po pobraniu (`F2-T2`, `F2-T3`).

### Kandydaci

| Zbiór | Źródło | Licencja | Obrazy | Klasy | Charakter danych i anotacji |
|---|---|---|---|---|---|
| Cards Image Dataset-Classification (autor: Gerry) | Kaggle, `gpiosenka/cards-image-datasetclassification` | CC0: Public Domain | 7624 / 265 / 265 (train / val / test) | 53 (52 karty + joker) | wycinki pojedynczych kart, 224×224×3, JPG; karta zajmuje ponad 50% kadru; pochodzenie zdjęć i ewentualna augmentacja nieopisane |
| Playing Cards Object Detection Dataset (autor: andy8744) | Kaggle, `andy8744/playing-cards-object-detection-dataset` | CC0: Public Domain | wg opisu podział 70/20/10, liczba do sprawdzenia | 52 | syntetyczny: karty z nagrań wideo wklejone na tekstury DTD; 416×416; format YOLOv5; generator oparty na projekcie `geaxgx/playing-card-detection` |
| Playing Cards (Augmented Startups) | Roboflow Universe, `augmented-startups/playing-cards-ow27d` | do sprawdzenia | 10 100 | 52 | ramki **tylko na indeksach narożnych** |
| Play_cards_standard | Roboflow Universe, `roboflow-support-wwf5e/play_cards_standard-ipfvd` | Public Domain | 10 100 | 52 | ramki **tylko na indeksach narożnych**; karty wklejone na sztuczne tło |
| poker cards | Roboflow Universe, `roboflow-jvuqo/poker-cards-fmjio` | CC BY 4.0 | 442 | 52 | prawdziwe zdjęcia na rzeczywistym tle, karty pod różnym kątem, po kilka kart na zdjęciu; ramki **wokół całych kart** |

### Decyzja

- **Zbiór klasyfikacyjny: Cards Image Dataset-Classification.** Licencja CC0 (deklaracja autora;
  część obrazów ma znaki wodne banków zdjęć, więc ich pochodzenie jest niepewne i repozytorium
  nie udostępnia kopii zbioru), gotowe
  wycinki pojedynczych kart, rozdzielczość wystarczająca do odczytu indeksu. Klasa joker
  zostanie usunięta (`F2-T6`). Brak opisu pochodzenia zdjęć oznacza, że kontrola
  duplikatów i augmentowanych kopii między gotowymi podziałami (`F2-T4`) jest tu
  szczególnie ważna. **Zapas:** wycinki kart ze zbioru detekcyjnego z ramkami wokół
  całych kart.
- **Zbiór detekcyjny: poker cards (Roboflow).** Jedyny z przejrzanych kandydatów, w którym
  ramka obejmuje całą kartę — tylko taka anotacja pasuje do potoku „detekcja karty →
  wycinek → korekcja perspektywy". Zdjęcia rzeczywiste, z kilkoma kartami w kadrze
  i perspektywą, są bliższe docelowemu zastosowaniu niż sceny syntetyczne. Licencja
  CC BY 4.0 wymaga podania autora i źródła w pracy. Wada: mała liczebność (442 obrazy)
  — uzupełnieniem mają być sceny syntetyczne z sekcji 5.4 planu. Pobrano wersję 3
  (eksport YOLOv8): bez augmentacji; preprocessing autora to Auto-Orient oraz
  **Resize: Stretch to 640×640**. Rozciąganie zmienia proporcje zdjęć, a więc i kart
  na zdjęciach — ma to znaczenie przy wycinaniu kart z tego zbioru i korekcji
  perspektywy (F3), mniejsze dla samego detektora. Wstępne zliczenie po pobraniu:
  1952 ramki (1563 / 197 / 192 w train / valid / test), średnio ok. 4,4 karty na obraz;
  wszystkie anotacje są prostokątami (5 kolumn YOLO, bez poligonów). Detektor w projekcie
  ma jedną klasę „karta", więc 52 klasy zbioru zostaną zredukowane do jednej; nazwy klas
  zawierają literówkę (`jack  of clubs` — podwójna spacja), co trzeba uwzględnić
  w mapowaniu etykiet.
- **Odrzucone do roli detekcyjnej:** zbiory z ramkami na indeksach narożnych (Playing
  Cards, Play_cards_standard; według opisu także zbiór andy8744, wygenerowany tą samą
  metodą — zbioru nie pobierano, więc nie zostało to potwierdzone). Detektor uczony na takich ramkach wskazuje
  położenie indeksu, a nie konturu karty, więc nie dostarcza wycinka do korekcji
  perspektywy. Zbiory te pozostają ewentualnym źródłem pomysłów dla generatora scen
  syntetycznych.

---

## Audyt zbiorów publicznych (`F2-T4`, `F2-T5`)

Audyt wykonuje `scripts/audit_dataset.py` z parametrami z `configs/data/audit.yaml`.
Wyniki (raport, wykresy, listy par) trafiają do `data/interim/audit/` i nie są wersjonowane,
bo powstają z danych w kilka minut. Dane w `data/raw/` nie są modyfikowane.

### Metoda

- **Kontrole podstawowe:** czytelność plików, rozdzielczość i tryb koloru, zgodność etykiet
  z 52 klasami standardowej talii, liczność klas w podziałach autora; dla zbioru
  detekcyjnego dodatkowo poprawność anotacji YOLO (brakujący lub pusty plik, wiersz
  nieczytelny, klasa spoza listy, ramka poza kadrem, ramka o zerowym lub ujemnym rozmiarze,
  ramka mniejsza niż 0,1% pola obrazu, dwie ramki o IoU > 0,9).
- **Kopie identyczne:** suma MD5 zawartości pliku.
- **Kopie podobne — dwa etapy.** Etap 1: kandydaci z hasha percepcyjnego pHash (64 bity,
  odległość Hamminga ≤ 10), także dla odbicia lustrzanego. Etap 2: porównanie pikseli
  w kolorze — obrazy skalowane do 112×112, miara to 99. percentyl różnicy pikseli
  (0–255). Sam pHash okazał się nieprzydatny: łączy różne karty jednej talii, bo opisuje
  obraz globalnie, a karty tej samej talii różnią się kilkoma procentami powierzchni
  (indeks i oczka). Przy pHash ≤ 2 aż 112 z 248 par miało różne etykiety.
- **Serie zdjęć (zbiór detekcyjny):** nazwy plików zawierają czas wykonania zdjęcia
  (`IMG_<data>_<czas>`); zdjęcia wykonane w odstępie ≤ 60 s tworzą jedną serię.
- **Ręczny przegląd:** losowa próbka 100 obrazów z każdego zbioru (poprawność etykiety
  lub ramek) i pary podobnych obrazów losowane równomiernie z przedziałów odległości
  pikselowej 0–150 (czy to ten sam obraz). Wypełnione arkusze przeglądu są w
  `data/metadata/audit_review/`. Podczas oceny par etykiety były widoczne, więc ocena
  nie była ślepa.

### Wyniki — zbiór klasyfikacyjny (Cards Image Dataset-Classification)

| Kontrola | Wynik | Decyzja |
|---|---|---|
| Obrazy | 8154 (7624 / 265 / 265 w train / valid / test autora) | — |
| Pliki uszkodzone, krótszy bok < 64 px | 0, 0 | akceptacja |
| Rozdzielczość, tryb koloru | wszystkie 224×224, RGB | akceptacja |
| Klasy spoza standardu | joker: 125 obrazów | wykluczenie |
| Liczność klas (train autora) | 108–181 obrazów na klasę, średnio 144,4 | akceptacja |
| Liczność klas (valid, test autora) | po 5 obrazów na klasę | podział autora odrzucony (za mały test, przeciek — niżej) |
| Zgodność `cards.csv` z plikami | 1 wiersz bez pliku (`train/ace of clubs/output`) | odnotowane; plik CSV nie jest używany |
| Kopie identyczne (MD5) | 2 pary: 3♦ `079`/`080`; 4♣ `127` = 4♠ `120` | wykluczenie po jednym pliku z pary |
| Kopie podobne wg reguły roboczej (niżej) | 837 par, 1170 obrazów w 474 grupach, największa grupa 26 | grupowanie przy podziale |
| Kopie rozdzielone między podziały autora | 100 par (57 train×valid, 43 train×test) | podział autora odrzucony |
| Ręczny przegląd etykiet (100 obrazów) | 0 błędów | akceptacja |
| Ręczny przegląd par (50 par) | 36 to ten sam obraz, 14 różne karty | podstawa reguły roboczej |

W przeglądzie etykiet jeden obraz (`train/ace of hearts/056.jpg`) zakwestionowano wstępnie:
as kier z talii, w której as ma w rogu cyfrę „1” zamiast litery „A”. Etykieta jest poprawna,
a karta pokazuje rzeczywistą różnorodność talii, więc obraz pozostał w zbiorze.

**Ręczna ocena par i reguła robocza.** Kopie tego samego obrazu miały odległość pikselową
7–149, różne karty — od 54:

| Odległość pikselowa | Ten sam obraz | Różne karty |
|---|---|---|
| 0–50 | 17 | 0 |
| 50–100 | 11 | 9 |
| 100–150 | 8 | 5 |

Kopie o dużej odległości to głównie te same grafiki stockowe różniące się znakiem wodnym,
kadrem lub ramką. Jeden próg nie rozdziela więc obu grup, natomiast wszystkie 14 par różnych
kart miało różne etykiety, a wszystkie 36 kopii — tę samą. Przyjęta reguła:

> para obrazów jest kopią, gdy ma **tę samą etykietę** oraz
> **(pHash ≤ 4)** albo **(pHash ≤ 10 i odległość pikselowa ≤ 150)**; dotyczy to także
> porównania z odbiciem lustrzanym.

Ścieżkę „pHash ≤ 4” dodano w `F2-T8`, gdy weryfikacja podziałów wykazała kopie
przeskalowane i przycięte o odległości pikselowej 184 i 224 (sekcja „Weryfikacja”).
Progi są wysokie celowo: koszty pomyłek są niesymetryczne. Zbędne połączenie dwóch
różnych zdjęć tej samej karty jedynie umieszcza je w tym samym podziale, a przeoczona kopia
oznacza przeciek między treningiem a testem i zawyżony wynik.

### Wyniki — zbiór detekcyjny (poker cards v3)

| Kontrola | Wynik | Decyzja |
|---|---|---|
| Obrazy | 442 (354 / 44 / 44 w train / valid / test autora) | — |
| Pliki uszkodzone, rozdzielczość | 0; wszystkie 640×640 RGB | akceptacja |
| Klasy spoza standardu | brak (52 klasy; nazwa `jack  of clubs` z podwójną spacją) | mapowanie nazw |
| Ramki | 1952; na obraz: 4 (263 obrazy), 5 (176), 6 (2), 8 (1) | — |
| Problemy z anotacjami | 0 we wszystkich kontrolach; pliki anotacji bez obrazu: 0 | akceptacja |
| Pole ramki / pole obrazu | min 0,0125, mediana 0,1015, max 0,3285 | akceptacja |
| Proporcja ramki wys./szer. | mediana 1,49, p5–p95 0,91–2,25 | ramki osiowe, przy obróconej karcie proporcja ramki ≠ proporcja karty |
| Kopie identyczne (MD5) | 0 | — |
| Kopie podobne wg reguły roboczej | 9 par, 17 obrazów w 8 grupach | pokryte podziałem po seriach |
| Serie zdjęć | 31 serii (1–50 zdjęć, mediana 6) | jednostka podziału |
| Serie rozdzielone między podziały autora | 21 serii, 413 z 442 obrazów | podział autora odrzucony |
| Ręczny przegląd ramek (100 obrazów) | 0 błędów | akceptacja |
| Ręczny przegląd par (9 par) | 6 to ten sam obraz, 3 różne zdjęcia | — |

Wszystkie 6 par ocenionych jako ten sam obraz pochodzi z tej samej serii zdjęć. Seria to
kilka ujęć tych samych kart na tym samym stole, zmienionych kątem, odległością lub
ekspozycją — nie są to kopie pikselowe, ale model oceniany na takiej serii ocenia scenę
widzianą w treningu. Dlatego jednostką podziału jest seria, a nie plik. Zero błędów
w próbce 100 obrazów oznacza, że odsetek błędnych ramek w całym zbiorze jest z 95%
pewnością mniejszy niż ok. 3% (reguła trzech).

---

## Czyszczenie (`F2-T6`)

Zbiór oczyszczony = zbiór surowy minus lista `data/metadata/exclusions.csv` (kolumny:
`dataset`, `file`, `reason`, `comment`). Pliki w `data/raw/` pozostają nietknięte.

| Powód | Plików | Opis |
|---|---|---|
| `joker` | 125 | klasa spoza 52 kart (115 train, 5 valid, 5 test autora) |
| `label_error` | 2 | `train/four of clubs/127.jpg` — identyczny z obrazem 4♠; `train/queen of diamonds/025.jpg` — przedstawia damę pik (wykryty w `F2-T8`) |
| `exact_duplicate` | 1 | `train/three of diamonds/080.jpg` — identyczny z `079.jpg` |

Zbiór detekcyjny nie ma wykluczeń. Po czyszczeniu zbiór klasyfikacyjny liczy 8026 obrazów;
ponowny audyt (`audit_dataset.py --clean`) nie zgłasza kopii identycznych ani klas spoza
standardu. Kopie podobne pozostają w zbiorze — każda grupa kopii trafia w całości do
jednego podziału. Usunięcie ich zmniejszyłoby zbiór o kilkaset obrazów bez korzyści dla
rozłączności.

---

## Podziały train / val / test (`F2-T7`)

Podziały buduje `scripts/build_splits.py` (parametry: `configs/data/splits.yaml`, ziarno 42,
udziały 70 / 15 / 15%). Wynik to listy plików w `data/splits/<zbiór>_v1.json` — z etykietą
i numerem grupy dla każdego pliku. Podziały autorów zbiorów nie są używane.

### Zbiór klasyfikacyjny — `data/splits/classification_v1.json`

Pula to wszystkie obrazy po czyszczeniu (train, valid i test autora razem). Grupy kopii
wyznacza reguła robocza; każda grupa ma jedną etykietę, więc podział wykonano osobno
w każdej klasie. Grupy przydzielane są w losowej kolejności do podziału, któremu najwięcej
brakuje do udziału docelowego. (Pierwsza wersja przydzielała grupy od największych; wtedy
wszystkie obrazy mające kopie trafiały do train, a val i test różniły się rozkładem od train.)

| | train | val | test |
|---|---|---|---|
| Obrazy | 5623 (70,1%) | 1214 (15,1%) | 1189 (14,8%) |
| Grupy | 5127 | 1107 | 1100 |
| Obrazy na klasę | 82–134 | 18–29 | 18–28 |
| Klasy obecne | 52 | 52 | 52 |

Zamiast 5 obrazów testowych na klasę w podziale autora jest ich 18–28, co zawęża przedziały
ufności metryk dla pojedynczych klas.

![Liczność klas w podziałach zbioru klasyfikacyjnego](img/dataset/classification_v1_classes.png)

**Podzbiór 25% do E2** (`data/splits/classification_v1_train25.json`,
`scripts/build_train_subset.py --fraction 0.25`, ziarno 42): 1422 z 5623 obrazów treningowych
(1305 grup, 21–42 obrazy na klasę), losowane osobno w każdej klasie całymi grupami kopii.
`val` i `test` są takie same jak w pełnym podziale.

### Zbiór detekcyjny — `data/splits/detection_v1.json`

Grupą jest seria zdjęć. Pełne pokrycie 52 klas w każdym podziale jest tu niemożliwe: karty
6♠, 7♠ i 8♠ występują tylko w jednej serii, 23 kolejne — w dwóch, a seria zawiera 4–10 kart.
Detektor w projekcie jest jednoklasowy („karta”), więc rozkład 52 klas nie wpływa na jego
ocenę; rozpoznawanie klas oceniane jest na zbiorze klasyfikacyjnym. Kryterium dla tego zbioru
to udział każdego podziału w granicach ±5 pp od 70 / 15 / 15%. Przydział serii jest losowany
(ziarno 42); przyjęto pierwszy spełniający kryterium (próba nr 1, licząc od 0).

| | train | val | test |
|---|---|---|---|
| Obrazy | 302 (68,3%) | 65 (14,7%) | 75 (17,0%) |
| Serie | 23 | 4 | 4 |
| Ramki | 1320 | 317 | 315 |
| Klasy obecne | 52 | 21 | 17 |

Ograniczenie: test detektora obejmuje tylko 4 niezależne sceny.

![Liczność klas w podziałach zbioru detekcyjnego](img/dataset/detection_v1_classes.png)

---

## Weryfikacja rozłączności (`F2-T8`)

Weryfikację wykonuje `scripts/verify_splits.py`. Jest niezależna od numerów grup zapisanych
w plikach podziałów: MD5, pHash i odległości pikselowe liczone są od nowa z obrazów
wskazanych w pliku podziału. Pełne raporty: `data/splits/classification_v1_verification.md`
i `data/splits/detection_v1_verification.md`.

| Kontrola (wymagane zero) | Klasyfikacja | Detekcja |
|---|---|---|
| Plik w więcej niż jednym podziale | 0 | 0 |
| Plik z listy nieobecny na dysku | 0 | 0 |
| Identyczne pliki (MD5) w różnych podziałach | 0 | 0 |
| Kopie wg reguły roboczej w różnych podziałach | 0 | 0 |
| Seria zdjęć w więcej niż jednym podziale | — | 0 |

**Wynik: brak przecieku w obu zbiorach.**

Pary podobne między podziałami pozostają, ale wszystkie mają różne etykiety — to różne karty
o podobnym wyglądzie całego obrazu (np. karty jednej talii z tym samym tłem):

| Zbiór | pHash ≤ 4 | pHash ≤ 10 | odległość pikselowa ≤ 150 | w tym z tą samą etykietą |
|---|---|---|---|---|
| Klasyfikacja | 211 | 8117 | 134 | 0 przy pHash ≤ 4 i przy odległości ≤ 150 |
| Detekcja | 0 | 2 | 2 | 0 |

Przy pHash 6–10 występują pary o tej samej etykiecie (1621 przy pHash ≤ 10); to różne
zdjęcia tej samej karty, odróżnialne pikselowo (odległość > 150). Obejrzano 9 najbliższych
par między podziałami (pHash 0 lub odległość ≤ 60) — wszystkie to różne karty jednej talii
z poprawnymi etykietami.

Pierwsza wersja weryfikacji przeszła wszystkie kontrole, ale stosowała tę samą regułę, którą
zbudowano podział, więc nie mogła wykazać jej błędów. Dopiero przegląd par z innego
kryterium (identyczny pHash) ujawnił 2 kopie przeskalowane lub przycięte w train i val
oraz obraz damy pik w katalogu Q♦. Reguła została rozszerzona, plik wykluczony, a podział
zbudowany i zweryfikowany ponownie.

---

## Sceny syntetyczne (`F5-T2`, `F5-T3`)

Zbiór `data/synthetic/` (wersje `v2` i `v3`) uzupełnia zbiór treningowy detektora o sceny z wieloma kartami
(plan, sekcja 5.4). Sceny służą wyłącznie do treningu; walidacja i test detektora pozostają
na zdjęciach rzeczywistych. Generator: `src/cardvision/synth/`, `scripts/generate_synthetic.py`,
parametry: `configs/data/synthetic.yaml`.

### Metoda

Karty leżą na płaszczyźnie stołu, a całą scenę ogląda jedna kamera pochylona od pionu.
Położenie każdej karty to złożenie podobieństwa na płaszczyźnie (obrót, skala, przesunięcie)
z homografią obrotu kamery. Ta sama macierz przekształca obraz karty i jej obrys, więc ramka
wyznaczona z obrysu jest dokładna. Kolejne karty są odrzucane, jeśli zasłoniłyby którąkolwiek
wcześniejszą w więcej niż 50%. Dla całej sceny losowane są cień kart, jasność, kontrast,
temperatura barwowa i szum. Każda scena ma własne ziarno (ziarno bazowe + numer sceny),
a jej parametry trafiają do `scenes.jsonl` (pochylenie, położenie i widoczna część każdej
karty, źródło wycinka, tło) — do analiz w E10b, E10c i E12.

**Wycinki kart** — wyłącznie z podziałów train:

| Źródło | Wycinki dostępne | Po filtrach | Uwagi |
|---|---|---|---|
| zbiór klasyfikacyjny | 5623 | 3342 | przywrócona proporcja karty (autor zbioru rozciągnął je do kwadratu) |
| zdjęcia zbioru detekcyjnego | 1320 ramek | 138 | karta wycięta detektorem konturowym w ramce i wyprostowana |

Ze zdjęć rzeczywistych udaje się wyciąć ok. 10% kart: w wielu ramkach detektor konturowy nie
znajduje konturu (karty nachodzą na siebie w układzie wachlarza, część zdjęć ma jasne tło).
Oba źródła przechodzą filtr czystego marginesu — odrzucane są wycinki, w których zewnętrzny
pasek którejkolwiek krawędzi zawiera ponad 10% pikseli ciemnych względem bieli karty
(tło lub fragment sąsiedniej karty). Ze względu na małą pulę kart rzeczywistych ich udział
w scenach ograniczono do 20%.

**Tła** — 37 własnych zdjęć powierzchni (`data/own/backgrounds/`: drewno, płytki, tkaniny,
ciemne i jasne blaty, wzorzyste tkaniny) oraz tła proceduralne (jednolite, gradient,
plamy) w 30% scen. Tło pokrywa cały fragment stołu widoczny pod danym pochyleniem
(maksymalnie 4 boki obrazu), a skala faktury jest losowana względem kadru.

### Statystyki `v2`

Wygenerowano 5000 scen 640×640 (JPEG, jakość 90; 444 MB; 1307 s). Kontrola
`scripts/inspect_synthetic.py`: wszystkie obrazy i anotacje obecne, anotacje zgodne
z `scenes.jsonl` (0 niezgodności). Przegląd 50 losowych scen z naniesionymi ramkami:
wszystkie ramki pokrywają karty, także zasłonięte i pochylone.

| Wielkość | Wartość |
|---|---|
| Karty | 25 983 (5158 ze zdjęć rzeczywistych, 20 825 ze zbioru klasyfikacyjnego) |
| Karty na scenę | 1–10; 824 sceny (16,5%) mają mniej kart, niż wylosowano (brak miejsca) |
| Pochylenie kamery | 0–60°, rozkład równomierny (p5 / mediana / p95: 3 / 30 / 57°) |
| Karty częściowo zasłonięte | 12 920 (49,7%); widoczna część p5 = 0,53 |
| Tła | 3584 sceny na zdjęciach (wszystkie 37), 1416 proceduralnych |
| Klasy kart | 52, od 266 do 855 wystąpień (bez znaczenia dla detektora jednoklasowego) |

Dłuższy bok ramki jako ułamek boku obrazu:

| | p5 | mediana | p95 |
|---|---|---|---|
| zdjęcia rzeczywiste (train) | 0,28 | 0,40 | 0,52 |
| sceny `v2` | 0,19 | 0,34 | 0,55 |

Pierwsza wersja zbioru (`v1`, wysokość karty 0,20–0,50 boku obrazu) dawała medianę 0,27 —
zakres przyjęto z wielkości ramek na zdjęciach, a pochylenie kamery dodatkowo zmniejsza
karty. W `v2` zakres to 0,28–0,65. Pełne wyrównanie rozkładów wymagałoby ograniczenia
pochylenia; mniejsze karty pozostają jako trudniejsze przypadki.

![Rozkłady w zbiorze scen syntetycznych v2](img/dataset/synthetic_v2.png)

### Wersja `v3` — przykłady negatywne (`F5-T8`)

Detektor uczony na `v2` zaznaczał jako karty wizytówki, pudełka i pola wzorzystego papieru
(analiza w `EXPERIMENTS.md`). W `v3`, używanym do treningu od F5-T8, dodano:

- **przedmioty bez ramki w anotacji** (`src/cardvision/synth/distractors.py`): kartki z tekstem,
  wizytówki, pudełka, prostokąty we wzory i wycinki zdjęć teł, 1–4 w ok. połowie scen,
  kładzione pod kartami; bez symboli kolorów i motywów rewersu,
- **tła we wzory** (pasy z powtarzającym się motywem) w 15% scen,
- **sceny bez kart** — 10%,
- dopuszczalne zasłonięcie karty do 75% zamiast 50%.

| Wielkość | `v2` | `v3` |
|---|---|---|
| Sceny / karty | 5000 / 25 983 | 5000 / 24 512 |
| Sceny bez kart | 0 | 484 |
| Sceny z przedmiotami (liczba przedmiotów) | 0 | 2754 (6862) |
| Tła: zdjęcia / gładkie / wzory | 3584 / 1416 / 0 | 2927 / 1348 / 725 |
| Karty częściowo zasłonięte | 12 920 | 13 630 |
| Widoczna część karty, p5 | 0,53 | 0,29 |
| Dłuższy bok ramki, mediana | 0,34 | 0,36 |

Kontrola `v3`: 0 niezgodności anotacji, przegląd 50 losowych scen bez błędnych ramek.
Generator z konfiguracją `v2` (kopia w `data/synthetic/v2/config.yaml`) nadal odtwarza
sceny `v2` (sprawdzone 40 pierwszych plików, identyczne).

![Rozkłady w zbiorze scen syntetycznych v3](img/dataset/synthetic_v3.png)

### Wersja `v4` — wachlarze (`F7-T12`)

Generator układa też wachlarze i rzędy 2–7 kart, w których widać róg karty. Konfiguracja bez
wachlarzy nadal daje sceny `v3` (sprawdzone 25 scen, identyczne).

| Zbiór | Sceny | Karty | Zasłonięte | Widoczne w mniej niż 56% | Zastosowanie |
|---|---|---|---|---|---|
| `v4_fans` | 2000 (wszystkie z wachlarzem) | 10 321 | 6892 | 5398 | trening razem z `v3` |
| `v4_val` | 400 (40% z wachlarzem) | 2077 | 1221 | 767 | walidacja, inne ziarno niż w treningu |

`scripts/export_corners.py` zapisuje etykiety z czterema narożnikami karty, także zasłoniętymi.
Zdjęcia rzeczywiste mają tylko ramki, więc ich narożniki są oznaczone jako brakujące.

### Wersja `v5` — kierunek pochylenia i ogniskowa (`F7-T13`)

W scenach `v2`–`v4` dalsza strona stołu jest zawsze na dole obrazu, a ogniskowa stała (1,5 boku).
Detektor nauczył się tego kierunku i na zdjęciach pod kątem przekaszał narożniki (`EXPERIMENTS.md`).
W `v5` kierunek pochylenia jest losowy (0–360°), a ogniskowa losowana z 0,7–1,6; pochylenie jest
ograniczane tak, żeby w kadrze nie było horyzontu. Reszta ustawień, ziarna i liczby scen jak
w `v3` i `v4`: `v5` (5000), `v5_fans` (2000) do treningu, `v5_val` (400) do walidacji.
Bez nowych opcji generator nadal daje sceny `v3` (sprawdzone 25 scen, identyczne).

**Ograniczenia:** przedmioty są w większości rysowane, więc różnią się od zdjęć kart także
fakturą; brak odblasków, głębi ostrości i rozmycia ruchu; cień jest przybliżeniem
(rozmyta maska karty z przesunięciem). Wycinki ze zbioru klasyfikacyjnego obejmują wiele
nietypowych wzorów talii. Zdjęcia teł nie są częścią repozytorium, więc dokładne odtworzenie
`v2` i `v3` wymaga tych samych plików.

---

## Własny zbiór testowy — anotacje (`F7-T7`)

92 zdjęcia z 13 sesji, 644 karty. Na każdej karcie zaznaczono ręcznie cztery narożniki
(`scripts/annotate_photos.py`), zapisane w `data/metadata/annotations.csv` w kolejności: lewy
górny, prawy górny, prawy dolny, lewy dolny. Karty na zdjęciu są wpisane od spodu do wierzchu.

- **Ramka** wynika z narożników i obejmuje całą kartę, także zasłoniętą część, tak jak w scenach
  syntetycznych.
- **Narożniki zasłonięte** (S11 i S14, 50 kart) są oszacowane; ich numery podaje kolumna `approx`.
- **Kąt karty** to kąt między prostą aparat–karta a prostopadłą do karty, policzony z narożników,
  wymiarów karty i ogniskowej. Zależy też od miejsca w kadrze, więc przy ujęciu z góry
  dochodzi do 35°.

| Sesje | Karty | Pochylenie telefonu (mediana sesji) | Kąt karty |
|---|---|---|---|
| S01, S02, S04–S06, S10–S14 | 488 | 1,7–6,0° | 0,6–35,4° |
| S07 | 52 | 25,7° | 6,1–52,8° |
| S08 | 52 | 34,6° | 19,7–59,6° |
| S09 | 52 | 42,6° | 37,1–65,3° |

Kontrola: komplet kart zgodny z układami, nazwy sprawdzone na wyprostowanych wycinkach, błąd
dopasowania narożników do kształtu karty najwyżej 1,45% średniego boku. Powtórne zaznaczenie
jednego zdjęcia (9 kart) dało różnicę narożników o medianie 8,5 px i IoU ramek co najmniej 0,978.

### Wycinki klasyfikacyjne (`F7-T8`)

`scripts/build_own_crops.py` prostuje każdą kartę z ręcznych narożników do 160x224 (to samo
prostowanie co w potoku) i zapisuje bez strat w `data/own/crops/`. Lista `data/metadata/crops.csv`
podaje dla każdego wycinka zdjęcie, kartę, widoczną część, kąt karty, ostrość, jasność i ostrzeżenia.

- **644 wycinki, 594 całe karty**, co najmniej 11 całych kart na każdą z 52 klas.
- **50 kart zasłoniętych** (widoczne 38–56%): wycinek zawiera też fragment karty leżącej wyżej,
  więc wyniki dla nich podaje się osobno.
- **Ostrzeżenia:** 19 nieostrych (S09: 13, S08: 5, S05: 1), 1 zbyt ciemny (S04). Wycinki z S08 i S09
  z ostrzeżeniem to karty widziane pod kątem 55–65°. Ostrzeżenie dla 4♥ z S05_U03 jest błędne:
  karta jest ostra, ale przecina ją granica cienia. Żaden wycinek nie został usunięty.
- Wycinki pomijają błędy detekcji i wyznaczania narożników, więc mierzą sam klasyfikator.
  Cały potok jest oceniany osobno, na pełnych zdjęciach.

### Podział (`F7-T9`)

O przynależności decyduje cała sesja, bez losowania (`scripts/build_own_split.py`).

| Część | Sesje | Zdjęcia | Całe karty | Karty zasłonięte | Całych kart na klasę |
|---|---|---|---|---|---|
| test | S01, S02, S04–S12 | 78 | 534 | 30 (S11) | 10–11 |
| dostrajanie (`tune`) | S13, S14 | 14 | 60 | 20 (S14) | 1–2 |

- `data/splits/own_crops_v1.json`: wycinki dla klasyfikatora; części `test` i `tune` mają tylko
  karty całe, zasłonięte są w `test_covered` i `tune_covered`.
- `data/splits/own_scenes_v1.json`: całe zdjęcia dla potoku, części `test` i `tune`.

**Zdjęcia pod kątem (`F7-T13`):** sesje S15 (`tune_angle`, do poprawiania detektora) i S16
(`test_angle`, tylko do końcowego pomiaru), po 6 zdjęć i 52 całe karty, pochylenie telefonu 22–47°.
Są w wersji v2 plików podziału; części z v1 są w niej bez zmian. Liczby w pozostałych punktach
i wydanie `own-v1` dotyczą 13 wcześniejszych sesji.

**Druga sesja kart nachodzących (`F10-T5b`):** S17 (`test_overlap`, tylko do końcowego pomiaru), 12 zdjęć, układy M01–M12,
52 karty: 40 zasłoniętych (widoczne co najmniej 37%) i 12 całych. Jest w wersji v3 plików podziału; części z v2 są w niej bez zmian.
Razem z nią własny zbiór ma 116 zdjęć i 800 kart.

**Rozłączność:** żadna sesja, zdjęcie ani układ nie jest w obu częściach; identycznych plików (MD5)
brak, także względem zbioru publicznego. Reguła kopii z podziału zbioru publicznego wskazuje
107 par wycinków test–dostrajanie i 87 par z obrazami publicznymi. Po 12 najbliższych par obejrzano:
to różne zdjęcia, a nie kopie.

**Ograniczenie:** te 107 par dotyczy 106 z 564 kart testowych. Są to te same egzemplarze kart
Bicycle, które po wyprostowaniu wyglądają prawie tak samo. Wynik po dostrojeniu na S13 i S14 może
być więc zawyżony względem innej talii. Niezależnym sprawdzeniem jest S12 (Piatnik), gdzie takich
par nie ma. S14 ma ponadto tło i światło podobne do S11.

### Udostępnienie (`F7-T11`)

**Decyzja:** zbiór udostępniany jako osobne wydanie repozytorium (`own-v1`), bez zdjęć z sesji S06.
Paczkę `own-cards-v1.zip` (510 MB) tworzy `scripts/package_own_dataset.py`.

- **Zawartość:** 86 zdjęć JPG (592 karty) z etykietami YOLO i narożnikami, 644 wycinki kart ze
  wszystkich sesji, opis warunków.
- **Przegląd 92 zdjęć:** brak twarzy, dokumentów, ekranów i adresów; pliki bez metadanych. Oryginały
  HEIC mają współrzędne GPS i nie są udostępniane.
- **S06:** tłem jest tył pudełka gry z ilustracją i znakami producenta, więc zdjęć nie można
  objąć własną licencją. Udostępnione są tylko wycinki kart.
- **Licencja:** CC BY 4.0 na zdjęcia i anotacje; nie obejmuje wzorów kart ani znaków Bicycle i Piatnik.
- **Co można sprawdzić z zewnątrz:** klasyfikator na całym własnym zbiorze; cały potok na 72 z 78
  zdjęć testowych i wszystkich 14 do dostrajania. Wyników całego potoku dla S06 nie da się
  odtworzyć, dlatego są podawane według sesji.

---

## Odtworzenie zbioru od zera

Wymagania: środowisko z `requirements.txt`, token API Kaggle (README, sekcja 9) oraz
archiwum zbioru detekcyjnego pobrane ręcznie z Roboflow Universe (wersja 3, eksport YOLOv8)
albo z wydania repozytorium (`--source release`).

```bash
# 1. pobranie i rozpakowanie (sumy SHA-256 zapisywane w data/metadata/sources.md)
python scripts/download_data.py classification
python scripts/download_data.py detection --archive "poker cards.v3i.yolov8.zip"

# 2. audyt surowego i oczyszczonego zbioru (opcjonalnie - do wglądu)
python scripts/audit_dataset.py classification
python scripts/audit_dataset.py classification --clean
python scripts/audit_dataset.py detection

# 3. podziały i ich weryfikacja
python scripts/build_splits.py classification
python scripts/build_splits.py detection
python scripts/verify_splits.py classification
python scripts/verify_splits.py detection

# 4. zbiór detekcyjny w formacie YOLO i sceny syntetyczne (wymaga zdjęć teł w data/own/backgrounds)
python scripts/export_detection.py
python scripts/generate_synthetic.py --count 5000 --name v3
python scripts/inspect_synthetic.py data/synthetic/v3 --sample 50

# 5. wachlarze i etykiety z narożnikami (F7-T12)
python scripts/generate_synthetic.py --count 2000 --name v4_fans --seed 100000 --fans 1
python scripts/generate_synthetic.py --count 400 --name v4_val --seed 1000000 --fans 0.4
python scripts/export_corners.py --synthetic v3 v4_fans --val v4_val

# 6. sceny z losowym kierunkiem pochylenia (F7-T13)
python scripts/generate_synthetic.py --count 5000 --name v5 --any-direction --focal 0.7 1.6
python scripts/generate_synthetic.py --count 2000 --name v5_fans --seed 100000 --fans 1 --any-direction --focal 0.7 1.6
python scripts/generate_synthetic.py --count 400 --name v5_val --seed 1000000 --fans 0.4 --any-direction --focal 0.7 1.6
python scripts/export_corners.py --synthetic v5 v5_fans --val v5_val --output data/processed/detection_corners_v5
# te same obrazy i ramki z 52 klasami kart (F10-T4); porównuje ramki z poprzednim zbiorem
python scripts/export_cards.py --synthetic v5 v5_fans --val v5_val
# wycinki kart ze scen do treningu klasyfikatora (F10-T5b)
python scripts/export_scene_crops.py --train v5 v5_fans --val v5_val
```

Sumy kontrolne archiwów:

| Zbiór | SHA-256 archiwum |
|---|---|
| klasyfikacyjny | `f824641f1cedc5fa9996342cd09b0314de26a5f3fd34fc1e9103197bbd50ac63` |
| detekcyjny | `c3a210f45945d459fd5db17196628bd48e19f7eda3149599f63fc985d0d7b5f7` |

Przy tych samych archiwach, liście wykluczeń i konfiguracji skrypt `build_splits.py`
odtwarza pliki podziałów bajt w bajt (sprawdzone dwukrotnym uruchomieniem).
