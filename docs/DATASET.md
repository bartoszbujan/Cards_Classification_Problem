# DATASET.md — dane projektu

Opis danych używanych w projekcie. Sekcja „Talie" powstała w zadaniu `F1-T6`
(lista kontrolna z sekcji 5.7 `PROJECT_PLAN.md`); audyt zbiorów publicznych
zostanie dopisany w Fazie 2 (`F2-T9`).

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
Pomiar orientacyjny aplikacją w telefonie dla talii 1 dał ok. 6×8 cm, co jest zgodne
z formatem bridge, ale nie jest pomiarem dokładnym. `[DO WERYFIKACJI — pomiar linijką]`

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
   zaobserwowano. Odporność na odblaski lampy zostanie sprawdzona podczas nagrań w F7
   i odnotowana w `sessions.csv`.
