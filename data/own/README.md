# Własne zdjęcia testowe (F7)

Zdjęcia nie są częścią repozytorium. Warunki każdej sesji opisuje
[`sessions.csv`](../metadata/sessions.csv), a karty w układach
[`layouts.md`](../metadata/layouts.md).

## Zasady wspólne

- Jedno zdjęcie na układ, w kolejności układów z `sessions.csv`. Import przypisuje zdjęcia do
  układów według numeru w nazwie pliku, więc powtórki trzeba od razu usuwać.
- Oryginalne pliki HEIC z telefonu, skopiowane do `data/own/photos/<sesja>/`, np. `photos/S01/`.
  Komunikatory zmniejszają zdjęcia i usuwają dane o ekspozycji.
- Obiektyw główny (1x), bez filtrów i trybu portretowego. Flesz wyłączony, poza sesją S02.
- Wszystkie karty układu w całości w kadrze, awersem do góry, na płaskiej powierzchni.
- Karty osobne: odstęp co najmniej ok. 2 cm, kolejność rzędami od lewej do prawej i od góry.
  W układach obróconych miejsce i kąt każdej karty są dowolne.
- Karty nachodzące i wachlarze: kolejność od spodu do wierzchu. Z każdej karty widać co najmniej
  jeden indeks narożny.
- Zdjęcia słabszej jakości zostają, jeśli wynika to z warunków sesji (szum, odblask). Powtarzane
  są tylko pomyłki: zły układ, ucięta karta, poruszenie ręką.

## Oświetlenie

| Wartość | Wykonanie |
|---|---|
| `lampa` | jedna lampa; cień telefonu lub ręki pada na część kart, bo przy jednej lampie nie da się go uniknąć |
| `flesz` | lampa zgaszona, flesz włączony na stałe |
| `przyciemnione` | lampa odsunięta albo skierowana w ścianę, bez flesza |

## Tło

- `ciemne`: ta sama ciemna tkanina we wszystkich sesjach.
- `jasne`: np. białe prześcieradło lub obrus.
- `wzorzyste`: inne niż papier świąteczny ze zdjęć z F5-T8, bo posłużyły do poprawy detektora.
- `inne` (S13): tło nieużyte w żadnej sesji testowej; rodzaj wpisany w kolumnie `notes`.

## Kąt

0° to ujęcie prosto z góry. Kąt odchylenia telefonu od poziomu mierzy aplikacja Miarka (poziomica).
W sesjach S07-S09 najlepiej celować w środek przedziału: ok. 22°, 37° i 55°.
Kolumna `angle` to przedział zaplanowany dla sesji; zmierzone pochylenie S07-S09 jest w `notes`
(S09: 43-46°, czyli na granicy przedziału).

## Po sesji

W `sessions.csv` uzupełniana jest data i uwagi, np. odblaski, cień na kartach, rodzaj tła.
