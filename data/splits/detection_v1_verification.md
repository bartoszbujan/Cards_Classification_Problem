# Weryfikacja rozłączności: detection

- Plik podziału: `data/splits/detection_v1.json`
- Obrazy: train: 302, val: 65, test: 75
- Wynik: **brak przecieku**

## Kontrole twarde (wymagane zero)

| kontrola | wynik |
|---|---|
| plik w więcej niż jednym podziale | 0 |
| plik z listy nieobecny na dysku | 0 |
| identyczne pliki (MD5) w różnych podziałach | 0 |
| kopie wg reguły roboczej w różnych podziałach, bez ręcznej oceny „różne” | 0 |
| serie zdjęć w więcej niż jednym podziale | 0 |

Serie w podziałach: train: 23, val: 4, test: 4.

Reguła robocza (F2-T5, F2-T8): ta sama etykieta i (pHash ≤ 4 albo pHash ≤ 10 i odległość pikselowa ≤ 150), także przez odbicie lustrzane. Pary między podziałami wg tej reguły: train×val: 0, train×test: 0, val×test: 0.

## Pary podobne między podziałami (informacyjnie)

Sam pHash łączy różne karty jednej talii, dlatego pary o różnych etykietach nie są
przeciekiem — to różne karty o podobnym wyglądzie całego obrazu.

| pHash ≤ | pary | ta sama etykieta | różne etykiety |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 |
| 10 | 2 | 0 | 2 |

| odległość pikselowa ≤ | pary | ta sama etykieta | różne etykiety |
|---|---|---|---|
| 10 | 0 | 0 | 0 |
| 20 | 0 | 0 | 0 |
| 30 | 0 | 0 | 0 |
| 40 | 0 | 0 | 0 |
| 60 | 0 | 0 | 0 |
| 80 | 0 | 0 | 0 |
| 100 | 0 | 0 | 0 |
| 150 | 2 | 0 | 2 |
