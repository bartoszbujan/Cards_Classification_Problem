# Weryfikacja rozłączności: classification

- Plik podziału: `data/splits/classification_v1.json`
- Obrazy: train: 5623, val: 1214, test: 1189
- Wynik: **brak przecieku**

## Kontrole twarde (wymagane zero)

| kontrola | wynik |
|---|---|
| plik w więcej niż jednym podziale | 0 |
| plik z listy nieobecny na dysku | 0 |
| identyczne pliki (MD5) w różnych podziałach | 0 |
| kopie wg reguły roboczej w różnych podziałach, bez ręcznej oceny „różne” | 0 |

Reguła robocza (F2-T5, F2-T8): ta sama etykieta i (pHash ≤ 4 albo pHash ≤ 10 i odległość pikselowa ≤ 150), także przez odbicie lustrzane. Pary między podziałami wg tej reguły: train×val: 0, train×test: 0, val×test: 0.

## Pary podobne między podziałami (informacyjnie)

Sam pHash łączy różne karty jednej talii, dlatego pary o różnych etykietach nie są
przeciekiem — to różne karty o podobnym wyglądzie całego obrazu.

| pHash ≤ | pary | ta sama etykieta | różne etykiety |
|---|---|---|---|
| 0 | 3 | 0 | 3 |
| 2 | 41 | 0 | 41 |
| 4 | 211 | 0 | 211 |
| 6 | 975 | 190 | 785 |
| 8 | 3095 | 639 | 2456 |
| 10 | 8117 | 1621 | 6496 |

| odległość pikselowa ≤ | pary | ta sama etykieta | różne etykiety |
|---|---|---|---|
| 10 | 0 | 0 | 0 |
| 20 | 0 | 0 | 0 |
| 30 | 1 | 0 | 1 |
| 40 | 2 | 0 | 2 |
| 60 | 7 | 0 | 7 |
| 80 | 12 | 0 | 12 |
| 100 | 23 | 0 | 23 |
| 150 | 134 | 0 | 134 |
