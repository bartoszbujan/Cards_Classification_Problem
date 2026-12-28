| Wariant | Ziarna | Dokładność, zbiór walidacyjny [%] | Macro-F1, zbiór walidacyjny | Dokładność, zbiór testowy [%] | Macro-F1, zbiór testowy | Czas na kartę, GPU [ms] | Czas na kartę, CPU [ms] | Czas treningu [s] | Liczba epok | Parametry [mln] |
|---|---|---|---|---|---|---|---|---|---|---|
| SimpleCNN | 3 | 68,8 ± 1,8 | 0,681 ± 0,018 | 67,0 ± 1,3 | 0,664 ± 0,015 | 1,05 | 3,08 | 207 ± 3 | 50,0 ± 0,0 | 0,40 |
| ResNet18 | 3 | 94,2 ± 0,3 | 0,942 ± 0,003 | 94,3 ± 0,3 | 0,942 ± 0,003 | 2,56 | 9,77 | 221 ± 18 | 46,3 ± 3,8 | 11,20 |
| MobileNetV3-Small | 3 | 80,7 ± 0,4 | 0,807 ± 0,004 | 78,9 ± 0,3 | 0,789 ± 0,003 | 4,16 | 3,70 | 204 ± 16 | 49,3 ± 1,2 | 1,57 |

Średnia ± odchylenie standardowe z próby (n − 1) po ziarnach.

Czas treningu [s]: tylko ziarna 43, 44 - przebiegi z ziarnem 42 liczone przy otwartych programach trwały ok. 3 razy dłużej.
