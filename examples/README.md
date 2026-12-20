# Przykładowe zdjęcia

Własne zdjęcia talii Bicycle, zmniejszone do 1200 px, do szybkiego sprawdzenia systemu:

```
python scripts/download_models.py
python scripts/predict.py --input examples
```

| Plik | Karty |
|---|---|
| `01_jedna_karta.jpg` | Q♥ |
| `02_piec_kart.jpg` | J♦, A♣, 5♥, J♣, 8♦ |
| `03_dziesiec_kart.jpg` | 8♥, A♠, A♦, 6♣, 7♥, Q♥, Q♣, K♦, K♣, 9♣ |
| `04_dwie_nachodzace.jpg` | A♠, 7♥ (częściowo zasłonięta, niska pewność) |
| `05_pod_katem.jpg` | 10♥ |

Zdjęcia pokazują działanie systemu w sprzyjających warunkach i nie służą do oceny jego
dokładności. Karty mocno zasłonięte, np. w wachlarzu, są rozpoznawane znacznie gorzej.
