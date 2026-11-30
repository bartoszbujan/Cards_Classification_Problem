# Rejestr zmian podejścia i ślepych uliczek

Notatki projektowe dokumentujące założenia, które okazały się błędne lub niewykonalne,
oraz zmiany zakresu i podejścia wraz z ich uzasadnieniem. Materiał źródłowy do rozdziałów
o implementacji, analizie wyników oraz ograniczeniach i kierunkach rozwoju.

Każdy wpis zawiera: datę, zadanie lub fazę, pierwotne założenie, co nie zadziałało i po czym
to zauważono, co zmieniono i dlaczego, zmierzony efekt zmiany oraz docelowy rozdział pracy.

---

## 2026-11-30 — F0 / F12: rezygnacja z trybu wideo i kamery na żywo

- **Pierwotne założenie:** system miał rozpoznawać karty zarówno na pojedynczych obrazach,
  jak i w strumieniu wideo z kamery internetowej, w czasie rzeczywistym (cel C7: ≥ 15 FPS),
  z osobną Fazą 12 (wątek akwizycji, podgląd na żywo, pomiar FPS) i rozszerzeniem X2
  (głosowanie po klatkach).
- **Co nie zadziałało / skąd wniosek:** przegląd harmonogramu względem pozostałego czasu
  wykazał, że tryb czasu rzeczywistego nie mieści się w budżecie bez uszczuplenia części
  eksperymentalnej. Tryb kamery nie warunkuje wartości naukowej pracy (plan, sekcja 20.2).
- **Zmiana:** zakres ograniczono do pojedynczych obrazów (plik lub katalog). Usunięto
  analizę strumienia wideo, tryb kamery, cel 15 FPS, Fazę 12 i rozszerzenie X2. Cel C7
  przeformułowano na zmierzony czas przetwarzania jednego obrazu z rozbiciem na etapy;
  w eksperymentach E6 i E7 FPS zastąpiono czasem przetwarzania obrazu. Wątek inferencji
  w GUI pozostał (analiza katalogu nie może zamrażać interfejsu), wątek akwizycji usunięto.
  Nagrywanie filmów telefonem zachowano wyłącznie jako metodę zbierania własnego zbioru
  testowego (wycinanie klatek). Decyzja realizuje drugi krok kolejności rezygnacji
  z sekcji 20.3 planu.
- **Efekt:** budżet czasu zmniejszony o szacowane 10–14 h (szacunek nakładu, nie pomiar).
  Wpływ na wyniki — brak, eksperymenty E1–E12 pozostają bez zmian.
- **Rozdział pracy:** 1.2 (cel i zakres), 6 (aplikacja), 9 (ograniczenia i kierunki
  rozwoju — tryb czasu rzeczywistego jako naturalne rozwinięcie).
