# Saját fotók készítése

Ezek a képek alkotják a `test_own` szettet, vagyis ezen mérjük, hogy a modell
mennyire működik valós körülmények között. Tanításra nem használjuk őket.

## Hova kerülnek

```
data/raw/own/
├── capacitor/
├── diode/
├── ic/
├── inductor/
├── resistor/
└── transistor/
```

A címkét a mappanév adja, ezért a fájlnév mindegy. Érdemes mégis jelölni, melyik
fizikai alkatrészről van szó: `r01_a.jpg`, `r01_b.jpg`, `r02_a.jpg` …

## Mennyit

- osztályonként legalább **30–50** kép;
- osztályonként legalább **8–10 különböző** alkatrész, mindegyikről 3–5 fotó.

## Hogyan

- képenként **egyetlen** alkatrész legyen, a kép közepén, nagyjából a kép felét kitöltve;
- változatos háttér: fehér papír, asztal, vágólap, tenyér, breadboard;
- változatos fény: nappali, lámpa, kissé sötétebb;
- változatos szög és forgatás;
- éles legyen, a homályos képeket töröld (ez is adattisztítás, dokumentáld!).

## Címkézés

Ha bizonytalan vagy egy alkatrészben (pl. egy induktivitás színkódos ellenállásnak
tűnik), nézd meg a típusjelét vagy mérd meg. A kétes képeket hagyd ki, és írd le,
hány ilyen volt – ez a dokumentáció „címkézési folyamat” részéhez kell.
