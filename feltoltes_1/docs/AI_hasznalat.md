# Generatív MI-eszközök használata

A kiírás 12. pontja szerint dokumentálni kell, mihez használtam MI-eszközt.

| Rész | Eszköz | Mire használtam | Mit ellenőriztem / módosítottam én |
|---|---|---|---|
| Témaválasztás | Claude | ötletek, adatforrás keresése | a dataset tartalmát és licencét átnéztem |
| Projektváz, kód | Claude | a `src/` és `app/` kezdeti változata | _kitöltendő: mit értettem meg, mit írtam át_ |
| Hiperparaméterek | | | |
| Eredmények értelmezése | | | |

## Amit a kódból érteni kell (előadásra)

- miért csoportos és osztályarányos a train/val felosztás (közel-duplikátumok → szivárgás);
- miért csak a train szeten van augmentáció;
- mit csinál a súlyozott cross-entropy;
- a feature extraction és a fine-tuning különbsége, miért kisebb a backbone lr-je;
- miért macro F1 a fő mérőszám;
- hogyan számolja a Grad-CAM a hőtérképet.
