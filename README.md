# Elektronikai alkatrész-felismerő

Mély tanulás féléves projekt – Neumann János Egyetem, GAMF Kar.

Elektronikai alkatrészek felismerése fotóról CNN segítségével: egy telefonnal készült képről, amelyen egyetlen alkatrész látható, a modell megmondja annak típusát (**ellenállás, kondenzátor, dióda, tranzisztor, IC, induktivitás**), és Grad-CAM hőtérképen megmutatja, hova figyelt.

**Legjobb modell:** finomhangolt EfficientNet-B0 – macro F1 **0,982** a validáción, **0,954** a nyilvános teszten, **0,500** a saját fotókon.

## 1. A probléma

| | |
|---|---|
| **Feladat típusa** | képosztályozás, 6 osztály |
| **Bemenet** | RGB fotó egyetlen alkatrészről (224×224-re előkészítve) |
| **Kimenet** | osztálycímke + osztályonkénti valószínűség + Grad-CAM hőtérkép |
| **Gyakorlati jelentőség** | alkatrészválogatás (hobbi, oktatás, szerviz), raktári azonosítás; ipari párja a NYÁK-ok optikai ellenőrzése (AOI) |
| **Mérőszámok** | macro F1 (fő, mert az osztályok kiegyensúlyozatlanok), accuracy, precision/recall, confusion matrix, ROC-AUC |

**Fő kérdés:** mennyire általánosít egy nyilvános adathalmazokon tanított modell a saját, telefonnal, eltérő háttér előtt készített fotókra (domain shift)?

## 2. Adatok

| Forrás | Szerep | Leírás |
|---|---|---|
| [ParsaVictor/pcb-component-classifier](https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier) | train + val, `test_public` (holdout) | SMD-alkatrészek nyákról kivágva, kb. 92 px-es képek |
| [ElectroCom61](https://data.mendeley.com/datasets/6scy6h8sjz) (CC BY 4.0) | train + val | furatszerelt alkatrészek Arduino-készletekből, változatos háttér; a 61 osztályból 12 van a 6 osztályunkra leképezve (`results/electrocom_mapping.json`) |
| saját fotók | `test_own` | 68 telefonos fotó (osztályonként 10–13), 4 háttér; + 37 „ismeretlen” tárgy a bizonyossági küszöb vizsgálatához |

A képadatok nincsenek a repóban: a nyilvános részek a `src/download_data.py` és a `src/download_electrocom.py` szkripttel letölthetők. A saját fotók szabályai: [docs/sajat_fotok.md](docs/sajat_fotok.md).

### Előfeldolgozás (`src/prepare_data.py`)
1. sérült és túl kicsi képek kiszűrése, címkék egységesítése;
2. pontos duplikátumok eltávolítása (MD5) – az SMD-adatban 61 volt;
3. közel-duplikátumok csoportosítása (256 bites dHash); egy ElectroCom-fotó kivágásai egy csoportba kerülnek;
4. szivárgásszűrés: 12 holdout-kép egy tanítókép másolata volt, ezek kikerültek;
5. arányt megtartó átméretezés 224×224-re, a szél színével kitöltve (vágás helyett).

### Felosztás

| Halmaz | Képek | Mire |
|---|---|---|
| train | 3106 | tanítás |
| val | 777 | modell- és hiperparaméter-választás |
| test_public | 102 | nyilvános holdout, csak a végén |
| test_own | 68 | saját fotók – a valós használhatóság mérése |

A train/val felosztás `StratifiedGroupKFold`-dal készül: osztályarányos, és a közel azonos képek ugyanabba a halmazba kerülnek. Augmentáció csak a train halmazon van; a kiegyensúlyozatlanságot súlyozott cross-entropy kezeli.

## 3. Modellek és tanítás

| Modell | Leírás |
|---|---|
| `baseline_logreg` | HSV színhisztogram + HOG → logisztikus regresszió (nem neurális alap) |
| `simple_cnn` | saját CNN, 4 blokk, kb. 1,2 M paraméter, nulláról tanítva |
| `efficientnet_b0` | ImageNet-en előtanítva; `feature` (csak a fej) vagy `finetune` |
| `mobilenet_v3` | MobileNetV3-Large, ImageNet-en előtanítva |

Alapbeállítás: AdamW (lr 1e-3, a backbone-on 10× kisebb), koszinusz ütemezés, batch 32, dropout 0,3, early stopping (türelem 7). A tanítás CPU-n futott.

## 4. Eredmények

| Modell | Val macro F1 | test_public macro F1 | test_own macro F1 |
|---|---|---|---|
| Baseline | 0,632 | 0,515 | 0,159 |
| Saját CNN | 0,851 | 0,800 | 0,156 |
| EfficientNet-B0, feature | 0,866 | 0,564 | 0,425 |
| **EfficientNet-B0, finetune** | **0,982** | **0,954** | **0,500** |
| – augmentáció nélkül | 0,987 | 1,000 | 0,474 |
| – SGD optimalizálóval | 0,964 | 0,867 | 0,489 |
| MobileNetV3, finetune | 0,972 | 0,942 | 0,413 |

- **Domain shift:** az első kör csak SMD-adaton tanult, és a saját fotókon 0,10 volt az eredmény (`results/v1_csak_smd/`). Az ElectroCom61 bevonása után 0,50 lett.
- **Hibák:** a leggyakoribb tévesztések: ellenállás → dióda, induktivitás → ellenállás vagy kondenzátor, fémtokos tranzisztor → kondenzátor. A toroid tekercs és a fémtokos tranzisztor hiányzik a tanítóadatból.
- **Grad-CAM:** a végső modell figyelme már az alkatrészen van, nem a háttéren (`results/figures/gradcam_*.png`).

Részletek: [results/comparison.md](results/comparison.md), futásonként `results/runs/<futás>/` (metrikák, confusion matrix, learning curve, hibás képek).

## 5. Futtatás

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.download_data
python -m src.download_electrocom
python -m src.prepare_data
python -m src.baseline
python -m src.run_all                # az összes kísérlet egymás után
python -m src.evaluate --run results/runs/effnet_finetune
python -m src.compare
python -m src.gradcam --run results/runs/effnet_finetune --split test_own
```

A modellsúlyok (`*.pt`) méretük miatt nincsenek a repóban; a tanítás után a `results/runs/<futás>/best.pt` fájlba kerülnek.

## 6. Webes demó

```bash
python -m app.app --run results/runs/effnet_finetune         # http://127.0.0.1:7860
```

A Gradio-felület feltöltött fotóra vagy webkamera-képre adja vissza a három legvalószínűbb osztályt és a Grad-CAM hőtérképet; 60% alatti bizonyosságnál „bizonytalan jóslatot” jelez. Windowson a `laptop_inditas.bat` egy kattintással elindítja, nyilvános (ideiglenes) linkkel. A `hf_space/` mappa a Hugging Face Spaces-re szánt változat.

## 7. Korlátok

- csak 6 osztály, képenként egy alkatrész, nincs „egyik sem” osztály;
- a toroid tekercs és a fémtokos tranzisztor hiányzik a tanítóadatból;
- a saját teszthalmaz kicsi (68 kép), így az eredmény bizonytalansága nagy;
- CPU-s tanítás miatt kevés hiperparaméter-kombináció.

## 8. MI-eszközök használata

Lásd [docs/AI_hasznalat.md](docs/AI_hasznalat.md).

## Projektstruktúra

```
src/config.py               útvonalak, osztályok, konstansok
src/download_data.py        SMD-adat letöltése (Hugging Face)
src/download_electrocom.py  ElectroCom61 letöltése, kivágás, osztályleképezés
src/preprocess.py           közös képelőkészítés (tanítás + app)
src/prepare_data.py         tisztítás, duplikátumok, felosztás
src/dataset.py              PyTorch Dataset, augmentáció, osztálysúlyok
src/models.py               saját CNN, EfficientNet-B0, MobileNetV3
src/baseline.py             nem neurális baseline
src/train.py                tanítás, early stopping, learning curve
src/run_all.py              a teljes kísérletsor
src/evaluate.py             kiértékelés a tesztszetteken
src/metrics.py              közös metrikák, confusion matrix
src/compare.py              modellek összehasonlítása
src/gradcam.py              Grad-CAM
src/utils.py                segédfüggvények
src/hf_upload.py            feltöltés Hugging Face Spaces-re
app/app.py                  Gradio demó
hf_space/                   Hugging Face Space változat
results/                    metrikák, ábrák, kísérleti eredmények
```
