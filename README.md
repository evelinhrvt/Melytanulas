# Elektronikai alkatrész-felismerő

Mély tanulás féléves projekt – Neumann János Egyetem, GAMF Kar.

Egy fotóról, amelyen egyetlen elektronikai alkatrész látható, a modell megmondja
annak típusát: **kondenzátor, dióda, IC, induktivitás, ellenállás, tranzisztor**.

## 1. A probléma

| | |
|---|---|
| **Feladat típusa** | képosztályozás, 6 osztály |
| **Bemenet** | RGB fotó egyetlen alkatrészről (224×224-re előkészítve) |
| **Kimenet** | osztálycímke + osztályonkénti valószínűség + Grad-CAM hőtérkép |
| **Gyakorlati jelentőség** | alkatrészválogatás (hobbi, oktatás, szerviz), raktári azonosítás, kezdők segítése; ipari párja a beültetett NYÁK-ok optikai ellenőrzése (AOI) |
| **Mérőszámok** | macro F1 (fő, mert az osztályok kiegyensúlyozatlanok), accuracy, osztályonkénti precision/recall, confusion matrix, ROC-AUC |

**Fő kérdés:** mennyire általánosít egy kontrollált körülmények között fotózott
adathalmazon tanított modell a saját, telefonnal, eltérő háttér előtt készített
fotókra (domain shift)?

## 2. Adatok

| Forrás | Szerep | Leírás |
|---|---|---|
| [ParsaVictor/pcb-component-classifier](https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier) – `train.zip` | train + val | egyenként fotózott alkatrészek, 6 osztály |
| ugyanaz – `holdout.zip` | `test_public` | a dataset saját, független része |
| saját fotók (`data/raw/own/`) | `test_own` | telefonnal készült, más háttér és fény |

> **TODO:** a dataset licencét ellenőrizni a Hugging Face oldalon és itt feltüntetni.

A saját fotók elkészítésének szabályai: [docs/sajat_fotok.md](docs/sajat_fotok.md).

### Előfeldolgozás (`src/prepare_data.py`)
1. sérült és túl kicsi (< 32 px) képek kiszűrése;
2. címke egységesítése (`resistors_12.png` → `resistor`);
3. pontos duplikátumok eltávolítása (MD5), a teljes állományon;
4. közel-duplikátumok csoportosítása (256 bites dHash, Hamming-távolság ≤ 10);
5. arányt megtartó átméretezés 224×224-re, a szél színével kitöltve (vágás helyett);
6. felosztás – lásd lent;
7. szivárgásszűrés: a tesztkép eldobva, ha közel azonos egy tanítóképpel.

Eredmény: `results/data_report.json`, `results/figures/class_distribution.png`.

### Train / validation / test
- **train / val (80/20):** a nyilvános tanítórészből, `StratifiedGroupKFold`-dal –
  osztályarányos, és a közel azonos képek ugyanabba a szettbe kerülnek.
- **test_public:** a dataset holdout része, csak a legvégén használva.
- **test_own:** a saját fotók; ez méri a valós használhatóságot.

Augmentáció csak a train szeten (véletlen vágás, tükrözés, forgatás, színváltozás).
A kiegyensúlyozatlanságot súlyozott cross-entropy kezeli.

## 3. Modellek

| Modell | Leírás | Miért |
|---|---|---|
| `baseline_logreg` | HSV színhisztogram + egyszerűsített HOG → logisztikus regresszió | nem-neurális viszonyítási alap |
| `simple_cnn` | 4 blokk (2×Conv-BN-ReLU + MaxPool), 32→256 csatorna, GAP, Dropout | nulláról tanított CNN |
| `efficientnet_b0` | ImageNet-en előtanítva | jó pontosság / méret arány |
| `mobilenet_v3` | MobileNetV3-Large, ImageNet-en előtanítva | gyors, mobilra/demóra |

Transfer learning módok: `feature` (csak a fej tanul), `finetune` (utolsó N blokk is,
10× kisebb learning rate-tel), `full`.

## 4. Futtatás

### Telepítés
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A tanításhoz GPU ajánlott: [notebooks/colab_futtatas.ipynb](notebooks/colab_futtatas.ipynb).

### Teljes folyamat
```bash
python -m src.download_data                      # adatok letöltése
python -m src.prepare_data                       # tisztítás + felosztás
python -m src.baseline                           # baseline

python -m src.train --model simple_cnn --epochs 40 --lr 1e-3
python -m src.train --model efficientnet_b0 --mode feature --epochs 15
python -m src.train --model efficientnet_b0 --mode finetune --unfreeze-blocks 3
python -m src.train --model mobilenet_v3 --mode finetune

python -m src.evaluate --run results/runs/<run>  # csak a kiválasztott modell(ek)re!
python -m src.compare                            # összehasonlító táblázat + ábra
python -m src.gradcam --run results/runs/<run> --split test_own --only-errors
python -m app.app --run results/runs/<legjobb_run>
```

### Kísérletek

| # | Vizsgált kérdés | Parancs (eltérés az alaptól) |
|---|---|---|
| 1 | saját CNN vs. pretrained | `--model simple_cnn` vs. `--model efficientnet_b0` |
| 2 | feature extraction vs. fine-tuning | `--mode feature / finetune / full` |
| 3 | hány blokkot engedjünk fel | `--unfreeze-blocks 1 / 3 / 6` |
| 4 | Adam vs. SGD | `--optimizer adam --lr 1e-3` vs. `--optimizer sgd --lr 1e-2` |
| 5 | learning rate | `--lr 1e-2 / 1e-3 / 1e-4` |
| 6 | augmentáció hatása | `--no-augment` |
| 7 | dropout | `--dropout 0 / 0.3 / 0.5` |
| 8 | BatchNorm (saját CNN) | `--model simple_cnn --no-bn` |
| 9 | osztálysúlyozás | `--no-class-weights` |

Minden futás egy sort ír a `results/experiments.csv`-be (val eredmény, train–val
rés, idő), így a kísérletek a teszt használata nélkül összevethetők.

## 5. Eredmények

> Kitöltendő a futtatások után: `results/comparison.md`, `results/figures/`.

## 6. Hibaelemzés és interpretálhatóság

- confusion matrix szettenként (`confusion_<split>.png`);
- legmagabiztosabb hibák képei (`errors_<split>.png`), jóslatok CSV-ben;
- `test_public` vs. `test_own` különbsége (domain gap) a `compare.py`-ban;
- Grad-CAM: a modell az alkatrészt vagy a hátteret nézi-e;
- magabiztossági küszöb: hány kép mehetne emberi ellenőrzésre adott pontosság mellett.

## 7. Korlátok

- csak 6 osztály, egyetlen alkatrész képenként, nincs „egyik sem” osztály;
- SMD alkatrészek és beültetett NYÁK nem szerepel;
- a nyilvános adat egységes fotózási körülményei torzítást okozhatnak;
- a saját tesztszett kicsi, így az eredmények bizonytalansága nagy.

## 8. MI-eszközök használata

Lásd [docs/AI_hasznalat.md](docs/AI_hasznalat.md).

## Projektstruktúra
```
src/config.py        útvonalak, osztályok, konstansok
src/download_data.py adatletöltés
src/preprocess.py    közös képelőkészítés (tanítás + app)
src/prepare_data.py  tisztítás, duplikációk, felosztás
src/dataset.py       PyTorch Dataset, augmentáció, osztálysúlyok
src/models.py        saját CNN, EfficientNet-B0, MobileNetV3
src/baseline.py      nem-neurális baseline
src/train.py         tanítás, early stopping, learning curve
src/evaluate.py      kiértékelés a tesztszetteken
src/metrics.py       közös metrikák, confusion matrix
src/compare.py       modellek összehasonlítása
src/gradcam.py       Grad-CAM
app/app.py           Gradio demó
```
