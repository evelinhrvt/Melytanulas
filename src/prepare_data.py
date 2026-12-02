"""Adattisztítás, duplikációszűrés és train/val/test felosztás.

Bemenet:
  data/raw/public/train/    – nyilvános tanítórész (címke a fájlnévből)
  data/raw/public/holdout/  – a dataset saját holdout része
  data/raw/own/<osztály>/   – saját fotók (címke a mappanévből)

Kimenet:
  data/processed/<forrás>/<osztály>/*.png   – 224x224-es, négyzetes képek
  data/processed/splits.csv                 – path, label, split, source, group
  results/data_report.json                  – mi mennyi lett, mit dobtunk ki
  results/figures/class_distribution.png

Felosztás:
  train / val   – a nyilvános tanítórészből, osztályarányosan 80/20,
                  csoportosan (a közel-duplikátumok ugyanabba a szettbe kerülnek)
  test_public   – a dataset holdout része (azonos "stúdió" környezet)
  test_own      – a saját fotók (más háttér, fény, kamera -> domain shift)

Futtatás:  python -m src.prepare_data
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (CLASSES, DATA_OWN, DATA_RAW, DATA_PROCESSED, DATA_PUBLIC, FIGURES,
                        RESULTS, SEED, SPLITS_CSV, normalize_label)
from src.preprocess import to_square

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MIN_SIDE = 32          # ennél kisebb kép használhatatlan
HASH_SIZE = 16         # dHash 16x16 = 256 bit
NEAR_DUP_BITS = 10     # Hamming-távolság (256-ból), ami alatt "ugyanaz a kép"
MAX_GROUP_SHARE = 0.05 # ha egy csoport ennél nagyobb arányú, a hash túl durva


# ---------------------------------------------------------------- beolvasás
def label_for(path: Path, source: str):
    if source in ("own", "electrocom"):
        return normalize_label(path.parent.name)
    # nyilvános: először a fájlnév (resistors_12.png), aztán a mappanév
    return normalize_label(path.stem) or normalize_label(path.parent.name)


def collect(root: Path, source: str):
    rows, unknown = [], Counter()
    if not root.exists():
        return rows, unknown
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or p.name.startswith("."):
            continue
        lab = label_for(p, source)
        if lab is None:
            unknown[p.parent.name + "/" + p.stem.split("_")[0]] += 1
            continue
        rows.append({"raw_path": p, "label": lab, "source": source})
    return rows, unknown


def dhash(img: Image.Image, size: int = HASH_SIZE) -> np.ndarray:
    """Különbség-hash (16x16 = 256 bit): közel azonos képek hash-e kevés bitben tér el."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten().astype(np.float32)


def load_and_check(rows):
    """Sérült / túl kicsi képek kiszűrése, hash-ek számítása."""
    good, bad = [], []
    for r in rows:
        try:
            raw = r["raw_path"].read_bytes()
            with Image.open(r["raw_path"]) as im:
                im.verify()
            img = Image.open(r["raw_path"])
            img.load()
            if min(img.size) < MIN_SIDE:
                bad.append((str(r["raw_path"]), "túl kicsi"))
                continue
        except Exception as e:  # sérült fájl
            bad.append((str(r["raw_path"]), f"sérült: {type(e).__name__}"))
            continue
        r["md5"] = hashlib.md5(raw).hexdigest()
        r["dhash"] = dhash(img)
        r["img"] = img
        good.append(r)
    return good, bad


# ---------------------------------------------------------------- duplikációk
def hamming_matrix(hashes_a, hashes_b):
    """Páronkénti Hamming-távolság 0/1 vektorok között, mátrixszorzással."""
    a, b = np.stack(hashes_a), np.stack(hashes_b)
    return a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (a @ b.T)


def drop_exact_dups(rows):
    seen, keep, dropped = set(), [], []
    for r in rows:
        if r["md5"] in seen:
            dropped.append(str(r["raw_path"]))
        else:
            seen.add(r["md5"])
            keep.append(r)
    return keep, dropped


def near_dup_groups(rows):
    """Union-find: a közel azonos képek egy csoportba kerülnek."""
    n = len(rows)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if n:
        d = hamming_matrix([r["dhash"] for r in rows], [r["dhash"] for r in rows])
        ii, jj = np.where(np.triu(d <= NEAR_DUP_BITS, k=1))
        for i, j in zip(ii, jj):
            parent[find(i)] = find(j)
    groups = [find(i) for i in range(n)]
    # a union-find láncolhat (A~B, B~C -> A,B,C egy csoport); ha egy csoport
    # gyanúsan nagy, az már nem duplikáció, hanem hasonló stílusú kép -> visszalépünk
    biggest = max(Counter(groups).values()) if n else 0
    if biggest > max(MAX_GROUP_SHARE * n, 10):
        print(f"Figyelem: {biggest} képes közel-duplikátum csoport – túl nagy, "
              f"ezért csak a pontos duplikátumokat csoportosítom.")
        return list(range(n)), False
    return groups, True


def drop_leaking(test_rows, train_rows):
    """Tesztképek eldobása, ha közel azonosak egy tanító/validációs képpel."""
    if not test_rows or not train_rows:
        return test_rows, []
    d = hamming_matrix([r["dhash"] for r in test_rows], [r["dhash"] for r in train_rows])
    leak = d.min(axis=1) <= NEAR_DUP_BITS
    keep = [r for r, l in zip(test_rows, leak) if not l]
    dropped = [str(r["raw_path"]) for r, l in zip(test_rows, leak) if l]
    return keep, dropped


# ---------------------------------------------------------------- mentés
def save_processed(rows, split):
    out = []
    for i, r in enumerate(rows):
        dst = DATA_PROCESSED / r["source"] / r["label"] / f"{r['raw_path'].stem}_{i}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        to_square(r["img"]).save(dst)
        out.append({"path": str(dst.relative_to(DATA_PROCESSED)), "label": r["label"],
                    "split": split if isinstance(split, str) else split[i],
                    "source": r["source"], "group": r.get("group", -1),
                    "orig_w": r["img"].size[0], "orig_h": r["img"].size[1],
                    "raw_path": str(r["raw_path"])})
    return out


def plot_distribution(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tab = df.pivot_table(index="label", columns="split", values="path",
                         aggfunc="count", fill_value=0).reindex(CLASSES, fill_value=0)
    ax = tab.plot(kind="bar", figsize=(9, 4.5), width=0.8)
    ax.set_ylabel("képek száma")
    ax.set_xlabel("")
    ax.set_title("Osztályeloszlás szettenként")
    plt.xticks(rotation=0)
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / "class_distribution.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------- main
def main(val_fold: int = 0):
    report = {}
    pub_train, unk1 = collect(DATA_PUBLIC / "train", "public")
    pub_hold, unk2 = collect(DATA_PUBLIC / "holdout", "public")
    own, unk3 = collect(DATA_OWN, "own")
    # furatszerelt alkatrészek (ElectroCom61 kivágásai) – ha le vannak töltve
    ec, _ = collect(DATA_RAW / "electrocom", "electrocom")
    if not pub_train:
        raise SystemExit("Nincs kép a data/raw/public/train mappában – futtasd előbb: "
                         "python -m src.download_data")
    report["ismeretlen_cimke"] = dict(unk1 + unk2 + unk3)
    if report["ismeretlen_cimke"]:
        print("Ismeretlen címkéjű (kihagyott) fájlok:", report["ismeretlen_cimke"],
              "\n-> ha ezek valódi osztályok, egészítsd ki a _ALIASES-t a config.py-ban.")
    report["nyers_darabszam"] = {"public_train": len(pub_train),
                                 "public_holdout": len(pub_hold), "own": len(own),
                                 "electrocom": len(ec)}

    pub_train, bad1 = load_and_check(pub_train)
    pub_hold, bad2 = load_and_check(pub_hold)
    own, bad3 = load_and_check(own)
    ec, bad4 = load_and_check(ec)
    report["hibas_fajlok"] = bad1 + bad2 + bad3 + bad4

    # pontos duplikátumok – a teljes állományban egyszerre, hogy szettek között se legyen
    all_rows, exact = drop_exact_dups(pub_train + ec + pub_hold + own)
    report["pontos_duplikatum_eldobva"] = len(exact)
    kept = {id(r) for r in all_rows}
    pub_train = [r for r in pub_train if id(r) in kept]
    pub_hold = [r for r in pub_hold if id(r) in kept]
    own = [r for r in own if id(r) in kept]
    ec = [r for r in ec if id(r) in kept]
    # a tanító-/validációs készlet: nyilvános SMD + ElectroCom furatszerelt
    pub_train = pub_train + ec

    # train / val: csoportos, osztályarányos felosztás
    groups, grouped = near_dup_groups(pub_train)
    # ugyanarról a fotóról kivágott alkatrészek egy csoportba (különben szivárgás)
    photo_group = {}
    for i, r in enumerate(pub_train):
        if r["source"] == "electrocom":
            key = r["raw_path"].stem.rsplit("_", 1)[0]
            groups[i] = photo_group.setdefault(key, len(pub_train) + len(photo_group))
    for r, g in zip(pub_train, groups):
        r["group"] = g
    report["kozel_duplikatum_csoportok"] = int(sum(c > 1 for c in Counter(groups).values()))
    report["kozel_duplikatum_kepek"] = int(sum(c for c in Counter(groups).values() if c > 1))
    report["csoportositas_aktiv"] = grouped
    labels = [r["label"] for r in pub_train]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    _, val_idx = list(sgkf.split(np.zeros(len(labels)), labels, groups))[val_fold]
    val_set = set(val_idx.tolist())
    split_labels = ["val" if i in val_set else "train" for i in range(len(pub_train))]

    # tesztszettek: ami közel azonos egy tanítóképpel, az szivárgás -> kidobjuk
    pub_hold, leak1 = drop_leaking(pub_hold, pub_train)
    own, leak2 = drop_leaking(own, pub_train)
    report["szivargas_miatt_eldobva"] = {"test_public": len(leak1), "test_own": len(leak2)}

    if DATA_PROCESSED.exists():
        import shutil
        shutil.rmtree(DATA_PROCESSED)
    rows = save_processed(pub_train, split_labels)
    rows += save_processed(pub_hold, "test_public")
    rows += save_processed(own, "test_own")
    df = pd.DataFrame(rows)
    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_CSV, index=False)

    counts = df.pivot_table(index="label", columns="split", values="path",
                            aggfunc="count", fill_value=0)
    report["vegso_darabszam"] = {s: {k: int(v) for k, v in counts[s].items()}
                                 for s in counts.columns}
    report["eredeti_kepmeret"] = {
        "szelesseg_median": float(df.orig_w.median()),
        "magassag_median": float(df.orig_h.median()),
        "min_oldal": int(np.minimum(df.orig_w, df.orig_h).min()),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    plot_distribution(df)

    print(counts.reindex(CLASSES, fill_value=0))
    print(f"\nHibás fájl: {len(report['hibas_fajlok'])} | pontos duplikátum: {len(exact)} | "
          f"szivárgás miatt eldobva: {report['szivargas_miatt_eldobva']}")
    if not own:
        print("\nFigyelem: nincs saját fotó (data/raw/own/<osztály>/) – a test_own szett üres.")
    print(f"\nKész: {SPLITS_CSV}")


if __name__ == "__main__":
    main()
