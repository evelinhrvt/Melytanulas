"""Nem-neurális baseline: kézzel tervezett jellemzők + logisztikus regresszió.

Jellemzők (képenként 240 szám):
  - HSV színhisztogram (3 x 32 bin)         – szín, pl. ellenállás színkódja
  - egyszerűsített HOG (4x4 cella x 9 irány) – alak, élek iránya

A C regularizációs paramétert a VALIDÁCIÓS szeten választjuk, a tesztszettekre
csak a végén, egyszer futtatjuk.

Futtatás:  python -m src.baseline
"""
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASS_TO_IDX, DATA_PROCESSED, RUNS, SPLITS_CSV
from src.metrics import compute_metrics, plot_confusion, save_json

RUN_DIR = RUNS / "baseline_logreg"


def color_hist(img, bins=32):
    hsv = np.asarray(img.convert("HSV"))
    feats = [np.histogram(hsv[..., c], bins=bins, range=(0, 256))[0] for c in range(3)]
    f = np.concatenate(feats).astype(np.float32)
    return f / f.sum()


def hog_light(img, cells=4, nbins=9):
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    step = g.shape[0] // cells
    feats = []
    for i in range(cells):
        for j in range(cells):
            sl = np.s_[i * step:(i + 1) * step, j * step:(j + 1) * step]
            h, _ = np.histogram(ang[sl], bins=nbins, range=(0, 180), weights=mag[sl])
            feats.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(feats).astype(np.float32)


def featurize(paths):
    out = []
    for p in paths:
        img = Image.open(DATA_PROCESSED / p).convert("RGB")
        out.append(np.concatenate([color_hist(img), hog_light(img)]))
    return np.stack(out)


def main():
    df = pd.read_csv(SPLITS_CSV)
    data = {}
    for split in ["train", "val", "test_public", "test_own"]:
        d = df[df.split == split]
        if len(d):
            data[split] = (featurize(d.path), d.label.map(CLASS_TO_IDX).to_numpy())

    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    best = None
    print("C keresése a validációs szeten:")
    for C in [0.01, 0.1, 1, 10, 100]:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
        clf.fit(Xtr, ytr)
        f1 = compute_metrics(yva, clf.predict(Xva))["macro_f1"]
        print(f"  C={C:<6} val macro F1 = {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best
    print(f"Választott C = {C}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    results = {"model": "baseline_logreg", "C": C, "features": "HSV hist + HOG-light"}
    for split, (X, y) in data.items():
        t = time.perf_counter()
        prob = clf.predict_proba(X)
        ms = (time.perf_counter() - t) / len(X) * 1000
        m = compute_metrics(y, prob.argmax(1), prob)
        m["ms_per_image"] = ms
        results[split] = m
        plot_confusion(m["confusion_matrix"], f"Baseline – {split}",
                       RUN_DIR / f"confusion_{split}.png")
        print(f"{split:12s} acc={m['accuracy']:.3f}  macro F1={m['macro_f1']:.3f}")
    save_json(results, RUN_DIR / "metrics.json")


if __name__ == "__main__":
    main()
