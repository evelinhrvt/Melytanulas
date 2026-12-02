"""A kiválasztott modell kiértékelése – ITT találkozik először a tesztszettekkel.

A kiírás szerint a test szet nem használható modellválasztásra: ezt a
szkriptet csak a végleges modell(ek)re futtasd, és utána már ne hangolj.

Kimenet a run mappájába:
  metrics.json                 – accuracy, macro F1, osztályonkénti P/R/F1, ROC-AUC
  confusion_<split>.png        – confusion matrix szettenként
  errors_<split>.png           – a legmagabiztosabb hibás jóslatok
  predictions_<split>.csv      – minden kép jóslata (hibaelemzéshez)

Futtatás:  python -m src.evaluate --run results/runs/<run>
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import CLASSES, DATA_PROCESSED
from src.dataset import make_loaders
from src.metrics import compute_metrics, plot_confusion, save_json
from src.utils import load_checkpoint


@torch.no_grad()
def predict(model, loader, device):
    probs, ys = [], []
    t = time.perf_counter()
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu())
        ys.append(y)
    ms = (time.perf_counter() - t) / len(loader.dataset) * 1000
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), ms


def plot_errors(pred_df, path, title, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    err = pred_df[~pred_df.correct].sort_values("confidence", ascending=False).head(n)
    if err.empty:
        return
    cols = 4
    rows = int(np.ceil(len(err) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).flat, err.iterrows()):
        ax.imshow(Image.open(DATA_PROCESSED / r.path))
        ax.set_title(f"valódi: {r.label}\njósolt: {r.pred} ({r.confidence:.0%})",
                     fontsize=9, color="crimson")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="results/runs/<run> mappa")
    p.add_argument("--splits", nargs="+", default=["val", "test_public", "test_own"])
    args = p.parse_args()
    run_dir = Path(args.run)

    model, ckpt = load_checkpoint(run_dir / "best.pt")
    device = next(model.parameters()).device
    loaders, df = make_loaders(batch_size=64, splits=args.splits)

    results = {"model": ckpt["args"]["model"], "run": run_dir.name,
               "best_epoch": ckpt["epoch"]}
    for split, loader in loaders.items():
        probs, y, ms = predict(model, loader, device)
        pred = probs.argmax(1)
        m = compute_metrics(y, pred, probs)
        m["ms_per_image"] = ms
        # magabiztossági küszöb: ha a bizonytalan jóslatokat emberi ellenőrzésre küldjük
        conf = probs.max(1)
        m["confidence_gate"] = {
            str(t): {"elfogadva": float((conf >= t).mean()),
                     "pontossag_az_elfogadottakon": float((pred == y)[conf >= t].mean())
                     if (conf >= t).any() else None}
            for t in [0.5, 0.7, 0.9]}
        results[split] = m

        d = df[df.split == split].reset_index(drop=True)
        pred_df = d[["path", "label", "source"]].copy()
        pred_df["pred"] = [CLASSES[i] for i in pred]
        pred_df["confidence"] = conf
        pred_df["correct"] = pred_df.pred == pred_df.label
        for i, c in enumerate(CLASSES):
            pred_df[f"p_{c}"] = probs[:, i]
        pred_df.to_csv(run_dir / f"predictions_{split}.csv", index=False)

        plot_confusion(m["confusion_matrix"], f"{run_dir.name}\n{split}",
                       run_dir / f"confusion_{split}.png")
        plot_errors(pred_df, run_dir / f"errors_{split}.png",
                    f"Legmagabiztosabb hibák – {split}")
        print(f"{split:12s} n={m['n']:4d}  acc={m['accuracy']:.3f}  "
              f"macro F1={m['macro_f1']:.3f}  ({ms:.1f} ms/kép)")

    save_json(results, run_dir / "metrics.json")
    print(f"Mentve: {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
