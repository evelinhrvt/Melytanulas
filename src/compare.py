"""Az összes kiértékelt modell összehasonlítása egy táblázatban és egy ábrán.

Minden results/runs/*/metrics.json-t beolvas (a baseline-t is).
Kimenet: results/comparison.md és results/figures/model_comparison.png

Futtatás:  python -m src.compare
"""
import json

import pandas as pd

from src.config import FIGURES, RESULTS, RUNS

SPLITS = ["val", "test_public", "test_own"]


def main():
    rows = []
    for f in sorted(RUNS.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        row = {"run": m.get("run", f.parent.name), "model": m["model"]}
        for s in SPLITS:
            if s in m:
                row[f"{s}_acc"] = m[s]["accuracy"]
                row[f"{s}_f1"] = m[s]["macro_f1"]
        if "test_public" in m and "test_own" in m:
            # mennyit romlik a modell a saját, "valós" fotókon – domain shift
            row["domain_gap_f1"] = m["test_public"]["macro_f1"] - m["test_own"]["macro_f1"]
        rows.append(row)
    if not rows:
        raise SystemExit("Nincs metrics.json – futtasd előbb a baseline-t / evaluate-et.")

    df = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "comparison.md").write_text(df.to_markdown(index=False, floatfmt=".3f"))
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [c for c in ["val_f1", "test_public_f1", "test_own_f1"] if c in df]
    ax = df.set_index("run")[cols].plot(kind="barh", figsize=(9, 0.6 * len(df) + 2))
    ax.set_xlabel("macro F1")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title("Modellek összehasonlítása")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / "model_comparison.png", dpi=150)
    print(f"\nMentve: {RESULTS / 'comparison.md'}, {FIGURES / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
