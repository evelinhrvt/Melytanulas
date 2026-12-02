"""Az összes fő kísérlet egymás után: (letöltés, előkészítés, baseline,) tanítás, kiértékelés, összehasonlítás, Grad-CAM.

A már kész futásokat (van history.json) kihagyja, így megszakítás után
újraindítható.

Futtatás:  python -m src.run_all
"""
import sys
import time
import traceback

from src.config import RUNS

COMMON = ["--num-workers", "2"]
MAIN = [
    ("effnet_finetune", ["--model", "efficientnet_b0", "--mode", "finetune",
                         "--unfreeze-blocks", "3", "--epochs", "12"]),
    ("mobilenet_finetune", ["--model", "mobilenet_v3", "--mode", "finetune", "--epochs", "12"]),
    ("effnet_feature", ["--model", "efficientnet_b0", "--mode", "feature", "--epochs", "10"]),
    ("simple_cnn", ["--model", "simple_cnn", "--epochs", "25", "--lr", "1e-3"]),
]
ABLATIONS = [
    ("effnet_noaug", ["--model", "efficientnet_b0", "--mode", "finetune", "--epochs", "12",
                      "--no-augment"]),
    ("effnet_sgd", ["--model", "efficientnet_b0", "--mode", "finetune", "--epochs", "12",
                    "--optimizer", "sgd", "--lr", "1e-2"]),
]
EVALUATE = ["effnet_finetune", "mobilenet_finetune", "effnet_feature", "simple_cnn",
            "effnet_noaug", "effnet_sgd"]


def step(name, fn):
    t = time.time()
    print(f"\n{'=' * 70}\n>>> {name}\n{'=' * 70}", flush=True)
    try:
        fn()
        print(f"<<< kész: {name} ({(time.time() - t) / 60:.1f} perc)", flush=True)
    except SystemExit:
        pass
    except Exception:
        traceback.print_exc()
        print(f"!!! HIBA: {name} – folytatom a következővel", flush=True)


def main():
    from src import baseline, compare, download_electrocom, evaluate, gradcam, prepare_data, train
    if not (RUNS.parent.parent / "data" / "raw" / "electrocom").exists():
        step("ElectroCom61 letöltés + kivágás", download_electrocom.main)
    step("adat-előkészítés", prepare_data.main)
    step("baseline", baseline.main)
    def train_all(exps):
        for run, args in exps:
            if (RUNS / run / "history.json").exists():
                print(f"--- {run}: már kész, kihagyom")
                continue
            step(f"tanítás: {run}", lambda a=args, r=run: train.main(a + COMMON + ["--run-name", r]))

    def evaluate_all():
        for run in EVALUATE:
            if (RUNS / run / "best.pt").exists() and not (RUNS / run / "metrics.json").exists():
                def ev(r=run):
                    sys.argv = ["evaluate", "--run", str(RUNS / r)]
                    evaluate.main()
                step(f"kiértékelés: {run}", ev)
        step("összehasonlítás", compare.main)

    def gc(extra):
        sys.argv = ["gradcam", "--run", str(RUNS / "effnet_finetune"), "--split", "test_own"] + extra
        gradcam.main()

    train_all(MAIN)
    evaluate_all()
    step("Grad-CAM hibák", lambda: gc(["--only-errors"]))
    step("Grad-CAM minta", lambda: gc([]))
    print("\nFŐ MODELLEK KÉSZ – most jönnek a kiegészítő kísérletek.", flush=True)
    train_all(ABLATIONS)
    evaluate_all()
    print("\nMINDEN KÉSZ.")


if __name__ == "__main__":
    main()
