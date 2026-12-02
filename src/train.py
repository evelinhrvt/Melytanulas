"""Egy tanítási kísérlet futtatása.

A tesztszetteket ez a szkript NEM látja: a modellválasztás (legjobb epoch,
early stopping) kizárólag a validációs szet alapján történik.

Példák:
  python -m src.train --model simple_cnn --epochs 40 --lr 1e-3
  python -m src.train --model efficientnet_b0 --mode feature --epochs 15
  python -m src.train --model efficientnet_b0 --mode finetune --unfreeze-blocks 3
  python -m src.train --model mobilenet_v3 --mode finetune --optimizer sgd --lr 1e-2

Kimenet: results/runs/<run_name>/ (best.pt, history.json, learning_curve.png,
config.json) + egy sor a results/experiments.csv-ben.
"""
import argparse
import csv
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.config import CLASSES, RESULTS, RUNS
from src.dataset import class_weights, make_loaders
from src.models import MODEL_NAMES, build_model, count_params
from src.utils import get_device, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Alkatrész-osztályozó tanítása")
    p.add_argument("--model", choices=MODEL_NAMES, default="efficientnet_b0")
    p.add_argument("--mode", choices=["feature", "finetune", "full"], default="finetune",
                   help="transfer learning mód (simple_cnn-nél nincs hatása)")
    p.add_argument("--unfreeze-blocks", type=int, default=3)
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1,
                   help="a felengedett backbone-rétegek lr-szorzója (finetune/full)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--scheduler", choices=["none", "cosine", "plateau"], default="cosine")
    p.add_argument("--patience", type=int, default=7, help="early stopping (0 = ki)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--no-bn", action="store_true", help="simple_cnn BatchNorm nélkül")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    return p.parse_args(argv)


def make_optimizer(model, args):
    head, backbone = [], []
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        is_backbone = name.startswith("features") and args.model != "simple_cnn"
        (backbone if is_backbone else head).append(prm)
    groups = [{"params": head, "lr": args.lr}]
    if backbone:  # a már jól tanult rétegeket óvatosabban mozdítjuk
        groups.append({"params": backbone, "lr": args.lr * args.backbone_lr_mult})
    if args.optimizer == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, nesterov=True,
                               weight_decay=args.weight_decay)
    if args.optimizer == "adam":
        return torch.optim.Adam(groups, weight_decay=args.weight_decay)
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    losses, preds, targets = [], [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            losses.append(loss.item() * len(y))
            preds.append(out.argmax(1).cpu())
            targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {"loss": float(np.sum(losses) / len(targets)),
            "acc": float((preds == targets).mean()),
            "macro_f1": float(f1_score(targets, preds, average="macro",
                                       labels=list(range(len(CLASSES))), zero_division=0))}


def plot_history(hist, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, len(hist["train"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, lab in [(axes[0], "loss", "loss"), (axes[1], "macro_f1", "macro F1")]:
        ax.plot(ep, [h[key] for h in hist["train"]], label="train")
        ax.plot(ep, [h[key] for h in hist["val"]], label="validation")
        ax.axvline(hist["best_epoch"], ls="--", c="gray", lw=1, label="legjobb epoch")
        ax.set_xlabel("epoch")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    run_name = args.run_name or (
        f"{args.model}" + ("" if args.model == "simple_cnn" else f"_{args.mode}")
        + f"_{args.optimizer}_lr{args.lr:g}" + ("_noaug" if args.no_augment else "")
        + f"_{datetime.now():%m%d-%H%M}")
    run_dir = RUNS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders, df = make_loaders(args.batch_size, augment=not args.no_augment,
                               num_workers=args.num_workers, splits=["train", "val"])
    model = build_model(args.model, len(CLASSES), mode=args.mode,
                        unfreeze_blocks=args.unfreeze_blocks, dropout=args.dropout,
                        use_bn=not args.no_bn).to(device)
    total, trainable = count_params(model)
    print(f"Eszköz: {device} | paraméterek: {total:,} (tanítható: {trainable:,})")

    weights = None if args.no_class_weights else class_weights(df).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(model, args)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3,
                                                               patience=3)
    else:
        scheduler = None
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    config = vars(args) | {"run_name": run_name, "device": str(device),
                           "params_total": total, "params_trainable": trainable,
                           "class_weights": None if weights is None else weights.tolist(),
                           "loss": "CrossEntropyLoss"}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    hist = {"train": [], "val": [], "best_epoch": 0}
    best_f1, bad_epochs, t0 = -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        va = run_epoch(model, loaders["val"], criterion, device)
        hist["train"].append(tr)
        hist["val"].append(va)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(va["loss"])
        elif scheduler is not None:
            scheduler.step()

        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, bad_epochs, hist["best_epoch"] = va["macro_f1"], 0, epoch
            torch.save({"state_dict": model.state_dict(), "args": vars(args),
                        "classes": CLASSES, "epoch": epoch, "val": va}, run_dir / "best.pt")
        else:
            bad_epochs += 1
        print(f"[{epoch:3d}/{args.epochs}] train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} F1 {va['macro_f1']:.3f}"
              + ("  *" if improved else ""))
        if args.patience and bad_epochs >= args.patience:
            print(f"Early stopping: {args.patience} epoch óta nincs javulás.")
            break

    minutes = (time.time() - t0) / 60
    hist["minutes"] = minutes
    (run_dir / "history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, run_dir / "learning_curve.png", run_name)

    best = hist["val"][hist["best_epoch"] - 1]
    gap = hist["train"][hist["best_epoch"] - 1]["acc"] - best["acc"]
    row = {"run": run_name, "model": args.model,
           "mode": "-" if args.model == "simple_cnn" else args.mode,
           "optimizer": args.optimizer, "lr": args.lr, "batch": args.batch_size,
           "augment": not args.no_augment, "class_weights": not args.no_class_weights,
           "dropout": args.dropout, "epochs_run": len(hist["train"]),
           "best_epoch": hist["best_epoch"], "val_acc": round(best["acc"], 4),
           "val_macro_f1": round(best["macro_f1"], 4), "train_val_acc_gap": round(gap, 4),
           "params_trainable": trainable, "minutes": round(minutes, 1)}
    exp = RESULTS / "experiments.csv"
    new = not exp.exists()
    with exp.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\nLegjobb val macro F1: {best['macro_f1']:.3f} (epoch {hist['best_epoch']}), "
          f"{minutes:.1f} perc -> {run_dir}")


if __name__ == "__main__":
    main()
