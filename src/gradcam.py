"""Grad-CAM: hova "nézett" a modell a döntésnél.

Az utolsó konvolúciós réteg aktivációit a jósolt osztály gradiensével
súlyozzuk; a kapott hőtérkép megmutatja, az alkatrész vagy a háttér
befolyásolta-e a döntést.

Futtatás:  python -m src.gradcam --run results/runs/<run> --split test_own --n 12
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import CLASS_TO_IDX, CLASSES, DATA_PROCESSED, FIGURES
from src.dataset import get_transform, load_splits
from src.models import gradcam_layer
from src.utils import get_device, load_checkpoint


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        layer.register_forward_hook(self._save_act)

    def _save_act(self, _m, _i, out):
        self.acts = out.detach()
        if out.requires_grad:  # a gradienst közvetlenül a kimeneti tenzoron fogjuk meg
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad.detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        x = x.clone().requires_grad_(True)  # a befagyasztott backbone-on is legyen gradiens
        logits = self.model(x)
        probs = logits.softmax(1)[0]
        idx = int(probs.argmax()) if class_idx is None else class_idx
        logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx, probs.detach().cpu().numpy()


def overlay(img: Image.Image, cam: np.ndarray, alpha=0.45) -> Image.Image:
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.asarray(img.convert("RGB").resize(cam.shape[::-1]), dtype=np.float32) / 255
    mix = (1 - alpha) * base + alpha * heat
    return Image.fromarray((mix * 255).astype(np.uint8))


def build_cam(run_dir, device=None):
    device = device or get_device()
    model, ckpt = load_checkpoint(Path(run_dir) / "best.pt", device)
    return GradCAM(model, gradcam_layer(model, ckpt["args"]["model"])), device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="test_own")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--only-errors", action="store_true", help="csak a hibás jóslatok")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam, device = build_cam(args.run)
    tf = get_transform(train=False)
    df = load_splits()
    df = df[df.split == args.split].sample(frac=1, random_state=0)

    items = []
    for _, r in df.iterrows():
        img = Image.open(DATA_PROCESSED / r.path).convert("RGB")
        heat, pred, probs = cam(tf(img).unsqueeze(0).to(device))
        true = CLASS_TO_IDX[r.label]
        if args.only_errors and pred == true:
            continue
        items.append((img, heat, true, pred, probs[pred]))
        if len(items) >= args.n:
            break
    if not items:
        raise SystemExit("Nincs megjeleníthető kép ebben a szettben.")

    cols = 4
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (img, heat, t, pr, pp) in zip(np.atleast_1d(axes).flat, items):
        ax.imshow(overlay(img, heat))
        ax.set_title(f"valódi: {CLASSES[t]}\njósolt: {CLASSES[pr]} ({pp:.0%})", fontsize=9,
                     color="black" if t == pr else "crimson")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / (f"gradcam_{Path(args.run).name}_{args.split}"
                     + ("_errors" if args.only_errors else "") + ".png")
    fig.savefig(out, dpi=150)
    print(f"Mentve: {out}")


if __name__ == "__main__":
    main()
