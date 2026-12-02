import random

import numpy as np
import torch

from src.config import CLASSES
from src.models import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device=None):
    """Elmentett modell visszatöltése (a checkpoint tartalmazza a felépítést is)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = build_model(a["model"], len(CLASSES), mode=a["mode"],
                        unfreeze_blocks=a["unfreeze_blocks"], dropout=a["dropout"],
                        pretrained=False, use_bn=not a.get("no_bn", False))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
