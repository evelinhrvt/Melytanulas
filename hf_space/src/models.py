"""A vizsgált neurális modellek.

  simple_cnn       – saját, nulláról tanított CNN (4 konvolúciós blokk)
  efficientnet_b0  – ImageNet-en előtanított, transfer learning
  mobilenet_v3     – ImageNet-en előtanított, kisebb/gyorsabb, transfer learning

Transfer learning módok (--mode):
  feature   – a teljes backbone befagyasztva, csak az új osztályozó fej tanul
  finetune  – az utolsó N backbone-blokk is tanul (--unfreeze-blocks)
  full      – minden réteg tanul
"""
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["simple_cnn", "efficientnet_b0", "mobilenet_v3"]


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """224 -> 112 -> 56 -> 28 -> 14 térbeli felbontás, 32..256 csatorna."""

    def __init__(self, num_classes, dropout=0.3, use_bn=True):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        blocks = [conv_block(a, b) for a, b in zip(chans[:-1], chans[1:])]
        if not use_bn:  # ablációhoz: BatchNorm nélkül
            for b in blocks:
                for i, m in enumerate(b):
                    if isinstance(m, nn.BatchNorm2d):
                        b[i] = nn.Identity()
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(256, num_classes))
        self._init_weights()

    def _init_weights(self):
        # He (Kaiming) inicializálás ReLU-hoz
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def _set_trainable(backbone: nn.Sequential, mode: str, unfreeze_blocks: int):
    for p in backbone.parameters():
        p.requires_grad = (mode == "full")
    if mode == "finetune":
        for block in list(backbone.children())[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True


def build_model(name, num_classes, mode="finetune", unfreeze_blocks=3, dropout=0.3,
                pretrained=True, use_bn=True):
    if name == "simple_cnn":
        return SimpleCNN(num_classes, dropout=dropout, use_bn=use_bn)

    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout),
                                     nn.Linear(m.classifier[1].in_features, num_classes))
    elif name == "mobilenet_v3":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[2] = nn.Dropout(dropout)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Ismeretlen modell: {name}")

    _set_trainable(m.features, mode, unfreeze_blocks)
    return m


def gradcam_layer(model, name):
    """Az utolsó konvolúciós réteg(csoport), amin a Grad-CAM-et számoljuk."""
    return model.features[-1]


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
