"""Képelőfeldolgozás, amit az adat-előkészítés ÉS a demó-app is használ.

Fontos, hogy a tanításkor és a használatkor ugyanaz az előfeldolgozás fusson,
különben a modell más eloszlású képeket kap élesben, mint tanításkor.
"""
import numpy as np
from PIL import Image, ImageOps

from src.config import IMG_SIZE


def border_color(img: Image.Image):
    """A kép szélének medián színe – ezzel töltjük ki a négyzetre egészítést."""
    a = np.asarray(img.convert("RGB"))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0)
    return tuple(int(v) for v in np.median(border, axis=0))


def to_square(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Arányt megtartó átméretezés + kitöltés négyzetre.

    Nem vágunk bele a képbe (center crop helyett padding), mert a hosszúkás
    alkatrészeknél (ellenállás, dióda) a vágás levágná a lényeges részt.
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.pad(img, (size, size), method=Image.BICUBIC, color=border_color(img))
