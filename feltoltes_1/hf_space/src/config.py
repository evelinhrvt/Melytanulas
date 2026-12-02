"""Közös beállítások: útvonalak, osztályok, képméret."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PUBLIC = DATA_RAW / "public"      # letöltött Hugging Face dataset
DATA_OWN = DATA_RAW / "own"            # saját fotók: data/raw/own/<osztály>/*.jpg
DATA_PROCESSED = ROOT / "data" / "processed"
SPLITS_CSV = DATA_PROCESSED / "splits.csv"

RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
FIGURES = RESULTS / "figures"

CLASSES = ["capacitor", "diode", "ic", "inductor", "resistor", "transistor"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMG_SIZE = 224
SEED = 42

# ImageNet statisztikák (az előtanított modellek ezzel tanultak)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# A nyilvános dataset fájlnevei pl. "resistors_12.png" – ezeket egységesítjük
_ALIASES = {
    "capacitor": "capacitor", "capacitors": "capacitor", "cap": "capacitor",
    "diode": "diode", "diodes": "diode",
    "ic": "ic", "ics": "ic", "integrated_circuit": "ic", "chip": "ic",
    "inductor": "inductor", "inductors": "inductor", "coil": "inductor",
    "resistor": "resistor", "resistors": "resistor",
    "transistor": "transistor", "transistors": "transistor",
}


def normalize_label(name: str):
    """'Resistors_017' -> 'resistor'. Ismeretlen címkénél None."""
    key = name.lower().strip()
    key = re.sub(r"[\s\-]+", "_", key)
    key = re.sub(r"_?\d+$", "", key)   # sorszám levágása
    return _ALIASES.get(key)
