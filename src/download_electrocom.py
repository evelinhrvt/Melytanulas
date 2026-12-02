"""ElectroCom61 letöltése (Mendeley Data, CC BY 4.0) és kivágás osztályozáshoz.

Forrás: https://data.mendeley.com/datasets/6scy6h8sjz
Az eredeti dataset objektumdetektálásra készült (YOLO formátum: kép + .txt
befoglaló dobozok). Itt minden dobozt kivágunk, és a minket érdeklő 6 osztályt
data/raw/electrocom/<osztály>/ mappába mentjük.

Futtatás:  python -m src.download_electrocom
Kimenet:   data/raw/electrocom_src/   – letöltött képek és címkék
           data/raw/electrocom/<osztály>/*.jpg – kivágott alkatrészek
           results/electrocom_mapping.json – melyik eredeti osztály hova került
"""
import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from src.config import DATA_RAW, RESULTS

API = "https://data.mendeley.com/public-api/datasets/6scy6h8sjz"
SRC = DATA_RAW / "electrocom_src"
OUT = DATA_RAW / "electrocom"
PAD = 0.08          # a doboz köré hagyott margó (arányban)
MIN_SIDE = 40       # ennél kisebb kivágást eldobunk


def get(url, timeout=60, tries=5):
    """Letöltés újrapróbálkozással (a szerver néha bontja a kapcsolatot)."""
    import time
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def map_class(name: str):
    """Eredeti ElectroCom osztálynév -> a mi 6 osztályunk egyike (vagy None)."""
    n = name.lower().replace("_", " ").replace("-", " ")
    if re.search(r"\b(led|photo|ldr|light|potentio|variable|trimmer|preset|thermistor|base|socket|bridge|igbt)", n):
        return None
    if "resistor" in n:
        return "resistor"
    if "capacitor" in n:
        return "capacitor"
    if "diode" in n or "zener" in n or "rectifier" in n:
        return "diode"
    if "inductor" in n or "coil" in n or "choke" in n:
        return "inductor"
    if "transistor" in n or "mosfet" in n or re.search(r"\b(bc\d{3}|2n\d{4}|tip\d+|irf\w+)\b", n):
        return "transistor"
    if re.search(r"\bic\b|\b555\b|timer|op ?amp|\blm\d+|\bl293|\buln|\bne\d+|\b74\w*\d|atmega|"
                 r"\bcd40", n):
        return "ic"
    return None


def download():
    print("Fájllista lekérése ...")
    meta = json.loads(get(API))
    files = meta["files"]
    print(f"  {len(files)} fájl a datasetben")
    SRC.mkdir(parents=True, exist_ok=True)

    def fetch(f):
        name = f["filename"]
        # azonos fájlnév több mappában is lehet -> a fájl azonosítóját is beletesszük
        dst = SRC / name  # a képek és a címkék külön mappában vannak, de a nevük egyedi
        if dst.exists() and dst.stat().st_size == f["size"]:
            return
        dst.write_bytes(get(f["content_details"]["download_url"]))

    wanted = [f for f in files if f["filename"].lower().endswith((".jpg", ".jpeg", ".png", ".txt"))
              or f["filename"] == "data.yaml"]
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for _ in ex.map(fetch, wanted):
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{len(wanted)} letöltve", flush=True)
    print("Letöltés kész.")


def class_names():
    text = (SRC / "data.yaml").read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
    if m:
        return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    # lista formátum:  names:\n  0: foo  vagy  - foo
    names = re.findall(r"^\s*(?:\d+\s*:|-)\s*['\"]?([^'\"\n]+)", text.split("names", 1)[1], re.M)
    return [n.strip() for n in names]


def crop():
    names = class_names()
    mapping = {n: map_class(n) for n in names}
    counts = Counter()
    for c in ["capacitor", "diode", "ic", "inductor", "resistor", "transistor"]:
        (OUT / c).mkdir(parents=True, exist_ok=True)
    for lbl in sorted(SRC.glob("*.txt")):
        if lbl.name.startswith("README"):
            continue
        img_path = next((lbl.with_suffix(e) for e in (".jpg", ".jpeg", ".png")
                         if lbl.with_suffix(e).exists()), None)
        if img_path is None:
            continue
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        W, H = img.size
        for i, line in enumerate(lbl.read_text().split("\n")):
            parts = line.split()
            if len(parts) < 5:
                continue
            k = int(float(parts[0]))
            if k >= len(names) or mapping[names[k]] is None:
                continue
            cx, cy, w, h = map(float, parts[1:5])
            x0 = (cx - w / 2 - w * PAD) * W
            x1 = (cx + w / 2 + w * PAD) * W
            y0 = (cy - h / 2 - h * PAD) * H
            y1 = (cy + h / 2 + h * PAD) * H
            box = (max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1)))
            if min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE:
                continue
            c = mapping[names[k]]
            img.crop(box).save(OUT / c / f"{img_path.stem}_{i}.jpg", quality=92)
            counts[c] += 1
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "electrocom_mapping.json").write_text(json.dumps(
        {"classes": mapping, "crops": dict(counts)}, indent=2, ensure_ascii=False))
    print("\nOsztály-hozzárendelés:")
    for n, c in mapping.items():
        print(f"  {n:35s} -> {c or '-'}")
    print("\nKivágott képek:", dict(counts))


def main():
    download()
    crop()


if __name__ == "__main__":
    main()
