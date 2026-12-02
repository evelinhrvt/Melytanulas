"""A nyilvános dataset letöltése a Hugging Face-ről.

Forrás: https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier
Két archívum: train.zip és holdout.zip -> data/raw/public/train és /holdout

Futtatás:  python -m src.download_data
"""
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.config import DATA_PUBLIC

REPO_ID = "ParsaVictor/pcb-component-classifier"


def safe_extract(zip_path: str, target: Path):
    """Kicsomagolás úgy, hogy az archívum ne írhasson a célmappán kívülre."""
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            dest = (target / member.filename).resolve()
            if not str(dest).startswith(str(target)):
                raise RuntimeError(f"Gyanús útvonal az archívumban: {member.filename}")
        zf.extractall(target)


def main():
    for split in ["train", "holdout"]:
        print(f"Letöltés: {split}.zip ...")
        zip_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                                   filename=f"{split}.zip")
        out = DATA_PUBLIC / split
        out.mkdir(parents=True, exist_ok=True)
        safe_extract(zip_path, out)
        n = sum(1 for p in out.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        print(f"  -> {out}  ({n} kép)")


if __name__ == "__main__":
    main()
