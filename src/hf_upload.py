"""A hf_space/ mappa feltöltése a Hugging Face Space-be.

Előtte egyszer be kell jelentkezni (PyCharm Terminal):  hf auth login
Futtatás:  python -m src.hf_upload
"""
from huggingface_hub import HfApi

from src.config import ROOT

REPO_ID = "evelinhrvt/alkatresz-felismero"


def main():
    api = HfApi()
    user = api.whoami()["name"]
    print(f"Bejelentkezve: {user}")
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="space",
        folder_path=str(ROOT / "hf_space"),
        commit_message="Alkatrész-felismerő demó feltöltése",
        delete_patterns=["index.html", "style.css"],  # a Static sablon fájljai
    )
    print(f"Kész: https://huggingface.co/spaces/{REPO_ID}")


if __name__ == "__main__":
    main()
