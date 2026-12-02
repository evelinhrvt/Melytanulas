"""Demó-alkalmazás: fotó -> alkatrész típusa + Grad-CAM hőtérkép.

Futtatás (a projekt gyökeréből):
  python -m app.app --run results/runs/<legjobb_run>
majd böngészőben: http://127.0.0.1:7860
"""
import argparse

import gradio as gr
from PIL import Image

from src.config import CLASSES
from src.dataset import get_transform
from src.gradcam import build_cam, overlay
from src.preprocess import to_square

HU = {"capacitor": "kondenzátor", "diode": "dióda", "ic": "IC (integrált áramkör)",
      "inductor": "induktivitás", "resistor": "ellenállás", "transistor": "tranzisztor"}
CONF_THRESHOLD = 0.6   # e alatt "bizonytalan" – lásd confidence_gate a metrics.json-ban


def make_predict(run_dir):
    cam, device = build_cam(run_dir)
    tf = get_transform(train=False)

    def predict(img: Image.Image):
        if img is None:
            return None, None, ""
        sq = to_square(img)                       # ugyanaz, mint tanításkor
        heat, idx, probs = cam(tf(sq).unsqueeze(0).to(device))
        label = {HU[c]: float(p) for c, p in zip(CLASSES, probs)}
        top = probs[idx]
        if top < CONF_THRESHOLD:
            msg = (f"Bizonytalan jóslat ({top:.0%}). Próbáld egyszínű háttér előtt, "
                   f"közelebbről, jó fényben – vagy lehet, hogy nem a 6 osztály egyike.")
        else:
            msg = f"Valószínűleg **{HU[CLASSES[idx]]}** ({top:.0%})."
        return label, overlay(sq, heat), msg

    return predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--share", action="store_true", help="nyilvános link (pl. Colabból)")
    args = p.parse_args()

    predict = make_predict(args.run)
    with gr.Blocks(title="Alkatrész-felismerő") as demo:
        gr.Markdown("## Elektronikai alkatrész-felismerő\nTölts fel egy fotót egyetlen "
                    "alkatrészről, vagy fotózz a kamerával.")
        with gr.Row():
            inp = gr.Image(type="pil", sources=["upload", "webcam"], label="Kép")
            with gr.Column():
                out_label = gr.Label(num_top_classes=3, label="Jóslat")
                out_msg = gr.Markdown()
                out_cam = gr.Image(label="Grad-CAM: erre figyelt a modell")
        inp.change(predict, inp, [out_label, out_cam, out_msg])
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
