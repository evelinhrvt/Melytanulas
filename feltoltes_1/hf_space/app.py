"""Elektronikai alkatrész-felismerő – Hugging Face Spaces demó.

Fotó egyetlen furatszerelt alkatrészről -> típus (6 osztály) + Grad-CAM hőtérkép.
Modell: EfficientNet-B0, ImageNet-ről finomhangolva (model/best.pt).
"""
import gradio as gr
from PIL import Image

from src.config import CLASSES
from src.dataset import get_transform
from src.gradcam import build_cam, overlay
from src.preprocess import to_square

HU = {"capacitor": "kondenzátor", "diode": "dióda", "ic": "IC (integrált áramkör)",
      "inductor": "induktivitás", "resistor": "ellenállás", "transistor": "tranzisztor"}
CONF_THRESHOLD = 0.6

cam, device = build_cam("model")
tf = get_transform(train=False)


def predict(img: Image.Image):
    if img is None:
        return None, None, ""
    sq = to_square(img)
    heat, idx, probs = cam(tf(sq).unsqueeze(0).to(device))
    label = {HU[c]: float(p) for c, p in zip(CLASSES, probs)}
    top = probs[idx]
    if top < CONF_THRESHOLD:
        msg = (f"Bizonytalan jóslat ({top:.0%}). Próbáld egyszínű háttér előtt, közelebbről, "
               f"jó fényben – vagy lehet, hogy nem a 6 osztály egyike.")
    else:
        msg = f"Valószínűleg **{HU[CLASSES[idx]]}** ({top:.0%})."
    return label, overlay(sq, heat), msg


ABOUT = """
**Mit tud:** egy fotóról, amelyen *egyetlen* furatszerelt alkatrész van, megmondja a típusát:
kondenzátor, dióda, IC, induktivitás, ellenállás vagy tranzisztor. A hőtérkép (Grad-CAM)
megmutatja, a kép melyik részére figyelt a modell.

**Ismert korlátok:** több alkatrész egy képen összezavarja; toroid tekercset és fémtokos
tranzisztort ritkán ismer fel (a tanítóadatban nem szerepelt); a 6 osztályon kívüli tárgyra
is a 6 egyikét mondja. A saját fotókon mért macro F1: 0,50.

Mély tanulás féléves projekt – Neumann János Egyetem, GAMF Kar.
Tanítóadat: [ElectroCom61](https://data.mendeley.com/datasets/6scy6h8sjz) (CC BY 4.0) és
[pcb-component-classifier](https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier).
"""

with gr.Blocks(title="Alkatrész-felismerő") as demo:
    gr.Markdown("## Elektronikai alkatrész-felismerő\nTölts fel egy fotót egyetlen alkatrészről, "
                "vagy fotózz a kamerával.")
    with gr.Row():
        inp = gr.Image(type="pil", sources=["upload", "webcam"], label="Kép")
        with gr.Column():
            out_label = gr.Label(num_top_classes=3, label="Jóslat")
            out_msg = gr.Markdown()
            out_cam = gr.Image(label="Grad-CAM: erre figyelt a modell", height=380)
    inp.change(predict, inp, [out_label, out_cam, out_msg])
    with gr.Accordion("A projektről", open=False):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
