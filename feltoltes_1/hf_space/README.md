---
title: Alkatrész-felismerő
emoji: 🔌
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-4.0
short_description: Elektronikai alkatrész felismerése fotóról (CNN + Grad-CAM)
---

# Elektronikai alkatrész-felismerő

Képosztályozó demó: egy fotóról, amelyen egyetlen furatszerelt alkatrész látható,
megmondja annak típusát (kondenzátor, dióda, IC, induktivitás, ellenállás, tranzisztor),
és Grad-CAM hőtérképen mutatja, hova figyelt a modell.

- Modell: EfficientNet-B0 (ImageNet), finomhangolva
- Tanítóadat: [ElectroCom61](https://data.mendeley.com/datasets/6scy6h8sjz) (CC BY 4.0, kivágott alkatrészek)
  és [ParsaVictor/pcb-component-classifier](https://huggingface.co/datasets/ParsaVictor/pcb-component-classifier)
- Eredmény: validáció macro F1 0,98; saját, telefonnal készült fotókon 0,50

Mély tanulás féléves projekt – Neumann János Egyetem, GAMF Kar, 2026.
