# Automatic Resistance Estimation from Color Images of Resistors

Pattern Recognition Systems project (UTCN). Milestone: **design and implementation**.

- `documentation.pdf` / `.tex`: the report. Section 3 covers the chosen solution, the block diagram,
  the implementation flow, the functionalities of the modules, the algorithms and the application usage.
- `design_implementation_slides.pptx`: the presentation (8 slides + 3 hidden backups);
  `design_implementation_talk.md`: what to say per slide and likely questions.
- `read_data.py`: the first implemented module. It reads the dataset and turns each file name into a
  resistance value and its band colors.

## Run

Python 3 is enough for `read_data.py` (no extra libraries).

1. Download the Roboflow **Resistor_value** dataset, version 3 "Only four band resistors", in the
   **COCO Segmentation** format: <https://universe.roboflow.com/asfandyar-khan-sioha/resistor_value/dataset/3>
   (free account), and unzip it into `data/roboflow_v3/`.
2. `python read_data.py data/roboflow_v3`

```
train 357 photos, 51 values, image size (1280, 720)
  4B-82R-T5-3       82.0 ohm  expected: gray, red, black, gold   labeled boxes: black, gold, grey, red
  4B-22K-T5-9   22,000.0 ohm  expected: red, red, orange, gold   labeled boxes: gold, orange, red, red
  4B-12K-T5-3   12,000.0 ohm  expected: brown, red, orange, gold   labeled boxes: brown, gold, orange, red
valid 102 photos, 51 values, image size (1280, 720)
test  51 photos, 51 values, image size (1280, 720)
```

Build the report: `pdflatex documentation.tex` (twice).
