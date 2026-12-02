# Automatic Resistance Estimation from Color Images of Resistors

Pattern Recognition Systems project (UTCN). A photo of a 4-band resistor goes in, its resistance comes out.
Classical pipeline plus a small trained classifier: locate and segment the resistor, align it, find the bands,
classify each band color (k-NN or SVM, in HSV or CIELAB), compute the value.

```
python predict.py photo.jpg
4B-15K-T5-4:  15 kΩ  ±5%   (bands: brown, green, orange, gold)
```

## Results

All numbers use 5-fold cross-validation grouped by resistor value (photos of one value are never on both sides),
except the final test.

| Measure | CIELAB k-NN | CIELAB SVM | HSV k-NN | HSV SVM |
| --- | --- | --- | --- | --- |
| Band color, labeled boxes (2,040 bands) | 90% | 92% | 86% | 88% |
| Band color, detected bands (1,835) | 88% | 89% | 87% | 89% |
| Whole resistor, all 510 photos | 63% | 64% | 63% | 65% |

- **Final test:** 10 of the 51 values (100 photos) were set aside; CIELAB + SVM (best by CV on the other 41 values):
  band accuracy 92%, **whole resistor 65 of 100**. The test set was used twice: the first version scored 58 of 100,
  and the two changes since were chosen by cross-validation on the training values only.
- **How:** stages 1-3 keep 7 band candidates; the classifier also learns a "none" class (end caps, glare, wires);
  colors are also measured relative to the body color; the 4 bands that form the most likely valid code are chosen.
- **Stages 1-3** (no training): 90% of the labeled bands are among the candidates (1,835 of 2,040); 373 of 510 photos have all four.
- The weak part is still finding the bands, not the colors. The stage 1-3 settings were tuned by eye on some of the
  photos, so treat the numbers as a first estimate.
- The labels are human-made: the labeled colors disagree with the file name in 33 of 510 photos.

![PCA of band colors](figures/pca_bands.png)
![Confusion matrix](figures/confusion_matrix.png)

## Data

Roboflow **Resistor_value**, version 3 "Only four band resistors" (Asfandyar Khan, 2023, MIT license):
510 close-up photos, 51 values, one labeled box and color per band, the value in the file name (`4B-4R3-T5-7` = 4.3 Ω).
Download it as **COCO Segmentation** from
<https://universe.roboflow.com/asfandyar-khan-sioha/resistor_value/dataset/3> (free account) and unzip it into
`data/roboflow_v3/` (folders `train/`, `valid/`, `test/`). The data is not in this repository.

## How to run

Python 3 with `opencv-python numpy scipy scikit-learn matplotlib`. Run from this folder.

| File | Command | What it does |
| --- | --- | --- |
| `read_data.py` | `python read_data.py data/roboflow_v3` | Counts photos, turns file names into values and band colors |
| `pipeline.py` | (imported) | Stages 1-3 (body mask, alignment, band candidates), band colors, choice of the 4 bands and value |
| `train_eval.py` | `python train_eval.py` | Runs the pipeline on all photos (cached in `features.pkl`), 4 variants with grouped CV, final test |
| `pca_plot.py` | `python pca_plot.py` | PCA plot and confusion matrix (in `figures/`) |
| `predict.py` | `python predict.py photo.jpg` | Demo; the first run trains and saves `model.pkl` |

`experiments/` holds earlier scripts that made figures for the report and slides (run them from `figures/`),
the first prototype on the ResistorNet dataset (`locate_demo.py`), and the band-color test on the labeled boxes
(`roboflow_band_classify.py`).

## Documents

- `documentation.tex` / `.pdf`: the report (8 pages). Build with `pdflatex documentation.tex` (twice).
- `final_slides.pptx`: the final presentation (13 slides + 4 hidden backups); `final_talk.md`: what to say, the demo steps, the numbers and likely questions.
- `design_slides_short.pptx` and `design_slides.pptx`: the earlier design presentation; `talk_script.md`: its talk script.
