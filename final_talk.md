# Final presentation: talk script, demo and cheat sheet

Deck: `final_slides.pptx` (13 slides + 4 hidden backups). About 10 minutes plus the demo.
Do not read the slides. Say the line, point at the picture.

## Before class (10 minutes, the day before)

1. Copy the project folder with `data/roboflow_v3/` to the laptop you present from.
2. Run once, so the model is trained and saved (the first run takes about a minute):
   `python predict.py data/roboflow_v3/test/4B-100K-T5-3_jpg.rf.aa4baf66c44bd78470da3ed7cec440e0.jpg`
3. Pick 3 demo photos and test them. Good ones: `4B-100K-T5-3`, `4B-15K-T5-4`, `4B-1K-T5-4` (all read right),
   and `4B-18R-T5-8` (shows "unreliable"). Keep the command in a text file to paste.
4. Open `final_slides.pptx` and `documentation.pdf`. Hidden backups: type the number and Enter (14, 15, 16, 17).

## Timing

| # | Slide | Time |
| --- | --- | --- |
| 1 | Title | 0:15 |
| 2 | Objectives | 0:30 |
| 3 | Block diagram | 0:50 |
| 4 | Dataset and split | 0:40 |
| 5 | Flowchart | 0:35 |
| 6 | Choosing the four bands | 0:50 |
| 7 | Five scripts | 0:25 |
| 8 | Results | 0:50 |
| 9 | Examples | 0:40 |
| 10 | PCA and confusion matrix | 0:40 |
| 11 | Demo (run it live) | 1:30 |
| 12 | Conclusions | 0:40 |
| 13 | Sources (stays up for questions) | - |

## What to say

**1 Title.** "My project reads the value of a resistor from a color photo. Today: the method, the results and a demo."

**2 Objectives.** "Photo in, ohms out: yellow, violet, red, gold is 47 times 10 squared, 4.7 kilo-ohms. Five objectives: review, pipeline, compare two classifiers in two color spaces, PCA, and evaluation."

**3 Block diagram.** "Two flows share the same image stages: locate the resistor, align it, find the bands, measure the colors. Training learns the colors from labeled examples; inference uses the saved model and computes the value. Same code in both, so we train on exactly what we predict on."

**4 Dataset.** "Resistor_value from Roboflow: 510 close-ups, 51 values, one labeled box per band, value in the file name. We split by value, because many photos show the same resistor; ten values are a final test the model never trains on."

**5 Flowchart.** "For every photo: if we find fewer than four band candidates we say 'unreliable' instead of guessing. Gold is always the last band, so if it comes first we read the other way."

**6 Choosing the bands.** "The band finder keeps up to seven candidates, so 90% of the real bands are among them. The classifier scores each candidate for every color and for 'none', meaning end cap, glare or wire. Then we pick the four that form the most likely valid code. Each idea stayed only if cross-validation improved: 57.8, 60.2, 63.2 percent."

**7 Scripts.** "Five files: read the data, the pipeline, training and evaluation, the plots, and the demo."

**8 Results.** "On the ten held-out values, 65 of 100 resistors are read correctly and 92% of their band colors. SVM beats k-NN by one or two points; HSV and CIELAB are about equal. Honestly: the test set was used twice; the first version scored 58."

**9 Examples.** "Eight random held-out photos: six right. Both misses start at the mask, which caught half the resistor and the wire, so the real bands were never candidates. The colors are rarely the problem."

**10 PCA and confusion.** "PCA squashes the three color numbers to two and keeps 87% of the spread: red and orange overlap, black, brown and gray are close, gold spreads with the light. The biggest errors are gold and brown."

**11 Demo.** Run it: `python predict.py <photo>`. "Value and band colors. And here a photo where it says 'unreliable' instead of guessing." If it gets one wrong, say: "that is the 35% we talked about; it is usually the mask."

**12 Conclusions.** "A classical, explainable pipeline reads 65% of unseen resistors and over 90% of the colors. The limit is finding the bands. Next: a better mask, a learned band detector, our own photos, five-band resistors. Thank you."

## Cheat sheet: the numbers

| What | Number |
| --- | --- |
| Data | 510 photos, 51 values, 2,040 labeled bands |
| Final test | 10 values, 100 photos: **65/100 resistors, 92% bands** (CIELAB + SVM) |
| CV, all photos, whole resistor | CIELAB k-NN 63, CIELAB SVM 64, HSV k-NN 63, HSV SVM 65 (%) |
| CV, band colors | 87-89% |
| Colors from the labeled boxes only | 92% (CIELAB + SVM) |
| Bands among the 7 candidates | 90%; 373 of 510 photos have all four |
| Improvements (CV, training values) | 57.8 → 60.2 → 63.2% |
| Labels disagree with file name | 33 of 510 photos |
| PCA keeps | 87% of the variance |

## Likely questions

| Question | Short answer |
| --- | --- |
| Why not deep learning? | It needs much more data, and the course is about classical pattern recognition; here every step can be explained. Recent deep systems report 85-90% on their own test sets, so the gap is the band finder. |
| How do you find the resistor? | The body is pinkish-tan and the backgrounds are gray, green or blue: threshold the warmth (2a + b in CIELAB) with Otsu, remove wires with an opening, keep the central blob. On wood, which is warm too, use the difference from a median-filtered background instead. |
| How do you align it? | The minimum-area rectangle around the mask (`cv2.minAreaRect`) gives the angle; rotate so the long side is horizontal. |
| How do you find the bands? | For each column along the body: how different its color is from the body color. Peaks are band candidates. |
| What is the 'none' class? | Candidates that fall in no labeled box (end caps, glare, wires) are labeled 'none', so the classifier learns to reject them. |
| Why relative to the body? | Light changes the band and the body the same way; the difference is more stable. It helps gold vs brown. |
| Why group the split by value? | Photos of the same value look nearly identical; a random split would inflate the accuracy. |
| Why is band accuracy 92% but resistor 65%? | A resistor needs all four bands found and named; 0.92 to the fourth power is about 0.72, and finding the bands loses more. |
| k-NN vs SVM? | k-NN: the 5 nearest labeled examples vote (the backup slide draws k = 3 only as a picture). SVM: the boundary with the widest gap. SVM is 1-2 points better. |
| What does PCA show? | Which colors overlap before training: red/orange, black/brown/gray; gold spreads. |
| What does the test set "used twice" mean? | The first version was scored on it (58); the two improvements were chosen with cross-validation on the training values only, then scored again (65). So 65 is slightly optimistic. |
| Would it work on my phone photo? | Only if it looks like the dataset: one 4-band resistor, close up, plain background. Not tested on our own photos yet. |
