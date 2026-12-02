# Talk script: design and implementation (8 slides, about 6 minutes)

Deck: `design_implementation_slides.pptx`. Hidden backups (type the number and press Enter): 9 PCA, 10 k-NN vs SVM, 11 HSV vs CIELAB.
Do not read the slides: say the line, point at the picture.

| # | Slide | Time |
| --- | --- | --- |
| 1 | Title | 0:15 |
| 2 | Objectives | 0:30 |
| 3 | Chosen solution | 0:40 |
| 4 | Block diagram | 1:00 |
| 5 | Flowchart | 0:40 |
| 6 | Implementation flow (modules) | 0:45 |
| 7 | First code: `read_data.py` | 1:00 |
| 8 | How to run it | 0:40 |

**1 Title.** "My project reads the value of a resistor from a color photo. Today: the design and the first implemented module."

**2 Objectives.** "Photo in, ohms out: yellow, violet, red, gold is 47 times 10 squared, 4.7 kilo-ohms, plus or minus 5%. Five objectives: review, pipeline, compare two classifiers in two color spaces, PCA, evaluation."

**3 Chosen solution.** "A classical image pipeline plus a small trained classifier. It needs only a small labeled dataset and every step can be inspected. The table shows how each objective is delivered and checked; for example, objective three is four variants, k-NN and SVM in HSV and CIELAB."

**4 Block diagram.** "Two flows. Training, once: photos with their true values go through the image stages (locate, align, find the bands, measure the colors), and the labels come from the dataset, so we train k-NN or SVM and save the model. Inference, for every new photo: the same stages, the saved classifier, then the value. The teal blocks are the same code in both flows."

**5 Flowchart.** "For every photo the program checks itself twice. With fewer than four band candidates it says 'unreliable' instead of guessing. And gold is always the last band, so if it comes first the photo is upside down and we read the other way."

**6 Implementation flow.** "Five modules in order: read the data, the pipeline, training and evaluation, the plots, and the demo. The first one is implemented now; the other four are designed and come next."

**7 First code.** "This is read_data. The function bands turns a value into colors: scale it to two digits and count the powers of ten. 4,700 is 47 times 10 squared, so yellow, violet, red, and the fourth band is gold. Below 10 ohms the multiplier is gold too. The file names hold the value, with the letter as the decimal point: 4R3 is 4.3 ohms. The output is from the real dataset: the colors from the name next to the labeled colors; they match in 477 of 510 photos."

**8 How to run it.** "Three steps: Python 3, download the dataset from Roboflow in COCO format into data/roboflow_v3, and one command. It prints the counts per split and the colors for each photo. The next modules will run the same way: train_eval and predict. Thank you."

## Likely questions

| Question | Short answer |
| --- | --- |
| Why not deep learning? | It needs much more data, and the course is about classical pattern recognition; here every step can be explained. |
| Which dataset? | Roboflow Resistor_value v3: 510 close-ups of 4-band resistors, 51 values, a labeled box with its color per band, value in the file name, MIT license. |
| Why do 33 photos not match? | The boxes are labeled by hand; some are wrong or hard (brown vs gold). |
| How will you find the resistor? | The body is pinkish-tan and the background gray, green or blue: threshold the warmth in CIELAB with Otsu, remove wires with an opening, keep the central blob. |
| How will you align it? | The minimum-area rectangle around the mask gives the angle; rotate so the long side is horizontal. |
| How will you find the bands? | Along the body, how different each column is from the body color; the peaks are band candidates. |
| How will you split the data? | By resistor value, so photos of one value are never in both training and test; about 10 values are kept as a final test. |
| What are HSV and CIELAB? | Color spaces that separate brightness from color, so glare matters less than in RGB (backup slide 11). |
