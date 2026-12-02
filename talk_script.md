# 5-minute talk script: design slides (12 visible slides + 3 hidden backups)

Total: about 1,090 spoken words, about 8.4 minutes at a calm speaking pace. The per-slide times below are targets and add up to about 6:35, so you will have to speak faster or trim. If you must stay near 5 minutes, skip slide 9, say only the "If you forget" line for slides 2, 3, 8 and 10, and shorten slide 11. Do not read the slides. Look at the audience, point at the diagrams.

| Slide | Time |
| --- | --- |
| 1 Title | 0:15 |
| 2 Objectives | 0:30 |
| 3 Chosen solution | 0:35 |
| 4 Block diagram | 1:00 |
| 5 How a band is read | 0:45 |
| 6 Dataset and experiments | 0:40 |
| 7 Program flowchart | 0:35 |
| 8 Implementation flow (scripts) | 0:25 |
| 9 First code (optional) | 0:25 |
| 10 First results | 0:40 |
| 11 Plan and risk | 0:40 |

## Slide 1: Title (0:15)

"Good morning. My project reads the value of a resistor from a color photo. Today I'll present the design: the chosen solution, the block diagram, and the implementation flow."

*Cue: say your name and group.*

## Slide 2: Objectives (0:30)

"The task is simple to say: a photo of a resistor goes in, and its resistance in ohms comes out. For example, yellow, violet, red, gold means 4.7 kilo-ohms, plus or minus 5 percent.

We have five objectives: review the work and datasets, build the pipeline, compare two classifiers in two color spaces, visualize the colors with PCA, and evaluate per band and per resistor."

*If you forget: five objectives, photo in, ohms out.*

## Slide 3: Chosen solution (0:35)

"The chosen solution is a classical image-processing pipeline plus a small trained classifier. I chose it because it needs only a small labeled dataset, and every decision can be inspected.

This table shows how each objective is delivered and how we check it. For example, objective three is delivered by four variants, k-NN and SVM each in HSV and CIELAB, and it is checked by the band accuracy of each variant."

*Cue: do not read the whole table. Pick one row.*
*If you forget: simple pipeline, small dataset, every step explainable.*

## Slide 4: Block diagram (1:00) — one of the most important slides

"This is the block diagram. There are two flows.

The top row is training, done once. We start with photos and their true values. Three image stages: locate and segment the resistor, align it to horizontal, and find the bands. Then we compute features: the average color of each band.

The labels come for free from the true value. 4.7 K tells us the bands are yellow, violet, red. Then we train k-NN or SVM and save the model.

The bottom row is inference, for every new photo. The same three stages and the same features, then the saved classifier, and then we compute the value.

The teal blocks are the same code in both flows. That matters, because what we train on is processed exactly like what we predict on."

*Cue: point at the teal blocks, then at the dashed arrow ("loads the model").*
*If you forget: two flows, shared stages, labels from the true value.*

## Slide 5: How a band is read (0:45)

"Now, how do we actually read the colors? Let me show one real resistor.

The white squares are windows at the center of each band. We average the color inside each window, and that gives three numbers, L, a and b. Band one is 82, minus 1, 63. That is the measure step.

Then the name step. The classifier compares those numbers with labeled examples and picks the closest color: yellow, violet, black. These numbers come from our prototype. The classifier is not trained yet, so the names show the expected result.

Finally, decode. Yellow is digit 4, violet is digit 7, black is the multiplier ten to the zero, which is one. So ten times four plus seven, times one: 47 ohms. The gold band only gives the tolerance, plus or minus 5 percent."

*Cue: point at the windows, then walk down the columns: measure, name, decode.*
*If you forget: average color, closest labeled color, digits, value.*

## Slide 6: Dataset and experiments (0:40)

"The dataset is Resistor_value from Roboflow: 510 close-up photos of four-band resistors, 51 values. Every photo has one labeled box per band with its color, and the value is in the file name, for example 4B 4R3 means 4.3 ohms.

We split the data by value, not at random. Many photos show the same resistor value, so a random split would put nearly identical photos in both training and test, and the accuracy would look better than it really is. We hold out about ten values as a final test that we use only once.

The experiments are: band accuracy for the four variants, resistor accuracy on the held-out values, and the PCA plot with a confusion matrix.

I checked the data: the labels are human-made, and the colors from the file name match the labeled boxes in 477 of 510 photos."

*If you forget: Resistor_value, split by value, four variants.*

## Slide 7: Program flowchart (0:35)

"This is what the program does for every photo. The first three steps are the shared image stages.

Check one: did we find at least four band candidates? If not, we flag the reading as unreliable instead of guessing a value. If yes, the classifier scores the candidates and names the colors.

Check two: is the gold band at the right end? The gold tolerance band is always last. If it is at the left end, the photo is upside down, and we reverse the order. Then we compute the value and print it."

*Cue: follow the arrows with your finger. Point at each "no" branch.*
*If you forget: two checks: enough candidates? gold band last?*

## Slide 8: Implementation flow (0:25)

"The implementation is five short Python scripts: extract the bands, build the dataset, train and evaluate the four variants, draw the PCA plot, and the demo. python predict.py photo.jpg prints the value, for example 4.7 kilo-ohms, 5 percent."

*If you are running short on time: say only "five scripts, one demo command".*

## Slide 9: First code (0:25, optional)

"This is the first code, the start of the dataset script. The function parse reads a file name like 4B dash 4R3 dash T5 and gives 4.3 ohms. The function bands, shown here, turns a value into the band colors: two digits, a multiplier, and the gold tolerance band. Below ten ohms the multiplier is gold too, so 4.3 ohms is yellow, orange, gold, gold. The output below is from the real dataset: the expected colors from the file name next to the colors of the labeled boxes. They agree in 477 of 510 photos."

*Cue: point at the while loops ("scale the value to two digits"), then at one output line.*
*If you are short on time: say only "the first code turns a value into band colors" and move on.*

## Slide 10: First results (0:40)

"Two first results on the real data. On the left, stages one to three, with no training: locate the resistor, align it, find the band positions. On all 510 photos, 1,835 of the 2,040 labeled bands are among the seven band candidates, so 90 percent, and 373 photos have all four. The misses are wires, glare, and the rounded ends of the body.

On the right, the classifier. Given the band positions from the labeled boxes, CIELAB with an SVM reads the color correctly 92 percent of the time, with cross-validation grouped by value. The four variants are 92, 90, 88 and 86 percent. End to end, on ten values held out from training, 65 of 100 resistors are read correctly."

*Cue: point at the two big numbers, then at one red label on the left.*
*If you forget: 90 percent bands found, 92 percent colors read, 65 of 100 whole resistors.*

## Slide 11: Plan and risk (0:40)

"The plan has five steps: fix the misses in the first three stages, extract the band colors and label them from the file names, train and compare the four variants, make the PCA plot and the confusion matrix, and run the final test on the held-out values.

The main risk is finding the bands: 10 percent are still missed, because wires, glare and the rounded body ends look like bands. The most confused colors are gold with brown, and orange, red and brown.

The labels are human-made, and 33 of 510 photos disagree with their file name. And there are 51 values from one camera setup, so the results cover this data. That is why I keep about ten values as an untouched final test.

Thank you. I'm happy to take questions."

## Slide 12: Sources (stays on screen during questions)

No speech needed. If someone asks where something comes from: "The datasets, papers and methods are listed here, and the full references with links are in the report."

---

## Hidden backup slides (13, 14, 15): only if asked

They are hidden, so they are skipped in the slide show. To open one during questions, type its number and press Enter (for example 13, Enter). Press Esc to leave the show.

**Slide 13, PCA** (if asked "what is PCA?")
"PCA finds the directions in which the data spreads the most. Three steps: center the data, compute the covariance matrix and its eigenvectors, and project on the top two. We use it to plot the band colors by class and see which colors overlap before training. The picture is an illustration with made-up data. Alternatives: LDA uses the labels, Isomap measures distances along a neighbor web and can unfold curved data, and t-SNE keeps close neighbors but is only for pictures."

**Slide 14, k-NN vs SVM** (if asked "how do the classifiers work?")
"k-NN keeps all the labeled examples. For a new band it takes the 3 closest and votes: here two are yellow and one is violet, so the answer is yellow. SVM learns a boundary once: the line with the widest empty gap between the classes. Only the circled points on the edge of the gap matter. The data is made up, in two dimensions, only to show the idea."

**Slide 15, HSV vs CIELAB** (if asked "why not RGB?")
"The table shows the same three colors in three color spaces. In RGB, brightness and color are mixed, so glare changes all three numbers. In HSV, V is the brightness. In CIELAB, L is the lightness and a and b carry the color. Glare mostly changes brightness, so those spaces absorb it. A study of ten color spaces on twelve datasets ranked CIELAB best and HSV second."

---

## Likely questions, short answers

| Question | Answer |
| --- | --- |
| Why k-NN and SVM? | k-NN is simple and needs no training. SVM is a strong margin-based classifier. Both are in the lab course, and comparing them is cheap. |
| Why HSV and CIELAB, not RGB? | RGB mixes brightness and color, so glare changes all three numbers. HSV and CIELAB separate brightness from color. |
| What are L, a and b? | L is lightness. a runs from green to red, and b runs from blue to yellow. The distance between two such triplets roughly matches how different the colors look. |
| Why average in a small window? | The center avoids the blurry edges and glare spots, and averaging reduces noise. |
| Are the numbers on slide 5 real? | Yes, they were measured by our prototype on that photo. The names are the expected result, because the classifier is not trained yet. |
| What does PCA do? | It squashes the 3 color numbers per band into a 2D plot, keeping the most spread, so we can see which colors overlap. |
| Why split by value? | Many photos show the same resistor. A random split would leak near-identical photos into the test set and inflate the accuracy. |
| Does the code on slide 9 work? | Yes, it ran on the real download. The colors from the file name match the labeled boxes in 477 of 510 photos; the other 33 are label errors or hard cases such as brown versus gold. |
| Why this dataset, and why not ResistorNet? | I first prototyped on ResistorNet (2,881 wild photos), but the resistor is tiny and the bands are 3 to 6 pixels wide, and my band finder failed on it. Resistor_value has close-ups, a box per band, and the value in the file name, so it fits the course design. The limit is 51 values and one camera setup, and the report says so. |
| Why not deep learning? | It needs much more labeled data. We want a simple pipeline where every step can be explained. |
| How are the labels automatic? | The file name gives the true value, for example 4.3 ohms, and the value gives the band colors. The dataset also has human-made boxes with colors, which we use to check them (477 of 510 agree). |
| What if a band is missed? | The band count will be wrong, and check one catches that, so the reading is flagged as unreliable instead of guessing. |
| What if the photo is upside down? | The gold tolerance band is always last. If gold is at the left end, check two reverses the order. |
| How do you find the resistor in the photo? | A large median filter estimates the background. The pixels that differ from it, after an opening that removes thin wires, form a blob near the center; its convex hull is the resistor mask. |
| How accurate is it so far? | Band positions: 90% of labeled bands are among the candidates. Band color: about 92%. Whole resistors: 65 of 100 on held-out values (the test set was used twice, so slightly optimistic). |
| What accuracy do you expect? | I won't promise a number. The literature reports about 85 to 90 percent on different test sets, and we will report ours. |

## Delivery tips

1. Read it aloud once with a timer. Expect 7:30 to 8:15, so plan which slides to shorten.
2. Slow down on slides 4, 5 and 7. They are the ones they will remember.
3. If you lose your place, use the "if you forget" line and move on.
