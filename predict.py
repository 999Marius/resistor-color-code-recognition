"""Demo: photo in, resistance out.

    python predict.py photo.jpg [more photos...]

Stages 1-3 find up to 7 band candidates, the classifier (CIELAB + SVM) scores them, and the 4 that form the most
likely valid code give the value. With fewer than 4 candidates the reading is flagged instead of guessed.
The first run trains the classifier on all dataset photos and saves it to model.pkl.
"""
import pickle
import sys
from pathlib import Path
import cv2
import numpy as np
from pipeline import analyze, choose_bands

MODEL = Path(__file__).parent / "model.pkl"


def load_model():
    if not MODEL.exists():
        from train_eval import fit, load_rows
        pickle.dump(fit(load_rows(), "CIELAB", "SVM"), open(MODEL, "wb"))
    return pickle.load(open(MODEL, "rb"))


def pretty(ohms):
    for unit, f in (("MΩ", 1e6), ("kΩ", 1e3)):
        if ohms >= f:
            return f"{ohms / f:g} {unit}"
    return f"{ohms:g} Ω"


def read_resistor(path, clf):
    img = cv2.imread(str(path))
    if img is None:
        return "could not read the image"
    r = analyze(img)
    if r is None:
        return "unreliable: no resistor found"
    if len(r["xs"]) < 4:
        return f"unreliable: found {len(r['xs'])} band candidates, need 4"
    log_p = np.log(clf.predict_proba(np.array(r["lab"])) + 1e-9)
    ohms, colors, _ = choose_bands(log_p, list(clf.classes_))
    if ohms is None:
        return "unreliable: no valid code"
    return f"{pretty(ohms)}  ±5%   (bands: {', '.join(colors)})"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")      # so the Windows console can print "Ω"
    model = load_model()
    for p in sys.argv[1:]:
        print(f"{Path(p).name.split('_jpg')[0]}:  {read_resistor(p, model)}")
