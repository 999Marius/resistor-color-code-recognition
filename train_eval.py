"""Stage 4 (band-color classifier) and the evaluation.

1. Runs the pipeline on every photo. A band candidate gets the color of the labeled box it falls in,
   or 'none' if it falls in no box (end caps, glare, wires): the classifier learns to reject false bands.
2. Compares k-NN and SVM in HSV and CIELAB with 5-fold cross-validation grouped by resistor value.
3. Final test: 10 values set aside (fixed seed), the best variant by CV on the other 41 values.

Usage: python train_eval.py [data folder]     (default data/roboflow_v3; features are cached in features.pkl)
"""
import json
import pickle
import sys
from pathlib import Path
import cv2
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pipeline import analyze, choose_bands, ohms_from_name

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/roboflow_v3")
CACHE = Path(__file__).parent / "features.pkl"
SPACES = {"CIELAB": "lab", "HSV": "hsv"}
MODELS = {"k-NN": lambda: KNeighborsClassifier(5),
          "SVM": lambda: CalibratedClassifierCV(SVC(C=10, gamma="scale"), ensemble=False)}   # SVM with probabilities


def labeled_photos():
    """(path, [(color, (x, y, w, h)), ...]) for every photo, from the COCO annotation files."""
    for split in ("train", "valid", "test"):
        coco = json.load(open(DATA / split / "_annotations.coco.json"))
        names = {c["id"]: c["name"].lower().replace("grey", "gray") for c in coco["categories"]}
        boxes = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append((names[a["category_id"]], a["bbox"]))
        for im in coco["images"]:
            yield DATA / split / im["file_name"], boxes.get(im["id"], [])


def build():
    """One record per photo: true value and, per band candidate, its features and label ('none' if no box)."""
    rows = []
    for path, boxes in labeled_photos():
        r = analyze(cv2.imread(str(path)))
        rec = dict(name=path.name, ohms=ohms_from_name(path.name), bands=[], n_boxes=len(boxes))
        if r:
            s, M, (ox, _) = r["scale"], r["M"], r["offset"]
            centers = [(color, (M @ [(bx + bw / 2) * s, (by + bh / 2) * s, 1])[0] - ox, min(bw, bh) * s)
                       for color, (bx, by, bw, bh) in boxes]
            for x, lab, hsv in zip(r["xs"], r["lab"], r["hsv"]):
                near = [(abs(x - cx), c) for c, cx, w in centers if abs(x - cx) <= max(3.0, w / 2)]
                rec["bands"].append(dict(x=x, lab=lab, hsv=hsv, label=min(near)[1] if near else "none"))
        rows.append(rec)
    return rows


def load_rows():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    rows = build()
    pickle.dump(rows, open(CACHE, "wb"))
    return rows


def fit(rows, space, model):
    f = SPACES[space]
    X = np.array([b[f] for r in rows for b in r["bands"]])
    y = np.array([b["label"] for r in rows for b in r["bands"]])
    return make_pipeline(StandardScaler(), MODELS[model]()).fit(X, y)


def read(clf, space, r):
    """Value and colors for one photo, or (None, None) if there are fewer than 4 candidates."""
    if len(r["bands"]) < 4:
        return None, None, None
    log_p = np.log(clf.predict_proba(np.array([b[SPACES[space]] for b in r["bands"]])) + 1e-9)
    return choose_bands(log_p, list(clf.classes_))


def score(rows, clf, space):
    """(correct real bands, real bands, correct resistors). Band color = most likely real color."""
    classes = list(clf.classes_)
    real = [k for k, c in enumerate(classes) if c != "none"]
    ok_b = n_b = ok_r = 0
    for r in rows:
        bands = [b for b in r["bands"] if b["label"] != "none"]
        if bands:
            p = clf.predict_proba(np.array([b[SPACES[space]] for b in bands]))
            pred = [classes[real[int(row[real].argmax())]] for row in p]
            ok_b += sum(c == b["label"] for c, b in zip(pred, bands))
            n_b += len(bands)
        v = read(clf, space, r)[0]
        ok_r += v is not None and abs(v - r["ohms"]) < 1e-6 * r["ohms"]
    return ok_b, n_b, ok_r


def cross_validate(rows, space, model):
    groups = [round(r["ohms"], 6) for r in rows]
    total = np.zeros(3)
    for tr, te in GroupKFold(5).split(rows, groups=groups):
        total += score([rows[i] for i in te], fit([rows[i] for i in tr], space, model), space)
    return total[0] / total[1], total[2] / len(rows)


if __name__ == "__main__":
    rows = load_rows()
    found = sum(b["label"] != "none" for r in rows for b in r["bands"])
    boxes = sum(r["n_boxes"] for r in rows)
    four = sum(sum(b["label"] != "none" for b in r["bands"]) >= 4 for r in rows)
    print(f"{len(rows)} photos. Stages 1-3: {found}/{boxes} labeled bands among the candidates ({found / boxes:.0%}), "
          f"{four} photos with all 4")

    print("\n5-fold CV grouped by value, all photos:")
    for space in SPACES:
        for model in MODELS:
            band, whole = cross_validate(rows, space, model)
            print(f"  {space:7}{model:5}  band {band:.3f}   whole resistor {whole:.3f}")

    values = sorted({round(r["ohms"], 6) for r in rows})
    held = set(np.random.default_rng(0).choice(values, 10, replace=False).tolist())
    train = [r for r in rows if round(r["ohms"], 6) not in held]
    test = [r for r in rows if round(r["ohms"], 6) in held]
    cv = {(s, m): cross_validate(train, s, m)[1] for s in SPACES for m in MODELS}
    best = max(cv, key=cv.get)
    print(f"\nCV on the {len(values) - len(held)} training values: " +
          ", ".join(f"{s} {m} {v:.3f}" for (s, m), v in cv.items()))
    ok_b, n_b, ok_r = score(test, fit(train, *best), best[0])
    print(f"Final test: {len(held)} held-out values ({len(test)} photos), {best[0]} + {best[1]}")
    print(f"  band accuracy {ok_b / n_b:.3f}   whole resistor {ok_r}/{len(test)} = {ok_r / len(test):.3f}")
