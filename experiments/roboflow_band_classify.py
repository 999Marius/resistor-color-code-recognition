"""Band-color classification on Roboflow 'Resistor_value' v3 (COCO boxes per band, value in file name).
Feature: median color in the center of each band box. Compare k-NN / SVM x HSV / CIELAB, 5-fold CV grouped by resistor value.
Usage: python roboflow_band_classify.py
"""
import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"F:\a4-s1\prs\data\roboflow_v3")


def load():
    X_lab, X_hsv, y, groups = [], [], [], []
    for split in ("train", "valid", "test"):
        d = json.load(open(ROOT / split / "_annotations.coco.json"))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            img = cv2.imread(str(ROOT / split / im["file_name"]))
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            value = im["file_name"].split("-")[1]
            for a in by.get(im["id"], []):
                if cat[a["category_id"]] == "Resistor":
                    continue
                x, yy, w, h = a["bbox"]
                cx, cy = x + w / 2, yy + h / 2
                x0, x1, y0, y1 = int(cx - w / 4), int(cx + w / 4) + 1, int(cy - h / 4), int(cy + h / 4) + 1
                p = lab[y0:y1, x0:x1].reshape(-1, 3)
                q = hsv[y0:y1, x0:x1].reshape(-1, 3)
                if len(p) == 0:
                    continue
                hue = q[:, 0] * 2 * np.pi / 180
                X_lab.append(np.median(p, axis=0))
                X_hsv.append([np.cos(np.median(np.unwrap(np.sort(hue)))) , np.sin(np.median(np.unwrap(np.sort(hue)))),
                              np.median(q[:, 1]), np.median(q[:, 2])])
                y.append(cat[a["category_id"]])
                groups.append(value)
    return np.array(X_lab), np.array(X_hsv), np.array(y), np.array(groups)


if __name__ == "__main__":
    Xl, Xh, y, g = load()
    print(len(y), "bands,", len(set(g)), "values")
    for name, X in (("CIELAB", Xl), ("HSV", Xh)):
        for mname, mk in (("k-NN(k=3)", lambda: KNeighborsClassifier(3)), ("SVM(rbf)", lambda: SVC(C=10, gamma="scale"))):
            acc = []
            for tr, te in GroupKFold(5).split(X, y, g):
                m = make_pipeline(StandardScaler(), mk()).fit(X[tr], y[tr])
                acc.append((m.predict(X[te]) == y[te]).mean())
            print(f"{name:7} {mname:10} band accuracy {np.mean(acc):.3f}  (folds {', '.join(f'{a:.2f}' for a in acc)})")
