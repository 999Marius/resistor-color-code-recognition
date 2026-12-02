"""Figure for the final slides: 8 random photos of the held-out values, read by CIELAB + SVM trained on the
other 41 values. Gray lines = band candidates, colored lines = the 4 chosen bands.

Usage (from the project folder): python experiments/example_sheet.py  -> figures/examples_heldout.png
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import analyze, choose_bands, ohms_from_name
from train_eval import fit, labeled_photos, load_rows

SWATCH = {"black": "#1a1a1a", "brown": "#7b4a2a", "red": "#c62828", "orange": "#ef6c00", "yellow": "#f2c200",
          "green": "#2e7d32", "blue": "#1565c0", "violet": "#7b1fa2", "gray": "#8a8a8a", "white": "#ffffff",
          "gold": "#c9a227"}


def pretty(ohms):
    for unit, f in (("MΩ", 1e6), ("kΩ", 1e3)):
        if ohms >= f:
            return f"{ohms / f:g} {unit}"
    return f"{ohms:g} Ω"


rows = load_rows()
values = sorted({round(r["ohms"], 6) for r in rows})
held = set(np.random.default_rng(0).choice(values, 10, replace=False).tolist())
clf = fit([r for r in rows if round(r["ohms"], 6) not in held], "CIELAB", "SVM")
photos = [p for p, _ in labeled_photos() if round(ohms_from_name(p.name), 6) in held]
pick = [photos[i] for i in np.random.default_rng(3).choice(len(photos), 8, replace=False)]

fig, axes = plt.subplots(4, 2, figsize=(10, 7.4), dpi=150)
for ax, path in zip(axes.flat, pick):
    r = analyze(cv2.imread(str(path)))
    ax.imshow(cv2.cvtColor(r["aligned"], cv2.COLOR_BGR2RGB))
    for x in r["xs"]:
        ax.axvline(x, color="#bbbbbb", lw=0.8, ls=":")
    log_p = np.log(clf.predict_proba(np.array(r["lab"])) + 1e-9)
    ohms, colors, chosen = choose_bands(log_p, list(clf.classes_))
    truth = ohms_from_name(path.name)
    if chosen:
        for j, c in zip(chosen, colors):
            ax.axvline(r["xs"][j], color=SWATCH[c], lw=2.2)
            ax.axvline(r["xs"][j], color="white", lw=0.5)
    ok = ohms is not None and abs(ohms - truth) < 1e-6 * truth
    got = pretty(ohms) if ohms is not None else "no reading"
    ax.set_title(f"true {pretty(truth)}  →  read {got}   {'✓' if ok else '✗'}", fontsize=9, loc="left",
                 color="#1f2a30" if ok else "#b45309")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "examples_heldout.png")
print("saved figures/examples_heldout.png")
