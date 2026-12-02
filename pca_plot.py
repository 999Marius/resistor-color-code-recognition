"""PCA plot of the band colors and the confusion matrix of CIELAB + SVM (5-fold CV grouped by value).

Usage: python pca_plot.py   -> figures/pca_bands.png, figures/confusion_matrix.png   (needs features.pkl)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix
from train_eval import load_rows, fit

SWATCH = {"black": "#1a1a1a", "brown": "#7b4a2a", "red": "#c62828", "orange": "#ef6c00", "yellow": "#f2c200",
          "green": "#2e7d32", "blue": "#1565c0", "violet": "#7b1fa2", "gray": "#8a8a8a", "white": "#d8d8d8",
          "gold": "#c9a227"}

rows = load_rows()
bands = [(b, round(r["ohms"], 6)) for r in rows for b in r["bands"] if b["label"] != "none"]
lab = np.array([b["lab"][:3] for b, _ in bands])          # the band's own L, a, b
y = np.array([b["label"] for b, _ in bands])

# PCA: 3 color numbers (L, a, b) -> 2, to see which colors overlap
pca = PCA(2)
Z = pca.fit_transform(StandardScaler().fit_transform(lab))
fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
for c, col in SWATCH.items():
    m = y == c
    ax.scatter(Z[m, 0], Z[m, 1], s=9, color=col, alpha=0.75, linewidths=0.3,
               edgecolors="#555" if c in ("white", "yellow") else "none", label=f"{c} ({m.sum()})")
ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of the variance)",
       ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_title("Band colors (CIELAB) projected with PCA", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.8)
fig.tight_layout()
fig.savefig("figures/pca_bands.png")

# confusion matrix: every band predicted by a model that never saw its resistor value (most likely real color)
pred, truth = [], []
groups = [round(r["ohms"], 6) for r in rows]
for tr, te in GroupKFold(5).split(rows, groups=groups):
    clf = fit([rows[i] for i in tr], "CIELAB", "SVM")
    real = [k for k, c in enumerate(clf.classes_) if c != "none"]
    for i in te:
        bs = [b for b in rows[i]["bands"] if b["label"] != "none"]
        if bs:
            p = clf.predict_proba(np.array([b["lab"] for b in bs]))
            pred += [clf.classes_[real[int(row[real].argmax())]] for row in p]
            truth += [b["label"] for b in bs]
pred, y = np.array(pred), np.array(truth)
names = list(SWATCH)
cm = confusion_matrix(y, pred, labels=names)
share = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
ax.imshow(share, cmap="Greys", vmin=0, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(names)), names, fontsize=8)
for i, j in zip(*np.nonzero(cm)):
    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.5 else "#222")
ax.set(xlabel="predicted", ylabel="true")
ax.set_title(f"CIELAB + SVM, grouped 5-fold CV: band accuracy {(pred == y).mean():.1%}", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig("figures/confusion_matrix.png")
print(f"{len(y)} bands, PCA keeps {pca.explained_variance_ratio_.sum():.0%}, band accuracy {(pred == y).mean():.3f}")
