"""Illustrations for the backup slides (made-up 2D data, for explanation only).

Makes: backup_pca.png and backup_knn_svm.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import NearestNeighbors

INK, MUTED, TEAL = "#1F2A30", "#5A6469", "#005F73"
GRAY = "#9AA5AA"
YELLOW, VIOLET = "#E8CB1E", "#8C3CAA"

# ------------------------------------------------------------------ PCA
rng = np.random.default_rng(3)
X = rng.multivariate_normal([0, 0], [[1.0, 0.85], [0.85, 0.9]], 90)
mu = X.mean(0)
vals, vecs = np.linalg.eigh(np.cov((X - mu).T))
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]
for k in range(2):                      # the sign of an eigenvector is arbitrary: point both arrows upward
    if vecs[1, k] < 0:
        vecs[:, k] *= -1

fig, ax = plt.subplots(figsize=(5.2, 4.1))
ax.scatter(X[:, 0], X[:, 1], s=26, color=GRAY, edgecolors="none")
labels = [("PC1: most spread", TEAL, 1.0), ("PC2", INK, 1.0)]
for k, (lab, col, _) in enumerate(labels):
    v = vecs[:, k] * np.sqrt(vals[k]) * 2.3
    ax.annotate("", xy=mu + v, xytext=mu, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
    ax.text(*(mu + v * 1.16), lab, color=col, fontsize=12, ha="center", va="center", fontweight="bold")
ax.set_xlim(-4.6, 4.6)
ax.set_ylim(-3.6, 3.6)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("feature 1", color=MUTED, fontsize=11)
ax.set_ylabel("feature 2", color=MUTED, fontsize=11)
for sp in ax.spines.values():
    sp.set_color(GRAY)
fig.tight_layout(pad=0.6)
fig.savefig("backup_pca.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ k-NN and SVM
rng = np.random.default_rng(7)
Yc, Vc = np.array([-1.5, 0.9]), np.array([1.5, -0.9])
Yp = rng.normal(Yc, 0.6, (12, 2))
Vp = rng.normal(Vc, 0.6, (12, 2))
P = np.vstack([Yp, Vp])
y = np.array([0] * 12 + [1] * 12)
svm = SVC(kernel="linear", C=10).fit(P, y)
nn = NearestNeighbors(n_neighbors=3).fit(P)

star = None
for t in np.linspace(0.30, 0.65, 71):
    for off in np.linspace(-0.9, 0.9, 37):
        cand = (1 - t) * Yc + t * Vc + off * np.array([0.5, 0.85])
        _, idx = nn.kneighbors([cand])
        votes = y[idx[0]]
        if votes.sum() == 1 and svm.predict([cand])[0] == 0:   # 2 yellow + 1 violet, SVM says yellow
            star = cand
            break
    if star is not None:
        break
assert star is not None, "no suitable star position found"
dist, idx = nn.kneighbors([star])
print("star at", np.round(star, 2), "| neighbor classes:", y[idx[0]], "| svm says:", svm.predict([star])[0])

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))
xx, yy = np.meshgrid(np.linspace(-3.6, 3.6, 300), np.linspace(-3.0, 3.0, 300))
Z = svm.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
for ax in axes:
    ax.scatter(Yp[:, 0], Yp[:, 1], s=60, color=YELLOW, edgecolors=INK, linewidths=0.6, zorder=3)
    ax.scatter(Vp[:, 0], Vp[:, 1], s=60, color=VIOLET, edgecolors=INK, linewidths=0.6, zorder=3)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.0, 3.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRAY)

ax = axes[0]
for j in idx[0]:
    ax.plot([star[0], P[j, 0]], [star[1], P[j, 1]], color=INK, lw=1.4, zorder=2)
circle = plt.Circle(star, dist[0].max(), fill=False, ls="--", color=MUTED, lw=1.3, zorder=1)
ax.add_patch(circle)
ax.scatter(*star, marker="*", s=420, color="white", edgecolors=INK, linewidths=1.6, zorder=5)
ax.set_title("k-NN (k = 3): the 3 nearest examples vote", fontsize=13, color=INK, fontweight="bold")
ax.text(0, -2.75, "2 yellow + 1 violet  →  yellow", ha="center", fontsize=13, color=INK, fontweight="bold")

ax = axes[1]
ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors=[GRAY, TEAL, GRAY], linestyles=["--", "-", "--"], linewidths=[1.3, 2.4, 1.3])
ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], s=210, facecolors="none", edgecolors=INK,
           linewidths=1.6, zorder=4)
ax.scatter(*star, marker="*", s=420, color="white", edgecolors=INK, linewidths=1.6, zorder=5)
ax.set_title("SVM: the boundary with the widest gap", fontsize=13, color=INK, fontweight="bold")
ax.text(0, -2.75, "circled points set the boundary", ha="center", fontsize=13, color=INK, fontweight="bold")

fig.tight_layout(pad=0.8)
fig.savefig("backup_knn_svm.png", dpi=200)
print("saved")
