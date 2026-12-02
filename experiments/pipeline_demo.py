"""Prototype of the chosen pipeline (segmentation -> alignment -> band extraction)
run on one resistor of the public-domain photo, to produce the step-by-step figure.

Usage: python pipeline_demo.py <x0> <x1> <name>   (crop columns of the photo)
"""
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

x0, x1, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
img = cv2.imread("../images/resistors.jpg")[:, x0:x1]            # BGR crop, one resistor
img = cv2.GaussianBlur(img, (5, 5), 0)
lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

# 1. segmentation: distance to the background color estimated from the image border
border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
bg = np.median(border, axis=0)
dist = np.linalg.norm(lab - bg, axis=2)
dist8 = np.clip(dist / dist.max() * 255, 0, 255).astype(np.uint8)
_, mask = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
mask = (cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
# bright bands (white, yellow) can match the background: fill the holes of the outline
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
mask = np.zeros_like(mask)
cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)

# 2. alignment: principal axis of the mask (second-order moments), rotate to horizontal
ys, xs = np.nonzero(mask)
pts = np.stack([xs, ys], 1).astype(np.float64)
mu = pts.mean(0)
evals, evecs = np.linalg.eigh(np.cov((pts - mu).T))
vx, vy = evecs[:, 1]
angle = np.degrees(np.arctan2(vy, vx))
h, w = mask.shape
diag = int(np.hypot(h, w))
M = cv2.getRotationMatrix2D((float(mu[0]), float(mu[1])), angle, 1.0)
M[0, 2] += diag / 2 - mu[0]
M[1, 2] += diag / 2 - mu[1]
rot_img = cv2.warpAffine(img, M, (diag, diag), borderValue=(255, 255, 255))
rot_mask = cv2.warpAffine(mask, M, (diag, diag), flags=cv2.INTER_NEAREST)
rows, cols = np.nonzero(rot_mask)
rot_img = rot_img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
rot_mask = rot_mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

# 3. body: columns where the mask is thick (the leads are thin)
thick = (rot_mask > 0).sum(0).astype(float)
body = thick > 0.35 * thick.max()
idx = np.nonzero(body)[0]
b0, b1 = idx.min(), idx.max() + 1
body_img = rot_img[:, b0:b1]
body_mask = rot_mask[:, b0:b1]
body_lab = cv2.cvtColor(body_img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

# 4. band extraction: median Lab of the central strip of each column vs the body color
prof = np.zeros((body_img.shape[1], 3))
for x in range(body_img.shape[1]):
    r = np.nonzero(body_mask[:, x])[0]
    c, half = r.mean(), 0.2 * (r.max() - r.min())
    sel = body_lab[int(c - half):int(c + half) + 1, x]
    prof[x] = np.median(sel, axis=0)
margin = max(3, int(0.012 * len(prof)))
core = prof[margin:-margin]
body_col = np.median(core, axis=0)
# glare changes mostly the lightness, so L is weighted less than the chroma (a, b)
wts = np.array([0.5, 1.0, 1.0])
de = uniform_filter1d(np.linalg.norm((prof - body_col) * wts, axis=1), 5)
de[:margin] = 0
de[-margin:] = 0
thr = 8.0   # weighted CIELAB units
on = de > thr
runs, start = [], None
for x, v in enumerate(on):
    if v and start is None:
        start = x
    if (not v or x == len(on) - 1) and start is not None:
        end = x if not v else x + 1
        if runs and start - runs[-1][1] < 10:      # merge fragments of the same band
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
        start = None
runs = [r for r in runs if r[1] - r[0] >= 12]       # drop thin responses
print(name, "bands found:", len(runs), runs)

# 5. features: mean Lab of the central window of each band
feats = []
for s, e in runs:
    cx = (s + e) // 2
    wdt = max(2, (e - s) // 4)
    r = np.nonzero(body_mask[:, cx])[0]
    c = int(r.mean())
    half = int(0.15 * (r.max() - r.min()))
    win = body_lab[c - half:c + half + 1, cx - wdt:cx + wdt + 1].reshape(-1, 3)
    feats.append(win.mean(0))
for s, f in zip(runs, feats):
    print("  band", s, "Lab = (%.0f, %.0f, %.0f)" % tuple(f))

# slide figure: the aligned body with the measurement window of every band
vis = cv2.resize(body_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
for k, (s_, e_) in enumerate(runs, 1):
    cx_ = (s_ + e_) // 2
    wdt_ = max(2, (e_ - s_) // 4)
    rr = np.nonzero(body_mask[:, cx_])[0]
    cy_ = int(rr.mean())
    half_ = int(0.15 * (rr.max() - rr.min()))
    p1, p2 = (2 * (cx_ - wdt_), 2 * (cy_ - half_)), (2 * (cx_ + wdt_), 2 * (cy_ + half_))
    cv2.rectangle(vis, p1, p2, (0, 0, 0), 5)
    cv2.rectangle(vis, p1, p2, (255, 255, 255), 2)
    cv2.putText(vis, str(k), (2 * cx_ - 9, 2 * (cy_ - half_) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(vis, str(k), (2 * cx_ - 9, 2 * (cy_ - half_) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.imwrite("pipeline_demo_%s_windows.png" % name, vis)
print("windows image size (w x h):", vis.shape[1], "x", vis.shape[0])
for k, f in enumerate(feats, 1):
    print("  band %d mean Lab = (%.0f, %.0f, %.0f)" % ((k,) + tuple(f)))

# figure: 4 panels
rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [0.55, 0.55, 2.0, 2.0]})
ax[0].imshow(rgb(img)); ax[0].set_title("1. input", fontsize=7)
ax[1].imshow(mask, cmap="gray"); ax[1].set_title("2. mask", fontsize=7)
ax[2].imshow(rgb(rot_img)); ax[2].set_title("3. aligned, body found", fontsize=7)
ax[2].axvline(b0 - 0.5, color="tab:blue", lw=0.8); ax[2].axvline(b1 - 0.5, color="tab:blue", lw=0.8)
for s, e in runs:
    ax[2].add_patch(plt.Rectangle((b0 + s - 0.5, 0.5), e - s, rot_img.shape[0] - 1,
                                  fill=False, edgecolor="red", lw=0.9))
for a in ax[:3]:
    a.set_xticks([]); a.set_yticks([])
ax[3].plot(np.arange(len(de)), de, lw=1, color="black")
ax[3].axhline(thr, color="tab:red", lw=0.7, ls="--")
for s, e in runs:
    ax[3].axvspan(s, e, color="red", alpha=0.18, lw=0)
ax[3].set_title("4. distance to body color along the axis", fontsize=7)
ax[3].tick_params(labelsize=6)
ax[3].set_xlabel("position along the body (px)", fontsize=6)
ax[3].set_ylabel("color distance (CIELAB)", fontsize=6)
fig.tight_layout(pad=0.4, w_pad=0.5)
fig.savefig("pipeline_demo_%s.png" % name, dpi=200)

# graph-only version for the slides: one annotation on the weakest band
fig2, ax2 = plt.subplots(figsize=(3.5, 2.5))
ax2.plot(np.arange(len(de)), de, lw=1.1, color="#1F2A30")
ax2.axhline(thr, color="#5A6469", lw=0.8, ls="--")
for s_, e_ in runs:
    ax2.axvspan(s_, e_, color="#005F73", alpha=0.15, lw=0)
gs_, ge_ = runs[-1]
ax2.annotate("Gold band: barely\nabove the threshold", xy=((gs_ + ge_) / 2, de[gs_:ge_].max()),
             xytext=(255, 44), color="#B45309", fontsize=8.5, ha="center",
             arrowprops=dict(arrowstyle="-", color="#B45309", lw=0.9))
ax2.text(-6, thr + 1.3, "threshold", fontsize=6, color="#5A6469")
ax2.set_xlabel("position along the resistor (px)", fontsize=8)
ax2.set_ylabel("color distance to the body", fontsize=8)
ax2.tick_params(labelsize=7.5)
for sp in ("top", "right"):
    ax2.spines[sp].set_visible(False)
fig2.tight_layout(pad=0.5)
fig2.savefig("pipeline_demo_%s_graph.png" % name, dpi=220)
print("saved")
