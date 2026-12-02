"""The recognition pipeline: stages 1-3 (find the resistor, align it, find band candidates), the band features,
and stages 4-5 combined (choose the 4 bands that form a valid code, compute the value).
The classifier itself is trained in train_eval.py.
"""
import re
from itertools import combinations
import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

WIDTH = 700                     # photos are resized to this width (1280 -> 700 px)
CANDIDATES = 7                  # band candidates per photo; the classifier rejects the false ones
DIGITS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "gray", "white"]


def disk(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def central_blob_hull(mask):
    """Keep the large blob closest to the image center and return its convex hull, filled."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    middle = np.array(mask.shape[1::-1]) / 2
    best = max(range(1, n), key=lambda k: stats[k, cv2.CC_STAT_AREA] / (1 + np.linalg.norm(centers[k] - middle) / 100))
    hull = np.zeros_like(mask)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero((labels == best).astype(np.uint8))), 255)
    return hull


def body_mask(img):
    """Stage 1. The resistor body is pinkish-tan; backgrounds are gray, green or blue.
    Warmth (2a + b in CIELAB) -> Otsu threshold -> opening removes thin wires -> central blob."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    warm = 2 * (lab[..., 1] - 128) + (lab[..., 2] - 128)
    warm8 = np.clip((warm - np.median(warm)) * 8 + 40, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(warm8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk(15)), cv2.MORPH_CLOSE, disk(31))
    hull = central_blob_hull(mask)
    if hull is None or (hull > 0).sum() > 0.12 * hull.size:      # the whole picture is warm: wood background
        return body_mask_fallback(img)
    return hull


def body_mask_fallback(img):
    """Stage 1 on wood: pixels that differ from a large median-filtered copy (the background estimate)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    diff = np.linalg.norm(lab.astype(np.float32) - cv2.medianBlur(lab, 151).astype(np.float32), axis=2)
    _, mask = cv2.threshold(np.clip(diff * 5, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return central_blob_hull(cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk(17)), cv2.MORPH_CLOSE, disk(25)))


def align(img, mask):
    """Stage 2. Rotate so the long side of the mask's minimum-area rectangle is horizontal, then crop.
    Returns the aligned image, its mask, the 2x3 rotation matrix and the crop offset (to map points)."""
    (cx, cy), (w, h), angle = cv2.minAreaRect(cv2.findNonZero(mask))
    if w < h:
        angle += 90
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    size = mask.shape[1::-1]
    rot_img = cv2.warpAffine(img, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rot_mask = cv2.warpAffine(mask, M, size, flags=cv2.INTER_NEAREST)
    x, y, w, h = cv2.boundingRect(rot_mask)
    return rot_img[y:y + h, x:x + w], rot_mask[y:y + h, x:x + w], M, (x, y)


def find_bands(aligned, mask, max_bands=4):
    """Stage 3. Score each column of the body by how different it is from the body color (weighted by saturation,
    median over the central rows), and return the x positions of the strongest peaks, left to right."""
    lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    sat = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)[..., 1] / 255.0
    m = mask > 0
    height = m.sum(axis=0)
    body_cols = np.nonzero(height >= 0.7 * height.max())[0]          # thin parts (leads) are left out
    lo, hi = body_cols[0], body_cols[-1]
    body = np.median(lab[:, lo:hi + 1][m[:, lo:hi + 1]], axis=0)
    diff = np.linalg.norm(lab - body, axis=2) * (0.5 + sat)
    score = np.zeros(aligned.shape[1], np.float32)
    for x in range(lo, hi + 1):
        ys = np.nonzero(m[:, x])[0]
        if len(ys) >= 3:
            c, r = int(np.median(ys)), max(1, int(0.2 * len(ys)))
            score[x] = np.median(diff[max(0, c - r):c + r + 1, x])
    seg = uniform_filter1d(score, 3)[lo:hi + 1]
    peaks, props = find_peaks(seg, distance=max(3, (hi - lo) // 14), prominence=max(3.0, 0.1 * seg.max()))
    strongest = np.argsort(props["prominences"])[::-1][:max_bands]
    return sorted(int(peaks[i] + lo) for i in strongest)


def band_features(aligned, mask, x):
    """Median color in a small window at column x, around the body's center: (L, a, b) and (cos h, sin h, S, V)."""
    rows = np.nonzero(mask[:, max(0, x - 1):x + 2].any(axis=1))[0]
    cy = int(np.median(rows)) if len(rows) else aligned.shape[0] // 2
    r = max(2, int(0.15 * (mask[:, x] > 0).sum()))
    win = aligned[max(0, cy - r):cy + r + 1, max(0, x - 1):x + 2]
    lab = np.median(cv2.cvtColor(win, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    hue = np.deg2rad(hsv[:, 0] * 2)
    ang = np.arctan2(np.median(np.sin(hue)), np.median(np.cos(hue)))
    return lab, np.array([np.cos(ang), np.sin(ang), np.median(hsv[:, 1]), np.median(hsv[:, 2])])


def analyze(img, max_bands=CANDIDATES):
    """Stages 1-3 plus features for one BGR photo: up to 7 candidate bands, each described in CIELAB and in HSV,
    both as its own color and relative to the body color of the same photo (a per-photo white balance).
    None if no resistor is found."""
    scale = WIDTH / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = body_mask(small)
    if mask is None:
        return None
    aligned, amask, M, offset = align(small, mask)
    xs = find_bands(aligned, amask, max_bands)
    body = aligned[amask > 0].reshape(-1, 1, 3)
    body_lab = np.median(cv2.cvtColor(body, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
    body_sv = np.median(cv2.cvtColor(body, cv2.COLOR_BGR2HSV).reshape(-1, 3)[:, 1:], axis=0)
    lab, hsv = [], []
    for x in xs:
        l, h = band_features(aligned, amask, x)
        lab.append(np.concatenate([l, l - body_lab]))
        hsv.append(np.concatenate([h, h[2:] - body_sv]))
    return dict(scale=scale, aligned=aligned, mask=amask, M=M, offset=offset, xs=xs, lab=lab, hsv=hsv)


def choose_bands(log_p, classes):
    """Stages 4-5 together. log_p: log-probabilities (candidates x classes, including 'none').
    Picks 4 candidates and their colors jointly so that they form a valid code (band 1-2 digit colors,
    band 3 digit or gold, band 4 gold), in either reading direction.
    Returns (ohms, colors, chosen candidate indices in reading order) or (None, None, None)."""
    idx = {c: k for k, c in enumerate(classes)}
    digits = [idx[c] for c in DIGITS if c in idx]
    mults = digits + [idx["gold"]]
    n, best = len(log_p), (-np.inf, None, None)
    for combo in combinations(range(n), 4):
        rest = sum(log_p[j, idx["none"]] for j in range(n) if j not in combo)
        for a, b, c, d in (combo, combo[::-1]):
            ka, kb = max(digits, key=lambda k: log_p[a, k]), max(digits, key=lambda k: log_p[b, k])
            kc = max(mults, key=lambda k: log_p[c, k])
            total = log_p[a, ka] + log_p[b, kb] + log_p[c, kc] + log_p[d, idx["gold"]] + rest
            if total > best[0]:
                best = (total, [classes[ka], classes[kb], classes[kc], "gold"], [a, b, c, d])
    if best[1] is None:
        return None, None, None
    return decode(best[1]), best[1], best[2]


def decode(colors):
    """Stage 5. Four colors, left to right -> ohms (None if not a valid code). Reversed if gold comes first."""
    if colors[0] == "gold" and colors[-1] != "gold":
        colors = colors[::-1]
    d1, d2, mult = colors[:3]
    if d1 not in DIGITS or d2 not in DIGITS or not (mult in DIGITS or mult == "gold"):
        return None
    exp = DIGITS.index(mult) if mult in DIGITS else -1
    return (10 * DIGITS.index(d1) + DIGITS.index(d2)) * 10.0 ** exp


def ohms_from_name(file_name):
    """'4B-4R3-T5-7_jpg.rf.x.jpg' -> 4.3 (the letter is the decimal point and the unit)."""
    whole, unit, frac = re.match(r"^4B-(\d+)([RKM])(\d*)-T5", file_name).groups()
    return float(f"{whole}.{frac or 0}") * {"R": 1, "K": 1e3, "M": 1e6}[unit]
