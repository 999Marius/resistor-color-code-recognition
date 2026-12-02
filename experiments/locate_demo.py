"""Prototype: find the small resistor in a ResistorNet photo (classical, no training).

Idea: estimate the local background with a large median filter (a small object disappears in it),
keep the pixels that differ most from it, and pick the blob that is both different and colorful.

Usage: python locate_demo.py        -> writes locate_sheet.png (24 random photos with the found box)
"""
import random
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(r"F:\a4-s1\prs\data\kagglehub_cache\datasets\eralpozcan\resistor-dataset\versions\1")


def locate(bgr, kernel=121, percentile=98.5):
    """Returns (x, y, w, h) of the blob most likely to be the resistor."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    background = cv2.medianBlur(lab, kernel)                       # a small object vanishes in this
    diff = np.linalg.norm(lab.astype(np.float32) - background.astype(np.float32), axis=2)
    saturation = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1] / 255.0
    score_map = diff * (saturation + 0.15)                         # colorful differences count more
    mask = (diff > np.percentile(diff, percentile)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = max(range(1, n), key=lambda k: score_map[labels == k].sum())
    # center on the most colorful spot of the blob: the bands, not the thin leads
    blob = labels == best
    smooth = cv2.GaussianBlur(np.where(blob, score_map, 0).astype(np.float32), (0, 0), 7)
    cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
    half = 60
    return int(cx) - half, int(cy) - half, 2 * half, 2 * half


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    files = sorted(ROOT.rglob("*.jpg"))
    random.seed(seed)
    pick = random.sample(files, 24)
    tile = 230
    sheet = np.full((4 * tile, 6 * tile, 3), 255, np.uint8)
    for i, f in enumerate(pick):
        img = cv2.imread(str(f))
        x, y, w, h = locate(img)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 4)
        small = cv2.resize(img, (tile, tile))
        sheet[(i // 6) * tile:(i // 6 + 1) * tile, (i % 6) * tile:(i % 6 + 1) * tile] = small
    out = "locate_sheet.png" if seed == 11 else f"locate_sheet_seed{seed}.png"
    cv2.imwrite(out, sheet)
    print("saved", out)
