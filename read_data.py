"""Read the Roboflow 'Resistor_value' v3 dataset (COCO export): count the photos, turn each file name
into a resistance value and the band colors it implies, and compare with the labeled boxes.

Usage: python read_data.py [folder]      (default folder: data/roboflow_v3)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/roboflow_v3")
COLORS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "gray", "white"]
UNITS = {"R": 1, "K": 1e3, "M": 1e6}


def parse(file_name):
    """'4B-4R3-T5-7_jpg.rf.x.jpg' -> 4.3 ohms (the letter is the decimal point: 4R3, 1K8, 100K); None if not understood."""
    m = re.match(r"^4B-(\d+)([RKM])(\d*)-T5", file_name)
    if not m:
        return None
    whole, unit, fraction = m.groups()
    return float(f"{whole}.{fraction or 0}") * UNITS[unit]


def bands(ohms):
    """4.3 ohms -> yellow, orange, gold, gold (digits, multiplier, tolerance)."""
    exp = 0
    while ohms >= 100:
        ohms /= 10
        exp += 1
    while ohms < 10:
        ohms *= 10
        exp -= 1
    digits = round(ohms)
    multiplier = COLORS[exp] if exp >= 0 else {-1: "gold", -2: "silver"}[exp]
    return [COLORS[digits // 10], COLORS[digits % 10], multiplier, "gold"]


for split in ("train", "valid", "test"):
    coco = json.load(open(DATA / split / "_annotations.coco.json"))
    names = {c["id"]: c["name"].lower() for c in coco["categories"]}
    labeled = {}
    for a in coco["annotations"]:
        labeled.setdefault(a["image_id"], []).append(names[a["category_id"]])
    values = Counter(parse(im["file_name"]) for im in coco["images"])
    sizes = {(im["width"], im["height"]) for im in coco["images"]}
    print(f"{split:5} {len(coco['images'])} photos, {len(values)} values, image size {sizes.pop()}")
    for im in coco["images"][:3 if split == "train" else 0]:
        ohms = parse(im["file_name"])
        print(f"  {im['file_name'].split('_')[0]:12} {ohms:>9,.1f} ohm  expected: {', '.join(bands(ohms))}   labeled boxes: {', '.join(sorted(labeled[im['id']]))}")
