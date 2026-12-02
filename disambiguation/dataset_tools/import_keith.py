"""Convert Keith's Roboflow datasets: one copy per source photo, boxes as fine labels.

Prefers the plain copy over augmented ones. Only copies with files really pulled from LFS.
Output: dataset_thesis/raw/keith.jsonl (images stay in Prosthetic_YOLO26, read-only).
"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA, ROOT

FINE = {"apple": "apple", "book": "book", "can": "can", "fork": "fork", "keys": "key",
        "pencil": "pencil", "smartphone": "phone", "spoon": "spoon", "wallet": "wallet"}
URL = {}


def boxes(label, fine):
    out = []
    if not os.path.exists(label):
        return out
    for line in open(label):
        v = [float(x) for x in line.split()[1:]]
        if len(v) == 4:
            x, y, w, h = v
            b = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        elif len(v) >= 6:                    # polygon
            b = [min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])]
        else:
            continue
        b = [min(1, max(0, t)) for t in b]
        if b[2] - b[0] > 0.004 and b[3] - b[1] > 0.004:
            out.append({"fine": fine, "xyxy": b, "origin": "keith", "group": False})
    return out


def black_fraction(path):
    """Augmented copies have baked-in black corners / squares; plain photos almost never do."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return 1.0 if g is None else float((cv2.resize(g, (160, 160), interpolation=cv2.INTER_NEAREST) < 3).mean())


def main():
    recs, dropped = [], 0
    for folder, fine in FINE.items():
        base = os.path.join(ROOT, "Prosthetic_YOLO26", f"dataset_{folder}")
        m = re.search(r"url: (\S+)", open(os.path.join(base, "data.yaml"), encoding="utf-8").read())
        url = m[1] if m else ""
        groups = {}
        for f in glob.glob(os.path.join(base, "*", "images", "*.jpg")):
            if os.path.getsize(f) > 1000:
                groups.setdefault(os.path.basename(f).split(".rf.")[0], []).append(f)
        n = 0
        for src, files in sorted(groups.items()):
            frac, best = min((black_fraction(f), f) for f in files)
            if folder == "can" and frac > 0.01:
                dropped += 1
                continue
            lab = os.path.join(os.path.dirname(os.path.dirname(best)), "labels", os.path.basename(best)[:-4] + ".txt")
            b = boxes(lab, fine)
            if not b:
                continue
            recs.append({"id": f"{folder}_{src}", "source": "keith", "file": os.path.relpath(best, DATA).replace("\\", "/"),
                         "license": "CC BY 4.0", "author": url, "url": url, "boxes": b})
            n += 1
        print(f"{folder:12} {n} photos")
    os.makedirs(os.path.join(DATA, "raw"), exist_ok=True)
    with open(os.path.join(DATA, "raw", "keith.jsonl"), "w", encoding="utf-8") as w:
        for r in recs:
            w.write(json.dumps(r) + "\n")
    print(f"total {len(recs)}; cans dropped for baked-in noise/black squares: {dropped}")


if __name__ == "__main__":
    main()
