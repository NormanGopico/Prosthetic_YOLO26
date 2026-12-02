"""Independent check: does any validation photo have a near-copy in train?

Usage: python dataset_tools/check_leak.py v1_baseline
Uses a finer hash (256 bits) than build_dataset.py, so it can catch what the builder missed.
"""
import glob
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA


def fine_hash(path):
    g = cv2.resize(cv2.imread(path, 0), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def main():
    root = os.path.join(DATA, "build", sys.argv[1])
    files = {s: [f for f in sorted(glob.glob(os.path.join(root, s, "images", "*.jpg"))) if not re.search(r"_r\d+\.jpg$", f)]
             for s in ("train", "val")}
    with ThreadPoolExecutor(12) as ex:
        H = {s: np.stack(list(ex.map(fine_hash, files[s]))) for s in files}
    pairs = []
    for i, x in enumerate(H["val"]):
        d = np.unpackbits(H["train"] ^ x, axis=1).sum(1)
        j = int(d.argmin())
        if d[j] <= 45:
            pairs.append((int(d[j]), files["val"][i], files["train"][j]))
    print(f"train {len(files['train'])}, val {len(files['val'])}")
    for t in (10, 20, 30, 45):
        print(f"val photos with a train photo within {t} of 256 bits: {sum(p[0] <= t for p in pairs)}")
    for d, a, b in sorted(pairs)[:12]:
        print(d, os.path.basename(a), os.path.basename(b))


if __name__ == "__main__":
    main()
