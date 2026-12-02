"""Independent check: does any validation photo have a near-copy in train?

Usage: python dataset_tools/check_leak.py v1_baseline
Uses a finer hash (256 bits) than build_dataset.py, so it can catch what the builder missed.
"""
import argparse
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
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    g = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    args = parser.parse_args()
    root = os.path.join(DATA, "build", args.build)
    files = {s: [f for f in sorted(glob.glob(os.path.join(root, s, "images", "*.jpg"))) if not re.search(r"_r\d+\.jpg$", f)]
             for s in ("train", "val")}
    if not all(files.values()):
        parser.error("The build must contain both train and validation images.")
    try:
        with ThreadPoolExecutor(12) as ex:
            H = {s: np.stack(list(ex.map(fine_hash, files[s]))) for s in files}
    except ValueError as error:
        parser.error(str(error))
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
