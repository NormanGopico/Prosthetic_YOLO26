"""Contact sheets to check labels by eye. Green = human box, orange = auto box, grey = ignored region.

  python dataset_tools/audit.py sheet --cls pencil --origin auto [--source openverse] [--n 40]
Writes dataset_thesis/audit/<cls>_<origin>_<source>.jpg
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA, FINE_TO_CLASS
from fetch_public import RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sheet"])
    ap.add_argument("--cls", required=True)
    ap.add_argument("--origin", default="auto", choices=["auto", "human", "any"])
    ap.add_argument("--source", default=None)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    hit = lambda b: FINE_TO_CLASS[b["fine"]] == a.cls and (a.origin == "any" or (b["origin"] == "auto") == (a.origin == "auto"))
    recs = [r for r in map(json.loads, open(os.path.join(RAW, "labelled.jsonl"), encoding="utf-8"))
            if any(hit(b) for b in r["boxes"]) and (a.source in (None, r["source"]))]
    random.Random(0).shuffle(recs)
    tiles = []
    for r in recs[:a.n]:
        im = cv2.imread(os.path.normpath(os.path.join(DATA, r["file"])))
        s = 240 / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        px = lambda b: [int(t * d) for t, d in zip(b, (w, h, w, h))]
        for b in r["ignore"]:
            p = px(b)
            cv2.rectangle(im, p[:2], p[2:], (160, 160, 160), 1)
        for b in r["boxes"]:
            p, c = px(b["xyxy"]), FINE_TO_CLASS[b["fine"]]
            col = (200, 0, 200) if c is None else (0, 140, 255) if b["origin"] == "auto" else (0, 220, 0)
            cv2.rectangle(im, p[:2], p[2:], col, 2 if hit(b) else 1)
            cv2.putText(im, f"{b['fine']}{int(100 * b['score']) if 'score' in b else ''}", (p[0], max(9, p[1] - 2)), 0, 0.35, col, 1, cv2.LINE_AA)
        t = np.full((240, 240, 3), 30, np.uint8)
        t[:h, :w] = im
        tiles.append(t)
    if not tiles:
        raise SystemExit("no images")
    while len(tiles) % 8:
        tiles.append(np.full((240, 240, 3), 30, np.uint8))
    os.makedirs(os.path.join(DATA, "audit"), exist_ok=True)
    p = os.path.join(DATA, "audit", f"{a.cls}_{a.origin}_{a.source or 'all'}.jpg")
    cv2.imwrite(p, cv2.vconcat([cv2.hconcat(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
    print(len(recs), "images ->", p)


if __name__ == "__main__":
    main()
