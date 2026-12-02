"""Merge everything into one YOLO dataset with no copies across train and val.

Usage: python dataset_tools/build_dataset.py [--name v1_baseline] [--own-repeat 3]
Reads raw/labelled.jsonl (public + own train/val photos after review).
- Near-identical photos (perceptual hash) are grouped and kept in ONE split.
- Own photos are split by session exactly as they were captured; test photos are never used here.
- Doubtful regions are painted grey. Hard negatives become background images.
"""
import argparse
import collections
import hashlib
import json
import os
import tempfile
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import CLASSES, DATA, FINE_TO_CLASS
from fetch_public import RAW

VAL_FRACTION = 0.12
REPEAT_TO = 900        # scarce classes: repeat training images up to about this many
MAX_REPEAT = 4
MAX_GREY = 0.35
HASH_DIST = 4          # bits (of 64)


def grey_share(r):
    """Share of the photo that would be painted grey (64x64 grid)."""
    m = np.zeros((64, 64), bool)
    for b in r.get("ignore", []) + [b["xyxy"] for b in r["boxes"] if b.get("group")]:
        m[int(b[1] * 64):int(np.ceil(b[3] * 64)), int(b[0] * 64):int(np.ceil(b[2] * 64))] = True
    return float(m.mean())


def own_records():
    p = os.path.join(RAW, "own_reviewed.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def prepare(r):
    img = cv2.imread(os.path.normpath(os.path.join(DATA, r["file"])))
    if img is None:
        return None
    return {**r, "hash": dhash(img), "exact": (img.shape, hashlib.sha256(img).digest())}


def group_ids(recs):
    """Group near-identical images across sources and captures from the same session."""
    parent = list(range(len(recs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    H = np.array([r["hash"] for r in recs], dtype=np.uint64)
    for i in range(len(recs)):
        x = H[i + 1:] ^ H[i]
        if x.size:
            d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            for j in np.nonzero(d <= HASH_DIST)[0]:
                parent[find(i)] = find(i + 1 + int(j))
    first = {}
    for i, r in enumerate(recs):
        if r["source"] == "own":
            key = "own:" + r["session"]
        else:
            continue
        if key in first:
            parent[find(i)] = find(first[key])
        first.setdefault(key, i)
    return [find(i) for i in range(len(recs))]


def write_one(args):
    r, split, out, n = args
    img = cv2.imread(os.path.normpath(os.path.join(DATA, r["file"])))
    if img is None:
        raise OSError(f"Cannot read image during export: {r['file']}")
    h, w = img.shape[:2]
    for b in r.get("ignore", []) + [b["xyxy"] for b in r["boxes"] if b.get("group")]:
        x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(np.ceil(b[2] * w)), int(np.ceil(b[3] * h))
        keep = img.copy()
        img[y1:y2, x1:x2] = 114
        for o in r["boxes"]:            # never paint over a labelled object
            if not o.get("group"):
                a = o["xyxy"]
                ax1, ay1, ax2, ay2 = int(a[0] * w), int(a[1] * h), int(np.ceil(a[2] * w)), int(np.ceil(a[3] * h))
                img[ay1:ay2, ax1:ax2] = keep[ay1:ay2, ax1:ax2]
    s = 1280 / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lines = []
    for b in r["boxes"]:
        cls = FINE_TO_CLASS[b["fine"]]
        if cls is None or b.get("group"):
            continue
        x1, y1, x2, y2 = b["xyxy"]
        lines.append(f"{CLASSES.index(cls)} {(x1 + x2) / 2:.5f} {(y1 + y2) / 2:.5f} {x2 - x1:.5f} {y2 - y1:.5f}")
    stem = f"{r['source']}_{hashlib.md5(r['file'].encode()).hexdigest()[:12]}"
    for k in range(n):
        name = stem + (f"_r{k}" if k else "")
        image_path = os.path.join(out, split, "images", name + ".jpg")
        if not cv2.imwrite(image_path, img, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f"Cannot write image: {image_path}")
        with open(os.path.join(out, split, "labels", name + ".txt"), "w") as f:
            f.write("\n".join(lines))


def classes_of(r):
    return {FINE_TO_CLASS[b["fine"]] for b in r["boxes"] if not b.get("group")} - {None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v1_baseline")
    ap.add_argument("--own-repeat", type=int, default=3)
    args = ap.parse_args()
    out = os.path.join(DATA, "build", args.name)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists. Choose another --name.")
    recs = [json.loads(l) for l in open(os.path.join(RAW, "labelled.jsonl"), encoding="utf-8")]
    recs = [r for r in recs if r["source"] != "own"] + own_records()
    bad = set()
    p = os.path.join(RAW, "rejected.txt")           # files rejected in review, one per line
    if os.path.exists(p):
        bad = {l.strip() for l in open(p, encoding="utf-8") if l.strip()}
    recs = [r for r in recs if r["file"] not in bad]
    n0 = len(recs)
    recs = [r for r in recs if (r["source"] == "own" and r["split"] == "test") or grey_share(r) <= MAX_GREY]
    print(f"dropped {n0 - len(recs)} photos that would be more than {MAX_GREY:.0%} grey")
    with ThreadPoolExecutor(12) as ex:
        readable = []
        for record, prepared in zip(recs, ex.map(prepare, recs)):
            if prepared is None:
                if record["source"] == "own":
                    raise SystemExit(f"Cannot read reviewed capture: {record['file']}")
                print(f"Skipping unreadable source image: {record['file']}")
                continue
            readable.append(prepared)
        recs = readable
    gid = group_ids(recs)
    groups = collections.defaultdict(list)
    for r, g in zip(recs, gid):
        groups[g].append(r)
    train, val, dup, held_out = [], [], 0, 0
    for rs in groups.values():
        own = [r for r in rs if r["source"] == "own"]
        own_splits = {r["split"] for r in own}
        if "test" in own_splits:
            held_out += len(rs)
            continue
        if len(own_splits) > 1:
            sessions = ", ".join(sorted({r["session"] for r in own}))
            raise SystemExit(f"Near-duplicate capture group spans train and val: {sessions}")
        if own:
            split = own[0]["split"]
            if split == "val":
                rs = [r for r in rs if r["source"] != "keith"]
        else:
            key = hashlib.md5(min(r["id"] for r in rs).encode()).hexdigest()
            split = "val" if int(key[:8], 16) / 0xFFFFFFFF < VAL_FRACTION else "train"
            if any(r["source"] == "keith" for r in rs):
                split = "train"
        exact = collections.defaultdict(list)
        for r in rs:
            exact[r["exact"]].append(r)
        dup += len(rs) - len(exact)
        unique = [max(copies, key=lambda r: (r["source"] == "own", sum(
            not b.get("group") and FINE_TO_CLASS[b["fine"]] is not None for b in r["boxes"]
        ))) for copies in exact.values()]
        (val if split == "val" else train).extend(unique)
    print(f"Excluded {held_out} own test or test-linked photos")
    if not train or not val:
        raise SystemExit("The build needs readable images in both train and val.")
    count = collections.Counter(c for r in train for c in classes_of(r))
    jobs = []
    for r in train:
        cs = classes_of(r)
        n = max([1] + [min(MAX_REPEAT, round(REPEAT_TO / count[c])) for c in cs])
        if r["source"] == "own":
            n = max(n, args.own_repeat)
        jobs.append((r, "train", out, n))
    jobs += [(r, "val", out, 1) for r in val]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out)) as staging:
        dataset = os.path.join(staging, "dataset")
        for sp in ("train", "val"):
            for d in ("images", "labels"):
                os.makedirs(os.path.join(dataset, sp, d))
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(write_one, ((r, sp, dataset, n) for r, sp, _, n in jobs)))
        with open(os.path.join(dataset, "data.yaml"), "w", encoding="utf-8") as f:
            f.write(f"path: {json.dumps(out.replace(os.sep, '/'))}\ntrain: train/images\nval: val/images\nnc: {len(CLASSES)}\nnames: {CLASSES}\n")
        with open(os.path.join(dataset, "sources.jsonl"), "w", encoding="utf-8") as f:
            for r, sp, _, n in jobs:
                f.write(json.dumps({k: r.get(k) for k in ("file", "source", "license", "author", "url")} | {"split": sp, "repeat": n}) + "\n")
        os.rename(dataset, out)
    print(f"exact duplicates removed: {dup}; train {len(train)} photos ({sum(j[3] for j in jobs if j[1] == 'train')} with repeats), val {len(val)}")
    print(f"{'class':12}{'train img':>10}{'train box':>10}{'val img':>9}{'val box':>9}")
    for c in CLASSES:
        f = lambda rs: (sum(c in classes_of(r) for r in rs), sum(not b.get("group") and FINE_TO_CLASS[b["fine"]] == c for r in rs for b in r["boxes"]))
        a, b = f(train), f(val)
        print(f"{c:12}{a[0]:10}{a[1]:10}{b[0]:9}{b[1]:9}")
    print("multi-class training photos:", sum(len(classes_of(r)) > 1 for r in train),
          "| background photos:", sum(not classes_of(r) for r in train))


if __name__ == "__main__":
    main()
