"""Compare models on the same images, with every model's classes mapped to the 10 thesis objects.

  python dataset_tools/evaluate.py --set public:v1_baseline --models ours=path.pt keith=path.pt coco=yolo26s.pt
  python dataset_tools/evaluate.py --set own_test --models ours=best.pt ...
Writes CSV files to dataset_thesis/eval/. 'public' results are indicative only (stock photos, partly
auto-labelled). SO1 numbers must come from own_test. 'Target selection' is the share of multi-object
photos where the pick closest to the centre is right; it is NOT the SO4 grasp success.
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import CLASSES, DATA, FINE_TO_CLASS, ROOT
from fetch_public import RAW, iou

sys.path.insert(0, ROOT)
import pipeline_logic as pl

CONF = 0.45     # live app's YOLO_CONF
LIVE = 0.80     # thesis rule
SPEC_TO_CLASS = {pl.grip_spec_for_name(c)["name"]: c for c in CLASSES}


def to_class(name):
    spec = pl.grip_spec_for_name(name)
    return SPEC_TO_CLASS[spec["name"]] if spec else None


def load_set(which, only="coco_,oiv_"):
    items = []
    if which.startswith("public:"):
        out = os.path.join(DATA, "build", which.split(":")[1])
        for p in sorted(glob.glob(os.path.join(out, "val", "images", "*.jpg"))):
            if not os.path.basename(p).startswith(tuple(only.split(","))):
                continue                      # Keith's photos are never in val; "oiv_" skips COCO photos that COCO-pretrained models may have seen
            gts = []
            label = os.path.join(out, "val", "labels", os.path.splitext(os.path.basename(p))[0] + ".txt")
            for l in open(label):
                c, x, y, w, h = map(float, l.split())
                gts.append((CLASSES[int(c)], [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
            items.append({"path": p, "gt": gts, "camera": "public"})
    else:
        for l in open(os.path.join(RAW, "own_reviewed.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r["split"] == "test":
                items.append({"path": os.path.normpath(os.path.join(DATA, r["file"])), "camera": r["camera"],
                              "gt": [(FINE_TO_CLASS[b["fine"]], b["xyxy"]) for b in r["boxes"] if FINE_TO_CLASS[b["fine"]]]})
    return items


def ap50(scored, n):
    if not n or not scored:
        return float("nan") if not n else 0.0
    scored = sorted(scored, reverse=True)
    tp = np.cumsum([t for _, t in scored])
    prec = tp / np.arange(1, len(scored) + 1)
    rec = tp / n
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.trapezoid(np.interp(np.linspace(0, 1, 101), np.r_[0, rec, rec[-1] + 1e-6, 1], np.r_[prec[0], prec, 0, 0]),
                              np.linspace(0, 1, 101)))


def run(model, items, imgsz):
    names = {i: to_class(n) for i, n in model.names.items()}
    n_gt, scored, tp, fp, high, ok_img = (collections.Counter() for _ in range(6))
    scored = collections.defaultdict(list)
    conf_m = collections.Counter()
    sel_ok = sel_n = 0
    for it in items:
        res = model.predict(it["path"], conf=0.01, imgsz=imgsz, verbose=False, device=0)[0]
        det = sorted(((float(b.conf[0]), names[int(b.cls[0])], b.xyxyn[0].tolist()) for b in res.boxes
                      if names[int(b.cls[0])]), key=lambda d: -d[0])
        for c, _ in it["gt"]:
            n_gt[c] += 1
        used = set()
        for s, c, b in det:
            j = max((k for k, (gc, gb) in enumerate(it["gt"]) if gc == c and k not in used and iou(gb, b) >= 0.5),
                    key=lambda k: iou(it["gt"][k][1], b), default=None)
            good = j is not None
            if good:
                used.add(j)
            scored[c].append((s, good))
            if s >= CONF:
                tp[c] += good
                fp[c] += not good
                high[c] += good and s >= LIVE
        # confusion at live candidate threshold, independent of class
        live = [d for d in det if d[0] >= CONF]
        for gc, gb in it["gt"]:
            m = max(live, key=lambda d: iou(gb, d[2]), default=None)
            conf_m[(gc, m[1] if m and iou(gb, m[2]) >= 0.5 else "missed")] += 1
        if len(it["gt"]) >= 2:
            dist = lambda b: ((b[0] + b[2]) / 2 - .5) ** 2 * 1.78 + ((b[1] + b[3]) / 2 - .5) ** 2
            want = min(it["gt"], key=lambda g: dist(g[1]))[0]
            h, w = res.orig_shape
            pick = pl.select_target_object([[b[0] * w, b[1] * h, b[2] * w, b[3] * h, s, CLASSES.index(c)] for s, c, b in live], w, h)
            sel_n += 1
            sel_ok += pick is not None and CLASSES[pick["class_id"]] == want
    supported = set(names.values()) - {None}
    rows = []
    for c in CLASSES:
        if c not in supported:
            rows.append([c, n_gt[c]] + ["not supported"] * 5)
            continue
        right = conf_m[(c, c)]
        rows.append([c, n_gt[c], *(f"{x:.3f}" for x in (
            tp[c] / max(1, tp[c] + fp[c]), tp[c] / max(1, n_gt[c]), ap50(scored[c], n_gt[c]),
            right / max(1, n_gt[c]), high[c] / max(1, tp[c])))])
    return rows, conf_m, (sel_ok, sel_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--only", default="coco_,oiv_", help='public set only, e.g. "oiv_"')
    args = ap.parse_args()
    from ultralytics import YOLO
    items = load_set(args.set, args.only)
    if not items:
        ap.error(f"No evaluation images found for {args.set!r} with filter {args.only!r}")
    out = os.path.join(DATA, "eval")
    os.makedirs(out, exist_ok=True)
    head = ["class", "boxes", "precision", "recall", "AP50", "recognition", "share>=0.80"]
    for cam in sorted({i["camera"] for i in items}):
        sub = [i for i in items if i["camera"] == cam]
        for m in args.models:
            name, path = m.split("=", 1)
            rows, conf_m, (a, n) = run(YOLO(path), sub, args.imgsz)
            print(f"\n== {name} on {args.set} / {cam} ({len(sub)} images)   target selection {a}/{n}")
            print("".join(f"{h:>14}" for h in head))
            for r in rows:
                print("".join(f"{str(x):>14}" for x in r))
            stem = f"{args.set.replace(':', '_')}_{cam}_{args.only.replace(',', '')}_{name}"
            with open(os.path.join(out, stem + ".csv"), "w", newline="") as f:
                csv.writer(f).writerows([head] + rows + [["target_selection", n, a / max(1, n)]])
            with open(os.path.join(out, stem + "_confusion.csv"), "w", newline="") as f:
                cols = CLASSES + ["missed"]
                csv.writer(f).writerows([["truth vs predicted"] + cols] + [[c] + [conf_m[(c, k)] for k in cols] for c in CLASSES])


if __name__ == "__main__":
    main()
