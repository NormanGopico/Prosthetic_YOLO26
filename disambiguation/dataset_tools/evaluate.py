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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import CLASSES, DATA, FINE_TO_CLASS, ROOT
from fetch_public import RAW, iou

sys.path.insert(0, ROOT)
import pipeline_logic as pl
from pipeline_logic import CONF_THRESHOLD as LIVE, FRAME_HEIGHT, FRAME_WIDTH, YOLO_CONF as CONF

SPEC_TO_CLASS = {pl.grip_spec_for_name(c)["name"]: c for c in CLASSES}


def to_class(name):
    spec = pl.grip_spec_for_name(name)
    return SPEC_TO_CLASS.get(spec["name"]) if spec else None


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
    elif which == "own_test":
        for l in open(os.path.join(RAW, "own_reviewed.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r["split"] == "test":
                items.append({"path": os.path.normpath(os.path.join(DATA, r["file"])), "camera": r["camera"],
                              "gt": [(FINE_TO_CLASS[b["fine"]], b["xyxy"]) for b in r["boxes"] if not b.get("group") and FINE_TO_CLASS[b["fine"]]]})
    else:
        raise ValueError(f"Unknown evaluation set: {which!r}")
    return items


def ap50(scored, n):
    """101-point interpolated AP at IoU 0.50."""
    if not n:
        return float("nan")
    if not scored:
        return 0.0
    ranked = sorted(scored, key=lambda row: row[0], reverse=True)
    tp = np.cumsum([matched for _, matched in ranked])
    precision = tp / np.arange(1, len(ranked) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(tp / n, np.linspace(0, 1, 101))
    return float(np.append(precision, 0.0)[indices].mean())


def match_confusion(truth, detections):
    """Pair boxes one-to-one by descending IoU, independent of class."""
    overlaps = []
    for i, (_, expected) in enumerate(truth):
        for j, (_, _, predicted) in enumerate(detections):
            overlap = iou(expected, predicted)
            if overlap >= 0.5:
                overlaps.append((overlap, i, j))
    pairs = {}
    used = set()
    for _, i, j in sorted(overlaps, key=lambda row: -row[0]):
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    counts = collections.Counter(
        (name, detections[pairs[i]][1] if i in pairs else "missed")
        for i, (name, _) in enumerate(truth)
    )
    counts.update(("background", name) for j, (_, name, _) in enumerate(detections) if j not in used)
    return counts


def target_selected(truth, detections):
    """Score the actual closest instance with the live head-only grip gate."""
    def distance(box):
        x1, y1, x2, y2 = box
        return (((x1 + x2) / 2 - 0.5) * FRAME_WIDTH) ** 2 + (((y1 + y2) / 2 - 0.5) * FRAME_HEIGHT) ** 2

    expected_class, expected_box = min(truth, key=lambda row: distance(row[1]))
    pick = pl.select_target_object(
        [[x1 * FRAME_WIDTH, y1 * FRAME_HEIGHT, x2 * FRAME_WIDTH, y2 * FRAME_HEIGHT, score, CLASSES.index(name)]
         for score, name, (x1, y1, x2, y2) in detections],
        FRAME_WIDTH, FRAME_HEIGHT,
    )
    if pick is None or pick["confidence"] < LIVE or CLASSES[pick["class_id"]] != expected_class:
        return False
    x1, y1, x2, y2 = pick["bbox"]
    return iou(expected_box, [x1 / FRAME_WIDTH, y1 / FRAME_HEIGHT, x2 / FRAME_WIDTH, y2 / FRAME_HEIGHT]) >= 0.5


def run(model, items, imgsz, device=None):
    model_names = model.names
    names = {i: to_class(n) for i, n in (model_names.items() if isinstance(model_names, dict) else enumerate(model_names))}
    n_gt, tp, fp, high = (collections.Counter() for _ in range(4))
    scored = collections.defaultdict(list)
    conf_m = collections.Counter()
    sel_ok = sel_n = 0
    for it in items:
        res = model.predict(it["path"], conf=0.001, imgsz=imgsz, verbose=False, device=device)[0]
        det = sorted(((float(b.conf[0]), names[int(b.cls[0])], b.xyxyn[0].tolist()) for b in res.boxes
                      if names.get(int(b.cls[0]))), key=lambda d: -d[0])
        for c, _ in it["gt"]:
            n_gt[c] += 1
        used = set()
        for score, name, box in det:
            j = max((k for k, (gc, gb) in enumerate(it["gt"]) if gc == name and k not in used and iou(gb, box) >= 0.5),
                    key=lambda k: iou(it["gt"][k][1], box), default=None)
            good = j is not None
            if good:
                used.add(j)
            scored[name].append((score, good))
            if score >= CONF:
                tp[name] += good
                fp[name] += not good
                high[name] += good and score >= LIVE
        live = [d for d in det if d[0] >= CONF]
        conf_m.update(match_confusion(it["gt"], live))
        if len(it["gt"]) >= 2:
            sel_n += 1
            sel_ok += target_selected(it["gt"], live)
    supported = set(names.values()) - {None}
    rows = []
    for name in CLASSES:
        if name not in supported:
            rows.append([name, n_gt[name]] + ["not supported"] * 5)
            continue
        right = conf_m[(name, name)]
        metrics = (
            tp[name] / (tp[name] + fp[name]) if tp[name] + fp[name] else float("nan"),
            tp[name] / n_gt[name] if n_gt[name] else float("nan"),
            ap50(scored[name], n_gt[name]),
            right / n_gt[name] if n_gt[name] else float("nan"),
            high[name] / tp[name] if tp[name] else float("nan"),
        )
        rows.append([name, n_gt[name], *(f"{value:.3f}" for value in metrics)])
    return rows, conf_m, (sel_ok, sel_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", help="Inference device, e.g. cpu or 0 (default: automatic)")
    ap.add_argument("--only", default="coco_,oiv_", help='public set only, e.g. "oiv_"')
    args = ap.parse_args()
    from ultralytics import YOLO
    try:
        items = load_set(args.set, args.only)
    except (ValueError, OSError) as error:
        ap.error(str(error))
    if not items:
        ap.error(f"No evaluation images found for {args.set!r} with filter {args.only!r}")
    out = os.path.join(DATA, "eval")
    os.makedirs(out, exist_ok=True)
    head = ["class", "boxes", "precision", "recall", "AP50", "recognition", "share>=0.80"]
    for cam in sorted({i["camera"] for i in items}):
        sub = [i for i in items if i["camera"] == cam]
        for m in args.models:
            name, path = m.split("=", 1)
            rows, conf_m, (a, n) = run(YOLO(path), sub, args.imgsz, args.device)
            print(f"\n== {name} on {args.set} / {cam} ({len(sub)} images)   target selection {a}/{n}")
            print("".join(f"{h:>14}" for h in head))
            for r in rows:
                print("".join(f"{str(x):>14}" for x in r))
            stem = f"{args.set.replace(':', '_')}_{cam}_{args.only.replace(',', '')}_{name}"
            with open(os.path.join(out, stem + ".csv"), "w", newline="") as f:
                csv.writer(f).writerows([head] + rows)
            with open(os.path.join(out, stem + "_target.csv"), "w", newline="") as f:
                csv.writer(f).writerows([["correct", "eligible", "accuracy"], [a, n, a / n if n else "nan"]])
            with open(os.path.join(out, stem + "_confusion.csv"), "w", newline="") as f:
                cols = CLASSES + ["missed"]
                csv.writer(f).writerows([["truth vs predicted"] + cols] + [[c] + [conf_m[(c, k)] for k in cols] for c in CLASSES + ["background"]])


if __name__ == "__main__":
    main()
