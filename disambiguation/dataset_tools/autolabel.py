"""Find thesis objects that nobody labelled, so they are not taught as background.

  python dataset_tools/autolabel.py predict     run the big models once, cache raw results
  python dataset_tools/autolabel.py calibrate   how reliable each label is, using human boxes
  python dataset_tools/autolabel.py apply       write raw/labelled.jsonl

Human boxes are never changed or removed. A confident new box is added (origin "auto").
A doubtful one becomes an "ignore" box: build_dataset.py paints it grey so the model
learns neither "object" nor "background" from it.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA, FINE_TO_CLASS
from fetch_public import COCO_FINE, RAW, iou

# Openverse was tried and dropped after viewing the sheets (wrong or missing boxes).
SOURCES = ["coco", "oiv", "keith", "own"]
# Calibration only sees images known to contain the object, so it is too optimistic elsewhere.
# After viewing contact sheets: never auto-labelled on public photos (doubtful spots go grey) ...
NEVER_AUTO = {"key", "wallet", "pencil", "bath_pouf"}
# ... and these need at least this score.
MIN_SCORE = {"can": 0.65, "smartphone": 0.88, "bottle": 0.9, "book": 0.9, "apple": 0.85, "utensil": 0.45}
MODELS = os.path.join(DATA, "models")
CACHE = os.path.join(RAW, "pred_cache.jsonl")
THRESH = os.path.join(RAW, "thresholds.json")
PROMPTS = {  # text prompt -> fine label (negatives compete so a pen is not called a pencil)
    "key": "key", "bunch of keys": "key", "wallet": "wallet", "bottle": "bottle", "soda can": "can", "tin can": "can",
    "book": "book", "smartphone": "phone", "cell phone": "phone", "tablet computer": "tablet", "fork": "fork",
    "spoon": "spoon", "pencil": "pencil", "apple": "apple", "mesh bath pouf": "bath_pouf", "shower puff": "bath_pouf",
    "orange fruit": "orange", "peach": "peach", "pen": "pen", "marker pen": "pen", "remote control": "remote", "mug": "mug",
    "handbag": "handbag", "knife": "knife", "ball": "ball", "plush toy": "plush", "kitchen sponge": "kitchen_sponge",
    "scrunchie": "scrunchie", "spray can": "spray_can", "paintbrush": None, "notebook computer": None, "keyboard": None,
    "cup": "mug", "jar": None, "tomato": None, "flower": None, "crayon": "pen"}
COCO_EXHAUSTIVE = set(COCO_FINE.values())


def records():
    for s in SOURCES:
        p = os.path.join(RAW, f"{s}.jsonl")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                yield json.loads(line)


def predict():
    import torch
    from ultralytics import YOLO, YOLOE
    os.makedirs(MODELS, exist_ok=True)
    os.chdir(MODELS)
    done = set()
    if os.path.exists(CACHE):
        done = {json.loads(l)["file"] for l in open(CACHE, encoding="utf-8")}
    todo = [r for r in records() if r["file"] not in done]
    print(f"{len(todo)} images to run, {len(done)} cached", flush=True)
    e = YOLOE("yoloe-26x-seg.pt")
    e.set_classes(list(PROMPTS))
    c = YOLO("yolo26x.pt")
    names = list(PROMPTS.values())
    with open(CACHE, "a", encoding="utf-8") as w:
        for k, r in enumerate(todo):
            path = os.path.normpath(os.path.join(DATA, r["file"]))
            out = []
            try:
                for tag, m, conf in (("yoloe", e, 0.08), ("coco", c, 0.15)):
                    res = m.predict(path, conf=conf, imgsz=640, verbose=False, device=0, half=True)[0]
                    for b in res.boxes:
                        ci = int(b.cls[0])
                        fine = names[ci] if tag == "yoloe" else COCO_FINE.get(c.names[ci])
                        if fine is None and tag == "coco":
                            continue
                        out.append([tag, fine, round(float(b.conf[0]), 3), [round(v, 4) for v in b.xyxyn[0].tolist()]])
            except Exception as ex:
                print("skip", r["file"], ex, flush=True)
                continue
            w.write(json.dumps({"file": r["file"], "pred": out}) + "\n")
            if k % 500 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
                torch.cuda.empty_cache()


def contain(a, b):
    """Share of the smaller box that lies inside the other one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9)


def candidates(pred):
    """Merge both models; the strongest label wins a region. Returns [fine, score, xyxy, agree]."""
    out = []
    for tag, fine, conf, xyxy in sorted(pred, key=lambda p: -p[2]):
        hit = next((o for o in out if iou(o[2], xyxy) > 0.55), None)
        if hit is None:
            out.append([fine, conf, xyxy, False, tag])
        elif hit[0] is not None and fine is not None and hit[4] != tag and FINE_TO_CLASS[fine] == FINE_TO_CLASS[hit[0]]:
            hit[3] = True
            hit[1] = 1 - (1 - hit[1]) * (1 - conf)      # both models agree -> more certain
    return out


def exhaustive(rec):
    """Fine labels whose objects are already all boxed by people in this image."""
    have = {b["fine"] for b in rec["boxes"]}
    if rec["source"] == "coco":
        return have | COCO_EXHAUSTIVE
    return have


def load_cache():
    return {d["file"]: d["pred"] for d in map(json.loads, open(CACHE, encoding="utf-8"))}


def calibrate():
    """Precision of each label on images where people boxed every instance of that label."""
    cache, rows = load_cache(), collections.defaultdict(list)
    n_gt = collections.Counter()
    for r in records():
        if r["source"] not in ("coco", "oiv") or r["file"] not in cache:
            continue
        ok = exhaustive(r)
        human = [b for b in r["boxes"] if not b.get("group") and b.get("origin") != "auto"]
        for b in human:
            n_gt[FINE_TO_CLASS[b["fine"]]] += 1
        used = set()
        predictions = sorted(candidates(cache[r["file"]]), key=lambda p: -p[1])
        for fine, score, xyxy, _, _ in predictions:
            cls = FINE_TO_CLASS.get(fine)
            if cls is None or fine not in ok:
                continue
            if max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) < 0.04:
                continue
            matches = ((i, iou(b["xyxy"], xyxy)) for i, b in enumerate(human)
                       if i not in used and b["fine"] == fine)
            match, overlap = max(matches, key=lambda pair: pair[1], default=(None, 0.0))
            if overlap >= 0.5:
                used.add(match)
            rows[cls].append((score, overlap >= 0.5))
    th = {}
    print(f"{'class':12}{'threshold':>10}{'precision':>10}{'kept':>7}{'of':>7}{'human boxes':>13}")
    for cls, lst in sorted(rows.items()):
        best = None
        for t in [x / 100 for x in range(20, 96, 5)]:
            k = [g for s, g in lst if s >= t]
            if len(k) >= 15 and sum(k) / len(k) >= 0.88:
                best = (t, sum(k) / len(k), len(k))
                break
        th[cls] = best[0] if best else 2.0
        print(f"{cls:12}{th[cls]:10.2f}{(best[1] if best else float('nan')):10.2f}{(best[2] if best else 0):7}{len(lst):7}{n_gt[cls]:13}")
    json.dump(th, open(THRESH, "w"), indent=1)


def apply():
    cache, th = load_cache(), json.load(open(THRESH))
    stat = collections.Counter()
    path = os.path.join(RAW, "labelled.jsonl")
    reviewed = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as previous:
            reviewed = {r["file"]: r for r in map(json.loads, previous) if r.get("reviewed")}
    with open(path + ".part", "w", encoding="utf-8") as w:
        for r in records():
            if r["file"] in reviewed:
                w.write(json.dumps(reviewed[r["file"]]) + "\n")
                stat["reviewed kept"] += 1
                continue
            if r["file"] not in cache:
                stat["not predicted"] += 1
            ok = exhaustive(r)
            r.setdefault("ignore", [])
            human = list(r["boxes"])
            for fine, score, xyxy, _, _ in candidates(cache.get(r["file"], [])):
                cls = FINE_TO_CLASS.get(fine)
                if cls is None or fine in ok:
                    continue
                if any(iou(b["xyxy"], xyxy) > 0.35 or contain(b["xyxy"], xyxy) > 0.75 for b in human):
                    continue
                if max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) < 0.03:
                    continue
                t = max(th.get(cls, 2.0), MIN_SCORE.get(cls, 0))
                if r["source"] == "own":
                    t = 0.35             # every own photo is checked by a person in review.py
                elif cls in NEVER_AUTO:
                    t = 2.0
                if score >= t:
                    r["boxes"].append({"fine": fine, "xyxy": xyxy, "origin": "auto", "group": False, "score": round(score, 3)})
                    stat[f"auto {cls}"] += 1
                elif r["source"] != "own" and score >= (0.3 if cls in NEVER_AUTO else 0.35):
                    r["ignore"].append(xyxy)
                    stat["grey regions"] += 1
            w.write(json.dumps(r) + "\n")
            stat["images"] += 1
    os.replace(path + ".part", path)
    for k, v in sorted(stat.items()):
        print(f"{k:32}{v}")


if __name__ == "__main__":
    {"predict": predict, "calibrate": calibrate, "apply": apply}[sys.argv[1]]()
