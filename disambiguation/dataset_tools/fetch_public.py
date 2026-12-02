"""Download only the public images the thesis needs, with their human-drawn boxes.

Sources: LVIS + COCO (same photos, labels merged) and Open Images V7.
Usage:  python dataset_tools/fetch_public.py --dry-run      (counts only)
        python dataset_tools/fetch_public.py
Output: dataset_thesis/raw/<coco|oiv>/*.jpg and dataset_thesis/raw/<source>.jsonl
Each jsonl line: file, source, license, author, url, boxes [{fine, xyxy (0-1), origin, group}].
"""
import argparse
import collections
import csv
import io
import json
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import ANN_DIR, DATA, FINE_TO_CLASS, LVIS_FINE, OIV_FINE

RAW = os.path.join(DATA, "raw")
MAX_BYTES = 12e9                       # leaves room for models and Keith's images under 15 GB
COCO_FINE = {"bottle": "bottle", "fork": "fork", "spoon": "spoon", "apple": "apple", "orange": "orange",
             "cell phone": "phone", "book": "book", "remote": "remote", "handbag": "handbag",
             "knife": "knife", "sports ball": "ball", "teddy bear": "plush"}
# images wanted per fine label and source. Scarce classes take everything (big number).
CAP = {"coco": collections.defaultdict(lambda: 450, key=9999, wallet=9999, pencil=9999, can=9999, pen=350),
       "oiv": collections.defaultdict(lambda: 400, can=1300, tablet=250, pen=350)}
NEG_CAP = 120
MIN_SIDE, MAX_BOXES = 0.08, 14
SCARCE = {"key", "wallet", "pencil"}    # looser limits: every usable image counts


def cap(src, fine):
    if FINE_TO_CLASS[fine] is None and fine != "pen":
        return NEG_CAP
    return CAP[src][fine]


def load_json_zip(path, member):
    with zipfile.ZipFile(path) as z:
        return json.load(z.open(member))


def lvis_coco_records():
    coco_zip = os.path.join(ANN_DIR, "annotations_trainval2017.zip")
    if not os.path.exists(coco_zip):
        print("[INFO] downloading COCO annotations (241 MB)")
        urllib.request.urlretrieve("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", coco_zip + ".part")
        os.replace(coco_zip + ".part", coco_zip)
    recs = {}
    for sp in ("train", "val"):
        with zipfile.ZipFile(os.path.join(ANN_DIR, f"lvis_v1_{sp}.json.zip")) as z:
            d = json.load(z.open(z.namelist()[0]))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        lic = {x["id"]: x["url"] for x in d["licenses"]}
        for i in d["images"]:
            recs[i["id"]] = {"id": str(i["id"]), "source": "coco", "url": i["coco_url"], "w": i["width"], "h": i["height"],
                             "license": lic.get(i["license"], ""), "author": i.get("flickr_url", ""), "boxes": []}
        for a in d["annotations"]:
            fine = LVIS_FINE.get(cat[a["category_id"]])
            if fine:
                add_xywh(recs[a["image_id"]], fine, a["bbox"], "lvis", False)
    for sp in ("train2017", "val2017"):
        d = load_json_zip(coco_zip, f"annotations/instances_{sp}.json")
        cat = {c["id"]: c["name"] for c in d["categories"]}
        for a in d["annotations"]:
            fine = COCO_FINE.get(cat[a["category_id"]])
            if fine and a["image_id"] in recs:
                add_xywh(recs[a["image_id"]], fine, a["bbox"], "coco", bool(a["iscrowd"]))
    for r in recs.values():
        r["boxes"] = merge_boxes(r["boxes"])
    return [r for r in recs.values() if r["boxes"]]


def add_xywh(rec, fine, b, origin, group):
    x, y, w, h = b
    rec["boxes"].append({"fine": fine, "xyxy": [max(0, x / rec["w"]), max(0, y / rec["h"]),
                                                min(1, (x + w) / rec["w"]), min(1, (y + h) / rec["h"])],
                         "origin": origin, "group": group})


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def merge_boxes(boxes):
    """LVIS boxes first; a COCO box is added only if no LVIS/COCO box already covers that object."""
    out = []
    for b in sorted(boxes, key=lambda b: b["origin"] != "lvis"):
        if b["xyxy"][2] - b["xyxy"][0] < 0.003 or b["xyxy"][3] - b["xyxy"][1] < 0.003:
            continue
        if not b["group"] and any(b["fine"] == o["fine"] and iou(b["xyxy"], o["xyxy"]) > 0.6
                                for o in out if not o["group"]):
            continue
        out.append(b)
    return out


def oiv_records():
    with open(os.path.join(ANN_DIR, "class-descriptions-boxable.csv"), encoding="utf-8") as f:
        mid = {m: n for m, n in csv.reader(f)}
    recs = {}
    for sp, fn in (("train", "oiv_train_filtered.csv"), ("validation", "validation-annotations-bbox.csv"),
                   ("test", "test-annotations-bbox.csv")):
        with open(os.path.join(ANN_DIR, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fine = OIV_FINE.get(mid.get(r["LabelName"]))
                if not fine:
                    continue
                rec = recs.setdefault(r["ImageID"], {
                    "id": r["ImageID"], "source": "oiv", "license": "https://creativecommons.org/licenses/by/2.0/",
                    "author": "", "url": f"https://open-images-dataset.s3.amazonaws.com/{sp}/{r['ImageID']}.jpg", "boxes": [], "bad": False})
                if r["IsDepiction"] == "1":
                    rec["bad"] = True       # drawings / toys
                rec["boxes"].append({"fine": fine, "xyxy": [float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])],
                                     "origin": "oiv", "group": r["IsGroupOf"] == "1"})
    return [r for r in recs.values() if not r["bad"]]


def usable(rec):
    scarce = any(b["fine"] in SCARCE for b in rec["boxes"])
    return len(rec["boxes"]) <= (40 if scarce else MAX_BOXES) and not any(b["group"] for b in rec["boxes"])


def side(b):
    return max(b["xyxy"][2] - b["xyxy"][0], b["xyxy"][3] - b["xyxy"][1])


def choose(recs, src):
    """Greedy pick per fine label, scarce labels first; prefers several thesis classes and clear sizes."""
    by = collections.defaultdict(list)
    for r in recs:
        if not usable(r):
            continue
        n_cls = len({FINE_TO_CLASS[b["fine"]] for b in r["boxes"]} - {None})
        for fine in {b["fine"] for b in r["boxes"] if side(b) >= (0.05 if b["fine"] in SCARCE else MIN_SIDE)}:
            biggest = max(side(b) for b in r["boxes"] if b["fine"] == fine)
            by[fine].append((min(n_cls, 4) + (1 if 0.1 <= biggest <= 0.7 else 0), r["id"], r))
    have, picked = collections.Counter(), {}
    for fine in sorted(by, key=lambda f: len(by[f])):
        for _, rid, r in sorted(by[fine], key=lambda t: (-t[0], t[1])):
            if have[fine] >= cap(src, fine):
                break
            if rid in picked:
                continue
            picked[rid] = r
            for f2 in {b["fine"] for b in r["boxes"]}:
                have[f2] += 1
    return list(picked.values()), have


def download(rec):
    path = os.path.join(RAW, rec["source"], f"{rec['source']}_{rec['id']}.jpg")
    rec["file"] = os.path.relpath(path, DATA).replace("\\", "/")
    if os.path.exists(path):
        return rec, os.path.getsize(path)
    for _ in range(3):
        try:
            with urllib.request.urlopen(rec["url"].replace("http://", "https://s3.amazonaws.com/")
                                        if "images.cocodataset.org" in rec["url"] else rec["url"], timeout=40) as r:
                data = r.read()
            if data[:2] != b"\xff\xd8":
                return None, 0
            with open(path + ".part", "wb") as w:
                w.write(data)
            os.replace(path + ".part", path)
            return rec, len(data)
        except Exception:
            continue
    return None, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    total = 0
    for src, fn in (("coco", lvis_coco_records), ("oiv", oiv_records)):
        recs, have = choose(fn(), src)
        print(f"\n[{src}] {len(recs)} images; images per fine label: {dict(sorted(have.items()))}", flush=True)
        if args.dry_run:
            continue
        os.makedirs(os.path.join(RAW, src), exist_ok=True)
        done, failed = [], 0
        with ThreadPoolExecutor(16) as ex:
            for k, (rec, size) in enumerate(ex.map(download, recs)):
                total += size
                if rec is None:
                    failed += 1
                else:
                    done.append(rec)
                if k % 500 == 0:
                    print(f"  {k}/{len(recs)}  {total / 1e9:.2f} GB  failed {failed}", flush=True)
                if total > MAX_BYTES:
                    print("[STOP] size limit reached")
                    ex.shutdown(cancel_futures=True)
                    break
        with open(os.path.join(RAW, f"{src}.jsonl"), "w", encoding="utf-8") as w:
            for r in done:
                w.write(json.dumps(r) + "\n")
        print(f"[{src}] saved {len(done)} images, {failed} failed, {total / 1e9:.2f} GB so far", flush=True)


if __name__ == "__main__":
    main()
