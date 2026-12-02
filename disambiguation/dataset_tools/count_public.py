"""Gate report: usable public + Keith images per fine label and per thesis class."""
import collections
import csv
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import ANN_DIR, FINE_TO_CLASS, LVIS_FINE, OIV_FINE, ROOT, CLASSES

TINY = 0.05   # longest side under 5% of the frame: not useful for grasping distance


def lvis():
    imgs = collections.defaultdict(set)
    for sp in ("train", "val"):
        with zipfile.ZipFile(os.path.join(ANN_DIR, f"lvis_v1_{sp}.json.zip")) as z:
            d = json.load(z.open(z.namelist()[0]))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        im = {i["id"]: i for i in d["images"]}
        for a in d["annotations"]:
            fine = LVIS_FINE.get(cat[a["category_id"]])
            i = im[a["image_id"]]
            if fine and max(a["bbox"][2] / i["width"], a["bbox"][3] / i["height"]) >= TINY:
                imgs[fine].add(a["image_id"])
    return imgs


def oiv():
    with open(os.path.join(ANN_DIR, "class-descriptions-boxable.csv"), encoding="utf-8") as f:
        mid = {m: n for m, n in csv.reader(f)}
    imgs = collections.defaultdict(set)
    for fn in ("oiv_train_filtered.csv", "validation-annotations-bbox.csv", "test-annotations-bbox.csv"):
        with open(os.path.join(ANN_DIR, fn), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fine = OIV_FINE.get(mid.get(r["LabelName"]))
                if not fine or r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                    continue
                if max(float(r["XMax"]) - float(r["XMin"]), float(r["YMax"]) - float(r["YMin"])) >= TINY:
                    imgs[fine].add(r["ImageID"])
    return imgs


def keith():
    fine = {"apple": "apple", "book": "book", "can": "can", "fork": "fork", "keys": "key",
            "pencil": "pencil", "smartphone": "phone", "spoon": "spoon", "wallet": "wallet"}
    out = collections.defaultdict(set)
    for folder, name in fine.items():
        base = os.path.join(ROOT, "Prosthetic_YOLO26", f"dataset_{folder}")
        for r, _, files in os.walk(base):
            for x in files:
                if x.endswith(".jpg") and os.path.getsize(os.path.join(r, x)) > 1000:
                    out[name].add(x.split(".rf.")[0])
    return out


def main():
    L, O, K = lvis(), oiv(), keith()
    fines = [f for f in FINE_TO_CLASS]
    print(f"{'fine label':16}{'class':13}{'LVIS':>7}{'OpenImg':>9}{'Keith':>7}")
    for f in fines:
        print(f"{f:16}{FINE_TO_CLASS[f] or '(negative)':13}{len(L[f]):7}{len(O[f]):9}{len(K[f]):7}")
    print("\nPer thesis class (distinct images, summed over sources):")
    for c in CLASSES:
        n = 0
        for src in (L, O, K):
            s = set()
            for f in fines:
                if FINE_TO_CLASS[f] == c:
                    s |= src[f]
            n += len(s)
        print(f"  {c:12}{n:7}  {'SCARCE' if n < 300 else ''}")


if __name__ == "__main__":
    main()
