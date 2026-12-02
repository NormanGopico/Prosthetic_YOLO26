"""Check and fix boxes by hand (needed for every own photo, above all the test set).

  python dataset_tools/review.py own                 review the group's own photos
  python dataset_tools/review.py public --cls pencil  check auto-labelled public photos of one class
Keys: [space]/[enter] accept + next   [b] back   [x] reject photo   [q] save + quit
      click a box to select it, [del]/[backspace] delete it, [0-9] change its class
      drag to draw a new box, then [0-9] for its class (last class is reused)
Digits: 1 key 2 wallet 3 bottle 4 can 5 book 6 smartphone 7 utensil 8 pencil 9 apple 0 bath_pouf
Own photos start with the auto-labels from autolabel.py when those exist.
"""
import argparse
import copy
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import CLASSES, DATA, FINE_TO_CLASS
from fetch_public import RAW

def own_items():
    auto = {}
    p = os.path.join(RAW, "labelled.jsonl")
    if os.path.exists(p):
        auto = {r["file"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    done = {}
    p = os.path.join(RAW, "own_reviewed.jsonl")
    if os.path.exists(p):
        done = {r["file"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    items = []
    with open(os.path.join(DATA, "own", "captures.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = done.get(row["file"]) or {"id": row["file"], "source": "own", "license": "group", "author": "group", "url": "",
                                          "boxes": auto.get(row["file"], {}).get("boxes", []), **row}
            r["reviewed"] = row["file"] in done
            items.append(r)
    return items


def public_items(cls):
    out = []
    for r in map(json.loads, open(os.path.join(RAW, "labelled.jsonl"), encoding="utf-8")):
        if r["source"] != "own" and any((cls is None or FINE_TO_CLASS[b["fine"]] == cls) and b["origin"] == "auto" for b in r["boxes"]):
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["own", "public"])
    ap.add_argument("--cls", default=None)
    args = ap.parse_args()
    items = own_items() if args.what == "own" else public_items(args.cls)
    if not items:
        raise SystemExit("Nothing to review.")
    os.makedirs(RAW, exist_ok=True)
    rejected = set()
    rej_path = os.path.join(RAW, "rejected.txt")
    if os.path.exists(rej_path):
        rejected = {l.strip() for l in open(rej_path, encoding="utf-8") if l.strip()}
    k = next((i for i, r in enumerate(items) if not r.get("reviewed")), 0)
    st = {"down": None, "cur": None, "sel": None, "last": "key"}

    def mouse(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN:
            st["down"], st["cur"] = (x, y), (x, y)
        elif e == cv2.EVENT_MOUSEMOVE and st["down"]:
            st["cur"] = (x, y)
        elif e == cv2.EVENT_LBUTTONUP and st["down"]:
            (x0, y0), st["down"] = st["down"], None
            W, H = st["size"]
            r = items[k]
            if abs(x - x0) > 6 and abs(y - y0) > 6:
                r["boxes"].append({"fine": st["last"], "origin": "human", "group": False,
                                   "xyxy": [max(0, min(x, x0) / W), max(0, min(y, y0) / H), min(1, max(x, x0) / W), min(1, max(y, y0) / H)]})
                st["sel"] = len(r["boxes"]) - 1
            else:
                hits = [(b["xyxy"][2] - b["xyxy"][0], i) for i, b in enumerate(r["boxes"])
                        if b["xyxy"][0] * W <= x <= b["xyxy"][2] * W and b["xyxy"][1] * H <= y <= b["xyxy"][3] * H]
                st["sel"] = min(hits)[1] if hits else None

    cv2.namedWindow("Review")
    cv2.setMouseCallback("Review", mouse)
    while 0 <= k < len(items):
        r = items[k]
        original_boxes = copy.deepcopy(r["boxes"])
        img = cv2.imread(os.path.normpath(os.path.join(DATA, r["file"])))
        if img is None:
            k += 1
            continue
        s = min(1200 / img.shape[1], 760 / img.shape[0])
        img = cv2.resize(img, None, fx=s, fy=s)
        H, W = img.shape[:2]
        st["size"], st["sel"] = (W, H), None
        while True:
            v = img.copy()
            for i, b in enumerate(r["boxes"]):
                c = FINE_TO_CLASS[b["fine"]] or f"({b['fine']})"
                p = [int(t * d) for t, d in zip(b["xyxy"], (W, H, W, H))]
                col = (0, 255, 255) if i == st["sel"] else (0, 160, 255) if b["origin"] == "auto" else (0, 220, 0)
                cv2.rectangle(v, p[:2], p[2:], col, 2)
                cv2.putText(v, c, (p[0] + 2, max(14, p[1] - 4)), 0, 0.5, col, 1, cv2.LINE_AA)
            if st["down"]:
                cv2.rectangle(v, st["down"], st["cur"], (255, 255, 255), 1)
            cv2.putText(v, f"{k + 1}/{len(items)} {'REVIEWED ' if r.get('reviewed') else ''}{'REJECTED ' if r['file'] in rejected else ''}draw={st['last']}",
                        (8, H - 10), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Review", v)
            key = cv2.waitKeyEx(20)
            low = key & 0xFF if key != -1 else -1
            if cv2.getWindowProperty("Review", cv2.WND_PROP_VISIBLE) < 1:
                r["boxes"] = original_boxes
                k = len(items)
                break
            if ord("0") <= low <= ord("9"):
                c = CLASSES[(low - ord("1")) % 10]
                st["last"] = c
                if st["sel"] is not None:
                    box = r["boxes"][st["sel"]]
                    if FINE_TO_CLASS[box["fine"]] != c:
                        box["fine"] = c
                    box.update(origin="human", group=False)
            elif key in (0x2E0000, 8) and st["sel"] is not None:
                r["boxes"].pop(st["sel"])
                st["sel"] = None
            elif low in (32, 13):
                r["reviewed"] = True
                rejected.discard(r["file"])
                k += 1
                break
            elif low == ord("b"):
                r["boxes"] = original_boxes
                k = max(0, k - 1)
                break
            elif low == ord("x"):
                rejected.add(r["file"])
                r["reviewed"] = True
                k += 1
                break
            elif low == ord("q"):
                r["boxes"] = original_boxes
                k = len(items)
                break
    cv2.destroyAllWindows()
    with open(rej_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(rejected)))
    if args.what == "own":
        reviewed_path = os.path.join(RAW, "own_reviewed.jsonl")
        with open(reviewed_path + ".part", "w", encoding="utf-8") as f:
            for r in items:
                if r.get("reviewed") and r["file"] not in rejected:
                    f.write(json.dumps(r) + "\n")
        os.replace(reviewed_path + ".part", reviewed_path)
    else:
        fixed = {r["file"]: r for r in items if r.get("reviewed")}
        p = os.path.join(RAW, "labelled.jsonl")
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        with open(p + ".part", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(fixed.get(r["file"], r)) + "\n")
        os.replace(p + ".part", p)
    print("saved")


if __name__ == "__main__":
    main()
