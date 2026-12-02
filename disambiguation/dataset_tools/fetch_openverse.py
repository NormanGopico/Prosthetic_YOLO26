"""Download freely licensed photos (no boxes) for scarce classes from Openverse (no key needed).

Usage: python dataset_tools/fetch_openverse.py
Output: dataset_thesis/raw/openverse/*.jpg and raw/openverse.jsonl (hint = what was searched;
boxes empty: they are auto-labelled later and dropped if the object is not found confidently).
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA

OUT = os.path.join(DATA, "raw", "openverse")
UA = {"User-Agent": "dataset-tool/1.0"}
QUERIES = [("house keys", "key"), ("keychain keys", "key"), ("wallet", "wallet"), ("leather wallet", "wallet"),
           ("pencil", "pencil"), ("wooden pencil", "pencil"), ("pencil notebook desk", "pencil"),
           ("bath pouf", "bath_pouf"), ("shower puff", "bath_pouf"), ("shower pouf", "bath_pouf"),
           ("scrunchie", "scrunchie"), ("kitchen sponge", "kitchen_sponge")]
PAGES = 12


def get(url, timeout=40):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def save(item):
    path = os.path.join(OUT, f"ov_{item['id']}.jpg")
    if not os.path.exists(path):
        data = None
        for u in (item["url"], item.get("thumbnail")):
            try:
                data = get(u)
                break
            except Exception:
                continue
        if not data or len(data) > 15e6:
            return None
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 200:
            return None
        s = 1280 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"id": item["id"], "source": "openverse", "file": os.path.relpath(path, DATA).replace("\\", "/"),
            "license": f"{item['license']} {item.get('license_version') or ''}".strip(), "author": item.get("creator") or "",
            "url": item.get("foreign_landing_url") or item["url"], "hint": item["hint"], "boxes": []}


def main():
    os.makedirs(OUT, exist_ok=True)
    items = {}
    for q, hint in QUERIES:
        n0 = len(items)
        for page in range(1, PAGES + 1):
            u = ("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(
                {"q": q, "page": page, "page_size": 20, "license_type": "commercial,modification", "category": "photograph"}))
            try:
                d = json.loads(get(u))
            except Exception as e:
                print(f"  {q} page {page}: {e}", flush=True)
                break
            for it in d["results"]:
                items.setdefault(it["id"], {**it, "hint": hint})
            if page >= d["page_count"]:
                break
            time.sleep(4)
        print(f"{q}: +{len(items) - n0}", flush=True)
        time.sleep(4)
    with ThreadPoolExecutor(8) as ex:
        recs = [r for r in ex.map(save, items.values()) if r]
    with open(os.path.join(DATA, "raw", "openverse.jsonl"), "w", encoding="utf-8") as w:
        for r in recs:
            w.write(json.dumps(r) + "\n")
    print(f"saved {len(recs)} of {len(items)}")


if __name__ == "__main__":
    main()
