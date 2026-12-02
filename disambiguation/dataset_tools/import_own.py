"""List the captured own photos for autolabel.py (writes raw/own.jsonl). Run after capture.py."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA
from fetch_public import RAW

with open(os.path.join(DATA, "own", "captures.csv"), newline="", encoding="utf-8") as f, \
        open(os.path.join(RAW, "own.jsonl"), "w", encoding="utf-8") as w:
    n = 0
    for row in csv.DictReader(f):
        w.write(json.dumps({"id": row["file"], "source": "own", "license": "group", "author": "group", "url": "", "boxes": [], **row}) + "\n")
        n += 1
print(f"{n} own photos listed. Next: autolabel.py predict, then apply, then review.py own")
