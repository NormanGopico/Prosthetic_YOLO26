"""Stream Open Images train boxes (2.3 GB) and keep only the classes we need.

Usage: python dataset_tools/filter_oiv_train.py
Writes dataset_thesis/annotations/oiv_train_filtered.csv (same columns as the original).
"""
import csv
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import OIV_FINE, ANN_DIR

URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"


def main():
    with open(os.path.join(ANN_DIR, "class-descriptions-boxable.csv"), encoding="utf-8") as f:
        code = {name: mid for mid, name in csv.reader(f)}
    missing = [n for n in OIV_FINE if n not in code]
    if missing:
        raise SystemExit(f"Not in Open Images: {missing}")
    wanted = {code[n].encode() for n in OIV_FINE}
    out = os.path.join(ANN_DIR, "oiv_train_filtered.csv")
    kept = total = 0
    with urllib.request.urlopen(URL, timeout=120) as r, open(out + ".part", "wb") as w:
        header = r.readline()
        w.write(header)
        col = header.decode().strip().split(",").index("LabelName")
        for line in r:
            total += 1
            if line.split(b",", col + 1)[col] in wanted:
                w.write(line)
                kept += 1
    os.replace(out + ".part", out)
    print(f"kept {kept} of {total} boxes -> {out}")


if __name__ == "__main__":
    main()
