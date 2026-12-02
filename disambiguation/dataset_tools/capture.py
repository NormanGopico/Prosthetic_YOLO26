"""Collect the group's own photos from the real head and palm cameras.

Usage (run from the thesis folder, inside .venv):
  python dataset_tools/capture.py --session s1 --split train --background desk
  python dataset_tools/capture.py --session t1 --split test --background kitchen --palm-tag palm_logitech
Pick the head camera, then the palm camera (or [n] for head only).

Keys:  [1]-[9],[0]  choose the main object   [n] next object   [space] take one photo
       [a] auto mode (saves when the view changes)   [m] multi-object scene on/off   [q] quit

Files go to dataset_thesis/own/<split>/<session>/<camera>/ and every photo is listed in
dataset_thesis/own/captures.csv. Photos are saved without any drawing on them.
A session belongs to ONE split: the test set must be taken on another day and place.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import CLASSES, DATA, ROOT

sys.path.insert(0, ROOT)

NEGATIVES = ["negative"]      # oranges, pens, balls, sponges, scrunchies ... and empty tables
CHOICES = CLASSES + NEGATIVES
BLUR_MIN = 40.0               # variance of Laplacian below this = too blurred
CHANGE_MIN = 9.0              # mean grey-level change (32x24 thumbnail) that counts as a new view
AUTO_GAP = 0.6                # seconds between automatic photos
FIELDS = ["file", "split", "session", "camera", "object", "multi", "background", "time", "blur"]


def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def blur_score(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def session_split_conflict(csv_path, session, split):
    if not os.path.exists(csv_path):
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["session"] == session and row["split"] != split:
                return row["split"]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="short name, e.g. s1, s2, t1")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--background", required=True, help="e.g. desk, kitchen, bed")
    ap.add_argument("--head-tag", default="head_imx323")
    ap.add_argument("--palm-tag", default="palm_logitech", help="actual palm camera (palm_picam3w later)")
    ap.add_argument("--head", type=int, default=None)
    ap.add_argument("--palm", type=int, default=None)
    args = ap.parse_args()

    if args.head is not None and args.head == args.palm:
        ap.error("Choose different head and palm camera indices.")
    if args.head_tag == args.palm_tag:
        ap.error("Choose different head and palm tags.")
    out = os.path.join(DATA, "own")
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, "captures.csv")
    other = session_split_conflict(csv_path, args.session, args.split)
    if other:
        raise SystemExit(f"Session '{args.session}' is already used for '{other}'. Use a new session name.")

    from test_live_camera import open_camera, select_cameras_visual  # same camera code as the live app
    if args.head is None:
        picked = select_cameras_visual()
        if picked is None:
            return
        _, cap_h, _, cap_p = picked
    else:
        cap_h = open_camera(args.head)
        cap_p = open_camera(args.palm) if args.palm is not None and args.palm >= 0 else None
    cams = [(args.head_tag, cap_h)] + ([(args.palm_tag, cap_p)] if cap_p is not None else [])

    new = not os.path.exists(csv_path)
    log = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(log, FIELDS)
    if new:
        writer.writeheader()

    counts = {}
    last, last_t = {}, 0.0
    obj, multi, auto, note = 0, False, False, ""
    try:
        while True:
            frames = {}
            for tag, cap in cams:
                ok, fr = cap.read()
                if ok:
                    frames[tag] = fr
            if not frames:
                print("[ERROR] No camera frames.")
                break
            view = []
            for tag, fr in frames.items():
                v = cv2.resize(fr, (640, 480))
                sharp = blur_score(fr)
                cv2.rectangle(v, (0, 0), (640, 26), (20, 20, 20), -1)
                cv2.putText(v, f"{tag}  {CHOICES[obj]}: {counts.get((tag, CHOICES[obj]), 0)}", (8, 18), 0, 0.55,
                            (0, 220, 0) if sharp >= BLUR_MIN else (0, 0, 255), 1, cv2.LINE_AA)
                view.append(v)
            bar = np.full((34, 640 * len(view), 3), 20, np.uint8)
            cv2.putText(bar, f"OBJECT {CHOICES[obj]} | MULTI {'ON' if multi else 'off'} | AUTO {'ON' if auto else 'off'}"
                             f" | {args.split}/{args.session}/{args.background} | {note}", (8, 22), 0, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.imshow("Capture", cv2.vconcat([cv2.hconcat(view), bar]))
            key = cv2.waitKey(1) & 0xFF
            now = time.time()
            want = key == ord(" ") or (auto and now - last_t > AUTO_GAP)
            if key == ord("q") or cv2.getWindowProperty("Capture", cv2.WND_PROP_VISIBLE) < 1:
                break
            if want:
                last_t = now
                for tag, fr in frames.items():
                    sharp, th = blur_score(fr), thumb(fr)
                    if sharp < BLUR_MIN:
                        note = f"{tag}: too blurred"
                        continue
                    if tag in last and float(np.abs(th - last[tag]).mean()) < CHANGE_MIN:
                        note = f"{tag}: same view, move something"
                        continue
                    folder = os.path.join(out, args.split, args.session, tag)
                    os.makedirs(folder, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    path = os.path.join(folder, f"{args.session}_{tag}_{CHOICES[obj]}_{stamp}.jpg")
                    if not cv2.imwrite(path, fr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        note = f"{tag}: could not save image"
                        continue
                    last[tag] = th
                    writer.writerow({"file": os.path.relpath(path, DATA).replace("\\", "/"), "split": args.split,
                                     "session": args.session, "camera": tag, "object": CHOICES[obj], "multi": int(multi),
                                     "background": args.background, "time": stamp, "blur": f"{sharp:.0f}"})
                    log.flush()
                    counts[(tag, CHOICES[obj])] = counts.get((tag, CHOICES[obj]), 0) + 1
                    note = "saved"
            if key == ord("n"):
                obj = (obj + 1) % len(CHOICES)
            elif key == ord("m"):
                multi = not multi
            elif key == ord("a"):
                auto = not auto
            elif ord("0") <= key <= ord("9"):
                obj = (key - ord("1")) % 10
    finally:
        log.close()
        for _, cap in cams:
            cap.release()
        cv2.destroyAllWindows()
        for (tag, o), n in sorted(counts.items()):
            print(f"{tag:16} {o:12} {n}")


if __name__ == "__main__":
    main()
