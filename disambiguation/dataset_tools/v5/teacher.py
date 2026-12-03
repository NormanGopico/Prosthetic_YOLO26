"""Run a detector over candidate images and cache its boxes: preds_<tag>.jsonl, one line per file.
  python teacher.py <tag> <weights> <cand.jsonl> [...]   (env TEACHER_IMGSZ, default 800)
Classes are stored by name; normalized xyxy. Images are decoded in a thread pool and letterboxed
to one square shape so the GPU kernels are tuned once."""
import sys, os, json
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from common import W, rj, imread

tag, weights, files = sys.argv[1], sys.argv[2], sys.argv[3:]
S = int(os.environ.get('TEACHER_IMGSZ', 800))
out_p = os.path.join(W, f'preds_{tag}.jsonl')
done = {r['file'] for r in rj(out_p)}
todo = []
for p in files:
    todo += [r['file'] for r in rj(p) if r['file'] not in done]
todo = sorted(set(todo))
print('todo', len(todo), flush=True)


def load(rel):
    im = imread(os.path.join(W, rel))
    if im is None:
        return rel, None, None
    h, w = im.shape[:2]
    s = S / max(h, w)
    im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((S, S, 3), 114, np.uint8)
    canvas[:im.shape[0], :im.shape[1]] = im
    return rel, canvas, (im.shape[1] / S, im.shape[0] / S)


if todo:
    from ultralytics import YOLO
    m = YOLO(weights)
    with open(out_p, 'a', encoding='utf-8') as f, ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 64):
            items = [x for x in ex.map(load, todo[i:i + 64]) if x[1] is not None]
            res = m.predict([x[1] for x in items], imgsz=S, conf=0.2, device=0, verbose=False, batch=16, max_det=100)
            for (rel, _, (fx, fy)), r in zip(items, res):
                b = r.boxes
                preds = []
                for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist()):
                    x1, y1, x2, y2 = xy
                    preds.append([m.names[int(c)], round(float(s), 3),
                                  [round(min(1, x1 / fx), 4), round(min(1, y1 / fy), 4), round(min(1, x2 / fx), 4), round(min(1, y2 / fy), 4)]])
                f.write(json.dumps(dict(file=rel, preds=preds)) + '\n')
            f.flush()
            if i % 1280 == 0:
                print(i, flush=True)
print('done')
