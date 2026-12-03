"""Score several detectors on the same YOLO val folders with one method (COCO-style AP over IoU 0.5:0.95).
Old 10-class models (fork + spoon) are mapped onto the thesis classes (utensil).
  python compare_models.py <val_dir> [<val_dir> ...] --models name=path ... [--min-area 0.01] [--merge-fruit]
                     [--imgsz 640]
Ground-truth class names come from the build's data.yaml (the folder above <val_dir>, or <val_dir> itself).
--merge-fruit scores the thesis object "round fruit": apple, orange, lemon, lime and peach (labels and
detections) all count as one class, as they do when the grip is chosen.
--min-area scores only objects covering at least that share of the image (near-range view, like a grasping
camera): smaller ground-truth boxes, detections matching them and detections smaller than the limit are ignored.
--imgsz is the inference size: 640 for the head camera (default), 320 for the palm camera.
"""
import sys, os, argparse, ast
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

BASE = ['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'bath_pouf']
FRUITS = {'apple', 'orange', 'lemon', 'lime', 'peach'}
ap_ = argparse.ArgumentParser()
ap_.add_argument('vals', nargs='+')
ap_.add_argument('--models', nargs='+', required=True)
ap_.add_argument('--min-area', type=float, default=0.0)
ap_.add_argument('--merge-fruit', action='store_true')
ap_.add_argument('--imgsz', type=int, default=640)
a = ap_.parse_args()
iouv = torch.linspace(0.5, 0.95, 10)


def canon(n):
    n = {'fork': 'utensil', 'spoon': 'utensil'}.get(n, n)
    return 'round_fruit' if a.merge_fruit and n in FRUITS else n


def gt_names(val):
    for d in (os.path.dirname(os.path.abspath(val)), val):
        p = os.path.join(d, 'data.yaml')
        if os.path.exists(p):
            return ast.literal_eval(next(l for l in open(p) if l.startswith('names:')).split(':', 1)[1].strip())
    return BASE


def evaluate(model, val):
    names = [canon(n) for n in gt_names(val)]
    evn = [n for n in dict.fromkeys(names) if n != 'bath_pouf']
    rm = {i: (evn.index(canon(n)) if canon(n) in evn else -1) for i, n in model.names.items()}
    imgs = sorted(os.path.join(val, 'images', f) for f in os.listdir(os.path.join(val, 'images')))
    stats = []
    for s in range(0, len(imgs), 32):
        res = model.predict(imgs[s:s + 32], device=0, conf=0.001, iou=0.7, imgsz=a.imgsz, verbose=False, max_det=300)
        for p, r in zip(imgs[s:s + 32], res):
            lab = os.path.join(val, 'labels', os.path.splitext(os.path.basename(p))[0] + '.txt')
            g = np.loadtxt(lab, ndmin=2) if os.path.exists(lab) and os.path.getsize(lab) else np.zeros((0, 5))
            if len(g):
                g[:, 0] = [evn.index(names[int(c)]) if names[int(c)] in evn else -1 for c in g[:, 0]]
                g = g[g[:, 0] >= 0]
            H, W = r.orig_shape
            gb = torch.zeros((len(g), 4))
            if len(g):
                g = torch.tensor(g)
                gb[:, 0] = (g[:, 1] - g[:, 3] / 2) * W; gb[:, 1] = (g[:, 2] - g[:, 4] / 2) * H
                gb[:, 2] = (g[:, 1] + g[:, 3] / 2) * W; gb[:, 3] = (g[:, 2] + g[:, 4] / 2) * H
            pc = torch.tensor([rm[int(c)] for c in r.boxes.cls.cpu()], dtype=torch.float32)
            keep = pc >= 0
            pb, ps, pc = r.boxes.xyxy.cpu()[keep], r.boxes.conf.cpu()[keep], pc[keep]
            if a.min_area > 0:
                ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) / (W * H)
                small = ga < a.min_area
                drop = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) / (W * H) < a.min_area
                if small.any() and len(pb):
                    drop |= ((box_iou(gb[small], pb) >= 0.5) & (g[small][:, 0:1] == pc)).any(0)
                pb, ps, pc = pb[~drop], ps[~drop], pc[~drop]
                if len(g):
                    g, gb = g[~small], gb[~small]
            correct = torch.zeros((len(pb), 10), dtype=torch.bool)
            if len(g) and len(pb):
                iou = box_iou(gb, pb); cm = g[:, 0:1] == pc
                for i, t in enumerate(iouv):
                    x = torch.where((iou >= t) & cm)
                    if x[0].shape[0]:
                        mt = torch.cat((torch.stack(x, 1).float(), iou[x[0], x[1]][:, None]), 1).numpy()
                        mt = mt[mt[:, 2].argsort()[::-1]]
                        mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
                        mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
                        correct[mt[:, 1].astype(int), i] = True
            stats.append((correct.numpy(), ps.numpy(), pc.numpy(), g[:, 0].numpy() if len(g) else np.zeros(0)))
    tp, conf, pcl, tcl = [np.concatenate(x, 0) for x in zip(*stats)]
    res = ap_per_class(tp, conf, pcl, tcl, names=dict(enumerate(evn)))
    r_, ap, ucls = res[3], res[5], res[6]
    per = {evn[int(c)]: (ap[i, 0], ap[i].mean(), r_[i]) for i, c in enumerate(ucls)}
    return ap[:, 0].mean(), ap.mean(), per, len(imgs), evn


models = [(s.split('=', 1)[0], YOLO(s.split('=', 1)[1])) for s in a.models]
for val in a.vals:
    out = {n: evaluate(m, val) for n, m in models}
    n_img, evn = next(iter(out.values()))[3], next(iter(out.values()))[4]
    lim = f', objects >= {a.min_area:g} of image' if a.min_area else ''
    print(f"\n== {val}  ({n_img} images, {a.imgsz} px{lim}{', round fruit merged' if a.merge_fruit else ''}) ==")
    print('model'.ljust(14) + ''.join(f'{n:>22s}' for n, _ in models))
    print('mAP50'.ljust(14) + ''.join(f'{out[n][0]:22.3f}' for n, _ in models))
    print('mAP50-95'.ljust(14) + ''.join(f'{out[n][1]:22.3f}' for n, _ in models))
    for c in evn:
        print(f'  {c:12s}' + ''.join(f"{'%.3f (R %.2f)' % (out[n][2][c][0], out[n][2][c][2]) if c in out[n][2] else '-':>22s}" for n, _ in models))
