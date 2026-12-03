"""Object-level recognition rates at a working confidence, closer to the thesis "accuracy" than mAP.
For objects covering >= --min-area of the image (near range): recall = share of objects found with the right class
(IoU >= 0.5), precision = share of detections that are right, and the share of images in which every such object is
found and nothing else is reported (scene fully correct). Round fruit merged (apple/orange/lemon/lime/peach).
Detections that match a smaller (ignored) object of the same class are not counted as false.
  python recog.py <val_dir> --models name=path ... [--imgsz 640] [--conf 0.25 0.5] [--min-area 0.01]"""
import os, ast, argparse
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

FRUITS = {'apple', 'orange', 'lemon', 'lime', 'peach'}
ap_ = argparse.ArgumentParser()
ap_.add_argument('val')
ap_.add_argument('--models', nargs='+', required=True)
ap_.add_argument('--imgsz', type=int, default=640)
ap_.add_argument('--conf', type=float, nargs='+', default=[0.25, 0.5])
ap_.add_argument('--min-area', type=float, default=0.01)
a = ap_.parse_args()
canon = lambda n: 'round_fruit' if n in FRUITS else n
names = ast.literal_eval(next(l for l in open(os.path.join(os.path.dirname(os.path.abspath(a.val)), 'data.yaml'))
                              if l.startswith('names:')).split(':', 1)[1].strip())
evn = [n for n in dict.fromkeys(canon(n) for n in names) if n != 'bath_pouf']
imgs = sorted(os.path.join(a.val, 'images', f) for f in os.listdir(os.path.join(a.val, 'images')))


def gt(p, W, H):
    lab = os.path.join(a.val, 'labels', os.path.splitext(os.path.basename(p))[0] + '.txt')
    g = np.loadtxt(lab, ndmin=2) if os.path.exists(lab) and os.path.getsize(lab) else np.zeros((0, 5))
    c = np.array([evn.index(canon(names[int(k)])) if canon(names[int(k)]) in evn else -1 for k in g[:, 0]], int)
    b = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H, (g[:, 1] + g[:, 3] / 2) * W,
                  (g[:, 2] + g[:, 4] / 2) * H], 1) if len(g) else np.zeros((0, 4))
    return c[c >= 0], b[c >= 0], (g[:, 3] * g[:, 4])[c >= 0]


def run(model):
    rm = {i: (evn.index(canon(n)) if canon(n) in evn else -1) for i, n in model.names.items()}
    out = {c: dict(tp=np.zeros(len(evn)), ngt=np.zeros(len(evn)), ndet=np.zeros(len(evn)), scenes=0, ok=0) for c in a.conf}
    for s in range(0, len(imgs), 32):
        for p, r in zip(imgs[s:s + 32], model.predict(imgs[s:s + 32], device=0, conf=min(a.conf), iou=0.7, imgsz=a.imgsz,
                                                        verbose=False, max_det=300)):
            H, W = r.orig_shape
            gc, gb, ga = gt(p, W, H)
            big = ga >= a.min_area
            pc = np.array([rm[int(k)] for k in r.boxes.cls.cpu()], int)
            pb, ps = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            pa = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) / (W * H) if len(pb) else np.zeros(0)
            for c in a.conf:
                k = (ps >= c) & (pc >= 0)
                b, cl, sc = pb[k], pc[k], ps[k]
                o = out[c]
                matched = np.zeros(len(b), bool); found = np.zeros(len(gc), bool)
                if len(b) and len(gc):
                    iou = box_iou(torch.tensor(gb, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)).numpy()
                    for j in np.argsort(-sc):  # greedy, most confident detection first
                        cand = np.where((iou[:, j] >= 0.5) & (gc == cl[j]) & ~found)[0]
                        if len(cand):
                            i = cand[iou[cand, j].argmax()]; found[i] = True; matched[j] = True
                # detections that count: those matching a near-range object, and unmatched ones that are large enough
                # and do not overlap a small object of the same class
                small_hit = np.zeros(len(b), bool)
                if len(b) and (~big).any():
                    iou_s = box_iou(torch.tensor(gb[~big], dtype=torch.float32), torch.tensor(b, dtype=torch.float32)).numpy()
                    small_hit = ((iou_s >= 0.5) & (gc[~big][:, None] == cl[None])).any(0)
                hit_big = np.zeros(len(b), bool)
                if len(b) and big.any():  # matched detections whose match is a near-range object
                    iou_b = box_iou(torch.tensor(gb[big], dtype=torch.float32), torch.tensor(b, dtype=torch.float32)).numpy()
                    hit_big = matched & ((iou_b >= 0.5) & (gc[big][:, None] == cl[None])).any(0)
                fp = ~matched & ~small_hit & (pa[k] >= a.min_area)
                for i in np.where(big)[0]:
                    o['ngt'][gc[i]] += 1; o['tp'][gc[i]] += found[i]
                for j in np.where(hit_big | fp)[0]:
                    o['ndet'][cl[j]] += 1
                if big.sum() >= 2:  # thesis scene: two or more near-range objects
                    o['scenes'] += 1; o['ok'] += bool(found[big].all() and not fp.any())
    return out


models = [(s.split('=', 1)[0], YOLO(s.split('=', 1)[1])) for s in a.models]
res = {n: run(m) for n, m in models}
for c in a.conf:
    print(f'\n== {a.val}  ({len(imgs)} images, {a.imgsz} px, conf {c}, objects >= {a.min_area:g} of image, round fruit merged) ==')
    print('model'.ljust(14) + ''.join(f'{n:>24s}' for n, _ in models))
    for lab, f in (('recall', lambda o: o['tp'].sum() / max(o['ngt'].sum(), 1)),
                   ('precision', lambda o: o['tp'].sum() / max(o['ndet'].sum(), 1))):
        print(lab.ljust(14) + ''.join(f'{f(res[n][c]):24.3f}' for n, _ in models))
    print('scenes 2+ obj'.ljust(14) + ''.join(f"{'%.3f of %d' % (res[n][c]['ok'] / max(res[n][c]['scenes'], 1), res[n][c]['scenes']):>24s}" for n, _ in models))
    for i, e in enumerate(evn):
        print(f'  {e:12s}' + ''.join(f"{'R %.2f P %.2f (n %d)' % (res[n][c]['tp'][i] / max(res[n][c]['ngt'][i], 1), res[n][c]['tp'][i] / max(res[n][c]['ndet'][i], 1), res[n][c]['ngt'][i]):>24s}" for n, _ in models))
