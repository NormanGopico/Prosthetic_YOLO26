"""Per-image quality metrics, cached in metrics.jsonl (keyed by file).
noise: share of isolated extreme pixels (baked-in salt-and-pepper augmentation)
black_border: share of the image perimeter that is pure black (rotation-fill / letterbox augmentation)
sharp: variance of Laplacian on a 512-px grey copy
"""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from common import W, rj, imread, dhash64


def metrics(rel):
    im = imread(os.path.join(W, rel))
    if im is None:
        return dict(file=rel, ok=False)
    h, w = im.shape[:2]
    s = 512 / max(h, w)
    sm = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(g, 3)
    iso = (np.abs(g.astype(np.int16) - med) > 50).mean()
    per = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])
    black = (per.max(axis=1) <= 6).mean()
    # rotation fill: dark corner triangles while the middle of each side is image content
    blk = im.max(axis=2) <= 8
    c = max(4, min(h, w) // 40)
    corners = sum(bool(blk[y0:y0 + c, x0:x0 + c].mean() > 0.9) for y0 in (0, h - c) for x0 in (0, w - c))
    mids = [blk[0, w // 2], blk[-1, w // 2], blk[h // 2, 0], blk[h // 2, -1]]
    rotfill = corners >= 2 and sum(bool(m) for m in mids) <= 1
    gs = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gs, cv2.CV_64F).var()
    sat = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[..., 1].mean()
    return dict(file=rel, ok=True, w=w, h=h, noise=round(float(iso), 5), black_border=round(float(black), 4), rotfill=rotfill,
                sharp=round(float(sharp), 1), sat=round(float(sat), 1), mean=round(float(gs.mean()), 1),
                dhash=format(dhash64(sm), '064x'))


if __name__ == '__main__':
    cache_p = os.path.join(W, 'metrics.jsonl')
    cache = {m['file']: m for m in rj(cache_p)}
    files = []
    for p in sys.argv[1:]:
        files += [r['file'] for r in rj(p) if r.get('file') and r['file'] not in cache]
    files = sorted(set(files))
    print('computing', len(files))
    with ProcessPoolExecutor(6) as ex, open(cache_p, 'a', encoding='utf-8') as f:
        for i, m in enumerate(ex.map(metrics, files, chunksize=16)):
            f.write(json.dumps(m) + '\n')
            if i % 2000 == 0:
                print(i, flush=True)
    print('done')
