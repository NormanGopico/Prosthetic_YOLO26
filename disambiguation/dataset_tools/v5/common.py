"""Shared helpers for the v5 dataset pipeline (see README.md in this folder).
W is the Git-ignored work area holding downloads, candidate lists, caches, sheets and teacher weights."""
import json, os, hashlib, cv2, numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
W = os.environ.get('V5_WORK') or os.path.join(REPO, 'disambiguation', 'dataset_thesis', 'curation_v5')
CLASSES = ['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'bath_pouf']
CI = {c: i for i, c in enumerate(CLASSES)}
COLORS = {'key': (0, 215, 255), 'wallet': (255, 0, 255), 'bottle': (255, 128, 0), 'can': (0, 0, 255), 'book': (0, 200, 0),
          'smartphone': (255, 255, 0), 'utensil': (128, 128, 255), 'pencil': (0, 128, 255), 'apple': (60, 60, 200)}
def rj(p): return [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.exists(p) else []
def wj(p, recs):
    with open(p, 'w', encoding='utf-8') as f:
        for r in recs: f.write(json.dumps(r) + '\n')
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def imread(p):
    b = np.fromfile(p, np.uint8); return cv2.imdecode(b, cv2.IMREAD_COLOR) if b.size else None
def dhash64(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)  # 256-bit
def yolo_boxes(path, names):
    """YOLO txt (boxes or polygons) -> list of (cls_name, [x1,y1,x2,y2]) normalized."""
    out = []
    if not os.path.exists(path): return None
    for line in open(path, encoding='utf-8-sig').read().splitlines():
        v = line.split()
        if not v: continue
        c = names[int(float(v[0]))]; nums = list(map(float, v[1:]))
        if len(nums) == 4:
            x, y, w, h = nums; b = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        elif len(nums) >= 6 and len(nums) % 2 == 0:
            xs, ys = nums[0::2], nums[1::2]; b = [min(xs), min(ys), max(xs), max(ys)]
        else: continue
        b = [min(1, max(0, t)) for t in b]
        if b[2] - b[0] > 1e-3 and b[3] - b[1] > 1e-3 and c: out.append((c, b))
    return out
def sheet(recs, path, n=64, tile=300, cols=8, extra=None):
    tiles = []
    for r in recs[:n]:
        im = imread(os.path.join(W, r['file']))
        if im is None: continue
        s = tile / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        for b in r['boxes']:
            p = [int(t * d) for t, d in zip(b['xyxy'], (w, h, w, h))]
            cv2.rectangle(im, p[:2], p[2:], COLORS.get(b['cls'], (200, 200, 200)), 2)
            cv2.putText(im, b['cls'][:5], (p[0] + 2, max(10, p[1] + 11)), 0, 0.4, COLORS.get(b['cls'], (200, 200, 200)), 1, cv2.LINE_AA)
        for b in (extra(r) if extra else []):
            p = [int(t * d) for t, d in zip(b['xyxy'], (w, h, w, h))]
            cv2.rectangle(im, p[:2], p[2:], (255, 255, 255), 1)
            cv2.putText(im, f"?{b['cls'][:5]}{int(b.get('conf', 0) * 100)}", (p[0] + 2, min(h - 3, p[3] - 3)), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        t = np.full((tile, tile, 3), 30, np.uint8); t[:h, :w] = im
        cv2.putText(t, str(len(tiles)), (3, tile - 5), 0, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols: tiles.append(np.full((tile, tile, 3), 30, np.uint8))
    if tiles: cv2.imwrite(path, cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    return len(tiles)
