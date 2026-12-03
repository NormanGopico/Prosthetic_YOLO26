"""Contact sheets (env POOLS=legacy,orbit limits the candidate pools) of box crops from clip_audit.jsonl, for one class, in a p_good band, lowest first.
Each tile shows p_good and CLIP's best-matching prompt. Used to set each class's threshold by eye.
  python review_clip.py <cls> <lo> <hi> [n=64] [offset=0]   -> sheets/clip_<cls>_<lo>_<hi>_<offset>.jpg"""
import os, sys, cv2, numpy as np
from common import W, rj, imread
from clipzs import crop

cls, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
pools = os.environ.get('POOLS', '').split(',') if os.environ.get('POOLS') else None
n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
off = int(sys.argv[5]) if len(sys.argv) > 5 else 0
recs = {}
for p in os.listdir(W + '/candidates'):
    for r in rj(f'{W}/candidates/{p}'):
        if 'file' in r and 'boxes' in r and (pools is None or p[:-6] in pools):
            recs[r['file']] = r
items = []
for a in rj(W + '/clip_audit.jsonl'):
    for b in a['boxes']:
        if b['cls'] == cls and not b.get('unjudged') and lo <= b['p_good'] < hi and a['file'] in recs:
            items.append((b['p_good'], a['file'], b['i'], b['top']))
items.sort()
print(len(items), 'boxes in band')
tiles = []
for pg, f, i, top in items[off:off + n]:
    im = imread(os.path.join(W, f))
    c = crop(im, recs[f]['boxes'][i]['xyxy'], pad=0.15)
    s = 220 / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t = np.full((250, 220, 3), 25, np.uint8); t[:c.shape[0], :c.shape[1]] = c
    cv2.putText(t, f'{len(tiles)} {pg:.2f} {top[:24]}', (2, 244), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t)
while len(tiles) % 8:
    tiles.append(np.full((250, 220, 3), 25, np.uint8))
out = f"{W}/sheets/clip_{cls}_{lo}_{hi}_{off}{'_' + '-'.join(pools) if pools else ''}.jpg"
if tiles:
    cv2.imwrite(out, cv2.vconcat([cv2.hconcat(tiles[k:k + 8]) for k in range(0, len(tiles), 8)]))
print(out)
