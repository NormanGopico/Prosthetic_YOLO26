"""Contact sheet of smartphone crops from phone_audit.jsonl.
  python review_phone.py <pools,comma> <verdict: modern|old|other|notmodern> [n=64] [offset=0] [lo=0] [hi=1]
Sorted by p_modern ascending; lo/hi limit p_modern. Tiles show index, p_modern, p_old, p_other."""
import os, sys, cv2, numpy as np
from common import W, rj, imread
from clipzs import crop

pools, verdict = sys.argv[1].split(','), sys.argv[2]
n, off = (int(sys.argv[3]) if len(sys.argv) > 3 else 64), (int(sys.argv[4]) if len(sys.argv) > 4 else 0)
lo, hi = (float(sys.argv[5]) if len(sys.argv) > 5 else 0), (float(sys.argv[6]) if len(sys.argv) > 6 else 1.01)
recs = {}
for p in pools:
    for r in rj(f'{W}/candidates/{p}.jsonl'):
        recs[r['file']] = r


def v(a):
    return 'modern' if a['p_modern'] >= max(a['p_old'], a['p_other']) else ('old' if a['p_old'] >= a['p_other'] else 'other')


items = sorted((a for a in rj(W + '/phone_audit.jsonl') if a['file'] in recs and not a.get('unjudged')
                and (v(a) == verdict or (verdict == 'notmodern' and v(a) != 'modern')) and lo <= a['p_modern'] < hi),
               key=lambda a: a['p_modern'])
print(len(items), 'boxes')
tiles = []
for a in items[off:off + n]:
    c = crop(imread(os.path.join(W, a['file'])), recs[a['file']]['boxes'][a['i']]['xyxy'], pad=0.15)
    s = 220 / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    t = np.full((250, 220, 3), 25, np.uint8); t[:c.shape[0], :c.shape[1]] = c
    cv2.putText(t, f"{len(tiles)} m{a['p_modern']:.2f} o{a['p_old']:.2f} x{a['p_other']:.2f}", (2, 244), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t)
while len(tiles) % 8:
    tiles.append(np.full((250, 220, 3), 25, np.uint8))
out = f"{W}/sheets/phone_{'-'.join(pools)}_{verdict}_{off}.jpg"
if tiles:
    cv2.imwrite(out, cv2.vconcat([cv2.hconcat(tiles[k:k + 8]) for k in range(0, len(tiles), 8)]))
print(out)
