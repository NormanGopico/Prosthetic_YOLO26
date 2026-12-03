"""CLIP check of every bottle box for salt/pepper shakers and pepper mills, which Objects365 (and sometimes COCO) label
as bottles. Crops under 40 px are recorded as unjudged. Cached: a box already in the file is not scored again.
  python audit_shaker.py <pool> [...]   -> <work>/shaker_audit.jsonl  {file, i, p_bottle, p_shaker, top}"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

BOTTLE = ['a photo of a bottle', 'a photo of a plastic water bottle', 'a photo of a glass bottle', 'a photo of a wine bottle',
          'a photo of a beer bottle', 'a photo of a ketchup bottle', 'a photo of a sauce bottle', 'a photo of a cooking oil bottle',
          'a photo of a shampoo bottle', 'a photo of a soda bottle']
SHAKER = ['a photo of a salt shaker', 'a photo of a pepper shaker', 'a photo of a pepper mill', 'a photo of a wooden pepper grinder',
          'a photo of a salt and pepper set', 'a photo of a spice shaker', 'a photo of a parmesan cheese shaker']
out = os.path.join(W, 'shaker_audit.jsonl')
done = {(r['file'], r['i']) for r in rj(out)}
items = []
for p in sys.argv[1:]:
    for r in rj(f'{W}/candidates/{p}.jsonl'):
        if not r.get('file'):
            continue
        for i, b in enumerate(r.get('boxes', [])):
            if b['cls'] == 'bottle' and (r['file'], i) not in done:
                items.append((r['file'], i, tuple(b['xyxy'])))
items = list(dict.fromkeys(items))
print('boxes', len(items), flush=True)
s = Scorer()
P = BOTTLE + SHAKER


def load(it):
    im = imread(os.path.join(W, it[0]))
    return it, (crop(im, it[2], min_side=40) if im is not None else None)


with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
    for k in range(0, len(items), 512):
        got = list(ex.map(load, items[k:k + 512]))
        ok = [(it, c) for it, c in got if c is not None]
        pr = s.probs(s.embed([c for _, c in ok]), P) if ok else []
        res = {(it[0], it[1]): p for (it, _), p in zip(ok, pr)}
        for it, c in got:
            p = res.get((it[0], it[1]))
            d = dict(file=it[0], i=it[1])
            if p is None:
                d['unjudged'] = True
            else:
                d.update(p_bottle=round(float(p[:len(BOTTLE)].sum()), 3), p_shaker=round(float(p[len(BOTTLE):].sum()), 3),
                         top=P[int(p.argmax())][13:])
            fo.write(json.dumps(d) + '\n')
        print(k + len(got), flush=True)
