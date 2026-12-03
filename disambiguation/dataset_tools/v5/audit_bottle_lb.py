"""Bottle boxes scored again on crops padded to a square (clipzs.crop letterbox=True), with the box2 bottle prompts of
audit_v7.py (bottle / jug-carafe-thermos / glasses, cups, vases, jars, cans, candles, cartons, spray cans) and the
salt/pepper shaker prompts of audit_shaker.py, from one embedding per box. CLIP's own centre crop showed only the middle of
a tall bottle and crops under 40 px were not judged at all. On LVIS boxes of the local COCO photos (1,141 bottles, 3,435
lookalikes, both judgeable before) the same cut-offs keep the same share of real bottles (97.5% vs 97.3% at p_bad 0.65)
and catch more lookalikes (51% vs 49%; tall boxes 48% vs 41%), AUC 0.916 -> 0.937; thin boxes, unjudged before, score AUC
0.93. Keyed by file and box coordinates, so re-resolved pools cannot shift it. build_v7.py prefers it for bottle boxes.
  python audit_bottle_lb.py [pool ...]   (default: every pool of audit_v7.POOLS) -> <work>/bottle_audit_lb.jsonl
                                          {file, xyxy, p_good, p_neutral, p_bad, top, p_shaker, top_s} or unjudged"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop
from audit_v7 import BOX, POOLS, records, fkey

# audit_shaker.py runs its audit on import, so its two prompt lists are read from its source
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audit_shaker.py'), encoding='utf-8').read()
_ns = {}
exec(_src[_src.index('BOTTLE = ['):_src.index("out = os.path.join(W, 'shaker_audit.jsonl')")], {}, _ns)
BOTTLE, SHAKER = _ns['BOTTLE'], _ns['SHAKER']

MIN_SIDE, MIN_LONG = 6, 40
out = os.path.join(W, 'bottle_audit_lb.jsonl')
done = {fkey(r['file'], r['xyxy']) for r in rj(out)}
items = {}
for r in records(sys.argv[1:] or POOLS):
    for b in r.get('boxes', []):
        if b['cls'] == 'bottle' and fkey(r['file'], b['xyxy']) not in done:
            items[fkey(r['file'], b['xyxy'])] = (r['file'], b['xyxy'])
items = sorted(items.values())
print('boxes', len(items), flush=True)
s = Scorer()
g, n, bad = BOX['bottle']
P2, PS = g + n + bad, BOTTLE + SHAKER


def load(it):
    im = imread(os.path.join(W, it[0]))
    return it, (crop(im, it[1], min_side=MIN_SIDE, letterbox=True, min_long=MIN_LONG) if im is not None else None)


with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
    for k in range(0, len(items), 512):
        got = list(ex.map(load, items[k:k + 512]))
        ok = [(it, c) for it, c in got if c is not None]
        res = {}
        if ok:
            e = s.embed([c for _, c in ok])
            p2, ps = s.probs(e, P2), s.probs(e, PS)
            for (it, _), a, c in zip(ok, p2, ps):
                res[fkey(*it)] = dict(p_good=round(float(a[:len(g)].sum()), 3), p_neutral=round(float(a[len(g):len(g) + len(n)].sum()), 3),
                                      p_bad=round(float(a[len(g) + len(n):].sum()), 3), top=P2[int(a.argmax())][13:],
                                      p_shaker=round(float(c[len(BOTTLE):].sum()), 3), top_s=PS[int(c.argmax())][13:])
        for it, _ in got:
            d = dict(file=it[0], xyxy=it[1])
            d.update(res.get(fkey(*it), dict(unjudged=True)))
            fo.write(json.dumps(d) + '\n')
        fo.flush()
        print(k + len(got), flush=True)
