"""CLIP check of every round-fruit box (apple, orange, lemon, lime, peach): whole fruit / cut fruit (slices,
wedges, halves, segments) / something else (tomato, onion, pear, ball, cherries, drawing). The power-sphere
grip is for a whole fruit, so cut pieces are not taught as the class. Crops under 32 px are unjudged.
Boxes come from the candidate pools and from fruit_coco.jsonl (COCO/LVIS fruit boxes, matched by COCO id).
  python audit_fruit.py <pool> [...]   -> <work>/fruit_audit.jsonl  {file, xyxy, p_whole, p_cut, p_other}"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

FRUITS = {'apple', 'orange', 'lemon', 'lime', 'peach'}
WHOLE = ['a photo of a whole apple', 'a photo of a whole orange', 'a photo of a whole lemon', 'a photo of a whole lime',
         'a photo of a whole peach', 'a photo of a whole round fruit', 'a photo of a whole mandarin']
CUT = ['a photo of apple slices', 'a photo of a cut piece of fruit', 'a photo of orange segments',
       'a photo of a fruit cut in half showing the inside', 'a photo of a lemon wedge', 'a photo of fruit salad',
       'a photo of a peeled orange']
OTHER = ['a photo of a tomato', 'a photo of an onion', 'a photo of a pear', 'a photo of a ball', 'a photo of cherries',
         'a photo of a drawing of fruit', 'a photo of a pomegranate', 'a photo of a potato']


def key(f, xy):
    return f + '|' + ','.join(f'{v:.4f}' for v in xy)


out = os.path.join(W, 'fruit_audit.jsonl')
done = {key(r['file'], r['xyxy']) for r in rj(out)}
fruit_coco = {r['coco_id']: r for r in rj(W + '/candidates/fruit_coco.jsonl')}
items = {}
for p in sys.argv[1:]:
    for r in rj(f'{W}/candidates/{p}.jsonl'):
        boxes = list(r.get('boxes', []))
        if 'coco_id' in r and r['coco_id'] in fruit_coco:
            boxes += fruit_coco[r['coco_id']]['boxes']
        for b in boxes:
            if b['cls'] in FRUITS and key(r['file'], b['xyxy']) not in done:
                items[key(r['file'], b['xyxy'])] = (r['file'], b['xyxy'])
items = list(items.values())
print('boxes', len(items), flush=True)
s = Scorer()


def load(it):
    im = imread(os.path.join(W, it[0]))
    return it, (crop(im, it[1], min_side=32) if im is not None else None)


with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
    for k in range(0, len(items), 512):
        got = list(ex.map(load, items[k:k + 512]))
        ok = [(it, c) for it, c in got if c is not None]
        pr = s.probs(s.embed([c for _, c in ok]), WHOLE + CUT + OTHER) if ok else []
        res = {key(*it): p for (it, _), p in zip(ok, pr)}
        a, b = len(WHOLE), len(WHOLE) + len(CUT)
        for it, c in got:
            p = res.get(key(*it))
            d = dict(file=it[0], xyxy=it[1])
            if p is None:
                d['unjudged'] = True
            else:
                d.update(p_whole=round(float(p[:a].sum()), 3), p_cut=round(float(p[a:b].sum()), 3), p_other=round(float(p[b:].sum()), 3))
            fo.write(json.dumps(d) + '\n')
        print(k + len(got), flush=True)
