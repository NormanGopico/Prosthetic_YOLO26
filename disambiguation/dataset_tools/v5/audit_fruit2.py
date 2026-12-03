"""Second whole-vs-cut CLIP check of every round-fruit box, with prompts for the box's own kind. audit_fruit.py compares
generic prompts, so a lime wedge or a peach half often scores as "a whole lime/peach" (the kind word dominates); here
both sides name the same kind, so only whole vs cut is compared. Crops under 32 px are unjudged.
  python audit_fruit2.py <pool> [...]   -> <work>/fruit_audit2.jsonl  {file, xyxy, cls, p_whole, p_cut}"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

FRUITS = ['apple', 'orange', 'lemon', 'lime', 'peach']


def prompts(k):
    whole = [f'a photo of a whole {k}', f'a photo of a whole uncut {k} with its skin', f'a photo of a round {k}',
             f'a photo of a {k} in a fruit bowl', f'a photo of a {k} held in a hand', f'a photo of a {k} lying on a table']
    cut = [f'a photo of a {k} wedge', f'a photo of a slice of {k}', f'a photo of a {k} cut in half', f'a photo of half a {k} showing the flesh',
           f'a photo of a peeled {k}', f'a photo of a bitten {k}', f'a photo of {k} pieces', f'a photo of a {k} wedge garnish on a plate of food',
           f'a photo of a {k} slice on the rim of a glass']
    if k == 'orange':
        cut.append('a photo of orange segments')
    if k == 'apple':
        cut.append('a photo of apple slices')
    return whole, cut


def key(f, xy):
    return f + '|' + ','.join(f'{v:.4f}' for v in xy)


out = os.path.join(W, 'fruit_audit2.jsonl')
done = {key(r['file'], r['xyxy']) for r in rj(out)}
fruit_coco = {r['coco_id']: r for r in rj(W + '/candidates/fruit_coco.jsonl')}
items = {}
for p in sys.argv[1:]:
    for r in rj(f'{W}/candidates/{p}.jsonl'):
        if not r.get('file'):
            continue
        boxes = list(r.get('boxes', []))
        if 'coco_id' in r and r['coco_id'] in fruit_coco:
            boxes += fruit_coco[r['coco_id']]['boxes']
        for b in boxes:
            if b['cls'] in FRUITS and key(r['file'], b['xyxy']) not in done:
                items[key(r['file'], b['xyxy'])] = (r['file'], b['xyxy'], b['cls'])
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
        emb = s.embed([c for _, c in ok]) if ok else None
        res = {}
        for kind in FRUITS:
            idx = [j for j, (it, _) in enumerate(ok) if it[2] == kind]
            if not idx:
                continue
            wh, cu = prompts(kind)
            pr = s.probs(emb[idx], wh + cu)
            for j, p in zip(idx, pr):
                res[key(ok[j][0][0], ok[j][0][1])] = (round(float(p[:len(wh)].sum()), 3), round(float(p[len(wh):].sum()), 3),
                                                      (wh + cu)[int(p.argmax())][13:])
        for it, c in got:
            d = dict(file=it[0], xyxy=it[1], cls=it[2])
            v = res.get(key(it[0], it[1]))
            if v is None:
                d['unjudged'] = True
            else:
                d.update(p_whole=v[0], p_cut=v[1], top=v[2])
            fo.write(json.dumps(d) + '\n')
        print(k + len(got), flush=True)
