"""CLIP check of the v6_1 model's round-fruit detections (preds_v61.jsonl), used by build_v6.py to confirm a
missing fruit label: the teacher sees fruit, and CLIP agrees the crop is a whole apple/orange/lemon/lime/peach
rather than a lookalike (pear, mango, melon, avocado, pepper, tomato...) or a cut piece. Crops under 32 px are skipped.
  python audit_fruit_teacher.py [min_conf=0.45]   -> <work>/fruit_teacher_audit.jsonl  {file, xyxy, p_whole, p_cut, p_other, kind}"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

FRUITS = ['apple', 'orange', 'lemon', 'lime', 'peach']
WHOLE = ['a photo of a whole apple', 'a photo of a whole orange', 'a photo of a whole lemon', 'a photo of a whole lime',
         'a photo of a whole peach', 'a photo of a whole mandarin']
KIND = FRUITS + ['orange']
CUT = ['a photo of apple slices', 'a photo of a cut piece of fruit', 'a photo of orange segments',
       'a photo of a fruit cut in half showing the inside', 'a photo of a lemon wedge', 'a photo of a peeled orange']
OTHER = ['a photo of a pear', 'a photo of a mango', 'a photo of a melon', 'a photo of an avocado', 'a photo of a bell pepper',
         'a photo of a tomato', 'a photo of a pomegranate', 'a photo of an onion', 'a photo of a potato', 'a photo of a radish',
         'a photo of a plum', 'a photo of a grapefruit', 'a photo of a papaya', 'a photo of a ball', 'a photo of a flower',
         'a photo of an egg yolk', 'a photo of a carrot', 'a photo of a banana', 'a photo of a blurry orange-coloured surface']


def key(f, xy):
    return f + '|' + ','.join(f'{v:.4f}' for v in xy)


if __name__ == '__main__':
    min_conf = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45
    out = os.path.join(W, 'fruit_teacher_audit.jsonl')
    done = {key(r['file'], r['xyxy']) for r in rj(out)}
    items = {}
    for p in rj(W + '/preds_v61.jsonl'):
        for name, conf, xy in p['preds']:
            if name in FRUITS and conf >= min_conf and key(p['file'], xy) not in done:
                items[key(p['file'], xy)] = (p['file'], xy)
    items = list(items.values())
    print('boxes', len(items), flush=True)
    s = Scorer()

    def load(it):
        im = imread(os.path.join(W, it[0]))
        return it, (crop(im, it[1], min_side=32) if im is not None else None)

    a, b = len(WHOLE), len(WHOLE) + len(CUT)
    with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(items), 512):
            got = list(ex.map(load, items[k:k + 512]))
            ok = [(it, c) for it, c in got if c is not None]
            pr = s.probs(s.embed([c for _, c in ok]), WHOLE + CUT + OTHER) if ok else []
            res = {key(*it): p for (it, _), p in zip(ok, pr)}
            for it, c in got:
                p = res.get(key(*it))
                d = dict(file=it[0], xyxy=it[1])
                if p is None:
                    d['unjudged'] = True
                else:
                    d.update(p_whole=round(float(p[:a].sum()), 3), p_cut=round(float(p[a:b].sum()), 3),
                             p_other=round(float(p[b:].sum()), 3), kind=KIND[int(p[:a].argmax())])
                fo.write(json.dumps(d) + '\n')
            print(k + len(got), flush=True)
    print('done')
