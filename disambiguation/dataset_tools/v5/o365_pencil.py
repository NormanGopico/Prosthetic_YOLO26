"""Objects365 has one class for pens and pencils. Each 'penpencil' box is scored by CLIP (ViT-L/14@336px, clipzs.py)
as pencil / pen-like / other, then the pool is written with the boxes resolved:
  python o365_pencil.py score [pool]     candidates/<pool>_raw.jsonl -> <work>/o365_pencil_audit_lb.jsonl {file, i, p_pencil, p_pen, p_other, top}
  python o365_pencil.py resolve [pool]   -> candidates/<pool>.jsonl      (pool: o365 = val, o365t = train patches; default o365)
Crops are padded to a square (clipzs.crop letterbox=True) so CLIP sees the whole pen or pencil; with its default centre
crop it saw only the middle of the shaft. The first version (centre crops, cache o365_pencil_audit.jsonl, pencil from 0.65,
pen from p_pen + p_other 0.9, crops under 32 px unjudged) is kept for reference. On ground-truth boxes (520 pencils from
reviewed Commons, v4, legacy and LVIS; 471 LVIS pens and markers on the local COCO photos):
  centre crop  p_pencil >= 0.65: 44% of pencils, 5.5% of pens;  p_pencil <= 0.10: 39% of pens, 8.1% of pencils
  padded crop  p_pencil >= 0.75: 57% of pencils, 1.9% of pens;  p_pencil <= 0.05: 38% of pens, 2.9% of pencils
Resolution:
  p_pencil >= PENCIL_MIN            -> labelled 'pencil'
  p_pen + p_other >= PEN_MIN        -> left unlabelled (a pen in the photo is a lookalike negative)
  anything else (or a crop whose long side is under 40 px or short side under 6 px)
                                    -> unsure: masked out (filled grey) when the box is under MASK_MAX of the image,
                                       otherwise the photo is not used
"""
import os, sys, json, collections
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, wj, imread

PENCIL = ['a photo of a wooden pencil', 'a photo of a yellow graphite pencil', 'a photo of a colored pencil',
          'a photo of a sharpened pencil', 'a photo of a pencil with an eraser on the end', 'a photo of a mechanical pencil']
PEN = ['a photo of a ballpoint pen', 'a photo of a gel pen', 'a photo of a fountain pen', 'a photo of a marker pen',
       'a photo of a highlighter', 'a photo of a felt-tip pen', 'a photo of a stylus pen', 'a photo of a click pen with a clip']
OTHER = ['a photo of a paintbrush', 'a photo of chopsticks', 'a photo of a pencil case', 'a photo of a cup full of pens',
         'a photo of a stick', 'a photo of a drinking straw', 'a photo of a knife']
PENCIL_MIN, PEN_MIN, MASK_MAX = 0.75, 0.95, 0.01
MIN_SIDE, MIN_LONG = 6, 40
AUDIT = 'o365_pencil_audit_lb.jsonl'


def score(pool):
    from clipzs import Scorer, crop
    out = os.path.join(W, AUDIT)
    done = {(r['file'], r['i']) for r in rj(out)}
    recs = [r for r in rj(f'{W}/candidates/{pool}_raw.jsonl') if any(b['cls'] == 'penpencil' for b in r['boxes'])]
    print('photos with pen/pencil boxes', len(recs), flush=True)
    s = Scorer()
    allp = PENCIL + PEN + OTHER
    a, b = len(PENCIL), len(PENCIL) + len(PEN)

    def load(r):
        im = imread(os.path.join(W, r['file']))
        return r, [(i, crop(im, x['xyxy'], min_side=MIN_SIDE, letterbox=True, min_long=MIN_LONG) if im is not None else None) for i, x in enumerate(r['boxes'])
                   if x['cls'] == 'penpencil' and (r['file'], i) not in done]

    with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(recs), 128):
            batch = list(ex.map(load, recs[k:k + 128]))
            items = [(r['file'], i, c) for r, its in batch for i, c in its if c is not None]
            if items:
                pr = s.probs(s.embed([c for _, _, c in items]), allp)
                for (f, i, _), p in zip(items, pr):
                    fo.write(json.dumps(dict(file=f, i=i, p_pencil=round(float(p[:a].sum()), 3), p_pen=round(float(p[a:b].sum()), 3),
                                             p_other=round(float(p[b:].sum()), 3), top=allp[int(p.argmax())][13:])) + '\n')
            for r, its in batch:
                for i, c in its:
                    if c is None:
                        fo.write(json.dumps(dict(file=r['file'], i=i, unjudged=True)) + '\n')
            fo.flush()
            print(k + len(batch), flush=True)


def resolve(pool):
    A = {(r['file'], r['i']): r for r in rj(os.path.join(W, AUDIT))}
    out, why = [], collections.Counter()
    for r in rj(f'{W}/candidates/{pool}_raw.jsonl'):
        boxes, mask, bad = [], [], None
        for i, b in enumerate(r['boxes']):
            if b['cls'] != 'penpencil':
                boxes.append(b); continue
            q = A.get((r['file'], i))
            x1, y1, x2, y2 = b['xyxy']
            if q and not q.get('unjudged') and q['p_pencil'] >= PENCIL_MIN:
                boxes.append(dict(cls='pencil', xyxy=b['xyxy'], p_pencil=q['p_pencil']))
            elif q and not q.get('unjudged') and q['p_pen'] + q['p_other'] >= PEN_MIN:
                why['pen_left_unlabelled'] += 1
            elif (x2 - x1) * (y2 - y1) < MASK_MAX:
                mask.append(b['xyxy']); why['unsure_masked'] += 1
            else:
                bad = 'unsure_pen_or_pencil'
        if bad:
            why['photo_dropped:' + bad] += 1; continue
        had_pen = any(b['cls'] == 'penpencil' for b in r['boxes'])
        r = dict(r, boxes=boxes)
        if not boxes and had_pen:  # only pens were in the photo: a pencil-lookalike negative
            r['lookalike_for'] = 'pencil'
        if mask:
            r['mask'] = mask
        out.append(r)
    wj(f'{W}/candidates/{pool}.jsonl', out)
    print(len(out), 'photos;', dict(why), '; pencil boxes', sum(b['cls'] == 'pencil' for r in out for b in r['boxes']),
          'in', sum(any(b['cls'] == 'pencil' for b in r['boxes']) for r in out), 'photos')


if __name__ == '__main__':
    {'score': score, 'resolve': resolve}[sys.argv[1]](sys.argv[2] if len(sys.argv) > 2 else 'o365')
