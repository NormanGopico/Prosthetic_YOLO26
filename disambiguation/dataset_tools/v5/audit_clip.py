"""Check every labelled box against what it is supposed to show, with zero-shot CLIP on the box crop.
For each class, "good" prompts describe the object as the thesis means it and "bad" prompts describe the
lookalikes that end up under the same label in public data (flip/keypad/toy phones, pens, handbags, slices...).
Boxes whose crop is under MIN_SIDE px are recorded as unjudged. Results are cached per image file.
  python audit_clip.py <candidate pool> [<pool> ...]   -> <work>/clip_audit.jsonl
Use review_clip.py to look at the flagged boxes before anything is quarantined."""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

MIN_SIDE = 40
P = {
    'smartphone': (['a photo of a modern touchscreen smartphone', 'a photo of a smartphone with a large touch screen',
                    'a photo of an iPhone', 'a photo of the back of a modern smartphone', 'a photo of a tablet computer'],
                   ['a photo of an old flip phone', 'a photo of an old mobile phone with a number keypad',
                    'a photo of a BlackBerry phone with a QWERTY keyboard', 'a photo of a toy phone',
                    'a photo of a cordless landline telephone handset', 'a photo of a TV remote control',
                    'a photo of a calculator', 'a photo of a portable game console', 'a photo of a camera',
                    'a photo of a wallet', 'a photo of an mp3 player']),
    'pencil': (['a photo of a wooden pencil', 'a photo of a colored pencil', 'a photo of a sharpened graphite pencil',
                'a photo of a mechanical pencil'],
               ['a photo of a ballpoint pen', 'a photo of a marker pen', 'a photo of a highlighter', 'a photo of a paintbrush',
                'a photo of chopsticks', 'a photo of a knife', 'a photo of a crayon']),
    'key': (['a photo of a metal key', 'a photo of a bunch of keys on a key ring', 'a photo of a car key'],
            ['a photo of a computer keyboard', 'a photo of a key card', 'a photo of a padlock', 'a photo of a bottle opener',
             'a photo of a USB flash drive', 'a photo of coins', 'a photo of a lanyard']),
    'wallet': (['a photo of a wallet', 'a photo of a leather wallet', 'a photo of a small coin purse'],
               ['a photo of a handbag', 'a photo of a backpack', 'a photo of a smartphone', 'a photo of a book',
                'a photo of a passport', 'a photo of a credit card', 'a photo of a pencil case']),
    'can': (['a photo of a beverage can', 'a photo of a soda can', 'a photo of a tin can of food'],
            ['a photo of a bottle', 'a photo of a cup', 'a photo of a mug', 'a photo of a jar', 'a photo of a candle']),
    'bottle': (['a photo of a bottle', 'a photo of a plastic water bottle', 'a photo of a glass bottle'],
               ['a photo of a cup', 'a photo of a vase', 'a photo of a beverage can', 'a photo of a glass of wine',
                'a photo of a jar', 'a photo of a candle']),
    'book': (['a photo of a book', 'a photo of a notebook', 'a photo of a stack of books', 'a photo of an open book'],
             ['a photo of a laptop', 'a photo of a tablet computer', 'a photo of a cardboard box', 'a photo of a picture frame',
              'a photo of a single sheet of paper', 'a photo of a wallet', 'a photo of a smartphone']),
    'utensil': (['a photo of a spoon', 'a photo of a fork'],
                ['a photo of a knife', 'a photo of chopsticks', 'a photo of a spatula', 'a photo of a toothbrush',
                 'a photo of a pen', 'a photo of a ladle']),
}
FRUIT_GOOD = ['a photo of a whole apple', 'a photo of a whole orange', 'a photo of a whole lemon',
              'a photo of a whole lime', 'a photo of a whole peach']
FRUIT_BAD = ['a photo of a sliced fruit', 'a photo of a lemon wedge', 'a photo of peeled orange segments',
             'a photo of an apple core', 'a photo of a tomato', 'a photo of a ball', 'a photo of a glass of juice',
             'a photo of a pie', 'a photo of a fruit drawing']
FRUITS = ['apple', 'orange', 'lemon', 'lime', 'peach']
for f in FRUITS:
    P[f] = (FRUIT_GOOD, FRUIT_BAD)

if __name__ == '__main__':
    out = os.path.join(W, 'clip_audit.jsonl')
    done = {r['file'] for r in rj(out)}
    recs = [r for p in sys.argv[1:] for r in rj(f'{W}/candidates/{p}.jsonl') if r.get('file') and r['file'] not in done]
    recs = list({r['file']: r for r in recs}.values())
    print('images to audit', len(recs), flush=True)
    s = Scorer()


    def load(r):
        im = imread(os.path.join(W, r['file']))
        items = []
        if im is None:
            return r, items
        for i, b in enumerate(r['boxes']):
            if b['cls'] in P:
                items.append((i, b['cls'], crop(im, b['xyxy'], min_side=MIN_SIDE)))
        return r, items


    with open(out, 'a', encoding='utf-8') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(recs), 256):
            batch = list(ex.map(load, recs[k:k + 256]))
            crops = [(r, i, c, cr) for r, items in batch for i, c, cr in items if cr is not None]
            emb = s.embed([x[3] for x in crops])
            res = {}
            for c in {x[2] for x in crops}:
                idx = [j for j, x in enumerate(crops) if x[2] == c]
                good, bad = P[c]
                pr = s.probs(emb[idx], good + bad)
                for j, p in zip(idx, pr):
                    top = int(p.argmax())
                    d = dict(p_good=round(float(p[:len(good)].sum()), 3), top=(good + bad)[top][13:])
                    if c in FRUITS:
                        d['kind'] = FRUITS[int(p[:len(good)].argmax())]
                    res[(crops[j][0]['file'], crops[j][1])] = d
            for r, items in batch:
                boxes = [dict(i=i, cls=c, **res[(r['file'], i)]) if (r['file'], i) in res else dict(i=i, cls=c, unjudged=True)
                         for i, c, _ in items]
                fo.write(json.dumps(dict(file=r['file'], boxes=boxes)) + '\n')
            fo.flush()
            print(k + len(batch), flush=True)
    print('done')
