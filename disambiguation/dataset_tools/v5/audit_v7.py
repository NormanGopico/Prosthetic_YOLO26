"""v7 CLIP audits (ViT-L/14@336px, see clipzs.py). Results are cached per file/box, so reruns only add new images.
  python audit_v7.py scene <pool> [...]    whole-image scene groups      -> <work>/scene_audit.jsonl
  python audit_v7.py box <pool> [...]      stricter per-box checks       -> <work>/clip_audit2.jsonl
  python audit_v7.py teacher [min_conf] [pool ...]   unlabelled v6_1 detections (preds_v61) -> <work>/teacher_crop_audit.jsonl
Scene groups flag photos outside the thesis setting (bookshelves, store/bar/fridge shelves, markets, conveyor lines,
drawings, collages, ads/menus, screenshots, crowds; studio product shots are told apart from print)
and give a context score (objects on a table or held in a hand). Box prompts come in good / neutral / bad sets;
build_v7.py rejects a photo when a box's bad share is high (thresholds set by eye from contact sheets)."""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

SCENE = {
    'shelf_books': ['a photo of a bookshelf full of books', 'a photo of library shelves with many books', 'a photo of a bookstore'],
    'shelf_store': ['a photo of supermarket shelves full of products', 'a photo of a store shelf lined with bottles',
                    'a photo of shelves of liquor bottles behind a bar', 'a photo of an open refrigerator full of food and drinks'],
    'market': ['a photo of a market stall', 'a photo of a fruit stand at a market', 'a photo of crates of fruit for sale'],
    'factory': ['a photo of bottles on a conveyor belt in a factory', 'a photo of a bottling production line',
                'a photo of industrial machinery'],
    'drawing': ['a drawing', 'an illustration', 'a cartoon', 'a painting', 'a 3D rendering'],
    'collage': ['a collage of several photos', 'a grid of many small photos'],
    'print': ['a printed advertisement', 'a restaurant menu', 'a poster', 'a page of a magazine', 'a product catalog page',
              'a photo with large text written over it'],
    'screenshot': ['a screenshot', 'a screenshot of a website'],
    'studio': ['a product photo on a plain white background', 'a product photo on a plain studio background'],
    'crowd': ['a photo of a crowd of people', 'a photo of a busy street', 'a photo of a party with many people'],
    'table': ['a photo of objects on a table', 'a photo of items on a desk', 'a photo of a dining table with food',
              'a photo of a kitchen counter'],
    'hand': ['a photo of a hand holding an object', 'a close-up photo of an object'],
    'room': ['a photo of a living room', 'a photo of a kitchen', 'a photo of a bedroom', 'a photo of an office'],
    'person': ['a photo of a person', 'a photo of people eating'],
    'outdoor': ['a photo taken outdoors', 'a photo of a park', 'a photo of a beach'],
}
# per class: (good, neutral, bad)
BOX = {
    'book': (['a photo of a book', 'a photo of a hardcover book', 'a photo of a paperback book', 'a photo of a closed book lying on a table',
              'a photo of an open book', 'a photo of a stack of books', 'a photo of a notebook', 'a photo of a book spine'],
             ['a photo of a magazine', 'a photo of a notepad', 'a photo of a comic book'],
             ['a photo of a newspaper', 'a photo of a sheet of paper', 'a photo of a pile of papers', 'a photo of an envelope',
              'a photo of a DVD case', 'a photo of a laptop', 'a photo of a tablet computer', 'a photo of a cardboard box',
              'a photo of a framed picture', 'a photo of a painting', 'a photo of a restaurant menu', 'a photo of a sign',
              'a photo of a poster', 'a photo of a smartphone', 'a photo of a wallet', 'a photo of a folder', 'a photo of a box of tissues']),
    'bottle': (['a photo of a bottle', 'a photo of a plastic water bottle', 'a photo of a glass bottle', 'a photo of a wine bottle',
                'a photo of a beer bottle', 'a photo of a ketchup bottle', 'a photo of a shampoo bottle', 'a photo of a reusable water bottle'],
               ['a photo of a jug', 'a photo of a carafe', 'a photo of a thermos flask'],
               ['a photo of a drinking glass', 'a photo of a cup', 'a photo of a mug', 'a photo of a vase', 'a photo of a beverage can',
                'a photo of a jar', 'a photo of a candle', 'a photo of a milk carton', 'a photo of an aerosol spray can', 'a photo of a lamp',
                'a photo of a person']),
    'can': (['a photo of a soda can', 'a photo of a beer can', 'a photo of a beverage can', 'a photo of a tin can of food',
             'a photo of an aluminium drink can'],
            ['a photo of a paint can', 'a photo of a coffee tin'],
            ['a photo of an aerosol spray can', 'a photo of a bottle', 'a photo of a cup', 'a photo of a mug', 'a photo of a jar',
             'a photo of a candle', 'a photo of a drinking glass', 'a photo of a battery', 'a photo of a trash bin']),
    'pencil': (['a photo of a wooden pencil', 'a photo of a yellow graphite pencil', 'a photo of a colored pencil',
                'a photo of a sharpened pencil', 'a photo of a mechanical pencil', 'a photo of a pencil with an eraser'],
               [],
               ['a photo of a ballpoint pen', 'a photo of a gel pen', 'a photo of a fountain pen', 'a photo of a marker pen',
                'a photo of a highlighter', 'a photo of a paintbrush', 'a photo of chopsticks', 'a photo of a knife', 'a photo of a crayon',
                'a photo of a stylus', 'a photo of a stick', 'a photo of a drinking straw', 'a photo of a screwdriver']),
    'key': (['a photo of a metal key', 'a photo of a house key', 'a photo of a car key', 'a photo of a bunch of keys on a key ring',
             'a photo of keys with a keychain'],
            [],
            ['a photo of a computer keyboard', 'a photo of a key card', 'a photo of a padlock', 'a photo of a bottle opener',
             'a photo of a USB flash drive', 'a photo of coins', 'a photo of a lanyard', 'a photo of a remote control',
             'a photo of scissors', 'a photo of a door handle']),
    'wallet': (['a photo of a wallet', 'a photo of a leather wallet', 'a photo of a small coin purse', 'a photo of a bifold wallet',
                'a photo of a zip wallet'],
               [],
               ['a photo of a handbag', 'a photo of a backpack', 'a photo of a smartphone', 'a photo of a book', 'a photo of a passport',
                'a photo of a credit card', 'a photo of a pencil case', 'a photo of a phone case', 'a photo of a notebook',
                'a photo of a makeup bag']),
    'smartphone': (['a photo of a modern touchscreen smartphone', 'a photo of a smartphone with a large touch screen',
                    'a photo of an iPhone', 'a photo of the back of a modern smartphone'],
                   ['a photo of a tablet computer'],
                   ['a photo of an old flip phone', 'a photo of an old mobile phone with a number keypad', 'a photo of a remote control',
                    'a photo of a calculator', 'a photo of a portable game console', 'a photo of a camera', 'a photo of a wallet',
                    'a photo of a book', 'a photo of a laptop', 'a photo of a computer monitor', 'a photo of a television']),
    'utensil': (['a photo of a spoon', 'a photo of a fork', 'a photo of a plastic spoon', 'a photo of a plastic fork', 'a photo of a teaspoon'],
                [],
                ['a photo of a knife', 'a photo of chopsticks', 'a photo of a spatula', 'a photo of a toothbrush', 'a photo of a pen',
                 'a photo of a ladle', 'a photo of tongs', 'a photo of a whisk', 'a photo of a straw']),
}
MIN_SIDE = 40


def score(s, crops, prompts):
    good, neu, bad = prompts
    allp = good + neu + bad
    pr = s.probs(s.embed(crops), allp)
    a, b = len(good), len(good) + len(neu)
    return [dict(p_good=round(float(p[:a].sum()), 3), p_neutral=round(float(p[a:b].sum()), 3), p_bad=round(float(p[b:].sum()), 3),
                 top=allp[int(p.argmax())][13:]) for p in pr]


def records(pools):
    recs = [r for p in pools for r in rj(f'{W}/candidates/{p}.jsonl') if r.get('file')]
    return list({r['file']: r for r in recs}.values())


def run_scene(pools):
    out = os.path.join(W, 'scene_audit.jsonl')
    done = {r['file'] for r in rj(out)}
    recs = [r for r in records(pools) if r['file'] not in done]
    print('scene: images', len(recs), flush=True)
    s = Scorer()
    names = [g for g in SCENE for _ in SCENE[g]]
    prompts = [p for g in SCENE for p in SCENE[g]]
    with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(recs), 256):
            got = [(r, im) for r, im in zip(recs[k:k + 256], ex.map(lambda r: imread(os.path.join(W, r['file'])), recs[k:k + 256]))
                   if im is not None]
            pr = s.probs(s.embed([im for _, im in got]), prompts)
            for (r, _), p in zip(got, pr):
                g = {}
                for n, v in zip(names, p):
                    g[n] = g.get(n, 0) + float(v)
                fo.write(json.dumps(dict(file=r['file'], **{n: round(v, 3) for n, v in g.items()})) + '\n')
            fo.flush()
            print(k + len(got), flush=True)


def run_box(pools):
    out = os.path.join(W, 'clip_audit2.jsonl')
    done = {r['file'] for r in rj(out)}
    recs = [r for r in records(pools) if r['file'] not in done]
    print('box: images', len(recs), flush=True)
    s = Scorer()

    def load(r):
        im = imread(os.path.join(W, r['file']))
        if im is None:
            return r, []
        return r, [(i, b['cls'], crop(im, b['xyxy'], min_side=MIN_SIDE)) for i, b in enumerate(r['boxes']) if b['cls'] in BOX]

    with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(recs), 256):
            batch = list(ex.map(load, recs[k:k + 256]))
            res = {}
            for c in BOX:
                items = [(r['file'], i, cr) for r, its in batch for i, cc, cr in its if cc == c and cr is not None]
                if items:
                    for (f, i, _), d in zip(items, score(s, [x[2] for x in items], BOX[c])):
                        res[(f, i)] = d
            for r, its in batch:
                fo.write(json.dumps(dict(file=r['file'], boxes=[dict(i=i, cls=c, **res[(r['file'], i)]) if (r['file'], i) in res
                                                                 else dict(i=i, cls=c, unjudged=True) for i, c, _ in its])) + '\n')
            fo.flush()
            print(k + len(batch), flush=True)


def fkey(f, xy):
    return f + '|' + ','.join(f'{v:.4f}' for v in xy)


POOLS = ['v4', 'legacy', 'coco_selected', 'vizwiz', 'orbit', 'oiv_extra', 'commons_extra', 'coco_fruit', 'oiv_boxed',
         'coco_more', 'coco_neg', 'oiv_boxed2', 'o365', 'o365t']


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def _inside(p, g):
    ix = max(0, min(p[2], g[2]) - max(p[0], g[0])); iy = max(0, min(p[3], g[3]) - max(p[1], g[1])); ar = (p[2] - p[0]) * (p[3] - p[1])
    return ix * iy / ar if ar > 0 else 0


LONG = ('utensil', 'pencil', 'bottle')


def run_teacher(min_conf, pools, padded=False):
    """Only detections that do not match a labelled box are scored (the build only asks about possible missing labels).
    padded=True ('teacher_lb'): only the long classes, on crops padded to a square (clipzs.crop letterbox=True) ->
    teacher_crop_audit_lb.jsonl. On LVIS forks/spoons vs knives, chopsticks, spatulas, toothbrushes, pens, ladles, tongs and
    straws, a fork or spoon longer than 1.6:1 reached the build's 0.7 cut in 68% of cases (centre crop 44%) with 12% of
    lookalikes (8%); thin ones the centre crop could not judge, 39% (10%)."""
    out = os.path.join(W, 'teacher_crop_audit_lb.jsonl' if padded else 'teacher_crop_audit.jsonl')
    done = {fkey(r['file'], r['xyxy']) for r in rj(out)}
    labelled = {}
    for r in records(pools or POOLS):
        labelled[r['file']] = r['boxes']
    items = {}
    for p in rj(W + '/preds_v61.jsonl'):
        if p['file'] not in labelled:
            continue
        boxes = labelled[p['file']]
        for name, conf, xy in p['preds']:
            if name not in BOX or conf < min_conf or fkey(p['file'], xy) in done or (padded and name not in LONG):
                continue
            if any(b['cls'] == name and (_iou(b['xyxy'], xy) >= 0.3 or _inside(xy, b['xyxy']) >= 0.7 or _inside(b['xyxy'], xy) >= 0.7)
                   for b in boxes):
                continue
            if any(_iou(b['xyxy'], xy) >= 0.45 or _inside(xy, b['xyxy']) >= 0.75 for b in boxes):
                continue
            items[fkey(p['file'], xy)] = (p['file'], name, xy)
    items = list(items.values())
    print('teacher crops', len(items), flush=True)
    s = Scorer()

    def load(it):
        im = imread(os.path.join(W, it[0]))
        if im is None:
            return it, None
        return it, (crop(im, it[2], min_side=6, letterbox=True, min_long=40) if padded else crop(im, it[2], min_side=32))

    with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
        for k in range(0, len(items), 512):
            got = list(ex.map(load, items[k:k + 512]))
            for c in BOX:
                sub = [(it, cr) for it, cr in got if it[1] == c and cr is not None]
                if sub:
                    for (it, _), d in zip(sub, score(s, [cr for _, cr in sub], BOX[c])):
                        fo.write(json.dumps(dict(file=it[0], cls=c, xyxy=it[2], **d)) + '\n')
            for it, cr in got:
                if cr is None:
                    fo.write(json.dumps(dict(file=it[0], cls=it[1], xyxy=it[2], unjudged=True)) + '\n')
            fo.flush()
            print(k + len(got), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'scene':
        run_scene(sys.argv[2:])
    elif mode == 'box':
        run_box(sys.argv[2:])
    elif mode in ('teacher', 'teacher_lb'):
        run_teacher(float(sys.argv[2]) if len(sys.argv) > 2 else 0.45, sys.argv[3:], padded=mode == 'teacher_lb')
    print('done')
