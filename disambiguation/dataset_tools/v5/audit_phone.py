"""Three-way CLIP check of every smartphone box: modern smartphone / older phone (flip, keypad, BlackBerry,
cordless handset) / not a phone (wallet, remote, mp3 player...). Decorated cases are described on the modern
side so they are not mistaken for toys. Crops under 40 px are recorded as unjudged.
  python audit_phone.py <pool> [...]   -> <work>/phone_audit.jsonl  {file, i, p_modern, p_old, p_other}"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, imread
from clipzs import Scorer, crop

MODERN = ['a photo of a smartphone with a large touchscreen and no keypad', 'a photo of the back of a smartphone with a camera lens',
          'a photo of an iPhone', 'a photo of an Android phone', 'a photo of a smartphone in a colorful decorated phone case',
          'a photo of a smartphone held in a hand', 'a photo of a smartphone lying on a table']
OLD = ['a photo of a flip phone', 'a photo of a mobile phone with a numeric keypad', 'a photo of a BlackBerry with a physical keyboard',
       'a photo of a cordless home telephone handset', 'a photo of a slider phone with a keypad', 'a photo of an old Nokia phone']
OTHER = ['a photo of a wallet', 'a photo of a TV remote control', 'a photo of an iPod', 'a photo of a portable game console',
         'a photo of a calculator', 'a photo of a pocket camera', 'a photo of a power bank']
out = os.path.join(W, 'phone_audit.jsonl')
done = {(r['file'], r['i']) for r in rj(out)}
items = []
for p in sys.argv[1:]:
    for r in rj(f'{W}/candidates/{p}.jsonl'):
        for i, b in enumerate(r.get('boxes', [])):
            if b['cls'] == 'smartphone' and (r['file'], i) not in done:
                items.append((r['file'], i, tuple(b['xyxy'])))
items = list(dict.fromkeys(items))
print('boxes', len(items), flush=True)
s = Scorer()


def load(it):
    im = imread(os.path.join(W, it[0]))
    return it, (crop(im, it[2], min_side=40) if im is not None else None)


with open(out, 'a') as fo, ThreadPoolExecutor(8) as ex:
    for k in range(0, len(items), 512):
        got = list(ex.map(load, items[k:k + 512]))
        ok = [(it, c) for it, c in got if c is not None]
        pr = s.probs(s.embed([c for _, c in ok]), MODERN + OLD + OTHER) if ok else []
        res = {(it[0], it[1]): p for (it, _), p in zip(ok, pr)}
        for it, c in got:
            p = res.get((it[0], it[1]))
            d = dict(file=it[0], i=it[1])
            if p is None:
                d['unjudged'] = True
            else:
                a, b = len(MODERN), len(MODERN) + len(OLD)
                d.update(p_modern=round(float(p[:a].sum()), 3), p_old=round(float(p[a:b].sum()), 3), p_other=round(float(p[b:].sum()), 3))
            fo.write(json.dumps(d) + '\n')
        print(k + len(got), flush=True)
