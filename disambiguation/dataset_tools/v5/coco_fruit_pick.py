"""New COCO 2017 photos for the round-fruit kinds (apple, orange, lemon, lime, peach), with every thesis box.
Uses candidates/fruit_coco.jsonl (fruit_coco_lvis.py) and candidates/coco_lvis.jsonl (select_coco_lvis.py).
Rules: no crowd fruit region; at most 20 fruit boxes (no market piles); a fruit box >= 0.5% of the image;
LVIS-only kinds (lemon, lime, peach) only where LVIS marks the kind as exhaustively labelled; photos that have
thesis-class boxes but were dropped by select_coco_lvis.py (crowd, non-exhaustive LVIS, bookshelves) stay out.
  python coco_fruit_pick.py  -> images/coco/*.jpg + candidates/coco_fruit.jsonl"""
import json, os, random, collections, hashlib, requests
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, wj

CAPS = {'peach': 10 ** 9, 'lime': 10 ** 9, 'lemon': 10 ** 9, 'orange': 1300, 'apple': 700}
THESIS_COCO = {'bottle', 'book', 'cell phone', 'fork', 'spoon'}
fruit = {r['coco_id']: r for r in rj(W + '/candidates/fruit_coco.jsonl')}
cl = {r['coco_id']: r for r in rj(W + '/candidates/coco_lvis.jsonl')}
have = {r['coco_id'] for r in rj(W + '/candidates/coco_selected.jsonl')}
info, thesis_any = {}, set()
LIC = {}
for split in ['train2017', 'val2017']:
    d = json.load(open(f'{W}/raw/coco/annotations/instances_{split}.json'))
    LIC.update({l['id']: l['url'] for l in d['licenses']})
    cats = {c['id']: c['name'] for c in d['categories']}
    for i in d['images']:
        if i['id'] in fruit:
            info[i['id']] = i
    for a in d['annotations']:
        if a['image_id'] in fruit and cats[a['category_id']] in THESIS_COCO:
            thesis_any.add(a['image_id'])
    del d
elig, why = [], collections.Counter()
for iid, fr in fruit.items():
    if iid in have:
        continue
    if fr['crowd']:
        why['crowd_fruit'] += 1; continue
    if not fr['boxes']:
        continue
    if len(fr['boxes']) > 20:
        why['fruit_pile'] += 1; continue
    if any(fr['status'].get(k) != 'complete' for k in {b['cls'] for b in fr['boxes']} if k in ('lemon', 'lime', 'peach')):
        why['lvis_not_exhaustive'] += 1; continue
    if iid in thesis_any and iid not in cl:
        why['dropped_by_thesis_rules'] += 1; continue
    big = {}
    for b in fr['boxes']:
        a = (b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1])
        big[b['cls']] = max(big.get(b['cls'], 0), a)
    if max(big.values()) < 0.005:
        why['only_small_fruit'] += 1; continue
    elig.append((iid, big))
random.seed(3); random.shuffle(elig)
pick, n = {}, collections.Counter()
for k in CAPS:  # rarest kinds first
    for iid, big in elig:
        if n[k] >= CAPS[k]:
            break
        if big.get(k, 0) >= 0.005 and iid not in pick:
            pick[iid] = big
            for c in big:
                n[c] += 1
print('eligible', len(elig), 'skipped', dict(why), '-> picked', len(pick), dict(n))
recs = []
for iid in pick:
    i = info[iid]
    base = cl.get(iid)
    if base:
        r = dict(base)
    else:
        r = dict(id=f'coco_{iid}', source='COCO 2017 + LVIS v1', coco_id=iid, group=f'coco_{iid}', url=i['coco_url'],
                 flickr=i.get('flickr_url'), license=LIC[i['license']], w=i['width'], h=i['height'], boxes=[],
                 lvis_status={c: 'unknown' for c in ('key', 'wallet', 'pencil', 'can')}, lvis_annotated=False,
                 annotation_url='https://cocodataset.org / https://www.lvisdataset.org (CC BY 4.0)')
    r['fruit_pick'] = True
    recs.append(r)
os.makedirs(f'{W}/images/coco', exist_ok=True)


def fetch(r):
    p = f"{W}/images/coco/{r['id']}.jpg"
    if not os.path.exists(p):
        for _ in range(4):
            try:
                b = requests.get(r['url'], timeout=60).content
                if b[:2] == b'\xff\xd8':
                    open(p, 'wb').write(b); break
            except requests.RequestException:
                pass
    if os.path.exists(p):
        r['file'] = f"images/coco/{r['id']}.jpg"; r['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest(); return r


with ThreadPoolExecutor(24) as ex:
    got = [x for x in ex.map(fetch, recs) if x]
wj(W + '/candidates/coco_fruit.jsonl', got)
print('downloaded', len(got))
