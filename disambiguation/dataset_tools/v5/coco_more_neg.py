"""Two more COCO 2017 pools for v7, downloaded into images/coco (same layout as coco_selected):
  more: near-range objects not picked before (largest box of book / utensil / bottle / smartphone >= 2% of the image,
        or any key / wallet / pencil / can box), from candidates/coco_lvis.jsonl      -> candidates/coco_more.jsonl
  neg:  verified lookalike photos without any thesis object: COCO is exhaustive for bottle/book/cell phone/fork/spoon/
        apple/orange, and LVIS must mark pencil as absent (neg set) for pen/marker photos. Lookalikes come from LVIS boxes
        (pen, marker, crayon, paintbrush, chopstick, knife, remote, calculator, mug, cup, jar, tomato, ball, handbag,
        credit card, aerosol can).                                                       -> candidates/coco_neg.jsonl
  python coco_more_neg.py [neg_cap_per_group=300]"""
import os, sys, json, random, collections, hashlib, requests
from concurrent.futures import ThreadPoolExecutor
from common import W, rj

random.seed(17)
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sel = {r['coco_id'] for p in ('coco_selected', 'coco_fruit') for r in rj(f'{W}/candidates/{p}.jsonl')}
pool = rj(f'{W}/candidates/coco_lvis.jsonl')
in_pool = {r['coco_id'] for r in pool}
more = [r for r in pool if r['coco_id'] not in sel and (
    any(r['max_area'].get(c, 0) >= 0.02 for c in ('book', 'utensil', 'bottle', 'smartphone')) or
    any(c in r['max_area'] for c in ('key', 'wallet', 'pencil', 'can')))]
print('more candidates', len(more), collections.Counter(c for r in more for c in r['max_area']))

# ---- negatives ----
TARGET_COCO = {'bottle', 'book', 'cell phone', 'fork', 'spoon', 'apple', 'orange'}
LOOK = {'pen': 'pencil', 'marker': 'pencil', 'crayon': 'pencil', 'paintbrush': 'pencil', 'chopstick': 'utensil',
        'knife': 'utensil', 'steak_knife': 'utensil', 'remote_control': 'smartphone', 'calculator': 'smartphone',
        'mug': 'can', 'cup': 'can', 'jar': 'bottle', 'tomato': 'fruit', 'ball': 'fruit', 'tennis_ball': 'fruit',
        'handbag': 'wallet', 'credit_card': 'wallet', 'aerosol_can': 'can'}
LV_TARGET = {'key', 'wallet', 'pencil', 'can', 'beer_can', 'lime', 'lemon', 'peach', 'mandarin_orange', 'clementine'}
imgs, has_target = {}, set()
for split in ('train2017', 'val2017'):
    d = json.load(open(f'{W}/raw/coco/annotations/instances_{split}.json'))
    lic = {l['id']: l['url'] for l in d['licenses']}
    cats = {c['id']: c['name'] for c in d['categories']}
    for i in d['images']:
        imgs[i['id']] = dict(w=i['width'], h=i['height'], url=i['coco_url'], flickr=i.get('flickr_url'), license=lic[i['license']])
    for a in d['annotations']:
        if cats[a['category_id']] in TARGET_COCO:
            has_target.add(a['image_id'])
    del d
look = collections.defaultdict(set)
status = collections.defaultdict(dict)
for split in ('train', 'val'):
    d = json.load(open(f'{W}/raw/lvis/lvis_v1_{split}.json'))
    cats = {c['id']: c['name'] for c in d['categories']}
    for i in d['images']:
        for c in i.get('neg_category_ids', []):
            if cats[c] in LV_TARGET:
                status[i['id']][cats[c]] = 'absent'
        for c in i.get('not_exhaustive_category_ids', []):
            if cats[c] in LV_TARGET:
                status[i['id']][cats[c]] = 'incomplete'
    for a in d['annotations']:
        n = cats[a['category_id']]
        if n in LV_TARGET:
            has_target.add(a['image_id'])
        elif n in LOOK:
            look[a['image_id']].add(n)
    del d
groups = collections.defaultdict(list)
for iid, ns in look.items():
    if iid in has_target or iid in in_pool or iid not in imgs:
        continue
    st = status.get(iid, {})
    if any(v == 'incomplete' for v in st.values()):
        continue
    kinds = {LOOK[n] for n in ns}
    if 'pencil' in kinds and st.get('pencil') != 'absent':
        continue  # a pen photo is only a safe negative when LVIS checked that no pencil is in it
    for k in kinds:
        groups[k].append(iid)
neg = {}
for k, ids in groups.items():
    random.shuffle(ids)
    for iid in ids[:CAP]:
        neg[iid] = k
print('negative groups available', {k: len(v) for k, v in groups.items()}, '-> chosen', collections.Counter(neg.values()))
negrecs = []
for iid, k in neg.items():
    im = imgs[iid]
    negrecs.append(dict(id=f'coco_{iid}', source='COCO 2017 + LVIS v1 (verified lookalike negative)', coco_id=iid, group=f'coco_{iid}',
                        url=im['url'], flickr=im['flickr'], license=im['license'], w=im['w'], h=im['h'], boxes=[], max_area={},
                        lookalikes=sorted(look[iid]), lookalike_for=k,
                        lvis_status={c: status.get(iid, {}).get(c, 'unknown') for c in ('key', 'wallet', 'pencil', 'can')},
                        known=['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'orange'],
                        annotation_url='https://cocodataset.org / https://www.lvisdataset.org (CC BY 4.0)'))

os.makedirs(f'{W}/images/coco', exist_ok=True)


def fetch(r):
    p = f"{W}/images/coco/{r['id']}.jpg"
    if not os.path.exists(p):
        for _ in range(4):
            try:
                b = requests.get(r['url'], timeout=60).content
                if b[:2] == b'\xff\xd8':
                    open(p, 'wb').write(b)
                    break
            except requests.RequestException:
                pass
    if os.path.exists(p):
        r['file'] = f"images/coco/{r['id']}.jpg"
        r['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        return r


for name, recs in (('coco_more', more), ('coco_neg', negrecs)):
    with ThreadPoolExecutor(24) as ex:
        got = [x for x in ex.map(fetch, recs) if x]
    with open(f'{W}/candidates/{name}.jsonl', 'w') as f:
        for r in got:
            f.write(json.dumps(r) + '\n')
    print(name, 'downloaded', len(got), 'of', len(recs))
