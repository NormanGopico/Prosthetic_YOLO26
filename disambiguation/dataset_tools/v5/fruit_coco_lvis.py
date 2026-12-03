"""Round-fruit boxes for COCO 2017 images, kept per fruit kind so the kinds can be trained separately
and merged into "round fruit" only when grips are chosen (or dropped again if only apple is allowed).
  COCO: apple, orange (exhaustive in every COCO image; crowd regions recorded)
  LVIS v1 (federated): lemon, lime, peach, mandarin_orange/clementine/orange_(fruit) -> orange, apple
        status per image and kind: complete (boxes, exhaustive) / absent (verified none) / incomplete / unknown
  python fruit_coco_lvis.py   -> <work>/candidates/fruit_coco.jsonl  (one line per COCO image with any fruit info)"""
import json, collections, os
from common import W

COCO_FRUIT = {'apple': 'apple', 'orange': 'orange'}
LVIS_FRUIT = {'apple': 'apple', 'orange_(fruit)': 'orange', 'mandarin_orange': 'orange', 'clementine': 'orange',
              'lemon': 'lemon', 'lime': 'lime', 'peach': 'peach'}
imgs, boxes, crowd = {}, collections.defaultdict(list), collections.defaultdict(set)
for split in ['train2017', 'val2017']:
    d = json.load(open(f'{W}/raw/coco/annotations/instances_{split}.json'))
    cats = {c['id']: c['name'] for c in d['categories']}
    for i in d['images']:
        imgs[i['id']] = (i['width'], i['height'])
    for a in d['annotations']:
        n = cats[a['category_id']]
        if n in COCO_FRUIT:
            if a['iscrowd']:
                crowd[a['image_id']].add(COCO_FRUIT[n]); continue
            boxes[a['image_id']].append((COCO_FRUIT[n], n, a['bbox'], 'coco'))
    del d
status = collections.defaultdict(dict)
for split in ['train', 'val']:
    d = json.load(open(f'{W}/raw/lvis/lvis_v1_{split}.json'))
    cats = {c['id']: c['name'] for c in d['categories']}
    ids = {c for c, n in cats.items() if n in LVIS_FRUIT}
    for i in d['images']:
        if i['id'] not in imgs: continue
        st = status[i['id']]; st['_lvis'] = True
        for c in i.get('neg_category_ids', []):
            if c in ids: st.setdefault(LVIS_FRUIT[cats[c]], 'absent')
        for c in i.get('not_exhaustive_category_ids', []):
            if c in ids: st[LVIS_FRUIT[cats[c]]] = 'incomplete'
    for a in d['annotations']:
        n = cats[a['category_id']]
        if n not in LVIS_FRUIT or a['image_id'] not in imgs: continue
        k = LVIS_FRUIT[n]; st = status[a['image_id']]
        if st.get(k) != 'incomplete': st[k] = 'complete'
        if k in ('apple', 'orange'):
            continue  # COCO already has every apple and orange box in these images
        boxes[a['image_id']].append((k, n, a['bbox'], 'lvis'))
    del d
n = collections.Counter()
with open(f'{W}/candidates/fruit_coco.jsonl', 'w') as f:
    for iid in set(boxes) | set(status) | set(crowd):
        W_, H_ = imgs[iid]; st = status.get(iid, {})
        bl = [dict(cls=k, fine=fine, origin=org, xyxy=[x / W_, y / H_, (x + w) / W_, (y + h) / H_])
              for k, fine, (x, y, w, h), org in boxes.get(iid, [])]
        if not bl and not crowd.get(iid) and not any(v in ('incomplete', 'complete') for v in st.values()):
            continue
        f.write(json.dumps(dict(coco_id=iid, boxes=bl, crowd=sorted(crowd.get(iid, ())),
                                status={k: st.get(k, 'unknown') for k in ('lemon', 'lime', 'peach')})) + '\n')
        for k in {b['cls'] for b in bl}: n[k] += 1
print('COCO images with fruit boxes per kind:', dict(n))
