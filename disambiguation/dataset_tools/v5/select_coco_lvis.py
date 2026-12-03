"""Select COCO 2017 images for the thesis classes.
COCO boxes are exhaustive for bottle/book/cell phone/fork/spoon/apple; LVIS (same images) adds key/wallet/pencil/can.
Writes candidates/coco_lvis.jsonl with per-image completeness info for the LVIS-only classes."""
import json, sys, collections, os
W = sys.argv[1]
COCO_MAP = {'bottle': 'bottle', 'book': 'book', 'cell phone': 'smartphone', 'fork': 'utensil', 'spoon': 'utensil', 'apple': 'apple'}
COCO_NEG = {'knife', 'orange', 'remote', 'cup', 'wine glass', 'scissors', 'toothbrush', 'mouse', 'keyboard', 'laptop', 'handbag'}
LVIS_MAP = {'key': 'key', 'wallet': 'wallet', 'pencil': 'pencil', 'can': 'can', 'beer_can': 'can'}
LVIS_ONLY = ['key', 'wallet', 'pencil', 'can']
LIC = {}
imgs, boxes, crowd = {}, collections.defaultdict(list), collections.defaultdict(set)
for split in ['train2017', 'val2017']:
    d = json.load(open(f'{W}/raw/coco/annotations/instances_{split}.json'))
    LIC.update({l['id']: l['url'] for l in d['licenses']})
    cats = {c['id']: c['name'] for c in d['categories']}
    for i in d['images']:
        imgs[i['id']] = dict(file=i['file_name'], split=split, w=i['width'], h=i['height'], license=LIC[i['license']], flickr=i.get('flickr_url'), coco_url=i['coco_url'])
    for a in d['annotations']:
        n = cats[a['category_id']]
        if n in COCO_MAP:
            if a['iscrowd']: crowd[a['image_id']].add(COCO_MAP[n]); continue
            boxes[a['image_id']].append((COCO_MAP[n], n, a['bbox'], 'coco'))
    del d
lv_status = collections.defaultdict(dict)  # image -> class -> complete/absent/incomplete
for split in ['train', 'val']:
    d = json.load(open(f'{W}/raw/lvis/lvis_v1_{split}.json'))
    cats = {c['id']: c['name'] for c in d['categories']}
    ids = {c for c, n in cats.items() if n in LVIS_MAP}
    for i in d['images']:
        iid = i['id']
        if iid not in imgs: continue
        st = lv_status[iid]
        for c in i.get('neg_category_ids', []):
            if c in ids: st.setdefault(LVIS_MAP[cats[c]], 'absent')
        for c in i.get('not_exhaustive_category_ids', []):
            if c in ids: st[LVIS_MAP[cats[c]]] = 'incomplete'
        st['_lvis'] = True
    for a in d['annotations']:
        n = cats[a['category_id']]
        if n in LVIS_MAP and a['image_id'] in imgs:
            boxes[a['image_id']].append((LVIS_MAP[n], n, a['bbox'], 'lvis'))
            st = lv_status[a['image_id']]
            if st.get(LVIS_MAP[n]) != 'incomplete': st[LVIS_MAP[n]] = 'complete'
    del d
out = open(f'{W}/candidates/coco_lvis.jsonl', 'w'); stats = collections.Counter(); drop = collections.Counter()
for iid, bl in boxes.items():
    im = imgs[iid]; W_, H_ = im['w'], im['h']; st = lv_status.get(iid, {})
    if crowd.get(iid): drop['crowd_region'] += 1; continue
    if any(st.get(c) == 'incomplete' for c in LVIS_ONLY if any(b[0] == c for b in bl)): drop['lvis_not_exhaustive'] += 1; continue
    nb = collections.Counter(b[0] for b in bl)
    if nb['book'] > 8: drop['bookshelf_many_books'] += 1; continue
    if sum(nb.values()) > 25: drop['too_many_instances'] += 1; continue
    bb = []
    for cls, fine, (x, y, w, h), org in bl:
        bb.append(dict(cls=cls, fine=fine, origin=org, xyxy=[x / W_, y / H_, (x + w) / W_, (y + h) / H_], area=w * h / (W_ * H_)))
    # drop exact duplicate boxes (LVIS + COCO may overlap only for different classes, but be safe)
    maxarea = collections.defaultdict(float)
    for b in bb: maxarea[b['cls']] = max(maxarea[b['cls']], b['area'])
    rec = dict(id=f'coco_{iid}', source='COCO 2017 + LVIS v1', coco_id=iid, group=f'coco_{iid}', url=im['coco_url'], flickr=im['flickr'],
               license=im['license'], w=W_, h=H_, boxes=bb, max_area=maxarea,
               lvis_status={c: st.get(c, 'unknown') for c in LVIS_ONLY}, lvis_annotated=bool(st.get('_lvis')),
               annotation_url='https://cocodataset.org / https://www.lvisdataset.org (CC BY 4.0)')
    out.write(json.dumps(rec) + '\n')
    for c in maxarea: stats[c] += 1
print('kept per class (images):', dict(stats)); print('dropped:', dict(drop))
