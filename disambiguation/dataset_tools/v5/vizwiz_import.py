"""VizWiz-FewShot (CC BY 4.0): every instance of its 100 categories is annotated, so our classes it covers are exhaustive.
It has no can or pencil category, so those stay unknown (teacher-checked later)."""
import json, os, collections, requests
from concurrent.futures import ThreadPoolExecutor
from common import W, wj

MAP = {'bottle': 'bottle', 'cell_phone': 'smartphone', 'ipad': 'smartphone', 'book': 'book', 'spoon': 'utensil',
       'fork': 'utensil', 'wallet': 'wallet', 'apple': 'apple', 'key': 'key'}
AMBIG = {'wine', 'purse', 'album', 'magazine'}  # may hide an unlabelled bottle / wallet / book
d = json.load(open(W + '/../curation_v2/expansion/vizwiz.json'))
cats = {c['id']: c['name'] for c in d['categories']}
imgs = {i['id']: i for i in d['images']}
by = collections.defaultdict(list)
for a in d['annotations']:
    by[a['image_id']].append(a)
os.makedirs(W + '/images/vizwiz', exist_ok=True)
recs, drop = [], collections.Counter()
for iid, anns in by.items():
    names = {cats[a['category_id']] for a in anns}
    if not names & set(MAP):
        continue
    if names & AMBIG:
        drop['ambiguous_category_present'] += 1
        continue
    im = imgs[iid]
    w, h = im['width'], im['height']
    boxes = []
    for a in anns:
        n = cats[a['category_id']]
        if n in MAP:
            x, y, bw, bh = a['bbox']
            boxes.append(dict(cls=MAP[n], xyxy=[x / w, y / h, (x + bw) / w, (y + bh) / h], origin='vizwiz', fine=n))
    recs.append(dict(id=f'vizwiz_{iid}', source='VizWiz-FewShot', url=im['vizwiz_url'].replace('ivc.ischool.utexas.edu', 'vizwiz.cs.colorado.edu'), file=f"images/vizwiz/{im['file_name']}",
                     license='https://creativecommons.org/licenses/by/4.0/', page='https://vizwiz.org/tasks-and-datasets/object-localization/',
                     author='VizWiz team and contributors', group=f'vizwiz_{iid}', w=w, h=h, boxes=boxes,
                     known=['key', 'wallet', 'bottle', 'book', 'smartphone', 'utensil', 'apple']))
print(len(recs), dict(drop), collections.Counter(b['cls'] for r in recs for b in {x['cls']: x for x in r['boxes']}.values()))


def get(r):
    p = os.path.join(W, r['file'])
    if not os.path.exists(p):
        for _ in range(3):
            try:
                b = requests.get(r['url'], timeout=60).content
                if b[:2] == b'\xff\xd8':
                    open(p, 'wb').write(b)
                    break
            except requests.RequestException:
                pass
    return r if os.path.exists(p) else None


with ThreadPoolExecutor(12) as ex:
    got = [r for r in ex.map(get, recs) if r]
wj(W + '/candidates/vizwiz.jsonl', got)
print('downloaded', len(got))
