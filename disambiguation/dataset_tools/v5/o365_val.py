"""Objects365 v2 validation set as a candidate pool (pool name o365). Objects365 labels every instance of its 365
categories, so a photo's boxes are complete for all thesis classes. Licence: Objects365 is for academic use only
(annotations CC BY 4.0 by the Objects365 Consortium; the photos keep their own licences and are never redistributed,
see PROJECT_NOTES.md). The pool can be dropped from a build by leaving it out of CANDS.

  python o365_val.py select     raw/o365/zhiyuan_objv2_val.json -> candidates/o365_sel.jsonl (boxes, licences)
  python o365_val.py fetch      streams each val patch archive and keeps only the selected photos -> images/o365/,
                                candidates/o365_raw.jsonl
Objects365 has one class for pens and pencils ("Pen/Pencil"); those boxes are stored as cls 'penpencil' and
o365_pencil.py decides pencil / pen / unsure per box with CLIP before a photo can be used.
Photos with a Tablet box are skipped (tablets are not taught as smartphones and would be unlabelled lookalikes)."""
import os, sys, json, random, collections, tarfile, hashlib
from concurrent.futures import ThreadPoolExecutor
import requests
from common import W, wj, rj

random.seed(23)
URL = 'https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/val/'
MAP = {'Pen/Pencil': 'penpencil', 'Key': 'key', 'Fork': 'utensil', 'Spoon': 'utensil', 'Book': 'book', 'Wallet/Purse': 'wallet',
       'Canned': 'can', 'Bottle': 'bottle', 'Cell Phone': 'smartphone', 'Apple': 'apple', 'Orange/Tangerine': 'orange',
       'Lemon': 'lemon', 'Peach': 'peach'}
SKIP = {'Tablet'}
LOOK = {'Marker': 'pencil', 'Cosmetics Brush/Eyeliner Pencil': 'pencil', 'Knife': 'utensil', 'Chopsticks': 'utensil',
        'Remote': 'smartphone', 'Telephone': 'smartphone', 'Cup': 'can', 'Pencil Case': 'wallet', 'Handbag/Satchel': 'wallet',
        'Tomato': 'fruit', 'Pear': 'fruit', 'Keyboard': 'key'}
# a photo is selected for the weakest thesis classes first; common classes only when the object is near (large)
NEAR = {'penpencil': 0.002, 'key': 0.001, 'wallet': 0.003, 'utensil': 0.008, 'can': 0.01, 'smartphone': 0.01, 'book': 0.015,
        'bottle': 0.02, 'apple': 0.01, 'orange': 0.01, 'lemon': 0.01, 'peach': 0.01}
CAP = {'book': 1500, 'bottle': 1200, 'apple': 500, 'orange': 400, 'lemon': 400, 'peach': 300, 'smartphone': 1200, 'can': 1500}
PILE = {'penpencil': 12, 'utensil': 12, 'book': 15, 'bottle': 15, 'can': 15, 'apple': 20, 'orange': 20, 'lemon': 20, 'peach': 20,
        'key': 12, 'wallet': 8, 'smartphone': 8}
PRIORITY = ['penpencil', 'key', 'wallet', 'utensil', 'can', 'smartphone', 'book', 'bottle', 'peach', 'lemon', 'orange', 'apple']
NEG_CAP = 250


def select():
    d = json.load(open(f'{W}/raw/o365/zhiyuan_objv2_val.json', encoding='utf-8'))
    cats = {c['id']: c['name'] for c in d['categories']}
    lic = {l['id']: (l['name'], l['url']) for l in d['licenses']}
    ims = {i['id']: i for i in d['images']}
    per, look, skip, crowd = collections.defaultdict(list), collections.defaultdict(set), set(), set()
    for a in d['annotations']:
        n = cats[a['category_id']]
        i = ims[a['image_id']]
        if n in SKIP:
            skip.add(a['image_id'])
        elif n in MAP:
            if a.get('iscrowd'):
                crowd.add(a['image_id'])
            x, y, w, h = a['bbox']
            W_, H_ = i['width'], i['height']
            per[a['image_id']].append(dict(cls=MAP[n], xyxy=[round(max(0, x / W_), 5), round(max(0, y / H_), 5),
                                                              round(min(1, (x + w) / W_), 5), round(min(1, (y + h) / H_), 5)]))
        elif n in LOOK:
            look[a['image_id']].add(n)
    del d
    by_cls = collections.defaultdict(list)
    for iid, boxes in per.items():
        if iid in skip or iid in crowd:
            continue
        cnt = collections.Counter(b['cls'] for b in boxes)
        if any(cnt[c] > PILE[c] for c in cnt):
            continue
        area = collections.defaultdict(float)
        for b in boxes:
            x1, y1, x2, y2 = b['xyxy']
            area[b['cls']] = max(area[b['cls']], (x2 - x1) * (y2 - y1))
        for c in PRIORITY:  # each photo is counted under its weakest near class
            if area.get(c, 0) >= NEAR[c]:
                by_cls[c].append(iid)
                break
    chosen = {}
    for c, L in by_cls.items():
        random.shuffle(L)
        for iid in L[:CAP.get(c, 10 ** 9)]:
            chosen[iid] = c
    print('available', {c: len(L) for c, L in by_cls.items()}, '-> chosen', collections.Counter(chosen.values()))
    negs = collections.defaultdict(list)
    for iid, ns in look.items():
        if iid in per or iid in skip:
            continue
        for k in {LOOK[n] for n in ns}:
            negs[k].append(iid)
    neg = {}
    for k, L in negs.items():
        random.shuffle(L)
        for iid in L[:NEG_CAP]:
            neg.setdefault(iid, k)
    print('negatives available', {k: len(L) for k, L in negs.items()}, '-> chosen', collections.Counter(neg.values()))
    recs = []
    for iid in list(chosen) + list(neg):
        i = ims[iid]
        base = os.path.basename(i['file_name'])
        recs.append(dict(id=f'o365_{iid}', source='Objects365 v2 val (academic use only; annotations CC BY 4.0)', o365_id=iid,
                         group=f'o365_{iid}', patch=i['file_name'].split('/')[1] + '/' + i['file_name'].split('/')[2], member=base,
                         license=lic.get(i.get('license'), ('unknown', ''))[1], w=i['width'], h=i['height'],
                         boxes=per.get(iid, []), lookalikes=sorted(look.get(iid, [])),
                         reason=chosen.get(iid, ''), lookalike_for=neg.get(iid, '') if iid not in chosen else '',
                         known=['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'orange', 'lemon', 'peach'],
                         annotation_url='https://www.objects365.org (annotations CC BY 4.0, academic use only)'))
    wj(f'{W}/candidates/o365_sel.jsonl', recs)
    print('selected', len(recs), 'in', len({r['patch'] for r in recs}), 'patches')


def fetch():
    recs = rj(f'{W}/candidates/o365_sel.jsonl')
    out = f'{W}/images/o365'
    os.makedirs(out, exist_ok=True)
    by_patch = collections.defaultdict(dict)
    for r in recs:
        by_patch[r['patch']][r['member']] = r

    def one(patch):
        want = by_patch[patch]
        if all(os.path.exists(f'{out}/{m}') for m in want):
            return patch, len(want)
        for attempt in range(3):
            try:
                with requests.get(f'{URL}images/{patch}.tar.gz', stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with tarfile.open(fileobj=resp.raw, mode='r|gz') as tf:
                        for m in tf:  # names are matched by basename and written under our own name: no paths from the archive are used
                            b = os.path.basename(m.name)
                            if m.isfile() and b in want and not os.path.exists(f'{out}/{b}'):
                                data = tf.extractfile(m).read()
                                if data[:2] == b'\xff\xd8':
                                    open(f'{out}/{b}.part', 'wb').write(data)
                                    os.replace(f'{out}/{b}.part', f'{out}/{b}')
                break
            except (requests.RequestException, tarfile.TarError, EOFError, OSError) as e:
                print(patch, 'retry', attempt, type(e).__name__, flush=True)
        n = sum(os.path.exists(f'{out}/{m}') for m in want)
        print(patch, n, 'of', len(want), flush=True)
        return patch, n

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, sorted(by_patch)))
    got = []
    for r in recs:
        p = f"{out}/{r['member']}"
        if os.path.exists(p):
            r['file'] = f"images/o365/{r['member']}"
            r['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            got.append(r)
    wj(f'{W}/candidates/o365_raw.jsonl', got)
    print('fetched', len(got), 'of', len(recs))


if __name__ == '__main__':
    {'select': select, 'fetch': fetch}[sys.argv[1]]()
