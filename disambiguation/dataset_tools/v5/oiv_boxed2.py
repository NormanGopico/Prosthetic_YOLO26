"""Open Images V7 photos with human-drawn boxes (CC BY 2.0 photos, CC BY 4.0 boxes) for the classes Open Images
covers: smartphone (Mobile phone), can (Tin can), bottle, book, utensil (Spoon/Fork) and the round-fruit kinds
(apple, orange, lemon, peach). Keys, wallets and pencils have no Open Images boxes.

Selection rules (each is a quality rule, not a sampling trick):
  * no group-of boxes and no depictions (drawings, posters, toys printed on packaging) for the kept classes
  * no unlabelled lookalikes we cannot sort out: Telephone/Tablet boxes without a phone box, Beer, Grapefruit,
    Pomegranate (round fruit we do not train) -> image skipped
  * at least one target box covering >= 1% of the image (near-range view, as on a tabletop)
  * per-class caps; photos where a hand holds or touches the object come first
  * rotated originals skipped (their boxes refer to the rotated view)

  python oiv_boxed2.py select   -> raw/oiv/boxed_pick2.json
  python oiv_boxed2.py meta     -> raw/oiv/boxed_meta2.csv (licence, author, landing page, rotation)
  python oiv_boxed2.py fetch    -> images/oivb/*.jpg + candidates/oiv_boxed2.jsonl

v7 second pick (oiv_boxed2.py): more of the weaker classes (book, spoon/fork, bottle, can), skipping every photo
already in boxed_pick.json; same rules, hand-held photos first."""
import sys, os, csv, json, random, collections, urllib.request, requests
from concurrent.futures import ThreadPoolExecutor
from common import W, wj

RAW = W + '/raw/oiv'
OURS = {'/m/014j1m': 'apple', '/m/0cyhj_': 'orange', '/m/09k_b': 'lemon', '/m/0dj6p': 'peach', '/m/050k8': 'smartphone',
        '/m/02jnhm': 'can', '/m/04dr76w': 'bottle', '/m/0bt_c3': 'book', '/m/0dt3t': 'utensil', '/m/0cmx8': 'utensil'}
SKIP = {'/m/0bh9flk', '/m/07cx4', '/m/01599', '/m/0hqkz', '/m/0jwn_'}
HAND = '/m/0k65p'
CAPS = {'utensil': 1600, 'book': 1600, 'bottle': 900, 'can': 600}
PREV = set(json.load(open(W + '/raw/oiv/boxed_pick.json')))
cmd = sys.argv[1]

if cmd == 'select':
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(RAW + '/boxes_sel.csv', encoding='utf-8')):
        rows[(r['Subset'], r['ImageID'])].append(r)
    keep, why = {}, collections.Counter()
    for (sub, iid), L in rows.items():
        ours = [r for r in L if r['LabelName'] in OURS]
        if not ours or iid in PREV:
            continue
        if any(r['LabelName'] in SKIP for r in L):
            if not (any(r['LabelName'] == '/m/07cx4' for r in L) and any(r['LabelName'] == '/m/050k8' for r in L)
                    and not any(r['LabelName'] in SKIP - {'/m/07cx4'} for r in L)):
                why['unlabelled_lookalike'] += 1; continue
        if any(r['IsGroupOf'] == '1' or r['IsDepiction'] == '1' for r in ours):
            why['group_or_depiction'] += 1; continue
        bx = [dict(cls=OURS[r['LabelName']], xyxy=[float(r['XMin']), float(r['YMin']), float(r['XMax']), float(r['YMax'])],
                   origin='oiv_human_box', occluded=r['IsOccluded'] == '1', truncated=r['IsTruncated'] == '1') for r in ours]
        area = {}
        for b in bx:
            a = (b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1])
            area[b['cls']] = max(area.get(b['cls'], 0), a)
        if max(area.values()) < 0.01:
            why['only_small_targets'] += 1; continue
        hands = [[float(r['XMin']), float(r['YMin']), float(r['XMax']), float(r['YMax'])] for r in L if r['LabelName'] == HAND]
        held = any(min(b['xyxy'][2], h[2]) > max(b['xyxy'][0], h[0]) and min(b['xyxy'][3], h[3]) > max(b['xyxy'][1], h[1])
                   for b in bx for h in hands)
        keep[iid] = dict(subset=sub, boxes=bx, area=area, held=held, known=sorted({b['cls'] for b in bx}))
    random.seed(5)
    ids = list(keep); random.shuffle(ids)
    ids.sort(key=lambda i: not keep[i]['held'])  # hand-held first (stable sort keeps the shuffle within groups)
    pick, n = {}, collections.Counter()
    for cls in sorted(CAPS, key=lambda c: CAPS[c]):
        for i in ids:
            if n[cls] >= CAPS[cls]:
                break
            if keep[i]['area'].get(cls, 0) >= 0.01 and i not in pick:
                pick[i] = keep[i]
                for c in keep[i]['area']:
                    n[c] += 1
    json.dump(pick, open(RAW + '/boxed_pick2.json', 'w'))
    print('eligible', len(keep), 'skipped', dict(why))
    print('picked', len(pick), dict(n), 'hand-held', sum(v['held'] for v in pick.values()))

elif cmd == 'meta':
    pick = json.load(open(RAW + '/boxed_pick2.json'))
    urls = ['https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv',
            'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv',
            'https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv']
    n = 0
    with open(RAW + '/boxed_meta2.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        for u in urls:
            with urllib.request.urlopen(u, timeout=120) as r:
                lines = (l.decode('utf-8', 'replace') for l in r)
                rd = csv.reader(lines)
                hdr = next(rd)
                if n == 0:
                    w.writerow(hdr)
                for row in rd:
                    if row and row[0] in pick:
                        w.writerow(row); n += 1
            print(u.rsplit('/', 1)[1], n, flush=True)

elif cmd == 'fetch':
    pick = json.load(open(RAW + '/boxed_pick2.json'))
    rd = csv.DictReader(open(RAW + '/boxed_meta2.csv', encoding='utf-8'))
    meta = {r['ImageID']: r for r in rd}
    os.makedirs(W + '/images/oivb', exist_ok=True)
    recs, why = [], collections.Counter()
    for iid, p in pick.items():
        m = meta.get(iid)
        if not m:
            why['no_metadata'] += 1; continue
        rot = (m.get('Rotation') or '').strip()
        if rot not in ('', '0', '0.0', 'nan'):
            why['rotated_original'] += 1; continue
        recs.append(dict(id=f'oivb_{iid}', source='Open Images V7 (boxes)', oiv_id=iid, subset=p['subset'],
                         url=f"https://open-images-dataset.s3.amazonaws.com/{p['subset']}/{iid}.jpg",
                         page=m.get('OriginalLandingURL', ''), author=m.get('Author', ''), title=m.get('Title', ''),
                         license=m.get('License', ''), group=f'oiv_{iid}', links=[], file=f'images/oivb/{iid}.jpg',
                         boxes=p['boxes'], known=p['known'], held=p['held']))

    def get(r):
        p = os.path.join(W, r['file'])
        if not os.path.exists(p):
            for _ in range(3):
                try:
                    b = requests.get(r['url'], timeout=60).content
                    if b[:2] == b'\xff\xd8':
                        open(p, 'wb').write(b); break
                except requests.RequestException:
                    pass
        return r if os.path.exists(p) else None
    with ThreadPoolExecutor(24) as ex:
        got = [r for r in ex.map(get, recs) if r]
    wj(W + '/candidates/oiv_boxed2.jsonl', got)
    print('skipped', dict(why), '; downloaded', len(got), 'of', len(recs),
          collections.Counter(c for r in got for c in {b['cls'] for b in r['boxes']}))
