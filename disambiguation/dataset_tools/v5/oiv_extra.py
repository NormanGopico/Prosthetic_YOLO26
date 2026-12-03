"""Open Images V7 photos with a human-verified image-level tag for pencil / wallet / keychain / tin can / beverage can.
These have no boxes for our classes, so YOLOE (open-vocabulary) proposes boxes and every image is then reviewed
on a contact sheet; only images whose boxes were accepted by eye are exported (review_oiv.json).

  python oiv_extra.py fetch      download photos (CC BY 2.0 per Open Images; author/title kept)
  python oiv_extra.py propose    YOLOE boxes -> candidates/oiv_proposals.jsonl + sheets/oiv_<cls>_<n>.jpg
  python oiv_extra.py accept     apply review_oiv.json -> candidates/oiv_extra.jsonl
"""
import sys, os, csv, json, collections, requests
from concurrent.futures import ThreadPoolExecutor
from common import W, rj, wj, sheet

RAW = W + '/raw/oiv'
TAG = {'/m/063w2': 'pencil', '/m/02_vjy': 'wallet', '/m/03lnq3': 'key', '/m/02jnhm': 'can', '/m/021v_4': 'can', '/m/0gjbv4m': 'can'}
cmd = sys.argv[1]

if cmd == 'fetch':
    tags = collections.defaultdict(set)
    for row in csv.reader(open(RAW + '/imagelabels_sel.csv')):
        if row[3] in TAG:
            tags[row[1]].add(TAG[row[3]])
    hdr = next(csv.reader(open(RAW + '/meta_header.csv')))
    meta = {r[0]: dict(zip(hdr, r)) for r in csv.reader(open(RAW + '/meta_sel.csv', encoding='utf-8')) if r and r[0] in tags}
    os.makedirs(W + '/images/oiv', exist_ok=True)
    recs = []
    for iid, t in tags.items():
        m = meta.get(iid)
        if not m:
            continue
        recs.append(dict(id=f'oiv_{iid}', source='Open Images V7', oiv_id=iid, oiv_tags=sorted(t), subset=m['Subset'],
                         url=f"https://open-images-dataset.s3.amazonaws.com/{m['Subset']}/{iid}.jpg", page=m.get('OriginalLandingURL', ''),
                         author=m.get('Author', ''), title=m.get('Title', ''), license=m.get('License', ''), group=f'oiv_{iid}',
                         file=f'images/oiv/{iid}.jpg', annotation_origin='YOLOE proposal, accepted by visual review'))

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
    with ThreadPoolExecutor(16) as ex:
        got = [r for r in ex.map(get, recs) if r]
    wj(W + '/candidates/oiv_downloaded.jsonl', got)
    print(len(tags), 'tagged;', len(recs), 'with metadata;', len(got), 'downloaded', collections.Counter(t for r in got for t in r['oiv_tags']))

elif cmd == 'propose':
    from ultralytics import YOLOE
    recs = rj(W + '/candidates/oiv_downloaded.jsonl')
    m = YOLOE(W + '/weights/yoloe-26l-seg.pt')
    names = ['pencil', 'key', 'wallet', 'drink can', 'pen', 'marker', 'crayon', 'mobile phone', 'card', 'bottle', 'cup']
    ours = {'pencil': 'pencil', 'key': 'key', 'wallet': 'wallet', 'drink can': 'can'}
    m.set_classes(names)
    out = []
    for i in range(0, len(recs), 32):
        chunk = recs[i:i + 32]
        res = m.predict([os.path.join(W, r['file']) for r in chunk], imgsz=800, conf=0.15, device=0, verbose=False)
        for r, p in zip(chunk, res):
            r['proposals'] = [[names[int(c)], round(float(s), 3), [round(v, 4) for v in xy]]
                              for c, s, xy in zip(p.boxes.cls.tolist(), p.boxes.conf.tolist(), p.boxes.xyxyn.tolist())]
            r['boxes'] = [dict(cls=ours[n], xyxy=xy, origin='yoloe_proposal', conf=s)
                          for n, s, xy in r['proposals'] if n in ours and ours[n] in r['oiv_tags'] and s >= 0.3]
            out.append(r)
    wj(W + '/candidates/oiv_proposals.jsonl', out)
    for t in ['pencil', 'wallet', 'key', 'can']:
        L = [r for r in out if t in r['oiv_tags']]
        for k in range(0, len(L), 48):
            sheet(L[k:k + 48], f'{W}/sheets/oiv_{t}_{k // 48}.jpg', n=48, tile=300,
                  extra=lambda r: [dict(cls=n, conf=s, xyxy=xy) for n, s, xy in r['proposals'] if s >= 0.3 and n not in ('pencil', 'key', 'wallet', 'drink can')])
        print(t, len(L), 'images,', sum(1 for r in L if r['boxes']), 'with a proposal')

elif cmd == 'accept':
    rev = json.load(open(W + '/review_oiv.json'))
    out = []
    by = {r['id']: r for r in rj(W + '/candidates/oiv_proposals.jsonl')}
    for t, sheets in rev.items():
        L = [r for r in rj(W + '/candidates/oiv_proposals.jsonl') if t in r['oiv_tags']]
        for k, accepted in sheets.items():
            page = L[int(k) * 48:(int(k) + 1) * 48]
            for idx in accepted:
                r = dict(page[idx])
                r['boxes'] = [dict(cls=b['cls'], xyxy=b['xyxy'], origin='yoloe_proposal_reviewed') for b in r['boxes']]
                r['known'] = sorted({b['cls'] for b in r['boxes']})
                r['review'] = f'accepted on sheet oiv_{t}_{k} tile {idx}'
                out.append(r)
    uniq = {r['id']: r for r in out}
    wj(W + '/candidates/oiv_extra.jsonl', list(uniq.values()))
    print(len(uniq), 'accepted', collections.Counter(b['cls'] for r in uniq.values() for b in r['boxes']))
