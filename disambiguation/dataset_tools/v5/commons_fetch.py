"""Collect photos from Wikimedia Commons categories with their license and author (only free licenses kept).
  python commons_fetch.py <tag> <depth> "Category:Pencils" [...]
Writes candidates/commons_<tag>_raw.jsonl and images/commons/<tag>/"""
import sys, os, json, time, re, html, requests
from common import W, wj

tag, depth, cats = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
API = 'https://commons.wikimedia.org/w/api.php'
S = requests.Session()
S.headers['User-Agent'] = 'thesis-dataset-curation/1.0 (academic research script)'
FREE = re.compile(r'^(cc0|cc[- ]by(-sa)?[- ]?\d|public domain|pd)', re.I)


def q(**p):
    p.update(format='json', action='query')
    for _ in range(5):
        try:
            return S.get(API, params=p, timeout=60).json()
        except (requests.RequestException, ValueError):
            time.sleep(3)
    return {}


files, seen_cats = set(), set()
frontier = [(c, 0) for c in cats]
while frontier:
    c, d = frontier.pop()
    if c in seen_cats:
        continue
    seen_cats.add(c)
    cont = {}
    while True:
        r = q(list='categorymembers', cmtitle=c, cmlimit=500, cmtype='file|subcat', **cont)
        for m in r.get('query', {}).get('categorymembers', []):
            if m['ns'] == 14 and d < depth:
                frontier.append((m['title'], d + 1))
            elif m['ns'] == 6 and re.search(r'\.(jpe?g)$', m['title'], re.I):
                files.add(m['title'])
        if 'continue' not in r:
            break
        cont = {'cmcontinue': r['continue']['cmcontinue']}
print(len(seen_cats), 'categories,', len(files), 'jpeg files', flush=True)

os.makedirs(f'{W}/images/commons/{tag}', exist_ok=True)
recs, files = [], sorted(files)
for i in range(0, len(files), 40):
    r = q(prop='imageinfo', titles='|'.join(files[i:i + 40]), iiprop='url|extmetadata|size|mime', iiurlwidth=1280)
    for p in r.get('query', {}).get('pages', {}).values():
        ii = (p.get('imageinfo') or [{}])[0]
        md = ii.get('extmetadata', {})
        lic = md.get('LicenseShortName', {}).get('value', '')
        if not FREE.search(lic) or min(ii.get('width', 0), ii.get('height', 0)) < 480:
            continue
        author = re.sub('<[^>]+>', '', html.unescape(md.get('Artist', {}).get('value', ''))).strip()[:120]
        pid = p['pageid']
        f = f'images/commons/{tag}/{pid}.jpg'
        if not os.path.exists(os.path.join(W, f)):
            try:
                b = S.get(ii['thumburl'], timeout=60).content
            except requests.RequestException:
                continue
            if b[:2] != b'\xff\xd8':
                continue
            open(os.path.join(W, f), 'wb').write(b)
        recs.append(dict(id=f'commons_{pid}', source='Wikimedia Commons', file=f, page=ii.get('descriptionurl', ''),
                         license=lic, license_url=md.get('LicenseUrl', {}).get('value', ''), author=author,
                         title=p['title'], group=f'commons_{pid}', commons_tag=tag))
    print(i, len(recs), flush=True)
    time.sleep(0.5)
wj(f'{W}/candidates/commons_{tag}_raw.jsonl', recs)
print('kept', len(recs))
