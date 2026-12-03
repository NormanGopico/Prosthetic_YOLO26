import json, sys, random, os, collections, requests, hashlib
from concurrent.futures import ThreadPoolExecutor
W = sys.argv[1]; random.seed(7)
R = [json.loads(l) for l in open(f'{W}/candidates/coco_lvis.jsonl')]
rules = {'key': (0.002, 10**9), 'wallet': (0.002, 10**9), 'pencil': (0.002, 10**9), 'can': (0.002, 10**9),
         'apple': (0.005, 1200), 'utensil': (0.01, 1500), 'bottle': (0.01, 1500), 'book': (0.01, 1500), 'smartphone': (0.01, 1500)}
chosen = {}
for cls in ['key', 'wallet', 'pencil', 'can', 'apple', 'smartphone', 'book', 'utensil', 'bottle']:
    mn, cap = rules[cls]
    pool = [r for r in R if r['max_area'].get(cls, 0) >= mn]
    random.shuffle(pool)
    already = sum(1 for r in chosen.values() if r['max_area'].get(cls, 0) >= mn)
    for r in pool:
        if already >= cap: break
        if r['id'] not in chosen: chosen[r['id']] = r; already += 1
print(len(chosen), 'images')
c = collections.Counter(k for r in chosen.values() for k in r['max_area']); print(dict(c))
os.makedirs(f'{W}/images/coco', exist_ok=True)
def fetch(r):
    p = f"{W}/images/coco/{r['id']}.jpg"
    if not os.path.exists(p):
        for _ in range(4):
            try:
                b = requests.get(r['url'], timeout=60).content
                if b[:2] == b'\xff\xd8': open(p, 'wb').write(b); break
            except requests.RequestException: pass
    if os.path.exists(p):
        r['file'] = f"images/coco/{r['id']}.jpg"; r['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest(); return r
with ThreadPoolExecutor(24) as ex: got = [x for x in ex.map(fetch, chosen.values()) if x]
with open(f'{W}/candidates/coco_selected.jsonl', 'w') as f:
    for r in got: f.write(json.dumps(r) + '\n')
print('downloaded', len(got))
