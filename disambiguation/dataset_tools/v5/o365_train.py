"""Objects365 v2 train patches for the scarcest thesis classes (pencil, key, wallet). Same licence and rules as
o365_val.py (academic use only; photos stay in the Git-ignored work area). The train annotation file is several GB, so
it is read as a stream and only the boxes of thesis classes, lookalikes and tablets are kept.
  python o365_train.py index                 raw/o365/zhiyuan_objv2_train.tar.gz -> raw/o365/train_index.jsonl
  python o365_train.py select <n_patches>    -> candidates/o365t_sel.jsonl (photos with a near pen/pencil, key or wallet
                                                 in the n patches richest in them)
  python o365_train.py fetch                 streams those patch archives -> images/o365t/, candidates/o365t_raw.jsonl
  python o365_train.py select <n> <tag>      a later batch: the n richest patches not already in o365t_sel.jsonl
                                                 -> candidates/o365t_sel<tag>.jsonl
  python o365_train.py fetch <tag>           -> candidates/o365t_raw<tag>.jsonl (same image folder)
  python o365_train.py merge <tag>           adds o365t_raw<tag>.jsonl to o365t_raw.jsonl (by id), so every step sees
                                                 one pool; the cached audits then only process the new photos
  python o365_train.py missing <tag>         selected photos of earlier batches that a broken download left out
                                                 -> candidates/o365t_sel<tag>.jsonl (then fetch <tag>, merge <tag>)
Then: o365_pencil.py score/resolve o365t (pool name o365t)."""
import os, sys, json, collections, tarfile, io, random, hashlib, glob, time
from concurrent.futures import ThreadPoolExecutor
import requests
from common import W, rj, wj
from o365_val import MAP, SKIP, LOOK, NEAR, PILE

random.seed(29)
URL = 'https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/train/'
IDX = f'{W}/raw/o365/train_index.jsonl'
WANT = ('penpencil', 'key', 'wallet')


def stream_items(fh, chunk=1 << 24):
    """Yield (top-level key, element) for every element of the top-level arrays of a large JSON object, and
    (key, value) for top-level non-array values, without loading the whole file."""
    dec = json.JSONDecoder()
    buf, pos, eof = '', 0, False

    def more():
        nonlocal buf, pos, eof
        s = fh.read(chunk)
        if not s:
            eof = True
        buf = buf[pos:] + s
        pos = 0

    def skip(chars):
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos] in chars:
                pos += 1
            if pos < len(buf) or eof:
                return
            more()

    def value():
        nonlocal pos
        while True:
            try:
                v, end = dec.raw_decode(buf, pos)
                if end == len(buf) and not eof:  # a number could continue in the next chunk
                    raise json.JSONDecodeError('edge', buf, end)
                pos = end
                return v
            except json.JSONDecodeError:
                if eof:
                    raise
                more()

    more()
    skip(' \t\r\n{')
    while True:
        skip(' \t\r\n,')
        if pos >= len(buf) or buf[pos] == '}':
            return
        key = value()
        skip(' \t\r\n:')
        if buf[pos] == '[':
            pos += 1
            while True:
                skip(' \t\r\n,')
                if buf[pos] == ']':
                    pos += 1
                    break
                yield key, value()
        else:
            yield key, value()


def index():
    names = set(MAP) | SKIP | set(LOOK)
    # category ids are the same in train and val; read them from the val file first so that only the needed
    # annotations are kept while streaming (the train file holds about 30 million boxes)
    cats = {}
    with open(f'{W}/raw/o365/zhiyuan_objv2_val.json', encoding='utf-8') as fv:
        for key, v in stream_items(fv):
            if key == 'categories':
                cats[v['id']] = v['name']
    keep_c = {i for i, nm in cats.items() if nm in names}
    ims, anns = {}, []
    with tarfile.open(f'{W}/raw/o365/zhiyuan_objv2_train.tar.gz', 'r:gz') as tf:
        m = next(x for x in tf if x.isfile() and x.name.endswith('.json'))
        fh = io.TextIOWrapper(tf.extractfile(m), encoding='utf-8')
        n = 0
        for key, v in stream_items(fh):
            n += 1
            if n % 2000000 == 0:
                print(n, key, flush=True)
            if key == 'images':
                ims[v['id']] = (v['file_name'], v['width'], v['height'], v.get('license'))
            elif key == 'annotations':
                if v['category_id'] in keep_c:
                    anns.append((v['image_id'], v['category_id'], v['bbox'], v.get('iscrowd', 0)))
    per = collections.defaultdict(list)
    for iid, c, bb, cr in anns:
        if c in keep_c:
            per[iid].append((cats[c], bb, cr))
    with open(IDX, 'w') as f:
        for iid, L in per.items():
            fn, w, h, lic = ims[iid]
            f.write(json.dumps(dict(id=iid, file_name=fn, w=w, h=h, license=lic, anns=L)) + '\n')
    print('images', len(ims), 'kept annotations', len(anns), 'indexed images', len(per))


def select(n_patches, tag=''):
    rows = rj(IDX)
    good = []
    for r in rows:
        if any(n in SKIP or (n in MAP and cr) for n, _, cr in r['anns']):
            continue
        boxes = []
        for n, (x, y, w, h), cr in r['anns']:
            if n in MAP:
                boxes.append(dict(cls=MAP[n], xyxy=[round(max(0, x / r['w']), 5), round(max(0, y / r['h']), 5),
                                                     round(min(1, (x + w) / r['w']), 5), round(min(1, (y + h) / r['h']), 5)]))
        cnt = collections.Counter(b['cls'] for b in boxes)
        if any(cnt[c] > PILE[c] for c in cnt):
            continue
        near = [c for c in WANT if any(b['cls'] == c and (b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]) >= NEAR[c]
                                       for b in boxes)]
        if near:
            good.append((r, boxes, near[0]))
    per_patch = collections.Counter('/'.join(r['file_name'].split('/')[1:3]) for r, _, _ in good)
    if tag:  # a later batch skips the patches of the first one
        for r in rj(f'{W}/candidates/o365t_sel.jsonl'):
            per_patch.pop(r['patch'], None)
    patches = [p for p, _ in per_patch.most_common(n_patches)]
    print('photos with a near pen/pencil, key or wallet', len(good), collections.Counter(c for _, _, c in good))
    print('richest patches', per_patch.most_common(n_patches + 3))
    recs = []
    for r, boxes, c in good:
        patch = '/'.join(r['file_name'].split('/')[1:3])
        if patch not in patches:
            continue
        recs.append(dict(id=f"o365t_{r['id']}", source='Objects365 v2 train (academic use only; annotations CC BY 4.0)',
                         o365_id=r['id'], group=f"o365t_{r['id']}", patch=patch, member=os.path.basename(r['file_name']),
                         license_id=r['license'], w=r['w'], h=r['h'], boxes=boxes,
                         lookalikes=sorted({n for n, _, _ in r['anns'] if n in LOOK}), reason=c, lookalike_for='',
                         known=['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'orange', 'lemon', 'peach'],
                         annotation_url='https://www.objects365.org (annotations CC BY 4.0, academic use only)'))
    wj(f'{W}/candidates/o365t_sel{tag}.jsonl', recs)
    print('selected', len(recs), collections.Counter(r['reason'] for r in recs), 'from', patches)


def fetch(tag=''):
    recs = rj(f'{W}/candidates/o365t_sel{tag}.jsonl')
    out = f'{W}/images/o365t'
    os.makedirs(out, exist_ok=True)
    by_patch = collections.defaultdict(dict)
    for r in recs:
        by_patch[r['patch']][r['member']] = r

    def one(patch):
        want = by_patch[patch]
        for attempt in range(10):
            if all(os.path.exists(f'{out}/{m}') for m in want):
                break
            if attempt:  # a network drop breaks every stream at once; wait it out instead of spending all attempts
                time.sleep(min(600, 60 * attempt))
            try:
                with requests.get(f"{URL}{patch.split('/')[-1]}.tar.gz", stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with tarfile.open(fileobj=resp.raw, mode='r|gz') as tf:
                        for m in tf:  # matched by basename, written under our own name: no archive paths are used
                            b = os.path.basename(m.name)
                            if m.isfile() and b in want and not os.path.exists(f'{out}/{b}'):
                                data = tf.extractfile(m).read()
                                if data[:2] == b'\xff\xd8':
                                    open(f'{out}/{b}.part', 'wb').write(data)
                                    os.replace(f'{out}/{b}.part', f'{out}/{b}')
            except Exception as e:  # the stream is read through resp.raw, so urllib3 timeouts/broken reads arrive unwrapped
                print(patch, 'retry', attempt, type(e).__name__, flush=True)
        n = sum(os.path.exists(f'{out}/{m}') for m in want)
        print(patch, n, 'of', len(want), flush=True)

    with ThreadPoolExecutor(int(os.environ.get('O365_THREADS', 6))) as ex:  # the server limits each stream, not the line
        list(ex.map(one, sorted(by_patch)))
    got = []
    for r in recs:
        p = f"{out}/{r['member']}"
        if os.path.exists(p):
            r['file'] = f"images/o365t/{r['member']}"
            r['sha256'] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            got.append(r)
    wj(f'{W}/candidates/o365t_raw{tag}.jsonl', got)
    print('fetched', len(got), 'of', len(recs))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'index':
        index()
    elif cmd == 'select':
        select(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else '')
    elif cmd == 'merge':
        base = rj(f'{W}/candidates/o365t_raw.jsonl')
        have = {r['id'] for r in base}
        add = [r for r in rj(f'{W}/candidates/o365t_raw{sys.argv[2]}.jsonl') if r['id'] not in have]
        wj(f'{W}/candidates/o365t_raw.jsonl.tmp', base + add)  # replaced in one step: chains may be reading it
        os.replace(f'{W}/candidates/o365t_raw.jsonl.tmp', f'{W}/candidates/o365t_raw.jsonl')
        print('merged', len(add), 'new photos; pool now', len(base) + len(add))
    elif cmd == 'missing':
        tag = sys.argv[2]
        recs, seen = [], set()
        for p in sorted(glob.glob(f'{W}/candidates/o365t_sel*.jsonl')):
            if os.path.basename(p) == f'o365t_sel{tag}.jsonl':
                continue
            for r in rj(p):
                if r['id'] not in seen and not os.path.exists(f"{W}/images/o365t/{r['member']}"):
                    seen.add(r['id'])
                    recs.append(r)
        wj(f'{W}/candidates/o365t_sel{tag}.jsonl', recs)
        print('missing', len(recs), 'photos in', len({r['patch'] for r in recs}), 'patches')
    else:
        fetch(sys.argv[2] if len(sys.argv) > 2 else '')
