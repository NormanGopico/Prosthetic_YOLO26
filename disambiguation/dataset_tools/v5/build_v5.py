"""Build a versioned YOLO dataset from the v5 candidate pool.

  python build_v5.py <name> [--teachers coco,fold] [--val-share 0.12]

Filters (each rejection is written to quarantine.jsonl with its reason):
  * unreadable / min side < 240 px / pure black
  * baked-in augmentation: salt-and-pepper noise, rotation fill (legacy Roboflow exports)
  * blur (very low Laplacian variance) for video frames and phone snapshots
  * targets only as tiny specks, or distant conveyor-style scenes
  * teacher disagreement: a confident detection of one of our classes with no matching label
    (missing box in an exhaustively labelled source, or a class the source never labelled)
  * near-identical images: one kept per 256-bit dHash cluster (<= 12 bits)
Splits: union of source groups, cross-source links and near-duplicates (<= 45 bits); a component
containing any v4 val image is val, any v4 train image is train; the rest are assigned to val
by a class-stratified greedy draw. Anything within 45 bits of a reserved legacy test image is dropped.
"""
import argparse, os, json, random, collections, glob, shutil, re
import numpy as np
from common import W, REPO, CLASSES, CI, rj, wj, imread, dhash64

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--teachers', default='coco')
ap.add_argument('--val-share', type=float, default=0.12)
ap.add_argument('--fold-conf', type=float, default=0.55)
ap.add_argument('--extra-quarantine', default='')
ap.add_argument('--previous', default='', help='earlier build whose train/val assignments are kept, so val stays comparable')
a = ap.parse_args()
random.seed(11)
OUT = os.path.abspath(os.path.join(W, '..', 'build', a.name))
assert not os.path.exists(OUT), f'{OUT} exists; builds are never overwritten'

CANDS = ['v4', 'legacy', 'coco_selected', 'vizwiz', 'orbit', 'oiv_extra', 'commons_extra']
recs = []
for c in CANDS:
    for r in rj(f'{W}/candidates/{c}.jsonl'):
        r['_pool'] = c
        recs.append(r)
if a.previous:
    prev = {s['id']: s['split'] for s in rj(os.path.join(W, '..', 'build', a.previous, 'sources.jsonl'))}
    for r in recs:
        if r['id'] in prev:
            r['fixed_split'] = prev[r['id']]
    print('pinned to', a.previous, ':', sum(1 for r in recs if r['id'] in prev))
M = {m['file']: m for m in rj(W + '/metrics.jsonl')}
TEACH = {}
for t in a.teachers.split(','):
    for p in rj(f'{W}/preds_{t}.jsonl'):
        TEACH.setdefault(p['file'], {})[t] = p['preds']
manual = {}
for p in filter(None, a.extra_quarantine.split(',')):
    for r in rj(p):
        manual[r['id']] = r['reason']
COCO2US = {'bottle': 'bottle', 'book': 'book', 'cell phone': 'smartphone', 'fork': 'utensil', 'spoon': 'utensil', 'apple': 'apple'}


def iou(a_, b_):
    ix = max(0, min(a_[2], b_[2]) - max(a_[0], b_[0])); iy = max(0, min(a_[3], b_[3]) - max(a_[1], b_[1]))
    inter = ix * iy
    u = (a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - inter
    return inter / u if u > 0 else 0


def inside(p, g):  # share of the predicted box covered by the label box
    ix = max(0, min(p[2], g[2]) - max(p[0], g[0])); iy = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    ar = (p[2] - p[0]) * (p[3] - p[1])
    return ix * iy / ar if ar > 0 else 0


def merge_keys(boxes, gap=0.01):
    """One box per bunch of keys: key boxes that touch or overlap (within 1% of the image) are merged,
    matching ORBIT's whole-keyring boxes and the single object the hand grasps. Separate keys stay separate."""
    ks = [list(b['xyxy']) for b in boxes if b['cls'] == 'key']
    merged = True
    while merged:
        merged = False
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                p, q = ks[i], ks[j]
                if p[0] - gap <= q[2] and q[0] - gap <= p[2] and p[1] - gap <= q[3] and q[1] - gap <= p[3]:
                    ks[i] = [min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])]
                    ks.pop(j); merged = True
                    break
            if merged:
                break
    return [b for b in boxes if b['cls'] != 'key'] + [dict(cls='key', xyxy=k, origin='key_bunch_merged') for k in ks]


quar, keep = [], []
n_key_merged = 0
def reject(r, why):
    quar.append(dict(id=r['id'], file=r['file'], source=r['source'], reason=why))

for r in recs:
    m = M.get(r['file'])
    if r['id'] in manual:
        reject(r, manual[r['id']]); continue
    if not m or not m.get('ok'):
        reject(r, 'unreadable'); continue
    nk = sum(b['cls'] == 'key' for b in r['boxes'])
    r['boxes'] = merge_keys([b for b in r['boxes'] if b['cls'] in CI])
    n_key_merged += nk > sum(b['cls'] == 'key' for b in r['boxes'])
    if r['_pool'] == 'v4':  # already reviewed by hand: kept (only the key-bunch convention is applied)
        r['boxes'] = [b for b in r['boxes'] if b['cls'] in CI]
        r['_hash'] = int(m['dhash'], 16)
        keep.append(r); continue
    if min(m['w'], m['h']) < 240:
        reject(r, 'low_resolution'); continue
    if m['mean'] < 12 or m['mean'] > 248:
        reject(r, 'blank_or_overexposed'); continue
    pool = r['_pool']
    if pool == 'legacy':
        if m['rotfill']:
            reject(r, 'baked_in_rotation_augmentation'); continue
        if m['noise'] > 0.0025:
            from quality_noise import speckle_cover
            if speckle_cover(os.path.join(W, r['file'])) > 0.7:
                reject(r, 'baked_in_salt_pepper_noise'); continue
    if (pool == 'orbit' and m['sharp'] < 50) or (pool == 'vizwiz' and m['sharp'] < 25):
        reject(r, 'motion_blur_or_out_of_focus'); continue
    if pool == 'orbit' and m['mean'] < 40:
        reject(r, 'underexposed_frame'); continue
    boxes = [b for b in r['boxes'] if b['cls'] in CI]
    areas = [(b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]) for b in boxes]
    if pool == 'orbit' and boxes:
        x1, y1, x2, y2 = boxes[0]['xyxy']
        edges = sum([x1 < 0.01, y1 < 0.01, x2 > 0.99, y2 > 0.99])
        if areas[0] > 0.55 or edges >= 2:
            reject(r, 'extreme_closeup_or_cut_off_target'); continue
        bw, bh = (x2 - x1) * m['w'], (y2 - y1) * m['h']
        if boxes[0]['cls'] == 'key' and max(bw / max(bh, 1), bh / max(bw, 1)) > 2.5:
            reject(r, 'orbit_key_box_includes_lanyard_or_strap'); continue
    if boxes and max(areas) < 0.0006:
        reject(r, 'targets_only_tiny_specks'); continue
    if pool == 'legacy' and len(boxes) >= 4 and float(np.median(areas)) < 0.004:
        reject(r, 'distant_cluttered_scene(conveyor/shelf)'); continue
    if not boxes and pool != 'v4':
        reject(r, 'no_target_box_unverified_background'); continue
    # teacher disagreement
    known = set(r.get('known', []))
    if pool == 'coco_selected':  # COCO boxes are exhaustive for its categories; LVIS only where it says so
        known = {'bottle', 'book', 'smartphone', 'utensil', 'apple'} | {c for c, s in r['lvis_status'].items() if s in ('complete', 'absent')}
    exhaustive_src = pool in ('coco_selected', 'vizwiz', 'v4')
    bad = None
    for t, preds in TEACH.get(r['file'], {}).items():
        for name, conf, xy in preds:
            cls = COCO2US.get(name) if t == 'coco' else (name if name in CI else None)
            if not cls:
                continue
            if t == 'coco':
                thr = (0.7 if exhaustive_src else 0.5) if cls in known else 0.5
            else:
                if cls != 'can' or (xy[2] - xy[0]) * (xy[3] - xy[1]) > 0.5:  # weak earlier models: only their can detections proved reliable
                    continue
                thr = (0.75 if cls in known else a.fold_conf)
            if conf < thr:
                continue
            if any(b['cls'] == cls and (iou(b['xyxy'], xy) >= 0.3 or inside(xy, b['xyxy']) >= 0.7 or inside(b['xyxy'], xy) >= 0.7) for b in boxes):
                continue
            # the teacher naming an already-labelled object differently (wallet/can called "cell phone") is not a missing label
            if any(iou(b['xyxy'], xy) >= 0.45 or inside(xy, b['xyxy']) >= 0.75 for b in boxes):
                continue
            bad = f"{'missing_box' if cls in known else 'unlabelled_class'}:{cls}({t} {conf:.2f})"
            break
        if bad:
            break
    if bad:
        reject(r, bad); continue
    r['boxes'] = boxes
    r['_hash'] = int(m['dhash'], 16)
    keep.append(r)

# ---- near-duplicates -------------------------------------------------------
def bits(hs):
    arr = np.array([[(h >> (64 * k)) & ((1 << 64) - 1) for k in range(4)] for h in hs], dtype=np.uint64)
    return arr
def hamming_pairs(H, thr, Q=None):
    """pairs (i,j) with Hamming <= thr; within H if Q is None else between Q (rows) and H."""
    out = []
    Q_ = H if Q is None else Q
    for s in range(0, len(Q_), 512):
        x = Q_[s:s + 512, None, :] ^ H[None, :, :]
        d = np.zeros(x.shape[:2], np.int32)
        for k in range(4):
            v = x[..., k]
            d += np.vectorize(int.bit_count, otypes=[np.int32])(v) if False else _popcount(v)
        ii, jj = np.nonzero(d <= thr)
        for i, j in zip(ii + s, jj):
            if Q is not None or i < j:
                out.append((int(i), int(j), int(d[i - s, j])))
    return out
def _popcount(v):
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((v * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)

H = bits([r['_hash'] for r in keep])
# reserved legacy test photos: drop anything close to them
tests = []
for f in glob.glob(f'{REPO}/dataset_*/test/images/*'):
    if 'dataset_combined' in f:
        continue
    im = imread(f)
    if im is not None:
        s = 512 / max(im.shape[:2]); im = __import__('cv2').resize(im, None, fx=min(1, s), fy=min(1, s), interpolation=3)
        tests.append(dhash64(im))
near_test = {i for _, i, _ in hamming_pairs(H, 45, bits(tests))} if tests else set()
pairs = hamming_pairs(H, 45)

parent = list(range(len(keep)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(x, y):
    x, y = find(x), find(y)
    if x != y:
        parent[x] = y
link_owner = {}
for i, r in enumerate(keep):
    for l in [r['group']] + r.get('links', []):
        if l in link_owner:
            union(i, link_owner[l])
        else:
            link_owner[l] = i
for i, j, d in pairs:
    union(i, j)

# within-component exact/near-identical thinning (<= 12 bits): keep the richer image
drop_dup = set()
prio = {'v4': 0, 'coco_selected': 1, 'vizwiz': 1, 'orbit': 2, 'oiv_extra': 1, 'commons_extra': 1, 'legacy': 3}
for i, j, d in sorted(pairs, key=lambda p: p[2]):
    if d > 12 or i in drop_dup or j in drop_dup:
        continue
    ri, rj_ = keep[i], keep[j]
    if 'fixed_split' in ri and 'fixed_split' in rj_:
        continue
    loser = j if (prio[ri['_pool']], -len(ri['boxes'])) <= (prio[rj_['_pool']], -len(rj_['boxes'])) else i
    if 'fixed_split' in keep[loser]:
        loser = i if loser == j else j
    drop_dup.add(loser)
final = []
for i, r in enumerate(keep):
    if i in drop_dup:
        reject(r, 'near_identical_duplicate'); continue
    if i in near_test and 'fixed_split' not in r:
        reject(r, 'near_duplicate_of_reserved_test'); continue
    r['_comp'] = find(i)
    final.append(r)

# ---- split ------------------------------------------------------------------
comps = collections.defaultdict(list)
for r in final:
    comps[r['_comp']].append(r)
split = {}
idx_of = {id(r): i for i, r in enumerate(final)}
Hf = bits([r['_hash'] for r in final])
conflict_drop = set()
for c, L in list(comps.items()):
    fs = {r.get('fixed_split') for r in L} - {None}
    if fs == {'train', 'val'}:
        # v4's own train/val chained together through other photos: keep v4 as it was, and give every other
        # member the split of the v4 photo it is closest to; drop it if it is close to both
        vals = [r for r in L if r.get('fixed_split') == 'val']
        trains = [r for r in L if r.get('fixed_split') == 'train']
        hv, ht = bits([r['_hash'] for r in vals]), bits([r['_hash'] for r in trains])
        newc = {'train': [], 'val': []}
        for r in L:
            if 'fixed_split' in r:
                newc[r['fixed_split']].append(r); continue
            h = bits([r['_hash']])
            dv = _popcount(h[:, None, :] ^ hv[None]).sum(-1).min()
            dt = _popcount(h[:, None, :] ^ ht[None]).sum(-1).min()
            if dv <= 45 and dt <= 45:
                conflict_drop.add(id(r)); reject(r, 'near_duplicate_of_both_v4_splits'); continue
            newc['val' if dv < dt else 'train'].append(r)
        del comps[c]
        for s in ('train', 'val'):
            key = f'{c}_{s}'
            comps[key] = newc[s]; split[key] = s
        continue
    if fs:
        split[c] = fs.pop()
final = [r for r in final if id(r) not in conflict_drop]
tot = collections.Counter(b for r in final for b in {x['cls'] for x in r['boxes']})
val_n = collections.Counter(b for c, s in split.items() if s == 'val' for r in comps[c] for b in {x['cls'] for x in r['boxes']})
free = [c for c in comps if c not in split]
random.shuffle(free)
rare_first = sorted(tot, key=lambda k: tot[k])
for c in sorted(free, key=lambda c: min([rare_first.index(b['cls']) for r in comps[c] for b in r['boxes']] or [99])):
    L = comps[c]
    cl = {b['cls'] for r in L for b in r['boxes']}
    size = len(L)
    need = any(val_n[k] < a.val_share * tot[k] for k in cl)
    too_big = size > 40  # e.g. one ORBIT participant with many videos: keep big components in train
    if need and not too_big and all(val_n[k] + size <= a.val_share * tot[k] * 1.5 + 5 for k in cl):
        split[c] = 'val'
        for r in L:
            for k in {b['cls'] for b in r['boxes']}:
                val_n[k] += 1
    else:
        split[c] = 'train'
comp_of = {}
for c, L in comps.items():
    for r in L:
        comp_of[id(r)] = c

# ---- cross-split audit: no train image within 45 bits of a val image -----------------
tr = [r for r in final if split[comp_of[id(r)]] == 'train']
va = [r for r in final if split[comp_of[id(r)]] == 'val']
leak_pairs = hamming_pairs(bits([r['_hash'] for r in tr]), 45, bits([r['_hash'] for r in va])) if va else []
drop_leak, fixed_pairs = set(), 0
for vi, ti, d in leak_pairs:
    t, v = tr[ti], va[vi]
    if 'fixed_split' not in t:
        drop_leak.add(id(t))
    elif 'fixed_split' not in v:
        drop_leak.add(id(v))
    else:
        fixed_pairs += 1
for r in final:
    if id(r) in drop_leak:
        reject(r, 'near_duplicate_across_splits')
final = [r for r in final if id(r) not in drop_leak]
print('cross-split pairs <=45 bits:', len(leak_pairs), '-> removed', len(drop_leak), '; remaining v4-internal pairs:', fixed_pairs)

# ---- export -------------------------------------------------------------------
os.makedirs(OUT)
for s in ('train', 'val'):
    os.makedirs(f'{OUT}/{s}/images'); os.makedirs(f'{OUT}/{s}/labels')
src_out, stat = [], collections.defaultdict(lambda: collections.Counter())
for r in final:
    s = split[comp_of[id(r)]]
    ext = os.path.splitext(r['file'])[1].lower() or '.jpg'
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', r['id'])[:120] + ext
    src = os.path.join(W, r['file'])
    dst = f'{OUT}/{s}/images/{name}'
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    with open(f'{OUT}/{s}/labels/{os.path.splitext(name)[0]}.txt', 'w') as f:
        for b in r['boxes']:
            x1, y1, x2, y2 = [min(1, max(0, v)) for v in b['xyxy']]
            f.write(f"{CI[b['cls']]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    stat[s]['images'] += 1
    for k in {b['cls'] for b in r['boxes']}:
        stat[s][f'img:{k}'] += 1
    for b in r['boxes']:
        stat[s][f'box:{b["cls"]}'] += 1
    stat[s][f'src:{r["source"].split(" (")[0].split(":")[0]}'] += 1
    o = {k: v for k, v in r.items() if not k.startswith('_')}
    o.update(split=s, image=f'{s}/images/{name}', component=str(comp_of[id(r)]))
    src_out.append(o)
with open(f'{OUT}/data.yaml', 'w') as f:
    f.write(f'path: "{OUT.replace(os.sep, "/")}"\ntrain: train/images\nval: val/images\nnc: {len(CLASSES)}\nnames: {CLASSES}\n')
wj(f'{OUT}/sources.jsonl', src_out)
wj(f'{OUT}/quarantine.jsonl', quar)
qc = collections.Counter(q['reason'].split(':')[0] if ':' in q['reason'] else q['reason'] for q in quar)
qd = collections.Counter(q['reason'].split('(')[0] for q in quar)
json.dump(dict(splits={s: dict(c) for s, c in stat.items()}, quarantine=dict(qd), candidates=len(recs)), open(f'{OUT}/statistics.json', 'w'), indent=1)
print('candidates', len(recs), 'kept', len(final), 'quarantined', len(quar), '; images with key boxes merged into bunches:', n_key_merged)
print('quarantine:', qd.most_common())
for s in ('train', 'val'):
    print(s, stat[s]['images'], {k: (stat[s][f'img:{k}'], stat[s][f'box:{k}']) for k in CLASSES[:9]})
print('sources:', {s: {k[4:]: v for k, v in stat[s].items() if k.startswith('src:')} for s in stat})
