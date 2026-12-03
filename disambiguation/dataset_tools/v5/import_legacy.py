"""Legacy Roboflow datasets -> one record per unique source photo. dataset_combined is a derived export and is skipped.
test/ splits are the reserved held-out set: they and every photo sharing their source stem are excluded."""
import os, re, glob, json, collections
from common import *
SETS = {'apple': ['apple'], 'book': ['book'], 'bottle': ['bottle', 'can'], 'can': ['can'], 'fork': ['utensil'],
        'keys': ['key', 'key', 'key'], 'pencil': ['pencil'], 'smartphone': ['smartphone'], 'spoon': ['utensil'], 'wallet': ['wallet']}
URL = {}
for s in SETS:
    t = open(f'{REPO}/dataset_{s}/README.dataset.txt', encoding='utf-8', errors='ignore').read()
    m = re.search(r'https://universe\.roboflow\.com/\S+', t); URL[s] = m.group(0) if m else ''
stem = lambda f: re.sub(r'(_(jpg|jpeg|png|webp))?\.rf\.[0-9a-f]+\.\w+$', '', os.path.basename(f), flags=re.I).lower()
reserved = set(); recs = {}; drop = collections.Counter()
for s in SETS:
    for f in glob.glob(f'{REPO}/dataset_{s}/test/images/*'): reserved.add(stem(f))
for s, names in SETS.items():
    for split in ['valid', 'train']:  # valid first: Roboflow applies augmentation only to train
        for f in sorted(glob.glob(f'{REPO}/dataset_{s}/{split}/images/*')):
            st = stem(f)
            if st in reserved: drop['linked_to_reserved_test'] += 1; continue
            if s == 'can' and split == 'train': drop['baked_in_augmentation(can train: rotation+blur+salt-pepper)'] += 1; continue
            key = st
            if key in recs: drop['duplicate_export_of_same_source'] += 1; continue
            f = f.replace(os.sep, '/'); lab = f.replace('/images/', '/labels/'); lab = os.path.splitext(lab)[0] + '.txt'
            bx = yolo_boxes(lab, names)
            if bx is None: drop['missing_label_file'] += 1; continue
            recs[key] = dict(id=f'legacy_{s}_{len(recs)}', source=f'Legacy Roboflow: {s}', page=URL[s], license='CC BY 4.0 (Roboflow Universe)',
                             group=f'legacy_{key}', file=os.path.relpath(f, W).replace(os.sep, '/'), legacy_split=split,
                             boxes=[dict(cls=c, xyxy=b, origin='legacy') for c, b in bx], known=sorted(set(names)))
R = list(recs.values())
wj(f'{W}/candidates/legacy.jsonl', R)
print(len(R), 'unique legacy photos;', dict(drop))
print(collections.Counter(r['source'] for r in R))
print('empty-label photos:', sum(1 for r in R if not r['boxes']))
