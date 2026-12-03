"""Thesis-context subset of a build's val split, for scoring models closer to the head/palm-camera test: photos whose
largest object covers at least 2% of the image and that CLIP sees as a tabletop or in-hand scene (scene_audit.jsonl:
table + hand >= 0.5), plus the reviewed v4 photos. Hardlinks only; the build itself is not changed.
  python context_val.py <build_name>   -> <build>/val_context/images, labels
Score with: compare_models.py <build>/val_context --models ... --merge-fruit"""
import os, sys, collections, ast
from common import W, rj

B = os.path.abspath(os.path.join(W, '..', 'build', sys.argv[1]))
CLASSES = ast.literal_eval(next(l for l in open(B + '/data.yaml') if l.startswith('names:')).split(':', 1)[1].strip())
SC = {r['file']: r for r in rj(W + '/scene_audit.jsonl')}
out = B + '/val_context'
assert not os.path.exists(out), f'{out} exists'
os.makedirs(out + '/images'); os.makedirs(out + '/labels')
n, cls = 0, collections.Counter()
for s in rj(B + '/sources.jsonl'):
    if s.get('split') != 'val':
        continue
    img = os.path.join(B, s['image'])
    stem = os.path.splitext(os.path.basename(img))[0]
    lab = os.path.join(B, 'val', 'labels', stem + '.txt')
    rows = [l.split() for l in open(lab) if l.strip()] if os.path.exists(lab) else []
    if not rows or max(float(v[3]) * float(v[4]) for v in rows) < 0.02:
        continue
    sc = SC.get(s['file'], {})
    if not (s['id'].startswith('v4_') or sc.get('table', 0) + sc.get('hand', 0) >= 0.5):
        continue
    os.link(img, os.path.join(out, 'images', os.path.basename(img)))
    os.link(lab, os.path.join(out, 'labels', stem + '.txt'))
    n += 1
    cls.update({CLASSES[int(v[0])] for v in rows})
print('context val images', n, dict(cls))
