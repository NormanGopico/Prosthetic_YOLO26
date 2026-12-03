"""Repeat-factor sampling list for a build (Gupta et al., LVIS 2019): each training image is listed
max over its classes of max(1, sqrt(t / f_c)) times (t = 0.15, f_c = share of train images with class c).
Rare classes (pencil, can, wallet, key) are seen more often per epoch; no image is altered or synthesised.
  python rfs.py <build_name> [--context F]   -> <build>/train_rfs.txt and <build>/data_rfs.yaml
--context F (v7) also multiplies the factor by F for photos that look like the thesis setting: a near object (largest box
>= 2% of the image) in a tabletop or in-hand scene (scene_audit.jsonl: table + hand >= 0.5), or a reviewed v4 photo."""
import os, sys, math, collections, random, json, argparse
from common import W, rj
import ast

ap = argparse.ArgumentParser()
ap.add_argument('build')
ap.add_argument('--context', type=float, default=1.0)
a = ap.parse_args()
B = os.path.abspath(os.path.join(W, '..', 'build', a.build))
CLASSES = ast.literal_eval(next(l for l in open(B + '/data.yaml') if l.startswith('names:')).split(':', 1)[1].strip())
labs, near = {}, {}
for f in os.listdir(B + '/train/labels'):
    rows = [l.split() for l in open(B + '/train/labels/' + f) if l.strip()]
    stem = os.path.splitext(f)[0]
    labs[stem] = {CLASSES[int(v[0])] for v in rows}
    near[stem] = max([float(v[3]) * float(v[4]) for v in rows if len(v) == 5], default=0) >= 0.02
n = len(labs)
freq = collections.Counter(c for s in labs.values() for c in s)
rf = {c: max(1.0, math.sqrt(0.15 / (freq[c] / n))) for c in freq}
ctx = set()
if a.context != 1.0:
    SC = {r['file']: r for r in rj(W + '/scene_audit.jsonl')}
    for s in rj(B + '/sources.jsonl'):
        if s.get('split') != 'train':
            continue
        stem = os.path.splitext(os.path.basename(s['image']))[0]
        sc = SC.get(s['file'], {})
        if stem in near and near[stem] and (s['id'].startswith('v4_') or sc.get('table', 0) + sc.get('hand', 0) >= 0.5):
            ctx.add(stem)
random.seed(0)
imgs = {os.path.splitext(x)[0]: x for x in os.listdir(B + '/train/images')}
lines = []
for stem, cs in sorted(labs.items()):
    r = max([rf[c] for c in cs] or [1.0]) * (a.context if stem in ctx else 1.0)
    lines += [stem] * (int(r) + (1 if random.random() < r - int(r) else 0))
with open(B + '/train_rfs.txt', 'w') as fh:
    for s in lines:
        fh.write(f'./train/images/{imgs[s]}\n')
open(B + '/data_rfs.yaml', 'w').write(open(B + '/data.yaml').read().replace('train: train/images', 'train: train_rfs.txt'))
eff = collections.Counter(c for s in lines for c in labs[s])
print('repeat factors', {c: round(v, 2) for c, v in sorted(rf.items())})
if ctx:
    print('thesis-context photos', len(ctx), 'of', n, 'weighted x', a.context, collections.Counter(c for s in ctx for c in labs[s]))
print('train images', n, '-> sampled entries', len(lines))
print('share before -> after', {c: f"{freq[c] / n:.3f}->{eff[c] / len(lines):.3f}" for c in CLASSES if c in freq})
