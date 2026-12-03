"""The 409 reviewed v4_1 photos keep their split (v4 val stays in val) and count as fully labelled."""
import os, json, re
from common import W, CLASSES, wj, rj, yolo_boxes

B = os.path.abspath(os.path.join(W, '..', 'build', 'v4_1_field_cases'))
src = {r['image'].split('/')[-1] if '/' in r.get('image', '') else r.get('image', ''): r for r in rj(B + '/sources.jsonl')}
recs = []
for split in ['train', 'val']:
    for f in sorted(os.listdir(f'{B}/{split}/images')):
        lab = f'{B}/{split}/labels/{os.path.splitext(f)[0]}.txt'
        bx = yolo_boxes(lab, CLASSES)
        s = src.get(f, {})
        cg = s.get('contributor_group') or ['', '']
        sid = s.get('id', f)
        links = []
        if s.get('source') == 'ORBIT':
            links.append('orbit_' + cg[1].upper())
        elif sid.startswith('lvis_'):
            links.append('coco_' + sid[5:])
        elif sid.startswith('dataset_'):
            stem = re.sub(r'(_(jpg|jpeg|png|webp))?\.rf\.[0-9a-f]+\.\w+$', '', os.path.basename(sid), flags=re.I).lower()
            links.append('legacy_' + stem)
        elif sid.startswith(('vizwiz_', 'oiv_', 'commons_')):
            links.append(sid)
        recs.append(dict(id=f'v4_{os.path.splitext(f)[0]}', source=f"v4_1 reviewed ({s.get('source', '?')})", file=os.path.relpath(f'{B}/{split}/images/{f}', W).replace(os.sep, '/'),
                         license=s.get('license', ''), page=s.get('page', ''), author=s.get('author', ''),
                         group='v4_' + sid, links=links, fixed_split=split,
                         boxes=[dict(cls=c, xyxy=b, origin='v4_reviewed') for c, b in (bx or [])], known=CLASSES[:9]))
wj(W + '/candidates/v4.jsonl', recs)
print(len(recs), sum(1 for r in recs if r['fixed_split'] == 'val'), 'val;', sum(1 for r in recs if r['source'].endswith('(?)')), 'without source match')
