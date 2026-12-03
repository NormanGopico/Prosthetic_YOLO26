import zipfile, re, collections, sys
from common import W
z = zipfile.ZipFile(W + '/../curation_v2/expansion/orbit_extra_annotations.zip')
names = collections.Counter()
for n in z.namelist():
    if not n.endswith('.json'):
        continue
    sp, f = n.split('/', 1)
    p = f.split('--')
    names[(p[1], sp)] += 1
pat = re.compile(r'key|wallet|purse|card|phone|mobile|iphone|bottle|can\b|-can|coke|pepsi|sprite|apple|pencil|book|spoon|fork|cutlery')
for (o, sp), c in sorted(names.items()):
    if pat.search(o):
        print(f'{sp:10s} {c:3d} {o}')
