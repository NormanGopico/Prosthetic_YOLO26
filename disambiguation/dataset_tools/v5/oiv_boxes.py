"""Stream the Open Images V7 human box files and keep only the rows for the classes we use
(targets, round-fruit kinds, hands, and lookalikes used as checks). Nothing else is stored.
  python oiv_boxes.py   -> <work>/raw/oiv/boxes_sel.csv"""
import os, urllib.request
from common import W

MIDS = {
    '/m/014j1m': 'Apple', '/m/0cyhj_': 'Orange', '/m/09k_b': 'Lemon', '/m/0hqkz': 'Grapefruit', '/m/0dj6p': 'Peach',
    '/m/0jwn_': 'Pomegranate', '/m/050k8': 'Mobile phone', '/m/0bh9flk': 'Tablet computer', '/m/07cx4': 'Telephone',
    '/m/02jnhm': 'Tin can', '/m/04dr76w': 'Bottle', '/m/0bt_c3': 'Book', '/m/0dt3t': 'Fork', '/m/0cmx8': 'Spoon',
    '/m/0k1tl': 'Pen', '/m/0k65p': 'Human hand', '/m/01599': 'Beer',
}
URLS = {
    'train': 'https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv',
    'validation': 'https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv',
    'test': 'https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv',
}
out = os.path.join(W, 'raw', 'oiv', 'boxes_sel.csv')
tmp = out + '.part'
n = 0
with open(tmp, 'w', encoding='utf-8') as f:
    for subset, url in URLS.items():
        with urllib.request.urlopen(url, timeout=120) as r:
            head = r.readline().decode().strip()
            if subset == 'train':
                f.write('Subset,' + head + '\n')
            for line in r:
                s = line.decode('utf-8', 'replace')
                if s.split(',', 3)[2] in MIDS:
                    f.write(subset + ',' + s); n += 1
        print(subset, 'done; rows kept so far', n, flush=True)
os.replace(tmp, out)
print('wrote', out, n)
