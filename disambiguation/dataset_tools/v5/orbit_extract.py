"""Extract a few annotated frames per ORBIT video (CC BY 4.0) for our classes, reading only the needed bytes of the remote zips.
Only the filmed target object is boxed in ORBIT, so `known` lists just that class; other classes are checked later by the teacher pass.
Group = ORBIT participant id, so one person's videos never span train and val."""
import zipfile, json, os, struct, zlib, sys, re, collections
from concurrent.futures import ThreadPoolExecutor
import requests
from common import W, wj, rj
from httpzip import HTTPFile

OBJ = {
    'key': {'door-keys', 'front-door-keys', 'house-keys', 'key', 'keychain', 'keys', 'my-keys', 'radar-key', 'set-of-keys'},
    'wallet': {'black-small-wallet', 'i-d-wallet', 'my-wallet', 'wallet', 'wallet-for-bus-pass-cards-and-money', 'walletv', 'coin-purse'},
    'smartphone': {'apple-mobile-phone', 'cell-phone', 'i-phone-11-pro', 'iphone', 'iphone-6', 'iphone-in-case', 'mobile-phone', 'phone', 'work-phone'},
    'bottle': {'bottle', 'bottle-of-alcoholic-drink', 'green-water-bottle', 'jd-whisky-bottle', 'lotion-bottle', 'my-water-bottle', 'pill-bottle', 'pop-bottle', 'vagabond-ale-bottle', 'water-bottle'},
    'can': {'mountain-dew-can'},
}
PER_VIDEO = {'key': 16, 'wallet': 16, 'smartphone': 4, 'bottle': 6, 'can': 16}
URL = {'validation': 'https://ndownloader.figshare.com/files/27188237', 'train': 'https://ndownloader.figshare.com/files/27189155',
       'test': 'https://ndownloader.figshare.com/files/27346766'}
OUT = os.path.join(W, 'images', 'orbit')
os.makedirs(OUT, exist_ok=True)

ann = zipfile.ZipFile(W + '/../curation_v2/expansion/orbit_extra_annotations.zip')
want = collections.defaultdict(list)  # split -> [(frame_name, cls, box, user, video, vtype, obj)]
vids = collections.Counter()
for n in ann.namelist():
    if not n.endswith('.json'):
        continue
    sp, f = n.split('/', 1)
    user, obj, vtype, vid = f[:-5].split('--', 3)
    cls = next((c for c, s in OBJ.items() if obj in s), None)
    if not cls:
        continue
    d = json.loads(ann.read(n))
    frames = sorted(k for k, v in d.items() if v.get('object_bounding_box') and not v.get('object_not_present_issue'))
    if len(frames) < 10:
        continue
    k = PER_VIDEO[cls]
    lo, hi = int(len(frames) * 0.08), int(len(frames) * 0.92)
    pick = [frames[lo + int((hi - lo - 1) * i / max(1, k - 1))] for i in range(k)] if k > 1 else [frames[len(frames) // 2]]
    for fr in dict.fromkeys(pick):
        b = d[fr]['object_bounding_box']
        want[sp].append((fr, cls, (b['x'], b['y'], b['w'], b['h']), user, vid, vtype, obj))
    vids[cls] += 1
print('videos per class', dict(vids), {s: len(v) for s, v in want.items()})

done = {r['orbit_frame'] for r in rj(W + '/candidates/orbit.jsonl')}
recs = rj(W + '/candidates/orbit.jsonl')
S = requests.Session()


def fetch(url, zi):
    a = zi.header_offset
    b = a + 30 + len(zi.filename.encode()) + 256 + zi.compress_size
    for _ in range(5):
        try:
            r = S.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=60)
            if r.status_code == 206:
                raw = r.content
                n, m = struct.unpack('<HH', raw[26:30])
                data = raw[30 + n + m: 30 + n + m + zi.compress_size]
                return data if zi.compress_type == 0 else zlib.decompress(data, -15)
        except requests.RequestException:
            pass
    return None


for sp in ['validation', 'test', 'train']:
    todo = [w for w in want[sp] if w[0] not in done]
    if not todo:
        continue
    print(sp, 'reading zip directory...', flush=True)
    z = zipfile.ZipFile(HTTPFile(URL[sp], block=8 << 20))
    idx = {os.path.basename(i.filename): i for i in z.infolist() if i.filename.endswith('.jpg')}
    print(sp, len(idx), 'frames in archive; extracting', len(todo), flush=True)

    def job(w):
        fr, cls, (x, y, bw, bh), user, vid, vtype, obj = w
        zi = idx.get(fr)
        if zi is None:
            return None
        data = fetch(URL[sp], zi)
        if not data or data[:2] != b'\xff\xd8':
            return None
        fn = f'orbit_{vid[:12]}_{fr[-9:-4]}.jpg'
        open(os.path.join(OUT, fn), 'wb').write(data)
        import cv2, numpy as np
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        H, Wd = im.shape[:2]
        xyxy = [max(0, x / Wd), max(0, y / H), min(1, (x + bw) / Wd), min(1, (y + bh) / H)]
        return dict(id=f'orbit_{vid[:12]}_{fr[-9:-4]}', source='ORBIT', orbit_frame=fr, file=f'images/orbit/{fn}',
                    license='https://creativecommons.org/licenses/by/4.0/', page='https://doi.org/10.25383/city.14294597',
                    author='Massiceti et al.; ORBIT contributors', group=f'orbit_{user}', orbit_user=user, orbit_video=vid,
                    orbit_type=vtype, orbit_object=obj, upstream_split=sp, w=Wd, h=H,
                    boxes=[dict(cls=cls, xyxy=xyxy, origin='orbit_frame_box')], known=[cls])

    with ThreadPoolExecutor(16) as ex:
        for i, r in enumerate(ex.map(job, todo)):
            if r:
                recs.append(r)
            if i % 500 == 0:
                print(sp, i, flush=True)
                wj(W + '/candidates/orbit.jsonl', recs)
    wj(W + '/candidates/orbit.jsonl', recs)
print('total', len(recs), collections.Counter(r['boxes'][0]['cls'] for r in recs))
