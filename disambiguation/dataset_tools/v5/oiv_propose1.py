"""Single-prompt YOLOE proposals per Open Images tag (pencil, wallet, key); sheets for visual review."""
import os
from ultralytics import YOLOE
from common import W, rj, wj, sheet
recs = rj(W + '/candidates/oiv_downloaded.jsonl')
m = YOLOE(W + '/weights/yoloe-26l-seg.pt')
out = []
for tag, prompt in [('pencil', 'pencil'), ('wallet', 'wallet'), ('key', 'key')]:
    m.set_classes([prompt])
    L = [r for r in recs if tag in r['oiv_tags']]
    for i in range(0, len(L), 32):
        res = m.predict([os.path.join(W, r['file']) for r in L[i:i + 32]], imgsz=960, conf=0.2, device=0, verbose=False)
        for r, p in zip(L[i:i + 32], res):
            r = dict(r)
            r['boxes'] = [dict(cls=tag, xyxy=[round(v, 4) for v in xy], origin='yoloe_proposal', conf=round(float(s), 3))
                          for s, xy in zip(p.boxes.conf.tolist(), p.boxes.xyxyn.tolist())]
            r['proposal_tag'] = tag
            out.append(r)
    S = [r for r in out if r['proposal_tag'] == tag]
    for k in range(0, len(S), 48):
        sheet(S[k:k + 48], f'{W}/sheets/oiv1_{tag}_{k // 48}.jpg', n=48, tile=300)
    print(tag, len(S), sum(1 for r in S if r['boxes']))
wj(W + '/candidates/oiv_proposals1.jsonl', out)
