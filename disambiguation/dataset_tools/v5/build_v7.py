"""Build a versioned YOLO dataset (v7: thesis-context filters and all-class label checks on top of v6) from the candidate pool.

  python build_v7.py <name> --teachers coco,old,v4,v50,v61 --fold-conf 0.8 --previous v6_2_fruits [--fruits apple,orange,lemon,lime,peach]

v7 additions (audit_v7.py; thresholds set by eye from contact sheets, see PROJECT_NOTES.md):
  * scene check on the whole photo: bookshelves, store/bar/fridge shelves, drawings/ads/menus/collages and crowds are
    outside the tabletop setting and are where labels were least complete -> removed
  * stricter per-box checks (clip_audit2): book boxes that show papers, frames, DVDs, laptops...; bottle boxes that show
    glasses, cups, cartons, spray cans...; can boxes that show spray cans, jars...; pencil boxes that show pens, markers...
  * the v6_1 model as a teacher for every class: an unlabelled detection that CLIP confirms is a missing label
  * piles (more than 12 pencils or spoons/forks) are removed; they are not the single object the hand grasps
  * an older phone (flip/keypad, p_old >= 0.75) no longer removes the photo: its box is dropped and the phone stays
    as an unlabelled lookalike; a Flickr-era phone too small to check (< 40 px) is masked out (filled grey)
  * ORBIT: frames are kept down to sharpness 30 and close-ups up to 80% of the frame (the palm camera's view on approach)
  * verified lookalike negatives (coco_neg, o365): pens/markers, knives, chopsticks, remotes, mugs, handbags, ... from
    exhaustively labelled photos with none of the thesis objects, in tabletop/close-up scenes only; capped per
    lookalike kind so each kind is represented
  * Objects365 v2 val and train patches (pools o365, o365t; academic use only): exhaustive boxes for every thesis class; its pen/pencil class is
    split by CLIP (o365_pencil.py), unsure small boxes are masked out; from the train patches only photos with a pencil are
    used (their key/wallet photos are mostly people, street and event scenes far from the tabletop view)

Classes: the 10 v5 classes keep their indices (apple stays 8, bath_pouf 9); each extra round-fruit kind named in
--fruits is appended after them (orange, lemon, lime, peach). The thesis object "round fruit" is the union of
the fruit classes, merged when the grip is chosen. --fruits apple builds an apple-only set: the other kinds'
boxes are removed and up to --fruit-negatives of their photos are kept as reviewed negatives (not apple).

Content checks (CLIP on each box crop, see audit_clip.py / audit_phone.py / audit_fruit.py):
  * smartphone: from Flickr-era sources (COCO, Open Images, Objects365) and VizWiz a phone must be judged a modern
    smartphone (p_modern >= 0.75, crop >= 40 px); elsewhere a phone judged an older phone (p_old >= 0.75) is removed;
    in every source a phone box that looks like a tablet/e-reader, wallet case, remote, console... is removed
  * pencil/key/wallet/can/book/bottle: a box whose crop looks like a known lookalike is removed (thresholds below)
  * round fruit: clear cut pieces (slices, wedges, halves, segments; p_cut >= 0.9) are removed
Any failing box removes the whole photo (a photo is never kept with an unlabelled or wrong object).

Filters (each rejection is written to quarantine.jsonl with its reason):
  * unreadable / min side < 240 px / pure black
  * baked-in augmentation: salt-and-pepper noise, rotation fill (legacy Roboflow exports)
  * blur (very low Laplacian variance) for video frames and phone snapshots
  * targets only as tiny specks, or distant conveyor-style scenes
  * teacher disagreement: a confident detection of one of our classes with no matching label
    (missing box in an exhaustively labelled source, or a class the source never labelled)
  * missing round fruit (teacher tag v61, the v6_1 model): an unlabelled fruit detection (conf >= 0.5) that CLIP
    calls a whole fruit (p_whole >= 0.4, audit_fruit_teacher.py); in v4 photos any such detection with conf >= 0.4
  * near-identical images: one kept per 256-bit dHash cluster (<= 12 bits)
Splits: union of source groups, cross-source links and near-duplicates (<= 45 bits); a component
containing any v4 val image is val, any v4 train image is train; the rest are assigned to val
by a class-stratified greedy draw. Anything within 45 bits of a reserved legacy test image is dropped.
"""
import argparse, os, json, random, collections, glob, shutil, re
import numpy as np
from common import W, REPO, rj, wj, imread, dhash64

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--teachers', default='coco')
ap.add_argument('--val-share', type=float, default=0.12)
ap.add_argument('--fold-conf', type=float, default=0.55)
ap.add_argument('--extra-quarantine', default='')
ap.add_argument('--previous', default='', help='earlier build whose train/val assignments are kept, so val stays comparable')
ap.add_argument('--fruits', default='apple,orange,lemon,lime,peach', help='round-fruit kinds to train (apple is always kept)')
ap.add_argument('--fruit-negatives', type=int, default=400, help='apple-only builds: photos of removed fruit kinds kept as negatives')
ap.add_argument('--extra-pools', default='', help='more candidate pools (comma-separated names in candidates/)')
ap.add_argument('--negatives', type=int, default=1500, help='cap on verified lookalike negatives (coco_neg, o365, old-phone-only photos), split evenly per lookalike kind')
a = ap.parse_args()
random.seed(11)
OUT = os.path.abspath(os.path.join(W, '..', 'build', a.name))
assert not os.path.exists(OUT), f'{OUT} exists; builds are never overwritten'

BASE = ['key', 'wallet', 'bottle', 'can', 'book', 'smartphone', 'utensil', 'pencil', 'apple', 'bath_pouf']
ALL_FRUITS = ['apple', 'orange', 'lemon', 'lime', 'peach']
KEPT_FRUITS = [f for f in ALL_FRUITS if f == 'apple' or f in a.fruits.split(',')]
DROPPED_FRUITS = set(ALL_FRUITS) - set(KEPT_FRUITS)
CLASSES = BASE + [f for f in KEPT_FRUITS if f != 'apple']
CI = {c: i for i, c in enumerate(CLASSES)}
FRUITSET = set(ALL_FRUITS)
MULTI_FRUIT = len(KEPT_FRUITS) > 1
# CLIP content thresholds (set by eye from contact sheets, see PROJECT_NOTES.md)
CLIP_MIN = {'pencil': 0.15, 'key': 0.08, 'wallet': 0.08, 'can': 0.10, 'book': 0.02, 'bottle': 0.02}
FLICKR_ERA = {'coco_selected', 'coco_fruit', 'oiv_boxed', 'coco_more', 'coco_neg', 'oiv_boxed2', 'o365', 'o365t'}
# VizWiz phone boxes below p_modern 0.6 are mostly iPads, BlackBerrys, keypad sliders and a mobile hotspot: same rule
PHONE_VERIFY = FLICKR_ERA | {'vizwiz'}
PHONE_MODERN_MIN, PHONE_OLD_MAX = 0.75, 0.75
# clip_audit2 'tablet computer' share of a smartphone box: from 0.5 ~85% tablets/e-readers (mostly Open Images and VizWiz),
# 0.35-0.5 about half; tablets are not taught as smartphones (o365_val.py skips them), so a phone box from 0.35 is removed
PHONE_TABLET_MAX = 0.35
# v7 sheets: fruit boxes with p_cut 0.9-0.97 are ~80% slices, wedges and halves (0.97 in v6 let them through); CLIP's
# 'not fruit' calls were mostly real apples, so that rule stays off
FRUIT_CUT_MAX, FRUIT_OTHER_MAX = 0.9, 2.0
# second, per-kind whole-vs-cut check (audit_fruit2.py: "whole lime" vs "lime wedge/slice/half..."), which catches the
# garnish wedges and halves the generic check rates whole. Among boxes the first check keeps, these bands are mostly cut:
# lime from 0.7 (~55%, above 0.85 nearly all), lemon from 0.8 (~55%, above 0.9 ~95%), peach from 0.9, apple and orange
# from 0.95 (70-80%); below them whole fruit dominates
FRUIT2_CUT_MAX = {'apple': 0.95, 'orange': 0.95, 'peach': 0.9, 'lemon': 0.8, 'lime': 0.7}
# v4_1 reviewed backgrounds that show oranges or other round fruit: negatives for apple-only, unlabelled otherwise
V4_FRUIT_BACKGROUNDS = {'v4_120c772648a9143eba76', 'v4_13a8f251e0d628b82b41', 'v4_191d621acdd1b3ed6d90', 'v4_27248a597a39b245bd0e',
                        'v4_3d92975da305470edbc0', 'v4_3f178a3210bd80739680', 'v4_411dd67c2fff86a48f76', 'v4_5ab5eab2be96d303c016',
                        'v4_80a25d46e8a7f0db689c', 'v4_893999360f1c2a259d56', 'v4_c33ffb501d5db382399e', 'v4_e26df142927242142faf',
                        'v4_32a27c532503823a6c48', 'v4_5df1ee36107d3d3d3923', 'v4_88fab5360d0a627a4d9b', 'v4_9a8d65103d8456639fb6',
                        'v4_e089f3912ad89d9efe41'}
# ---- v7 thresholds (contact sheets) ----
# scene group: (min score, near-object exemption). A photo in such a scene is kept when its largest target box covers at
# least the exemption share of the image (an open book or a bottle in a hand in front of a shelf is still a near object);
# None = never kept (drawings, collages). Set from sc2 sheets: below these scores 'screenshot' is mostly phones held with a
# lit screen, 'drawing' mostly real photos, 'factory' mostly bottles on floors/tables and 'market' mostly kitchen fruit bowls
SCENE_RULES = {'drawing': (0.7, None), 'collage': (0.5, None), 'screenshot': (0.9, 0.02), 'factory': (0.8, 0.1),
               'print': (0.6, 0.15), 'shelf_books': (0.6, 0.05), 'shelf_store': (0.6, 0.05), 'market': (0.8, 0.05),
               'crowd': (0.5, 0.05)}
# book: folders, envelopes, DVD cases, papers from 0.6; bottle: jars, spice jars, glasses, spray cans, cartons from 0.65 (half
# of the 0.6-0.75 band on both old and new pools); key: lanyards, fobs, blank blurred frames from 0.75; wallet/can: real but
# poorly seen objects below 0.75/0.8; pencil: CLIP calls many real pencils pens, so only >= 0.9 (markers, ballpoints) is removed
# smartphone: from 0.75 half wallet-style folio cases, wallets, remotes, cameras, consoles; 0.6-0.75 a quarter keypad
# phones and folio cases (the losses are a few percent of a well-supplied class)
BOX2_BAD_MAX = {'book': 0.6, 'bottle': 0.65, 'can': 0.8, 'pencil': 0.9, 'key': 0.75, 'wallet': 0.75, 'smartphone': 0.6}
# Objects365 "Canned" is canned food including jars: from p_bad 0.45 its boxes are mostly jars, 0.3-0.45 mostly tins and
# drink cans. An unconfirmed can box (p_bad >= 0.4 or too small to judge) is masked when under 1% of the image, else the
# photo is dropped
O365_POOLS = {'o365', 'o365t'}
O365_CAN_BAD_MAX, O365_MASK_MAX = 0.4, 0.01
# Objects365 fruit is mostly food scenes: its boxes with p_cut 0.7-0.9 are about half cut pieces (0.5-0.7 mostly whole), so
# from 0.75, or too small to judge, a fruit box is masked when under 1% of the image, else the photo is dropped
O365_FRUIT_CUT_MAX = 0.75
# its "Lemon" class is mostly lemon/lime wedges garnishing food and drinks (build spot-check): no Objects365 lemon box is
# trusted; whole lemons come from Open Images and COCO/LVIS
O365_UNSURE_FRUIT = {'lemon'}
# Objects365 "Wallet/Purse" (val and train sheets): under 0.15 about 95% wallets, 0.15-0.3 about 60-75%, 0.3-0.45 about 40%
# (the rest clutch bags, makeup bags, pouches, pencil cases), 0.45-0.6 about 25%, from 0.6 mostly handbags.
# Its "Book" also covers loose papers, forms, folders, menus, passports and sheet music: 0.3-0.45 is about half of those,
# below 0.3 mostly books, notebooks and notepads
O365_BOX2_MAX = {'wallet': 0.3, 'book': 0.3, 'key': 0.6}  # key: 0.6-0.75 was blur, printed keys, scissors
# bottle boxes that are salt/pepper shakers, pepper mills, spice jars (audit_shaker.py): from p_shaker 0.9 almost all, 0.7-0.9
# about half (the rest bottle necks seen from above, sports bottles); Objects365 0.5-0.7 also ~60% jars, vases, kettles,
# shakers. A flagged box under 1% of the image is masked, else the photo is dropped
SHAKER_MAX, O365_SHAKER_MAX = 0.8, 0.5
V61_CONF = {'key': 0.5, 'wallet': 0.5, 'bottle': 0.5, 'can': 0.5, 'book': 0.5, 'smartphone': 0.5, 'utensil': 0.5, 'pencil': 0.4}
# crop sheets: unlabelled bottles/cans/books from 0.5 are mostly real (or close lookalikes, so the photo is unsafe anyway);
# spoon/fork 0.5-0.7 is mostly knives, which are kept as hard negatives, so utensil needs 0.7
V61_GOOD_MIN = {'key': 0.5, 'wallet': 0.5, 'bottle': 0.5, 'can': 0.5, 'book': 0.5, 'smartphone': 0.6, 'utensil': 0.7, 'pencil': 0.5}
# key: a photo with more than 10 key boxes is a pile of fobs (merged into one image-wide 'bunch'), not a keyring
PILE_MAX = {'pencil': 12, 'utensil': 12, 'book': 12, 'key': 10}
# a negative (no thesis object) is only useful when it looks like the test setting: a tabletop or close-up scene
# (scene table + hand); street scenes with handbags or classrooms with whiteboard markers are left out
NEG_CONTEXT_MIN = 0.35
O365T_PENCIL_CONTEXT_MIN, O365T_PENCIL_NEAR = 0.3, 0.10  # scene table+hand; pencil long side / image long side
ORBIT_SHARP_MIN, ORBIT_CLOSEUP_MAX = 30, 0.8

CANDS = ['v4', 'legacy', 'coco_selected', 'vizwiz', 'orbit', 'oiv_extra', 'commons_extra', 'coco_fruit', 'oiv_boxed',
         'coco_more', 'coco_neg', 'oiv_boxed2', 'o365', 'o365t'] + [c for c in a.extra_pools.split(',') if c]
COCO_POOLS = {'coco_selected', 'coco_fruit', 'coco_more', 'coco_neg'}
NEG_POOLS = {'coco_neg', 'o365', 'o365t'}
recs = []
for c in CANDS:
    if not os.path.exists(f'{W}/candidates/{c}.jsonl'):
        print('pool missing, skipped:', c); continue
    for r in rj(f'{W}/candidates/{c}.jsonl'):
        r['_pool'] = c
        if c in ('oiv_boxed', 'oiv_boxed2', 'oiv_extra') and r.get('author'):  # one photographer's session stays in one split
            r['links'] = list(r.get('links', [])) + ['oiv_author:' + r['author'].strip().lower()]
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
COCO2US = {'bottle': 'bottle', 'book': 'book', 'cell phone': 'smartphone', 'fork': 'utensil', 'spoon': 'utensil', 'apple': 'apple',
           'orange': 'orange'}
FRUIT_COCO = {r['coco_id']: r for r in rj(W + '/candidates/fruit_coco.jsonl')}
CLIPA = {(r['file'], b['i']): b for r in rj(W + '/clip_audit.jsonl') for b in r['boxes']}
PHONEA = {(r['file'], r['i']): r for r in rj(W + '/phone_audit.jsonl')}
def fkey(f, xy):
    return f + '|' + ','.join(f'{v:.4f}' for v in xy)
FRUITA = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/fruit_audit.jsonl')}
FRUITA2 = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/fruit_audit2.jsonl')}  # audit_fruit2.py
# v6_1 model as a round-fruit teacher (teacher tag 'v61'), each detection checked by CLIP (audit_fruit_teacher.py)
FRUIT_TEACHER = 'v61' in a.teachers.split(',')
FRUITT = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/fruit_teacher_audit.jsonl')} if FRUIT_TEACHER else {}
FT_CONF, FT_WHOLE = 0.5, 0.4  # set by eye from contact sheets: 0.4-0.7 was nearly all real unlabelled whole fruit
FT_CONF_V4 = 0.4  # v4 photos: hand-reviewed scenes with few lookalikes, some dark (fruit there scores 0.40-0.50)
SCENE = {r['file']: r for r in rj(W + '/scene_audit.jsonl')}
BOX2 = {(r['file'], b['i']): b for r in rj(W + '/clip_audit2.jsonl') for b in r['boxes']}
SHAKERA = {(r['file'], r['i']): r for r in rj(W + '/shaker_audit.jsonl')}  # audit_shaker.py
# audit_bottle_lb.py: the same bottle and shaker prompts on crops padded to a square (whole bottle seen, thin boxes judged);
# preferred over BOX2/SHAKERA for bottle boxes, with the same cut-offs
BOTTLELB = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/bottle_audit_lb.jsonl')} if os.path.exists(W + '/bottle_audit_lb.jsonl') else {}
TCROP = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/teacher_crop_audit.jsonl')}
# audit_v7.py teacher_lb: utensil, pencil and bottle detections on crops padded to a square, preferred over TCROP (the centre
# crop showed only the middle of a fork or pencil, so real unlabelled ones were often not confirmed)
TCROP_LB = {fkey(r['file'], r['xyxy']): r for r in rj(W + '/teacher_crop_audit_lb.jsonl')} if os.path.exists(W + '/teacher_crop_audit_lb.jsonl') else {}
print('audits loaded: clip', len(CLIPA), 'phone', len(PHONEA), 'fruit', len(FRUITA), 'fruit teacher', len(FRUITT),
      'scene', len(SCENE), 'box2', len(BOX2), 'teacher crops', len(TCROP), 'padded', len(TCROP_LB), 'bottle padded', len(BOTTLELB))


def content_check(r, pool):
    """CLIP content checks on the record's original boxes. Returns (reason, None, None) to reject the photo, or
    (None, box indices to drop, boxes to mask): older phones are dropped and stay as unlabelled lookalikes; Flickr-era
    phones too small to check are dropped and masked out."""
    drop, fill = set(), []
    for i, b in enumerate(r['boxes']):
        c = b['cls']
        lb_judged = False
        if c in FRUITSET and pool in O365_POOLS:  # Objects365 fruit is often lemon slices, orange segments, apple wedges
            fa = FRUITA.get(fkey(r['file'], b['xyxy']))
            if not fa or fa.get('unjudged') or c in O365_UNSURE_FRUIT or fa['p_cut'] >= O365_FRUIT_CUT_MAX:
                x1, y1, x2, y2 = b['xyxy']
                if (x2 - x1) * (y2 - y1) < O365_MASK_MAX:
                    drop.add(i); fill.append(b['xyxy']); continue
                if c in O365_UNSURE_FRUIT:
                    return f'o365_{c}_mostly_wedges_and_slices', None, None
                return f"o365_fruit_maybe_cut({c} {fa['p_cut']:.2f})" if fa and not fa.get('unjudged') else 'o365_fruit_unjudged', None, None
        if c == 'can' and pool in O365_POOLS:  # Objects365 "Canned" also covers jars: only CLIP-confirmed cans are kept
            q2 = BOX2.get((r['file'], i))
            if not q2 or q2.get('unjudged') or q2['p_bad'] >= O365_CAN_BAD_MAX:
                x1, y1, x2, y2 = b['xyxy']
                if (x2 - x1) * (y2 - y1) < O365_MASK_MAX:
                    drop.add(i); fill.append(b['xyxy']); continue
                return f"o365_can_maybe_jar({q2['top'].strip() if q2 and not q2.get('unjudged') else 'unjudged'})", None, None
        if c in ('key', 'wallet') and pool in O365_POOLS:
            # Objects365 "Wallet/Purse" also covers clutch bags, and its keys are mostly a few pixels across in street,
            # stage and party scenes (median box 0.2% of the image, against 8-10% in legacy, ORBIT and v4). Only boxes CLIP
            # could check (crop >= 40 px) are kept, with the stricter cuts below; smaller ones are masked like unsure cans
            q2 = BOX2.get((r['file'], i))
            if not q2 or q2.get('unjudged'):
                x1, y1, x2, y2 = b['xyxy']
                if (x2 - x1) * (y2 - y1) < O365_MASK_MAX:
                    drop.add(i); fill.append(b['xyxy']); continue
                return f'o365_{c}_unjudged', None, None
        if c == 'bottle':  # salt/pepper shakers, pepper mills and spice jars labelled as bottles
            ql = BOTTLELB.get(fkey(r['file'], b['xyxy']))
            if ql and not ql.get('unjudged'):
                qs = dict(p_shaker=ql['p_shaker'], top=ql['top_s'])
            else:
                qs = SHAKERA.get((r['file'], i))
            if qs and not qs.get('unjudged') and qs['p_shaker'] >= (O365_SHAKER_MAX if pool in O365_POOLS else SHAKER_MAX):
                x1, y1, x2, y2 = b['xyxy']
                if (x2 - x1) * (y2 - y1) < O365_MASK_MAX:
                    drop.add(i); fill.append(b['xyxy']); continue
                return f"bottle_maybe_shaker({qs['top'].strip()} {qs['p_shaker']:.2f})", None, None
            if ql and not ql.get('unjudged'):  # glasses, cups, vases, jars, cans, candles, cartons, spray cans
                if ql['p_bad'] >= BOX2_BAD_MAX['bottle']:
                    x1, y1, x2, y2 = b['xyxy']
                    if (x2 - x1) * (y2 - y1) < O365_MASK_MAX:  # a small flagged box is hidden; a large one drops the photo
                        drop.add(i); fill.append(b['xyxy']); continue
                    return f"clip2_wrong_object:bottle({ql['top'].strip()} {ql['p_bad']:.2f})", None, None
                lb_judged = True  # judged on the padded crop: the centre-crop BOX2 row below is not used
        if c == 'smartphone':
            p = PHONEA.get((r['file'], i))
            if p and not p.get('unjudged') and p['p_old'] >= PHONE_OLD_MAX:
                drop.add(i); continue
            qt = BOX2.get((r['file'], i))
            if qt and not qt.get('unjudged') and qt['p_neutral'] >= PHONE_TABLET_MAX:
                return f"smartphone_maybe_tablet({qt['p_neutral']:.2f})", None, None
            if pool in PHONE_VERIFY:
                if not p or p.get('unjudged'):
                    drop.add(i); fill.append(b['xyxy']); continue
                if p['p_modern'] < PHONE_MODERN_MIN:
                    return f"not_a_verified_modern_smartphone(m{p['p_modern']:.2f})", None, None
        elif c in CLIP_MIN:
            q = CLIPA.get((r['file'], i))
            if q and not q.get('unjudged') and q['p_good'] < CLIP_MIN[c]:
                return f"clip_wrong_object:{c}({q['top'].strip()})", None, None
        q2 = None if lb_judged else BOX2.get((r['file'], i))
        th = O365_BOX2_MAX.get(c, BOX2_BAD_MAX.get(c)) if pool in O365_POOLS else BOX2_BAD_MAX.get(c)
        if th is not None and q2 and not q2.get('unjudged') and q2['p_bad'] >= th:
            return f"clip2_wrong_object:{c}({q2['top'].strip()} {q2['p_bad']:.2f})", None, None
    return None, drop, fill


def fruit_check(r):
    for b in r['boxes']:
        if b['cls'] in FRUITSET:
            q = FRUITA.get(fkey(r['file'], b['xyxy']))
            if q and not q.get('unjudged'):
                if q['p_cut'] >= FRUIT_CUT_MAX:
                    return f"cut_fruit_not_whole:{b['cls']}"
                if q['p_other'] >= FRUIT_OTHER_MAX:
                    return f"not_round_fruit:{b['cls']}"
            q2 = FRUITA2.get(fkey(r['file'], b['xyxy']))
            if q2 and not q2.get('unjudged') and q2['p_cut'] >= FRUIT2_CUT_MAX[b['cls']]:
                return f"cut_fruit_per_kind:{b['cls']}({q2['top'].strip()} {q2['p_cut']:.2f})"
    return None


def fruit_teacher_missing(r, boxes, pool):
    """An unlabelled whole round fruit seen by the v6_1 model and confirmed by CLIP; returns a reason or None.
    v4 photos were reviewed when only apple existed, so any confident fruit there without a label counts.
    Apple-only builds only look for missing apples (other kinds are negatives there)."""
    if not FRUIT_TEACHER:
        return None
    for name, conf, xy in TEACH.get(r['file'], {}).get('v61', []):
        if name not in FRUITSET or conf < (FT_CONF_V4 if pool == 'v4' else FT_CONF):
            continue
        if any(b['cls'] in FRUITSET and (iou(b['xyxy'], xy) >= 0.3 or inside(xy, b['xyxy']) >= 0.7 or inside(b['xyxy'], xy) >= 0.7)
               for b in boxes):
            continue
        if any(iou(f_, xy) >= 0.3 or inside(xy, f_) >= 0.5 for f_ in r.get('_fill', [])):
            continue  # a masked region (e.g. an o365 lemon slice) is not a missing label
        q = FRUITT.get(fkey(r['file'], xy))
        if pool != 'v4' and (not q or q.get('unjudged') or q['p_whole'] < FT_WHOLE):
            continue
        if not MULTI_FRUIT and not (name == 'apple' and (pool == 'v4' or q['kind'] == 'apple')):
            continue
        return f"missing_box:round_fruit({name} v61 {conf:.2f})"
    return None


fruit_neg = 0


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
n_negative = 0
neg_kind = collections.Counter()
NEG_KINDS = {'lookalike:' + r.get('lookalike_for', '') for r in recs if r['_pool'] in NEG_POOLS and not r['boxes']} | {'older_phone_only'}
NEG_PER_KIND = -(-a.negatives // max(1, len(NEG_KINDS)))
print('negative kinds', sorted(NEG_KINDS), 'cap per kind', NEG_PER_KIND)
def reject(r, why):
    quar.append(dict(id=r['id'], file=r['file'], source=r['source'], reason=why))

for r in recs:
    m = M.get(r['file'])
    pool = r['_pool']
    if r['id'] in manual:
        reject(r, manual[r['id']]); continue
    if not m or not m.get('ok'):
        reject(r, 'unreadable'); continue
    orig_cls = {b['cls'] for b in r['boxes']}  # before content checks mask or drop boxes
    why, drop, fill = content_check(r, pool)  # uses the record's original box indices, so it runs before any box change
    if why:
        reject(r, why); continue
    phone_negative = bool(drop) and len(drop) == len(r['boxes']) and not fill
    if drop:
        r['boxes'] = [b for i, b in enumerate(r['boxes']) if i not in drop]
        r['phones_dropped'] = len(drop)
    if fill or r.get('mask'):  # o365: pen/pencil boxes CLIP could not decide are masked too
        r['_fill'] = fill + r.get('mask', [])
    sc = SCENE.get(r['file'])
    if sc and pool != 'v4':
        big = max([(b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]) for b in r['boxes']], default=0)
        hit = [g for g, (t, near) in SCENE_RULES.items() if sc.get(g, 0) >= t and (near is None or big < near)]
        if hit:
            reject(r, f"out_of_context_scene:{hit[0]}({sc[hit[0]]:.2f})"); continue
    pile = [c for c, n in PILE_MAX.items() if sum(b['cls'] == c for b in r['boxes']) > n]
    if pile:
        reject(r, f'pile:{pile[0]}'); continue
    fr = FRUIT_COCO.get(r.get('coco_id')) if pool in COCO_POOLS else None
    if fr:  # COCO apple/orange (exhaustive) and LVIS lemon/lime/peach boxes replace the earlier apple-only boxes
        if set(fr['crowd']) & set(KEPT_FRUITS):
            reject(r, 'crowd_fruit_region'); continue
        if any(fr['status'].get(k) == 'incomplete' for k in ('lemon', 'lime', 'peach') if k in KEPT_FRUITS):
            reject(r, 'lvis_fruit_not_exhaustive'); continue
        r['boxes'] = [b for b in r['boxes'] if b['cls'] not in FRUITSET] + [dict(b) for b in fr['boxes']]
        if sum(b['cls'] in KEPT_FRUITS for b in r['boxes']) > 20:
            reject(r, 'fruit_pile'); continue
    why = fruit_check(r)
    if why:
        reject(r, why); continue
    if pool == 'v4' and r['id'] in V4_FRUIT_BACKGROUNDS and MULTI_FRUIT:
        reject(r, 'v4_fruit_background_unlabelled(kept as a negative in apple-only builds)'); continue
    had_boxes = bool(r['boxes'])
    removed_fruit = any(b['cls'] in DROPPED_FRUITS for b in r['boxes'])
    nk = sum(b['cls'] == 'key' for b in r['boxes'])
    r['boxes'] = merge_keys([b for b in r['boxes'] if b['cls'] in CI])
    n_key_merged += nk > sum(b['cls'] == 'key' for b in r['boxes'])
    fruit_negative = had_boxes and removed_fruit and not r['boxes']
    if fruit_negative and fruit_neg >= a.fruit_negatives:
        reject(r, 'removed_fruit_kind_negative_over_cap'); continue
    why = fruit_teacher_missing(r, r['boxes'], pool)
    if why:
        reject(r, why); continue
    if pool == 'v4':  # already reviewed by hand: kept (only the key-bunch convention is applied)
        r['_hash'] = int(m['dhash'], 16)
        fruit_neg += fruit_negative
        keep.append(r); continue
    if min(m['w'], m['h']) < 240:
        reject(r, 'low_resolution'); continue
    if m['mean'] < 12 or m['mean'] > 248:
        reject(r, 'blank_or_overexposed'); continue
    if pool == 'legacy':
        if m['rotfill']:
            reject(r, 'baked_in_rotation_augmentation'); continue
        if m['noise'] > 0.0025:
            from quality_noise import speckle_cover
            if speckle_cover(os.path.join(W, r['file'])) > 0.7:
                reject(r, 'baked_in_salt_pepper_noise'); continue
    if (pool == 'orbit' and m['sharp'] < ORBIT_SHARP_MIN) or (pool == 'vizwiz' and m['sharp'] < 25):
        reject(r, 'motion_blur_or_out_of_focus'); continue
    if pool == 'orbit' and m['mean'] < 40:
        reject(r, 'underexposed_frame'); continue
    boxes = r['boxes']
    areas =[(b['xyxy'][2] - b['xyxy'][0]) * (b['xyxy'][3] - b['xyxy'][1]) for b in boxes]
    if pool == 'orbit' and boxes:
        x1, y1, x2, y2 = boxes[0]['xyxy']
        edges = sum([x1 < 0.01, y1 < 0.01, x2 > 0.99, y2 > 0.99])
        if areas[0] > ORBIT_CLOSEUP_MAX or edges >= 3:
            reject(r, 'extreme_closeup_or_cut_off_target'); continue
        bw, bh = (x2 - x1) * m['w'], (y2 - y1) * m['h']
        if boxes[0]['cls'] == 'key' and max(bw / max(bh, 1), bh / max(bw, 1)) > 2.5:
            reject(r, 'orbit_key_box_includes_lanyard_or_strap'); continue
    if boxes and max(areas) < 0.0006:
        reject(r, 'targets_only_tiny_specks'); continue
    # Objects365 train patches were fetched for pencils, keys and wallets. Their pencil photos (CLIP-confirmed pencils, mostly
    # desk and classroom writing scenes) fit the thesis view; the key and wallet photos are mostly people at events, streets,
    # cars and pools with keys a few pixels across, giant ceremonial keys and clutch bags (only 31% have any object >= 2% of
    # the image, against >= 80% in every other source). So only photos with a pencil are used (pen-only photos stay eligible
    # as lookalike negatives, under the same context check as other negatives)
    # The rule looks at the photo's original boxes: a train-patch photo whose small key or wallet was masked out by the
    # content checks would otherwise come back as an empty 'lookalike' negative (93 such event and street photos in a test build)
    if pool == 'o365t' and (orig_cls - {'pencil'}) and 'pencil' not in orig_cls:
        reject(r, 'o365t_without_pencil(out_of_thesis_context)'); continue
    # Even with a pencil, 57% of these photos score under 0.3 as a tabletop or hand scene (chess tournaments, posed groups,
    # speakers, a pencil behind an ear). Such a photo is kept only when its pencil is near: its long side at least 10% of the
    # image's long side. Length, not area: a pencil is so thin that one lying flat 60 cm from a 640 px head camera covers
    # only about 0.2-0.3% of the image (but about 20% of its width); 10% is roughly within 1.2 m. On the sheets the kept ones
    # are mostly people writing or drawing at tables and pencils on desks; the removed ones distant pencils in group photos
    if pool == 'o365t' and any(b['cls'] == 'pencil' for b in boxes):
        scn_ = SCENE.get(r['file'], {})
        L = max(max((b['xyxy'][2] - b['xyxy'][0]) * m['w'], (b['xyxy'][3] - b['xyxy'][1]) * m['h']) / max(m['w'], m['h'])
                for b in boxes if b['cls'] == 'pencil')
        if scn_.get('table', 0) + scn_.get('hand', 0) < O365T_PENCIL_CONTEXT_MIN and L < O365T_PENCIL_NEAR:
            reject(r, 'o365t_pencil_out_of_context(people_scene_distant_pencil)'); continue
    if pool == 'legacy' and len(boxes) >= 4 and float(np.median(areas)) < 0.004:
        reject(r, 'distant_cluttered_scene(conveyor/shelf)'); continue
    negative = None
    if not boxes and not fruit_negative:
        if pool in NEG_POOLS:
            negative = 'lookalike:' + r.get('lookalike_for', '')
        elif phone_negative:
            negative = 'older_phone_only'
        else:
            reject(r, 'no_target_box_unverified_background'); continue
        scn = SCENE.get(r['file'], {})
        if scn.get('table', 0) + scn.get('hand', 0) < NEG_CONTEXT_MIN:
            reject(r, 'negative_out_of_context'); continue
        if n_negative >= a.negatives or neg_kind[negative] >= NEG_PER_KIND:
            reject(r, 'negative_over_cap'); continue
    # teacher disagreement
    known = set(r.get('known', []))
    if pool in COCO_POOLS:  # COCO boxes are exhaustive for its categories; LVIS only where it says so
        known = {'bottle', 'book', 'smartphone', 'utensil', 'apple', 'orange'} | {c for c, s in r['lvis_status'].items() if s in ('complete', 'absent')}
        if fr:
            known |= {k for k, s in fr['status'].items() if s in ('complete', 'absent')}
    exhaustive_src = pool in COCO_POOLS | {'vizwiz', 'v4', 'oiv_boxed', 'oiv_boxed2', 'o365', 'o365t'}
    bad = None
    for t, preds in TEACH.get(r['file'], {}).items():
        for name, conf, xy in preds:
            if t == 'v61':  # fruit is handled by fruit_teacher_missing; other classes need CLIP to agree (audit_v7 teacher)
                if name not in V61_CONF or conf < V61_CONF[name]:
                    continue
                q = TCROP_LB.get(fkey(r['file'], xy)) or TCROP.get(fkey(r['file'], xy))
                if not q or q.get('unjudged') or q['p_good'] < V61_GOOD_MIN[name]:
                    continue
                cls, thr = name, V61_CONF[name]
            elif t == 'coco':
                cls = COCO2US.get(name)
                if cls not in CI:
                    continue
                thr = (0.7 if exhaustive_src else 0.5) if cls in known else 0.5
            elif t == 'v50':  # the v5_0 model, only for sources that never label keys, wallets, pencils or cans
                if pool not in ('oiv_boxed', 'oiv_boxed2', 'coco_fruit', 'coco_more', 'coco_neg') or name not in ('key', 'wallet', 'pencil', 'can'):
                    continue
                cls, thr = name, (0.75 if name in known else 0.6)
            else:
                cls = name if name in CI else None
                if cls != 'can' or (xy[2] - xy[0]) * (xy[3] - xy[1]) > 0.5:  # weak earlier models: only their can detections proved reliable
                    continue
                thr = (0.75 if cls in known else a.fold_conf)
            if conf < thr:
                continue
            # a detection on a region that is masked out in the exported image (unchecked phone, unsure pen/pencil) is never seen
            if any(iou(f_, xy) >= 0.3 or inside(xy, f_) >= 0.5 for f_ in r.get('_fill', [])):
                continue
            if any((b['cls'] == cls or (b['cls'] in FRUITSET and cls in FRUITSET))  # fruit kinds confused with each other are not missing
                   and (iou(b['xyxy'], xy) >= 0.3 or inside(xy, b['xyxy']) >= 0.7 or inside(b['xyxy'], xy) >= 0.7) for b in boxes):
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
    r['_hash'] = int(m['dhash'], 16)
    fruit_neg += fruit_negative
    if negative:
        r['negative'] = negative
        n_negative += 1
        neg_kind[negative] += 1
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
prio = collections.defaultdict(lambda: 1, {'v4': 0, 'orbit': 2, 'legacy': 3})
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
    if r.get('_fill'):  # phones too small to check: masked with the image's mean colour so they are neither taught nor penalised
        import cv2
        im = imread(src)
        h_, w_ = im.shape[:2]
        mean = im.reshape(-1, 3).mean(0)
        for x1, y1, x2, y2 in r['_fill']:
            im[int(max(0, y1 - 0.02) * h_):int(min(1, y2 + 0.02) * h_) + 1, int(max(0, x1 - 0.02) * w_):int(min(1, x2 + 0.02) * w_) + 1] = mean
        cv2.imencode(ext if ext in ('.jpg', '.jpeg', '.png') else '.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(dst)
    else:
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
    f.write(f'path: "{OUT.replace(os.sep, "/")}"\ntrain: train/images\nval: val/images\nnc: {len(CLASSES)}\nnames: {CLASSES}\n'
            f'# thesis object "round fruit" = {KEPT_FRUITS} (merge these classes when choosing the grip)\n')
wj(f'{OUT}/sources.jsonl', src_out)
wj(f'{OUT}/quarantine.jsonl', quar)
qc = collections.Counter(q['reason'].split(':')[0] if ':' in q['reason'] else q['reason'] for q in quar)
qd = collections.Counter(q['reason'].split('(')[0] for q in quar)
json.dump(dict(splits={s: dict(c) for s, c in stat.items()}, quarantine=dict(qd), candidates=len(recs)), open(f'{OUT}/statistics.json', 'w'), indent=1)
print('classes', CLASSES, '; fruit negatives kept', fruit_neg)
print('negatives kept', n_negative, dict(neg_kind)); print('candidates', len(recs), 'kept', len(final), 'quarantined', len(quar), '; images with key boxes merged into bunches:', n_key_merged)
print('quarantine:', qd.most_common())
for s in ('train', 'val'):
    print(s, stat[s]['images'], {k: (stat[s][f'img:{k}'], stat[s][f'box:{k}']) for k in CLASSES})
print('sources:', {s: {k[4:]: v for k, v in stat[s].items() if k.startswith('src:')} for s in stat})
