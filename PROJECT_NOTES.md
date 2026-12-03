# Project notes

## 2026-12-03 — v7 thesis-context dataset (weak classes, all-class label checks)

- Scope agreed with the team: no tablet class (smartphone covers it) and no spherical-lid/bath-pouf work for now (class 9 keeps its index with no images). Effort went to the weakest classes: pencil, book, key, utensil, round fruit and bottle.
- New sources, all in the Git-ignored work area (`dataset_tools/v5/README.md` lists the scripts):
  - COCO 2017 + LVIS: 3,768 more near-range photos (`coco_more`) and 1,579 verified lookalike negatives (`coco_neg`: pens and markers only where LVIS checked that no pencil is present, knives, chopsticks, remotes, calculators, mugs, jars, tomatoes, balls, handbags, credit cards, spray cans).
  - Open Images V7: a second pick of 3,615 human-boxed photos (books, spoons/forks, bottles; `oiv_boxed2`).
  - Objects365 v2 (`o365` = the 80k-photo val set; `o365t` = photos from all 51 train patches with a near pen/pencil, key or wallet, fetched in two batches of 16 and 35 patches, plus the 600 photos a dropped connection had missed, and merged into one pool of 11,944 photos). Objects365 labels every instance of its 365 classes, so a photo's boxes are complete for all thesis classes. **Licence: academic use only**; the annotations are CC BY 4.0 and the photos keep their own (mostly CC BY-NC) licences. Fine for thesis training, but the photos and any built dataset that contains them must not be redistributed. Leave `o365`/`o365t` out of `CANDS` in `build_v7.py` to drop them.
  - Objects365 has one "Pen/Pencil" class. CLIP (`o365_pencil.py`) labels a box as pencil from p_pencil ≥ 0.75, as a pen at 0.05 or below, and otherwise masks it out (box < 1% of the image) or drops the photo. The crops are padded to a square first (see the CLIP crop note below). This gives 87 val photos and 543 train-patch photos with pencils (first version: 50 and 321); about 53 of 60 newly accepted boxes on a sample sheet were clearly pencils, the rest pens with clips or blurred sticks.
  - CLIP crop fix: CLIP's own preprocessing cuts the centre square out of each crop, so for a long thin box (a pencil lying flat, a tall bottle) it saw only the middle of the object, and boxes under 32–40 px across were not judged at all. `clipzs.crop(..., letterbox=True)` pads the crop to a square instead. Tested on ground truth from the local photos:
    - Pencils vs pens (520 pencils from reviewed Commons, v4, legacy and LVIS; 471 LVIS pens and markers): AUC 0.80 → 0.92. At the new cuts, 57% of pencils are kept (centre crop at 0.65: 44%) and 1.9% of pens pass (5.5%); 2.9% of pencils are called pens (8.1%).
    - Bottles vs glasses, cups, jars, vases, candles, cartons and cans (LVIS, 1,141 bottles, 3,435 lookalikes): at the same cut (0.65) the same share of bottles is kept (97.5% vs 97.3%) and more lookalikes are caught (51% vs 49%; tall boxes 48% vs 41%); thin boxes can now be judged (AUC 0.93). `audit_bottle_lb.py` re-scores every bottle box this way (wrong-object and shaker prompts), keyed by box coordinates; the build prefers it for bottles, and a flagged bottle under 1% of the image is now masked instead of dropping the photo.
    - Missing-label check (v6_1 detections confirmed by CLIP): on LVIS forks and spoons against knives, chopsticks, spatulas, toothbrushes, pens, ladles, tongs and straws, forks and spoons longer than 1.6:1 reached the 0.7 cut in 68% of cases (centre crop 44%), with 12% of lookalikes (8%); thin ones the centre crop could not judge, 39% (10%). Utensil, pencil and bottle detections are re-scored this way (`audit_v7.py teacher_lb`), so more photos with a real unlabelled fork, spoon, pencil or bottle are caught; a wrong confirmation only costs the photo.
- New checks (`audit_v7.py`, thresholds set by eye from contact sheets):
  - Scene: CLIP scores each photo against bookshelves, store/bar/fridge shelves, markets, conveyor lines, drawings, collages, print/ads, screenshots and crowds. A photo in such a scene is removed unless its largest target covers enough of the image to be a near object (an open book or a bottle in a hand in front of a shelf is kept). Drawings/paintings/renders (≥ 0.7) and collages (≥ 0.5) are always removed. Screenshots count only from 0.9, and conveyor lines and markets only from 0.8: below that the sheets showed mostly phones held with a lit screen, bottles on floors and tables, and kitchen fruit bowls.
  - Stricter per-box check (good / neutral / bad prompt sets per class). A photo is removed when a box's bad share reaches book 0.6 (folders, envelopes, DVD cases, papers), bottle 0.65 (jars, spice jars, spray cans, cartons, glasses), key 0.75 (lanyards, fobs, blank blurred frames), wallet 0.75, can 0.8, or pencil 0.9. CLIP calls many real mechanical and coloured pencils "pens", so the pencil cut is high.
  - Objects365 "Canned" means canned food, jars included (its can boxes from bad share 0.45 are mostly jam, spread and spice jars). For `o365`/`o365t`, a can box is kept only when CLIP confirms it (bad share < 0.4). Otherwise it is masked when under 1% of the image, or the photo is dropped. Its "Wallet/Purse" boxes use a wallet cut of 0.3. On the val and train sheets, real wallets made up about 95% under 0.15, 60–75% at 0.15–0.3, 40% at 0.3–0.45 and 25% at 0.45–0.6. The rest were clutch bags, makeup bags, pouches and pencil cases. Its "Book" boxes also use a cut of 0.3, because 0.3–0.6 is about half loose papers, forms, folders, menus and sheet music; below that they are mostly books, notebooks and notepads. Its keys use 0.6.
  - Objects365 keys and wallets are kept only when CLIP could check the box (crop ≥ 40 px); smaller ones are masked. Its keys have a median box of 0.2% of the image, often in street, stage and party scenes; legacy, ORBIT and v4 keys have a median of 8–10%. Many of its small wallets are clutch bags.
  - From the Objects365 train patches, only photos with a pencil are used. Their key and wallet photos were mostly people at events, streets, cars and pools: only 31% had any object of 2% or more of the image, against 80% or more in every other source. The pencil photos are mostly desk and classroom writing scenes. Pen-only photos stay eligible as negatives. The rule looks at a photo's original boxes, so a photo whose small key or wallet was masked cannot return as an empty negative (93 did in a test build). A pencil photo that CLIP scores under 0.3 as a table or hand scene (chess tournaments, posed groups, speakers) is kept only when the pencil's long side is at least 10% of the image's long side. Length, not area, measures nearness for a pencil: one lying flat 60 cm from a 640 px head camera covers only about 0.2–0.3% of the image but about 20% of its width. This removes 104 photos of distant pencils; the kept ones are mostly people writing or drawing at tables.
  - Cut fruit: the round-fruit class means whole fruit. The CLIP cut-piece cut is now 0.9 for all sources (0.9–0.97 was about 80% slices, wedges and halves). Objects365 fruit, mostly food scenes with lemon slices in drinks, needs a cut score under 0.75. Otherwise the box is masked when small, or the photo is dropped. Its "Lemon" class is mostly lemon and lime wedges on plates and glasses, so no Objects365 lemon box is used; whole lemons come from Open Images and COCO/LVIS. Teacher detections on masked regions are not counted as missing labels.
  - A second, per-kind cut check (`audit_fruit2.py`) compares "whole lime" with "lime wedge / slice / half / bitten…" for each box's own kind. The first check rated many garnish wedges, halves and bitten fruit as whole, because the kind word dominated. A photo is removed from lime 0.7, lemon 0.8, peach 0.9, and apple and orange 0.95. Among boxes the first check kept, these bands are mostly cut (lime and lemon above 0.9 nearly all); below them, whole fruit dominates.
  - Bottle: Objects365, and sometimes COCO, label salt and pepper shakers, pepper mills and spice jars as bottles (`audit_shaker.py`). A bottle box with a shaker share of 0.8 or more is masked when small, otherwise the photo is dropped. For Objects365 the cut is 0.5, because its 0.5–0.9 band is mostly shakers, jars, vases and kettles.
  - The v6_1 model is a teacher for every class: an unlabelled detection that CLIP also confirms marks a missing label (only unlabelled detections are scored).
  - Piles of more than 12 pencils, spoons/forks or books, or more than 10 keys, are removed, since they are not the single object the hand grasps. Touching key boxes are merged into one bunch, so a pile of car fobs would otherwise become one box over the whole image.
  - An older phone (flip/keypad) no longer removes the photo. Its box is dropped and the phone stays as an unlabelled lookalike. Phones too small to check, and unsure pens/pencils, are masked with the image's mean colour, and teacher detections on masked regions are ignored.
  - Smartphone boxes that are not modern phones are removed in every source:
    - Tablets and e-readers: CLIP tablet share ≥ 0.35. From 0.5 the sheets showed about 85% iPads, Kindles and Android tablets, mostly from Open Images and VizWiz; 0.35–0.5 was about half.
    - Folio wallet cases, wallets, remotes, cameras and consoles: bad share ≥ 0.6.
    - VizWiz phones must now score as a modern smartphone like the COCO, Open Images and Objects365 ones (p_modern ≥ 0.75). Below 0.6 they were mostly iPads, BlackBerrys and keypad sliders.
    - Together these remove about 200 of 3,620 phone boxes; tablets are not taught as smartphones.
  - `curation_v5/manual_quarantine_v7.jsonl` (passed with `--extra-quarantine`) holds photos removed by hand after spot-checks. For now this is one legacy phone photo with baked-in "cutout" black squares; a scan of the other legacy photos found no more.
  - ORBIT frames are kept down to sharpness 30 and close-ups up to 80% of the frame (the palm camera's view on approach).
  - Negatives must look like the test setting (CLIP tabletop + close-up share ≥ 0.35) and are capped evenly per lookalike kind (`--negatives`, default 1,500). Street scenes with handbags and classrooms with whiteboard markers are left out.
- `rfs.py <build> --context 1.5` also repeats thesis-like photos 1.5×: a near object (≥ 2% of the image) in a tabletop or in-hand scene, or a reviewed v4 photo. `context_val.py <build>` makes `val_context/`, a val subset of such photos for scoring closer to the head/palm-camera test.
- Builds (`--previous v6_2_fruits` / `v6_2_apple_only`, so earlier photos keep their split; 52,025 candidates):
  - `v7_0_fruits`: 21,565 train and 2,779 val images (978 negatives). Train images / boxes: key 824 / 887, wallet 725 / 779, bottle 4,349 / 8,197, can 1,125 / 1,905, book 3,041 / 4,998, smartphone 1,920 / 2,157, utensil 7,589 / 12,401, pencil 441 / 709, apple 1,248 / 3,132, orange 714 / 2,153, lemon 87 / 197, lime 17 / 43, peach 127 / 494. Val images: key 135, wallet 165, bottle 960, can 252, book 574, smartphone 314, utensil 1,035, pencil 102, apple 233, orange 132, lemon 25, lime 9, peach 33.
  - `v7_0_apple_only`: 21,503 train and 2,744 val images (1,392 negatives, incl. 400 non-apple fruit photos); apple 1,306 train / 262 val images.
  - Train sources (fruits build): COCO + LVIS 6,655, Open Images 6,199, Objects365 val 4,825, Objects365 train 228, legacy Roboflow 2,093, ORBIT 891, v4_1 reviewed 330, VizWiz 264, Commons 80.
  - 27,681 candidates quarantined (`quarantine.jsonl` gives each reason): scene/context 12,111, CLIP wrong object 6,852, missing labels (teachers) 3,619, cut fruit 2,755, image quality 863, caps and piles 733, duplicates 472, other 276.
  - `check_leak.py`: 0 val photos within 45 of 256 bits of a train photo in either build. All label rows are valid (classes 0–13 without 9, coordinates in range); class order unchanged.
  - `rfs.py --context 1.5`: 33,684 sampled train entries (9,339 thesis-context photos); pencil's share 2.0% → 4.0%, key 3.8% → 6.5%, wallet 3.4% → 5.5%, lemon 0.4% → 2.0%. `val_context`: 1,247 images (pencil only 20, lime 6, lemon 10).
  - Compared with the first v7 test build, pencil has 441 train images instead of 364 (boxes 709 instead of 597) and 102 val images instead of 86, with cleaner labels.
- v7_0 model (`runs/v7_0_yolo26n`): yolo26n trained on `v7_0_fruits/data_rfs.yaml` with the v6_1 settings (Ultralytics defaults, MuSGD chosen automatically, 640 px, batch 16, patience 20, seed 0). Early stopping ended it at epoch 61 (4.3 h on the RX 9070 XT); best epoch 41, val mAP50 0.566 and mAP50-95 0.439 over the 14 classes.
  - Same-method comparison with v6_1, round fruit merged (`runs/compare_v7_0.txt`), mAP50 v6_1 → v7_0: val 0.560 → 0.611, `val_context` 0.582 → 0.628, objects ≥ 1% of the image 0.669 → 0.725; at 320 px val 0.431 → 0.485 and `val_context` 0.446 → 0.523. Largest gains: utensil 0.49 → 0.63, pencil 0.08 → 0.30, book 0.40 → 0.46. Round fruit keeps its AP but finds fewer fruits (recall 0.59 → 0.55) with fewer false fruits; v7 has 6,019 fruit train boxes against 10,266 in v6_1 after cut fruit, piles and off-context photos were removed (lemon 1,071 → 197). The 35-image legacy eval set is too small to separate the models (0.609 → 0.585 at 640 px, 0.513 → 0.567 at 320 px). No v6_1 train photo is in the v7 val sets.
  - `recog.py` at confidence 0.25, v6_1 → v7_0 (`runs/recog_v7_0.txt`): `val_context` objects ≥ 1% at 640 px, recall 0.66 → 0.72, precision 0.68 → 0.77, scenes with 2+ such objects fully correct 18% → 28%. Large objects (≥ 10%, palm-camera range): recall 0.83 → 0.87 and precision 0.79 → 0.82 at 640 px; recall 0.80 → 0.84 and precision 0.78 at 320 px. Weakest: book (recall 0.39 on `val_context`), pencil (n = 18), key and wallet.
  - The lower wallet precision on large objects (0.92 → 0.74) comes from 18 detections: mostly boxes that only partly match a real wallet in one ORBIT video, and wallets left unlabelled in val; real errors include a phone in a purple case and a brown cake.
  - Not at the 90% target on public photos. These photos are harder than the test table (clutter, distant objects, incomplete labels count as false detections), so only the team's own captures can show the deployment accuracy.
  - At the live app's 80% gate (`recog.py --conf 0.8`, `val_context`, 640 px) v6_1 → v7_0: objects ≥ 1% recall 0.20 → 0.39, precision 0.98 → 0.97; objects ≥ 10% recall 0.38 → 0.58, precision 0.98 → 0.95 (book 0.26, smartphone 0.78). Above 80% the model is rarely wrong, but it often stays below 80%, so the hand will wait in STANDBY; the 80% threshold is a group decision and was not changed.
- Live app on v7_0: the model is copied to `runs/detect/v7_0_yolo26n/weights/best.pt` (5.4 MB, Git LFS like the v1 weights) and is first in `test_live_camera.py`'s weight search. `pipeline_logic.py` gives orange, lemon, lime and peach the Power Sphere grip (`GRIP_SPECS`, `"object": "Round Fruit"`); when a model has several fruit kinds they become one object, "Round Fruit", so head and palm agree across kinds and the target lock does not flicker between them. A model whose only fruit is `apple` (apple-only build, v1, combined) still shows "Apple". This replaces the 2 Dec rule "round fruit = apple only" (COCO stand-in oranges now also map to round fruit); confirm with the group. New test suite 10; all 10 suites and `dataset_tools/test_evaluate.py` pass. A headless run of the app's loader and decision logic on validation photos locked Keys, Smartphone and Round Fruit (apple, orange) grips; no camera test yet. `dataset_tools/evaluate.py` and `class_map.py` still treat orange as a hard negative, so decide how own-test oranges are scored before using them with v7_0.
- Still open: the team's own head/palm captures remain the main gap and the only true deployment test; pencil, lemon and lime are still thin, and `val_context` has too few pencils to score that class reliably. Objects365 photos are academic use only (do not redistribute the builds). The app runs both cameras at 640 px; the 320 px palm setting is still to be added for the Raspberry Pi.

## 2026-12-02 — v6 round-fruit kinds and content-checked labels

- `build_v6.py` produces `v6_1_fruits`: 15,128 images, with 13,268 in train and 1,860 in val. It is pinned to the v5_2 splits and keeps 9,063 of the 10,849 v5_2 photos. The thesis object is "round fruit". The build trains apple, orange, lemon, lime, and peach as separate classes and merges them when choosing the grip. Apple stays at class 8 and bath_pouf at 9, followed by orange, lemon, lime, and peach. Mandarin and clementine count as orange. `build_v6.py <name> --fruits apple` gives an apple-only set with the old 10 classes, as in `v6_1_apple_only` (12,676 train, 1,709 val). That set keeps 400 photos of the other fruit as negatives and contains no orange labels.
- New sources: 5,336 Open Images V7 photos with human boxes (CC BY 2.0) for modern phones, cans, bottles, books, spoons, forks, and fruit. Hand-held photos were chosen first. Photos with group boxes, drawings, or unlabelled lookalikes were excluded. An Open Images photographer's photos stay in one split. The build also adds 904 COCO photos with LVIS lemon, lime, and peach boxes. COCO orange boxes were added to every COCO photo.
- Content checks use CLIP ViT-L/14 on each box crop. Thresholds were set by eye from contact sheets. One failing box removes the whole photo.
  - Smartphone: COCO and Open Images photos are Flickr images from roughly 2008 to 2016. A phone from these sources must score at least 0.75 as a modern smartphone. Elsewhere, a phone that scores at least 0.75 as an older phone is removed. These checks removed 2,837 photos with flip phones, keypad phones, BlackBerrys, cordless handsets, iPods, or wallets.
  - Pencils, keys, wallets, cans, books, and bottles: 111 photos were removed where a box showed a pen or marker, keyboard or sneaker, backpack, jar or gas bottle, cereal box, or candle.
  - Fruit: 372 photos with clear slices or wedges were removed. CLIP cannot reliably separate whole from cut fruit at lower scores, so some halves remain.
  - The v4 backgrounds include 17 orange photos. The multi-fruit build drops them as unlabelled, and the apple-only build keeps them as negatives.
- Other quarantines: 1,654 photos where a YOLO26x teacher, or the v5_0 model for keys, wallets, pencils, and cans, saw an unlabelled object; 1,246 for image-quality rules; and 434 duplicates. `check_leak.py` found 0 cross-split pairs within 45 bits for both builds. One train/val pair from the same photographer session at 42 bits prompted grouping by photographer.
- Pencil remains weak, with 175 train and 20 val images. Open Images has only 319 human pencil, key, and wallet tags. The rest of the Commons pencil category yielded no usable boxes. Physical head and palm captures are still the main gap.
- The camera code (`pipeline_logic.py`) maps names to grips. It ignores unknown class names, so it needs aliases for orange, lemon, lime, and peach as POWER_SPHERE before a v6 multi-fruit model is used. It currently says orange is deliberately absent. Using the apple-only build needs no code change.
- The v6_1 model, a yolo26n trained on `v6_1_fruits` with repeat-factor sampling, stopped early at epoch 52; its best epoch was 32. Run: `runs/v6_1_yolo26n`.
- v6_1 then served as a round-fruit teacher (tag `v61`, with `audit_fruit_teacher.py`). It found oranges in v4 apple photos that were never labelled, because v4 knew only apple. It also found whole fruit left unboxed in COCO and Open Images piles.
  - A photo is removed when it has an unlabelled fruit detection with conf ≥ 0.5 that CLIP calls whole (p_whole ≥ 0.4). For v4 photos, any detection with conf ≥ 0.4 counts.
  - Below a p_whole of 0.4, most hits were peppers, onions, pears, melons or cut fruit.
  - The resulting builds are `v6_2_fruits` (13,247 train, 1,853 val, pinned to v6_1) and `v6_2_apple_only` (12,668 train, 1,706 val). Both have 0 leak pairs and both have rfs written.
- Same-method AP50 (`compare_models.py --merge-fruit`, round fruit = one class); full results in `runs/compare_v6_1.txt` and `runs/compare_v6_2val.txt`:

  | Val set | v4 | v5_0 | v5_2 | v6_1 |
  | --- | --- | --- | --- | --- |
  | v6_2 val, 1,853 images | 0.242 | 0.503 | 0.487 | **0.552** |
  | same, objects ≥ 1% of image | 0.302 | 0.587 | 0.566 | **0.641** |
  | v4 val without the 8 unlabelled-citrus photos, 35 images | 0.480 | 0.571 | 0.533 | **0.609** |

  - v6_1 near-range results by class: smartphone 0.91, can 0.87, wallet 0.80, bottle 0.73, round fruit 0.68 (v5 models 0.44), utensil 0.67, key 0.63, book 0.43, pencil 0.04.
  - On the original 43-image v4 val, v6_1's round fruit drops to 0.60, because its correct orange detections count as false positives there.
  - These are public-photo scores, not the thesis 90% tabletop test. That test needs the team's own head- and palm-camera captures.

## 2026-12-02 — v5 expanded dataset and GPU training

- The `disambiguation/dataset_tools/v5/` pipeline (see its README) builds the expanded sets in `disambiguation/dataset_thesis/build/`. All downloads, caches and builds are Git-ignored. `v5_0_expanded` has 9,466 train and 1,333 val images. `v5_1_pencil` adds 89 reviewed Wikimedia Commons pencil photos. `v5_2_keys` merges touching key boxes into one bunch box and drops 42 ORBIT frames whose key box includes the lanyard. Later builds pin every earlier image to its earlier split. The v4_1 photos keep their reviewed labels and splits.
- Sources: 2,428 legacy Roboflow (CC BY 4.0), 6,428 COCO 2017 with LVIS v1 boxes for key, wallet, pencil and can (Flickr CC licences, including NC/ND/SA), 1,115 ORBIT frames (CC BY 4.0), 415 VizWiz-FewShot, 409 v4_1, 89 Commons, and 3 Open Images. LVIS images with non-exhaustive labels for a target class were excluded. The NC/ND licences allow thesis training only: do not redistribute the built dataset.
- Quality gate: 2,486 candidates quarantined with reasons in `quarantine.jsonl`. These include 549 objects that a YOLO26x teacher saw but that were unlabelled, 345 near-identical duplicates, 290 low-resolution images, 289 blurred images, 286 images with unlabelled target classes, 209 with baked-in rotation, 166 extreme close-ups or cut-off targets, 143 with salt-and-pepper noise, and 43 near duplicates of the reserved legacy test. The splits group images by COCO image, ORBIT participant and legacy source. `check_leak.py` found zero cross-split pairs within 45 of 256 bits for v5_0, v5_1 and v5_2. The reserved legacy `test/` remains untouched.

| Label | v4_1 train | v4_1 val | v5_2 train | v5_2 val |
| --- | ---: | ---: | ---: | ---: |
| key | 56 / 82 | 4 / 10 | 764 / 830 | 161 / 173 |
| wallet | 68 / 72 | 9 / 9 | 711 / 776 | 161 / 168 |
| bottle | 33 / 54 | 4 / 16 | 2,246 / 4,969 | 334 / 754 |
| can | 25 / 33 | 4 / 4 | 400 / 857 | 93 / 196 |
| book | 36 / 143 | 4 / 5 | 1,593 / 3,285 | 355 / 777 |
| smartphone | 41 / 45 | 5 / 5 | 1,996 / 2,494 | 273 / 347 |
| utensil | 46 / 61 | 6 / 10 | 1,820 / 2,887 | 388 / 698 |
| pencil | 22 / 41 | 3 / 11 | 201 / 450 | 30 / 83 |
| apple | 30 / 85 | 4 / 12 | 1,158 / 3,685 | 260 / 761 |

Cells show images / boxes. Bath pouf has zero examples. Spherical lid remains approved.

- Training used the RX 9070 XT with `.venv-rocm` (torch ROCm). Set `HIP_VISIBLE_DEVICES=1` because device 0 is the integrated Radeon and crashes. `MIOPEN_FIND_MODE=FAST` speeds training up. The yolo26n runs used 640 px, batch 16, patience 20 and repeat-factor sampling (`data_rfs.yaml`). Weights are in `disambiguation/dataset_thesis/runs/v5_*_yolo26n/`.
- Same-method scores from `v5/compare_models.py` (AP50, all at 640 px):

| Val set | Old combined | v4_1 | v5_0 | v5_2 |
| --- | ---: | ---: | ---: | ---: |
| v4_1 val, 43 images | 0.300 | 0.460 | 0.559 | 0.523 |
| v5_2 val, 1,316 images | 0.089 | 0.142 | 0.421 | 0.403 |
| v5_2 val without legacy, 1,222 images | 0.062 | 0.124 | 0.403 | 0.381 |
| v5_2 val, objects ≥ 1% of image | 0.131 | 0.212 | 0.539 | 0.507 |

- On near-range objects, v5_0 scores key 0.60, wallet 0.69, bottle 0.66, can 0.55, book 0.40, smartphone 0.61, utensil 0.65, pencil 0.09 and apple 0.61. v5_0 is the best checkpoint so far. The key-box merging in v5_2 did not improve key AP, and the gap from v5_0 is within run-to-run variation. v5_1 has not been fully trained.
- Limitations: pencil is still poor. Its 30 val images are mostly tiny pencils in COCO desk scenes, and a few LVIS "pencil" boxes mark pens. These are public photos, not head/palm camera captures, so deployment accuracy remains unmeasured. Next steps: capture reviewed physical sessions for pencil, key, wallet and book with `capture.py`, keep one session as a held-out test, and try `yolo26s` if the target hardware allows it. The 3 evaluation tests passed.

## 2026-12-02 — Dataset expansion guided by the camera demo

- The current local build is `disambiguation/dataset_thesis/build/v4_1_field_cases` with 366 training and 43 development validation images. It retains the previous 339 photos and labels in their original splits. This pass visually screened 226 candidates and exported 70 additions.
- Added patterned and zip wallets, genuine phones in folio cases, side-on and hand-held keys, oblique books, and desk clutter. Orange-only photos are reviewed backgrounds. Mixed scenes use apple boxes for visible apples. Five orange backgrounds from separate contributors are in development validation. Illuminated-keyboard backgrounds are in training. The old demo screenshots served as references and were excluded from the build.
- Training images by class increased for key 45 to 56, wallet 50 to 68, book 27 to 36, pencil 21 to 22, apple 27 to 30. All exported image/label pairs and 10 original checkpoints passed verification. Zero cross-split hash matches fell within 45 of 256 bits. The 9 pipeline suites and 3 evaluation tests passed.
- The dataset still needs recognition evaluation before anyone can establish accuracy. No training or physical testing took place. Spherical lid remains approved, and the provisional bath pouf class has zero examples.

## 2026-12-02 — Expanded dataset and reviewed lookalikes

- The current local build is `disambiguation/dataset_thesis/build/v3_1_expanded` with 308 train and 31 development validation images, up from 240 and 18. After visually screening 241 more candidates, the build added 48 VizWiz-FewShot photos, 18 ORBIT video frames, 7 Wikimedia Commons photos, and 8 legacy can photos. ORBIT keeps one reviewed frame per clip and groups contributors across splits.
- Training images containing key increased from 39 to 45, wallet from 36 to 50, pencil from 16 to 21, and can from 15 to 25. Multi-class scenes increased from 10 to 15. Six reviewed training backgrounds contain confusing lookalikes such as pens, printed objects, and phone-like devices. The latest source and quarantine manifests record review decisions.
- All 339 image/label pairs and 10 checkpoint hashes passed verification. The independent 256-bit check found zero train/validation pairs within 45 bits. The 109 reserved legacy test images remained outside the build. The 9 pipeline suites and 3 evaluation tests passed.
- Validation contains 2 key, 6 wallet, and 3 pencil images. It is a development split and remains too small to establish dependable per-class accuracy. No camera testing or training was performed. Spherical lid remains approved. The provisional bath pouf class has zero examples.

## 2026-12-02 — Curated computer vision dataset

- Built local YOLO dataset `disambiguation/dataset_thesis/build/v2_2_curated` with 240 training and 18 development validation images. The automated audit decoded 12,120 legacy dataset images after Git LFS checkout. In the old combined split, 330 of 1,058 validation images shared a source, exact image, or near-duplicate group with training.
- Visually screened 584 candidates and kept 258, including 93 public additions from LVIS over COCO, Open Images V7, and Wikimedia Commons. The curated sample includes 10 multi-class scenes. The build records per-photo provenance, exclusions, and image/box counts in `sources.jsonl`, `quarantine.jsonl`, and `statistics.json`. Original photos, labels, and weights are preserved.
- Training shares grew for key (7.1% to 16.3%), wallet (8.0% to 15.0%), and pencil (0.7% to 6.7%). Absolute counts are lower because this is a smaller, screened development set. The build reuses the current utensil and apple mappings and reserves the provisional bath pouf class. The approved object list still includes spherical lid.

| Label | Legacy train | Legacy val | V2.2 train | V2.2 val |
| --- | ---: | ---: | ---: | ---: |
| key | 350 / 508 | 41 / 59 | 39 / 58 | 1 / 3 |
| wallet | 397 / 456 | 17 / 18 | 36 / 36 | 1 / 1 |
| bottle | 992 / 2,821 | 248 / 695 | 25 / 46 | 3 / 15 |
| can | 417 / 507 | 41 / 52 | 15 / 20 | 3 / 3 |
| book | 859 / 1,045 | 202 / 267 | 23 / 125 | 2 / 2 |
| smartphone | 1,265 / 1,433 | 296 / 338 | 29 / 32 | 2 / 2 |
| utensil | 397 / 417 | 145 / 153 | 41 / 56 | 4 / 8 |
| pencil | 36 / 129 | 9 / 31 | 16 / 31 | 2 / 14 |
| apple | 192 / 650 | 54 / 149 | 24 / 84 | 2 / 4 |
| bath_pouf | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Cells show images containing the class / boxes. The split totals are 4,946 train and 1,058 validation before, and 240 train and 18 validation after.

- The build reserved 109 legacy test images and excluded 172 linked records. No reviewed physical head/palm test captures were available. The cross-split check found zero validation images within 45 of 256 hash bits of any training image. All 258 image/label pairs and 10 original checkpoints passed verification. The 9 pipeline suites and 3 evaluation tests passed.
- Deployment accuracy is still unmeasured. Eighteen public validation images provide a development check. More independent physical sessions and broader can, key, wallet, and pencil coverage are needed. Bath pouf has zero examples, and 48 local LVIS photos still need named photographer credits before redistribution. Training was deferred.

## 2026-12-02 — Computer vision review

- Camera grip confirmation now uses fresh detections. A stale head lock can still be displayed, but it cannot issue or prolong a grip on its own. Dataset export and the camera controls now share one class order. The approved objects, grip mapping and checkpoints are unchanged.
- Dataset builds keep reviewed test captures and their near-duplicate groups out of train and validation. A build stops if a group spans reviewed train and validation sessions. Auto-labeling preserves reviewed records and human labels when prediction cache entries are missing. The legacy builder protects existing output and groups filename variants from the same source image.
- Evaluation uses one-to-one confusion matching, 101-point interpolated AP50, and instance-level target scoring at the live confidence gate. Undefined metrics are reported as such, and target selection has its own CSV. Recompute earlier figures before comparing results across evaluator versions.

### Verification and remaining work

All 9 pipeline suites and 3 evaluation regression tests passed. Temporary fixtures exercised stale detections, duplicate isolation, label retention, legacy polygon conversion, and CPU evaluation with the original combined detector and both thesis baselines. All 10 local Git LFS checkpoints matched their recorded hashes and sizes.

A live two-camera test, the bath pouf grip-angle measurement, and evaluation on reviewed held-out captures remain open. The synthetic fixtures check behavior and report generation. Public validation results remain exploratory. No dataset was rebuilt in place and no model was retrained.

## 2026-12-02 — Dataset tools and baseline models

Merged the latest computer vision updates from `feat/multi-object-disambiguation` (`97ec097c`) into the dual-camera integration. The existing detector, trained weights, Pixabay downloader, and labeled datasets are preserved.

- The thesis dataset still has 10 classes. Fork and spoon now share the utensil class, and bath pouf has its own class. Both legacy fork and spoon detections map to the same grip and agree across cameras. The bath pouf servo angle is provisional.
- Added tools for sourcing, capturing, labeling, reviewing, building, auditing, and evaluating the thesis dataset. Fixed the Roboflow import and count paths for this checkout and corrected how the evaluator finds labels. Raw Pixabay downloads and generated thesis data stay in separate folders.
- Added the YOLO26n and YOLO26s thesis baseline checkpoints. Choose either with `--weights` using the commands in [the camera README](disambiguation/README.md). The existing combined detector remains the default.

### Verification

- All 9 pipeline test suites passed. The changed Python files compiled, and the live-camera help command showed the new weight option.
- All 10 Git LFS weight files matched their recorded hashes and sizes. Both baselines and the existing combined detector loaded and ran CPU inference on a synthetic frame. The baseline class order matched the dataset tools.
- A temporary sample passed the dataset import, source count, label export, and evaluation label-loading checks.

### Remaining checks

Run a live two-camera test and measure the bath pouf grip angle. Full dataset builds and accuracy comparisons still need the source images, annotations, and held-out samples. No training was run.

## 2026-12-02 — Dual-camera integration

Merged main (`eef1e212`) with `feat/multi-object-disambiguation` (`cf2ac345`). The dual-camera pipeline and its test harness are in `disambiguation/`. The merge also includes the Pixabay downloader and dataset cleanup from main. The model weights and class list are unchanged.

`image_finder.py` saves raw, unlabeled downloads under `images/`, separate from the labeled `dataset_*/` folders. Three sample downloads are already tracked. Git ignores new downloads in that folder.

### Verification

- All 9 unit and simulation test suites passed on Windows with Python 3.12.
- All 8 tracked model weight files matched their Git LFS hashes and sizes.
- Live inference with two physical cameras is still to be tested. The labeled dataset images in the integration checkout are still LFS pointers.

Run `python disambiguation/test_pipeline_logic.py` from the repository root with NumPy and OpenCV installed. For a live test, check that `runs/detect/combined_yolo26n/weights/best.pt` is available locally and follow the setup in [the camera README](disambiguation/README.md).
