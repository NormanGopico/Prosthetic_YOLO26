# v5 dataset pipeline

Builds the expanded thesis dataset (`dataset_thesis/build/v5_*`) from public, licensed sources plus the
legacy and v4 photos. All downloads, caches, contact sheets and builds live in the Git-ignored work area
`disambiguation/dataset_thesis/curation_v5/` (override with `V5_WORK`). Run from this folder with the
ROCm venv (`..\..\..\.venv-rocm\Scripts\python.exe`), and set `HIP_VISIBLE_DEVICES=1` on the RX 9070 XT PC
(device 0 there is the integrated Radeon).

| Step | Script | Output (in the work area) |
| --- | --- | --- |
| COCO 2017 + LVIS v1 pool, then salient sample and download | `select_coco_lvis.py`, `pick_and_fetch_coco.py` | `candidates/coco_lvis.jsonl`, `coco_selected.jsonl` |
| Legacy Roboflow sets, one photo per source, reserved `test/` excluded | `import_legacy.py` | `candidates/legacy.jsonl` |
| Reviewed v4_1 photos, split kept | `import_v4.py` | `candidates/v4.jsonl` |
| ORBIT frames (range reads from the figshare zips) | `orbit_names.py`, `orbit_extract.py`, `httpzip.py` | `candidates/orbit.jsonl` |
| VizWiz-FewShot | `vizwiz_import.py` | `candidates/vizwiz.jsonl` |
| Open Images image-level tags, YOLOE proposals, visual review | `oiv_extra.py`, `oiv_propose1.py` | `candidates/oiv_extra.jsonl` |
| Wikimedia Commons pencils, model proposals, visual review | `commons_fetch.py` | `candidates/commons_extra.jsonl`, `review_commons_pencil.json` |
| Image quality metrics (noise, rotation fill, blur, dHash) | `quality.py`, `quality_noise.py` | `metrics.jsonl` |
| Teacher detections for missing-label checks | `teacher.py coco ../weights/yolo26x.pt ...` (also `old`, `v4`) | `preds_<tag>.jsonl` |
| Build, filters, grouped split, leak audit | `build_v5.py <name> --teachers coco,old,v4 --fold-conf 0.8 [--previous <build>]` | `build/<name>/` |
| Repeat-factor sampling list | `rfs.py <name>` | `build/<name>/train_rfs.txt`, `data_rfs.yaml` |
| Same-method model comparison | `compare_models.py <val dirs> --models name=path ... [--merge-fruit] [--min-area 0.01] [--imgsz 320]` | console table |
| Recognition rates at a working confidence (recall, precision, scenes with 2+ objects fully correct) | `recog.py <val dir> --models name=path ... [--imgsz 320] [--conf 0.25 0.5] [--min-area 0.01]` | console table |

v6 additions (round-fruit kinds trained separately, labels checked against what the box shows):

| Step | Script | Output (in the work area) |
| --- | --- | --- |
| COCO/LVIS fruit boxes (apple, orange incl. mandarin/clementine, lemon, lime, peach) | `fruit_coco_lvis.py`, `coco_fruit_pick.py` | `candidates/fruit_coco.jsonl`, `coco_fruit.jsonl` |
| Open Images human boxes (phones, cans, bottles, books, spoons/forks, fruit) | `oiv_boxes.py`, `oiv_boxed.py select/meta/fetch` | `raw/oiv/boxes_sel.csv`, `candidates/oiv_boxed.jsonl` |
| CLIP content checks per box (ViT-L/14, plain attention for ROCm) | `clipzs.py`, `audit_clip.py`, `audit_phone.py`, `audit_fruit.py` | `clip_audit.jsonl`, `phone_audit.jsonl`, `fruit_audit.jsonl` |
| Review sheets for setting the thresholds by eye | `review_clip.py`, `review_phone.py` | `sheets/clip_*.jpg`, `sheets/phone_*.jpg` |
| Missing round-fruit labels: v6_1 model as teacher, each detection checked by CLIP | `teacher.py v61 <v6_1 best.pt> <all candidate pools>`, `audit_fruit_teacher.py` | `preds_v61.jsonl`, `fruit_teacher_audit.jsonl` |
| v6 build (`--fruits apple` for an apple-only set) | `build_v6.py <name> --teachers coco,old,v4,v50,v61 --fold-conf 0.8 --previous v6_1_fruits` | `build/<name>/` |

v7 additions (thesis setting, weakest classes, all-class label checks):

| Step | Script | Output (in the work area) |
| --- | --- | --- |
| More near-range COCO photos and verified lookalike negatives (pens, knives, remotes, mugs, handbags, ...) | `coco_more_neg.py` | `candidates/coco_more.jsonl`, `coco_neg.jsonl` |
| Second Open Images pick (books, spoons/forks, bottles, cans) | `oiv_boxed2.py select/meta/fetch` | `candidates/oiv_boxed2.jsonl` |
| Objects365 v2 val, streamed per patch (academic use only, see PROJECT_NOTES.md) | `o365_val.py select/fetch` | `candidates/o365_raw.jsonl`, `images/o365/` |
| Objects365 v2 train patches with a near pen/pencil, key or wallet (batch 1: 16 richest patches; batch 2: the other 35; batch 3: photos a broken download left out; all merged into one pool). The build uses only its photos with a pencil | `o365_train.py index`, `select 16`, `fetch`, then `select 51 2`, `fetch 2`, `merge 2`, then `missing 3`, `fetch 3`, `merge 3` | `candidates/o365t_raw.jsonl`, `images/o365t/` |
| Objects365 pen/pencil boxes split by CLIP on square-padded crops (pencil from 0.75 / pen to 0.05 / unsure -> masked or dropped); the first, centre-crop scores stay in `o365_pencil_audit.jsonl` | `o365_pencil.py score/resolve <o365\|o365t>` | `o365_pencil_audit_lb.jsonl`, `candidates/o365.jsonl`, `o365t.jsonl` |
| Scene groups, stricter per-box checks, v6_1 detections checked by CLIP | `audit_v7.py scene/box/teacher` | `scene_audit.jsonl`, `clip_audit2.jsonl`, `teacher_crop_audit.jsonl` |
| v6_1 utensil, pencil and bottle detections checked again on square-padded crops (the build prefers these) | `audit_v7.py teacher_lb 0.45` | `teacher_crop_audit_lb.jsonl` |
| Bottle boxes that are shakers/pepper mills/spice jars; per-kind whole-vs-cut fruit check | `audit_shaker.py <pools>`, `audit_fruit2.py <pools>` | `shaker_audit.jsonl`, `fruit_audit2.jsonl` |
| Bottle wrong-object and shaker checks again on square-padded crops, keyed by box coordinates (the build prefers them for bottles) | `audit_bottle_lb.py [pools]` | `bottle_audit_lb.jsonl` |
| v7 build | `build_v7.py <name> --teachers coco,old,v4,v50,v61 --fold-conf 0.8 --previous v6_2_fruits --extra-quarantine ../../dataset_thesis/curation_v5/manual_quarantine_v7.jsonl` | `build/<name>/` |
| Sampling list with thesis-context weighting | `rfs.py <name> --context 1.5` | `build/<name>/train_rfs.txt`, `data_rfs.yaml` |

Builds are never overwritten. `--previous` pins every earlier image to its earlier split so validation stays
comparable between versions. Run `dataset_tools/check_leak.py <name>` afterwards as an independent check.
