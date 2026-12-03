> Copied from the thesis folder on David's laptop (`C:\School\DLSU\Thesis Folder`). Paths below refer to that folder, where `pipeline_logic.py`, `test_live_camera.py` and `dataset_tools/` sit at the top level. In this repo they are in `disambiguation/`.

# CLAUDE.md — Thesis computer vision system

Context for Claude Code working in `C:\School\DLSU\Thesis Folder` (this laptop; the old D: desktop copy is no longer used). Read this before changing anything.

## The thesis in one paragraph

DLSU thesis **RIAL-3-2526-C2**: *Development of a Multimodal Prosthetic Hand System Utilizing Dual-Camera Computer Vision and 8-Channel sEMG for Real-Time Intent Recognition*. Group: Jerricho Briones, David Brian Dimapilis (the person you are working with), Norman Keith Gopico, Johnn Patrick Que. Adviser: Dr. Armie Pakzad. The **computer vision (CV) system picks the grip type**; the **EMG system (Myo armband) only decides open / close / rest** within that grip. This folder is the CV system. The group is in PRO2 (revising the paper to match the approved petition for change of objectives).

Objectives that the CV code serves:
- **SO1:** detect and recognize at least **10 household objects** in real time with **>= 90% recognition accuracy**.
- **SO3:** combine EMG and CV outputs to drive the 5 standard grips.
- **SO4:** **>= 80% grasp success with at least two objects in sight**. The CV evaluation reports only **correct target selection**; grasp success is measured later with the Model B hand.
- Real-time target used in the code: total frame latency <= 1000 ms.

Delimitations you must respect (the panel already rejected adding these):
- **2D detection only.** No depth, distance, size, 3D shape or orientation estimation. No depth sensors.
- Indoor, stable lighting. No hand-gesture recognition, no room mapping.
- Exactly **5 grips**: Medium Wrap, Lateral Pinch, Parallel Extension, Tripod Grasp, Power Sphere (+ Grip 0 STANDBY).

## Hardware

| Part | What it is |
|---|---|
| Head camera | Sony IMX323 USB camera, worn on the head. Its frame centre stands in for where the user is looking. A custom 3D-printed head mount is planned (not done). |
| Palm camera | **Now: Logitech webcam stand-in.** Final: Raspberry Pi Camera Module 3 **Wide** (not available yet), mounted below the hand looking along the palm. Every palm session is tagged with the actual camera (`palm_logitech`, later `palm_picam3w`). Palm accuracy must be rechecked on the Pi camera. |
| Computer | Windows laptop, RTX 4060 Laptop 8 GB, `.venv` with Python 3.13, ultralytics 8.4.220, torch 2.14.1+cu126, opencv-python 5.1. **Raspberry Pi 5 (4 GB) is not set up; skip Pi work for now.** Any 960 px latency test must be repeated on the Pi. |
| Hand | Switching (27 Nov 2026) from **Model A** (MG996R servos, abandoned) to **Model B**: stock Aero Hand Open with 7 Feetech HLS3606M servos and its own board (XIAO ESP32-S3), connected to the Pi by USB, inside a hollow printed forearm socket. |
| EMG | Myo armband (8 channels, Bluetooth). Johnn's classifier: LDA, classes open / close / rest. Repo: https://github.com/J-P-Q/EMG_Classifier. Not integrated yet. |

## Files in this folder

| File | Status |
|---|---|
| `pipeline_logic.py` | **Core logic, no camera I/O.** Keep it free of camera code so it stays unit-testable. |
| `test_live_camera.py` | **The only live app.** The desktop's newest version (label fix) was merged in on 2 Dec 2026. |
| `test_pipeline_logic.py` | Unit tests (10 suites). Run after **any** change to `pipeline_logic.py`; all must pass. |
| `dataset_tools/` | Dataset scripts, in pipeline order: `class_map.py` (classes, fine labels, paths) · `filter_oiv_train.py` · `count_public.py` · `fetch_public.py` (LVIS/COCO + Open Images) · `import_keith.py` · `capture.py` (own photos, head + palm) · `import_own.py` · `autolabel.py` (predict / calibrate / apply) · `review.py` (check boxes by hand) · `audit.py` (contact sheets) · `build_dataset.py` · `check_leak.py` · `train.py` · `evaluate.py`. `fetch_openverse.py` was tried and dropped (too noisy). Not yet run on real own photos: capture, import_own, review, evaluate's own_test. |
| `dataset_thesis/` | Dataset and annotation files. `own/` holds the group's photos. |
| `archive/` | `test_live_camera_desktop.py` (the desktop's `test_live_camera-2.py`). Don't edit. |
| `_backup_before_petition_classes/`, `_backup_before_confirmation/` | Older code. |
| `Thesis_compvision.py` | Legacy, **broken**. Don't use or copy from it. |
| `test_custom.py` | Old single-webcam YOLO test. Ignore. |
| `best.pt` | **Our v1 baseline yolo26s** (public + Keith data, no own photos), installed 2 Dec 2026. The live app loads it first. Delete or rename it to go back to the COCO stand-in. |
| `weights/` | Named copies: `v1_baseline_yolo26s.pt`, `v1_baseline_yolo26n.pt`. |
| `yolo26s.pt`, `yolov8n.pt` | COCO stand-in weights. |
| `Prosthetic_YOLO26/` | Clone of Keith's repo. Real files were pulled by Git LFS for `best.pt` (combined) and all source images **except `dataset_bottle` and `dataset_combined`** (still placeholders). Don't commit, push or delete. |
| `Prosthetic_YOLO26-main/` | Older download of the same repo, placeholders only. |
| `benchmark_logs/`, `recordings/` | CSV logs `[l]` and MP4s `[v]`. |

Run: `python test_live_camera.py` (camera picker: 1st click = head, 2nd = palm, `[n]` = no palm), or `--head 0 --palm 1` (`--palm -1` = no palm). `--weights path/to/file.pt` uses a specific model instead of the default search. In the repo, our v1 models are `runs/detect/v1_baseline_yolo26s/weights/best.pt` and `..._yolo26n/...`; the default search starts with `runs/detect/v7_0_yolo26n/weights/best.pt` (v7_0, 14 classes, added 3 Dec 2026).

Live keys: `[0-9]` mock-force an object · `[r]` reset + release held grip · `[m]` DUAL / SINGLE · `[c]` change cameras · `[s]` swap head/palm · `[v]` record video · `[d]` show non-thesis detections · `[l]` CSV log · `[q]` quit.

## Objects and grips (final, decided by David 2 Dec 2026)

Grips are looked up **by class name** (`GRIP_SPECS`) and bound to the model's class IDs at runtime with `configure_grip_mapping(model.names)`. Never hard-code class IDs.

| Model class | Object | Grip ID | Grip | servo_angle |
|---|---|---|---|---|
| key | Keys | 5 | LATERAL_PINCH | 30 |
| wallet | Wallet | 5 | LATERAL_PINCH | 60 |
| bottle | Bottle | 3 | MEDIUM_WRAP | 130 |
| can | Can | 3 | MEDIUM_WRAP | 110 |
| book | Book | 2 | PARALLEL_EXTENSION | 55 |
| smartphone | Smartphone (tablet/iPad merged) | 2 | PARALLEL_EXTENSION | 50 |
| utensil | Spoon/Fork, **one** class | 4 | TRIPOD_GRASP | 35 |
| pencil | Pencil (pens = hard negatives) | 4 | TRIPOD_GRASP | 40 |
| apple (+ orange, lemon, lime, peach in v7_0) | Round fruit. A model with several fruit kinds merges them into one object, "Round Fruit"; a model with only `apple` shows "Apple". Added 3 Dec 2026 (v7_0); confirm with the group before the paper states it. | 1 | POWER_SPHERE | 115 |
| bath_pouf | Bath Pouf (replaces spherical lid) | 1 | POWER_SPHERE | 115 (placeholder) |

- Aliases (`CLASS_NAME_ALIASES`): keys, cell phone, tablet, iPad, fork, spoon, bath pouf, shower puff, shower pouf, loofah, bath sponge.
- **Merged IDs:** several model classes can be one object (COCO fork 42 and spoon 44). `filter_grip_detections` rewrites IDs through `CANONICAL_CLASS_ID`; always pass detections through it before the lock / agreement logic.
- Fine labels (fork, spoon, phone, tablet, orange, pen ...) stay on disk in `dataset_tools/class_map.py` and are merged only at export.
- The petition said "spherical lid" and "round fruit". Dr. Pakzad should be told about the bath pouf before the paper states it.

## How the decision works (DUAL mode)

1. **Head camera** runs YOLO, keeps only thesis objects, and picks the detection **closest to the frame centre** (`select_target_object`). `TargetLock` stops flicker: a different object must stay closest for 3 frames before the lock moves; a missed object is kept for 5 frames (stale). While the first lock forms, the pick is provisional (`locked=False`).
2. **Palm camera** runs a cheap OpenCV check every frame (`analyze_palmar_presence`) and YOLO when needed (`should_run_palmar_yolo`, `PALM_SCAN_STRIDE`).
3. **Per-frame rule** (`arbitrate_dual_camera`), 80% threshold:
   - head and palm >= 80%, same object -> `CONFIRMED_BOTH` (grip)
   - both >= 80%, different -> `MISMATCH` (STANDBY)
   - head >= 80%, palm not sure -> `AWAITING_PALM` (STANDBY)
   - head lost or < 80%, palm >= 80% -> `PALM_FALLBACK` (grip)
   - neither sure -> `LOW_CONFIDENCE` / `NO_TARGET` (STANDBY)
4. **Over time** (`ConfirmationArbiter`): grip issued after `CONFIRM_FRAMES = 3` agreeing frames, then **held** while there is evidence of the object. Released when the palm sees a different object for 3 frames, after `HOLD_SECONDS = 1.5` with no sign, or by `release()` (hook for EMG "open").
5. **SINGLE mode** = head-only baseline (`resolve_grip_command`).

**Group decisions. Do not change without asking David:** STANDBY until both cameras agree; the palm acts alone only when the head has no clear view; the 80% threshold; `AGREE_ON = "class"`.

Each decision is a dict with `grip_id`, `grip_type`, `servo_angle`, `target_name`, `confidence`, `class_id`, `status`, `source`, `grip_active`, `held`, `event`, `pending_grip_type`, `head_name/conf`, `palm_name/conf`, `palmar_assist`. The CSV log writes one row per frame.

## Dataset and weights (current work)

Sources: LVIS/COCO and Open Images (human-drawn boxes, only needed images), Keith's images (relabelled), CC-licensed images for scarce classes, and **the group's own photos**. Pixabay / `image_finder.py` is **not used** (images have no boxes; watermarked or unrelated results need hand cleaning).

Why Keith's 0.94 mAP50 is not trusted: 234 of 964 validation source names also appear in train; no training image has more than one class labelled; only 36 pencil training images; narrow keys and cans; white-background product shots for wallet and pencil; 15 epochs.

Distinct public + Keith images with usable (not tiny) boxes, 2 Dec 2026: bottle 15,382 · book 9,066 · smartphone 7,549 · utensil 5,932 · apple 2,512 · can 2,017 · wallet 549 · key 347 · **pencil 204 · bath_pouf 0**. Raw counts before quality cleaning.

Rules:
- Split by source/session, never by image. The test set is the group's own photos from another day and place, every box checked by a person, never used for tuning.
- Own-photo priority: test set, then key, wallet, pencil, can, bath_pouf (~300 images, 3+ poufs). Capture: `python dataset_tools/capture.py --session s1 --split train --background desk`.
- Hard negatives: orange, peach, pen, remote, mug, handbag, knife, ball, plush, flat kitchen sponge, scrunchie.
- Train yolo26s (head) and yolo26n (palm/Pi candidate). The result goes to `best.pt` in this folder; the loader picks it first.
- Report per-class accuracy, the share of correct detections at >= 0.80 confidence, and correct target selection.
- Download cap ~15 GB. Keep licence and author per public image.

## Status (2 Dec 2026)

- Logic, tests and live app updated to the final object list; unit tests pass. The live app has not yet been re-run with cameras after the merge.
- v1 baseline trained (MuSGD lr0 0.001; yolo26s best epoch 34 of 54, val mAP50 0.505; yolo26n best epoch 31, 0.475). Installed as `best.pt`. Full results: `dataset_thesis/eval_v1.txt`.
- Recognition on the Open Images val photos (not seen by COCO pretraining), ours_s / COCO stand-in / Keith: bottle .65/.72/.17 · can .91/–/.08 · book .62/.51/.11 · smartphone .83/.59/.53 · utensil .65/.69/.07 · apple .68/.53/.67. Correct target selection 165/180 vs 113/180 vs 60/180.
- On all 817 val photos, key .07, wallet .25, pencil .12 (only 31/16/52 boxes): these classes do not work yet. bath_pouf has no data. **No class reaches 90%; no SO1 claim** until the own-photo test set exists.
- Next: own photos (test set first), review, Stage B fine-tune (lr0 0.0002), evaluate on own_test. Not built yet: bath_pouf visual prompts, watermark flags in audit, per-camera weights, copy-paste augmentation.
- Keith's wallet set contains stock-photo watermarks (Depositphotos/Adobe): check licences before the paper. Open Images author fields are blank (licence CC BY 2.0 by URL).

## TODO

1. Custom weights: baseline done; own photos, review, Stage B fine-tune, evaluate on own_test (current work).
2. Evaluation logging for SO1 and target selection per trial.
3. Raspberry Pi 5 port (later): `picamera2`, NCNN export, `PALM_SCAN_STRIDE` 2-3, latency check.
4. Lighter palm model (planned): needs one mapping per model and agreement by object name; today both cameras share one model and one `GRIP_MAPPING`.
5. Hand output for Model B: 7 servo positions per grip over USB; check the Aero Hand Open software first. `servo_angle` is a Model A placeholder.
6. EMG integration: EMG "close" actuates the held grip; EMG "open" calls `arbiter.release("EMG_OPEN")`.
7. Housekeeping: retire `Thesis_compvision.py`.
8. Hardware: 3D-printed head mount for the IMX323 (its position defines "centre of the frame").

## How to work here

- David is a student; explain changes in plain language and keep diffs focused. Ask before big refactors or anything that changes the thesis rules above.
- Run `python test_pipeline_logic.py` after editing `pipeline_logic.py`, and add tests for new logic there.
- Test live changes with `python test_live_camera.py` and real cameras; there is no automated test for the live app.
- Keep the head + palm philosophy and the delimitations (no depth / distance / size / orientation).
- Windows: cameras open with DirectShow (`cv2.CAP_DSHOW`) first.
- Don't commit API keys or large datasets/weights to Git without LFS set up.
