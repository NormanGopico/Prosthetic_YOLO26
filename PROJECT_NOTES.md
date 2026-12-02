# Project notes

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
