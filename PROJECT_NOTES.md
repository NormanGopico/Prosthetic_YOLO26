# Project notes

## 2026-12-02 — Dual-camera integration

Merged main (`eef1e212`) with `feat/multi-object-disambiguation` (`cf2ac345`). The dual-camera pipeline and its test harness are in `disambiguation/`. The merge also includes the Pixabay downloader and dataset cleanup from main. The model weights and class list are unchanged.

`image_finder.py` saves raw, unlabeled downloads under `images/`, separate from the labeled `dataset_*/` folders. Three sample downloads are already tracked. Git ignores new downloads in that folder.

### Verification

- All 9 unit and simulation test suites passed on Windows with Python 3.12.
- All 8 tracked model weight files matched their Git LFS hashes and sizes.
- Live inference with two physical cameras is still to be tested. The labeled dataset images in the integration checkout are still LFS pointers.

Run `python disambiguation/test_pipeline_logic.py` from the repository root with NumPy and OpenCV installed. For a live test, check that `runs/detect/combined_yolo26n/weights/best.pt` is available locally and follow the setup in [the camera README](disambiguation/README.md).
