# Multi-Object Disambiguation & Dual-Camera Confirmation

Extension to `Prosthetic_YOLO26` for testing **multi-object spatial disambiguation** and **Head + Palm cross-camera grip confirmation** without modifying the training pipeline or model weights on `main`.

## Files

- `pipeline_logic.py` — Core logic:
  - Name-based 10-object → 5-grip mapping (+ Grip 0 `STANDBY`), bound dynamically to `model.names`
  - Spatial disambiguation (Euclidean distance to optical center)
  - `TargetLock` anti-flicker hysteresis
  - 80% confidence threshold enforcement
  - Lightweight OpenCV palmar presence & alignment analyzer
  - `ConfirmationArbiter` (3-frame Head + Palm agreement, palm fallback, grip latching through final approach)
- `test_live_camera.py` — Interactive dual-camera test harness:
  - Live visual Camera Picker at startup (click or press camera number to assign Head and Palm cameras)
  - Auto-loads `runs/detect/v7_0_yolo26n/weights/best.pt` from the repo root (skips Git LFS pointer placeholders and falls back to COCO stand-in weights until real weights are pulled)
  - DUAL (head + palm) vs. SINGLE (head-only baseline) mode toggle
  - CSV benchmark logger (`[l]`) and MP4 window recorder (`[v]`)
- `test_pipeline_logic.py` — Unit and simulation tests (10 test suites) covering disambiguation, mapping, round-fruit merging, target lock, and confirmation arbitration.

## Quick Start

From the repository root (with your `.venv` activated):

```powershell
# 1. Run unit tests (no camera required)
python disambiguation/test_pipeline_logic.py

# 2. Run the live dual-camera disambiguation harness
python disambiguation/test_live_camera.py

# Optional: skip the camera picker by passing indices directly
python disambiguation/test_live_camera.py --head 1 --palm 2
```

### Weights Behavior

Use `--weights` to select either thesis baseline. From the repository root:

```powershell
python disambiguation/test_live_camera.py --weights runs/detect/v1_baseline_yolo26n/weights/best.pt
python disambiguation/test_live_camera.py --weights runs/detect/v1_baseline_yolo26s/weights/best.pt
```

The baselines use the updated thesis class order, including `utensil` and `bath_pouf`.
The default model is v7_0 (yolo26n trained on the v7 thesis-context dataset). It has 14 classes:
the 10 thesis objects plus `orange`, `lemon`, `lime` and `peach`. Those four and `apple` are one
object, "Round Fruit", with the Power Sphere grip, so an apple seen by the head camera and an
orange seen by the palm camera still agree. A model whose only fruit is `apple` shows "Apple".
The older combined detector's separate fork and spoon labels both map to the utensil grip.

`test_live_camera.py` automatically searches for custom weights in this order:
1. `<repo_root>/runs/detect/v7_0_yolo26n/weights/best.pt`
2. `<repo_root>/runs/detect/combined_yolo26n/weights/best.pt`
3. `disambiguation/best.pt`
4. `<repo_root>/best.pt`

If the file is a Git LFS pointer (not pulled via `git lfs pull`), it safely falls back to a COCO stand-in model (`yolo26s.pt` / `yolov8n.pt`) for testing.

## Controls

| Key | Action |
|---|---|
| `0`–`9` | Mock test (force thesis object 0–9) |
| `r` | Reset mock & release latched grip |
| `m` | Toggle `DUAL` (head + palm) / `SINGLE` (head-only baseline) |
| `c` | Re-open live Camera Picker |
| `s` | Swap Head and Palm cameras |
| `v` | Start / Stop MP4 recording (`disambiguation/recordings/`) |
| `d` | Toggle non-thesis object boxes |
| `l` | Start / Stop CSV latency & decision log (`disambiguation/benchmark_logs/`) |
| `q` | Quit |
