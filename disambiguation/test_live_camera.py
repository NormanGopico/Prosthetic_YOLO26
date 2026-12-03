"""
Multimodal Prosthetic Hand System - Dual-Camera Computer Vision Subsystem
De La Salle University - Thesis Project

Architecture (Head Camera picks, Palm Camera confirms):
1. Weight loader: custom YOLO26n weights (v7_0 first), skips Git LFS placeholders,
   otherwise a COCO-pretrained stand-in (yolo26s.pt, then yolov8n.pt). Grips are
   bound to the loaded model's own class names (no hard-coded class IDs).
2. Head Context Camera: YOLO + spatial disambiguation (closest to center) +
   target lock, so the chosen object does not flicker between frames.
3. Palmar Camera: OpenCV presence check every frame + YOLO to confirm the
   head camera's target during the approach.
4. Head + Palm Confirmation (DUAL mode):
   - The hand stays in STANDBY (Grip 0) until both cameras agree on the object
     for 3 consecutive frames.
   - If the head camera has no clear view (target lost / < 80%), the palm
     camera decides on its own.
   - The confirmed grip is held through the final approach.
5. SINGLE mode ([m]) = head-only baseline for comparison.
6. Automated CSV benchmark + decision logger ([l]).
7. Keyboard mock testing ([0-9] force object, [r] reset / release grip).
8. Video recording of the window ([v]) to recordings/*.mp4 at real-time speed.
9. Clean overlay: only the 10 thesis objects are boxed ([d] shows the rest).
"""

import os
import csv
import math
import time
import argparse
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

from pipeline_logic import (
    MODEL_CLASS_ORDER,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CONF_THRESHOLD,
    YOLO_CONF,
    GRIP_MAPPING,
    configure_grip_mapping,
    grip_spec_for_name,
    filter_grip_detections,
    select_target_object,
    resolve_grip_command,
    analyze_palmar_presence,
    should_run_palmar_yolo,
    target_name,
    TargetLock,
    ConfirmationArbiter,
    STATUS_CONFIRMED,
    STATUS_CONFIRMED_BOTH,
    STATUS_PALM_FALLBACK,
    STATUS_CONFIRMING,
    STATUS_AWAITING_PALM,
    STATUS_MISMATCH,
    STATUS_LOW_CONFIDENCE,
    STATUS_UNKNOWN_CLASS,
    STATUS_MOCK,
)

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

HEAD_CAM_INDEX = 0      # Default Head Context Camera index (overridden by picker or --head)
WRIST_CAM_INDEX = 1     # Default Palmar Camera index (overridden by picker or --palm)
MAX_CAMERA_PROBE = 6    # Number of camera indices (0..N-1) to scan for connected cameras
CAMERA_BACKEND = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY

# Head + palm confirmation tuning
CONFIRM_FRAMES = 3           # agreeing frames needed before a grip is issued
MISMATCH_FRAMES = 3          # frames the palm must see another object before a held grip is dropped
HOLD_SECONDS = 1.5           # held grip is dropped after this long with no sign of the object
HEAD_LOCK_SWITCH_FRAMES = 3  # frames a new object must stay closest to center before the head lock moves
HEAD_LOCK_LOST_FRAMES = 5    # frames the head may miss its locked object before letting go
PALM_SCAN_STRIDE = 1         # palm YOLO every N frames while only scanning (set 2-3 on the Raspberry Pi)
AGREE_ON = "class"           # "class" = same object; "grip" = same grip type is enough

LOG_DIR = os.path.join(SCRIPT_DIR, "benchmark_logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Recording ([v]) - writes exactly what the window shows to an MP4, at real-time speed
REC_DIR = os.path.join(SCRIPT_DIR, "recordings")
REC_FPS = 20

# Display
SHOW_NON_THESIS = False      # [d] toggles boxes for objects outside the 10 (person, cup, chair, ...)

# Colors (BGR)
GREEN = (0, 220, 0)
CYAN = (255, 220, 0)
AMBER = (0, 190, 255)
ORANGE = (0, 140, 255)
RED = (0, 0, 255)
GRAY = (170, 170, 170)
WHITE = (240, 240, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==============================================================================
# 1. WEIGHT LOADER
# ==============================================================================
WEIGHT_CANDIDATES = [
    # v7_0: yolo26n on the v7 thesis-context dataset (14 classes; orange, lemon, lime and peach
    # are round fruit like the apple). Use --weights to try another model.
    os.path.join(REPO_ROOT, "runs", "detect", "v7_0_yolo26n", "weights", "best.pt"),
    os.path.join(REPO_ROOT, "runs", "detect", "combined_yolo26n", "weights", "best.pt"),
    os.path.join(SCRIPT_DIR, "best.pt"),
    os.path.join(REPO_ROOT, "best.pt"),
    os.path.join(SCRIPT_DIR, "Prosthetic_YOLO26-main", "runs", "detect",
                 "combined_yolo26n", "weights", "best.pt"),
]
# COCO-pretrained stand-ins used until the custom 10-class model is ready, tried in order.
# They know Bottle, Smartphone ("cell phone"), Book, Apple and Spoon/Fork - not Keys,
# Wallet, Can, Pencil or Bath Pouf. Ultralytics downloads "yolo26s.pt" (~20 MB) the first time.
# If FPS drops below ~10 on a laptop without a GPU, put "yolo26n.pt" first instead.
STAND_IN_MODELS = ["yolo26s.pt", os.path.join(SCRIPT_DIR, "yolov8n.pt")]


def is_lfs_pointer(path):
    """True if the file is a Git LFS placeholder (a few bytes of text, not real weights)."""
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def pick_weights(explicit=None):
    """Returns (path, is_custom). A --weights path wins; otherwise the first real file in WEIGHT_CANDIDATES."""
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"[CRITICAL ERROR] --weights file not found: {explicit}")
        if is_lfs_pointer(explicit):
            raise SystemExit(f"[CRITICAL ERROR] --weights '{explicit}' is a Git LFS placeholder. Run 'git lfs pull' first.")
        return os.path.abspath(explicit), True
    for path in WEIGHT_CANDIDATES:
        if not os.path.exists(path):
            continue
        if is_lfs_pointer(path):
            print(f"[WARNING] '{os.path.relpath(path, SCRIPT_DIR)}' is a Git LFS placeholder, not real weights.")
            print("[WARNING]   Run 'git lfs pull' in the repo, or copy the real best.pt (~5 MB) here.")
            continue
        return path, True
    return None, False


def load_stand_in():
    """Loads the first COCO stand-in that works. Returns (model, weights_name)."""
    for weights in STAND_IN_MODELS:
        try:
            return YOLO(weights), weights
        except Exception as exc:  # download failed / file missing -> try the next one
            print(f"[WARNING] Could not load stand-in '{os.path.basename(weights)}': {exc}")
    raise SystemExit("[CRITICAL ERROR] No YOLO weights could be loaded.")


def custom_model_label(weights_path):
    parent = os.path.dirname(weights_path)
    run_name = os.path.basename(os.path.dirname(parent)) if os.path.basename(parent) == "weights" else ""
    return f"custom {run_name or os.path.basename(weights_path)}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multimodal Prosthetic Vision - Dual-Camera Pipeline"
    )
    parser.add_argument("--head", type=int, default=None,
                        help="Camera index for Head Context Camera (skips picker if set)")
    parser.add_argument("--palm", type=int, default=None,
                        help="Camera index for Palmar Camera (-1 for none)")
    parser.add_argument("--no-picker", action="store_true",
                        help="Skip the visual camera picker and use default/CLI indices")
    parser.add_argument("--max-cameras", type=int, default=MAX_CAMERA_PROBE,
                        help=f"Max camera indices to scan (default: {MAX_CAMERA_PROBE})")
    parser.add_argument("--weights", default=None,
                        help="Path to a .pt file to use instead of the default weight search")
    return parser.parse_args()


# ==============================================================================
# 2. CAMERA DISCOVERY & INTERACTIVE PICKER
# ==============================================================================
def set_opencv_log_silent(silent=True):
    """Best-effort silencing of OpenCV probing warnings while scanning indices."""
    try:
        logging_mod = getattr(cv2, "utils", None)
        if logging_mod and hasattr(logging_mod, "logging"):
            level = (logging_mod.logging.LOG_LEVEL_SILENT if silent
                     else logging_mod.logging.LOG_LEVEL_WARNING)
            logging_mod.logging.setLogLevel(level)
    except Exception:
        pass


def open_camera(index):
    """Open a camera index using the platform-appropriate backend."""
    cap = cv2.VideoCapture(index, CAMERA_BACKEND)
    if not cap.isOpened() and CAMERA_BACKEND != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_ANY)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


def discover_cameras(max_index=MAX_CAMERA_PROBE):
    """
    Probe camera indices 0..max_index-1 and return a dict {index: VideoCapture}
    for all cameras that open and deliver frames.
    """
    print(f"[INFO] Scanning for connected cameras (indices 0..{max_index - 1})...")
    set_opencv_log_silent(True)
    found = {}
    consecutive_misses = 0
    try:
        for idx in range(max_index):
            cap = open_camera(idx)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    found[idx] = cap
                    consecutive_misses = 0
                    print(f"  -> Found Camera [{idx}] ({w}x{h}, backend={cap.getBackendName()})")
                    continue
            cap.release()
            consecutive_misses += 1
            if found and consecutive_misses >= 2:
                break
    finally:
        set_opencv_log_silent(False)
    return found


def select_cameras_visual(max_index=MAX_CAMERA_PROBE, allow_cancel=False):
    """
    Show a live preview grid of all connected cameras and let the user pick
    the Head camera and Palm camera by clicking a tile or pressing its number.

    Returns:
        (head_idx, cap_head, palm_idx, cap_wrist)
        or None if cancelled/quit.
    """
    cams = discover_cameras(max_index=max_index)
    indices = sorted(cams.keys())

    if not indices:
        print("[CRITICAL ERROR] No working cameras detected.")
        return None

    if len(indices) == 1:
        only_idx = indices[0]
        print(f"[INFO] Only 1 camera detected (Index {only_idx}). Using it as Head Camera (no Palm camera).")
        return only_idx, cams[only_idx], None, None

    win_name = "Select Cameras - Click or Press Camera Number"
    tile_w, tile_h = 400, 300
    cols = min(len(indices), 3)
    rows = math.ceil(len(indices) / cols)
    banner_h = 56
    footer_h = 34

    state = {
        "head": None,
        "palm": None,
        "done": False,
        "cancelled": False,
        "notice": "",
        "notice_until": 0.0,
    }

    def pick_index(cam_idx):
        if cam_idx not in cams:
            return
        if state["head"] is None:
            state["head"] = cam_idx
            state["notice"] = f"Head set to Camera [{cam_idx}]. Now pick Palm camera."
            state["notice_until"] = time.perf_counter() + 2.0
        else:
            if cam_idx == state["head"]:
                state["notice"] = f"Camera [{cam_idx}] is already HEAD. Pick a different camera (or press [n] for none)."
                state["notice_until"] = time.perf_counter() + 2.5
                return
            state["palm"] = cam_idx
            state["done"] = True

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_RBUTTONDOWN:
            state["head"] = None
            state["palm"] = None
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        grid_y = y - banner_h
        if grid_y < 0 or grid_y >= rows * tile_h:
            return
        col = x // tile_w
        row = grid_y // tile_h
        slot = row * cols + col
        if 0 <= slot < len(indices):
            pick_index(indices[slot])

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)

    print("\n--- CAMERA PICKER ---")
    print("  Click a live camera preview (or press its index number) to select:")
    print("  1st pick: HEAD CAMERA | 2nd pick: PALM CAMERA")
    print("  [n] No Palm camera  |  [Backspace / Right-Click] Re-pick Head  |  [q / Esc] Cancel\n")

    last_frames = {idx: np.zeros((tile_h, tile_w, 3), dtype=np.uint8) for idx in indices}

    try:
        while not state["done"] and not state["cancelled"]:
            tiles = []
            for idx in indices:
                ret, frame = cams[idx].read()
                if ret and frame is not None:
                    tile = cv2.resize(frame, (tile_w, tile_h))
                    last_frames[idx] = tile
                else:
                    tile = last_frames[idx].copy()

                tile = tile.copy()
                is_head = (state["head"] == idx)
                border_color = GREEN if is_head else (90, 90, 90)
                border_thick = 5 if is_head else 2
                cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), border_color, border_thick)

                label = f"CAMERA [{idx}]" + ("  -  HEAD" if is_head else "")
                cv2.rectangle(tile, (6, 6), (min(tile_w - 6, len(label) * 12 + 24), 38), (20, 20, 20), -1)
                cv2.putText(tile, label, (14, 29), FONT, 0.65,
                            GREEN if is_head else WHITE, 2, cv2.LINE_AA)
                tiles.append(tile)

            while len(tiles) < rows * cols:
                tiles.append(np.full((tile_h, tile_w, 3), 18, dtype=np.uint8))

            grid_rows = [
                cv2.hconcat(tiles[r * cols:(r + 1) * cols])
                for r in range(rows)
            ]
            grid = cv2.vconcat(grid_rows)
            full_w = grid.shape[1]

            banner = np.full((banner_h, full_w, 3), 24, dtype=np.uint8)
            if time.perf_counter() < state["notice_until"] and state["notice"]:
                b_text = state["notice"]
                b_color = AMBER
            elif state["head"] is None:
                b_text = f"STEP 1/2: Click or press [{indices[0]}-{indices[-1]}] for HEAD CAMERA"
                b_color = GREEN
            else:
                b_text = f"STEP 2/2: Click or press [{indices[0]}-{indices[-1]}] for PALM CAMERA (or [n] for none)"
                b_color = CYAN
            cv2.rectangle(banner, (0, 0), (10, banner_h), b_color, -1)
            put_text_fit(banner, b_text, (22, 36), full_w - 32, 0.72, b_color, 2)

            footer = np.full((footer_h, full_w, 3), 18, dtype=np.uint8)
            cancel_txt = "[Esc/q] Cancel" if allow_cancel else "[Esc/q] Quit"
            f_text = f"Click tile or press number  |  [Backspace / Right-Click] Re-pick Head  |  [n] Head-only  |  {cancel_txt}"
            put_text_fit(footer, f_text, (14, 22), full_w - 28, 0.48, GRAY, 1)

            canvas = cv2.vconcat([banner, grid, footer])
            cv2.imshow(win_name, canvas)

            key = cv2.waitKey(15) & 0xFF
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                state["cancelled"] = True
                break
            if key in (27, ord('q')):
                state["cancelled"] = True
                break
            elif key == 8:  # Backspace
                state["head"] = None
                state["palm"] = None
            elif key == ord('n') and state["head"] is not None:
                state["palm"] = None
                state["done"] = True
            elif ord('0') <= key <= ord('9'):
                pick_index(key - ord('0'))
    finally:
        try:
            cv2.destroyWindow(win_name)
        except cv2.error:
            pass

    if state["cancelled"] or state["head"] is None:
        for cap in cams.values():
            cap.release()
        return None

    head_idx = state["head"]
    palm_idx = state["palm"]
    for idx, cap in cams.items():
        if idx != head_idx and idx != palm_idx:
            cap.release()

    cap_head = cams[head_idx]
    cap_wrist = cams[palm_idx] if palm_idx is not None else None
    return head_idx, cap_head, palm_idx, cap_wrist


# ==============================================================================
# HELPERS
# ==============================================================================
def parse_raw_detections(result):
    """All detections as [x1, y1, x2, y2, conf, class_id] (thesis objects and others)."""
    dets = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append([x1, y1, x2, y2, float(box.conf[0]), int(box.cls[0])])
    return dets


def draw_label(img, text, x, y, color, scale=0.55, thickness=1, min_top=26):
    """
    Label on a filled background above (x, y). Near the top edge it moves inside the box,
    below the camera title strip (min_top), so the title never covers it.
    """
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    pad = 4
    top = y - th - base - 2 * pad
    if top < min_top:
        top = max(y + 2, min_top)
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    cv2.rectangle(img, (x, top), (x + tw + 2 * pad, top + th + base + 2 * pad), color, -1)
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luminance > 110 else (255, 255, 255)
    cv2.putText(img, text, (x + pad, top + th + pad), FONT, scale, text_color, thickness, cv2.LINE_AA)


def draw_detections(img, raw_dets, target, model_names, show_non_thesis):
    """Thin boxes for every other detected thesis object (and non-thesis ones if [d] is on)."""
    target_box = target["bbox"] if target is not None else None
    for x1, y1, x2, y2, conf, cls_id in raw_dets:
        box = (int(x1), int(y1), int(x2), int(y2))
        if box == target_box:
            continue  # the target gets its own bold box
        if cls_id in GRIP_MAPPING:
            cv2.rectangle(img, box[:2], box[2:], (200, 200, 200), 1)
            draw_label(img, f"{GRIP_MAPPING[cls_id]['name']} {conf * 100:.0f}%", box[0], box[1],
                       (90, 90, 90), scale=0.45)
        elif show_non_thesis:
            cv2.rectangle(img, box[:2], box[2:], (110, 110, 110), 1)
            draw_label(img, f"{model_names.get(cls_id, cls_id)} (not a thesis object)", box[0], box[1],
                       (60, 60, 60), scale=0.4)


def put_text_fit(img, text, org, max_width, scale, color, thickness):
    """putText that shrinks the font until the text fits max_width."""
    while scale > 0.35:
        (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        if w <= max_width:
            break
        scale -= 0.05
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def banner_for(cmd):
    st = cmd["status"]
    name = cmd.get("target_name", "None")
    grip = f"GRIP {cmd['grip_id']} {cmd['grip_type']}"
    held = "  [HELD]" if cmd.get("held") else ""
    if st == STATUS_MOCK:
        return f"[MOCK] {name} -> {grip}", ORANGE
    if st == STATUS_CONFIRMED_BOTH:
        return f"CONFIRMED BY HEAD + PALM: {name} -> {grip}{held}", GREEN
    if st == STATUS_PALM_FALLBACK:
        return f"PALM TAKEOVER (head view unclear): {name} -> {grip}{held}", CYAN
    if st == STATUS_CONFIRMED:
        return f"HEAD ONLY (single camera): {name} -> {grip}", WHITE
    if st == STATUS_CONFIRMING:
        k, n = cmd.get("confirm_progress", (0, CONFIRM_FRAMES))
        return f"CONFIRMING {name} ({k}/{n})  -  STANDBY", AMBER
    if st == STATUS_AWAITING_PALM:
        return f"HEAD LOCKED: {name}  -  waiting for palm to confirm  -  STANDBY", AMBER
    if st == STATUS_MISMATCH:
        return f"MISMATCH: head sees {cmd.get('head_name')}, palm sees {cmd.get('palm_name')}  -  STANDBY", RED
    if st == STATUS_LOW_CONFIDENCE:
        return f"LOW CONFIDENCE: {name} {cmd.get('confidence', 0) * 100:.0f}% < 80%  -  STANDBY", GRAY
    if st == STATUS_UNKNOWN_CLASS:
        return f"UNKNOWN OBJECT  -  STANDBY", GRAY
    return "NO TARGET  -  STANDBY", GRAY


def make_banner(width, text, color, height=40):
    strip = np.full((height, width, 3), 22, dtype=np.uint8)
    cv2.rectangle(strip, (0, 0), (10, height), color, -1)
    put_text_fit(strip, text, (22, 28), width - 32, 0.75, color, 2)
    return strip


def draw_target(img, target, label, color):
    x1, y1, x2, y2 = target["bbox"]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    cv2.circle(img, target["center"], 6, color, -1)
    draw_label(img, label, x1, y1, color, scale=0.6, thickness=2)


def view_title(img, text):
    cv2.rectangle(img, (0, 0), (len(text) * 9 + 16, 24), (22, 22, 22), -1)
    cv2.putText(img, text, (8, 17), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def main():
    args = parse_args()

    print("=" * 65)
    print("MULTIMODAL PROSTHETIC VISION - HEAD PICKS, PALM CONFIRMS")
    print("=" * 65)

    model_weights, is_custom = pick_weights(args.weights)
    if is_custom:
        print(f"[INFO] Loading custom weights: '{os.path.relpath(model_weights, SCRIPT_DIR)}'")
        model = YOLO(model_weights)
        model_label = custom_model_label(model_weights)
    else:
        print("[WARNING] Custom weights not found. Using a COCO-pretrained stand-in model.")
        model, model_weights = load_stand_in()
        model_label = f"{os.path.basename(model_weights)} (COCO stand-in)"
        print(f"[INFO] Stand-in model: {os.path.basename(model_weights)}")
    mapping_info = configure_grip_mapping(model.names)
    print(f"[INFO] YOLO model initialized. {mapping_info['mapped']} model classes mapped to grips.")
    if mapping_info["missing_objects"]:
        print(f"[WARNING] This model cannot detect: {', '.join(mapping_info['missing_objects'])}")
    if mapping_info["mapped"] == 0:
        print("[WARNING] No model class matches a thesis object - every frame will be STANDBY.")

    # ==========================================================================
    # CAMERA SELECTION / INITIALIZATION
    # ==========================================================================
    use_picker = (not args.no_picker) and (args.head is None) and (args.palm is None)
    if use_picker:
        picked = select_cameras_visual(max_index=args.max_cameras, allow_cancel=False)
        if picked is None:
            print("[INFO] Camera selection cancelled. Exiting.")
            return
        head_cam_index, cap_head, wrist_cam_index, cap_wrist = picked
        has_wrist_cam = cap_wrist is not None and cap_wrist.isOpened()
    else:
        head_cam_index = HEAD_CAM_INDEX if args.head is None else args.head
        wrist_cam_index = WRIST_CAM_INDEX if args.palm is None else (None if args.palm < 0 else args.palm)

        print(f"[INFO] Connecting to Head Context Camera (Index {head_cam_index})...")
        cap_head = open_camera(head_cam_index)
        if not cap_head.isOpened():
            print(f"[CRITICAL ERROR] Could not open Head Camera on index {head_cam_index}. Exiting.")
            return

        cap_wrist = None
        has_wrist_cam = False
        if wrist_cam_index is not None:
            print(f"[INFO] Connecting to Palmar Camera (Index {wrist_cam_index})...")
            cap_wrist = open_camera(wrist_cam_index)
            has_wrist_cam = cap_wrist.isOpened()

    if has_wrist_cam:
        print(f"[INFO] Cameras active -> HEAD: Index {head_cam_index} | PALM: Index {wrist_cam_index}")
    else:
        print(f"[INFO] Head Camera active -> Index {head_cam_index} (no Palmar camera selected/detected).")
        print("[WARNING] DUAL mode will stay in STANDBY unless the head camera loses sight (no palm to confirm).")

    # ==========================================================================
    # 3. RUNTIME STATE
    # ==========================================================================
    camera_mode = "DUAL"       # "DUAL" (head picks, palm confirms) or "SINGLE" (head-only baseline)
    is_logging = False
    log_file = None
    csv_writer = None
    current_log_path = ""
    frames_logged = 0

    mock_forced_name = None    # set via '0'-'9', reset via 'r'
    prev_frame_time = time.perf_counter()
    frame_index = 0

    head_lock = TargetLock(switch_frames=HEAD_LOCK_SWITCH_FRAMES, lost_frames=HEAD_LOCK_LOST_FRAMES)
    arbiter = ConfirmationArbiter(conf_threshold=CONF_THRESHOLD, confirm_frames=CONFIRM_FRAMES,
                                  mismatch_frames=MISMATCH_FRAMES, hold_seconds=HOLD_SECONDS,
                                  agree_on=AGREE_ON)
    palm_followup = False

    show_non_thesis = SHOW_NON_THESIS
    video_writer = None
    rec_path = ""
    rec_start = 0.0
    rec_frames_written = 0

    print("\n--- CONTROL BINDINGS ---")
    print("  [0-9] : Mock test, force object: " +
          ", ".join(f"{i}={grip_spec_for_name(n)['name']}" for i, n in enumerate(MODEL_CLASS_ORDER)))
    print("  [r]   : Reset mock + release held grip -> live tracking")
    print("  [m]   : Toggle DUAL (head + palm) / SINGLE (head-only baseline)")
    print("  [c]   : Change cameras (re-open live Camera Picker)")
    print("  [s]   : Swap Head and Palm cameras")
    print("  [v]   : Start / Stop video recording of the window (MP4 in recordings/)")
    print("  [d]   : Show / hide boxes for non-thesis objects (person, cup, ...)")
    print("  [l]   : Start / Stop CSV benchmark + decision logger")
    print("  [q]   : Quit application\n")

    main_win = "Multimodal Prosthetic Vision - Head Picks, Palm Confirms"

    # ==========================================================================
    # MAIN PROCESSING LOOP
    # ==========================================================================
    try:
        while True:
            t_frame_start = time.perf_counter()
            frame_index += 1

            # ------------------------------------------------------------------
            # A. Frame Acquisition
            # ------------------------------------------------------------------
            ret_head, frame_head = cap_head.read()
            if not ret_head:
                print("[ERROR] Failed to read frame from Head Camera. Exiting loop.")
                break
            frame_head = cv2.resize(frame_head, (FRAME_WIDTH, FRAME_HEIGHT))

            wrist_valid_frame = False
            if camera_mode == "DUAL" and has_wrist_cam and cap_wrist is not None:
                ret_wrist, frame_wrist = cap_wrist.read()
                if ret_wrist:
                    frame_wrist = cv2.resize(frame_wrist, (FRAME_WIDTH, FRAME_HEIGHT))
                    wrist_valid_frame = True
                else:
                    frame_wrist = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(frame_wrist, "PALM CAM READ ERROR", (170, 240), FONT, 0.6, RED, 2)
            else:
                frame_wrist = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                if camera_mode == "DUAL" and not has_wrist_cam:
                    cv2.putText(frame_wrist, "PALM CAMERA NOT CONNECTED", (150, 240), FONT, 0.6, GRAY, 2)

            # ------------------------------------------------------------------
            # B. Head Camera: YOLO + Spatial Disambiguation + Target Lock
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            res_head = model(frame_head, conf=YOLO_CONF, verbose=False)[0]
            t_head_infer_ms = (time.perf_counter() - t0) * 1000.0

            t_decision_start = time.perf_counter()
            head_raw = parse_raw_detections(res_head)
            head_detections = filter_grip_detections(head_raw)
            target_head = head_lock.update(head_detections, FRAME_WIDTH, FRAME_HEIGHT)

            # ------------------------------------------------------------------
            # C. Palmar Camera: OpenCV presence + YOLO confirmation
            # ------------------------------------------------------------------
            palmar_opencv_info = None
            target_wrist = None
            res_wrist = None
            wrist_raw = []
            palm_yolo_ran = False
            t_palm_infer_ms = 0.0

            if camera_mode == "DUAL":
                if wrist_valid_frame:
                    palmar_opencv_info = analyze_palmar_presence(frame_wrist)
                else:
                    palmar_opencv_info = {"object_present": False, "occupancy_ratio": 0.0,
                                          "roi_bbox": (144, 108, 496, 372), "centroid": None}

                if wrist_valid_frame and (palm_followup or should_run_palmar_yolo(
                        target_head, palmar_opencv_info["object_present"], frame_index,
                        PALM_SCAN_STRIDE, CONF_THRESHOLD)):
                    t1 = time.perf_counter()
                    res_wrist = model(frame_wrist, conf=YOLO_CONF, verbose=False)[0]
                    t_palm_infer_ms = (time.perf_counter() - t1) * 1000.0
                    palm_yolo_ran = True
                    wrist_raw = parse_raw_detections(res_wrist)
                    target_wrist = select_target_object(filter_grip_detections(wrist_raw), FRAME_WIDTH, FRAME_HEIGHT)
                # A candidate triggers fresh scans to confirm it on consecutive frames.
                palm_followup = target_wrist is not None and target_wrist["confidence"] >= CONF_THRESHOLD

            # ------------------------------------------------------------------
            # D. Decision
            # ------------------------------------------------------------------
            if mock_forced_name is not None:
                spec = grip_spec_for_name(mock_forced_name)
                resolved = {
                    "grip_id": spec["grip_id"], "grip_type": spec["grip_type"],
                    "servo_angle": spec["servo_angle"], "target_name": spec["name"],
                    "confidence": 1.0, "class_id": None, "status": STATUS_MOCK,
                    "source": "MOCK", "palmar_assist": "MOCK_ACTIVE",
                    "grip_active": True, "held": False, "event": "",
                }
            elif camera_mode == "SINGLE":
                resolved = resolve_grip_command(target_head, conf_threshold=CONF_THRESHOLD, source="HEAD_ONLY")
                resolved.update({"palmar_assist": "DISABLED", "held": False, "event": ""})
            else:
                resolved = arbiter.update(target_head, target_wrist, palmar_opencv_info)

            if resolved.get("event"):
                print(f"[EVENT] {resolved['event']}")

            t_decision_ms = (time.perf_counter() - t_decision_start) * 1000.0 - t_palm_infer_ms
            t_infer_ms = t_head_infer_ms + t_palm_infer_ms

            head_class_name = target_name(target_head) if target_head else "None"
            head_conf = float(target_head["confidence"]) if target_head else 0.0
            if target_wrist is not None:
                wrist_class_name = target_name(target_wrist)
                wrist_conf = float(target_wrist["confidence"])
            elif palmar_opencv_info is not None and palmar_opencv_info["object_present"]:
                wrist_class_name = "OpenCV_Present"
                wrist_conf = float(palmar_opencv_info["occupancy_ratio"])
            else:
                wrist_class_name = "None"
                wrist_conf = 0.0

            # ------------------------------------------------------------------
            # E. Latency
            # ------------------------------------------------------------------
            t_total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            curr_time = time.perf_counter()
            dt = curr_time - prev_frame_time
            fps = 1.0 / dt if dt > 0 else 0.0
            prev_frame_time = curr_time

            # ------------------------------------------------------------------
            # F. CSV Benchmark + Decision Logging
            # ------------------------------------------------------------------
            if is_logging and csv_writer is not None:
                csv_writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    camera_mode,
                    f"{t_infer_ms:.2f}",
                    f"{t_decision_ms:.3f}",
                    f"{t_total_ms:.2f}",
                    f"{fps:.1f}",
                    head_class_name,
                    f"{head_conf:.3f}",
                    int(bool(target_head and target_head.get("locked") and not target_head.get("stale"))),
                    wrist_class_name,
                    f"{wrist_conf:.3f}",
                    int(palm_yolo_ran),
                    resolved["status"],
                    int(bool(resolved.get("held"))),
                    resolved["grip_id"],
                    resolved["grip_type"],
                    resolved.get("event", ""),
                ])
                frames_logged += 1
                if frames_logged % 10 == 0:
                    log_file.flush()

            # ------------------------------------------------------------------
            # G. Visual Annotations
            # ------------------------------------------------------------------
            status = resolved["status"]
            annotated_head = frame_head.copy()
            draw_detections(annotated_head, head_raw, target_head if mock_forced_name is None else None,
                            model.names, show_non_thesis)
            cx, cy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
            cv2.drawMarker(annotated_head, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)

            if target_head is not None and mock_forced_name is None:
                if status in (STATUS_CONFIRMED_BOTH, STATUS_CONFIRMED) and resolved.get("class_id") == target_head["class_id"]:
                    head_color = GREEN
                elif status == STATUS_MISMATCH:
                    head_color = RED
                elif target_head["confidence"] >= CONF_THRESHOLD:
                    head_color = AMBER
                else:
                    head_color = GRAY
                if target_head.get("stale"):
                    tag = " (lost)"
                elif target_head.get("locked"):
                    tag = " LOCKED"
                else:
                    tag = " ..."
                cv2.line(annotated_head, (cx, cy), target_head["center"], (0, 255, 255), 1, cv2.LINE_AA)
                draw_target(annotated_head, target_head,
                            f"HEAD: {head_class_name} {head_conf * 100:.0f}%{tag}", head_color)
            view_title(annotated_head, f"HEAD CAMERA [Cam {head_cam_index}] - picks the target")

            if camera_mode == "DUAL":
                annotated_wrist = frame_wrist.copy()
                draw_detections(annotated_wrist, wrist_raw, target_wrist if mock_forced_name is None else None,
                                model.names, show_non_thesis)
                if palmar_opencv_info is not None:
                    rx1, ry1, rx2, ry2 = palmar_opencv_info["roi_bbox"]
                    present = palmar_opencv_info["object_present"]
                    roi_color = GREEN if present else (180, 180, 0)
                    cv2.rectangle(annotated_wrist, (rx1, ry1), (rx2, ry2), roi_color, 1)
                    if palmar_opencv_info["centroid"] is not None:
                        cv2.circle(annotated_wrist, palmar_opencv_info["centroid"], 5, GREEN, -1)
                cv2.drawMarker(annotated_wrist, (cx, cy), GREEN, cv2.MARKER_CROSS, 20, 1)

                if target_wrist is not None and mock_forced_name is None:
                    if status == STATUS_CONFIRMED_BOTH and resolved.get("class_id") == target_wrist["class_id"]:
                        palm_color = GREEN
                    elif status == STATUS_PALM_FALLBACK:
                        palm_color = CYAN
                    elif status == STATUS_MISMATCH or (resolved.get("held") and resolved.get("class_id") != target_wrist["class_id"]):
                        palm_color = RED
                    else:
                        palm_color = AMBER
                    draw_target(annotated_wrist, target_wrist,
                                f"PALM: {wrist_class_name} {wrist_conf * 100:.0f}%", palm_color)
                palm_label = f"Cam {wrist_cam_index}" if has_wrist_cam else "None"
                view_title(annotated_wrist, f"PALM CAMERA [{palm_label}] - confirms the target")
            else:
                annotated_wrist = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                cv2.putText(annotated_wrist, "SINGLE-CAMERA MODE", (165, 220), FONT, 0.8, (120, 120, 120), 2)
                cv2.putText(annotated_wrist, "Head-only baseline - no palm confirmation", (125, 260),
                            FONT, 0.55, (90, 90, 90), 1)

            feeds = cv2.hconcat([annotated_head, annotated_wrist])
            full_width = feeds.shape[1]

            # ------------------------------------------------------------------
            # H. Status Banner (top) + HUD (bottom)
            # ------------------------------------------------------------------
            banner_text, banner_color = banner_for(resolved)
            banner = make_banner(full_width, banner_text, banner_color)

            hud = np.full((80, full_width, 3), 20, dtype=np.uint8)
            latency_flag = "OK <= 1000ms" if t_total_ms <= 1000.0 else "EXCEEDED"
            put_text_fit(hud,
                         f"FPS: {fps:4.1f} | Infer: {t_infer_ms:5.1f}ms | Decision: {t_decision_ms:4.2f}ms | "
                         f"Total: {t_total_ms:5.1f}ms [{latency_flag}] | MODE: {camera_mode} | MODEL: {model_label}",
                         (15, 22), full_width - 185, 0.45, GREEN, 1)
            log_badge = f"CSV LOG ({frames_logged})" if is_logging else "CSV LOG: OFF ([l])"
            cv2.putText(hud, log_badge, (full_width - 150, 22), FONT, 0.45,
                        RED if is_logging else GRAY, 2 if is_logging else 1, cv2.LINE_AA)

            if resolved.get("grip_active"):
                out_text = (f"OUTPUT: GRIP {resolved['grip_id']} ({resolved['grip_type']}, {resolved['servo_angle']} deg)"
                            f" | TARGET: {resolved['target_name']} | SRC: {resolved['source']}")
                out_color = GREEN
            else:
                pending = resolved.get("pending_grip_type")
                out_text = "OUTPUT: GRIP 0 (STANDBY, 0 deg)" + (f" | pending: {pending}" if pending else "")
                out_color = AMBER if pending else GRAY
            cv2.putText(hud, out_text, (15, 46), FONT, 0.5, out_color, 2, cv2.LINE_AA)

            palm_src = "YOLO" if palm_yolo_ran else ("cached" if target_wrist is not None else "OpenCV")
            put_text_fit(
                hud,
                f"HEAD: {head_class_name} {head_conf * 100:.0f}% | PALM: {wrist_class_name} ({palm_src}) | "
                f"[r] Reset  [m] Mode  [c] Cameras  [s] Swap  [v] Video  [d] Others  [l] Log  [q] Quit",
                (15, 70), full_width - 30, 0.4, (200, 200, 200), 1,
            )

            combined_feed = cv2.vconcat([banner, feeds, hud])

            # ------------------------------------------------------------------
            # I. Display Window
            # ------------------------------------------------------------------
            if video_writer is not None:
                # Written before the REC badge is drawn, so the badge stays out of the video.
                # Frames are repeated as needed so the MP4 plays back in real time.
                due = int((time.perf_counter() - rec_start) * REC_FPS) + 1
                while rec_frames_written < due:
                    video_writer.write(combined_feed)
                    rec_frames_written += 1
                cv2.circle(combined_feed, (full_width - 120, 20), 7, RED, -1)
                cv2.putText(combined_feed, "REC VIDEO", (full_width - 105, 26), FONT, 0.5, RED, 2, cv2.LINE_AA)
            cv2.imshow(main_win, combined_feed)

            # ------------------------------------------------------------------
            # J. Keyboard Event Handling
            # ------------------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(main_win, cv2.WND_PROP_VISIBLE) < 1:
                print("\n[INFO] Window closed. Shutting down vision pipeline...")
                break
            if key == ord('q'):
                print("\n[INFO] 'q' pressed. Shutting down vision pipeline...")
                break
            elif ord('0') <= key <= ord('9'):
                arbiter.reset()
                mock_forced_name = MODEL_CLASS_ORDER[key - ord('0')]
                spec = grip_spec_for_name(mock_forced_name)
                print(f"[MOCK] Forcing {spec['name']} -> Grip {spec['grip_id']} ({spec['grip_type']})")
            elif key == ord('r'):
                mock_forced_name = None
                released = arbiter.release("RESET")
                head_lock.reset()
                palm_followup = False
                print("[MOCK] Reset to live tracking." + (f" {released}" if released else ""))
            elif key == ord('d'):
                show_non_thesis = not show_non_thesis
                print(f"[DISPLAY] Non-thesis objects {'shown' if show_non_thesis else 'hidden'}.")
            elif key == ord('v'):
                if video_writer is None:
                    os.makedirs(REC_DIR, exist_ok=True)
                    rec_path = os.path.join(REC_DIR, f"demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
                    h, w = combined_feed.shape[:2]
                    video_writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
                    if not video_writer.isOpened():
                        video_writer.release()
                        print(f"[RECORD] Could not open video writer for '{rec_path}'.")
                        video_writer = None
                    else:
                        rec_start = time.perf_counter()
                        rec_frames_written = 0
                        print(f"[RECORD] Video recording STARTED -> '{rec_path}'")
                else:
                    video_writer.release()
                    video_writer = None
                    print(f"[RECORD] Video recording STOPPED ({rec_frames_written / REC_FPS:.1f} s) -> '{rec_path}'")
            elif key == ord('m'):
                camera_mode = "SINGLE" if camera_mode == "DUAL" else "DUAL"
                arbiter.reset()
                palm_followup = False
                print(f"[MODE] Toggled Camera Mode -> {camera_mode}-CAMERA MODE")
            elif key == ord('s'):
                if has_wrist_cam and cap_wrist is not None:
                    cap_head, cap_wrist = cap_wrist, cap_head
                    head_cam_index, wrist_cam_index = wrist_cam_index, head_cam_index
                    head_lock.reset()
                    arbiter.reset()
                    palm_followup = False
                    print(f"[CAMERAS] Swapped -> HEAD: Index {head_cam_index} | PALM: Index {wrist_cam_index}")
                else:
                    print("[CAMERAS] Cannot swap: no Palmar camera connected.")
            elif key == ord('c'):
                print("[CAMERAS] Re-opening Camera Picker...")
                prev_head_idx, prev_wrist_idx = head_cam_index, wrist_cam_index
                cap_head.release()
                if cap_wrist is not None:
                    cap_wrist.release()
                picked = select_cameras_visual(max_index=args.max_cameras, allow_cancel=True)
                if video_writer is not None:
                    rec_start = time.perf_counter() - rec_frames_written / REC_FPS  # video pauses while picking
                if picked is not None:
                    head_cam_index, cap_head, wrist_cam_index, cap_wrist = picked
                    has_wrist_cam = cap_wrist is not None and cap_wrist.isOpened()
                    head_lock.reset()
                    arbiter.reset()
                    palm_followup = False
                    print(f"[CAMERAS] Updated -> HEAD: Index {head_cam_index} | PALM: {wrist_cam_index}")
                else:
                    print("[CAMERAS] Cancelled. Restoring previous cameras...")
                    cap_head = open_camera(prev_head_idx)
                    cap_wrist = open_camera(prev_wrist_idx) if prev_wrist_idx is not None else None
                    has_wrist_cam = cap_wrist is not None and cap_wrist.isOpened()
                    if not cap_head.isOpened():
                        print(f"[CRITICAL ERROR] Could not reopen Head Camera {prev_head_idx}. Exiting.")
                        break
            elif key == ord('l'):
                if not is_logging:
                    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                    current_log_path = os.path.join(LOG_DIR, f"latency_benchmark_{timestamp_file}.csv")
                    log_file = open(current_log_path, mode="w", newline="", encoding="utf-8")
                    csv_writer = csv.writer(log_file)
                    csv_writer.writerow([
                        "Timestamp", "Camera_Mode", "Infer_ms", "Decision_ms",
                        "Total_ms", "FPS", "Head_Class", "Head_Conf", "Head_Locked",
                        "Wrist_Class", "Wrist_Conf", "Palm_YOLO_Ran",
                        "Decision_Status", "Grip_Held", "Output_Grip_ID", "Output_Grip_Type", "Event"
                    ])
                    log_file.flush()
                    is_logging = True
                    frames_logged = 0
                    print(f"[LOGGER] Benchmark recording STARTED -> '{current_log_path}'")
                else:
                    is_logging = False
                    if log_file:
                        log_file.flush()
                        log_file.close()
                        log_file = None
                        csv_writer = None
                    print(f"[LOGGER] Benchmark recording STOPPED. Logged {frames_logged} frames to '{current_log_path}'")

    finally:
        if is_logging and log_file:
            log_file.flush()
            log_file.close()
            print(f"[LOGGER] Benchmark log safely closed on exit ({frames_logged} frames).")

        if video_writer is not None:
            video_writer.release()
            print(f"[RECORD] Video saved on exit -> '{rec_path}'")

        if cap_head is not None:
            cap_head.release()
        if cap_wrist is not None:
            cap_wrist.release()
        cv2.destroyAllWindows()
        print("[INFO] Cameras released, windows closed. Pipeline cleanly terminated.")


if __name__ == "__main__":
    main()