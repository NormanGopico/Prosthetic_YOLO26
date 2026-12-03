"""
Multimodal Prosthetic Hand System - Computer Vision Pipeline Logic
De La Salle University - Thesis Project

This module implements:
1. Name-based 10-Object to 5-Grip Mapping (plus Grip 0 STANDBY fallback),
   bound to the loaded model's own class IDs at runtime
2. Spatial Disambiguation Algorithm (Optical Center Euclidean Distance)
3. Head Target Lock (frame-to-frame hysteresis so the chosen target does not flicker)
4. 80% Confidence Threshold Grip Command Resolution
5. Lightweight OpenCV Palmar Presence & Alignment Analyzer
6. Head + Palm Cross-Camera Confirmation
   - The hand stays in STANDBY until BOTH cameras agree on the same object
   - The palm camera takes over on its own ONLY when the head camera has no
     clear vantage point (head target lost or below 80%)
   - Once confirmed, the grip is held through the final approach, when the
     closing fingers block the palm camera's view
7. Frame-to-frame Latency Tracking Utilities
"""

import time
import math
import cv2
import numpy as np

from dataset_tools.class_map import CLASSES as MODEL_CLASS_ORDER

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONF_THRESHOLD = 0.80
YOLO_CONF = 0.45

# ==============================================================================
# 1. NAME-BASED 10-OBJECT TO 5-GRIP MAPPING (THESIS SPECIFICATION)
# ==============================================================================
# Grips are looked up by the object's NAME, never by a hard-coded class ID.
# The model's own class order (model.names) decides the IDs at runtime, so a
# retrained model with a different class order cannot silently send the wrong grip.
#
# Grip 0: STANDBY / NONE (conf < 0.80, no object, or cameras do not agree yet)
# Grip 1: POWER_SPHERE       - Round fruit (apple; orange, lemon, lime, peach), Bath pouf
# Grip 2: PARALLEL_EXTENSION - Book, Smartphone
# Grip 3: MEDIUM_WRAP        - Bottle, Can
# Grip 4: TRIPOD_GRASP       - Utensil (spoon or fork, one object), Pencil
# Grip 5: LATERAL_PINCH      - Keys, Wallet
#
# "object" marks kinds of one thesis object. The v7 multi-fruit model detects five
# round-fruit kinds; when a model has more than one of them they are merged into
# one object named "Round Fruit" (see configure_grip_mapping). A model that only
# knows "apple" (the apple-only build, v1, combined) still shows "Apple".
ROUND_FRUIT = "Round Fruit"

GRIP_SPECS = {
    "key":        {"name": "Keys",       "grip_id": 5, "grip_type": "LATERAL_PINCH",      "servo_angle": 30},
    "wallet":     {"name": "Wallet",     "grip_id": 5, "grip_type": "LATERAL_PINCH",      "servo_angle": 60},
    "bottle":     {"name": "Bottle",     "grip_id": 3, "grip_type": "MEDIUM_WRAP",        "servo_angle": 130},
    "can":        {"name": "Can",        "grip_id": 3, "grip_type": "MEDIUM_WRAP",        "servo_angle": 110},
    "book":       {"name": "Book",       "grip_id": 2, "grip_type": "PARALLEL_EXTENSION", "servo_angle": 55},
    "smartphone": {"name": "Smartphone", "grip_id": 2, "grip_type": "PARALLEL_EXTENSION", "servo_angle": 50},
    "utensil":    {"name": "Spoon/Fork", "grip_id": 4, "grip_type": "TRIPOD_GRASP",       "servo_angle": 35},
    "pencil":     {"name": "Pencil",     "grip_id": 4, "grip_type": "TRIPOD_GRASP",       "servo_angle": 40},
    "apple":      {"name": "Apple",      "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115, "object": ROUND_FRUIT},
    # The other round-fruit kinds use the apple's grip (servo_angle is a Model A placeholder)
    "orange":     {"name": "Orange",     "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115, "object": ROUND_FRUIT},
    "lemon":      {"name": "Lemon",      "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115, "object": ROUND_FRUIT},
    "lime":       {"name": "Lime",       "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115, "object": ROUND_FRUIT},
    "peach":      {"name": "Peach",      "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115, "object": ROUND_FRUIT},
    # servo_angle 115 for the bath pouf is a placeholder (not measured)
    "bath pouf":  {"name": "Bath Pouf",  "grip_id": 1, "grip_type": "POWER_SPHERE",       "servo_angle": 115},
}

# Other spellings that mean the same object. They also let the COCO stand-in
# ("cell phone", "fork", "spoon") and Keith's weights drive the new object list.
CLASS_NAME_ALIASES = {
    "keys": "key",
    "car key": "key",
    "cell phone": "smartphone",
    "cellphone": "smartphone",
    "phone": "smartphone",
    "mobile phone": "smartphone",
    "tablet": "smartphone",
    "tablet computer": "smartphone",
    "ipad": "smartphone",
    "fork": "utensil",
    "spoon": "utensil",
    "shower puff": "bath pouf",
    "shower pouf": "bath pouf",
    "loofah": "bath pouf",
    "bath sponge": "bath pouf",
}


def normalize_class_name(name):
    """Lower-case, trim, unify separators and resolve aliases."""
    key = str(name).strip().lower().replace("_", " ").replace("-", " ")
    return CLASS_NAME_ALIASES.get(key, key)


def grip_spec_for_name(name):
    """Returns a copy of the grip spec for an object name, or None."""
    spec = GRIP_SPECS.get(normalize_class_name(name))
    return dict(spec) if spec is not None else None


def build_grip_mapping(model_names):
    """
    Builds {class_id: grip_spec} from a model's class names.

    Parameters:
        model_names: dict {id: name} (Ultralytics model.names) or a list of names.

    Returns:
        (mapping, unmatched_names)
    """
    items = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
    mapping, unmatched = {}, []
    for cls_id, raw_name in items:
        spec = grip_spec_for_name(raw_name)
        if spec is None:
            unmatched.append(str(raw_name))
            continue
        mapping[int(cls_id)] = spec
    return mapping, unmatched


GRIP_MAPPING = {}

# {class_id: class_id that stands for the object}. Several model classes can be the
# same thesis object (COCO "fork" and "spoon" are both the utensil), so their IDs are
# merged before the target lock, the agreement check and the held grip compare IDs.
CANONICAL_CLASS_ID = {}


def build_canonical_ids(mapping):
    """Maps every class ID to the lowest ID that has the same thesis object name."""
    first_id, canonical = {}, {}
    for cls_id in sorted(mapping):
        canonical[cls_id] = first_id.setdefault(mapping[cls_id]["name"], cls_id)
    return canonical


def configure_grip_mapping(model_names):
    """
    Re-binds the module-wide GRIP_MAPPING (in place) to the loaded model's
    class IDs. Call this once right after loading the YOLO weights.

    Returns a summary dict:
        mapped           - number of model classes that have a grip
        missing_objects  - thesis objects the model cannot detect at all
        unmatched_count  - model classes with no grip (ignored by the pipeline)
    """
    mapping, unmatched = build_grip_mapping(model_names)
    # Several kinds of one thesis object (round fruit) in the same model become one
    # object: they share its name, so the IDs are merged below and the target lock,
    # the head/palm agreement and the display treat an apple and an orange alike.
    kinds = {}
    for spec in mapping.values():
        if "object" in spec:
            kinds.setdefault(spec["object"], set()).add(spec["name"])
    for spec in mapping.values():
        if len(kinds.get(spec.get("object"), ())) > 1:
            spec["name"] = spec["object"]
    GRIP_MAPPING.clear()
    GRIP_MAPPING.update(mapping)
    CANONICAL_CLASS_ID.clear()
    CANONICAL_CLASS_ID.update(build_canonical_ids(mapping))

    names = model_names.values() if isinstance(model_names, dict) else model_names
    covered = {normalize_class_name(n) for n in names}
    objects = {}  # thesis object -> GRIP_SPECS keys that stand for it
    for key, spec in GRIP_SPECS.items():
        objects.setdefault(spec.get("object", spec["name"]), []).append(key)
    missing = [obj for obj, keys in objects.items() if not covered.intersection(keys)]
    return {
        "mapped": len(mapping),
        "missing_objects": missing,
        "unmatched_count": len(unmatched),
    }


# Default binding = combined model class order
configure_grip_mapping(MODEL_CLASS_ORDER)

STANDBY_GRIP = {
    "grip_id": 0,
    "grip_type": "STANDBY",
    "servo_angle": 0,
    "target_name": "None",
    "confidence": 0.0,
    "class_id": None,
    "status": "STANDBY",
    "source": "NONE",
    "grip_active": False,
}

# Decision statuses
STATUS_CONFIRMED = "CONFIRMED"              # single-camera (head-only) grip
STATUS_CONFIRMED_BOTH = "CONFIRMED_BOTH"    # head and palm agree -> grip
STATUS_PALM_FALLBACK = "PALM_FALLBACK"      # head has no clear view, palm decides -> grip
STATUS_CONFIRMING = "CONFIRMING"            # agreement seen, waiting for N stable frames
STATUS_AWAITING_PALM = "AWAITING_PALM"      # head is sure, palm has not confirmed yet
STATUS_MISMATCH = "MISMATCH"                # head and palm see different objects
STATUS_LOW_CONFIDENCE = "LOW_CONFIDENCE"
STATUS_UNKNOWN_CLASS = "UNKNOWN_CLASS"
STATUS_NO_TARGET = "NO_TARGET"
STATUS_MOCK = "MOCK_OVERRIDE"

GRIP_ACTIVE_STATUSES = {STATUS_CONFIRMED, STATUS_CONFIRMED_BOTH, STATUS_PALM_FALLBACK, STATUS_MOCK}


def target_name(target):
    """Display name of a target dict (thesis object name when mapped)."""
    if target is None:
        return "None"
    cls_id = target.get("class_id")
    if cls_id in GRIP_MAPPING:
        return GRIP_MAPPING[cls_id]["name"]
    return f"Class_{cls_id}"


def filter_grip_detections(detections):
    """
    Keeps only detections whose class has a grip (drops e.g. COCO 'person') and
    merges class IDs that mean the same thesis object (COCO fork / spoon).
    """
    return [[*d[:5], CANONICAL_CLASS_ID[int(d[5])]] for d in detections if int(d[5]) in GRIP_MAPPING]


# ==============================================================================
# 2. SPATIAL DISAMBIGUATION ALGORITHM
# ==============================================================================
def select_target_object(detections, frame_width, frame_height):
    """
    Selects the primary target closest to the camera frame's optical center.
    Head camera: the center of the frame stands in for where the user is looking.
    Palm camera: the center of the frame is where the hand is pointing.

    Parameters:
        detections (list): [[x1, y1, x2, y2, conf, class_id], ...]
        frame_width (int), frame_height (int)

    Returns:
        dict {class_id, bbox, center, confidence, distance_to_center} or None
    """
    if not detections:
        return None

    center_x = frame_width / 2.0
    center_y = frame_height / 2.0

    best_target = None
    min_dist = float('inf')

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        box_cx = (x1 + x2) / 2.0
        box_cy = (y1 + y2) / 2.0

        dist = math.hypot(box_cx - center_x, box_cy - center_y)
        if dist < min_dist:
            min_dist = dist
            best_target = {
                "class_id": int(cls_id),
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "center": (int(box_cx), int(box_cy)),
                "confidence": float(conf),
                "distance_to_center": float(dist)
            }

    return best_target


# ==============================================================================
# 3. HEAD TARGET LOCK (ANTI-FLICKER HYSTERESIS)
# ==============================================================================
class TargetLock:
    """
    Keeps the disambiguated target steady across frames.

    - A new object must win the center-distance rule for `switch_frames`
      consecutive frames before the lock moves to it (stops flicker when two
      objects are about equally close to the center).
    - If the locked object is missed for up to `lost_frames` frames, the last
      known target is kept (marked stale) instead of dropping straight away.
    """

    def __init__(self, switch_frames=3, lost_frames=5):
        self.switch_frames = max(1, int(switch_frames))
        self.lost_frames = max(0, int(lost_frames))
        self.reset()

    def reset(self):
        self.locked = None
        self._challenger_cls = None
        self._challenger_count = 0
        self._miss_count = 0

    def _challenger_wins(self, cls_id):
        if cls_id == self._challenger_cls:
            self._challenger_count += 1
        else:
            self._challenger_cls = cls_id
            self._challenger_count = 1
        return self._challenger_count >= self.switch_frames

    def _clear_challenger(self):
        self._challenger_cls = None
        self._challenger_count = 0

    def _lock(self, target):
        self.locked = dict(target)
        self._miss_count = 0
        self._clear_challenger()

    def _output(self, stale):
        out = dict(self.locked)
        out["locked"] = True
        out["stale"] = bool(stale)
        out["frames_missing"] = self._miss_count
        return out

    def update(self, detections, frame_width, frame_height):
        """
        Returns the target dict with flags, or None when there is nothing to pick:
          locked=True               - steady lock
          locked=False              - provisional pick while the lock is being acquired
          stale=True                - locked object missed this frame (kept for lost_frames)
        """
        candidate = select_target_object(detections, frame_width, frame_height)

        # Nothing locked yet: a candidate must hold for switch_frames.
        # Until then it is returned as a provisional pick (locked=False), so the
        # head camera still counts as having a view and the palm cannot jump in early.
        if self.locked is None:
            if candidate is None:
                self._clear_challenger()
                return None
            if self._challenger_wins(candidate["class_id"]):
                self._lock(candidate)
                return self._output(stale=False)
            provisional = dict(candidate)
            provisional.update({"locked": False, "stale": False, "frames_missing": 0})
            return provisional

        locked_cls = self.locked["class_id"]
        same_class = [d for d in detections if int(d[5]) == locked_cls]

        if same_class:
            self.locked = select_target_object(same_class, frame_width, frame_height)
            self._miss_count = 0
            stale = False
        else:
            self._miss_count += 1
            stale = True
            if self._miss_count > self.lost_frames:
                self.reset()
                if candidate is None:
                    return None
                if self._challenger_wins(candidate["class_id"]):
                    self._lock(candidate)
                    return self._output(stale=False)
                provisional = dict(candidate)
                provisional.update({"locked": False, "stale": False, "frames_missing": 0})
                return provisional

        # A different object is now closest to center: switch only if it persists
        if candidate is not None and candidate["class_id"] != locked_cls:
            if self._challenger_wins(candidate["class_id"]):
                self._lock(candidate)
                return self._output(stale=False)
        else:
            self._clear_challenger()

        return self._output(stale)


# ==============================================================================
# 4. 80% CONFIDENCE THRESHOLD GRIP RESOLUTION RULE
# ==============================================================================
def resolve_grip_command(target, conf_threshold=CONF_THRESHOLD, source="HEAD_PRIMARY"):
    """
    Evaluates one target against the thesis 80% confidence requirement.
    Used directly for the single-camera (head-only) baseline.

    - target is None                -> Grip 0 (STANDBY), status NO_TARGET
    - confidence < 0.80             -> Grip 0 (STANDBY), status LOW_CONFIDENCE
    - confidence >= 0.80, mapped    -> Grip 1-5, status CONFIRMED
    - confidence >= 0.80, unmapped  -> Grip 0 (STANDBY), status UNKNOWN_CLASS
    """
    if target is None:
        cmd = dict(STANDBY_GRIP)
        cmd.update({"status": STATUS_NO_TARGET, "source": "NONE"})
        return cmd

    conf = float(target.get("confidence", 0.0))
    cls_id = target.get("class_id")

    if target.get("stale") or not math.isfinite(conf) or conf < conf_threshold:
        cmd = dict(STANDBY_GRIP)
        cmd.update({"target_name": target_name(target), "confidence": conf, "class_id": cls_id,
                    "status": STATUS_LOW_CONFIDENCE, "source": source})
        return cmd

    if cls_id in GRIP_MAPPING:
        mapping = GRIP_MAPPING[cls_id]
        return {
            "grip_id": mapping["grip_id"],
            "grip_type": mapping["grip_type"],
            "servo_angle": mapping["servo_angle"],
            "target_name": mapping["name"],
            "confidence": conf,
            "class_id": cls_id,
            "status": STATUS_CONFIRMED,
            "source": source,
            "grip_active": True,
        }

    cmd = dict(STANDBY_GRIP)
    cmd.update({"target_name": f"Unknown_{cls_id}", "confidence": conf, "class_id": cls_id,
                "status": STATUS_UNKNOWN_CLASS, "source": source})
    return cmd


# ==============================================================================
# 5. LIGHTWEIGHT OPENCV PALMAR ASSIST (PROXIMITY & ALIGNMENT)
# ==============================================================================
def analyze_palmar_presence(frame_wrist, roi_scale=0.55, edge_thresh=0.06):
    """
    Lightweight OpenCV check (< 1 ms) on the Palmar Camera feed: is a physical
    object present and centered within the palm's close-range grasping envelope?

    Returns:
        dict {object_present, occupancy_ratio, roi_bbox, centroid}
    """
    if frame_wrist is None or frame_wrist.size == 0:
        return {
            "object_present": False,
            "occupancy_ratio": 0.0,
            "roi_bbox": (0, 0, 0, 0),
            "centroid": None
        }

    h, w = frame_wrist.shape[:2]
    roi_w = int(w * roi_scale)
    roi_h = int(h * roi_scale)
    rx1 = (w - roi_w) // 2
    ry1 = (h - roi_h) // 2
    rx2 = rx1 + roi_w
    ry2 = ry1 + roi_h

    roi = frame_wrist[ry1:ry2, rx1:rx2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)

    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)

    non_zero = cv2.countNonZero(dilated)
    total_pixels = float(roi_w * roi_h)
    occupancy_ratio = non_zero / total_pixels if total_pixels > 0 else 0.0

    object_present = occupancy_ratio >= edge_thresh
    centroid = None

    if object_present:
        moments = cv2.moments(dilated)
        if moments["m00"] > 0:
            cx = int(moments["m10"] / moments["m00"]) + rx1
            cy = int(moments["m01"] / moments["m00"]) + ry1
            centroid = (cx, cy)
        else:
            centroid = (w // 2, h // 2)

    return {
        "object_present": bool(object_present),
        "occupancy_ratio": float(occupancy_ratio),
        "roi_bbox": (rx1, ry1, rx2, ry2),
        "centroid": centroid
    }


# ==============================================================================
# 6. HEAD + PALM CROSS-CAMERA CONFIRMATION
# ==============================================================================
def should_run_palmar_yolo(target_head, palmar_present, frame_index=0,
                           scan_stride=1, conf_threshold=CONF_THRESHOLD):
    """
    Decides whether to run YOLO on the palm camera this frame.

    - Head has no clear view (lost / < 80%)  -> every frame (palm may take over)
    - Object is in front of the palm         -> every frame (final approach)
    - Head is sure, object not near palm yet -> every `scan_stride` frames
      (raise scan_stride on the Raspberry Pi to save inference time)
    """
    if not _is_confident(target_head, conf_threshold):
        return True
    if palmar_present:
        return True
    return frame_index % max(1, int(scan_stride)) == 0


def _is_confident(target, conf_threshold):
    return (target is not None
            and not target.get("stale")
            and math.isfinite(float(target.get("confidence", 0.0)))
            and float(target.get("confidence", 0.0)) >= conf_threshold
            and target.get("class_id") in GRIP_MAPPING)


def targets_agree(target_a, target_b, agree_on="class"):
    """
    agree_on="class": same object (strict - keys vs a wallet is a mismatch).
    agree_on="grip" : same grip type is enough (keys vs a wallet agrees).
    Both cameras run the same model, so class IDs are directly comparable.
    """
    cls_a, cls_b = target_a.get("class_id"), target_b.get("class_id")
    if agree_on == "grip":
        return GRIP_MAPPING[cls_a]["grip_id"] == GRIP_MAPPING[cls_b]["grip_id"]
    return CANONICAL_CLASS_ID.get(cls_a, cls_a) == CANONICAL_CLASS_ID.get(cls_b, cls_b)


def _camera_info(target_head, target_wrist):
    return {
        "head_name": target_name(target_head),
        "head_conf": float(target_head["confidence"]) if target_head else 0.0,
        "palm_name": target_name(target_wrist),
        "palm_conf": float(target_wrist["confidence"]) if target_wrist else 0.0,
    }


def _active_command(cls_id, conf, status, source, **extra):
    spec = GRIP_MAPPING[cls_id]
    cmd = {
        "grip_id": spec["grip_id"],
        "grip_type": spec["grip_type"],
        "servo_angle": spec["servo_angle"],
        "target_name": spec["name"],
        "confidence": float(conf),
        "class_id": cls_id,
        "status": status,
        "source": source,
        "grip_active": True,
        "pending_grip_type": None,
    }
    cmd.update(extra)
    return cmd


def _standby_command(status, source, target=None, pending_cls=None, **extra):
    cmd = dict(STANDBY_GRIP)
    cmd.update({
        "target_name": target_name(target) if target else "None",
        "confidence": float(target["confidence"]) if target else 0.0,
        "class_id": target.get("class_id") if target else None,
        "status": status,
        "source": source,
        "pending_grip_type": GRIP_MAPPING[pending_cls]["grip_type"] if pending_cls in GRIP_MAPPING else None,
    })
    cmd.update(extra)
    return cmd


def arbitrate_dual_camera(target_head, target_wrist, palmar_opencv_info,
                          conf_threshold=CONF_THRESHOLD, agree_on="class"):
    """
    Single-frame decision between the Head Camera and the Palmar Camera.

    1. Head >= 80% AND Palm >= 80%, same object -> CONFIRMED_BOTH (grip)
    2. Head >= 80% AND Palm >= 80%, different   -> MISMATCH (STANDBY)
    3. Head >= 80%, palm not sure yet           -> AWAITING_PALM (STANDBY)
    4. Head has no clear view, Palm >= 80%      -> PALM_FALLBACK (grip)
    5. Neither camera >= 80%                    -> LOW_CONFIDENCE / NO_TARGET (STANDBY)

    Use ConfirmationArbiter for the live loop: it adds the N-frame confirmation
    and holds the grip through the final approach.
    """
    palm_present = bool(palmar_opencv_info.get("object_present", False)) if palmar_opencv_info else False
    head_ok = _is_confident(target_head, conf_threshold)
    palm_ok = _is_confident(target_wrist, conf_threshold)
    info = _camera_info(target_head, target_wrist)

    if head_ok and palm_ok:
        if targets_agree(target_head, target_wrist, agree_on):
            conf = min(target_head["confidence"], target_wrist["confidence"])
            return _active_command(target_head["class_id"], conf, STATUS_CONFIRMED_BOTH, "HEAD+PALM",
                                   palmar_assist="PALM_CONFIRMS", **info)
        return _standby_command(STATUS_MISMATCH, "HEAD+PALM", target_head,
                                palmar_assist="PALM_DISAGREES", **info)

    if head_ok:
        if target_wrist is not None:
            assist = "PALM_LOW_CONF"
        elif palm_present:
            assist = "OBJECT_NEAR_PALM"
        else:
            assist = "SEARCHING_APPROACH"
        return _standby_command(STATUS_AWAITING_PALM, "HEAD_PRIMARY", target_head,
                                pending_cls=target_head["class_id"], palmar_assist=assist, **info)

    if palm_ok:
        return _active_command(target_wrist["class_id"], target_wrist["confidence"],
                               STATUS_PALM_FALLBACK, "PALMAR_FALLBACK",
                               palmar_assist="HEAD_VIEW_UNCLEAR", **info)

    # Neither camera is sure
    assist = "OBJECT_NEAR_PALM" if palm_present else "IDLE"
    if target_head is not None:
        cmd = resolve_grip_command(target_head, conf_threshold, source="HEAD_PRIMARY")
    elif target_wrist is not None:
        cmd = resolve_grip_command(target_wrist, conf_threshold, source="PALMAR_FALLBACK")
    else:
        cmd = resolve_grip_command(None, conf_threshold)
    cmd.update({"grip_active": False, "pending_grip_type": None, "palmar_assist": assist})
    cmd.update(info)
    return cmd


class ConfirmationArbiter:
    """
    Stateful head + palm confirmation for the live loop.

    - A grip is only issued after the per-frame decision says CONFIRMED_BOTH or
      PALM_FALLBACK for `confirm_frames` consecutive frames on the same object.
      Until then the output is STANDBY (status CONFIRMING / AWAITING_PALM / MISMATCH).
    - Once issued, the grip is HELD through the final approach (the closing
      fingers block the palm view) as long as there is evidence the hand is
      still on that object: object in front of the palm, the palm still sees it,
      or the head still has it locked.
    - The held grip is released when:
        * both cameras agree on a DIFFERENT object for confirm_frames -> switches
        * the palm confidently sees a different object for mismatch_frames
        * there is no evidence of the object for hold_seconds
        * release() is called (hook for the EMG "open" command)

    Every update() returns a command dict; "event" is non-empty on the frame
    something changed (LOCKED, SWITCHED, MISMATCH, RELEASED_...).
    """

    def __init__(self, conf_threshold=CONF_THRESHOLD, confirm_frames=3, mismatch_frames=3,
                 hold_seconds=1.5, agree_on="class"):
        self.conf_threshold = conf_threshold
        self.confirm_frames = max(1, int(confirm_frames))
        self.mismatch_frames = max(1, int(mismatch_frames))
        self.hold_seconds = float(hold_seconds)
        self.agree_on = agree_on
        self.reset()

    # --- state helpers -------------------------------------------------------
    def reset(self):
        self.latched = None
        self._last_evidence_t = None
        self._last_status = None
        self._clear_streak()
        self._clear_other()

    def _clear_streak(self):
        self._streak_cls = None
        self._streak = 0

    def _count_streak(self, cls_id):
        if cls_id == self._streak_cls:
            self._streak += 1
        else:
            self._streak_cls = cls_id
            self._streak = 1
        return self._streak

    def _clear_other(self):
        self._other_cls = None
        self._other_count = 0

    def _latch(self, frame_cmd, now):
        self.latched = dict(frame_cmd)
        self._last_evidence_t = now
        self._clear_streak()
        self._clear_other()

    def release(self, reason="EXTERNAL"):
        """Drops a held grip (call this when EMG reports 'open'). Returns the event string."""
        was = self.latched
        self.reset()
        return f"RELEASED_{reason}:{was['target_name']}" if was else ""

    @property
    def is_holding(self):
        return self.latched is not None

    def _held_output(self, frame_cmd):
        out = dict(self.latched)
        for key in ("head_name", "head_conf", "palm_name", "palm_conf"):
            out[key] = frame_cmd.get(key)
        out["held"] = True
        out["palmar_assist"] = "GRIP_HELD"
        return out

    # --- main update ---------------------------------------------------------
    def update(self, target_head, target_wrist, palmar_opencv_info, now=None):
        now = time.monotonic() if now is None else now
        frame_cmd = arbitrate_dual_camera(target_head, target_wrist, palmar_opencv_info,
                                          self.conf_threshold, self.agree_on)
        events = []

        if self.latched is not None:
            out, event = self._update_latched(frame_cmd, target_head, target_wrist,
                                              palmar_opencv_info, now)
            if event:
                events.append(event)
            if out is None:  # grip was released this frame
                out = self._update_unlatched(frame_cmd, now, events)
        else:
            out = self._update_unlatched(frame_cmd, now, events)

        out.setdefault("held", False)
        out["event"] = " | ".join(events)
        self._last_status = out["status"]
        return out

    def _update_unlatched(self, frame_cmd, now, events):
        status = frame_cmd["status"]

        if status in (STATUS_CONFIRMED_BOTH, STATUS_PALM_FALLBACK):
            streak = self._count_streak(frame_cmd["class_id"])
            if streak >= self.confirm_frames:
                self._latch(frame_cmd, now)
                events.append(f"LOCKED:{frame_cmd['target_name']}->{frame_cmd['grip_type']} ({frame_cmd['source']})")
                out = dict(self.latched)
                out["held"] = False
                return out
            # Seen, but not stable long enough yet -> stay in standby
            out = _standby_command(STATUS_CONFIRMING, frame_cmd["source"], None,
                                   pending_cls=frame_cmd["class_id"],
                                   palmar_assist=frame_cmd.get("palmar_assist"))
            out.update({"target_name": frame_cmd["target_name"],
                        "confidence": frame_cmd["confidence"],
                        "class_id": frame_cmd["class_id"],
                        "confirm_progress": (streak, self.confirm_frames),
                        "confirming_status": status})
            for key in ("head_name", "head_conf", "palm_name", "palm_conf"):
                out[key] = frame_cmd.get(key)
            return out

        self._clear_streak()
        if status == STATUS_MISMATCH and self._last_status != STATUS_MISMATCH:
            events.append(f"MISMATCH:head={frame_cmd.get('head_name')} palm={frame_cmd.get('palm_name')}")
        return dict(frame_cmd)

    def _update_latched(self, frame_cmd, target_head, target_wrist, palmar_opencv_info, now):
        held_cls = self.latched["class_id"]
        palm_ok = _is_confident(target_wrist, self.conf_threshold)
        palm_present = bool(palmar_opencv_info.get("object_present", False)) if palmar_opencv_info else False

        # (a) Both cameras now agree on a different object -> switch after N frames
        if frame_cmd["status"] == STATUS_CONFIRMED_BOTH and frame_cmd["class_id"] != held_cls:
            if self._count_streak(frame_cmd["class_id"]) >= self.confirm_frames:
                old = self.latched["target_name"]
                self._latch(frame_cmd, now)
                event = f"SWITCHED:{old}->{frame_cmd['target_name']} ({frame_cmd['grip_type']})"
                out = dict(self.latched)
                out["held"] = False
                return out, event
        else:
            self._clear_streak()

        # (b) Palm confidently sees a different object -> release after N frames
        if palm_ok and target_wrist["class_id"] != held_cls:
            if target_wrist["class_id"] == self._other_cls:
                self._other_count += 1
            else:
                self._other_cls = target_wrist["class_id"]
                self._other_count = 1
            if self._other_count >= self.mismatch_frames:
                old = self.latched["target_name"]
                self.reset()
                return None, f"RELEASED_MISMATCH:{old} (palm sees {target_name(target_wrist)})"
        else:
            self._clear_other()

        # (c) Is the hand still on the held object?
        head_on_it = _is_confident(target_head, self.conf_threshold) and target_head["class_id"] == held_cls
        palm_on_it = palm_ok and target_wrist["class_id"] == held_cls
        if palm_present or palm_on_it or head_on_it:
            self._last_evidence_t = now
        elif now - self._last_evidence_t > self.hold_seconds:
            old = self.latched["target_name"]
            self.reset()
            return None, f"RELEASED_TIMEOUT:{old}"

        return self._held_output(frame_cmd), ""


# ==============================================================================
# 7. LATENCY MEASUREMENT UTILITIES
# ==============================================================================
_prev_latency_time = 0.0


def measure_frame_latency():
    """Calculates instantaneous loop FPS based on consecutive calls."""
    global _prev_latency_time
    current_time = time.perf_counter()
    if _prev_latency_time == 0.0:
        fps = 0.0
    else:
        dt = current_time - _prev_latency_time
        fps = 1.0 / dt if dt > 0 else 0.0
    _prev_latency_time = current_time
    return fps
