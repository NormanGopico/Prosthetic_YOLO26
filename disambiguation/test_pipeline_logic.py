"""
Unit and Simulation Tests for pipeline_logic.py
Validates:
1.  Spatial disambiguation selection (Euclidean distance to optical center)
2.  80% confidence threshold enforcement
3.  Name-based mapping of all 10 household objects to 5 grips (+ Grip 0)
4.  Mapping follows the model's own class order (no ID mix-ups)
5.  Lightweight OpenCV Palmar Presence & Alignment Analyzer
6.  Head target lock (anti-flicker)
7.  Single-frame head + palm decision rules
8.  Head + palm confirmation over time (confirm, hold, mismatch, release)
9.  When the palm camera runs YOLO
10. v7 multi-fruit model: orange, lemon, lime and peach are round fruit like the apple
"""

import numpy as np
import cv2
import pipeline_logic as pl
from pipeline_logic import (
    GRIP_MAPPING,
    MODEL_CLASS_ORDER,
    configure_grip_mapping,
    select_target_object,
    resolve_grip_command,
    analyze_palmar_presence,
    TargetLock,
    arbitrate_dual_camera,
    ConfirmationArbiter,
    should_run_palmar_yolo,
)

# Class IDs in MODEL_CLASS_ORDER
KEY, WALLET, BOTTLE, CAN, BOOK, PHONE, UTENSIL, PENCIL, APPLE, POUF = range(10)

PALM_NEAR = {"object_present": True, "occupancy_ratio": 0.2, "roi_bbox": (0, 0, 1, 1), "centroid": (0, 0)}
PALM_EMPTY = {"object_present": False, "occupancy_ratio": 0.0, "roi_bbox": (0, 0, 1, 1), "centroid": None}


def T(cls_id, conf):
    """Shorthand target dict."""
    return {"class_id": cls_id, "confidence": conf, "bbox": (0, 0, 10, 10), "center": (5, 5)}


def det(cls_id, conf, cx, cy, half=40):
    """Shorthand detection row centered at (cx, cy)."""
    return [cx - half, cy - half, cx + half, cy + half, conf, cls_id]


def run_tests():
    print("==================================================")
    print("RUNNING UNIT TESTS FOR PIPELINE LOGIC")
    print("==================================================")
    configure_grip_mapping(MODEL_CLASS_ORDER)
    width, height = 640, 480

    # ------------------------------------------------------------------
    # Test 1: Spatial Disambiguation (closest to optical center)
    # ------------------------------------------------------------------
    mock_detections = [
        [100, 150, 200, 250, 0.95, WALLET],
        [310, 230, 390, 310, 0.88, BOTTLE],   # closest to center
        [500, 100, 580, 200, 0.75, KEY],
    ]
    target = select_target_object(mock_detections, width, height)
    assert target is not None
    assert target["class_id"] == BOTTLE, f"Expected Bottle, got {target['class_id']}"
    assert target["center"] == (350, 270), f"Expected center (350, 270), got {target['center']}"
    print("[PASS] Test 1: Spatial disambiguation selected the object closest to center.")

    # ------------------------------------------------------------------
    # Test 2: 80% confidence rule
    # ------------------------------------------------------------------
    res_none = resolve_grip_command(None)
    assert res_none["grip_id"] == 0 and res_none["grip_type"] == "STANDBY" and res_none["servo_angle"] == 0

    res_low = resolve_grip_command(T(BOTTLE, 0.799), conf_threshold=0.80)
    assert res_low["grip_id"] == 0 and res_low["status"] == "LOW_CONFIDENCE"

    res_boundary = resolve_grip_command(T(APPLE, 0.800), conf_threshold=0.80)
    assert res_boundary["grip_id"] == 1 and res_boundary["status"] == "CONFIRMED"
    assert res_boundary["servo_angle"] == 115
    print("[PASS] Test 2: None / 79.9% -> Grip 0 STANDBY; 80.0% Apple -> Grip 1 POWER_SPHERE.")

    # ------------------------------------------------------------------
    # Test 3: All 10 objects map to the right grip (model class order)
    # ------------------------------------------------------------------
    expected = {
        KEY:    (5, "LATERAL_PINCH", 30, "Keys"),
        WALLET: (5, "LATERAL_PINCH", 60, "Wallet"),
        BOTTLE: (3, "MEDIUM_WRAP", 130, "Bottle"),
        CAN:    (3, "MEDIUM_WRAP", 110, "Can"),
        BOOK:   (2, "PARALLEL_EXTENSION", 55, "Book"),
        PHONE:  (2, "PARALLEL_EXTENSION", 50, "Smartphone"),
        UTENSIL: (4, "TRIPOD_GRASP", 35, "Spoon/Fork"),
        PENCIL: (4, "TRIPOD_GRASP", 40, "Pencil"),
        APPLE:  (1, "POWER_SPHERE", 115, "Apple"),
        POUF:   (1, "POWER_SPHERE", 115, "Bath Pouf"),
    }
    thesis_objects = {s.get("object", s["name"]) for s in pl.GRIP_SPECS.values()}
    assert len(expected) == len(MODEL_CLASS_ORDER) == len(thesis_objects) == 10
    for cls_id, (gid, gtype, angle, name) in expected.items():
        res = resolve_grip_command(T(cls_id, 0.92))
        assert (res["grip_id"], res["grip_type"], res["servo_angle"], res["target_name"]) == (gid, gtype, angle, name), \
            f"Class {cls_id}: got {res['target_name']} {res['grip_type']} {res['servo_angle']}"
    print("[PASS] Test 3: All 10 objects map to their grips in the thesis class order.")

    # ------------------------------------------------------------------
    # Test 4: Mapping follows whatever class order the model has
    # ------------------------------------------------------------------
    shuffled = {0: "apple", 1: "Book", 2: "bottle", 3: "can", 4: "bath_pouf",
                5: "keys", 6: "pencil", 7: "smartphone", 8: "utensil", 9: "wallet"}
    info = configure_grip_mapping(shuffled)
    assert info["mapped"] == 10 and info["missing_objects"] == []
    assert GRIP_MAPPING[0]["name"] == "Apple" and GRIP_MAPPING[5]["grip_type"] == "LATERAL_PINCH"

    coco_like = {0: "person", 39: "bottle", 42: "fork", 44: "spoon", 47: "apple", 49: "orange", 67: "cell phone", 73: "book"}
    info = configure_grip_mapping(coco_like)
    assert 0 not in GRIP_MAPPING, "COCO 'person' must not get a grip"
    assert GRIP_MAPPING[67]["name"] == "Smartphone" and GRIP_MAPPING[39]["grip_type"] == "MEDIUM_WRAP"
    assert set(info["missing_objects"]) == {"Keys", "Wallet", "Can", "Pencil", "Bath Pouf"}
    assert pl.filter_grip_detections([det(0, 0.99, 320, 240), det(39, 0.9, 100, 100)]) == [det(39, 0.9, 100, 100)]

    # COCO apple (47) and orange (49) are both round fruit: one object, Power Sphere
    assert GRIP_MAPPING[49]["grip_type"] == "POWER_SPHERE"
    assert GRIP_MAPPING[47]["name"] == GRIP_MAPPING[49]["name"] == "Round Fruit"
    assert pl.CANONICAL_CLASS_ID[49] == 47

    # COCO fork (42) and spoon (44) are one object: merged IDs, so head + palm agree
    merged = pl.filter_grip_detections([det(42, 0.9, 320, 240), det(44, 0.9, 100, 100)])
    assert [m[5] for m in merged] == [42, 42]
    head_fork = select_target_object(merged[:1], width, height)
    palm_spoon = select_target_object(merged[1:], width, height)
    both = arbitrate_dual_camera(head_fork, palm_spoon, PALM_NEAR)
    assert both["status"] == "CONFIRMED_BOTH" and both["target_name"] == "Spoon/Fork"
    # The lock does not treat fork <-> spoon flicker as a switch
    lock = TargetLock(switch_frames=3, lost_frames=2)
    for raw_id in (42, 44, 42, 44):
        out = lock.update(pl.filter_grip_detections([det(raw_id, 0.9, 320, 240)]), width, height)
    assert out["locked"] and out["class_id"] == 42

    # Aliases
    for alias in ("bath_pouf", "bath pouf", "Shower-Puff", "shower pouf", "loofah", "bath sponge"):
        assert pl.grip_spec_for_name(alias)["name"] == "Bath Pouf", alias
    for alias in ("tablet", "iPad", "cell phone"):
        assert pl.grip_spec_for_name(alias)["name"] == "Smartphone", alias
    assert pl.grip_spec_for_name("orange")["grip_type"] == "POWER_SPHERE"
    assert pl.grip_spec_for_name("pen") is None

    configure_grip_mapping(MODEL_CLASS_ORDER)  # restore default
    assert pl.CANONICAL_CLASS_ID == {i: i for i in range(10)}
    print("[PASS] Test 4: Grips follow the model's own class names; 'person' is ignored.")

    # ------------------------------------------------------------------
    # Test 5: OpenCV palmar presence
    # ------------------------------------------------------------------
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert analyze_palmar_presence(blank_frame)["object_present"] is False

    active_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(200, 300, 10):
        cv2.rectangle(active_frame, (i, 180), (i + 120, 300), (255, 255, 255), 2)
    assert analyze_palmar_presence(active_frame)["object_present"] is True
    print("[PASS] Test 5: OpenCV palmar presence analyzer detects close-range objects.")

    # ------------------------------------------------------------------
    # Test 6: Head target lock (anti-flicker)
    # ------------------------------------------------------------------
    lock = TargetLock(switch_frames=3, lost_frames=2)
    bottle_center = det(BOTTLE, 0.9, 330, 240)   # 10 px from center
    keys_center = det(KEY, 0.9, 315, 240)        # 5 px from center
    bottle_off = det(BOTTLE, 0.9, 420, 240)
    p1 = lock.update([bottle_center], width, height)                # 1/3 provisional
    p2 = lock.update([bottle_center], width, height)                # 2/3 provisional
    assert p1["class_id"] == BOTTLE and p1["locked"] is False and p2["locked"] is False
    locked = lock.update([bottle_center], width, height)            # 3/3 -> lock
    assert locked["class_id"] == BOTTLE and locked["locked"]

    # Keys flicker closer to center for 2 frames -> lock must NOT move
    assert lock.update([bottle_off, keys_center], width, height)["class_id"] == BOTTLE
    assert lock.update([bottle_off, keys_center], width, height)["class_id"] == BOTTLE
    assert lock.update([bottle_center], width, height)["class_id"] == BOTTLE
    # Keys stay closest for 3 frames -> lock moves
    for _ in range(2):
        assert lock.update([bottle_off, keys_center], width, height)["class_id"] == BOTTLE
    assert lock.update([bottle_off, keys_center], width, height)["class_id"] == KEY

    # Missed for 2 frames -> kept (stale); 3rd miss -> dropped
    s1 = lock.update([], width, height)
    s2 = lock.update([], width, height)
    assert s1["class_id"] == KEY and s1["stale"] and s2["stale"]
    assert lock.update([], width, height) is None
    print("[PASS] Test 6: Target lock ignores 2-frame flicker, switches after 3, survives short misses.")

    # ------------------------------------------------------------------
    # Test 7: Single-frame head + palm decision rules
    # ------------------------------------------------------------------
    d = arbitrate_dual_camera(T(BOTTLE, 0.93), T(BOTTLE, 0.88), PALM_NEAR)
    assert d["status"] == "CONFIRMED_BOTH" and d["grip_id"] == 3 and d["source"] == "HEAD+PALM"
    assert abs(d["confidence"] - 0.88) < 1e-9

    d = arbitrate_dual_camera(T(BOTTLE, 0.93), T(KEY, 0.90), PALM_NEAR)
    assert d["status"] == "MISMATCH" and d["grip_id"] == 0
    assert d["head_name"] == "Bottle" and d["palm_name"] == "Keys"

    d = arbitrate_dual_camera(T(BOTTLE, 0.93), None, PALM_EMPTY)
    assert d["status"] == "AWAITING_PALM" and d["grip_id"] == 0 and d["pending_grip_type"] == "MEDIUM_WRAP"
    assert d["palmar_assist"] == "SEARCHING_APPROACH"

    d = arbitrate_dual_camera(T(BOTTLE, 0.93), T(BOTTLE, 0.60), PALM_NEAR)
    assert d["status"] == "AWAITING_PALM" and d["palmar_assist"] == "PALM_LOW_CONF"

    d = arbitrate_dual_camera(None, T(KEY, 0.86), PALM_NEAR)
    assert d["status"] == "PALM_FALLBACK" and d["grip_id"] == 5 and d["source"] == "PALMAR_FALLBACK"

    d = arbitrate_dual_camera(T(BOTTLE, 0.55), T(KEY, 0.86), PALM_NEAR)
    assert d["status"] == "PALM_FALLBACK" and d["target_name"] == "Keys"

    d = arbitrate_dual_camera(T(BOTTLE, 0.55), None, PALM_EMPTY)
    assert d["status"] == "LOW_CONFIDENCE" and d["grip_id"] == 0

    d = arbitrate_dual_camera(None, None, None)
    assert d["status"] == "NO_TARGET" and d["grip_id"] == 0

    # Keys vs wallet: strict mode = mismatch, grip mode = agree (same lateral pinch)
    assert arbitrate_dual_camera(T(KEY, 0.9), T(WALLET, 0.9), PALM_NEAR)["status"] == "MISMATCH"
    assert arbitrate_dual_camera(T(KEY, 0.9), T(WALLET, 0.9), PALM_NEAR, agree_on="grip")["status"] == "CONFIRMED_BOTH"
    print("[PASS] Test 7: Agree -> grip; disagree / palm unsure -> STANDBY; head unclear -> palm takes over.")

    # ------------------------------------------------------------------
    # Test 8: Confirmation over time
    # ------------------------------------------------------------------
    arb = ConfirmationArbiter(confirm_frames=3, mismatch_frames=3, hold_seconds=1.5)
    t = 0.0

    def step(head, palm, palm_info, dt=0.05):
        nonlocal t
        t += dt
        return arb.update(head, palm, palm_info, now=t)

    # 8a: head sure, palm not yet -> standby
    out = step(T(BOTTLE, 0.93), None, PALM_EMPTY)
    assert out["status"] == "AWAITING_PALM" and out["grip_id"] == 0

    # 8b: agreement must hold 3 frames before the grip is issued
    out = step(T(BOTTLE, 0.93), T(BOTTLE, 0.88), PALM_NEAR)
    assert out["status"] == "CONFIRMING" and out["grip_id"] == 0 and out["confirm_progress"] == (1, 3)
    out = step(T(BOTTLE, 0.93), T(BOTTLE, 0.88), PALM_NEAR)
    assert out["status"] == "CONFIRMING" and out["grip_id"] == 0
    out = step(T(BOTTLE, 0.93), T(BOTTLE, 0.88), PALM_NEAR)
    assert out["status"] == "CONFIRMED_BOTH" and out["grip_id"] == 3 and out["event"].startswith("LOCKED")

    # 8c: fingers block the palm view (no palm detection) -> grip is held
    out = step(T(BOTTLE, 0.91), None, PALM_NEAR)
    assert out["grip_id"] == 3 and out["held"] and out["palmar_assist"] == "GRIP_HELD"
    # head view also blocked by the arm, object still in front of the palm -> still held
    out = step(None, None, PALM_NEAR)
    assert out["grip_id"] == 3 and out["held"]

    # 8d: no evidence at all for > 1.5 s -> released to standby
    out = step(None, None, PALM_EMPTY, dt=1.0)
    assert out["grip_id"] == 3
    out = step(None, None, PALM_EMPTY, dt=1.0)
    assert out["grip_id"] == 0 and "RELEASED_TIMEOUT" in out["event"]

    # 8e: look at bottle but reach for keys -> MISMATCH standby, never a grip
    arb.reset()
    events = []
    for _ in range(10):
        out = step(T(BOTTLE, 0.93), T(KEY, 0.90), PALM_NEAR)
        assert out["status"] == "MISMATCH" and out["grip_id"] == 0
        if out["event"]:
            events.append(out["event"])
    assert len(events) == 1 and events[0].startswith("MISMATCH"), "Mismatch event should fire once"
    # user looks at the keys -> both agree -> grip after 3 frames
    for i in range(3):
        out = step(T(KEY, 0.92), T(KEY, 0.90), PALM_NEAR)
    assert out["status"] == "CONFIRMED_BOTH" and out["grip_type"] == "LATERAL_PINCH"

    # 8f: holding keys, palm clearly sees a wallet for 3 frames -> released
    for i in range(2):
        out = step(T(KEY, 0.92), T(WALLET, 0.9), PALM_NEAR)
        assert out["grip_type"] == "LATERAL_PINCH" and out["held"]
    out = step(T(KEY, 0.92), T(WALLET, 0.9), PALM_NEAR)
    assert out["grip_id"] == 0 and "RELEASED_MISMATCH" in out["event"]

    # 8g: head has no clear view -> palm alone confirms after 3 frames
    arb.reset()
    for i in range(3):
        out = step(None, T(CAN, 0.87), PALM_NEAR)
    assert out["status"] == "PALM_FALLBACK" and out["grip_type"] == "MEDIUM_WRAP"

    # 8h: both cameras agree on a new object -> held grip switches
    for i in range(3):
        out = step(T(APPLE, 0.9), T(APPLE, 0.9), PALM_NEAR)
    assert out["grip_type"] == "POWER_SPHERE" and "SWITCHED" in out["event"]

    # 8i: external release (EMG 'open')
    assert arb.release().startswith("RELEASED_EXTERNAL")
    assert not arb.is_holding
    print("[PASS] Test 8: Grip only after 3 agreeing frames, held through approach, released correctly.")

    # ------------------------------------------------------------------
    # Test 9: When the palm camera runs YOLO
    # ------------------------------------------------------------------
    assert should_run_palmar_yolo(None, False) is True
    assert should_run_palmar_yolo(T(BOTTLE, 0.5), False) is True
    assert should_run_palmar_yolo(T(BOTTLE, 0.9), True, frame_index=1, scan_stride=3) is True
    assert should_run_palmar_yolo(T(BOTTLE, 0.9), False, frame_index=1, scan_stride=3) is False
    assert should_run_palmar_yolo(T(BOTTLE, 0.9), False, frame_index=3, scan_stride=3) is True
    print("[PASS] Test 9: Palm YOLO runs every frame when needed, strided while only scanning.")

    # ------------------------------------------------------------------
    # Test 10: v7 multi-fruit model (14 classes): five fruit kinds = one round fruit
    # ------------------------------------------------------------------
    v7 = ["key", "wallet", "bottle", "can", "book", "smartphone", "utensil", "pencil",
          "apple", "bath_pouf", "orange", "lemon", "lime", "peach"]
    info = configure_grip_mapping(dict(enumerate(v7)))
    assert info["mapped"] == 14 and info["missing_objects"] == []
    fruit_ids = (8, 10, 11, 12, 13)
    for i in fruit_ids:
        assert GRIP_MAPPING[i]["name"] == "Round Fruit" and GRIP_MAPPING[i]["grip_id"] == 1, v7[i]
        assert pl.CANONICAL_CLASS_ID[i] == APPLE, v7[i]
    assert GRIP_MAPPING[POUF]["name"] == "Bath Pouf" and pl.CANONICAL_CLASS_ID[POUF] == POUF
    # Head sees an orange, palm a lemon: same thesis object, so the grip is confirmed
    dets = pl.filter_grip_detections([det(10, 0.9, 320, 240), det(11, 0.9, 100, 100)])
    assert [d[5] for d in dets] == [APPLE, APPLE]
    head_orange = select_target_object(dets[:1], width, height)
    both = arbitrate_dual_camera(head_orange, select_target_object(dets[1:], width, height), PALM_NEAR)
    assert both["status"] == "CONFIRMED_BOTH" and both["grip_type"] == "POWER_SPHERE"
    assert both["target_name"] == "Round Fruit"
    # Lemon <-> lime flicker is not a switch for the head lock
    lock = TargetLock(switch_frames=3, lost_frames=2)
    for raw_id in (11, 12, 11, 12):
        out = lock.update(pl.filter_grip_detections([det(raw_id, 0.9, 320, 240)]), width, height)
    assert out["locked"] and out["class_id"] == APPLE
    # A fruit is still a different object from the bath pouf (same grip, different object)
    pouf = select_target_object(pl.filter_grip_detections([det(POUF, 0.9, 320, 240)]), width, height)
    assert arbitrate_dual_camera(head_orange, pouf, PALM_NEAR)["status"] == "MISMATCH"
    # A model with apple as its only fruit (apple-only build, v1) keeps the name "Apple"
    info = configure_grip_mapping(MODEL_CLASS_ORDER)
    assert GRIP_MAPPING[APPLE]["name"] == "Apple" and info["missing_objects"] == []
    assert pl.CANONICAL_CLASS_ID == {i: i for i in range(10)}
    print("[PASS] Test 10: v7 fruit kinds share the Power Sphere grip and count as one round fruit.")

    print("\n--------------------------------------------------")
    print("ALL 10 TEST SUITES PASSED SUCCESSFULLY")
    print("--------------------------------------------------")


if __name__ == "__main__":
    run_tests()
