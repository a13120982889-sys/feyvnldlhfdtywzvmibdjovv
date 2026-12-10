"""Exercise the overlap and occlusion policy with labeled detector packets."""

import math
from pathlib import Path
from random import Random
from types import SimpleNamespace
import unittest

from vision_module.monster_tracker import MonsterTracker
from vision_module.vision_panel import PetFilter, PlayerState, VisionPanel
from vision_module.yolo_detector import YoloDetector


MINIMUM_PASS_RATE = 0.98
SPLITS = {"development": (45_117, 96), "holdout": (691_829, 128)}
MODEL_REFERENCE = Path("synthetic-explicit-mob-and-pet.onnx")
VISION_SETTINGS = {
    "monster_min_h": 16,
    "monster_min_w": 8,
    "pet_filter": True,
    "yolo_player_overlap_filter": False,
    "yolo_level_filter": True,
    "detector_backend": "yolo",
    "yolo_cw_model": str(MODEL_REFERENCE),
}


def make_panel(grouped):
    detector = YoloDetector.__new__(YoloDetector)
    detector.cw_model_path = MODEL_REFERENCE if grouped else None
    detector.cfg = dict(VISION_SETTINGS)
    detector.names = {0: "character", 3: "mob"}
    if grouped:
        detector.names[6] = "pet"
    detector.available = True
    detector._resolve_class_ids()

    panel = VisionPanel.__new__(VisionPanel)
    panel.cfg = dict(VISION_SETTINGS)
    panel.yolo = detector
    panel.petf = PetFilter(panel.cfg)
    return panel


def detector_box(class_id, confidence, x, y, width, height):
    return class_id, confidence, x, y, x + width, y + height


def evaluate_filter(rng, case):
    grouped = case.startswith("grouped")
    true_pet = case in ("grouped_pet_reject", "legacy_moves_pet")
    co_moves = case in ("grouped_moves_mob", "grouped_pet_reject", "legacy_moves_pet")
    panel = make_panel(grouped)
    x0, y0 = rng.randint(130, 870), rng.randint(125, 440)
    player_width, player_height = rng.randint(22, 38), rng.randint(36, 59)
    mob_width, mob_height = rng.randint(16, 37), rng.randint(21, 47)
    direction = rng.choice((-1, 1))
    offset_x, offset_y = direction * rng.randint(8, 52), rng.randint(-2, 11)
    frames, pace = rng.randint(9, 15), rng.randint(4, 7)
    counts = []

    for frame in range(frames):
        player_x = x0 if case == "grouped_stationary_mob" else x0 + direction * pace * frame
        target_x = (player_x if co_moves else x0) + offset_x + rng.randint(-2, 2)
        target_y = y0 + offset_y + rng.randint(-1, 1)
        class_id = 6 if true_pet and grouped else 3
        packet = [
            detector_box(0, 0.99, player_x, y0, player_width, player_height),
            detector_box(class_id, rng.uniform(0.74, 0.98), target_x, target_y, mob_width, mob_height),
        ]
        if grouped and not true_pet:
            packet.append(detector_box(6, 0.95, player_x + direction * 11, y0 + 8, 18, 28))

        calibrated_box = (player_x, y0, player_width, player_height)
        _, raw_mobs = panel.yolo._assemble(PlayerState(), packet, player_hint=calibrated_box)
        player = PlayerState(bbox=calibrated_box, locked=True, score=.99)
        if case == "grouped_pet_reject" and raw_mobs:
            return False

        classified = panel.yolo.available and panel.yolo.separates_pets
        counts.append(len(panel._filter_monsters(player, raw_mobs, classified_mobs=classified)))

    if case == "legacy_moves_pet":
        return not any(counts[7:])
    if true_pet:
        return not any(counts)
    return all(count == 1 for count in counts)


def is_live_at(boxes, target_x):
    return any((len(box) < 6 or box[5] != "pred") and abs(box[1] - target_x) <= 16 for box in boxes)


def make_tracker():
    return MonsterTracker({
        "track_enable": True,
        "track_verify_hits": 1,
        "track_max_miss": 8,
        "track_pred_min_score": 0.45,
    })


def fail_if_detector_runs(*args):
    raise AssertionError("A verification pass must reuse the primary detections")


def verify_after_attack(tracker, target_x, observed=()):
    panel = VisionPanel.__new__(VisionPanel)
    panel.tracker = tracker
    panel.yolo = SimpleNamespace(available=True, detect=fail_if_detector_runs)
    panel._last_yolo_mobs = list(observed)
    tracker.mark_attack(target_x)
    panel._verify_pending()


def evaluate_track(rng, case):
    tracker = make_tracker()
    score = rng.uniform(0.88, 0.985)
    x, y = rng.randint(385, 725), rng.randint(145, 420)
    width, height = rng.randint(22, 43), rng.randint(26, 60)
    original_detection = (score, x, y, width, height)
    interval = 1 / rng.choice((25, 30, 45, 60))
    started_at = 1000.0
    for frame in range(4):
        boxes = tracker.update([original_detection], now=started_at + interval * frame)
    if not is_live_at(boxes, x) or not tracker.tracks or not tracker.tracks[0].verified:
        return False
    original_track = tracker.tracks[0]
    target_center_x = x + width / 2
    occluded_frames = rng.randint(1, 3)
    reappeared = (score, x + rng.randint(-3, 3), y + rng.randint(-2, 2), width, height)

    if case == "urgent_occlusion":
        for frame in range(occluded_frames):
            boxes = tracker.update([], now=started_at + interval * (4 + frame))
            if not boxes or not all(len(box) > 5 and box[5] == "pred" for box in boxes):
                return False
            verify_after_attack(tracker, target_center_x)
        boxes = tracker.update([reappeared], now=started_at + interval * (4 + occluded_frames))
        return is_live_at(boxes, reappeared[1]) and any(track is original_track for track in tracker.tracks)

    if case == "handoff_old_track_returns":
        direction = rng.choice((-1, 1))
        other = (rng.uniform(0.77, 0.96), x + direction * rng.randint(123, 174), y, width, height)
        for frame in range(occluded_frames):
            boxes = tracker.update([other], now=started_at + interval * (4 + frame))
            if is_live_at(boxes, x) or not is_live_at(boxes, other[1]):
                return False
            if frame == 0:
                verify_after_attack(tracker, target_center_x, [other])
        boxes = tracker.update([reappeared, other], now=started_at + interval * (4 + occluded_frames))
        return (
            is_live_at(boxes, reappeared[1])
            and is_live_at(boxes, other[1])
            and any(track is original_track for track in tracker.tracks)
        )

    for frame in range(14):
        boxes = tracker.update([], now=started_at + interval * (4 + frame))
        if frame in (0, 2, 4):
            verify_after_attack(tracker, target_center_x)
    expired = not boxes and all(track is not original_track for track in tracker.tracks)
    if case == "real_death":
        return expired
    boxes = tracker.update([reappeared], now=started_at + interval * 18)
    return expired and is_live_at(boxes, reappeared[1])


CASES = {
    "grouped_moves_mob": evaluate_filter,
    "grouped_pet_reject": evaluate_filter,
    "grouped_stationary_mob": evaluate_filter,
    "handoff_old_track_returns": evaluate_track,
    "legacy_moves_pet": evaluate_filter,
    "legacy_stationary_mob": evaluate_filter,
    "post_death_fresh": evaluate_track,
    "real_death": evaluate_track,
    "urgent_occlusion": evaluate_track,
}


class OverlapSimulationTest(unittest.TestCase):
    def test_each_category_meets_minimum_pass_rate(self):
        for split, (seed, episodes) in SPLITS.items():
            rng = Random(seed)
            total_passed = 0
            for case, evaluate in CASES.items():
                with self.subTest(split=split, case=case):
                    failed = [index for index in range(episodes) if not evaluate(rng, case)]
                    passed = episodes - len(failed)
                    total_passed += passed
                    print(f"{split} / {case}: {passed}/{episodes}", flush=True)
                    self.assertGreaterEqual(passed, math.ceil(episodes * MINIMUM_PASS_RATE), failed[:8])
            print(f"{split} total: {total_passed}/{episodes * len(CASES)}", flush=True)
