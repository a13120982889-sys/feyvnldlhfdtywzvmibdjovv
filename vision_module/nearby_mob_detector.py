from concurrent.futures import ThreadPoolExecutor, TimeoutError
import math
from functools import lru_cache, partial
from pathlib import Path
import time

import cv2
import numpy as np

if __package__:
    from .fairy_sprite_proof import fairy_sprite_matches
    from .monster_tracker import _iou
    from .roi_manager import attack_box_bounds
    from .tomb_health_bar import has_monster_health_bar, monster_health_bar_centers, monster_health_bar_for_box
    from .tomb_soldier_pose import matches_fallen_tomb_soldier
else:
    from fairy_sprite_proof import fairy_sprite_matches
    from monster_tracker import _iou
    from roi_manager import attack_box_bounds
    from tomb_health_bar import has_monster_health_bar, monster_health_bar_centers, monster_health_bar_for_box
    from tomb_soldier_pose import matches_fallen_tomb_soldier


PERION_MAPS = frozenset(("010004010", "010004040"))
TOMB_I = "010004134"
TOMB_III = "010004136"
_PREVIEW_INTERVAL = .30
_GROUP_PREVIEW_WAIT = .075
_GROUP_PREVIEW_RETRY = .14
_WORLD_GROUP_CONFIDENCE = .75
_WORLD_GROUP_ANCHOR_IOU = .65
_WORLD_GROUP_SAMPLE_AGE = .25
_TOMB_PREVIEW_REPORT_INTERVAL = 5.

# CW client spawn roster for the excavation and Forgotten Hollow hunting maps.
_REGIONAL_MONSTERS = {
    "010004130": ("ghost stump", "wooden mask"),
    "010004131": ("ghost stump", "wooden mask", "rocky mask"),
    "010004132": ("wooden mask", "rocky mask"),
    "010004134": ("skeledog", "mummydog"),
    "010004135": ("skeledog", "mummydog", "skeleton soldier"),
    TOMB_III: ("skeledog", "mummydog", "skeleton soldier"),
    "010004137": ("officer skeleton", "commander skeleton"),
    "010004138": ("officer skeleton", "commander skeleton"),
    "010004140": ("skeleton soldier", "officer skeleton"),
    "010004141": ("skeleton soldier", "officer skeleton"),
    "010004142": ("skeleton soldier", "officer skeleton"),
    "010006010": ("glowshroom", "aqumander", "echopus"),
    "010006020": ("golden stirge", "aqumander", "echopus"),
    "010006022": ("glowshroom", "aqumander", "rafflesia"),
    "010006030": ("raffle", "aqumander"),
    "010006031": ("zombie mushroom", "jr. boogie 1", "zombie lupin", "rafflesia"),
    "010006040": ("raffle", "golden stirge", "aqumander"),
    "010006050": ("lupin", "glowshroom", "raffle"),
    "010006060": ("curse eye", "glowshroom", "raffle"),
    "010006070": ("glowshroom", "aqumander", "rafflesia", "duskmander"),
    "010006071": ("curse eye", "glowshroom", "raffle"),
    "010006072": ("glowshroom", "raffle", "echopus"),
    "010006080": ("zombie mushroom", "golden stirge", "rafflesia", "duskmander"),
    "010006090": ("zombie mushroom", "jr. boogie 2", "echopus"),
    "010006100": ("zombie mushroom", "jr. boogie 1", "echopus", "duskmander"),
    "010006110": ("echopus", "duskmander"),
    "010006120": ("evil eye", "duskmander"),
    "010006121": ("zombie mushroom", "fairy 3", "rotten mushroom", "rotten mushmom"),
    "010006130": ("jr. boogie 2", "zombie lupin", "golden stirge", "rafflesia"),
    "010006140": ("golden stirge", "rafflesia", "myewood"),
    "010006150": ("fairy 4", "echopus", "myewood"),
    "010006160": ("zombie mushroom", "zombie lupin", "duskmander", "rotten mushroom"),
    "010006161": ("fairy 2", "rotten mushroom", "sporewood"),
    "010006162": ("jr. boogie 1", "golden stirge", "rotten mushroom", "sporewood"),
}
REGIONAL_OVERLAP_MAPS = frozenset(_REGIONAL_MONSTERS)
_REGIONAL_VISUAL_FAMILIES = {
    "fairy 2": "fairy", "fairy 3": "fairy", "fairy 4": "fairy",
    "jr. boogie 1": "jr. boogie", "jr. boogie 2": "jr. boogie",
}
_CLOSE_PROBE_FAMILIES = frozenset(("aqumander", "duskmander", "fairy", "golden stirge", "jr. boogie",
                                  "lupin", "rocky mask", "zombie mushroom"))
_SKELETON_ROSTER = frozenset(("skeledog", "mummydog", "skeleton soldier", "officer skeleton", "commander skeleton"))
_TOMB_DOG_MAPS = frozenset(("010004134", "010004135", "010004136"))
_TOMB_DOGS = frozenset(("skeledog", "mummydog"))
_DEFAULT_NEAR_X = 132


@lru_cache(maxsize=1)
def _tomb_motion_sprites():
    path = Path(__file__).with_name("vision_assets") / "cw_tomb_motion.npz"
    with np.load(path, allow_pickle=False) as data:
        sprites = {}
        for name in _TOMB_DOGS:
            keys = sorted(key for key in data.files if key.startswith(name + "_"))
            poses = [(cv2.cvtColor(data[key], cv2.COLOR_BGRA2GRAY), data[key][:, :, 3]) for key in keys]
            sprites[name] = tuple(poses[:-2]), tuple(poses[-2:])
        return sprites


def _tomb_pose_matches(scene, sprites, proposal, left, top):
    _, _, width, _ = proposal
    for sprite, alpha in sprites:
        for scale in (.86, 1., 1.14):
            target_width = round(width * scale)
            target_height = round(target_width * sprite.shape[0] / sprite.shape[1])
            if not 14 <= target_width <= scene.shape[1] or not 14 <= target_height <= scene.shape[0]:
                continue
            dimensions = (target_width, target_height)
            glyph = cv2.resize(sprite, dimensions, interpolation=cv2.INTER_LINEAR)
            mask = np.uint8(cv2.resize(alpha, dimensions, interpolation=cv2.INTER_LINEAR) > 180)
            if np.count_nonzero(mask) < 35:
                continue
            for image, visible_mask in ((glyph, mask), (cv2.flip(glyph, 1), cv2.flip(mask, 1))):
                corr = cv2.matchTemplate(scene, image, cv2.TM_CCOEFF_NORMED, mask=visible_mask)
                corr[~np.isfinite(corr)] = -1
                _, similarity, _, (dx, dy) = cv2.minMaxLoc(corr)
                rect = (left + dx, top + dy, target_width, target_height)
                if similarity >= .74 and _iou(rect, proposal) >= .48:
                    yield similarity, rect


def _match_tomb_motion_sprite(frame, label, proposal):
    score, x, y, width, height = proposal
    left, top = max(0, x - 16), max(0, y - 16)
    right, bottom = min(frame.shape[1], x + width + 16), min(frame.shape[0], y + height + 16)
    scene = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    try:
        corpses, live = _tomb_motion_sprites()[label]
    except (OSError, ValueError, KeyError):
        return None
    motion = max(_tomb_pose_matches(scene, live, proposal[1:5], left, top), default=None)
    if motion is None:
        return None
    fallen = max(_tomb_pose_matches(scene, corpses, proposal[1:5], left, top), default=None)
    if fallen is not None and fallen[0] >= motion[0] - .025:
        return None
    return (score, *motion[1])


def regional_visual_family(name):
    name = name.casefold().strip()
    return _REGIONAL_VISUAL_FAMILIES.get(name, name)


def _player_detail_bounds(player):
    x, y, w, h = player
    return x + w // 4, y + h // 12, x + 3 * w // 4, y + 7 * h // 12


def match_recent_player(frame, source, player, *, radius=10, max_error=0.015):
    if frame.shape != source.shape:
        return None
    x, y, w, h = player
    left, top, right, bottom = _player_detail_bounds(player)
    if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
        return None
    template = source[top:bottom, left:right]
    if template.shape[0] < 12 or template.shape[1] < 8 or float(template.std()) < 16:
        return None
    sx, sy = max(0, left - radius), max(0, top - radius)
    search = frame[sy:bottom + radius, sx:right + radius]
    errors = cv2.matchTemplate(search, template, cv2.TM_SQDIFF_NORMED)
    error, _, (dx, dy), _ = cv2.minMaxLoc(errors)
    if not math.isfinite(error) or error > max_error:
        return None
    if radius > 10:
        separation = max(6, w // 6)
        errors[max(0, dy - separation):dy + separation + 1,
               max(0, dx - separation):dx + separation + 1] = 1.0
        alternative, _, _, _ = cv2.minMaxLoc(errors)
        if alternative <= min(max_error, error + 0.003):
            return None
    return x + sx + dx - left, y + sy + dy - top, w, h


def recheck_recent_player(frame, source, previous, current, age):
    if current is None:
        if age <= .085:
            return match_recent_player(frame, source, previous), False
        if age <= .20:
            radius = min(24, round(10 + (age - .085) * 125))
            return match_recent_player(frame, source, previous, radius=radius, max_error=.012), False
        return None, False
    if age > .085:
        return None, False
    x, y, w, h = current
    px, py, pw, ph = previous
    jump = max(abs(x + w / 2 - px - pw / 2), abs(y + h - py - ph))
    if jump <= max(24, 240 * age + 7):
        return None, False
    return match_recent_player(frame, source, previous), True


def _intersection(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right = min(a[0] + a[2], b[0] + b[2])
    bottom = min(a[1] + a[3], b[1] + b[3])
    return x, y, max(0, right - x), max(0, bottom - y)


def _area(rect):
    return rect[2] * rect[3]


def filter_avatar_copies(frame, player, reference, previous, monsters):
    if not monsters or frame.shape != reference.shape:
        return monsters, ()
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = _player_detail_bounds(previous)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return monsters, ()
    patch = reference[y1:y2, x1:x2]
    if min(patch.shape[:2]) < 12 or float(patch.std()) < 16:
        return monsters, ()
    px, _, pw, ph = player
    kept, copies = [], []
    for mob in monsters:
        _, x, y, w, h = mob
        offset = abs(x + w / 2 - px - pw / 2)
        if (max(20, .40 * pw) <= offset <= 132 and .60 * pw <= w <= 1.55 * pw
                and .65 * ph <= h <= 1.45 * ph):
            region = frame[max(0, y - 5):min(height, y + max(2 * h // 3, patch.shape[0] + 3)),
                           max(0, x + w // 10):min(width, x + 9 * w // 10)]
            if region.shape[0] >= patch.shape[0] and region.shape[1] >= patch.shape[1]:
                error, _, _, _ = cv2.minMaxLoc(cv2.matchTemplate(region, patch, cv2.TM_SQDIFF_NORMED))
                if math.isfinite(error) and error <= .012:
                    copies.append(mob[1:5])
                    continue
        kept.append(mob)
    return kept, tuple(copies)


class _TombPreviewJob:
    """Time a Tomb I group job without changing its result or waiting policy."""

    def __init__(self, detect):
        self.detect = detect
        self.queued_at = time.perf_counter()
        self.started_at = self.completed_at = None

    def __call__(self, scope, started, frame):
        self.started_at = time.perf_counter()
        result = self.detect(scope, started, frame)
        self.completed_at = time.perf_counter()
        return result


class NearbyMobDetector:
    def __init__(self, model_path, log, *, regional_model_path=None, regional_gpu_device=None,
                 skeleton_model_path=None, tomb_group_model_path=None):
        self.model_path = model_path
        self.regional_model_path = regional_model_path
        self.skeleton_model_path = skeleton_model_path
        self._tomb_group_model_path = tomb_group_model_path
        self._regional_gpu_device = regional_gpu_device
        self.log = log
        self._detector = None
        self._regional_detector = None
        self._regional_detector_path = None
        self._regional_labels = {}
        self._regional_class_groups = ()
        self._skeledog_label = None
        self._soldier_cpu_detector = None
        self._soldier_probe_failed = False
        self._executor = None
        self._pending = None
        self._pending_regional = False
        self._sample = None
        self._context = None
        self._request_context = object()
        self._next_at = 0.0
        self._failed = False
        self._regional_failed = False
        self._preview_detector = None
        self._tomb_group_detector = None
        self._preview_executor = None
        self._preview_pending = None
        self._preview_pending_owner = None
        self._preview_sample = None
        self._preview_sample_owner = None
        self._preview_next_at = self._group_preview_next_at = 0.0
        self._preview_epoch = object()
        self._preview_pending_epoch = self._preview_epoch
        self._preview_map = None
        self._preview_failed = False
        self._group_specialist_failed = False
        self._tomb_preview_job = None
        self._tomb_preview_timings = []
        self._tomb_preview_report_at = 0.0
        self.group_review_pending = False
        self.group_preview_status = "unavailable"
        self._tomb_marks = ()
        self._tomb_sample = None
        self.tomb_hops = ()
        self._closed = False

    @staticmethod
    def _horizontal_distance(player, mob):
        _, x, _, w, _ = mob
        px, _, pw, _ = player
        return abs(x + w / 2 - px - pw / 2)

    @classmethod
    def _near(cls, player, mob, horizontal=_DEFAULT_NEAR_X):
        _, _, y, w, h = mob
        _, py, _, ph = player
        foot = py + ph
        return (w >= 8 and h >= 16
                and cls._horizontal_distance(player, mob) <= horizontal
                and foot - 100 <= y + h / 2 <= foot + 8)

    @staticmethod
    def _overlap_visible(player, monsters):
        px, py, pw, ph = player
        return any(min(x + w, px + pw) - max(x, px) >= .15 * min(w, pw)
                   and y < py + ph + 8 and y + h > py
                   for _, x, y, w, h in monsters)

    @staticmethod
    def _other_player(mob, player, candidates, primary=()):
        rect = mob[1:5]
        area = _area(rect)
        covered_limit = .80 * area
        own_inside = _intersection(rect, player)
        own_area = _area(own_inside)
        own_overlap = _iou(player, rect)
        if own_overlap >= .90:
            return True
        x, y, w, h = rect
        px, py, pw, ph = player
        covers_head = x <= px + pw / 2 < x + w and y <= py + ph / 8 < y + h
        if covers_head and own_area >= covered_limit:
            nearby_enemy = any(known[0] >= .60 and NearbyMobDetector._near(player, known)
                               and _iou(player, known[1:5]) < .50 for known in primary)
            if not nearby_enemy:
                return True
        for box in candidates:
            player_similarity = _iou(box, player)
            if player_similarity >= .90:
                continue
            other_inside = _intersection(rect, box)
            other_area = _area(other_inside)
            if other_area >= covered_limit:
                return True
            if player_similarity >= .50:
                continue
            joint_area = own_area + other_area - _area(_intersection(own_inside, other_inside))
            other_overlap = _iou(box, rect)
            if other_overlap >= .65 or (min(own_area, other_area) >= .18 * area and joint_area >= covered_limit):
                return True
            if min(other_overlap, own_overlap) >= .40 and w >= 1.45 * max(box[2], pw):
                return True
        return False

    @classmethod
    def _new_box(cls, mob, player, primary, horizontal=_DEFAULT_NEAR_X):
        return (cls._near(player, mob, horizontal)
                and not any(_iou(mob[1:5], known[1:5]) >= 0.35 for known in primary))

    @staticmethod
    def _load_detector(model_path, confidence, *, gpu_device=None):
        if __package__:
            from .yolo_detector import YoloDetector
        else:
            from yolo_detector import YoloDetector

        path = str(model_path)
        config = {
            "yolo_cw_model": path, "yolo_conf": confidence,
            "yolo_force_cpu": gpu_device is None, "yolo_threads": 2,
        }
        if gpu_device is not None:
            config["yolo_gpu_device"] = str(gpu_device)
        return YoloDetector(path, config=config)

    def _detect(self, frame, player, primary=(), player_candidates=()):
        if self._detector is None:
            self._detector = self._load_detector(self.model_path, 0.25)
        _, boxes = self._detector.detect(frame)
        if not self._detector.available:
            raise RuntimeError(self._detector.load_error)
        def eligible(box):
            return self._new_box(box, player, primary) and not self._other_player(box, player, player_candidates, primary)

        best = max((box for box in boxes if eligible(box)), default=None)
        height, width = frame.shape[:2]
        if best is not None or width <= 960 or height < 540:
            return best

        px, py, pw, ph = player
        left = max(0, min(width - 960, round(px + pw / 2 - 480)))
        top = max(0, min(height - 540, py + ph - 378))
        _, local = self._detector.detect(frame[top:top + 540, left:left + 960])
        boxes = ((score, x + left, y + top, w, h) for score, x, y, w, h in local)
        return max((box for box in boxes if eligible(box)), default=None)

    @classmethod
    def _regional_eligible(cls, mob, player, primary, player_candidates, horizontal=_DEFAULT_NEAR_X):
        return (abs(mob[2] + mob[4] - player[1] - player[3]) <= 30
                and cls._new_box(mob, player, primary, horizontal)
                and not cls._other_player(mob, player, player_candidates, primary))

    @staticmethod
    def _tomb_offset(player, mob):
        _, x, y, w, h = mob
        px, py, pw, ph = player
        return x + w / 2 - px - pw / 2, y + h - py - ph

    @classmethod
    def _tomb_hop_origin(cls, player, mob, marks):
        dx, feet = cls._tomb_offset(player, mob)
        if not -76 <= feet < -30:
            return None
        for previous, old_player, _, grounded_at in marks:
            old_dx, old_feet = cls._tomb_offset(old_player, previous)
            lift = old_feet - feet
            if (abs(dx - old_dx) <= 28 and -34 <= lift <= 47
                    and (old_feet < -30 or lift >= 9)
                    and .57 <= mob[3] / previous[3] <= 1.55
                    and .45 <= mob[4] / previous[4] <= 2.15):
                return grounded_at
        return None

    def _remember_tomb_motion(self, player, primary, actors, hops, now, horizontal):
        marks = [(box, player, now, now) for box in primary
                 if box[0] >= .63 and self._regional_eligible(box, player, (), actors, horizontal)]
        for hop in hops:
            grounded_at = self._tomb_hop_origin(player, hop, self._tomb_marks)
            if grounded_at is not None:
                marks.append((hop, player, now, grounded_at))
        offsets = [self._tomb_offset(player, box) for box, *_ in marks]
        for mark in self._tomb_marks:
            box, old_player, stamp, grounded_at = mark
            dx, dy = self._tomb_offset(old_player, box)
            if (now - stamp <= .18 and now - grounded_at <= .62
                    and not any(abs(dx - x) <= 20 and abs(dy - y) <= 30 for x, y in offsets)):
                marks.append(mark)
        self._tomb_marks = tuple(marks[:12])

    @staticmethod
    def _regional_crop(frame, player, width, detector, class_groups, cache=None):
        height = min(frame.shape[0], round(width * .67))
        px, py, pw, ph = player
        left = max(0, min(frame.shape[1] - width, round(px + pw / 2 - width / 2)))
        top = max(0, min(frame.shape[0] - height, round(py + ph - height * .63)))
        key = detector, left, top, width, height
        detections = cache.get(key) if cache is not None else None
        if detections is None:
            detections = detector._onnx_forward(
                frame[top:top + height, left:left + width], equivalent_classes=class_groups)
            if cache is not None:
                cache[key] = detections
        return left, top, height, detections

    def _regional_view(self, frame, player, primary, player_candidates, width, labels, *,
                       skeleton_recovery_x=_DEFAULT_NEAR_X, tomb_probe=None, crop_cache=None):
        left, top, _, detections = self._regional_crop(
            frame, player, width, self._regional_detector, self._regional_class_groups, crop_cache)
        fairy_views = getattr(self, "_fairy_views", None)
        fairy_raw = fairy_views.get(width) if fairy_views is not None else None
        result = []
        for label, confidence, x1, y1, x2, y2 in detections:
            if label not in labels:
                continue
            mob = (confidence, left + int(x1), top + int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))
            if (fairy_raw is not None and self._regional_labels.get(label) == "fairy"
                    and confidence >= .32 and self._new_box(mob, player, primary)
                    and abs(mob[2] + mob[4] - player[1] - player[3]) <= 30):
                fairy_raw.append(mob)
            if (tomb_probe is not None and confidence >= .55 and self._regional_labels[label] in _TOMB_DOGS
                    and self._horizontal_distance(player, mob) <= skeleton_recovery_x
                    and self._tomb_hop_origin(player, mob, tomb_probe[0]) is not None
                    and not self._other_player(mob, player, player_candidates, primary)):
                tomb_probe[1].setdefault(width, []).append((label, mob))
            if self._regional_eligible(mob, player, primary, player_candidates):
                result.append((label, mob))
            elif (skeleton_recovery_x > _DEFAULT_NEAR_X and confidence >= .55
                  and self._regional_labels.get(label) in _TOMB_DOGS
                  and self._regional_eligible(mob, player, primary, player_candidates, skeleton_recovery_x)
                  and has_monster_health_bar(frame, mob[1:5])):
                result.append((label, mob))
        return result

    def _detect_regional(self, frame, map_id, player, primary=(), player_candidates=(), **options):
        try:
            return self._detect_regional_once(frame, map_id, player, primary, player_candidates, **options)
        except Exception:
            if self._regional_gpu_device is None:
                raise
            self._disable_regional_gpu()
        return self._detect_regional_once(frame, map_id, player, primary, player_candidates, **options)

    def _disable_regional_gpu(self):
        self._regional_gpu_device = None
        self._regional_detector = None
        self._regional_detector_path = None
        self._regional_labels.clear()
        self._regional_class_groups = ()
        self._skeledog_label = None

    def _ensure_regional_detector(self, roster):
        model_path = (self.skeleton_model_path if self.skeleton_model_path and _SKELETON_ROSTER & roster
                      else self.regional_model_path)
        if self._regional_detector is None or self._regional_detector_path not in (None, model_path):
            if self._regional_gpu_device is None:
                detector = self._load_detector(model_path, 0.18)
            else:
                detector = self._load_detector(model_path, 0.18, gpu_device=self._regional_gpu_device)
            if not detector._ensure_loaded() or detector.backend != "onnx":
                raise RuntimeError(detector.load_error or "区域补检需要 ONNX 模型")
            if detector.provider_used == "CPUExecutionProvider":
                self._regional_gpu_device = None
            elif detector.provider_used != "DmlExecutionProvider":
                raise RuntimeError("区域 GPU 补检需要 DirectML")
            self._regional_labels = {label: regional_visual_family(detector.names[label]) for label in detector.monster_ids}
            family_labels = {}
            for label, family in self._regional_labels.items():
                family_labels.setdefault(family, []).append(label)
            self._regional_class_groups = tuple(sorted(ids) for ids in family_labels.values() if len(ids) > 1)
            self._skeledog_label = next((label for label, name in self._regional_labels.items() if name == "skeledog"),
                                         None)
            self._regional_detector = detector
            self._regional_detector_path = model_path

    def _detect_regional_once(self, frame, map_id, player, primary, player_candidates, *,
                              skeleton_recovery_x=_DEFAULT_NEAR_X, tomb_probe=None, crop_cache=None):
        wide = min(frame.shape[1], 896)
        if wide < 736:
            return None
        roster = {regional_visual_family(name) for name in _REGIONAL_MONSTERS[map_id]}
        self._ensure_regional_detector(roster)
        labels = {label for label, name in self._regional_labels.items() if name in roster}
        if not labels:
            return None
        options = {"skeleton_recovery_x": skeleton_recovery_x} if (
            map_id in _TOMB_DOG_MAPS and skeleton_recovery_x > _DEFAULT_NEAR_X) else {}
        if tomb_probe is not None:
            options.update(skeleton_recovery_x=skeleton_recovery_x, tomb_probe=tomb_probe)
        if crop_cache is not None:
            options["crop_cache"] = crop_cache
        dog = self._skeledog_label if wide >= 832 and self._skeledog_label in labels else None
        small = self._regional_view(frame, player, primary, player_candidates, 640,
                                    labels - {dog}, **options) if labels - {dog} else []
        fairy_views = getattr(self, "_fairy_views", None)
        if not small and dog is None and not (fairy_views and fairy_views[640]) and tomb_probe is None:
            return self._zoomed_regional_box(frame, player, primary, player_candidates, labels)
        large = self._regional_view(frame, player, primary, player_candidates, wide, labels, **options)
        outer_candidates = []
        search_outer = skeleton_recovery_x > _DEFAULT_NEAR_X and map_id in _TOMB_DOG_MAPS
        if search_outer:
            outer_candidates.append(self._regional_consensus(small, large, .55, .70, .55))
            small = [(label, mob) for label, mob in small
                     if self._horizontal_distance(player, mob) <= _DEFAULT_NEAR_X]
            inner_large = [(label, mob) for label, mob in large
                           if self._horizontal_distance(player, mob) <= _DEFAULT_NEAR_X]
        else:
            inner_large = large
        strongest = self._regional_consensus(small, inner_large, .32, .55, .55, self._regional_labels)
        if dog is not None:
            dog_wide = [(label, mob) for label, mob in large if label == dog]
            if dog_wide or (tomb_probe and any(label == dog for label, _ in tomb_probe[1].get(wide, ()))):
                mid = self._regional_view(frame, player, primary, player_candidates, 768, {dog}, **options)
                if search_outer:
                    outer_candidates.append(self._regional_consensus(mid, dog_wide, .55, .70, .68))
                    dog_wide = [(label, mob) for label, mob in inner_large if label == dog]
                    mid = [(label, mob) for label, mob in mid
                           if self._horizontal_distance(player, mob) <= _DEFAULT_NEAR_X]
                confirmed = self._regional_consensus(mid, dog_wide, .18, .33, .68)
                strongest = max((box for box in (strongest, confirmed) if box is not None), default=None)
        if tomb_probe is not None:
            _, views, hops = tomb_probe
            for crop_width in (640, 768):
                for label, box in views.get(crop_width, ()):
                    match = self._regional_consensus(
                        ((label, box),), views.get(wide, ()), .55, .70, .60)
                    if match is not None and not any(_iou(match[1:5], prior[1:5]) >= .35 for prior in hops):
                        proved = _match_tomb_motion_sprite(frame, self._regional_labels[label], match)
                        if proved is not None and self._tomb_hop_origin(player, proved, tomb_probe[0]) is not None:
                            hops.append(proved)
        if strongest is None:
            strongest = max((mob for mob in outer_candidates if mob is not None), default=None)
        return strongest or self._zoomed_regional_box(frame, player, primary, player_candidates, labels)

    def _tomb_soldier_model(self):
        if self._regional_gpu_device is not None:
            try:
                self._ensure_regional_detector({"skeleton soldier"})
            except Exception:
                self._disable_regional_gpu()
            else:
                return self._regional_detector, self._regional_class_groups
        if self._soldier_cpu_detector is None:
            detector = self._load_detector(self.skeleton_model_path, .18)
            if not detector._ensure_loaded() or detector.backend != "onnx":
                raise RuntimeError(detector.load_error or "骷髅士兵补检需要 ONNX 模型")
            self._soldier_cpu_detector = detector
        return self._soldier_cpu_detector, ()

    def recover_tomb_soldiers(self, frame, player, primary, actors, *, crop_cache=None):
        if self._closed or not self.skeleton_model_path or self._soldier_probe_failed or frame.shape[1] < 736:
            return ()
        try:
            return self._recover_tomb_soldiers(frame, player, primary, actors, crop_cache)
        except Exception as error:
            if self._regional_gpu_device is not None:
                self._disable_regional_gpu()
            else:
                self._soldier_probe_failed = True
                self.log(f"骷髅士兵补检失败：{error}")
            return ()

    @staticmethod
    def merge_tomb_soldiers(primary, soldiers):
        def replaces(soldier, old):
            confidence, x, y, w, h = soldier
            score, ox, oy, ow, oh = old
            return (confidence >= .65 and score < .40
                    and abs(x + w / 2 - ox - ow / 2) <= .30 * w
                    and abs(y + h / 2 - oy - oh / 2) <= .30 * h
                    and _area(_intersection(soldier[1:5], old[1:5])) >= .80 * ow * oh)

        return (*(old for old in primary if not any(replaces(soldier, old) for soldier in soldiers)), *soldiers)

    def _recover_tomb_soldiers(self, frame, player, primary, actors, crop_cache):
        detector, class_groups = self._tomb_soldier_model()
        soldier_ids = {label for label in detector.monster_ids
                       if regional_visual_family(detector.names[label]) == "skeleton soldier"}

        def view(width, threshold):
            left, top, height, detections = self._regional_crop(frame, player, width, detector, class_groups, crop_cache)
            for label, confidence, x1, y1, x2, y2 in detections:
                if (label in soldier_ids and confidence >= threshold
                        and x1 >= 6 and y1 >= 6 and x2 <= width - 6 and y2 <= height - 6):
                    box = (confidence, left + int(x1), top + int(y1), int(x2 - x1), int(y2 - y1))
                    if self._regional_eligible(box, player, primary, actors, horizontal=300):
                        yield box

        # The regional detector can have already evaluated these crops on this frame.
        near = sorted(view(640, .38), reverse=True)
        if not near:
            return ()
        alternate_width = min(frame.shape[1], 768)
        cached_width = min(frame.shape[1], 896)
        has_wide_crop = (cached_width != alternate_width and crop_cache is not None
                         and any(key[0] is detector and key[3] == cached_width for key in crop_cache))
        confirmation_widths = (cached_width, alternate_width) if has_wide_crop else (alternate_width,)
        recovered = []
        for width in confirmation_widths:
            wide = list(view(width, .40))
            unmatched = []
            for box in near:
                if any(_iou(box[1:5], known[1:5]) >= .35 for known in recovered):
                    continue
                overlap, index = max(((_iou(box[1:5], other[1:5]), index) for index, other in enumerate(wide)),
                                     default=(0., -1))
                if overlap < .60:
                    unmatched.append(box)
                elif not matches_fallen_tomb_soldier(frame, box[1:5]):
                    recovered.append(box)
                    wide.pop(index)
            if not unmatched:
                break
            near = unmatched
        return tuple(recovered)

    def _zoomed_regional_box(self, frame, player, primary, actors, labels):
        labels = {label for label in labels if self._regional_labels[label] in _CLOSE_PROBE_FAMILIES}
        if not labels:
            return None
        first = self._regional_view(frame, player, primary, actors, 416, labels)
        if not first:
            return None
        second = self._regional_view(frame, player, primary, actors, 560, labels)
        match = self._regional_consensus(first, second, .24, .52, .48, self._regional_labels)
        if match is None:
            return None
        px, _, pw, ph = player
        _, x, _, width, _ = match
        return match if abs(x + width / 2 - px - pw / 2) <= max(54, ph) else None

    @staticmethod
    def _regional_consensus(first_view, second_view, minimum, strong, overlap, families=None):
        families = families or {}
        matches = (max(first, second) for first_label, first in first_view for second_label, second in second_view
                   if families.get(first_label, first_label) == families.get(second_label, second_label)
                   and min(first[0], second[0]) >= minimum
                   and max(first[0], second[0]) >= strong and _iou(first[1:5], second[1:5]) >= overlap)
        return max(matches, default=None)

    def set_fairy_owner_mask(self, frame, owner_mask):
        self._fairy_owner_input = (frame, owner_mask)

    def _prove_fairy_box(self, frame, player, owner_mask, primary, actors, views):
        others = list(actors)
        if player in others:
            # The current confirmed player can contribute one expanded detector box. Keep
            # every other candidate, including nearby bodies that overlap that box.
            others.remove(player)
        pairs = ((max(first, second), first, second) for first in views[640] for second in views[896]
                 if max(first[0], second[0]) >= .55 and _iou(first[1:5], second[1:5]) >= .55)
        for anchor, first, second in sorted(pairs, reverse=True)[:2]:
            if (not self._other_player(anchor, player, actors, primary)
                    or not self._regional_eligible(anchor, owner_mask, primary, others)):
                continue
            for match in fairy_sprite_matches(frame, owner_mask, anchor):
                if (min(_iou(match[1:5], first[1:5]), _iou(match[1:5], second[1:5])) >= .46
                        and self._regional_eligible(match, owner_mask, primary, others)):
                    return match
        return None

    @staticmethod
    def _match(frame, player, source, original_player, mob, horizontal=_DEFAULT_NEAR_X):
        if not mob or frame.shape != source.shape:
            return None
        if max(abs(player[i] - original_player[i]) for i in range(4)) > 20:
            return None
        if frame is source:
            return mob
        score, x, y, w, h = mob
        height, width = frame.shape[:2]
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            return None
        template = source[y:y + h, x:x + w]
        left, top = max(0, x - 14), max(0, y - 14)
        right, bottom = min(width, x + w + 14), min(height, y + h + 14)
        comparison = cv2.matchTemplate(frame[top:bottom, left:right], template, cv2.TM_SQDIFF_NORMED)
        error, _, (dx, dy), _ = cv2.minMaxLoc(comparison)
        if not math.isfinite(error) or error > 0.025:
            return None
        match = (score, left + dx, top + dy, w, h)
        return match if NearbyMobDetector._near(player, match, horizontal) else None

    @staticmethod
    def _in_group_box(mob, bounds):
        _, x, y, w, h = mob[:5]
        l, t, r, b = bounds
        return l <= x + w / 2 <= r and t <= y + h / 2 <= b

    @staticmethod
    def _same_health_bar(a, b):
        return abs(a[0] - b[0]) <= 8 and abs(a[1] - b[1]) <= 4

    def _group_guide_pair(self, frame, bounds):
        left, top, right, bottom = bounds
        guides = monster_health_bar_centers(frame, (left - 25, top - 75, right + 25, bottom))
        return bool(guides and any(not self._same_health_bar(guides[0], guide) for guide in guides[1:]))

    def _poll_skeleton_preview(self, scope, timeout=0.0, *, preserve_recent=False):
        future = self._preview_pending
        if future is None or (not future.done() and not timeout):
            return
        job = self._tomb_preview_job
        try:
            result = future.result(timeout=timeout)
        except Exception as error:
            if timeout and isinstance(error, TimeoutError):
                return
            self._preview_pending = self._tomb_preview_job = None
            if self._preview_pending_epoch is self._preview_epoch:
                self._preview_failed = True
                self.log(f"古墓怪物预览补检失败：{error}")
            return
        self._preview_pending = self._tomb_preview_job = None
        if self._preview_pending_epoch is self._preview_epoch and result[0] == scope:
            # Keep a still-fresh positive sample when a newer job missed the
            # monsters during occlusion. The caller rechecks current pixels.
            old = self._preview_sample
            if (not preserve_recent or any(result[3:]) or old is None
                    or not 0 <= time.monotonic() - old[1] <= _WORLD_GROUP_SAMPLE_AGE):
                self._preview_sample = result
                self._preview_sample_owner = self._preview_pending_owner
            if job is not None and job.completed_at is not None:
                collected_at = time.perf_counter()
                self._tomb_preview_timings.append((
                    job.started_at - job.queued_at, job.completed_at - job.started_at,
                    collected_at - job.completed_at,
                ))

    def _report_tomb_preview_timing(self, now):
        samples = self._tomb_preview_timings
        if not samples or now < self._tomb_preview_report_at:
            return
        self._tomb_preview_timings = []
        self._tomb_preview_report_at = now + _TOMB_PREVIEW_REPORT_INTERVAL
        latency_fields = []
        for index, stage in enumerate(("queue", "worker", "collect")):
            values = sorted(sample[index] * 1000 for sample in samples)
            for percentile in (50, 95):
                value = values[math.ceil(len(values) * percentile / 100) - 1]
                latency_fields.append(f"{stage}_p{percentile}_ms={value:.1f}")
        self.log(f"[墓地补检耗时] jobs={len(samples)} {' '.join(latency_fields)}")

    @staticmethod
    def _overlaps_world_death(mob, dying):
        _, x, y, w, h = mob[:5]
        return any(
            abs(x + w / 2 - dx - dw / 2) <= max(w, dw) / 2
            and abs(y + h / 2 - dy - dh / 2) <= max(h, dh) / 2
            for _, dx, dy, dw, dh in dying
        )

    @staticmethod
    def _world_group_anchor(mob, confirmed, dying):
        score, _, _, w, h = mob[:5]
        if (not confirmed or dying is None or not math.isfinite(score)
                or score < _WORLD_GROUP_CONFIDENCE or min(w, h) < 18
                or NearbyMobDetector._overlaps_world_death(mob, dying)):
            return None
        rect = mob[1:5]
        anchor = max((tuple(known[1:5]) for known in confirmed), key=lambda known: _iou(rect, known))
        return anchor if _iou(rect, anchor) >= _WORLD_GROUP_ANCHOR_IOU else None

    def _preview_current_skeletons(self, frame, primary, player, player_candidates, group_model, now,
                                  *, world_frame=False, bounds=None, world_confirmed=(), world_dying=None):
        sample = self._preview_sample
        max_age = _WORLD_GROUP_SAMPLE_AGE if world_frame else .48
        if sample is None or not 0 <= now - sample[1] <= max_age:
            return ()
        if world_frame:
            owner = self._preview_sample_owner
            if (world_dying is None or bounds is None or player is None or owner is None
                    or max(abs(current - previous) for current, previous in zip(player[:4], owner)) > 20):
                return ()
        _, _, original, boxes = sample[:4]
        tracked = [(mob, False) for mob in boxes]
        if world_confirmed and len(sample) > 4 and now - sample[1] <= _WORLD_GROUP_SAMPLE_AGE:
            tracked.extend((mob, True) for mob in sample[4])
        current = []
        used_bars = []
        if group_model:
            used_bars = [bar for known in primary if (bar := monster_health_bar_for_box(frame, known[1:5])) is not None]
        for mob, barless in tracked:
            anchor = mob[1:5]
            match = self._match(frame, anchor, original, anchor, mob)
            if (match is None
                    or any(_iou(match[1:5], known[1:5]) >= .35 for known in (*primary, *current))
                    or (player is not None and self._other_player(match, player, player_candidates, primary))):
                continue
            if world_frame and (not self._in_group_box(match, bounds)
                                or self._overlaps_world_death(match, world_dying)):
                continue
            bar = monster_health_bar_for_box(frame, match[1:5])
            if barless or (world_frame and bar is None):
                confirmed = self._world_group_anchor(match, world_confirmed, world_dying)
                # A fresh box that already covers the reference must not be
                # counted again through a differently aligned barless match.
                if confirmed is None or any(_iou(confirmed, known[1:5]) >= .35
                                            for known in (*primary, *current)):
                    continue
            elif bar is None:
                continue
            if group_model and bar is not None:
                if any(self._same_health_bar(bar, used) for used in used_bars):
                    continue
                used_bars.append(bar)
            current.append(match)
        return tuple(current)

    def preview_skeletons(self, frame, map_id, primary=(), *, player=None, player_candidates=(),
                          for_group=False, group_attack_box=None, world_frame=False,
                          world_confirmed=(), world_dying=None):
        """Rematch cached Tomb I detections on each world frame without waiting for inference."""
        self.group_review_pending = False
        self.group_preview_status = "unavailable"
        if self._closed or self._preview_failed or map_id not in _TOMB_DOG_MAPS:
            return ()
        group_model = for_group and self._tomb_group_model_path is not None
        asset = self._tomb_group_model_path if group_model else self.skeleton_model_path
        if asset is None:
            return ()
        now = time.monotonic()
        scope = (map_id, "group") if group_model else map_id
        if scope != self._preview_map:
            self._preview_sample = self._preview_sample_owner = None
            self._preview_map = scope
            self._preview_epoch = object()
            self._preview_next_at = self._group_preview_next_at = 0.0

        group_bounds = group_model and player is not None and group_attack_box is not None
        bounds = attack_box_bounds(player, *group_attack_box) if group_bounds else None
        measure_timing = map_id == TOMB_I and group_model
        world_frame = measure_timing and (world_frame or bool(world_confirmed) or world_dying is not None)
        world_options = {}
        current_options = {}
        if world_frame:
            confirmed = tuple(mob for mob in world_confirmed if bounds is not None and self._in_group_box(mob, bounds))
            dying = tuple(world_dying) if world_dying is not None else None
            if confirmed and dying is not None:
                world_options = dict(world_confirmed=confirmed, world_dying=dying)
            current_options = dict(world_frame=True, bounds=bounds, world_confirmed=confirmed, world_dying=dying)

        self._poll_skeleton_preview(scope, preserve_recent=world_frame)
        if measure_timing:
            self._report_tomb_preview_timing(now)
        if self._preview_failed:
            return ()
        current = self._preview_current_skeletons(
            frame, primary, player, player_candidates, group_model, now, **current_options)
        self.group_preview_status = "current_candidate" if current else "no_current_candidate"
        if bounds is not None:
            if sum(self._in_group_box(mob, bounds) for mob in (*primary, *current)) >= 2:
                return current
            self.group_review_pending = self._group_guide_pair(frame, bounds)
        wait = 0.
        if self._preview_pending is not None:
            if not current:
                self.group_preview_status = "inference_pending"
        else:
            priority = (self.group_review_pending or bool(world_options)) and now >= self._group_preview_next_at
            if not priority and now < self._preview_next_at:
                if not current and self._preview_sample is None:
                    self.group_preview_status = "waiting_for_retry"
                return current
            if self._preview_executor is None:
                self._preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="TombPreview")
            detect = self._run_tomb_group if group_model else self._run_skeleton_preview
            if priority and self.skeleton_model_path is not None and not self._group_specialist_failed:
                detect = partial(self._run_priority_tomb_group, bounds=bounds, player=player,
                                 player_candidates=tuple(player_candidates), primary=tuple(primary), **world_options)
            elif world_options:
                detect = partial(detect, **world_options)
            self._preview_pending_epoch = self._preview_epoch
            self._preview_pending_owner = tuple(player[:4]) if player is not None else None
            if measure_timing:
                self._tomb_preview_job = detect = _TombPreviewJob(detect)
            self._preview_pending = self._preview_executor.submit(detect, scope, now, frame)
            self._preview_next_at = now + _PREVIEW_INTERVAL
            if not current:
                self.group_preview_status = "inference_queued"
            if priority:
                self._group_preview_next_at = now + _GROUP_PREVIEW_RETRY
                if not world_frame:
                    wait = _GROUP_PREVIEW_WAIT

        if not wait and (not world_frame or self._preview_pending is None or not self._preview_pending.done()):
            return current
        self._poll_skeleton_preview(scope, timeout=wait, preserve_recent=world_frame)
        if self._preview_pending is not None:
            if not current:
                self.group_preview_status = "priority_timeout"
            return current
        self.group_review_pending = False
        if self._preview_failed:
            self.group_preview_status = "unavailable"
            return ()
        current = self._preview_current_skeletons(
            frame, primary, player, player_candidates, group_model, time.monotonic(), **current_options)
        self.group_preview_status = "current_candidate" if current else "no_current_candidate"
        return current

    def _run_tomb_group(self, scope, started, frame, *, world_confirmed=(), world_dying=None):
        if not world_confirmed and not monster_health_bar_centers(frame):
            return scope, started, frame, ()
        detector = self._tomb_group_detector
        if detector is None:
            detector = self._load_detector(self._tomb_group_model_path, .60)
            if not detector._ensure_loaded() or detector.backend != "onnx":
                raise RuntimeError(detector.load_error or "古墓群攻补检需要 ONNX 模型")
            self._tomb_group_detector = detector
        roster = _TOMB_DOGS.intersection(_REGIONAL_MONSTERS[scope[0]])
        labels = {label for label in detector.monster_ids if regional_visual_family(detector.names[label]) in roster}
        boxes, used_bars, barless = [], [], []
        used_anchors = set()
        detections = detector._onnx_forward(frame, reject_dying_overlap=True)
        for label, score, x1, y1, x2, y2 in sorted(detections, key=lambda item: item[1], reverse=True):
            if label not in labels:
                continue
            rect = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
            bar = monster_health_bar_for_box(frame, rect) if rect[2] >= 14 and rect[3] >= 18 else None
            if bar is None:
                mob = (score, *rect)
                anchor = self._world_group_anchor(mob, world_confirmed, world_dying)
                if anchor is not None and anchor not in used_anchors:
                    barless.append(mob)
                    used_anchors.add(anchor)
            elif (not any(self._same_health_bar(bar, used) for used in used_bars)
                    and not any(_iou(rect, mob[1:5]) >= .5 for mob in boxes)):
                boxes.append((score, *rect))
                used_bars.append(bar)
        return scope, started, frame, tuple(boxes), tuple(barless)

    def _run_priority_tomb_group(self, scope, started, frame, *, bounds, player, player_candidates, primary,
                                 world_confirmed=(), world_dying=None):
        left, top, right, bottom = bounds
        height, width = frame.shape[:2]
        crop_width = min(width, max(640, right - left + 64))
        crop_height = min(height, max(round(crop_width * .67), bottom - top + 100))
        x = max(0, min(width - crop_width, (left + right) // 2 - crop_width // 2))
        y = max(0, min(height - crop_height, (top + bottom) // 2 - crop_height // 2))
        world_options = dict(world_confirmed=world_confirmed, world_dying=world_dying) if world_confirmed else {}
        try:
            detector = self._skeleton_preview_model()
            roster = _TOMB_DOGS.intersection(_REGIONAL_MONSTERS[scope[0]])
            labels = {label for label in detector.monster_ids
                      if regional_visual_family(detector.names[label]) in roster}
            raw = detector._onnx_forward(frame[y:y + crop_height, x:x + crop_width], reject_dying_overlap=True)
        except Exception as error:
            self._group_specialist_failed = True
            self.log(f"古墓群攻近景补检失败：{error}")
            return self._run_tomb_group(scope, started, frame, **world_options)

        boxes, used_bars, barless = [], [], []
        used_anchors = set()
        for label, score, l, t, r, b in sorted(raw, key=lambda item: item[1], reverse=True):
            if label not in labels or score < .65:
                continue
            rect = (x + int(l), y + int(t), int(r - l), int(b - t))
            mob = (score, *rect)
            if (min(rect[2:]) < 18 or not self._in_group_box(mob, bounds)
                    or self._other_player(mob, player, player_candidates, primary)
                    or any(_iou(rect, other[1:5]) >= .5 for other in (*boxes, *barless))):
                continue
            bar = monster_health_bar_for_box(frame, rect)
            if bar is None:
                anchor = self._world_group_anchor(mob, world_confirmed, world_dying)
                if anchor is not None and anchor not in used_anchors:
                    barless.append(mob)
                    used_anchors.add(anchor)
            elif not any(self._same_health_bar(bar, used) for used in used_bars):
                boxes.append(mob)
                used_bars.append(bar)
        if len(boxes) + len(barless) >= 2:
            return scope, started, frame, tuple(boxes), tuple(barless)
        fallback = self._run_tomb_group(scope, started, frame, **world_options)
        if world_options and (boxes or barless):
            return scope, started, frame, (*boxes, *fallback[3]), (*barless, *fallback[4])
        return fallback

    def _skeleton_preview_model(self):
        if self._preview_detector is None:
            detector = self._load_detector(self.skeleton_model_path, .55)
            if not detector._ensure_loaded() or detector.backend != "onnx":
                raise RuntimeError(detector.load_error or "古墓预览需要 ONNX 模型")
            self._preview_detector = detector
        return self._preview_detector

    def _run_skeleton_preview(self, map_id, started, frame):
        seeds = monster_health_bar_centers(frame)
        if not seeds:
            return map_id, started, frame, ()
        detector = self._skeleton_preview_model()
        labels = {label for label in detector.monster_ids
                  if regional_visual_family(detector.names[label]) in _TOMB_DOGS}
        height, width = frame.shape[:2]
        cx, cy = max(seeds, key=lambda point: (point[1], -abs(point[0] - width / 2)))
        views = []
        for view_width in (640, 896):
            view_width = min(view_width, width)
            view_height = min(round(view_width * .67), height)
            left = max(0, min(width - view_width, round(cx - view_width / 2)))
            top = max(0, min(height - view_height, round(cy + 63 - view_height * .63)))
            detections = detector._onnx_forward(frame[top:top + view_height, left:left + view_width])
            candidates = []
            for label, score, x1, y1, x2, y2 in detections:
                rect = (left + int(x1), top + int(y1), int(x2 - x1), int(y2 - y1))
                if label in labels and rect[2] >= 8 and rect[3] >= 16 and has_monster_health_bar(frame, rect):
                    candidates.append((label, (score, *rect)))
            views.append(candidates)
            if not candidates:
                return map_id, started, frame, ()
        boxes = sorted((max(a, b) for label, a in views[0] for other_label, b in views[1]
                        if label == other_label and max(a[0], b[0]) >= .72 and _iou(a[1:5], b[1:5]) >= .58),
                       reverse=True)
        selected = []
        for mob in boxes:
            if not any(_iou(mob[1:5], other[1:5]) >= .35 for other in selected):
                selected.append(mob)
        return map_id, started, frame, tuple(selected)

    def update(self, frame, context, player, primary, player_candidates=(), *,
               skeleton_recovery_x=_DEFAULT_NEAR_X, crop_cache=None):
        owner_input = getattr(self, "_fairy_owner_input", None)
        self._fairy_owner_input = None
        self.tomb_hops = ()
        if self._closed:
            return None
        map_id = context[0]
        recovery_x = _DEFAULT_NEAR_X
        if map_id in _TOMB_DOG_MAPS:
            try:
                recovery_x = min(320, max(_DEFAULT_NEAR_X, int(skeleton_recovery_x)))
            except (TypeError, ValueError, OverflowError):
                pass
        options = {"skeleton_recovery_x": recovery_x} if recovery_x > _DEFAULT_NEAR_X else {}
        regional = map_id in REGIONAL_OVERLAP_MAPS and self.regional_model_path is not None and not self._regional_failed
        perion = map_id in PERION_MAPS and not self._failed
        if player is None or not (regional or (perion and not self._overlap_visible(player, primary))):
            if self._context is not None:
                self.reset()
            return None
        if context is not self._context:
            self.reset()
            self._context = context

        now = time.monotonic()
        tomb = map_id in _TOMB_DOG_MAPS and self.skeleton_model_path is not None
        if tomb:
            self._remember_tomb_motion(player, primary, player_candidates, (), now, recovery_x)
        if self._pending is not None and self._pending.done():
            job, self._pending = self._pending, None
            try:
                sample = job.result() if not job.cancelled() else None
                self._sample = sample[:5] if sample else None
                self._tomb_sample = (*sample[:4], sample[5]) if sample and len(sample) == 6 else None
            except Exception as error:
                self._sample = None
                if self._pending_regional:
                    self._regional_failed = True
                    self.log(f"区域怪物补检失败：{error}")
                else:
                    self._failed = True
                    self.log(f"近身怪物补检加载失败：{error}")
                if self._pending_regional == regional:
                    return None

        if tomb and self._tomb_sample is not None:
            sample_context, stamp, source, old_player, previous_hops = self._tomb_sample
            if sample_context is self._request_context and now - stamp <= .14:
                self.tomb_hops = tuple(
                    hop for box in previous_hops
                    if (hop := self._match(frame, player, source, old_player, box, recovery_x)) is not None
                    and self._tomb_hop_origin(player, hop, self._tomb_marks) is not None
                    and not self._other_player(hop, player, player_candidates, primary))
        match = None
        if self._sample is not None:
            sample_context, started, source, original_player, mob = self._sample
            if sample_context is self._request_context and now - started <= 0.14:
                match = self._match(frame, player, source, original_player, mob, recovery_x)
            if match is not None:
                if regional:
                    if (not self._regional_eligible(match, player, primary, player_candidates, recovery_x)
                            or (self._horizontal_distance(player, match) > _DEFAULT_NEAR_X
                                and not has_monster_health_bar(frame, match[1:5]))):
                        match = None
                elif (not self._new_box(match, player, primary)
                      or self._other_player(match, player, player_candidates, primary)):
                    match = None
            if match is None:
                self._sample = None

        tomb_mobs = (*primary, match) if match is not None else primary
        if tomb and self._pending is None and now >= self._next_at and self._tomb_marks:
            options["tomb_probe"] = (self._tomb_marks, {}, [])
        if self._pending is None and now >= self._next_at:
            if regional and self._regional_gpu_device is not None:
                # Keep DirectML session loading and inference on the same vision worker.
                owner_mask = owner_input[1] if owner_input is not None and owner_input[0] is frame else None
                fairy_views = {640: [], 896: []} if owner_mask is not None and any(
                    regional_visual_family(name) == "fairy" for name in _REGIONAL_MONSTERS[map_id]) else None
                self._fairy_views = fairy_views
                try:
                    if crop_cache is not None:
                        options["crop_cache"] = crop_cache
                    mob = self._detect_regional_once(frame, map_id, player, primary, player_candidates, **options)
                except Exception:
                    options.pop("crop_cache", None)
                    self._disable_regional_gpu()
                    self._sample = match = None
                else:
                    self._next_at = now
                    if tomb and time.monotonic() - now <= .14:
                        if "tomb_probe" in options:
                            self.tomb_hops = tuple(options["tomb_probe"][2])
                        tomb_mobs = (*primary, mob) if mob is not None else primary
                        self._remember_tomb_motion(
                            player, tomb_mobs, player_candidates, self.tomb_hops, now, recovery_x)
                    if mob is not None and time.monotonic() - now <= 0.14:
                        self._sample = (self._request_context, now, frame, player, mob)
                        return mob
                    self._sample = None
                    if fairy_views and fairy_views[640] and fairy_views[896]:
                        proved = self._prove_fairy_box(frame, player, owner_mask, primary, player_candidates,
                                                       fairy_views)
                        if proved is not None and time.monotonic() - now <= 0.14:
                            return proved
                    return None
                finally:
                    self._fairy_views = None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="NearbyMob")
            self._pending_regional = regional
            self._pending = self._executor.submit(self._run, self._request_context, now, frame, player,
                                                  tuple(primary), tuple(player_candidates), map_id if regional else None,
                                                  **options)
            self._next_at = now + (0.1 if regional and self._regional_gpu_device is None else 0.060)
        if tomb:
            self._remember_tomb_motion(player, tomb_mobs, player_candidates, self.tomb_hops, now, recovery_x)
        return match

    def _run(self, context, started, frame, player, primary, player_candidates, regional_map=None, **options):
        if regional_map is None:
            monster = self._detect(frame, player, primary, player_candidates)
        else:
            monster = self._detect_regional(frame, regional_map, player, primary, player_candidates, **options)
        sample = context, started, frame, player, monster
        if "tomb_probe" in options:
            return (*sample, tuple(options["tomb_probe"][2]))
        return sample

    def reset(self, *, preserve_preview=False):
        self._context = None
        self._request_context = object()
        self._sample = None
        self._tomb_marks = self.tomb_hops = ()
        self._tomb_sample = None
        self._fairy_owner_input = None
        self._next_at = 0.0
        if not preserve_preview:
            self._preview_epoch = object()
            self._preview_sample = self._preview_sample_owner = self._preview_pending_owner = None
            self.group_review_pending = False
            self._preview_next_at = self._group_preview_next_at = 0.0
            if self._preview_pending is not None and self._preview_pending.cancel():
                self._preview_pending = self._tomb_preview_job = None
        if self._pending is not None and self._pending.cancel():
            self._pending = None

    def close(self):
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        if self._preview_executor is not None:
            self._preview_executor.shutdown(wait=False, cancel_futures=True)
