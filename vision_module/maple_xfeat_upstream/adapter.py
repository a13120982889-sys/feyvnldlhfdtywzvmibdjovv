"""Headless entry points for Maple_xfeat player detection and calibration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

from .nameplate_match import GlyphNameplateMatch, NameplateMatch
from .no_minimap_lab.ignore_regions import rectangles
from .no_minimap_lab.player import PlayerAnchor
from .src.vision.main_view_detector import MainViewDetector


_FILES = (
    "player_nametag.png", "player_profile.json", "player_body.png", "player_feature_right.png",
    "player_feature_left.png", "player_feature_mask_right.png", "player_feature_mask_left.png",
)
_ACTIVE_FILE = "active_profile.json"
_PROFILE_WRITE_LOCK = RLock()
_ANY_PROFILE = object()


def resolve_templates(config_dir=None):
    if config_dir is None:
        config_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    return Path(config_dir) / "_data" / "maple_xfeat_templates"


DEFAULT_TEMPLATE_DIR = resolve_templates()


def _has_profile(path):
    if path is None:
        return False
    try:
        return all((path / name).stat().st_size > 0 for name in _FILES)
    except OSError:
        return False


def _profile_dir(directory):
    marker = directory / _ACTIVE_FILE
    try:
        name = json.loads(marker.read_text(encoding="utf-8"))["directory"]
    except FileNotFoundError:
        return directory if _has_profile(directory) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(name, str) or re.fullmatch(r"profile-[0-9a-f]{32}", name) is None:
        return None
    candidate = directory / name
    return candidate if _has_profile(candidate) else None


def calibration_status(template_dir=None):
    return _profile_dir(Path(template_dir) if template_dir is not None else DEFAULT_TEMPLATE_DIR) is not None


def _frame_ok(frame):
    return (isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.ndim == 3
            and frame.shape[2] == 3 and min(frame.shape[:2]) > 0)


def _new_detector(directory):
    detector = MainViewDetector(template_dir=str(directory), monster_compute_device="cpu",
                                monster_hp_bar_compute_device="cpu", player_feature_threshold=.70)
    detector.enable_monster_detection = False
    detector.enable_monster_hp_bar_detection = False
    detector.enable_two_stage_feature = True
    detector.enable_costume_verification = True
    return detector


def _close(detector):
    if detector is not None:
        detector.executor.shutdown(wait=False, cancel_futures=True)


def _crop(frame, box):
    x, y, w, h = map(int, box)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        raise ValueError("Invalid calibration rectangle")
    return frame[y:y+h, x:x+w]


def save_upstream_calibration(frame, nameplate_box, feet, body_box, feature_polygon, facing, *, template_dir=None,
                              automatic_owner=None, facing_confirmed=True, expected_profile=_ANY_PROFILE):
    """Save the selected nameplate, feet and native two-stage feature profile."""
    if facing not in ("left", "right") or not _frame_ok(frame):
        return False
    try:
        tag = _crop(frame, nameplate_box)
        body = _crop(frame, body_box)
        fx, fy = map(int, feet)
        if not (0 <= fx < frame.shape[1] and 0 <= fy < frame.shape[0]):
            return False
        points = np.array(feature_polygon, dtype=np.int32)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or min(body.shape[:2]) < 12:
            return False
        bx, by, _, _ = map(int, body_box)
        points -= (bx, by)
        if (np.any(points < 0) or np.any(points[:, 0] >= body.shape[1])
                or np.any(points[:, 1] >= body.shape[0])):
            return False
        xx, yy, fw, fh = cv2.boundingRect(points)
        if min(fw, fh) < 8:
            return False
        polygon = (points - (xx, yy)).astype(np.int32)
        mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        if np.count_nonzero(mask) < 80 or tag.shape[0] < 8 or tag.shape[1] < 15:
            return False
        root = Path(template_dir) if template_dir is not None else DEFAULT_TEMPLATE_DIR
        root.mkdir(parents=True, exist_ok=True)
        name = "profile-" + uuid4().hex
        with TemporaryDirectory(prefix=".calibrating-", dir=root) as staging:
            directory = Path(staging)
            detector = _new_detector(directory)
            try:
                if not detector.set_manual_cropped_player(tag):
                    return False
                feature = body[yy:yy+fh, xx:xx+fw]
                if not detector.save_two_stage_calibration(body, feature, (xx, yy, fw, fh), facing,
                                                           mask, polygon.tolist()):
                    return False
                PlayerAnchor(directory).save(frame, tuple(map(int, nameplate_box)), (fx, fy))
                if not _has_profile(directory) or not PlayerAnchor(directory).calibrated:
                    return False
            finally:
                _close(detector)
            if automatic_owner:
                profile_path = directory / "player_profile.json"
                profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
                profile_data["automatic_owner"] = automatic_owner
                profile_data["facing_confirmed"] = bool(facing_confirmed)
                profile_path.write_text(json.dumps(profile_data, indent=2), encoding="utf-8")
            with _PROFILE_WRITE_LOCK:
                if expected_profile is not _ANY_PROFILE:
                    current = _profile_dir(root)
                    if (current.name if current is not None else None) != expected_profile:
                        return False
                directory.rename(root / name)
                marker = root / f".{name}.json"
                marker.write_text(json.dumps({"directory": name}), encoding="utf-8")
                marker.replace(root / _ACTIVE_FILE)
        return True
    except (OSError, ValueError, TypeError, OverflowError, cv2.error):
        return False


@dataclass(frozen=True)
class PersonObservation:
    bbox: tuple
    feet: tuple
    feature_bbox: tuple | None
    facing: str
    captured_at: float
    observed_at: float
    source: str
    winning_part: str
    vote_parts: tuple
    vote_score: float
    nameplate_box: tuple | None = None
    nameplate_score: float | None = None
    search_bbox: tuple | None = None
    search_feet: tuple | None = None
    nameplate_verified: bool = False


class UpstreamPersonDetector:
    def __init__(self, template_dir=None):
        self.template_dir = Path(template_dir) if template_dir is not None else DEFAULT_TEMPLATE_DIR
        self._lock = RLock()
        self._closed = False
        self._detector = None
        self._anchor = None
        self._anchor_match = None
        self._recent_anchor_match = None
        self._profile = None
        self._marker = None
        self._last_capture = -math.inf
        self._shape = None
        self.reload()

    @property
    def ready(self):
        with self._lock:
            self._refresh()
            return self._detector is not None

    @property
    def profile_id(self):
        with self._lock:
            return self._profile.name if self._profile is not None else None

    @property
    def automatic_owner(self):
        with self._lock:
            return self._detector.two_stage_profile.get("automatic_owner") if self._detector else None

    @property
    def frame_size(self):
        with self._lock:
            return (tuple(self._anchor.frame_size) if self._anchor is not None
                    and self._anchor.frame_size is not None else None)

    @property
    def nameplate_template(self):
        with self._lock:
            return self._anchor.template if self._anchor is not None else None

    @property
    def nameplate_offset(self):
        with self._lock:
            return tuple(self._anchor.offset) if self._anchor is not None and self._anchor.offset is not None else None

    def _signature(self):
        for name in (_ACTIVE_FILE, "player_profile.json"):
            try:
                stamp = (self.template_dir / name).stat()
                return name, stamp.st_mtime_ns, stamp.st_size
            except OSError:
                continue
        return None

    def _refresh(self):
        if not self._closed and self._signature() != self._marker:
            self.reload()

    def reload(self):
        with self._lock:
            if self._closed:
                return False
            self._marker = self._signature()
            profile = _profile_dir(self.template_dir)
            previous, self._detector = self._detector, None
            self._anchor, self._anchor_match, self._profile = None, None, None
            self._recent_anchor_match = None
            _close(previous)
            self._last_capture, self._shape = -math.inf, None
            if profile is None:
                return False
            self._profile = profile
            detector = _new_detector(profile)
            try:
                anchor = PlayerAnchor(profile)
                if detector.two_stage_profile is None or not detector.player_parts or anchor.template is None:
                    _close(detector)
                    return False
                anchor.template.setflags(write=False)
                matcher = GlyphNameplateMatch if detector.two_stage_profile.get("automatic_owner") else NameplateMatch
                anchor_match = matcher(anchor) if anchor.calibrated else None
            except (OSError, ValueError, TypeError, cv2.error):
                _close(detector)
                return False
            self._detector, self._anchor, self._anchor_match, self._profile = detector, anchor, anchor_match, profile
            return True

    def reset(self):
        with self._lock:
            if self._detector is not None:
                self._detector.reset_player_tracking(clear_monsters=False)
            self._last_capture = -math.inf

    def close(self):
        with self._lock:
            self._closed = True
            prior, self._detector = self._detector, None
            self._anchor, self._anchor_match, self._profile = None, None, None
            self._recent_anchor_match = None
            _close(prior)

    def use_recent_nameplate(self, frame, box, feet):
        """Keep a second appearance only after independent OCR verifies the saved identity."""
        with self._lock:
            self._refresh()
            if self._detector is None or not self._detector.two_stage_profile.get("automatic_owner"):
                return
            plate = _crop(frame, box)
            if min(plate.shape[:2]) < 8 or plate.shape[1] < 15:
                return
            anchor = PlayerAnchor(self._profile)
            anchor.template = plate.copy()
            anchor.offset = np.asarray(feet, np.float32) - np.asarray(box[:2], np.float32)
            anchor.frame_size = list(frame.shape[:2])
            anchor.calibrated = True
            self._recent_anchor_match = GlyphNameplateMatch(anchor)

    def match_role_feature(self, frame, body):
        """Verify the saved feature in the upper part of a current character proposal."""
        with self._lock:
            if self._detector is None:
                return None
            profile = self._detector.two_stage_profile
            templates = ((profile.get("feature_r_gray"), profile.get("feature_r_mask")),
                         (profile.get("feature_l_gray"), profile.get("feature_l_mask")))
            x, y, width, height = body
            left, top = max(0, x - 5), max(0, y - 7)
            right, bottom = min(frame.shape[1], x + width + 5), min(frame.shape[0], y + round(.68 * height))
            if left >= right or top >= bottom:
                return None
            region = frame[top:bottom, left:right]
            scene = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            color = profile.get("color_profile", {}).get("bgr_mean")
            hits = []
            for feature, mask in templates:
                if feature is None or scene.shape[0] < feature.shape[0] or scene.shape[1] < feature.shape[1]:
                    continue
                score_map = self._detector._match_player_feature(scene, feature, mask)
                _, score, _, (dx, dy) = cv2.minMaxLoc(score_map)
                h, w = feature.shape
                if abs(left + dx + w / 2 - x - width / 2) > max(6, width * .25):
                    continue
                if color is not None and mask is not None and np.any(mask):
                    mean = region[dy:dy+h, dx:dx+w][mask > 0].mean(axis=0)
                    if np.mean(np.abs(mean - color)) > 40.:
                        continue
                hits.append((score, (left + dx, top + dy, w, h)))
            return max(hits, default=None)

    def observe(self, frame, captured_at=None):
        try:
            stamp = perf_counter() if captured_at is None else float(captured_at)
        except (ValueError, TypeError):
            return None
        if not math.isfinite(stamp) or not _frame_ok(frame):
            return None
        with self._lock:
            self._refresh()
            detector = self._detector
            if detector is None or stamp <= self._last_capture:
                return None
            if self._anchor.frame_size is not None and list(frame.shape[:2]) != self._anchor.frame_size:
                return None
            if self._shape != frame.shape:
                detector.reset_player_tracking(clear_monsters=False)
                self._shape = frame.shape
                detector.set_exclusion_regions([dict(x=x, y=y, w=w, h=h, player=True)
                                                for x, y, w, h in rectangles(frame.shape)])
            self._last_capture = stamp
            profile = detector.two_stage_profile
            automatic = bool(profile.get("automatic_owner"))
            anchor = self._anchor_match.detect(frame) if automatic and self._anchor_match is not None else None
            if anchor is None and self._recent_anchor_match is not None:
                anchor = self._recent_anchor_match.detect(frame)
            prior = detector.last_player_observed_time
            found, feet, bbox = detector.detect_player(frame)
            fresh = found and feet is not None and bbox is not None and detector.last_player_observed_time > prior
            vote = detector.last_player_vote if fresh else None
            facing = detector.current_facing if profile.get("facing_confirmed", True) else ""
            if anchor is not None and (vote is None or np.linalg.norm(np.asarray(anchor["screen"]) - feet) >= 35):
                # A full, unambiguous nameplate takes priority over a partial upstream vote elsewhere.
                feet = tuple(map(float, anchor["screen"]))
                w, h = int(profile["char_w"]), int(profile["char_h"])
                bbox = round(feet[0]) - w // 2, round(feet[1]) - h, w, h
                return PersonObservation(bbox, feet, None, facing, stamp, perf_counter(), "nameplate_votes",
                                         "nametag_full", ("nametag_full",), anchor["score"],
                                         tuple(anchor["bbox"]), anchor["score"], nameplate_verified=True)
            if vote is None:
                return None
            source = "nameplate_votes" if vote[3].startswith("nametag") else "feature"
            features = detector.last_feature_bbox
            if features is not None:
                x, y, width, height = features
                bx, by, bw, bh = bbox
                cx, cy = x + width/2., y + height/2.
                if not (bx-10 <= cx <= bx+bw+10 and by-10 <= cy <= by+bh*.78):
                    features = None
            nameplate_box, nameplate_score = None, None
            if self._anchor_match is not None:
                calibrated = anchor if automatic else self._anchor_match.detect(frame)
                if calibrated and np.linalg.norm(np.asarray(calibrated["screen"]) - feet) < 35:
                    feet = tuple(map(float, calibrated["screen"]))
                    bbox = (round(feet[0]) - bbox[2]//2, round(feet[1]) - bbox[3], bbox[2], bbox[3])
                    nameplate_box, nameplate_score = tuple(calibrated["bbox"]), calibrated["score"]
            return PersonObservation(tuple(map(int, bbox)), tuple(feet), features, facing,
                                     stamp, detector.last_player_observed_time, source, vote[3],
                                     detector.last_player_vote_parts, float(vote[2]), nameplate_box, nameplate_score,
                                     detector.last_player_search_bbox, detector.last_player_search_feet,
                                     nameplate_verified=automatic and nameplate_box is not None)
