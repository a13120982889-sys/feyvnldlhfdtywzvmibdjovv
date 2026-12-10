from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .monster_tracker import _iou
else:
    from monster_tracker import _iou


PRIMEVAL_FOREST_III = "010006030"


@dataclass(frozen=True)
class _Pose:
    image: np.ndarray
    mask: np.ndarray


@dataclass
class _Track:
    box: tuple
    seen_at: float
    confirmed_at: float = -1.0
    pending_at: float = -1.0
    pending_image: bytes = b""
    image: bytes = b""
    pose: str = ""


class RafflePoseGate:
    CLEAR_AFTER = .10
    TRACK_AGE = .40
    ASSET = Path(__file__).with_name("vision_assets") / "cw_raffle_poses.npz"

    def __init__(self, log=None):
        self._log = log or (lambda _: None)
        self._poses = None
        self.reset()

    def reset(self):
        self._tracks = []
        self._scope = None
        self._last_time = -1.0

    def _load(self):
        groups = {True: [], False: []}
        try:
            with np.load(self.ASSET, allow_pickle=False) as archive:
                for key in archive.files:
                    image = archive[key]
                    ambiguous = key.startswith(("die1_", "hit1_"))
                    h, w = image.shape[:2]
                    for scale in (.82, .91, 1.0, 1.09, 1.18):
                        resized = cv2.resize(image, (round(w * scale / 2), round(h * scale / 2)),
                                             interpolation=cv2.INTER_AREA)
                        gray = cv2.cvtColor(resized, cv2.COLOR_BGRA2GRAY)
                        mask = (resized[:, :, 3] > 215).astype(np.uint8)
                        groups[ambiguous].append(_Pose(gray, mask))
                        groups[ambiguous].append(_Pose(np.ascontiguousarray(gray[:, ::-1]),
                                                      np.ascontiguousarray(mask[:, ::-1])))
        except (OSError, ValueError, cv2.error) as exc:
            self._log(f"红帽怪姿势确认不可用：{exc}")
            return {True: [], False: []}
        return groups

    @staticmethod
    def _has_red_cap(frame, box):
        x, y, w, h = box
        if not 36 <= w <= 112 or not 40 <= h <= 114:
            return False
        roi = frame[max(0, y - 6):y + round(.70 * h), max(0, x - 3):x + w + 3]
        if not roi.size:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 75, 70), (12, 255, 255))
        red |= cv2.inRange(hsv, (171, 75, 70), (179, 255, 255))
        return cv2.countNonZero(red) >= .07 * red.size

    @staticmethod
    def _score(gray, box, poses):
        w, h = box[2:4]
        best = -1.0
        for pose in poses:
            th, tw = pose.image.shape
            if (not .72 * h <= 2 * th <= 1.34 * h or not .62 * w <= 2 * tw <= 1.45 * w
                    or th > gray.shape[0] or tw > gray.shape[1]):
                continue
            scores = cv2.matchTemplate(gray, pose.image, cv2.TM_CCOEFF_NORMED, mask=pose.mask)
            scores[~np.isfinite(scores)] = -1.0
            _, score, _, _ = cv2.minMaxLoc(scores)
            best = max(best, score)
        return best

    def _classify(self, frame, box):
        if self._poses is None:
            self._poses = self._load()
        x, y, w, h = box
        area = frame[max(0, y - 19):y + h + 17, max(0, x - 14):x + w + 14]
        if min(area.shape[:2]) < 2:
            return "unrelated"
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        ambiguous = self._score(gray, box, self._poses[True])
        live = self._score(gray, box, self._poses[False])
        if ambiguous >= .68 and ambiguous - live >= .065:
            return "ambiguous"
        if live >= .64 and live >= ambiguous + .035:
            return "live"
        return "unrelated"

    @staticmethod
    def _image_key(frame, box):
        x, y, w, h = box
        center = frame[max(0, y + h // 8):y + 7 * h // 8, max(0, x + w // 8):x + 7 * w // 8]
        if not center.size:
            return b""
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA)
        return (thumb // 8).tobytes()

    def filter(self, frame, monsters, now, scope):
        if self._scope != scope:
            self.reset()
            self._scope = scope
        fresh = now > self._last_time
        self._last_time = max(now, self._last_time)
        self._tracks = [t for t in self._tracks if now - t.seen_at <= self.TRACK_AGE]
        available = list(self._tracks)
        accepted = []
        for mob in monsters:
            rect = tuple(mob[1:5])
            track = max(available, key=lambda t: _iou(t.box, rect), default=None)
            if track is not None and _iou(track.box, rect) >= .45:
                available.remove(track)
            else:
                track = None
            if track is None and not self._has_red_cap(frame, rect):
                accepted.append(mob)
                continue
            if not fresh:
                if track is not None and track.pending_at < 0:
                    accepted.append(mob)
                continue
            key = self._image_key(frame, rect)
            if not key:
                continue
            if track is None:
                track = _Track(rect, now)
                self._tracks.append(track)
            pose = track.pose if key == track.image else self._classify(frame, rect)
            track.box, track.seen_at, track.image, track.pose = rect, now, key, pose
            if pose == "ambiguous":
                if track.confirmed_at >= 0 and now - track.confirmed_at <= self.CLEAR_AFTER:
                    accepted.append(mob)
                elif track.pending_at < 0:
                    track.pending_at = now
                    track.pending_image = key
                continue

            if track.pending_at >= 0:
                if pose != "live" or now - track.pending_at < self.CLEAR_AFTER or key == track.pending_image:
                    continue
                track.pending_at = -1.0
                track.pending_image = b""
            if pose == "live":
                track.confirmed_at = now
            accepted.append(mob)
        return accepted
