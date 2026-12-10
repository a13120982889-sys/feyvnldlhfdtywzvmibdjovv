"""Preview-only visual tracking between confirmed live-monster detections."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class _Frame:
    seq: int
    at: float
    gray: np.ndarray
    camera_x: float
    camera_y: float


@dataclass
class _Track:
    track_id: int
    box: tuple
    template: np.ndarray
    inset: tuple
    score: float
    last_yolo_seq: int
    last_yolo_ts: float
    last_batch: int
    streak: int = 1
    confirmed: bool = False
    visual_support: bool = False


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _shift_box(box, dx, dy):
    x, y, width, height = box
    return x + dx, y + dy, width, height


def _box_iou(left, right):
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    width = max(0, min(lx + lw, rx + rw) - max(lx, rx))
    height = max(0, min(ly + lh, ry + rh) - max(ly, ry))
    common = width * height
    return common / max(1.0, lw * lh + rw * rh - common)


def _association(left, right):
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    area_ratio = (lw * lh) / max(1.0, rw * rh)
    if not 0.45 <= area_ratio <= 2.2:
        return None
    distance = math.hypot((lx + lw / 2) - (rx + rw / 2), (ly + lh / 2) - (ry + rh / 2))
    overlap = _box_iou(left, right)
    radius = max(12.0, min(32.0, (lw + rw) * 0.37))
    if overlap < .14 and distance > radius:
        return None
    return overlap + .35 * max(0.0, 1.0 - distance / radius)


class CvTracks:
    """Publish confirmed visual tracks, preserving the time of the last YOLO evidence."""

    def __init__(self, confirm_hits=2, max_coast_seconds=.18):
        self.confirm_hits = max(1, int(confirm_hits))
        self.max_coast_seconds = float(max_coast_seconds)
        if not math.isfinite(self.max_coast_seconds) or self.max_coast_seconds <= 0:
            raise ValueError("max_coast_seconds must be finite and positive")
        self._tracks = {}
        self._history = deque(maxlen=20)
        self._next_id = 1
        self._last_keyframe_seq = None
        self._batch = 0
        self._camera_image = None
        self._window = None

    @staticmethod
    def _camera_view(gray):
        height, width = gray.shape
        x0, x1 = round(width * .16), round(width * .92)
        y0, y1 = round(height * .14), round(height * .81)
        view = gray[y0:y1, x0:x1]
        size = max(16, view.shape[1] // 5), max(16, view.shape[0] // 5)
        return cv2.resize(view, size, interpolation=cv2.INTER_AREA).astype(np.float32), view.shape

    def _shift(self, old, new, native_shape):
        if old is None or old.shape != new.shape:
            return 0.0, 0.0
        if self._window is None or self._window.shape != new.shape:
            self._window = cv2.createHanningWindow(new.shape[::-1], cv2.CV_32F)
        (dx, dy), confidence = cv2.phaseCorrelate(old.copy(), new.copy(), self._window)
        if not all(math.isfinite(value) for value in (confidence, dx, dy)) or confidence < .17:
            return 0.0, 0.0
        height, width = native_shape
        dx *= width / new.shape[1]
        dy *= height / new.shape[0]
        if abs(dx) > width * .16 or abs(dy) > height * .18:
            return 0.0, 0.0
        # Stability near zero matters on long static sections.
        return (dx if abs(dx) >= .45 else 0.0), (dy if abs(dy) >= .45 else 0.0)

    @staticmethod
    def _template(gray, box):
        x, y, width, height = map(round, box)
        if width < 6 or height < 6:
            return None
        inset_x, inset_y = round(width * .12), round(height * .12)
        x0, y0 = max(0, x + inset_x), max(0, y + inset_y)
        x1 = min(gray.shape[1], x + width - inset_x)
        y1 = min(gray.shape[0], y + height - inset_y)
        patch = gray[y0:y1, x0:x1]
        if min(patch.shape) < 5:
            return None
        return patch.copy(), (x0 - x, y0 - y)

    @staticmethod
    def _refine(gray, box, template, inset, radius):
        x, y, width, height = box
        tw, th = template.shape[::-1]
        expected_x, expected_y = round(x + inset[0]), round(y + inset[1])
        left, top = max(0, expected_x - radius), max(0, expected_y - radius)
        right = min(gray.shape[1], expected_x + tw + radius)
        bottom = min(gray.shape[0], expected_y + th + radius)
        if right - left < tw or bottom - top < th or cv2.meanStdDev(template)[1][0, 0] < 4:
            return box, False
        search = gray[top:bottom, left:right]
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (col, row) = cv2.minMaxLoc(response)
        if not math.isfinite(score) or score < .66:
            return box, False
        return (left + col - inset[0], top + row - inset[1], width, height), True

    def _prune(self, now):
        for ident, track in tuple(self._tracks.items()):
            if now - track.last_yolo_ts > self.max_coast_seconds:
                del self._tracks[ident]

    def advance(self, frame, seq, captured_at_seconds):
        """Advance the display clock using a real captured frame and its original timestamp."""
        seq, captured_at = int(seq), float(captured_at_seconds)
        previous = self._history[-1] if self._history else None
        if not math.isfinite(captured_at) or (previous and (seq <= previous.seq or captured_at < previous.at)):
            return False
        gray = _gray(frame)
        if previous and previous.gray.shape != gray.shape:
            # Geometry changed. No track can be aligned across that boundary.
            self._tracks.clear()
            self._history.clear()
            self._camera_image = None
            self._last_keyframe_seq = None
            previous = None
        view, shape = self._camera_view(gray)
        dx, dy = self._shift(self._camera_image, view, shape)
        self._camera_image = view
        camera_x = (previous.camera_x if previous else 0.0) + dx
        camera_y = (previous.camera_y if previous else 0.0) + dy
        self._history.append(_Frame(seq, captured_at, gray, camera_x, camera_y))
        self._prune(captured_at)
        for track in self._tracks.values():
            shifted = _shift_box(track.box, dx, dy)
            radius = max(7, min(15, round(max(shifted[2:]) * .23)))
            track.box, track.visual_support = self._refine(gray, shifted, track.template, track.inset, radius)
        return True

    def accept_keyframe(self, detections, source_frame, source_seq, source_at_seconds):
        """Align one completed YOLO result to the current display using its own frame identity."""
        if not self._history:
            return False
        seq, at = int(source_seq), float(source_at_seconds)
        current = self._history[-1]
        if (seq > current.seq or not 0 <= current.at - at <= self.max_coast_seconds
                or self._last_keyframe_seq is not None and seq <= self._last_keyframe_seq):
            return False
        old = next((item for item in reversed(self._history) if item.seq == seq), None)
        if old is not None:
            if abs(at - old.at) > .000001:
                return False
            gray = old.gray
            dx, dy = current.camera_x - old.camera_x, current.camera_y - old.camera_y
        else:
            # Supports keyframes sampled between display ticks, within this episode.
            before = next((item for item in reversed(self._history) if item.seq < seq), None)
            after = next((item for item in self._history if item.seq > seq), None)
            if source_frame is None or before is None or after is None or not before.at <= at <= after.at:
                return False
            gray = _gray(source_frame)
            if gray.shape != current.gray.shape:
                return False
            old_view, shape = self._camera_view(gray)
            dx, dy = self._shift(old_view, self._camera_image, shape)

        self._last_keyframe_seq = seq
        self._batch += 1
        candidates = []
        for score, x, y, width, height in detections:
            if not all(math.isfinite(v) for v in (score, x, y, width, height)):
                continue
            box = x, y, width, height
            reference = self._template(gray, box)
            if reference is None:
                continue
            template, inset = reference
            shifted = _shift_box(box, dx, dy)
            if seq == current.seq:
                aligned, visual = shifted, True
            else:
                radius = max(9, min(22, round(max(width, height) * .28)))
                aligned, visual = self._refine(current.gray, shifted, template, inset, radius)
            candidates.append((aligned, template, inset, float(score), visual))

        pairs = []
        for ident, track in self._tracks.items():
            for index, candidate in enumerate(candidates):
                score = _association(track.box, candidate[0])
                if score is not None:
                    pairs.append((score, ident, index))
        used_tracks, used_candidates = set(), set()
        for _, ident, index in sorted(pairs, reverse=True):
            if ident in used_tracks or index in used_candidates:
                continue
            track = self._tracks[ident]
            used_tracks.add(ident)
            used_candidates.add(index)
            box, template, inset, score, visual = candidates[index]
            track.streak = track.streak + 1 if track.last_batch == self._batch - 1 else 1
            track.confirmed |= track.streak >= self.confirm_hits
            # A validated current ROI is preferred over projection without support.
            if visual or not track.visual_support:
                track.box = box
                track.visual_support = visual
            track.template, track.inset, track.score = template, inset, score
            track.last_yolo_seq, track.last_yolo_ts, track.last_batch = seq, at, self._batch

        for index, (box, template, inset, score, visual) in enumerate(candidates):
            if index in used_candidates:
                continue
            ident = self._next_id
            self._next_id += 1
            self._tracks[ident] = _Track(ident, box, template, inset, score, seq, at, self._batch,
                                         confirmed=self.confirm_hits == 1, visual_support=visual)
        for ident, track in tuple(self._tracks.items()):
            if not track.confirmed and track.last_batch != self._batch:
                del self._tracks[ident]
        return True

    def output(self):
        if not self._history:
            return []
        current = self._history[-1]
        height, width = current.gray.shape
        observations = []
        for track in self._tracks.values():
            if not track.confirmed:
                continue
            x, y, w, h = track.box
            left, top = max(0, round(x)), max(0, round(y))
            right, bottom = min(width, round(x + w)), min(height, round(y + h))
            if right <= left or bottom <= top:
                continue
            observations.append(dict(track_id=track.track_id, bbox=(left, top, right - left, bottom - top),
                                     source="yolo" if track.last_yolo_seq == current.seq else "cv",
                                     last_yolo_ts=track.last_yolo_ts, last_yolo_seq=track.last_yolo_seq,
                                     score=track.score, confirmed=True, visual_support=track.visual_support,
                                     supported_by_latest_keyframe=track.last_batch == self._batch))
        return observations
