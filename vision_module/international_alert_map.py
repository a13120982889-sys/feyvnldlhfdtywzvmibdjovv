"""Sample independent minimap evidence on the International Alert worker."""

from itertools import islice
from pathlib import Path
from threading import Lock
from time import monotonic

import cv2
import numpy as np

from map_title_match import _minimap_header, register_cw_minimap
from vision_module.cw_minimap import minimap_rect, observe_yellow_dot


_LOGICAL_SIZE = (1366, 768)
_EXPECTED_SCORE = .79
_ALTERNATE_SCORE = .84
_MAP_SCORE_MARGIN = .04
_MAX_ALTERNATES = 3


def _local_path(value):
    if not value:
        return None
    path = Path(value)
    return None if str(path).startswith(("\\\\", "//")) else path


def _fallback_dot(frame):
    box = minimap_rect(frame)
    left, top, width, _ = box
    header = _minimap_header(frame[top:top + 86, left:left + max(360, width)])
    if header is None:
        return False
    marker = observe_yellow_dot(frame, box)
    if marker is None:
        return False
    (x, y), _ = marker
    hx, hy, hw, hh = header
    return left + hx - 4 <= x <= left + hx + hw + 4 and y >= top + hy + hh


class InternationalMapProbe:
    """Return fresh ``(minimap_ok, map_match)`` observations, with None for unknown.

    Only call this from the alert worker. The UI may replace its profile with
    configure() or invalidate the baseline with reset() after a stream change.
    """

    def __init__(self, expected_map=None, alternate_maps=(), *, interval=1.05):
        self._interval = max(.10, float(interval))
        self._lock = Lock()
        self._profile = ()
        self._revision = 0
        self._observed_revision = -1
        self.configure(expected_map, alternate_maps)

    def configure(self, expected_map=None, alternate_maps=()):
        expected = _local_path(expected_map)
        candidates = (_local_path(path) for path in alternate_maps)
        unique = dict.fromkeys(path for path in candidates if path and path != expected)
        alternates = tuple(islice(unique, _MAX_ALTERNATES))
        profile = expected, alternates
        with self._lock:
            if self._profile != profile:
                self._profile = profile
                self._revision += 1

    def reset(self):
        with self._lock:
            self._revision += 1

    def __call__(self, frame):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or min(frame.shape[:2]) < 100):
            return None, None
        height, width = frame.shape[:2]
        if abs(width / height - _LOGICAL_SIZE[0] / _LOGICAL_SIZE[1]) > .16:
            return None, None
        with self._lock:
            expected, alternates = self._profile
            revision = self._revision
        if self._observed_revision != revision:
            self._observed_revision = revision
            self._next_probe = 0.0
            self._expected_verified = False
            self._minimap_verified = False
            self._dot_streak = 0

        now = monotonic()
        if now < self._next_probe:
            return None, None
        self._next_probe = now + self._interval

        logical = frame if (width, height) == _LOGICAL_SIZE else cv2.resize(
            frame, _LOGICAL_SIZE, interpolation=cv2.INTER_AREA)
        expected_match = register_cw_minimap(logical, expected) if expected else None
        expected_score = expected_match.score if expected_match else 0.0
        rival_score = max((match.score for path in alternates
                           if (match := register_cw_minimap(logical, path)) is not None), default=0.0)

        if expected_score >= _EXPECTED_SCORE and expected_score - rival_score >= _MAP_SCORE_MARGIN:
            self._expected_verified = self._minimap_verified = True
            self._dot_streak = 0
            return True, True

        if rival_score >= _ALTERNATE_SCORE and rival_score - expected_score >= _MAP_SCORE_MARGIN:
            self._minimap_verified = True
            self._dot_streak = 0
            return True, False if self._expected_verified else None

        if expected_score >= _EXPECTED_SCORE or rival_score >= _ALTERNATE_SCORE:
            # Comparable strong artwork matches establish presence, with unknown identity.
            self._dot_streak = 0
            return True, None
        if _fallback_dot(logical):
            self._dot_streak += 1
            self._minimap_verified |= self._dot_streak >= 2
            return True, None
        self._dot_streak = 0
        return (False if self._minimap_verified else None), None
