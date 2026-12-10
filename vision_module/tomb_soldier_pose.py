"""Distinguish fallen Skeleton Soldiers from overlapping live detections."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_ASSET = Path(__file__).with_name("vision_assets") / "cw_tomb_soldier_poses.npz"
_MIN_FALLEN_SCORE = .60
_MIN_FALLEN_MARGIN = .12


@lru_cache(maxsize=8)
def _templates(frame_height, shrink):
    fallen, active = [], []
    # The source sprites appear at roughly this scale in the normalized game capture.
    ratio = .96 * shrink * frame_height / 768
    interpolation = cv2.INTER_AREA if shrink < 1 else cv2.INTER_LINEAR
    try:
        with np.load(_ASSET, allow_pickle=False) as archive:
            for name in archive.files:
                image = archive[name]
                height, width = image.shape[:2]
                group = fallen if name.startswith("fallen_") else active
                size = max(1, round(width * ratio)), max(1, round(height * ratio))
                sprite = cv2.resize(image, size, interpolation=interpolation)
                gray = cv2.cvtColor(sprite, cv2.COLOR_BGRA2GRAY)
                mask = np.uint8(sprite[:, :, 3] > 180)
                if np.count_nonzero(mask) >= 35:
                    group.extend(((gray, mask), (cv2.flip(gray, 1), cv2.flip(mask, 1))))
    except (OSError, ValueError, KeyError, cv2.error):
        return (), ()
    return tuple(fallen), tuple(active)


def _similarities(scene, poses, box, *, foot_tolerance=None):
    x, y, width, height = box
    for sprite, mask in poses:
        sprite_height, sprite_width = sprite.shape
        if sprite_height > scene.shape[0] or sprite_width > scene.shape[1]:
            continue
        scores = cv2.matchTemplate(scene, sprite, cv2.TM_CCOEFF_NORMED, mask=mask)
        rows, cols = np.ogrid[:scores.shape[0], :scores.shape[1]]
        shared_width = np.maximum(0, np.minimum(x + width, cols + sprite_width) - np.maximum(x, cols))
        shared_height = np.maximum(0, np.minimum(y + height, rows + sprite_height) - np.maximum(y, rows))
        overlap = shared_height * shared_width
        union = width * height + sprite_width * sprite_height - overlap
        valid = np.isfinite(scores) & (overlap >= .36 * union)
        if foot_tolerance is not None:
            valid &= abs(rows + sprite_height - y - height) <= foot_tolerance
        if valid.any():
            yield float(scores[valid].max())


def _has_fallen_evidence(scene, box, poses, foot_tolerance, margin):
    fallen, active = poses
    fallen_score = max(_similarities(scene, fallen, box, foot_tolerance=foot_tolerance), default=-1.)
    if fallen_score < _MIN_FALLEN_SCORE:
        return False
    checked_active = False
    for score in _similarities(scene, active, box):
        checked_active = True
        if score > fallen_score - margin:
            return False
    return checked_active


def matches_fallen_tomb_soldier(frame, rect):
    """Return true only for a current, well-aligned fallen pose stronger than live poses."""
    frame_height, frame_width = frame.shape[:2]
    x, y, width, height = (round(value) for value in rect)
    if width <= 0 or height <= 0:
        return False
    padding = max(10, round(18 * frame_height / 768))
    left, top = max(0, x - padding), max(0, y - padding)
    right, bottom = min(frame_width, x + width + padding), min(frame_height, y + height + padding)
    if right - left < 2 or bottom - top < 2:
        return False
    scene = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    local = x - left, y - top, width, height
    foot_tolerance = max(7, round(13 * frame_height / 768))
    small = cv2.resize(scene, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    small_box = tuple(round(value / 2) for value in local)
    if not _has_fallen_evidence(small, small_box, _templates(frame_height, .5), foot_tolerance / 2, .04):
        return False
    return _has_fallen_evidence(scene, local, _templates(frame_height, 1.), foot_tolerance, _MIN_FALLEN_MARGIN)
