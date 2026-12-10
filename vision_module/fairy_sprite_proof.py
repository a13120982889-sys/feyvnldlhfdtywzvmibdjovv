from collections import deque
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np


_SCALE = .68
_MIN_SCORE = .77
_MIN_VISIBLE = .30


class FairyOwnerCalibration:
    """Use recent confirmed body proportions and the current verified nameplate."""

    def __init__(self):
        self._context = None
        self._clean_sizes = deque(maxlen=6)

    def observe(self, context, body, tag_body):
        if context is not self._context:
            self._context = context
            self._clean_sizes.clear()
        if tag_body is None:
            return None
        x, y, width, height = body
        tag_x, tag_y, tag_width, tag_height = tag_body
        center = tag_x + tag_width / 2
        foot = y + height
        if not x <= center <= x + width or abs(foot - tag_y - tag_height) > 10:
            return None

        if len(self._clean_sizes) >= 2:
            clean_width = max(tag_width, round(tag_width * max(w for w, _ in self._clean_sizes)))
            clean_height = max(tag_height, round(tag_height * max(h for _, h in self._clean_sizes)))
            if clean_width + 9 <= width <= 1.8 * clean_width and abs(height - clean_height) <= 13:
                mask_height = min(height, clean_height)
                return round(center - clean_width / 2), foot - mask_height, clean_width, mask_height

        if (abs(x + width / 2 - center) <= 6 and abs(height - tag_height) <= 8
                and .80 * tag_width <= width <= tag_width + max(7, round(.25 * tag_width))):
            self._clean_sizes.append((width / tag_width, height / tag_height))
        return None


@lru_cache(maxsize=1)
def _sprites():
    path = Path(__file__).resolve().parent / "vision_assets" / "cw_fairy_proof.npz"
    try:
        with np.load(path, allow_pickle=False) as data:
            return tuple(sprite for pose in ("stand", "move")
                         for sprite in (data[pose], np.ascontiguousarray(data[pose][:, ::-1])))
    except (OSError, ValueError, KeyError):
        return ()


def _visible_scores(scene, unoccluded, sprite):
    alpha = cv2.erode(np.float32(sprite[:, :, 3] > 185), np.ones((3, 3), np.uint8))
    area = alpha.sum()
    if area < 35:
        return None
    target = cv2.cvtColor(sprite[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    target_alpha = target * alpha
    scene = scene.astype(np.float32)
    visible_scene = scene * unoccluded

    def sum_at(pixels, weights):
        return cv2.matchTemplate(pixels, weights, cv2.TM_CCORR)

    pixels = sum_at(unoccluded, alpha)
    divisor = np.maximum(pixels, 1.)
    scene_sum = sum_at(visible_scene, alpha)
    target_sum = sum_at(unoccluded, target_alpha)
    scene_energy = sum_at(scene * visible_scene, alpha) - scene_sum ** 2 / divisor
    target_energy = sum_at(unoccluded, target * target_alpha) - target_sum ** 2 / divisor
    covariance = sum_at(visible_scene, target_alpha) - scene_sum * target_sum / divisor
    score = covariance / np.sqrt(np.maximum(1., scene_energy * target_energy))
    valid = ((pixels >= _MIN_VISIBLE * area) & (scene_energy >= 64 * divisor)
             & (target_energy >= 144 * divisor) & np.isfinite(score))
    return np.where(valid, np.clip(score, -1., 1.), -1.)


def fairy_sprite_matches(frame, owner_mask, proposal):
    """Return local shape fits from pixels outside the calibrated owner body."""
    _, mx, my, mw, mh = proposal
    frame_height, frame_width = frame.shape[:2]
    center, foot = mx + mw / 2, my + mh
    ox, oy, ow, oh = owner_mask
    fits = []

    for sprite in _sprites():
        for height in {round(mh * ratio) for ratio in (.84, 1., 1.16)}:
            if not 32 <= height <= 96:
                continue
            width = round(height * sprite.shape[1] / sprite.shape[0])
            left = max(0, min(round(center - width / 2), mx, mx + mw - width) - 7)
            right = min(frame_width, max(round(center + width / 2), mx + width, mx + mw) + 7)
            top, bottom = max(0, foot - height - 8), min(frame_height, foot + 8)
            scaled_width, scaled_height = round(width * _SCALE), round(height * _SCALE)
            if (right - left) * _SCALE <= scaled_width or (bottom - top) * _SCALE <= scaled_height:
                continue
            scene = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
            scene = cv2.resize(scene, None, fx=_SCALE, fy=_SCALE, interpolation=cv2.INTER_AREA)
            sample = cv2.resize(sprite, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
            unoccluded = np.ones(scene.shape, np.float32)
            x1 = max(0, math.floor((ox - left) * _SCALE))
            x2 = min(scene.shape[1], math.ceil((ox + ow - left) * _SCALE))
            y1 = max(0, math.floor((oy - top) * _SCALE))
            y2 = min(scene.shape[0], math.ceil((oy + oh - top) * _SCALE))
            if x2 > x1 and y2 > y1:
                unoccluded[y1:y2, x1:x2] = 0.
            scores = _visible_scores(scene, unoccluded, sample)
            if scores is None:
                continue
            for _ in range(2):
                _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
                if score < _MIN_SCORE:
                    break
                fits.append((score, left + round(dx / _SCALE), top + round(dy / _SCALE), width, height))
                scores[max(0, dy - 3):dy + 4, max(0, dx - 3):dx + 4] = -1.
    return sorted(fits, reverse=True)
