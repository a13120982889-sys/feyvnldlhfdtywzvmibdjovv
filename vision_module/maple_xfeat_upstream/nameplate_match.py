"""Confirm a native foot nameplate while retaining the upstream global ambiguity check."""

import math

import cv2
import numpy as np

from .no_minimap_lab.ignore_regions import load
from .no_minimap_lab.player import scene_mask


_GLYPH_KERNEL = np.ones((3, 3), np.uint8)


def nameplate_strokes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _GLYPH_KERNEL)


class GlyphNameplateMatch:
    """Match confirmed small-font names while suppressing terrain and tint changes."""

    def __init__(self, anchor):
        self.anchor = anchor
        self.template = nameplate_strokes(anchor.template)
        self._mask_key = self._allowed = None

    def detect(self, frame):
        height, width = self.template.shape
        if frame.shape[0] <= height or frame.shape[1] <= width or self.template.std() < 6.:
            return None
        scene = nameplate_strokes(frame)
        scores = cv2.matchTemplate(scene, self.template, cv2.TM_CCOEFF_NORMED)
        key = frame.shape, load()
        if self._mask_key != key:
            allowed = cv2.erode(scene_mask(frame.shape), np.ones((height, width), np.uint8), anchor=(0, 0))
            self._allowed = allowed[:scores.shape[0], :scores.shape[1]] != 0
            self._mask_key = key
        scores[~self._allowed] = -1.
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < .82:
            return None
        scores[max(0, y-height//2):y+height//2+1, max(0, x-width//2):x+width//2+1] = -1.
        if score - float(scores.max()) < .12:
            return None
        patch = scene[y:y + height, x:x + width].astype(np.float32)
        reference = self.template.astype(np.float32)
        # Verify small sections as well: one changed letter can leave a high whole-name score.
        for start in range(2, width - 4, 4):
            old, new = reference[1:-1, start:start + 5], patch[1:-1, start:start + 5]
            energy = float(np.linalg.norm(old))
            if energy >= 24 and (np.sum(old * new) / (energy * max(1., np.linalg.norm(new)))) < .69:
                return None
        return dict(screen=(np.float32([x, y]) + self.anchor.offset).tolist(), score=score,
                    calibrated=self.anchor.calibrated, bbox=[x, y, width, height])


class NameplateMatch:
    _luma = np.full((1, 3), 1. / 3., np.float32)

    def __init__(self, anchor):
        self.anchor = anchor
        self.template = anchor.template
        rgb = self.template.astype(np.float32)
        self.gray_template = cv2.transform(rgb, self._luma)
        centered = rgb.astype(np.float64) - rgb.mean(axis=(0, 1), dtype=np.float64)
        energy = float(np.sum(centered * centered))
        luma_energy = 3. * float(np.sum(centered.mean(axis=2) ** 2))
        fraction = min(1., luma_energy / energy) if energy else 0.
        if not fraction or self.template.std() < 5.:
            self.threshold = 0.
        else:
            # Upper bound for color NCC from luma NCC r is sqrt(f * max(r, 0)^2 + (1 - f)).
            # Keep every candidate that could affect the upstream .80 score / .06 ambiguity margin.
            self.threshold = math.sqrt(max(0., (.738 ** 2 - (1. - fraction)) / fraction)) - .002
        self._mask_key = None
        self._allowed = None

    def detect(self, frame):
        height, width = self.template.shape[:2]
        if self.threshold < .35 or frame.shape[0] <= height or frame.shape[1] <= width:
            return self.anchor.detect(frame)
        gray = cv2.transform(frame.astype(np.float32), self._luma)
        coarse = cv2.matchTemplate(gray, self.gray_template, cv2.TM_CCOEFF_NORMED)
        mask_key = (frame.shape, load())
        if mask_key != self._mask_key:
            allowed = cv2.erode(scene_mask(frame.shape), np.ones((height, width), np.uint8), anchor=(0, 0))
            self._allowed = allowed[:coarse.shape[0], :coarse.shape[1]] > 0
            self._mask_key = mask_key
        ys, xs = np.where((coarse >= self.threshold) & self._allowed)
        if len(ys) > 100:
            return self.anchor.detect(frame)
        matches = []
        for y, x in zip(ys, xs):
            patch = frame[y:y + height, x:x + width]
            score = float(cv2.matchTemplate(patch, self.template, cv2.TM_CCOEFF_NORMED)[0, 0])
            matches.append((score, int(y), int(x)))
        if not matches:
            return None
        matches.sort(key=lambda hit: (-hit[0], hit[1], hit[2]))
        score, y, x = matches[0]
        if abs(score - .80) <= .0005:
            return self.anchor.detect(frame)
        if score < .80:
            return None
        if len(matches) > 1 and score - matches[1][0] <= .0005:
            return self.anchor.detect(frame)
        runner = max((s for s, ry, rx in matches[1:] if abs(ry - y) > height // 2
                      or abs(rx - x) > width // 2), default=-1.)
        margin = score - runner
        if abs(margin - .06) <= .0005:
            return self.anchor.detect(frame)
        if margin < .06:
            return None
        return dict(screen=(np.float32([x, y]) + self.anchor.offset).tolist(), score=score,
                    calibrated=self.anchor.calibrated, bbox=[x, y, width, height])
