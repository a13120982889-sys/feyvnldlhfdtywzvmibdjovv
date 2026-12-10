"""Narrow, local OCR for the distinctive Maple Administrator speech bubble."""

import math
import re

import cv2
import numpy as np


_PROMPT = "areyouenjoyingthesightsinmapleworld"
_WORK_WIDTH = 960
_REFERENCE_WIDTH = 1366
_MAX_CANDIDATES = 3


def _create_ocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(use_cls=False, det_limit_side_len=576, det_limit_type="max",
                    intra_op_num_threads=1, inter_op_num_threads=1)


def _pale_bubbles(frame):
    height, width = frame.shape[:2]
    game = frame[:round(height * .86)]
    scale = min(1., _WORK_WIDTH / width)
    work = (cv2.resize(game, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1. else game)
    unit = work.shape[1] / _REFERENCE_WIDTH
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    pale = cv2.inRange(hsv, (0, 0, 187), (179, 61, 255))
    _, _, groups, _ = cv2.connectedComponentsWithStats(pale, connectivity=8)
    value = hsv[:, :, 2]
    candidates = []
    for x, y, w, h, count in groups[1:]:
        if not (50 * unit <= w <= 325 * unit and 15 * unit <= h <= 116 * unit):
            continue
        fill = count / (w * h)
        if fill < .54:
            continue
        inset = max(2, round(4 * unit))
        middle = value[y + inset:y + h - inset, x + inset:x + w - inset]
        if not middle.size:
            continue
        dark = cv2.inRange(middle, 0, 133)
        dark_ratio = cv2.countNonZero(dark) / middle.size
        if not .015 <= dark_ratio <= .38:
            continue
        # Compact, mostly solid candidates are likelier to be readable speech.
        priority = abs(fill - .86) + .12 * abs(math.log(w / (140 * unit)))
        candidates.append((priority, int(x), int(y), int(w), int(h)))

    for _, x, y, w, h in sorted(candidates)[:_MAX_CANDIDATES]:
        pad = max(2, round(3 * unit))
        left, top = max(0, int((x - pad) / scale)), max(0, int((y - pad) / scale))
        right = min(width, math.ceil((x + w + pad) / scale))
        bottom = min(game.shape[0], math.ceil((y + h + pad) / scale))
        yield frame[top:bottom, left:right]


def _has_prompt(rows):
    lines = []
    for box, text, confidence in rows or ():
        if confidence >= .55 and box:
            top = min(point[1] for point in box)
            left = min(point[0] for point in box)
            lines.append((top, left, text))
    observed = " ".join(row[2] for row in sorted(lines))
    normalized = re.sub(r"[^a-z0-9]", "", observed.casefold())
    return _PROMPT in normalized


class AdministratorBubbleProbe:
    """Return True only for the full prompt. None means the frame was unreadable."""

    def __init__(self, *, ocr_factory=_create_ocr):
        self._ocr_factory = ocr_factory
        self._ocr = None
        self._unavailable = False

    def __call__(self, frame):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or min(frame.shape[:2]) < 32):
            return None
        for crop in _pale_bubbles(frame):
            if self._unavailable:
                return None
            if self._ocr is None:
                try:
                    self._ocr = self._ocr_factory()
                except (ImportError, OSError, RuntimeError):
                    self._unavailable = True
                    return None
            scale = min(3., max(1.5, 95. / crop.shape[0]))
            text_image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            try:
                rows, _ = self._ocr(text_image)
            except (ValueError, OSError, RuntimeError, cv2.error):
                return None
            if _has_prompt(rows):
                return True
        return False
