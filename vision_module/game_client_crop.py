
"""Locate a Classic World game client inside an HDMI desktop image.

The colored bottom HUD buttons propose a location and scale. The client seams
and the separate minimap header must then agree with that proposal.
"""

from itertools import combinations

import cv2
import numpy as np


_REFERENCE_WIDTH = 1366
_REFERENCE_HEIGHT = 768
_BUTTON_X = (879, 951)
_BUTTON_TOP = 737
_MIN_SCALE = .55
_EDGE_THRESHOLD = 8


def _hud_pairs(frame):
    height, width = frame.shape[:2]
    first_row = max(0, round(_BUTTON_TOP * _MIN_SCALE) - 8)
    hsv = cv2.cvtColor(frame[first_row:], cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (8, 85, 130), (28, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    buttons = []
    for x, y, w, h, area in stats[1:].tolist():
        if 14 <= w <= 120 and 8 <= h <= 88 and area >= .48 * w * h:
            buttons.append((x, y + first_row, w, h))
    buttons.sort()
    max_scale = min(width / _REFERENCE_WIDTH, height / _REFERENCE_HEIGHT) + .045
    for left, right in combinations(buttons, 2):
        scale = (right[0] - left[0]) / (_BUTTON_X[1] - _BUTTON_X[0])
        if not _MIN_SCALE <= scale <= max_scale or abs(left[1] - right[1]) > 4 * scale:
            continue
        if not (21 * scale <= left[2] <= 40 * scale and 22 * scale <= right[2] <= 44 * scale
                and 12 * scale <= left[3] <= 34 * scale and 12 * scale <= right[3] <= 34 * scale):
            continue
        yield left, right, scale


def _seam(image, nominal, first, last, search):
    """Find a strong boundary along an axis in the supplied edge image."""
    limit = image.shape[0]
    start = max(1, nominal - search)
    end = min(limit, nominal + search + 1)
    first, last = max(0, first), min(image.shape[1], last)
    if end <= start or last <= first:
        return None
    step = cv2.absdiff(image[start:end, first:last], image[start-1:end-1, first:last])
    coverage = np.mean(step >= _EDGE_THRESHOLD, axis=1)
    strength = np.mean(np.minimum(step, 32), axis=1) / 32
    score = np.where(coverage >= .58, coverage * .70 + strength * .30, 0)
    # Keeping the HUD estimate in the score prevents an unrelated desktop
    # title-bar line from beating a closer actual gameplay boundary.
    ranking = np.where(score > 0, score - .52 * np.abs(np.arange(start, end) - nominal) / search, 0)
    best = int(np.argmax(ranking))
    edge_score = float(ranking[best])
    # A fullscreen or desktop-aligned side has no outside pixel. Allow it
    # only if the HUD predicts it very closely and nearby seams are weaker.
    if edge_score < .58:
        if abs(nominal) <= 5:
            return 0, .58
        if abs(nominal - limit) <= 5:
            return limit, .58
    if edge_score > 0:
        return start + best, edge_score
    return None


def _minimap_header(frame, box):
    x, y, width, height = box
    sx, sy = width / _REFERENCE_WIDTH, height / _REFERENCE_HEIGHT
    band = frame[y+round(18*sy):y+round(63*sy), x:x+round(272*sx)]
    if not band.size:
        return False
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (75, 35, 100), (115, 255, 255)) != 0
    # The blue minimap title is a broad band. Isolated blue pixels in a
    # desktop icon or a scenery patch do not satisfy this row-wise support.
    return float(np.mean(np.count_nonzero(blue, axis=1) >= round(82*sx))) >= .55


def locate_game_client(frame):
    """Return native-pixel (x, y, width, height), or None on weak/ambiguous evidence."""
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8
            or frame.shape[0] < _REFERENCE_HEIGHT * _MIN_SCALE
            or frame.shape[1] < _REFERENCE_WIDTH * _MIN_SCALE):
        return None
    frame_height, frame_width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    matches = {}
    for left_button, right_button, scale in _hud_pairs(frame):
        x = left_button[0] - round(_BUTTON_X[0] * scale)
        y = left_button[1] - round(_BUTTON_TOP * scale)
        width, height = round(_REFERENCE_WIDTH * scale), round(_REFERENCE_HEIGHT * scale)
        search = 10 + round(.014 * width)
        if x < -search or y < -search or x + width > frame_width + search or y + height > frame_height + search:
            continue
        if max(abs(x), abs(y), abs(x + width - frame_width), abs(y + height - frame_height)) <= 6:
            full_box = 0, 0, frame_width, frame_height
            if _minimap_header(frame, full_box):
                matches[full_box] = 4.
                continue
        inset_x, inset_y = round(35 * scale), round(34 * scale)
        left = _seam(gray.T, x, y + inset_y, y + height - inset_y, search)
        right = _seam(gray.T, x + width, y + inset_y, y + height - inset_y, search)
        top = _seam(gray, y, x + inset_x, x + width - inset_x, search)
        bottom = _seam(gray, y + height, x + inset_x, x + width - inset_x, search)
        if None in (left, right, top, bottom):
            continue
        x, y = left[0], top[0]
        width, height = right[0] - x, bottom[0] - y
        if width < _REFERENCE_WIDTH * _MIN_SCALE or height < _REFERENCE_HEIGHT * _MIN_SCALE:
            continue
        sx, sy = width / _REFERENCE_WIDTH, height / _REFERENCE_HEIGHT
        if abs(sx - sy) > .024 * max(sx, sy):
            continue
        if (abs((left_button[0] - x) / sx - _BUTTON_X[0]) > 4.5
                or abs((right_button[0] - x) / sx - _BUTTON_X[1]) > 4.5
                or abs((left_button[1] - y) / sy - _BUTTON_TOP) > 4.5
                or abs((right_button[1] - y) / sy - _BUTTON_TOP) > 4.5):
            continue
        box = x, y, width, height
        if _minimap_header(frame, box):
            matches[box] = left[1] + right[1] + top[1] + bottom[1]
    if not matches:
        return None
    best = max(matches, key=matches.get)
    if any(max(abs(a-b) for a, b in zip(box, best)) > 5 for box in matches):
        return None
    return best
