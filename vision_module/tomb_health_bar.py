"""Verify a current Classic World monster health bar above a proposal."""

import cv2
import numpy as np


def _neutral_pixels(region):
    return (np.ptp(region, axis=2) <= 38) & (np.min(region, axis=2) >= 42)


def _has_bar_rims(region, fill, seam=None):
    x, y, _, h = fill
    if y < 3 or y + h + 3 > region.shape[0] or x < 2 or x + 45 >= region.shape[1]:
        return False
    neutral = _neutral_pixels(region[y - 3:y + h + 3, x - 2:x + 45])

    def shared(rim):
        qualifies = rim.mean(axis=1) >= .76
        if seam is not None:
            start, end = seam
            qualifies &= rim[:, start - x + 2:end - x + 2].all(axis=1)
        return qualifies.any()

    return shared(neutral[:3]) and shared(neutral[-3:])


def _join_bar_fills(region, left, right):
    x, y, w, h = left
    rx, ry, rw, rh = right
    join = x + w, rx
    if not 1 <= join[1] - join[0] <= 2 or abs(2 * y + h - (2 * ry + rh)) > 2:
        return None
    top, bottom = max(y, ry), min(y + h, ry + rh)
    if bottom - top < 2 or rx >= x + 45:
        return None
    # A neutral side rim separates two close bars. Dark or blended fill pixels do not.
    gap = _neutral_pixels(region[top:bottom, join[0]:join[1]])
    if np.any(gap.mean(axis=0) >= .50):
        return None
    new_top = min(y, ry)
    merged = (x, new_top, rx + rw - x, max(y + h, ry + rh) - new_top)
    if merged[2] > 51 or merged[3] > 6 or not _has_bar_rims(region, merged, join):
        return None
    return merged


def _bar_centers(region):
    green = cv2.inRange(region, (0, 112, 0), (115, 255, 94))
    red = cv2.inRange(region, (0, 0, 155), (95, 84, 255))
    colored = cv2.bitwise_or(green, red)
    components = cv2.connectedComponentsWithStats(colored)[2][1:]
    fills = []
    for x, y, w, h, area in sorted(components.tolist()):
        candidate = x, y, w, h
        if not (2 <= w <= 51 and 2 <= h <= 6 and area > .65 * w * h
                and _has_bar_rims(region, candidate)):
            continue
        for index, earlier in enumerate(fills):
            merged = _join_bar_fills(region, earlier, candidate)
            if merged is not None:
                fills[index] = merged
                break
        else:
            fills.append(candidate)

    for x, y, w, h in sorted(fills, key=lambda fill: (fill[1], fill[0])):
        if w >= 6:
            yield x + 21, y + h // 2


def monster_health_bar_for_box(frame, rect):
    x, y, width, _ = rect
    center = x + width // 2
    left, right = max(0, center - 58), min(frame.shape[1], center + 58)
    top, bottom = max(0, y - 39), min(frame.shape[0], y + 1)
    if right - left < 44 or bottom - top < 10:
        return None
    candidates = ((left + bx, top + by) for bx, by in _bar_centers(frame[top:bottom, left:right])
                  if abs(left + bx - center) <= 25)
    return min(candidates, key=lambda bar: (abs(bar[0] - center), abs(bar[1] - y)), default=None)


def has_monster_health_bar(frame, rect):
    return monster_health_bar_for_box(frame, rect) is not None


def monster_health_bar_centers(frame, bounds=None):
    height, width = frame.shape[:2]
    left, top, right, bottom = 0, round(height * .23), width, round(height * .81)
    if bounds is not None:
        x1, y1, x2, y2 = bounds
        left, top, right, bottom = max(left, x1), max(top, y1), min(right, x2), min(bottom, y2)
    if right - left < 44 or bottom - top < 10:
        return ()
    return tuple((left + x, top + y) for x, y in _bar_centers(frame[top:bottom, left:right]))
