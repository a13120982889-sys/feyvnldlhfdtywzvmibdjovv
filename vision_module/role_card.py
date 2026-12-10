"""Identify the in-game avatar portrait card, which can render the owner's exact sprite and name."""

import cv2
import numpy as np


def _has_card_rails(frame, x, foot, width):
    left = x - 20
    right = x + width + 20
    strip = frame[foot - 2:foot + 26, left:right]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    flanks = np.concatenate((gray[:, :15], gray[:, -15:]), axis=1)
    neutral = np.concatenate((np.ptp(strip[:, :15], axis=2), np.ptp(strip[:, -15:], axis=2)), axis=1)
    tones = np.median(flanks, axis=1)
    for rail in range(4, 13):
        top = tones[rail - 2:rail]
        band = tones[rail + 2:rail + 13]
        bottom = tones[rail + 15:rail + 19]
        if (np.median(top) < 175 or np.median(bottom) < 168 or band.min() < 78 or band.max() > 153
                or tones[rail - 1] - tones[rail + 2] < 44):
            continue
        pixels = flanks[rail + 2:rail + 13]
        within = np.abs(pixels - np.median(pixels, axis=1, keepdims=True)) <= 10
        if (within[:, :15].mean() >= .86 and within[:, -15:].mean() >= .86
                and np.mean(neutral[rail + 2:rail + 13] <= 19) >= .88
                and np.percentile(np.abs(flanks[rail + 15:rail + 19] - bottom[:, None]), 85) <= 12):
            return True
    return False


def _has_leaf_badge(frame, x, y, width):
    left = x + round(.72 * width)
    right = x + width + 21
    top, bottom = y - 17, y + 15
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (28, 88, 94), (93, 255, 255))
    _, _, components, _ = cv2.connectedComponentsWithStats(green)
    for bx, by, bw, bh, area in components[1:]:
        if not (10 <= bw <= 23 and 8 <= bh <= 21 and 72 <= area <= 260):
            continue
        surrounding = hsv[max(0, by-5):by+bh+5, max(0, bx-5):bx+bw+5]
        warm = cv2.inRange(surrounding, (4, 80, 66), (32, 255, 255))
        if np.count_nonzero(warm) >= 26:
            return True
    return False


def is_character_portrait_card(frame, box):
    """Use the portrait's gray name rail and green framed emblem jointly."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return False
    try:
        x, y, width, height = map(int, box)
    except (TypeError, ValueError, OverflowError):
        return False
    foot = y + height
    if (not 48 <= width <= 76 or not 56 <= height <= 84 or x < 20 or y < 17
            or x + width + 21 > frame.shape[1] or foot + 26 > frame.shape[0]):
        return False
    return _has_leaf_badge(frame, x, y, width) and _has_card_rails(frame, x, foot, width)
