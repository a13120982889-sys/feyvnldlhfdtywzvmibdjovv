"""Short-lived visual motion evidence originating inside a confirmed character."""

import cv2
import numpy as np


def predict_actor_feet(previous_frame, frame, body, feet):
    x, y, width, height = body
    margin = max(36, round(height * .85))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(frame.shape[1], x + width + margin), min(frame.shape[0], y + height + margin)
    if frame.shape != previous_frame.shape or right <= left or bottom <= top:
        return None
    previous = cv2.cvtColor(previous_frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    current = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(previous)
    x1, x2 = x - left + round(width * .22), x - left + round(width * .78)
    y1, y2 = y - top + round(height * .09), y - top + round(height * .68)
    mask[max(0, y1):y2, max(0, x1):x2] = 255
    points = cv2.goodFeaturesToTrack(previous, maxCorners=28, qualityLevel=.025, minDistance=3, mask=mask)
    if points is None or len(points) < 7:
        return None
    parameters = dict(winSize=(15, 15), maxLevel=2)
    next_points, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **parameters)
    if next_points is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None, **parameters)
    if back is None:
        return None
    valid = (forward.ravel() > 0) & (reverse.ravel() > 0)
    valid &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) <= 1.25
    offsets = (next_points - points).reshape(-1, 2)[valid]
    if len(offsets) < max(6, round(len(points) * .42)):
        return None
    middle = np.median(offsets, axis=0)
    support = np.linalg.norm(offsets - middle, axis=1) <= 3.5
    if support.sum() < max(5, round(len(offsets) * .68)) or np.linalg.norm(middle) > margin:
        return None
    return tuple(float(value) for value in np.asarray(feet) + np.median(offsets[support], axis=0))
