"""Extract a repeatable upper-body feature from an identified Maple character."""

import cv2
import numpy as np


def _upper_crop(frame, box):
    x, y, width, height = map(int, box)
    if (width < 16 or height < 26 or x < 0 or y < 0
            or x + width > frame.shape[1] or y + height > frame.shape[0]):
        return None
    return frame[y:y + round(.59 * height), x:x + width]


def _repeatable_pixels(upper, reference):
    if reference is None:
        return None
    previous = _upper_crop(*reference)
    height, width = upper.shape[:2]
    if previous is None or not (.75 <= previous.shape[1] / width <= 1.33
                                and .75 <= previous.shape[0] / height <= 1.33):
        return None
    previous = cv2.resize(previous, (width, height), interpolation=cv2.INTER_LINEAR)
    side, cap = round(.23 * width), round(.15 * height)
    probe = previous[cap:height - cap, side:width - side]
    if probe.std() < 14:
        return None
    correlation = cv2.matchTemplate(upper, probe, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(correlation)
    if score < .78 or abs(x - side) > .17 * width or abs(y - cap) > .24 * height:
        return None
    transform = np.float32(((1, 0, x - side), (0, 1, y - cap)))
    aligned = cv2.warpAffine(previous, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
    difference = cv2.absdiff(upper, aligned).max(axis=2)
    return (difference < 24).astype(np.uint8)


def choose_calibration_pair(samples):
    """Rank frames by repeatable face and hat detail, allowing mirrored poses."""
    crops = []
    for _, image, identity in samples:
        x, y, w, h = identity.bbox
        region = image[y+h-round(62*image.shape[0]/768):y+h,
                       x+round(.24*w):x+round(.76*w)]
        if not region.size:
            return None
        # A broad, luminous skill effect can repeat across consecutive frames.
        # Do not promote it to a body template even if correlation is high.
        body = region[len(region)//2:]
        glare = (body.max(axis=2) > 222) & (body.min(axis=2) > 135)
        obscured = glare.mean() > .29 and (body.min(axis=2) < 83).mean() < .33
        crops.append(None if obscured else cv2.resize(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (36, 62)))
    best, pair = .48, None
    for i, crop in enumerate(crops):
        if crop is None:
            continue
        probe = crop[5:-5, 4:-4]
        if probe.std() < 16:
            continue
        for j, other in enumerate(crops):
            if other is None or i == j or samples[i][2].bbox[3] != samples[j][2].bbox[3]:
                continue
            score = max(cv2.minMaxLoc(cv2.matchTemplate(view, probe, cv2.TM_CCOEFF_NORMED))[1]
                        for view in (other, cv2.flip(other, 1)))
            if score > best:
                best, pair = score, (samples[i], samples[j])
    return pair


def build_calibration_feature(frame, body, *, reference=None):
    """Return a native-frame polygon inside a verified body, or wait for a clearer view."""
    upper = _upper_crop(frame, body)
    if upper is None:
        return None
    height, width = upper.shape[:2]
    x, y = map(int, body[:2])
    side = max(1, round(.07 * width))
    core_l, core_r = round(.31 * width), round(.69 * width)
    core_t, core_b = round(.21 * height), round(.73 * height)
    core = upper[core_t:core_b, core_l:core_r]
    if np.std(cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)) < 15:
        return None

    # A narrow rim gives GrabCut observed background even when the body box is tight.
    padded = cv2.copyMakeBorder(upper, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    mask = np.full(padded.shape[:2], cv2.GC_BGD, np.uint8)
    region = mask[2:-2, 2:-2]
    region[1:-1, side:width - side] = cv2.GC_PR_FGD
    seeds = region[core_t:core_b, core_l:core_r]
    repeatable = _repeatable_pixels(upper, reference)
    if repeatable is not None:
        match = repeatable[core_t:core_b, core_l:core_r] > 0
        if np.count_nonzero(match) >= .45 * match.size:
            seeds[match] = cv2.GC_FGD
        else:
            seeds[:] = cv2.GC_FGD
    else:
        seeds[:] = cv2.GC_FGD

    try:
        cv2.grabCut(padded, mask, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 1, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    foreground = (region & 1).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    core_labels = labels[core_t:core_b, core_l:core_r]
    counts = np.bincount(core_labels.ravel(), minlength=len(stats))
    counts[0] = 0
    component = int(counts.argmax())
    if counts[component] < .40 * core_labels.size:
        return None
    mark = (labels == component).astype(np.uint8)
    contours, _ = cv2.findContours(mark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 105 or min(cv2.boundingRect(contour)[2:]) < 9:
        return None
    polygon = cv2.approxPolyDP(contour, 1.1, True).reshape(-1, 2)
    if len(polygon) < 3:
        return None
    return tuple((x + int(dx), y + int(dy)) for dx, dy in polygon)
