from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .tomb_health_bar import has_monster_health_bar, monster_health_bar_for_box
else:
    from tomb_health_bar import has_monster_health_bar, monster_health_bar_for_box


TOMB_I = "010004134"
_REFERENCE = Path(__file__).with_name("vision_assets") / "tomb_i_background_templates.npz"
_MATCH = {"twig": .82, "flowers": .83, "truss": .96, "stone_ruin": .93,
          "rubble": .83, "arrow_plant": .95, "hanging_pulley": .95}


@lru_cache(maxsize=1)
def _templates():
    try:
        with np.load(_REFERENCE, allow_pickle=False) as images:
            return tuple((images[name], cv2.cvtColor(images[name], cv2.COLOR_BGR2GRAY), threshold,
                          .60 if name == "hanging_pulley" else 0.)
                         for name, threshold in _MATCH.items() if name in images)
    except (OSError, ValueError, cv2.error):
        return ()


def _is_scenery(frame, box, templates):
    x, y, width, height = map(int, box)
    if width <= 0 or height <= 0:
        return False
    left, top = max(0, x - 20), max(0, y - 20)
    view = frame[top:y + height + 20, left:x + width + 20]
    if not view.size:
        return False
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    for image, reference, limit, coverage in templates:
        h, w = reference.shape
        if gray.shape[0] < h or gray.shape[1] < w:
            continue
        response = cv2.matchTemplate(gray, reference, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(response)
        if score < limit:
            continue
        sx, sy = left + dx, top + dy
        overlap = max(0, min(x + width, sx + w) - max(x, sx)) * max(0, min(y + height, sy + h) - max(y, sy))
        if overlap < max(.55 * min(width * height, w * h), coverage * width * height):
            continue
        diff = np.max(cv2.absdiff(view[dy:dy + h, dx:dx + w], image), axis=2)
        margin_y, margin_x = h // 5, w // 5
        center = diff[margin_y:h - margin_y, margin_x:w - margin_x]
        if (diff <= 24).mean() >= limit and (center <= 24).mean() >= limit:
            return True
    return False


@lru_cache(maxsize=1)
def _loot_templates():
    try:
        with np.load(_REFERENCE, allow_pickle=False) as data:
            parts = []
            for name in ("loot_cyan_front", "loot_bones_roll"):
                image, mask = data[name], data[name + "_mask"]
                if image.shape[:2] != mask.shape or min(image.shape[:2]) < 8:
                    return ()
                parts.append((image, mask, mask > 0))
            return tuple(parts)
    except (OSError, ValueError, KeyError):
        return ()


def _matching_loot_parts(view, part, left, top):
    template, mask, visible = part
    height, width = mask.shape
    if view.shape[0] < height or view.shape[1] < width:
        return ()
    results = cv2.matchTemplate(view, template, cv2.TM_SQDIFF_NORMED, mask=mask)
    results[~np.isfinite(results)] = 1
    matches = []
    for _ in range(5):
        error, _, (x, y), _ = cv2.minMaxLoc(results)
        if error > .04:
            break
        candidate = view[y:y + height, x:x + width]
        error_by_pixel = np.max(cv2.absdiff(candidate, template), axis=2)
        if (error_by_pixel[visible] <= 26).mean() >= .72:
            matches.append((left + x, top + y, width, height))
        results[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = 1
    return matches


def _is_tomb_loot(frame, box, parts):
    x, y, width, height = map(int, box)
    if width <= 0 or height <= 0:
        return False
    left, top = max(0, x - 9), max(0, y - 9)
    view = frame[top:y + height + 9, left:x + width + 9]
    books = _matching_loot_parts(view, parts[0], left, top)
    if not books:
        return False
    bones = _matching_loot_parts(view, parts[1], left, top)

    for bx, by, bw, bh in books:
        for px, py, pw, ph in bones:
            dx = abs(bx + bw / 2 - px - pw / 2)
            dy = by + bh / 2 - py - ph / 2
            if not (5 <= dx <= 31 and 4 <= dy <= 23):
                continue
            left = min(bx, px) - 6
            top = min(by, py) - 4
            right = max(bx + bw, px + pw) + 8
            bottom = max(by + bh, py + ph) + 5
            overlap = max(0, min(x + width, right) - max(x, left)) * max(0, min(y + height, bottom) - max(y, top))
            if overlap >= .80 * width * height:
                return True
    return False


def filter_tomb_scenery(frame, monsters):
    templates = _templates()
    loot = _loot_templates()
    kept = []
    for mob in monsters:
        score, box = mob[0], mob[1:5]
        scenery_match = bool(templates and score < .25 and _is_scenery(frame, box, templates))
        loot_match = bool(not scenery_match and loot and score < .50 and _is_tomb_loot(frame, box, loot))
        if (scenery_match or loot_match) and not has_monster_health_bar(frame, box):
            continue
        kept.append(mob)
    return kept


@lru_cache(maxsize=1)
def _group_fringe_templates():
    try:
        with np.load(_REFERENCE, allow_pickle=False) as data:
            parts = (data["fringe_inner_dark"], data["fringe_tilted_light"])
            return tuple((image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), .93, .43) for image in parts)
    except (OSError, ValueError, KeyError, cv2.error):
        return ()


def _nested_group_fringe(wide, narrow):
    score, x, y, w, h = wide[:5]
    other_score, u, v, p, q = narrow[:5]
    if (max(score, other_score) >= .20 or w < 1.23 * p or min(p, q) <= 0
            or abs(y - v) > 3 or abs(y + h - v - q) > 3):
        return None
    intersection = max(0, min(x + w, u + p) - max(x, u)) * max(0, min(y + h, v + q) - max(y, v))
    if intersection < .945 * p * q:
        return None

    left_end, right_start = u, u + p
    left_width, right_width = left_end - x, x + w - right_start
    if left_width >= 22 and right_width <= 5:
        return x, y, left_width, h
    if right_width >= 22 and left_width <= 5:
        return right_start, y, right_width, h
    return None


def filter_tomb_group_duplicates(frame, monsters):
    """Drop an expanded weak box when its extra area is verified tomb scenery."""
    if len(monsters) < 2 or not (parts := _group_fringe_templates()):
        return list(monsters)
    removed = set()
    for first, wide in enumerate(monsters):
        if len(wide) > 5 and wide[5] == "pred":
            continue
        for second, narrow in enumerate(monsters):
            if second == first or (len(narrow) > 5 and narrow[5] == "pred"):
                continue
            stripe = _nested_group_fringe(wide, narrow)
            if stripe is None or not _is_scenery(frame, stripe, parts):
                continue
            wide_bar = monster_health_bar_for_box(frame, wide[1:5])
            narrow_bar = monster_health_bar_for_box(frame, narrow[1:5])
            if (wide_bar is not None and narrow_bar is not None
                    and (abs(wide_bar[0] - narrow_bar[0]) > 8 or abs(wide_bar[1] - narrow_bar[1]) > 4)):
                continue
            removed.add(first)
            break
    return [mob for index, mob in enumerate(monsters) if index not in removed]
