"""Image-plane camera translation using pinned XFeat features and static pixels."""

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_WEIGHTS = Path(__file__).with_name("maple_xfeat_vendor") / "weights" / "xfeat.pt"
_atlas_cache = None
_atlas_tiles_cache = None
_ATLAS_TILE_SIZE = 30


@lru_cache(maxsize=1)
def _runtime():
    import torch
    from .maple_xfeat_vendor.modules.xfeat import InterpolateSparse2d, XFeat, XFeatModel

    weights = torch.load(_WEIGHTS, map_location="cpu", weights_only=True)
    network = XFeatModel()
    network.load_state_dict(weights)
    engine = XFeat.__new__(XFeat)
    torch.nn.Module.__init__(engine)
    engine.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine.top_k = 1500
    engine.detection_threshold = .05
    engine.interpolator = InterpolateSparse2d("bicubic")
    try:
        engine.net = network.to(engine.dev).eval()
    except RuntimeError:
        engine.dev = torch.device("cpu")
        engine.net = network.cpu().eval()
    return torch, engine


def _landmarks(gray, mask, torch, engine, *, scale=None, limit=None):
    h, w = gray.shape
    if scale is None:
        scale = min(.5, 512. / w)
    small = cv2.resize(np.where(mask, gray, 0), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    padded = np.pad(small, ((0, (-sh) % 32), (0, (-sw) % 32)))
    tensor = torch.from_numpy(padded).to(engine.dev).float()[None, None] / 255.
    found = engine.detectAndCompute(tensor, top_k=limit)[0]
    points = found["keypoints"].cpu().numpy()
    px, py = points.T
    valid = (px >= 0) & (py >= 0) & (px < sw) & (py < sh)
    points = points * np.float32((w / sw, h / sh))
    x, y = points.round().astype(int).T
    valid &= mask[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    return points[valid], found["descriptors"][torch.as_tensor(valid, device=engine.dev)]


def _translation_candidates(before, after, queries, matches, shape, *, local=True, limit=4):
    h, w = shape
    offsets = after[queries] - before[matches]
    if local:
        bounded = (np.abs(offsets[:, 0]) <= w * .23) & (np.abs(offsets[:, 1]) <= h * .18)
        offsets, queries = offsets[bounded], queries[bounded]
    if len(offsets) < 12:
        return []

    candidates = []
    for offset in (0, 8):
        bins = np.floor((offsets + offset) / 16).astype(int)
        _, membership, count = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
        for index in np.argsort(count)[-(8 if local else 24):]:
            if count[index] < 8:
                continue
            center = np.median(offsets[membership == index], axis=0)
            inliers = np.linalg.norm(offsets - center, axis=1) <= 5
            if not np.any(inliers):
                continue
            center = np.median(offsets[inliers], axis=0)
            inliers = np.linalg.norm(offsets - center, axis=1) <= 4
            unique = np.unique(queries[inliers])
            landmarks = after[unique]
            if (len(unique) < 10 or np.ptp(landmarks[:, 0]) < w * .20
                    or np.ptp(landmarks[:, 1]) < h * .10):
                continue
            if any(np.linalg.norm(center - prior[1]) < 4 for prior in candidates):
                continue
            candidates.append((len(unique), center))
    candidates.sort(key=lambda item: -item[0])
    return [center for _, center in candidates[:limit]]


def _verify_pixels(previous, current, previous_mask, current_mask, candidates):
    h, w = previous.shape
    texture = np.abs(previous[2:, 2:].astype(np.int16) - previous[:-2, 2:])
    texture += np.abs(previous[2:, 2:].astype(np.int16) - previous[2:, :-2])
    y, x = np.nonzero((texture[::6, ::6] > 25) & previous_mask[2::6, 2::6])
    if len(x) < 100:
        return None
    if len(x) > 850:
        sampled = np.linspace(0, len(x) - 1, 850, dtype=int)
        y, x = y[sampled], x[sampled]
    y, x = y * 6 + 2, x * 6 + 2
    values = previous[y, x].astype(np.int16)

    measurements = {}
    for center in candidates:
        dx, dy = center.round().astype(int)
        for sx in range(dx - 3, dx + 4):
            for sy in range(dy - 3, dy + 4):
                if (sx, sy) in measurements:
                    continue
                tx, ty = x + sx, y + sy
                inside = (tx >= 0) & (ty >= 0) & (tx < w) & (ty < h)
                valid = inside.copy()
                valid[inside] = current_mask[ty[inside], tx[inside]]
                count = np.count_nonzero(valid)
                if count < max(100, len(values) * .45):
                    continue
                difference = np.abs(current[ty[valid], tx[valid]].astype(np.int16) - values[valid])
                matches = difference <= 15
                if np.count_nonzero(matches) < 100 or float(matches.mean()) < .60:
                    continue
                matched_x, matched_y = tx[valid][matches], ty[valid][matches]
                if np.ptp(matched_x) < w * .20 or np.ptp(matched_y) < h * .10:
                    continue
                measurements[sx, sy] = (float(matches.mean()), -float(np.median(difference)))

    if not measurements:
        return None
    winner = max(measurements, key=measurements.get)
    alternatives = [measure for shift, measure in measurements.items() if np.linalg.norm(np.subtract(shift, winner)) >= 5.]
    if alternatives and measurements[winner][0] - max(alternatives)[0] < .06:
        return None
    return float(winner[0]), float(winner[1])


def estimate_keyframe_translation(previous_gray, current_gray, previous_mask, current_mask) -> tuple[float, float] | None:
    """Return the shift of static pixels from the earlier capture to the current one."""
    if (previous_gray.ndim != 2 or previous_gray.shape != current_gray.shape
            or previous_gray.dtype != np.uint8 or current_gray.dtype != np.uint8
            or min(previous_gray.shape) < 96):
        return None
    previous_mask = np.asarray(previous_mask, dtype=bool)
    current_mask = np.asarray(current_mask, dtype=bool)
    if previous_mask.shape != previous_gray.shape or current_mask.shape != current_gray.shape:
        return None
    if min(np.count_nonzero(previous_mask), np.count_nonzero(current_mask)) < previous_gray.size * .15:
        return None

    try:
        torch, engine = _runtime()
        with torch.inference_mode():
            old_points, old_desc = _landmarks(previous_gray, previous_mask, torch, engine)
            new_points, new_desc = _landmarks(current_gray, current_mask, torch, engine)
            if min(len(old_points), len(new_points)) < 12:
                return None
            scores, indices = (new_desc @ old_desc.T).topk(6, dim=1)
            queries, choices = ((scores >= .78) & (scores >= scores[:, :1] - .08)).nonzero(as_tuple=True)
            matches = indices[queries, choices].cpu().numpy()
            queries = queries.cpu().numpy()
    except (ImportError, OSError, RuntimeError):
        return None

    candidates = _translation_candidates(old_points, new_points, queries, matches, previous_gray.shape)
    return _verify_pixels(previous_gray, current_gray, previous_mask, current_mask, candidates) if candidates else None


def _atlas_landmarks(atlas, mask, torch, engine):
    global _atlas_cache
    if _atlas_cache is not None and _atlas_cache[0] is atlas and _atlas_cache[1] is mask:
        return _atlas_cache[2:]
    valid = np.asarray(mask, dtype=bool)
    eroded = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    points, descriptors = _landmarks(atlas, eroded, torch, engine, scale=.5, limit=8000)
    _atlas_cache = (atlas, mask, points, descriptors)
    return _atlas_cache[2:]


def _atlas_tiles(atlas, mask):
    global _atlas_tiles_cache
    if _atlas_tiles_cache is not None and _atlas_tiles_cache[0] is atlas and _atlas_tiles_cache[1] is mask:
        return _atlas_tiles_cache[2]
    h, w = atlas.shape
    valid = np.asarray(mask, dtype=bool)
    gray = atlas.astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.)
    size = _ATLAS_TILE_SIZE
    tiles = []
    for y in range(15, h - size, 42):
        for x in range(15, w - size, 42):
            if valid[y:y + size, x:x + size].mean() < .985:
                continue
            tile = detail[y:y + size, x:x + size]
            if tile.std() >= 7.:
                tiles.append((x, y, tile))
    _atlas_tiles_cache = (atlas, mask, tiles)
    return tiles


def _verify_atlas_texture(atlas, current, atlas_mask, current_mask, candidates):
    h, w = current.shape
    size = _ATLAS_TILE_SIZE
    tiles = _atlas_tiles(atlas, atlas_mask)
    gray = current.astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2.)
    estimates = {}
    for candidate in candidates[:6]:
        ox, oy = candidate.round().astype(int)
        visible = [(x, y, tile) for x, y, tile in tiles
                   if 10 <= x - ox <= w - size - 10 and 10 <= y - oy <= h - size - 10]
        matches = []
        for x, y, tile in visible:
            wx, wy = x - ox, y - oy
            if current_mask[wy - 4:wy + size + 4, wx - 4:wx + size + 4].mean() < .94:
                continue
            sample = detail[wy - 8:wy + size + 8, wx - 8:wx + size + 8]
            _, quality, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(sample, tile, cv2.TM_CCOEFF_NORMED))
            if quality >= .60:
                matches.append((ox - dx + 8, oy - dy + 8, quality, x, y))
        if len(matches) < 14:
            continue
        matches = np.asarray(matches)
        for center in np.unique(matches[:, :2], axis=0):
            agree = matches[np.linalg.norm(matches[:, :2] - center, axis=1) <= 2.5]
            if (len(agree) < max(14, int(.13 * len(visible)))
                    or len(np.unique(agree[:, 3] // 160)) < 4
                    or len(np.unique(agree[:, 4] // 105)) < 3):
                continue
            shift = tuple(np.rint(np.median(agree[:, :2], axis=0)).astype(int))
            quality = (len(agree), round(float(np.median(agree[:, 2])), 3))
            if shift not in estimates or quality > estimates[shift]:
                estimates[shift] = quality
    if not estimates:
        return None
    best = max(estimates, key=estimates.get)
    competing = max((quality[0] for shift, quality in estimates.items() if math.dist(shift, best) >= 5), default=0)
    if competing >= estimates[best][0] * .75:
        return None
    return float(best[0]), float(best[1])


def estimate_atlas_camera(atlas_gray, current_gray, atlas_mask, current_mask, *, screen_scale=1.) -> tuple[float, float] | None:
    """Return the current viewport origin in an immutable atlas, in atlas pixels."""
    if (not .25 <= screen_scale <= 4 or atlas_gray.ndim != 2 or current_gray.ndim != 2
            or atlas_gray.dtype != np.uint8 or current_gray.dtype != np.uint8
            or min(atlas_gray.shape) < 96 or min(current_gray.shape) < 96
            or np.shape(atlas_mask) != atlas_gray.shape or np.shape(current_mask) != current_gray.shape):
        return None
    valid = np.asarray(current_mask, dtype=bool)
    if screen_scale != 1.:
        scale = 1. / screen_scale
        current_gray = cv2.resize(current_gray, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA if scale < 1. else cv2.INTER_LINEAR)
        valid = cv2.resize(valid.astype(np.uint8), current_gray.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    if min(current_gray.shape) < 96 or valid.sum() < current_gray.size * .15:
        return None

    try:
        torch, engine = _runtime()
        with torch.inference_mode():
            atlas_points, atlas_descriptors = _atlas_landmarks(atlas_gray, atlas_mask, torch, engine)
            view_points, view_descriptors = _landmarks(current_gray, valid, torch, engine, scale=.5, limit=2500)
            if min(len(atlas_points), len(view_points)) < 12:
                return None
            scores, indices = (view_descriptors @ atlas_descriptors.T).topk(8, dim=1)
            queries, choices = ((scores >= .78) & (scores >= scores[:, :1] - .08)).nonzero(as_tuple=True)
            atlas_indices = indices[queries, choices].cpu().numpy()
            queries = queries.cpu().numpy()
    except (ImportError, OSError, RuntimeError):
        return None

    candidates = _translation_candidates(view_points, atlas_points, atlas_indices, queries,
                                         current_gray.shape, local=False, limit=8)
    return _verify_atlas_texture(atlas_gray, current_gray, atlas_mask, valid, candidates) if candidates else None
