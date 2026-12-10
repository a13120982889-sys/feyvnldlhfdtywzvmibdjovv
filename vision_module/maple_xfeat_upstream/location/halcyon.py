"""Connect the pinned Maple_xfeat localizer to Halcyon's captured frames and map assets."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ...maple_xfeat import estimate_atlas_camera
from .async_localizer import AsyncLocalizer


_ASSETS = Path(__file__).resolve().parents[2] / "vision_assets"
# Absolute Classic World coordinates of each WZ-rendered atlas's upper left.
_MAP_ORIGINS = {
    "010004134": (-1051, -647),
    "010004135": (-1186, -535),
    "010004136": (-916, -509),
}


@dataclass(frozen=True)
class _Atlas:
    bgr: np.ndarray
    mask: np.ndarray
    origin: np.ndarray
    meta: dict


@lru_cache(maxsize=len(_MAP_ORIGINS))
def _atlas(map_id):
    if map_id not in _MAP_ORIGINS:
        return None
    path = _ASSETS / f"maple_{map_id}.png"
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    return _Atlas(image[:, :, :3].copy(), (image[:, :, 3] >= 245).astype(np.uint8) * 255,
                  np.array(_MAP_ORIGINS[map_id]), {"map_id": map_id})


class _HalcyonLocalizer(AsyncLocalizer):
    def __init__(self, atlas):
        super().__init__(atlas, max_coast=1.2)
        self.atlas_gray = cv2.cvtColor(atlas.bgr, cv2.COLOR_BGR2GRAY)
        self.atlas_mask = cv2.erode(atlas.mask, np.ones((5, 5), np.uint8))

    def _job(self, gray, mask, timestamp, generation, prior_camera=None):
        start = perf_counter()
        try:
            origin = estimate_atlas_camera(self.atlas_gray, gray, self.atlas_mask, mask)
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            origin = None
        if origin is not None:
            h, w = gray.shape
            x, y = origin
            visible = cv2.warpAffine(self.atlas_mask, np.float32(((1, 0, -x), (0, 1, -y))), (w, h),
                                     flags=cv2.INTER_NEAREST)
            visible = cv2.bitwise_and(visible, mask)
            points = cv2.goodFeaturesToTrack(gray, 140, .02, 24, mask=visible)
            if points is not None and len(points) >= 16:
                points = points.reshape(-1, 2)
                world = np.add(origin, self.atlas.origin).astype(np.float32)
                found = world, len(points), 0, points, 0.
                return gray, timestamp, generation, found, "XFeat atlas landmarks", (perf_counter() - start) * 1000
        return super()._job(gray, mask, timestamp, generation, prior_camera)


def create_localizer(map_id):
    atlas = _atlas(map_id)
    return _HalcyonLocalizer(atlas) if atlas is not None else None
