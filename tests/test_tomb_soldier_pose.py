from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np

from vision_module.tomb_soldier_pose import matches_fallen_tomb_soldier


ASSET = Path(__file__).resolve().parents[1] / "vision_module/vision_assets/cw_tomb_soldier_poses.npz"


def _draw_sprite(frame, image, left, top, mirror=False):
    if mirror:
        image = cv2.flip(image, 1)
    height, width = image.shape[:2]
    width, height = round(.96 * width), round(.96 * height)
    sprite = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    alpha = sprite[:, :, 3:4].astype(np.float32) / 255
    patch = frame[top:top + height, left:left + width]
    patch[:] = np.rint(sprite[:, :, :3] * alpha + patch * (1 - alpha)).astype(np.uint8)
    return left, top, width, height


class TombSoldierPoseTests(TestCase):
    def test_accepts_fallen_shapes_in_both_directions(self):
        with np.load(ASSET, allow_pickle=False) as poses:
            for name in ("fallen_1", "fallen_2"):
                for mirror in (False, True):
                    with self.subTest(name=name, mirror=mirror):
                        frame = np.full((768, 1366, 3), (51, 77, 108), dtype=np.uint8)
                        x, y, width, height = _draw_sprite(frame, poses[name], 631, 520, mirror=mirror)
                        self.assertTrue(matches_fallen_tomb_soldier(frame, (x + 2, y - 7, width - 4, height + 8)))

    def test_keeps_active_poses_and_uses_current_candidate_location(self):
        with np.load(ASSET, allow_pickle=False) as poses:
            for name in ("stand_2", "move_3", "hit", "attack_0"):
                with self.subTest(name=name):
                    frame = np.full((768, 1366, 3), (51, 77, 108), dtype=np.uint8)
                    _draw_sprite(frame, poses["fallen_1"], 631, 520)
                    x, y, width, height = _draw_sprite(frame, poses[name], 725, 500)
                    frame[y + 22:y + 40, x + 15:x + 31] = (190, 179, 215)
                    self.assertFalse(matches_fallen_tomb_soldier(frame, (x - 3, y + 2, width, height)))
