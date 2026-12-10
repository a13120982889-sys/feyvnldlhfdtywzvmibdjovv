from pathlib import Path
import cv2
import numpy as np
from unittest import TestCase

from vision_module.tomb_health_bar import has_monster_health_bar
from vision_module.tomb_scenery import filter_tomb_scenery


ASSETS = Path(__file__).resolve().parents[1] / "vision_module" / "vision_assets"


def loot_frame(x, y, *, with_bones=True):
    frame = np.full((768, 1366, 3), (43, 76, 141), dtype=np.uint8)
    with np.load(ASSETS / "tomb_i_background_templates.npz", allow_pickle=False) as data:
        frame[y+13:y+32, x+17:x+42] = data["loot_cyan_front"]
        if with_bones:
            frame[y+2:y+18, x+5:x+24] = data["loot_bones_roll"]
    return frame


class TombLootTests(TestCase):
    def test_both_parts_remove_only_low_confidence_detection_where_they_appear(self):
        for x, y in ((413, 454), (1067, 488)):
            with self.subTest(x=x, y=y):
                frame = loot_frame(x, y)
                low = (.461, x, y, 53, 34)
                high = (.50, x, y, 53, 34)
                distant = (.16, x-118, y+7, 64, 49)
                self.assertEqual(filter_tomb_scenery(frame, (low, high, distant)), [high, distant])

    def test_partial_match_and_match_within_taller_box_keep_the_candidate(self):
        frame = loot_frame(413, 454, with_bones=False)
        isolated_book = (.18, 413, 454, 53, 34)
        self.assertEqual(filter_tomb_scenery(frame, [isolated_book]), [isolated_book])
        frame = loot_frame(413, 454)
        surrounding_mob = (.18, 404, 421, 70, 72)
        self.assertEqual(filter_tomb_scenery(frame, [surrounding_mob]), [surrounding_mob])

    def test_current_health_bar_overrides_an_exact_loot_shape(self):
        frame = loot_frame(413, 454)
        candidate = (.17, 413, 454, 53, 34)
        x, y = 416, 428
        frame[y:y+7, x:x+55] = 96
        frame[y+2:y+5, x+2:x+51] = (5, 5, 5)
        frame[y+2:y+5, x+2:x+22] = (48, 201, 28)
        self.assertTrue(has_monster_health_bar(frame, candidate[1:5]))
        self.assertEqual(filter_tomb_scenery(frame, [candidate]), [candidate])

    def test_live_dog_pose_overlapping_loot_keeps_the_candidate(self):
        frame = loot_frame(413, 454)
        with np.load(ASSETS / "cw_tomb_motion.npz", allow_pickle=False) as data:
            sprite = cv2.resize(data["skeledog_jump"], (56, 34), interpolation=cv2.INTER_AREA)
        x, y = 411, 454
        alpha = sprite[:, :, 3:4].astype(np.float32) / 255
        patch = frame[y:y+34, x:x+56]
        patch[:] = np.rint(sprite[:, :, :3] * alpha + patch * (1-alpha)).astype(np.uint8)
        candidate = (.17, x, y, 56, 34)
        self.assertEqual(filter_tomb_scenery(frame, [candidate]), [candidate])
