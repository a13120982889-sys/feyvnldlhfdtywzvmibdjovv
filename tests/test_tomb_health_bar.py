from concurrent.futures import Future
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from vision_module.nearby_mob_detector import NearbyMobDetector
from vision_module.tomb_health_bar import has_monster_health_bar, monster_health_bar_centers


def wounded_dog_frame():
    frame = np.full((240, 480, 3), (29, 85, 132), dtype=np.uint8)
    frame[103:110, 269:324] = 96
    frame[105:108, 271:320] = (5, 5, 5)
    frame[105:108, 271:290] = (48, 201, 28)
    frame[126:180, 271:320] = np.random.default_rng(576).integers(25, 235, (54, 49, 3), dtype=np.uint8)
    return frame


class TombRecoveryTests(TestCase):
    player = (72, 120, 48, 60)
    dog = (.84, 271, 126, 49, 54)
    tomb = "010004134"

    def test_living_dog_needs_both_thin_gray_rims_and_a_colored_fill(self):
        frame = wounded_dog_frame()
        self.assertTrue(has_monster_health_bar(frame, self.dog[1:5]))
        self.assertEqual(monster_health_bar_centers(frame), ((292, 106),))
        frame[108:110, 269:324] = (29, 85, 132)
        self.assertFalse(has_monster_health_bar(frame, self.dog[1:5]))

    def test_distant_recheck_uses_configured_range_and_current_pixels(self):
        current = wounded_dog_frame()
        reference = current.copy()
        self.assertIsNone(NearbyMobDetector._match(current, self.player, reference, self.player, self.dog))
        self.assertEqual(NearbyMobDetector._match(current, self.player, reference, self.player, self.dog, 220),
                         self.dog)
        current[126:180, 271:320] = (29, 85, 132)
        self.assertIsNone(NearbyMobDetector._match(current, self.player, reference, self.player, self.dog, 220))

    def test_fresh_preview_does_not_require_a_player_or_publish_a_bare_corpse(self):
        current = wounded_dog_frame()
        detector = NearbyMobDetector(None, lambda _: None, skeleton_model_path="unused.onnx")
        self.addCleanup(detector.close)
        detector._preview_map = self.tomb
        detector._preview_next_at = 11.0
        future = Future()
        future.set_result((self.tomb, 9.8, current.copy(), (self.dog,)))
        detector._preview_pending = future
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=10.0):
            self.assertEqual(detector.preview_skeletons(current, self.tomb), (self.dog,))
            self.assertEqual(detector.preview_skeletons(current, self.tomb, primary=(self.dog,)), ())
            current[103:110, 269:324] = (29, 85, 132)
            self.assertEqual(detector.preview_skeletons(current, self.tomb), ())
        self.assertIsNone(detector._sample)
