from unittest import TestCase

import cv2
import numpy as np

from vision_module.cw_minimap import DEFAULT_MINIMAP_RECT, minimap_rect, wide_minimap_dot_scores


def minimap_fixture(right):
    frame = np.full((213, 760, 3), (17, 20, 24), dtype=np.uint8)
    frame[43:53, 16:right - 7] = (248, 248, 248)
    frame[43:53, right - 69:right - 58] = (182, 143, 26)
    frame[43:53, right - 42:right - 7] = (59, 146, 207)
    frame[56:97, 16:right - 6] = (192, 181, 141)
    frame[97:99, 16:right - 6] = 207
    frame[102:105, 16:right - 6] = 224
    frame[105:169, 16:right - 6] = (35, 37, 40)
    frame[169:174, 16:right - 6] = 228
    frame[105:174, right - 6:right - 2] = (236, 235, 231)
    return frame


class WideMinimapTests(TestCase):
    def test_wide_frames_extend_only_the_right_edge(self):
        for right in (278, 387, 611):
            with self.subTest(right=right):
                self.assertEqual(minimap_rect(minimap_fixture(right)), (3, 1, right - 3, 212))

    def test_narrow_unconfirmed_and_empty_frames_keep_the_legacy_region(self):
        wide = minimap_fixture(387)
        wide[105:174, 381:385] = 0
        for frame in (None, np.zeros((213, 760, 3), np.uint8), minimap_fixture(215), wide):
            self.assertEqual(minimap_rect(frame), DEFAULT_MINIMAP_RECT)

    def test_selects_yellow_dot_on_right_and_ignores_gray_and_outside_lookalikes(self):
        frame = minimap_fixture(387)
        pattern = np.array([[0, 0, 1, 1, 0, 0], [0, 1, 1, 1, 1, 0],
                            [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1],
                            [0, 1, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0]], dtype=bool)
        dot = np.where(pattern[..., None], (76, 222, 242), (35, 37, 40)).astype(np.uint8)
        template = cv2.cvtColor(dot, cv2.COLOR_BGR2GRAY)
        frame[123:129, 142:148] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
        frame[122:128, 302:308] = dot
        frame[187:193, 271:277] = dot
        x, y, width, height = minimap_rect(frame)
        crop = frame[y:y + height, x:x + width]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scores = wide_minimap_dot_scores(crop, gray, template)
        _, score, _, location = cv2.minMaxLoc(scores)
        self.assertGreater(score, 0.99)
        self.assertEqual(location, (302 - x, 122 - y))
        self.assertEqual(scores[123 - y, 142 - x], 0.0)
        self.assertEqual(scores[187 - y, 271 - x], 0.0)

        frame[122:128, 302:308] = (35, 37, 40)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        self.assertEqual(wide_minimap_dot_scores(crop, gray, template).max(), 0.0)
