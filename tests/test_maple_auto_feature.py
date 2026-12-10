import unittest

import cv2
import numpy as np

from vision_module.maple_auto_feature import build_calibration_feature


class MapleAutoFeatureTests(unittest.TestCase):
    @staticmethod
    def scene(x, y, background):
        frame = np.full((120, 150, 3), background, np.uint8)
        head = (x + 21, y + 16)
        cv2.ellipse(frame, head, (16, 12), 0, 0, 360, (50, 70, 160), -1)
        cv2.ellipse(frame, (head[0], head[1] + 3), (12, 7), 0, 0, 360, (198, 220, 245), -1)
        cv2.circle(frame, (head[0] - 3, head[1] + 3), 3, (24, 30, 80), -1)
        cv2.rectangle(frame, (x + 13, y + 29), (x + 29, y + 54), (50, 180, 90), -1)
        return frame, (x, y, 42, 55)

    def test_feature_stays_on_the_head_when_avatar_and_background_move(self):
        previous = self.scene(20, 18, (75, 105, 182))
        frame, body = self.scene(60, 30, (100, 75, 30))
        polygon = build_calibration_feature(frame, body, reference=previous)
        self.assertIsNotNone(polygon)
        self.assertGreater(cv2.contourArea(np.array(polygon, np.int32)), 105)
        self.assertEqual(cv2.pointPolygonTest(np.array(polygon, np.int32), (81, 46), False), 1)
        self.assertTrue(all(60 < x < 102 and 30 < y < 62 for x, y in polygon))

    def test_flat_or_clipped_body_does_not_make_a_feature(self):
        frame = np.full((90, 90, 3), 80, np.uint8)
        self.assertIsNone(build_calibration_feature(frame, (20, 20, 35, 40)))
        self.assertIsNone(build_calibration_feature(frame, (70, 20, 35, 40)))


if __name__ == "__main__":
    unittest.main()
