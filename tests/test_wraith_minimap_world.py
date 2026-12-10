import base64
import unittest

import cv2
import numpy as np

from vision_module.cw_minimap import _dot_template
from vision_module.player_localization_standalone.player_localization_lab.geometry import MinimapGeometry
from vision_module.standalone_role import _subway_minimap_observation


class WraithMinimapWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(109)
        canvas = rng.integers(19, 27, size=(66, 255), dtype=np.uint8)
        canvas[38:50, 24:232] = rng.integers(52, 100, size=(12, 208), dtype=np.uint8)
        canvas[42:45, 24:232] += 48
        cls.artwork = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGRA)
        encoded = base64.b64encode(cv2.imencode(".png", cls.artwork)[1]).decode()
        cls.geometry = MinimapGeometry(
            {"map_id": 10003068, "minimap_meta":
                {"width": 4090, "height": 1060, "centerX": 694, "centerY": 464, "canvas": encoded}},
            1.,
        )

    def frame(self, *, left=9, top=72, size=(256, 66), points=((210, 35),), artwork=None):
        frame = np.full((768, 1366, 3), 215, dtype=np.uint8)
        width, height = size
        frame[top - 64:top, left - 4:left + width + 5] = (215, 193, 143)
        artwork = self.artwork if artwork is None else artwork
        frame[top:top + height, left:left + width] = cv2.resize(artwork[:, :, :3], size)
        template = _dot_template()
        marker = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
        marker[template >= 220] = (30, 255, 255)
        marker[(template > 150) & (template < 220)] = (30, 218, 221)
        for x, y in points:
            frame[top + y - 3:top + y + 3, left + x - 3:left + x + 3] = marker
        return frame

    def test_world_uses_verified_canvas_origin_and_actual_width(self):
        for left, top, width, height in ((9, 72, 256, 66), (17, 102, 255, 66)):
            with self.subTest(left=left, top=top, width=width):
                frame = self.frame(left=left, top=top, size=(width, height))
                observation = _subway_minimap_observation(frame, self.artwork)
                self.assertIsNotNone(observation)
                self.assertEqual(observation.inner_box, (left, top, width, height))
                self.assertEqual(observation.pixel_pos, (210, 35))
                world = self.geometry.world(observation, frame)
                self.assertIsNotNone(world)
                self.assertAlmostEqual(world[0], 210 * 4090 / width - 694)
                self.assertAlmostEqual(world[1], 35 * 1060 / height - 464)

    def test_wrong_artwork_and_missing_or_ambiguous_marker_do_not_make_world_evidence(self):
        frame = self.frame(artwork=np.zeros_like(self.artwork))
        self.assertIsNone(_subway_minimap_observation(frame, self.artwork))

        for points in ((), ((61, 20), (210, 35))):
            with self.subTest(points=points):
                frame = self.frame(points=points)
                observation = _subway_minimap_observation(frame, self.artwork)
                self.assertIsNotNone(observation)
                self.assertIsNone(self.geometry.world(observation, frame))
