from base64 import b64encode
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from vision_module.player_localization_standalone.player_localization_lab.locator import PlayerLocator
from vision_module.standalone_role import locator_settings


class StandaloneMinimapScaleTests(TestCase):
    def test_scaled_canvas_requires_full_matching_artwork_and_retries_after_a_delay(self):
        art = np.random.default_rng(24).integers(30, 165, (60, 80), dtype=np.uint8)
        canvas = b64encode(cv2.imencode('.png', art)[1].tobytes()).decode('ascii')
        geometry = dict(map_id=1, minimap_meta=dict(width=1280, height=960, canvas=canvas))
        settings = dict(locator_settings(1), minimap_scale_fallbacks=(.975,))
        locator = PlayerLocator(None, settings, geometry)
        width, height = round(80 * .975), round(60 * .975)
        scaled = SimpleNamespace(inner_box=(10, 65, width, height))
        missing = SimpleNamespace(inner_box=None)
        fallback_tracker = SimpleNamespace(detect=Mock(return_value=scaled))
        locator.tracker.detect = Mock(return_value=missing)
        locator._new_tracker = Mock(return_value=fallback_tracker)
        identity = locator.detector.feature_identity

        frame = np.zeros((160, 160, 3), dtype=np.uint8)
        observation, native_geometry = locator._observe_minimap(frame, 1.)
        self.assertIs(observation, missing)
        self.assertEqual(native_geometry.scale, 1.)

        frame[65:65 + height, 10:10 + width] = cv2.resize(art, (width, height))[:, :, None]
        observation, _ = locator._observe_minimap(frame, 1.4)
        self.assertIs(observation, missing)
        locator._new_tracker.assert_called_once()

        observation, adjusted_geometry = locator._observe_minimap(frame, 1.7)
        self.assertIs(observation, scaled)
        self.assertEqual(adjusted_geometry.scale, .975)
        self.assertIs(locator.detector.feature_identity, identity)

        scaled.inner_box = (10, 65, width, height - 1)
        observation, native_geometry = locator._observe_minimap(frame, 1.8)
        self.assertIs(observation, missing)
        self.assertEqual(native_geometry.scale, 1.)
