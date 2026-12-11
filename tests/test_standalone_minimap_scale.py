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

    def test_forest_diagnostic_distinguishes_box_mask_and_outline_failures(self):
        settings = locator_settings("010006110")
        self.assertTrue(settings["yellow_diagnostics"])
        self.assertFalse(locator_settings("010004134")["yellow_diagnostics"])
        locator = PlayerLocator(None, settings)
        tracker = locator.tracker
        tracker.find_minimap_inner_box = Mock(return_value=None)
        frame = np.full((160, 200, 3), 140, dtype=np.uint8)

        missing = tracker.detect(frame)
        self.assertEqual(locator._yellow_diagnostic(frame, 1., missing, None, None)["state"], "inner_box_missing")
        self.assertIsNone(locator._yellow_diagnostic(frame, 1.2, missing, None, None))
        self.assertIsNotNone(locator._yellow_diagnostic(frame, 2.1, missing, None, None))

        tracker.set_manual_inner_box((12, 24, 90, 80))
        empty = tracker.detect(frame)
        trace = locator._yellow_diagnostic(frame, 2.2, empty, None, None)
        self.assertEqual((trace["state"], trace["inner_box"], trace["mask_px"]),
                         ("hsv_empty", (12, 24, 90, 80), 0))

        # Solid yellow passes HSV and connected components but lacks the core density and outline.
        frame[58:63, 45:50] = (0, 255, 255)
        rejected = tracker.detect(frame)
        trace = locator._yellow_diagnostic(frame, 2.3, rejected, None, None)
        self.assertEqual((trace["state"], trace["mask_px"], trace["outlined_candidates"]),
                         ("outline_rejected", 25, 0))
        self.assertEqual(trace["reject"], {"density": 1})

    def test_forest_diagnostic_preserves_yellow_selection_and_reports_tie(self):
        locator = PlayerLocator(None, locator_settings(10006110))
        tracker = locator.tracker
        tracker.set_manual_inner_box((12, 24, 90, 80))
        frame = np.full((160, 200, 3), 140, dtype=np.uint8)
        cv2.circle(frame, (48, 64), 4, (24, 24, 24), -1)
        cv2.circle(frame, (48, 64), 2, (0, 255, 255), -1)

        detected = tracker.detect(frame)
        trace = locator._yellow_diagnostic(frame, 3., detected, None, None)
        self.assertEqual((trace["state"], trace["outlined_candidates"], trace["yellow_subpixel"]),
                         ("yellow_found_world_missing", 1, (36., 40.)))
        tracker.yellow_diagnostics_enabled = False
        plain = tracker.detect(frame)
        self.assertEqual((plain.is_detected, plain.subpixel_pos, plain.yellow_confidence),
                         (detected.is_detected, detected.subpixel_pos, detected.yellow_confidence))
        self.assertIsNone(plain.yellow_diagnostic)
        self.assertIsNone(locator._yellow_diagnostic(frame, 3., plain, None, None))

        tracker.yellow_diagnostics_enabled = True
        cv2.circle(frame, (73, 64), 4, (24, 24, 24), -1)
        cv2.circle(frame, (73, 64), 2, (0, 255, 255), -1)
        undecided = tracker.detect(frame)
        trace = locator._yellow_diagnostic(frame, 3.2, undecided, None, None)
        self.assertFalse(undecided.is_detected)
        self.assertEqual((trace["state"], trace["outlined_candidates"], trace["candidate_scores"]),
                         ("outline_ambiguous", 2, [1., 1.]))
