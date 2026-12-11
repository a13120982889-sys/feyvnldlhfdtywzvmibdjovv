from base64 import b64encode
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from vision_module.player_localization_standalone.player_localization_lab.locator import PlayerLocator, VisualReacquireAnchor
from vision_module.standalone_role import locator_settings


class StandaloneMinimapScaleTests(TestCase):
    def test_visual_reacquire_uses_only_fresh_same_session_and_foothold_from_600_to_850_ms(self):
        art = np.full((77, 125), 90, dtype=np.uint8)
        canvas = b64encode(cv2.imencode(".png", art)[1].tobytes()).decode("ascii")
        payload = dict(
            map_id=10004134, minimap_meta=dict(width=2006, height=1232, canvas=canvas),
            footholds=[dict(x1=54, x2=174, y1=-152, y2=-152),
                       dict(x1=112, x2=158, y1=15, y2=15)],
        )
        geometry = PlayerLocator(None, locator_settings("010004134"), payload).geometry
        basis = ("mscw", "010004134", (20, 71, 125, 77), 1.)
        anchor = VisualReacquireAnchor(10., 7, basis, (141.3, -279.), (605., 480.))
        context = dict(fresh=True, world=(157.348, -263.), frame_at=10.718,
                       observed_at=10.718, world_basis=basis)
        check = PlayerLocator._visual_reacquire_feet
        for at in (10.6, 10.718, 10.85):
            with self.subTest(at=at):
                self.assertEqual(check(anchor, dict(context, frame_at=at, observed_at=at), geometry, 7, 0),
                                 anchor.feet)
        for at in (10.599, 10.851):
            self.assertIsNone(check(anchor, dict(context, frame_at=at, observed_at=at), geometry, 7, 0))
        self.assertIsNone(check(anchor, context, geometry, 8, 0))
        self.assertIsNone(check(anchor, context, geometry, 7, 1))
        self.assertIsNone(check(anchor, dict(context, fresh=False), geometry, 7, 0))
        self.assertIsNone(check(anchor, dict(context, observed_at=10.68), geometry, 7, 0))
        self.assertIsNone(check(anchor, dict(context, world_basis=("different",)), geometry, 7, 0))
        self.assertIsNone(check(anchor, dict(context, world=(157.348, -247.)), geometry, 7, 0))
        self.assertIsNone(check(anchor, context, None, 7, 0))

        edge = VisualReacquireAnchor(10., 7, basis, (166., -279.), anchor.feet)
        self.assertIsNone(check(edge, dict(context, world=(175., -263.)), geometry, 7, 0))
        geometry.foothold_segments.append((50., -145., 180., -145.))
        self.assertIsNone(check(anchor, context, geometry, 7, 0))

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

    def test_recent_full_canvas_recovers_an_inner_box_using_current_yellow(self):
        rng = np.random.default_rng(37)
        artwork = rng.integers(65, 172, (72, 100), dtype=np.uint8)
        canvas = b64encode(cv2.imencode('.png', artwork)[1].tobytes()).decode('ascii')
        geometry = dict(map_id=1, minimap_meta=dict(width=1600, height=1152, canvas=canvas))
        locator = PlayerLocator(None, dict(locator_settings(1), yellow_diagnostics=True), geometry)
        tracker = locator.tracker
        box = (30, 65, 100, 72)
        tracker.find_minimap_inner_box = Mock(return_value=box)

        def game_frame(image, yellow_x=None, x_offset=0):
            frame = np.full((188, 234, 3), 20, dtype=np.uint8)
            x, y, width, height = box
            x += x_offset
            frame[y:y + height, x:x + width] = image[:, :, None]
            if yellow_x is not None:
                cv2.circle(frame, (x + yellow_x, y + 25), 4, (24, 24, 24), -1)
                cv2.circle(frame, (x + yellow_x, y + 25), 2, (0, 255, 255), -1)
            return frame

        initial, _ = locator._observe_minimap(game_frame(artwork, 45), 1., capture_epoch=7)
        self.assertEqual(initial.subpixel_pos, (45., 25.))
        self.assertEqual(locator._verified_minimap_canvas[1:], (box, 1.))

        noise = rng.normal(0, 1, artwork.shape)
        def canvas_at_score(low, high):
            for strength in np.arange(18., 34., .1):
                softened = np.clip(artwork + noise * strength, 0, 255).astype(np.uint8)
                current = game_frame(softened, 49)
                score = locator._full_minimap_score(current, locator.geometry, box)
                if low <= score < high:
                    return current
            self.fail(f'could not construct a canvas score in [{low}, {high})')

        current = canvas_at_score(.771, .780)
        tracker.cached_inner_box = None
        tracker.find_minimap_inner_box.return_value = None
        weak = canvas_at_score(.760, .769)
        rejected, _ = locator._observe_minimap(weak, 1.25, capture_epoch=7)
        self.assertIsNone(rejected.inner_box)
        recovered, recovered_geometry = locator._observe_minimap(current, 1.35, capture_epoch=7)
        self.assertEqual(recovered.inner_box, box)
        self.assertEqual(recovered.subpixel_pos, (49., 25.))
        self.assertTrue(recovered.yellow_diagnostic["canvas_recheck"])
        self.assertIsNotNone(recovered_geometry.world(recovered, current))
        self.assertEqual(locator._verified_minimap_canvas[2], 1.)
        self.assertIsNone(tracker.cached_inner_box)

        for frame in (game_frame(artwork), game_frame(artwork, 49, x_offset=1)):
            result, _ = locator._observe_minimap(frame, 1.5, capture_epoch=7)
            self.assertIsNone(result.inner_box)
            self.assertFalse(result.is_detected)
        late, _ = locator._observe_minimap(current, 5., capture_epoch=7)
        self.assertEqual(late.inner_box, box)
        self.assertEqual(late.yellow_diagnostic["canvas_recheck_age_ms"], 4000)
        self.assertEqual(locator._verified_minimap_canvas[2], 1.)
        expired, _ = locator._observe_minimap(current, 5.001, capture_epoch=7)
        self.assertIsNone(expired.inner_box)

        tracker.find_minimap_inner_box.return_value = box
        locator._observe_minimap(game_frame(artwork, 45), 5.1, capture_epoch=7)
        self.assertEqual(locator._verified_minimap_canvas[2], 5.1)
        tracker.cached_inner_box = None
        tracker.find_minimap_inner_box.return_value = None

        # Same pixels in a fresh capture session cannot borrow the prior proof.
        new_epoch, _ = locator._observe_minimap(current, 5.2, capture_epoch=8)
        self.assertIsNone(new_epoch.inner_box)
        self.assertIsNone(locator._verified_minimap_canvas)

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
