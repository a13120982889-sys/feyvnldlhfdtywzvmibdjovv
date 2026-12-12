from base64 import b64encode
from time import perf_counter
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_module.player_localization_standalone.player_localization_lab.locator import PlayerLocator
from vision_module.player_localization_standalone.src.vision.tracker import TrackerResult
from vision_module.standalone_role import locator_settings


class MinimapScopeTests(TestCase):
    box = (10, 64, 125, 77)

    def setUp(self):
        self.frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        art = np.random.default_rng(7).integers(30, 160, (77, 125), dtype=np.uint8)
        canvas = b64encode(cv2.imencode('.png', art)[1].tobytes()).decode('ascii')
        payload = dict(map_id=10004134, minimap_meta=dict(width=2006, height=1232, canvas=canvas))
        self.locator = PlayerLocator(None, locator_settings('010004134'), payload)
        self.detector = self.locator.detector
        self.guard = self.detector._minimap_player_guard

    def observe(self, box, epoch=7):
        result = TrackerResult(inner_box=box, is_detected=bool(box), norm_pos=(.4, .6) if box else None)
        with patch.object(self.locator.tracker, 'detect', return_value=result):
            _, packet = self.locator.process(self.frame, perf_counter(), render=False, capture_epoch=epoch)
        return packet

    def seed(self, epoch=7):
        context = self.observe(self.box, epoch)['world_context']
        self.guard.confirm((500, 400), context, context['frame_at'], strong=True)
        self.assertTrue(self.detector._has_trusted_identity_anchor(context, context['frame_at']))
        return self.guard.anchor

    def test_missing_box_keeps_identity_but_never_supplies_old_world(self):
        anchor = self.seed()
        missing = self.observe(None)
        self.assertIs(self.guard.anchor, anchor)
        self.assertIsNone(missing['minimap_box'])
        self.assertIsNone(missing['world'])
        self.assertIsNone(missing['prior'])
        self.assertFalse(missing['world_context']['fresh'])
        self.assertFalse(self.detector._has_trusted_identity_anchor(missing['world_context'], missing['frame_at']))

        restored = self.observe(self.box)
        self.assertIs(self.guard.anchor, anchor)
        self.assertTrue(self.detector._has_trusted_identity_anchor(restored['world_context'], restored['frame_at']))

    def test_shift_masks_current_region_and_demands_new_basis_verification(self):
        anchor = self.seed()
        self.assertTrue(self.detector._point_excluded(10, 90, 'player'))
        moved = self.observe((11, 64, 125, 77))
        self.assertFalse(self.detector._point_excluded(10, 90, 'player'))
        self.assertTrue(self.detector._point_excluded(135, 90, 'player'))
        self.assertTrue(moved['world_context']['fresh'])
        self.assertIs(self.guard.anchor, anchor)
        self.assertFalse(self.detector._has_trusted_identity_anchor(moved['world_context'], moved['frame_at']))

    def test_fixed_panel_edit_still_invalidates_anchor_even_if_equal_to_live_box(self):
        self.seed()
        self.locator.settings['excluded_rois'] = [self.box]
        self.observe(self.box)
        self.assertIsNone(self.guard.anchor)

    def test_same_resolution_capture_restart_discards_all_transient_state(self):
        locator = self.locator
        self.seed(epoch=None)
        old_tracker = locator.tracker
        old_tracker.cached_inner_box = self.box
        locator._scaled_minimap = (Mock(), locator.geometry)
        locator._next_scale_probe = float('inf')
        locator._verified_minimap_canvas = (locator.geometry, self.box, perf_counter())
        locator._yellow_diagnostic_at['yellow_missing'] = perf_counter()
        self.assertIsNotNone(locator.kalman.x)
        prior = self.detector._player_camera_prior
        prior.visual_at = perf_counter()
        prior.raw_history.append((prior.visual_at, (1., 2.)))
        _, packet = locator.process(self.frame, perf_counter(), render=False, capture_epoch=1)
        self.assertIsNot(locator.tracker, old_tracker)
        self.assertIsNone(locator.tracker.cached_inner_box)
        self.assertIsNone(locator._scaled_minimap)
        self.assertLess(locator._next_scale_probe, float('inf'))
        self.assertIsNone(locator._verified_minimap_canvas)
        self.assertFalse(locator._yellow_diagnostic_at)
        self.assertIsNone(locator.kalman.x)
        self.assertEqual(locator.kalman.measurement_step_px, locator.geometry.steps[0])
        self.assertIsNone(self.guard.anchor)
        self.assertIsNone(prior.visual_at)
        self.assertFalse(prior.raw_history)
        self.assertIsNone(packet['world'])
        self.assertIsNone(packet['prior'])

        self.seed(epoch=1)
        locator.process(self.frame, perf_counter(), render=False, capture_epoch=2)
        self.assertIsNone(self.guard.anchor)
        self.assertIsNone(locator.kalman.x)
