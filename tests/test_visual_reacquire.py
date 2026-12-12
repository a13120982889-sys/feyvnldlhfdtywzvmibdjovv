from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from vision_module.player_localization_standalone.player_localization_lab import locator as locator_module
from vision_module.player_localization_standalone.src.vision import player_localizer
from vision_module.standalone_role import locator_settings


class VisualReacquireTests(TestCase):
    def setUp(self):
        assets = TemporaryDirectory()
        self.addCleanup(assets.cleanup)
        self.detector = player_localizer.PlayerLocalizer(
            assets.name, config={'player_localization_mode': 'world_camera',
                                 'player_feature_matching_enabled': False},
        )
        self.frame = np.zeros((400, 700, 3), dtype=np.uint8)
        self.feet = (500, 240)
        self.context = {'visual_reacquire_feet': self.feet}
        self.detector._adapt_player_templates = lambda _: None
        self.detector._player_motion_context = lambda _frame, _regions: self.context
        self.detector._player_vote_accepted = lambda *_: True
        self.detector._player_camera_prior.confirm = lambda *_, **__: None
        self.detector._player_name_rescue.take = lambda *_: []
        self.detector._player_name_rescue.submit = lambda *_, **__: False
        self.detector._publish_camera_estimate = lambda *_: False
        template = np.zeros((6, 20), dtype=np.uint8)
        self.detector.player_parts = [('nametag_full', self.frame[:6, :20], template, 0, 20)]
        self.detector.nameplate_identity = SimpleNamespace(gray=template)
        self.detector.nametag_color_profile = None
        self.detector._player_camera_prior.packet = {
            'roi': (60, 80, 180, 180), 'screen': (150, 170), 'estimated': True, 'anchored': True,
        }

    def scan_name(self, _frame, _identity, _name, region, **kwargs):
        x, y, w, h = region
        foot_x, foot_y = self.feet
        if x <= foot_x < x+w and y <= foot_y-20 < y+h:
            origin = (foot_x-10, foot_y-20)
            kwargs['candidate_evidence'][origin] = {'complete': True}
            return [(foot_x, foot_y, .98, True, *origin)]
        return []

    def test_extra_roi_can_observe_a_current_name_beyond_the_camera_roi(self):
        with patch.object(player_localizer, 'scan_verified_name', side_effect=self.scan_name):
            found, feet, _ = self.detector.detect_player(self.frame)

        report = self.detector.last_nameplate_diagnostics
        self.assertTrue(found)
        self.assertTrue(report['observed'])
        self.assertEqual(feet, self.feet)
        self.assertEqual(report['selected']['source'], 'nametag_text')
        self.assertEqual(report['counts']['visual_reacquire_scan'], 1)
        self.assertTrue(report['selected']['visual_reacquire_scan'])

    def test_old_feet_hint_does_not_report_a_visual_match_in_a_blank_frame(self):
        with patch.object(player_localizer, 'scan_verified_name', return_value=[]):
            self.detector.detect_player(self.frame)

        report = self.detector.last_nameplate_diagnostics
        self.assertEqual(report['counts']['visual_reacquire_scan'], 1)
        self.assertFalse(report['observed'])
        self.assertIsNone(report['selected'])
        self.assertEqual(self.detector.last_player_observed_time, 0)

    def test_locator_actor_flow_hint_only_searches_the_frame_that_received_it(self):
        with patch.object(locator_module, 'PlayerLocalizer', return_value=self.detector):
            locator = locator_module.PlayerLocator(None, locator_settings('010004134'))
        self.detector._player_motion_context = lambda _frame, _regions: locator.context
        missing_minimap = SimpleNamespace(inner_box=None, is_detected=False, registered_full_canvas=False)

        with patch.object(locator, '_observe_minimap', return_value=(missing_minimap, None)):
            with patch.object(player_localizer, 'scan_verified_name', return_value=[]):
                _, hinted = locator.process(self.frame, 10.27, direction=1, render=False,
                                            capture_epoch=3, actor_reacquire_feet=self.feet)
                _, next_frame = locator.process(self.frame, 10.36, direction=1, render=False, capture_epoch=3)

        self.assertEqual(hinted['world_context']['visual_reacquire_source'], 'actor_flow')
        self.assertEqual(hinted['world_context']['visual_reacquire_feet'], self.feet)
        self.assertEqual(hinted['nameplate_diagnostics']['counts']['visual_reacquire_scan'], 1)
        self.assertFalse(hinted['observed'])
        self.assertIsNone(hinted['feet'])
        self.assertIsNone(hinted['player_bbox'])
        self.assertIsNone(hinted['world'])
        self.assertEqual(self.detector.last_player_observed_time, 0)
        self.assertNotIn('visual_reacquire_feet', next_frame['world_context'])
        self.assertNotIn('visual_reacquire_scan', next_frame['nameplate_diagnostics']['counts'])

    def test_name_candidate_from_extra_roi_still_needs_spatial_acceptance(self):
        self.detector._player_vote_accepted = lambda *_: False
        with patch.object(player_localizer, 'scan_verified_name', side_effect=self.scan_name):
            self.detector.detect_player(self.frame)

        report = self.detector.last_nameplate_diagnostics
        self.assertEqual(report['counts']['visual_reacquire_scan'], 1)
        self.assertEqual(report['counts']['spatial_guard_rejected'], 1)
        self.assertFalse(report['observed'])
        self.assertEqual(self.detector.last_player_observed_time, 0)

    def test_normal_camera_match_skips_the_fallback_scan(self):
        self.detector._player_camera_prior.packet['roi'] = (460, 180, 140, 100)
        with patch.object(player_localizer, 'scan_verified_name', side_effect=self.scan_name):
            self.detector.detect_player(self.frame)

        report = self.detector.last_nameplate_diagnostics
        self.assertTrue(report['observed'])
        self.assertNotIn('visual_reacquire_scan', report['counts'])
        self.assertFalse(report['selected']['visual_reacquire_scan'])


class AnchoredFeatureContinuationTests(TestCase):
    def setUp(self):
        assets = TemporaryDirectory()
        self.addCleanup(assets.cleanup)
        self.detector = player_localizer.PlayerLocalizer(
            assets.name, config={'player_localization_mode': 'world_camera'},
        )
        self.frame = np.zeros((240, 360, 3), dtype=np.uint8)
        self.feet = (180, 145)
        self.feature_size = 8
        self.feature_offset = 20
        self.peaks = {}
        self.context = {
            'fresh': True, 'world': (200., 300.), 'map_id': 1,
            'world_basis': ('test', 1), 'camera_epoch': 7, 'horizontal_moving': False,
        }
        self.camera = {
            'roi': (100, 50, 170, 150), 'screen': self.feet, 'sigma': (3., 3.),
            'camera_world': (20., 155.), 'estimated': True, 'anchored': True,
            'stationary': (True, True), 'yellow_moving': (False, False),
        }
        self.detector._player_camera_prior.packet = self.camera
        self.detector._adapt_player_templates = lambda _: None
        self.detector._player_motion_context = lambda _frame, _regions: self.context
        self.detector._player_name_rescue.take = lambda *_: []
        self.detector._player_name_rescue.submit = lambda *_, **__: False
        name = np.random.default_rng(12).integers(0, 255, (6, 20), dtype=np.uint8)
        self.detector.player_parts = [('nametag_full', cv2.cvtColor(name, cv2.COLOR_GRAY2BGR), name, 0, 20)]
        self.detector.nameplate_identity = SimpleNamespace(
            gray=name, assess=lambda *_, **__: {'accepted': False}, occluded_near=lambda *_: (),
        )
        self.detector.nametag_color_profile = None
        self.detector.two_stage_profile = {
            'feature_r_gray': np.zeros((self.feature_size, self.feature_size), dtype=np.uint8),
            'offset_from_center_x': 0, 'offset_from_feet_y': self.feature_offset,
            'color_profile': {'is_saturated': True, 'h_mean': 0., 's_mean': 255.},
        }
        guard = self.detector._minimap_player_guard
        guard.anchor = (self.feet, self.context['world'], self.context['map_id'])
        guard.anchor_basis = self.context['world_basis']
        guard.anchor_epoch = self.context['camera_epoch']
        guard.anchor_strong = True
        guard.uncertain = False

    def _paint_feature(self, score, *, offset=(0, 0), wrong_colour=False):
        x = self.feet[0] + offset[0] - self.feature_size // 2
        y = self.feet[1] + offset[1] - self.feature_size - self.feature_offset
        red = 190 + len(self.peaks) * 16
        self.frame[y:y + self.feature_size, x:x + self.feature_size] = (
            (0, 150, 0) if wrong_colour else (0, 0, 150)
        )
        marker = (0, red, 0) if wrong_colour else (0, 0, red)
        self.frame[y, x] = marker
        intensity = cv2.cvtColor(np.array([[marker]], dtype=np.uint8), cv2.COLOR_BGR2GRAY)[0, 0]
        self.peaks[intensity] = score

    def _match_scores(self, gray, template, _mask):
        height = gray.shape[0] - template.shape[0] + 1
        width = gray.shape[1] - template.shape[1] + 1
        scores = np.full((height, width), -1., dtype=np.float32)
        for intensity, score in self.peaks.items():
            scores[gray[:height, :width] == intensity] = score
        return scores

    def _detect_without_name(self):
        now = perf_counter()
        self.context.update(observed_at=now, frame_at=now)
        self.camera['frame_at'] = now
        with patch.object(player_localizer, 'scan_verified_name', return_value=[]):
            with patch.object(self.detector, '_match_player_feature', side_effect=self._match_scores):
                return self.detector.detect_player(self.frame)

    def _diagnostic(self, reason):
        report = self.detector.last_nameplate_diagnostics
        return next(event for event in report['events'] if event['reason'] == reason)

    def test_stationary_strong_anchor_accepts_a_current_feature_with_the_name_hidden(self):
        for score in (.68, .70, .82, .84):
            with self.subTest(score=score):
                self.frame.fill(0)
                self.peaks.clear()
                self._paint_feature(score)
                found, feet, _ = self._detect_without_name()
                report = self.detector.last_nameplate_diagnostics
                self.assertTrue(found)
                self.assertTrue(report['observed'])
                self.assertEqual(feet, self.feet)
                self.assertEqual(report['selected']['source'], 'two_stage_continuity_right')
                accepted = self._diagnostic('feature_continuity_accepted')
                self.assertAlmostEqual(accepted['score'], score)
                self.assertAlmostEqual(self.detector.last_feature_score, score)
                self.assertEqual(tuple(accepted['feature_bbox']), self.detector.last_feature_bbox)
                self.assertEqual(accepted['threshold'], .68)

    def test_requires_a_strong_anchor_and_trusted_camera(self):
        self._paint_feature(.76)
        guard = self.detector._minimap_player_guard
        guard.anchor_strong = False
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        self.assertEqual(self._diagnostic('feature_continuity_untrusted')['blocker'], 'anchor_not_strong')
        guard.anchor_strong = True
        self.camera['estimated'] = False
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        self._diagnostic('feature_requires_identity_anchor')
        self.assertEqual(self._diagnostic('feature_continuity_untrusted')['blocker'], 'camera_untrusted')

    def test_requires_the_current_map_basis_and_camera_epoch(self):
        self._paint_feature(.76)
        for key, changed, blocker in (
            ('map_id', 2, 'anchor_map_mismatch'),
            ('world_basis', ('different', 1), 'anchor_basis_mismatch'),
            ('camera_epoch', 8, 'anchor_epoch_mismatch'),
        ):
            with self.subTest(key=key), patch.dict(self.context, {key: changed}):
                self._detect_without_name()
                self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
                self.assertEqual(self._diagnostic('feature_continuity_untrusted')['blocker'], blocker)

    def test_candidate_outside_the_anchored_window_is_not_a_visual_observation(self):
        self._paint_feature(.76, offset=(20, 0))
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        miss = self._diagnostic('feature_continuity_no_match')
        self.assertAlmostEqual(miss['best_score'], .76)
        self.assertIsNone(miss['best_eligible_score'])
        self.assertEqual(miss['outside_tolerance'], 1)

    def test_incorrect_feature_colour_is_not_a_visual_observation(self):
        self._paint_feature(.76, wrong_colour=True)
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        miss = self._diagnostic('feature_continuity_no_match')
        self.assertAlmostEqual(miss['best_score'], .76)
        self.assertIsNone(miss['best_eligible_score'])
        self.assertEqual(miss['color_rejected'], 1)

    def test_spatially_rejected_feature_is_reported_with_its_raw_score(self):
        self._paint_feature(.76)
        with patch.object(self.detector, '_player_vote_accepted', return_value=False):
            self._detect_without_name()

        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        miss = self._diagnostic('feature_continuity_no_match')
        self.assertAlmostEqual(miss['best_score'], .76)
        self.assertIsNone(miss['best_eligible_score'])
        self.assertEqual(miss['spatial_rejected'], 1)

    def test_similar_scores_from_two_local_players_are_ambiguous(self):
        self._paint_feature(.78, offset=(-9, 0))
        self._paint_feature(.75, offset=(9, 0))
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        ambiguous = self._diagnostic('feature_continuity_ambiguous')
        self.assertEqual(len(ambiguous['candidates']), 2)

    def test_moving_with_a_consistent_anchor_can_continue_but_motion_conflict_cannot(self):
        self._paint_feature(.70)
        self.context['horizontal_moving'] = True
        self.camera.update(stationary=(False, True), yellow_moving=(True, False))
        with patch.object(self.detector.feature_identity, 'balanced_motion_conflict', return_value=False):
            found, feet, _ = self._detect_without_name()
        self.assertTrue(found)
        self.assertEqual(feet, self.feet)
        self.assertEqual(self._diagnostic('feature_continuity_accepted')['threshold'], .68)

        with patch.object(self.detector.feature_identity, 'balanced_motion_conflict', return_value=True):
            self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        miss = self._diagnostic('feature_continuity_no_match')
        self.assertIsNone(miss['best_eligible_score'])
        self.assertEqual(miss['motion_rejected'], 1)

    def test_stricter_configured_threshold_still_applies(self):
        self._paint_feature(.70)
        self.detector.player_feature_threshold = .74
        self._detect_without_name()
        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        miss = self._diagnostic('feature_continuity_no_match')
        self.assertEqual(miss['threshold'], .74)
        self.assertAlmostEqual(miss['best_eligible_score'], .70)

    def test_body_only_evaluator_cannot_bypass_local_rejection_with_saved_name(self):
        self._paint_feature(.95, offset=(20, 0))
        candidate = {'feet': (200, 145), 'score': .95, 'bbox': (196, 117, 8, 8), 'facing': 'right'}
        report = {'confirmed': True, 'candidate': candidate, 'state': 'confirmed',
                  'reason': 'independent_feature', 'count': 3, 'origin': 'feature'}
        for trusted in (True, False):
            with (self.subTest(trusted=trusted),
                   patch.dict(self.camera, {'estimated': trusted}),
                   patch.object(self.detector.feature_identity, 'evaluate', return_value=report) as evaluator):
                self._detect_without_name()
                self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
                evaluator.assert_not_called()

    def test_trusted_local_miss_reuses_feature_work_and_skips_full_nametag_fallback(self):
        self._paint_feature(.66)
        full_name_template = self.detector.player_parts[0][2]
        with (patch.object(self, '_match_scores', wraps=self._match_scores) as feature_scores,
              patch.object(cv2, 'cvtColor', wraps=cv2.cvtColor) as convert,
              patch.object(cv2, 'matchTemplate', wraps=cv2.matchTemplate) as template_match):
            self._detect_without_name()

        self.assertFalse(self.detector.last_nameplate_diagnostics['observed'])
        self.assertAlmostEqual(self._diagnostic('feature_continuity_no_match')['best_score'], .66)
        feature_scores.assert_called_once()
        self.assertFalse(any(call.args[1] is full_name_template for call in template_match.call_args_list))
        gray_regions = [
            (call.args[0].ctypes.data, call.args[0].shape)
            for call in convert.call_args_list
            if call.args[1] == cv2.COLOR_BGR2GRAY and np.shares_memory(call.args[0], self.frame)
        ]
        self.assertTrue(gray_regions)
        self.assertEqual(len(gray_regions), len(set(gray_regions)))
