from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from vision_module.player_localization_standalone.src.vision import player_localizer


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
