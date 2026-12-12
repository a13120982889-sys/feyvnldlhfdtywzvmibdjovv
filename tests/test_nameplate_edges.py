from unittest import TestCase
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from vision_module.player_localization_standalone.src.vision.player_localization_core import scan_verified_name
from vision_module.player_localization_standalone.src.vision.player_localizer import PlayerLocalizer
from vision_module.player_localization_standalone.src.vision.player_name_identity import NameplateIdentity


class NameplateEdgeTests(TestCase):
    def setUp(self):
        # 52x13 plate and 42x12 glyph window, like the 1366x768 field report.
        self.plate = np.full((13, 52, 3), 24, np.uint8)
        for i, x in enumerate((6, 12, 18, 24, 30, 36, 42)):
            self.plate[2:10, x:x+2] = 225
            self.plate[2+i:4+i, x:x+(3 if i < 6 else 2)] = 240
        self.identity = NameplateIdentity(self.plate)
        self.assertEqual(self.identity.rect, (4, 0, 42, 12))
        self.part = ('nametag_full', self.plate, cv2.cvtColor(self.plate, cv2.COLOR_BGR2GRAY), 0, -3)
        self.frame = np.zeros((768, 1366, 3), np.uint8)

    def place(self, x):
        self.frame.fill(0)
        start, end = max(0, x), min(x + 52, 1366)
        self.frame[521:534, start:end] = self.plate[:, start-x:end-x]

    def scan(self, **kwargs):
        return scan_verified_name(self.frame, self.identity, self.part, (0, 385, 1366, 257), **kwargs)

    def test_original_origin_preserves_feet_on_both_edges(self):
        for x in (1314, 1317, 1320, -4):
            with self.subTest(x=x):
                self.place(x)
                evidence = {}
                result = self.scan(candidate_evidence=evidence)
                self.assertEqual(len(result), 1)
                fx, fy, _, complete, nx, ny = result[0]
                self.assertEqual((fx, fy, complete, nx, ny), (x+26, 518, True, x, 521))
                item = evidence[(nx, ny)]
                if x == 1314:
                    self.assertNotIn('visible_plate', item)
                else:
                    self.assertTrue(item['strong_glyph'])
                    self.assertEqual(item['visible_plate'], (max(x, 0), 521, min(1366, x+52)-max(x, 0), 13))

    def test_truncated_glyph_never_becomes_a_complete_identity(self):
        for x in (1321, 1334, -5, -19):
            self.place(x)
            self.assertIsNone(self.identity.assess_at(self.frame, x, 521, allow_partial=True))
        self.assertIsNone(self.identity.assess_at(self.frame, 0, -1))
        self.assertIsNone(self.identity.assess_at(self.frame, 0, 756))

    def test_similar_text_and_ui_exclusion(self):
        self.place(1320)
        self.assertFalse(self.scan(score_filter=lambda scores: scores.fill(-1)))
        self.frame[521:534, 1356:] = 24
        proof = self.identity.assess_at(self.frame, 1320, 521, allow_partial=True)
        self.assertFalse(proof['accepted'])
        self.assertFalse(proof['complete'])
        self.assertFalse(self.scan(allow_partial=True))

    def test_camera_scan_publishes_verified_edge_name(self):
        self.place(1320)
        with TemporaryDirectory() as folder:
            detector = PlayerLocalizer(folder, config={'player_localization_mode': 'world_camera',
                                                       'player_feature_matching_enabled': False})
            detector._adapt_player_templates = lambda _: None
            detector.player_parts = [self.part]
            detector.nameplate_identity = self.identity
            detector.nametag_color_profile = {'is_cyan_blue': True}
            detector._player_motion_context = lambda *_: {}
            detector._player_vote_accepted = lambda *_: True
            detector._player_camera_prior.confirm = lambda *args, **kwargs: None
            detector._player_camera_prior.packet = dict(roi=(1249, 385, 117, 257), screen=(1349, 514),
                                                        estimated=True, anchored=True, sigma=(5., 5.))
            found, feet, _ = detector.detect_player(self.frame)
            self.assertTrue(found)
            self.assertEqual(feet, (1346, 518))
            report = detector.last_nameplate_diagnostics
            self.assertTrue(report['observed'])
            self.assertEqual(report['selected']['source'], 'nametag_text')
            self.assertEqual(report['selected']['evidence']['visible_plate'], [1320, 521, 46, 13])
            self.assertEqual(report['counts']['plate_colour_soft_bypass'], 1)
