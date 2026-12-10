from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vision_module.maple_auto_identity import AutoRoleIdentity, _tight_glyph_rows


class AutoRoleIdentityTest(unittest.TestCase):
    def setUp(self):
        self.reader = AutoRoleIdentity()
        self.frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.frame[:, ::2] = 180
        self.body = (400, 340, 46, 62)

    def read_at(self, text, columns):
        confidences = [.95] * len(text)
        output = (text, .96, (22, [list(text)], [columns], ["en&num"], confidences))
        engine = SimpleNamespace(text_rec=lambda images, **kwargs: ([output] * len(images), 0.0))
        with patch.object(self.reader, "_ocr", return_value=engine):
            return self.reader._read_near_feet(self.frame, [self.body], "billyqx")

    def test_nameplate_requires_exact_text_and_centered_glyphs(self):
        self.assertIn(self.body, self.read_at("BillyQX", [2, 4, 6, 10, 13, 16, 19]))
        self.assertEqual(self.read_at("BillyQX", [0, 1, 2, 3, 4, 5, 6]), {})
        self.assertEqual(self.read_at("BillyQX2", [2, 4, 6, 8, 10, 13, 16, 19]), {})

    def test_identify_abstains_when_two_bodies_match(self):
        rival = (473, 340, 46, 62)
        proposals = [(.8, rival), (.7, self.body)]
        matches = {self.body: (.95, (400, 405, 46, 15)), rival: (.92, (473, 405, 46, 15))}
        with patch.object(self.reader, "_candidate_boxes", return_value=[rival, self.body]):
            with patch.object(self.reader, "_read_near_feet", return_value=matches):
                self.assertIsNone(self.reader.identify(self.frame, proposals, "billyqx"))
            matches.pop(rival)
            with patch.object(self.reader, "_read_near_feet", return_value=matches):
                self.assertEqual(self.reader.identify(self.frame, proposals, "billyqx").bbox, self.body)

    def test_nameplate_crop_excludes_a_bright_platform_edge(self):
        self.frame[:] = 42
        self.frame[404:406, 400:450] = 220
        self.frame[409:417, 401:449:3] = 205
        self.assertEqual(_tight_glyph_rows(self.frame, (400, 403, 50, 17)), (400, 408, 50, 10))

    def test_hud_does_not_treat_a_cropped_job_title_as_a_character_name(self):
        job = ([[70, 26], [204, 26], [204, 72], [70, 72]], "Cleric", .98)
        name = ([[68, 76], [269, 76], [269, 120], [68, 120]], "BillyQX", .98)
        with patch.object(self.reader, "read_nameplate", return_value="cleric"):
            with patch.object(self.reader, "_ocr", return_value=lambda *args, **opts: ([job], 0.)):
                self.assertIsNone(self.reader.read_hud(self.frame))
            with patch.object(self.reader, "_ocr", return_value=lambda *args, **opts: ([job, name], 0.)):
                self.assertEqual(self.reader.read_hud(self.frame), "billyqx")
