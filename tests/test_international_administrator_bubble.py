from unittest import TestCase
from unittest.mock import Mock

import cv2
import numpy as np

from vision_module.international_administrator_bubble import AdministratorBubbleProbe


def _frame(lines=()):
    frame = np.full((768, 1366, 3), (54, 67, 76), dtype=np.uint8)
    if lines:
        cv2.rectangle(frame, (993, 214), (1170, 262), (23, 24, 24), -1)
        cv2.rectangle(frame, (995, 216), (1168, 260), (238, 242, 246), -1)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (1003, 233 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, .37,
                        (20, 20, 20), 1, cv2.LINE_AA)
    return frame


def _line(text, y, confidence=.97):
    return [[(10, y), (120, y), (120, y + 15), (10, y + 15)], text, confidence]


class AdministratorBubbleTests(TestCase):
    def test_matches_full_prompt_across_two_bubble_lines_in_visual_order(self):
        ocr = Mock(return_value=([
            _line("sights in Maple World?", 31), _line("Are you enjoying the", 10),
        ], None))
        factory = Mock(return_value=ocr)
        probe = AdministratorBubbleProbe(ocr_factory=factory)
        self.assertTrue(probe(_frame(("Are you enjoying the", "sights in Maple World?"))))
        factory.assert_called_once_with()
        ocr.assert_called_once()

    def test_nearby_npc_phrase_or_low_confidence_substring_is_not_an_alert(self):
        for rows in ([_line("Welcome to Maple World!", 10)],
                     [_line("Are you enjoying the", 10), _line("sights in Maple World?", 31, .36)]):
            with self.subTest(rows=rows):
                probe = AdministratorBubbleProbe(ocr_factory=Mock(return_value=Mock(return_value=(rows, None))))
                self.assertIs(probe(_frame(("Hello, Maple World!", "Welcome to Kerning City"))), False)

    def test_hat_only_and_hud_only_do_not_load_ocr(self):
        factory = Mock()
        probe = AdministratorBubbleProbe(ocr_factory=factory)
        frame = _frame()
        cv2.rectangle(frame, (995, 236), (1030, 250), (235, 235, 235), -1)
        cv2.putText(frame, "W", (1002, 247), cv2.FONT_HERSHEY_SIMPLEX, .3, (10, 10, 10), 1)
        frame[660:740] = _frame(("Are you enjoying the", "sights in Maple World?"))[205:285]
        self.assertIs(probe(frame), False)
        factory.assert_not_called()

    def test_optional_ocr_is_loaded_lazily_and_missing_engine_is_unknown(self):
        factory = Mock(side_effect=ImportError("optional OCR missing"))
        probe = AdministratorBubbleProbe(ocr_factory=factory)
        self.assertIs(probe(_frame()), False)
        self.assertIsNone(probe(None))
        frame = _frame(("Are you enjoying the", "sights in Maple World?"))
        self.assertIsNone(probe(frame))
        self.assertIsNone(probe(frame))
        factory.assert_called_once_with()
