from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from vision_module.international_alert_map import InternationalMapProbe


_ASSETS = Path(__file__).resolve().parents[1] / "vision_module" / "vision_assets"
_EXPECTED = _ASSETS / "maple_010004134_minimap.png"
_ALTERNATE = _ASSETS / "maple_010004135_minimap.png"


def _frame(artwork=None):
    frame = np.full((768, 1366, 3), 47, dtype=np.uint8)
    if artwork:
        image = cv2.imdecode(np.frombuffer(artwork.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        frame[76:76 + height, 10:10 + width] = image
    return frame


class InternationalMapProbeTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        clock = patch("vision_module.international_alert_map.monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def _sample(self, probe, frame):
        self.now += 1.1
        return probe(frame)

    def test_alternate_can_only_mean_mismatch_after_expected_artwork_was_seen(self):
        probe = InternationalMapProbe(_EXPECTED, (_ALTERNATE,))
        alternate = _frame(_ALTERNATE)
        self.assertEqual(self._sample(probe, alternate), (True, None))
        self.assertEqual(self._sample(probe, _frame(_EXPECTED)), (True, True))
        self.assertEqual(self._sample(probe, alternate), (True, False))
        self.assertEqual(probe(alternate), (None, None))
        probe.reset()
        self.assertEqual(probe(alternate), (True, None))

    def test_wrong_format_and_missing_artwork_do_not_report_failure_from_cold_start(self):
        probe = InternationalMapProbe(_EXPECTED.with_name("missing.png"))
        self.assertEqual(probe(np.zeros((4, 4, 3), dtype=np.uint8)), (None, None))
        self.assertEqual(probe(_frame()), (None, None))
        for _ in range(4):
            self.assertEqual(self._sample(probe, _frame()), (None, None))

    def test_only_the_first_three_alternate_paths_are_sampled(self):
        alternates = tuple(_EXPECTED.with_name(f"candidate-{i}.png") for i in range(20))
        probe = InternationalMapProbe(_EXPECTED, alternates)
        with patch("vision_module.international_alert_map.register_cw_minimap", return_value=None) as register:
            probe(_frame())
        self.assertEqual([call.args[1] for call in register.call_args_list], [_EXPECTED, *alternates[:3]])

    def test_minimap_loss_requires_a_baseline_and_profile_changes_clear_it(self):
        probe = InternationalMapProbe(_EXPECTED)
        self.assertEqual(probe(_frame()), (None, None))
        self.assertEqual(self._sample(probe, _frame(_EXPECTED)), (True, True))
        self.assertEqual(self._sample(probe, _frame()), (False, None))
        probe.configure(_ALTERNATE)
        self.assertEqual(probe(_frame()), (None, None))

    def test_generic_marker_requires_a_recognized_header_and_two_samples_for_baseline(self):
        probe = InternationalMapProbe()
        frame = _frame()
        marker = ((80., 122.), (237, 212))
        with patch("vision_module.international_alert_map.observe_yellow_dot", return_value=marker):
            self.assertEqual(probe(frame), (None, None))
            header_color = cv2.cvtColor(np.array([[[95, 78, 180]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            frame[31:65, 15:155] = header_color
            self.assertEqual(self._sample(probe, frame), (True, None))
        self.assertEqual(self._sample(probe, _frame()), (None, None))
        with patch("vision_module.international_alert_map.observe_yellow_dot", return_value=marker):
            self.assertEqual(self._sample(probe, frame), (True, None))
            self.assertEqual(self._sample(probe, frame), (True, None))
        self.assertEqual(self._sample(probe, _frame()), (False, None))
