import ast
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest

import cv2
import numpy as np


class CaptureStub:
    frame = None

    def __init__(self):
        self.hud = None
        self.regions = []

    @staticmethod
    def ready(_hwnd):
        return True

    @staticmethod
    def using_frame_source():
        return True

    @classmethod
    def begin_detection_tick(cls):
        return cls.frame

    @staticmethod
    def end_detection_tick():
        pass

    def client(self, _hwnd, **region):
        self.regions.append(region)
        return self.hud


def load_status_detectors():
    source = Path(__file__).resolve().parents[1] / 'ceshi_latest.py'
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    names = {'HpMpDet', 'DetectionThread'}
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    namespace = {'cv2': cv2, 'np': np, 'Capture': CaptureStub, 'threading': threading}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def cw_hud(red_width, blue_width):
    image = np.full((17, 223, 3), 45, dtype=np.uint8)
    for first, last in ((5, 110), (114, 218)):
        image[2, first:last] = 210
        image[4:14, first:last] = 125
        image[14, first:last] = 90
        image[16, first:last] = 190
    image[4:14, [4, 110, 112, 218]] = 210
    image[4:14, 5:5 + red_width] = (10, 8, 205)
    image[4:14, 114:114 + blue_width] = (199, 174, 10)
    return image


class CwStatusHudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detectors = load_status_detectors()

    def setUp(self):
        self.detector = self.detectors['HpMpDet']()

    def test_reads_two_aligned_bars_in_one_capture(self):
        self.detector.cap.hud = cw_hud(74, 52)
        self.assertEqual(self.detector.detect(), (70, 50))
        self.assertEqual(self.detector.cap.regions, [{'ox': 500, 'oy': 744, 'w': 223, 'h': 17}])
        self.assertEqual(self.detector.detect_hp(), 70)
        self.assertEqual(self.detector.detect_mp(), 50)

    def test_empty_and_full_are_valid_when_both_bezels_are_present(self):
        for widths, expected in (((105, 0), (100, 0)), ((0, 104), (0, 100)), ((0, 0), (0, 0))):
            with self.subTest(widths=widths):
                self.detector.cap.hud = cw_hud(*widths)
                self.assertEqual(self.detector.detect(), expected)

    def test_unknown_when_the_hud_is_absent_shifted_covered_or_color_is_disconnected(self):
        original = cw_hud(105, 104)
        covered = original.copy()
        covered[:, 110:] = 0
        broken_fill = original.copy()
        broken_fill[4:14, 135:142] = 125
        for image in (None, original[:, :-1], np.zeros_like(original), np.roll(original, 2, axis=1),
                      np.roll(original, 1, axis=0), covered, broken_fill):
            self.detector.cap.hud = image
            self.assertEqual(self.detector.detect(), (-1, -1))

    def test_custom_translation_requires_paired_geometry(self):
        self.detector.cap.hud = cw_hud(0, 52)
        self.detector.hp_region['ox'] += 12
        self.assertEqual(self.detector.detect(), (-1, -1))
        self.detector.mp_region['ox'] += 12
        self.assertEqual(self.detector.detect(), (0, 50))
        self.assertEqual(self.detector.cap.regions, [{'ox': 512, 'oy': 744, 'w': 223, 'h': 17}])

    def test_detection_thread_reads_both_bars_together_and_skips_missing_capture(self):
        def run_once(frame):
            CaptureStub.frame = frame
            detector = self.detectors['DetectionThread'](
                SimpleNamespace(detect=lambda: (False, None, 0., None)),
                SimpleNamespace(detect=lambda: False), self.detector)
            self.detectors['time'] = SimpleNamespace(monotonic=lambda: 1., sleep=lambda _: detector.stop())
            detector.run()
            return detector.get_all_results()[5:7]

        self.detector.cap.hud = cw_hud(52, 26)
        self.assertEqual(run_once(np.zeros((2, 2, 3), dtype=np.uint8)), (50, 25))
        self.assertEqual(run_once(None), (-1, -1))
        self.assertEqual(len(self.detector.cap.regions), 1)


if __name__ == '__main__':
    unittest.main()
