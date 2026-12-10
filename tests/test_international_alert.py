import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from vision_module.international_alert import (
    InternationalAlert,
    InternationalAlertConfig,
    InternationalAlertDetector,
    save_alert_frame,
)


def _template_fixture(phrase):
    image = np.full((52, 216, 3), 32, dtype=np.uint8)
    cv2.rectangle(image, (3, 3), (211, 48), (200, 200, 200), 2)
    cv2.putText(image, phrase, (13, 34), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
    return image


def _write_png(path, image):
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())


def _frame_with_template(art):
    frame = np.full((224, 1366, 3), 93, dtype=np.uint8)
    h, w = art.shape[:2]
    frame[87:87+h, 310:310+w] = art
    return frame


def _await_value(call, seconds=2):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = call()
        if value:
            return value
        time.sleep(.01)
    return None


class InternationalAlertDetectorTests(unittest.TestCase):
    @staticmethod
    def _observe(detector, frame, sequence, at, **extra):
        return detector.observe(frame, sequence=sequence, captured_mono=at, **extra)

    def test_multiscale_png_match_requires_consecutive_distinct_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            art = np.full((66, 182, 3), 45, dtype=np.uint8)
            cv2.putText(art, "HUMAN CHECK", (9, 41), cv2.FONT_HERSHEY_SIMPLEX, .68, (230, 245, 215), 2)
            cv2.rectangle(art, (4, 4), (175, 61), (70, 175, 225), 2)
            cv2.imencode(".png", art)[1].tofile(str(Path(directory) / "验证标题.PNG"))
            detector = InternationalAlertDetector(directory)
            normal = np.full((768, 1366, 3), 94, dtype=np.uint8)
            scaled = cv2.resize(art, None, fx=1.18, fy=1.18, interpolation=cv2.INTER_CUBIC)
            suspect = normal.copy()
            height, width = scaled.shape[:2]
            suspect[257:257 + height, 392:392 + width] = scaled
            self.assertIsNone(self._observe(detector, suspect, 1, .1))
            self.assertIsNone(self._observe(detector, suspect, 1, .2))
            self.assertIsNone(self._observe(detector, normal, 2, .2))
            self.assertIsNone(self._observe(detector, suspect, 3, .3))
            self.assertIsNone(self._observe(detector, suspect, 4, .4))
            event = self._observe(detector, suspect, 5, .5)
            self.assertIsNotNone(event)
            self.assertEqual(event.reason, "template")
            self.assertEqual(event.template, "验证标题")
            self.assertGreaterEqual(event.score, .80)

    def test_white_and_black_confirmation_reset_by_color_epoch_and_long_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = InternationalAlertDetector(directory, InternationalAlertConfig(confirm_frames=2))
            black = np.zeros((96, 136, 3), dtype=np.uint8)
            white = np.full_like(black, 255)
            self.assertIsNone(self._observe(detector, black, 1, .1, stream_epoch=1))
            self.assertIsNone(self._observe(detector, black, 1, .2, stream_epoch=2))
            self.assertIsNone(self._observe(detector, white, 2, .3, stream_epoch=2))
            self.assertIsNone(self._observe(detector, white, 3, 1.4, stream_epoch=2))
            self.assertEqual(self._observe(detector, white, 4, 1.5, stream_epoch=2).reason, "white_frame")
            self.assertIsNone(self._observe(detector, black, 5, 1.6, stream_epoch=2))
            self.assertEqual(self._observe(detector, black, 6, 1.7, stream_epoch=2).reason, "black_frame")

    def test_map_failure_only_counts_explicit_samples_and_clears_after_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = InternationalAlertDetector(directory)
            frame = np.full((96, 136, 3), 91, dtype=np.uint8)
            for seq in range(1, 6):
                self.assertIsNone(self._observe(detector, frame, seq, seq - 1, minimap_ok=None))
            for seq in range(6, 9):
                self.assertIsNone(self._observe(detector, frame, seq, seq - 1, minimap_ok=False))
            self.assertIsNone(self._observe(detector, frame, 9, 8.0, minimap_ok=True))
            for seq in range(10, 13):
                self.assertIsNone(self._observe(detector, frame, seq, seq - 1, minimap_ok=False))
            self.assertEqual(self._observe(detector, frame, 13, 12.0, minimap_ok=False).reason,
                             "minimap_missing")
            detector.reset()
            for seq in range(1, 4):
                self.assertIsNone(self._observe(detector, frame, seq, seq, map_match=False))
            self.assertEqual(self._observe(detector, frame, 4, 4.0, map_match=False).reason, "map_mismatch")

    def test_save_event_keeps_original_frame_and_supports_unicode_path(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = InternationalAlertDetector(directory, InternationalAlertConfig(confirm_frames=2))
            frame = np.full((96, 136, 3), 255, dtype=np.uint8)
            self._observe(detector, frame, 1, .1)
            event = self._observe(detector, frame, 2, .2)
            frame.fill(30)
            path = save_alert_frame(event, Path(directory) / "报警图片")
            self.assertEqual(path.suffix, ".png")
            decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded, np.full_like(decoded, 255))
            self.assertEqual(tuple(path.parent.iterdir()), (path,))


    def test_template_refresh_preserves_an_unchanged_match_and_resets_a_replaced_template(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            art = _template_fixture("HUMAN CHECK")
            path = directory / "existing.png"
            _write_png(path, art)
            frame = _frame_with_template(art)
            options = InternationalAlertConfig(confirm_frames=2)
            detector = InternationalAlertDetector(directory, options)
            self.assertIsNone(self._observe(detector, frame, 1, .1))

            replacement_art = _template_fixture("MAPLE WORLD?")
            extra_name = directory / "another.PNG"
            _write_png(extra_name, replacement_art)
            self.assertTrue(detector.refresh_templates())
            self.assertFalse(detector.refresh_templates())
            self.assertEqual(self._observe(detector, frame, 2, .2).template, "existing")

            detector.reset()
            self.assertIsNone(self._observe(detector, frame, 1, .3))
            extra_name.unlink()
            _write_png(path, replacement_art)
            self.assertTrue(detector.refresh_templates())
            replacement_frame = _frame_with_template(replacement_art)
            self.assertIsNone(self._observe(detector, replacement_frame, 2, .4))
            self.assertEqual(self._observe(detector, replacement_frame, 3, .5).template, "existing")

    def test_standby_ignores_scene_and_map_anomalies_but_still_checks_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            art = _template_fixture("MAPLE WORLD?")
            _write_png(Path(directory) / "speech.png", art)
            options = InternationalAlertConfig(confirm_frames=2, map_timeout_s=1)
            detector = InternationalAlertDetector(directory, options)
            blank = np.zeros((96, 136, 3), dtype=np.uint8)
            for sequence in range(1, 5):
                self.assertIsNone(self._observe(detector, blank, sequence, float(sequence),
                                                minimap_ok=False, watch_anomalies=False))

            frame = _frame_with_template(art)
            self.assertIsNone(self._observe(detector, frame, 5, 4.5, minimap_ok=False))
            event = self._observe(detector, frame, 6, 5.0, minimap_ok=False, watch_anomalies=False)
            self.assertEqual(event.template, "speech")
            self.assertIsNone(self._observe(detector, np.full_like(frame, 92), 7, 5.5, minimap_ok=False))

    def test_popup_clear_requires_consecutive_distinct_clear_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            art = _template_fixture("MAPLE WORLD?")
            _write_png(Path(directory) / "speech.png", art)
            frame = _frame_with_template(art)
            normal = np.full_like(frame, 92)
            detector = InternationalAlertDetector(directory, InternationalAlertConfig(confirm_frames=2),
                                                  wait_for_clear="template")
            for seq, stamp, observed in (
                    (1, .1, frame), (2, .2, normal), (2, .3, normal), (3, .4, normal),
                    (4, .5, frame), (5, .6, frame), (6, .7, normal), (7, 1.8, normal),
                    (8, 1.9, normal), (9, 2.0, frame)):
                self.assertIsNone(self._observe(detector, observed, seq, stamp, watch_anomalies=False))
            event = self._observe(detector, frame, 10, 2.1, watch_anomalies=False)
            self.assertEqual(event.template, "speech")

    def test_administrator_requires_two_probes_and_explicit_clearance_after_dismissal(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = np.full((96, 136, 3), 92, dtype=np.uint8)
            detector = InternationalAlertDetector(directory, wait_for_clear="administrator_bubble")
            for sequence, result in enumerate((True, None, None, False, None, True, None, False, None, False), 1):
                self.assertIsNone(self._observe(detector, frame, sequence, sequence * .25,
                                                watch_anomalies=False, administrator_bubble=result))
            self.assertIsNone(self._observe(detector, frame, 11, 2.75, administrator_bubble=True))
            self.assertIsNone(self._observe(detector, frame, 12, 3.00, administrator_bubble=None))
            event = self._observe(detector, frame, 13, 3.25, administrator_bubble=True)
            self.assertEqual(event.reason, "administrator_bubble")
            self.assertIsNone(event.template)


class InternationalAlertWorkerTests(unittest.TestCase):

    def test_worker_detects_an_added_png_without_restarting(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                "vision_module.international_alert._TEMPLATE_REFRESH_S", .02):
            monitor = InternationalAlert(directory, InternationalAlertConfig(confirm_frames=2))
            self.addCleanup(monitor.close)
            self.assertTrue(monitor.begin())
            art = _template_fixture("MAPLE WORLD?")
            frame = _frame_with_template(art)
            ready = threading.Event()
            self.assertTrue(monitor.submit(frame, sequence=1, captured_mono=.1,
                                           map_probe=lambda _: (ready.set(), None)))
            self.assertTrue(ready.wait(1))
            self.assertEqual(monitor.template_count, 0)
            _write_png(Path(directory) / "管理员.PNG", art)
            for sequence in range(2, 20):
                if not monitor.submit(frame, sequence=sequence, captured_mono=sequence * .1):
                    break
                time.sleep(.04)
            event = _await_value(monitor.poll)
            self.assertIsNotNone(event)
            self.assertEqual(event.template, "管理员")
            self.assertEqual(monitor.template_count, 1)

    def test_worker_runs_bubble_probe_without_running_the_map_probe_in_standby(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                "vision_module.international_alert._BUBBLE_PROBE_INTERVAL_S", .03):
            sampled = []
            map_calls = []
            def probe(frame):
                sampled.append(threading.get_ident())
                return True

            main_thread = threading.get_ident()
            monitor = InternationalAlert(directory, bubble_probe=probe)
            self.addCleanup(monitor.close)
            self.assertTrue(monitor.begin())
            frame = np.full((96, 136, 3), 92, dtype=np.uint8)
            for sequence in range(1, 12):
                if not monitor.submit(frame, sequence=sequence, captured_mono=sequence * .1,
                                      map_probe=lambda _: map_calls.append(sequence),
                                      watch_anomalies=False):
                    break
                time.sleep(.05)
            event = _await_value(monitor.poll)
            self.assertIsNotNone(event)
            self.assertEqual(event.reason, "administrator_bubble")
            self.assertEqual(len(sampled), 2)
            self.assertTrue(all(worker != main_thread for worker in sampled))
            self.assertFalse(map_calls)

    def test_reset_discards_previously_queued_evidence_and_poll_is_single_use(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = InternationalAlert(directory, InternationalAlertConfig(confirm_frames=2))
            self.addCleanup(monitor.close)
            main_thread = threading.get_ident()
            probes = []
            started, proceed = threading.Event(), threading.Event()

            def blocked_probe(_):
                started.set()
                proceed.wait(2.0)
                return None, None

            self.addCleanup(proceed.set)
            white = np.full((96, 136, 3), 255, dtype=np.uint8)
            self.assertTrue(monitor.begin())
            self.assertTrue(monitor.submit(white, sequence=1, captured_mono=.1, map_probe=blocked_probe))
            self.assertTrue(started.wait(1.0))
            self.assertTrue(monitor.submit(white, sequence=2, captured_mono=.2))
            monitor.reset()
            self.assertFalse(monitor.submit(white, sequence=3, captured_mono=.3))
            self.assertTrue(monitor.begin())

            def sample_probe(_):
                probes.append(threading.get_ident())
                return None, None

            self.assertTrue(monitor.submit(white, sequence=1, captured_mono=.3, map_probe=sample_probe))
            proceed.set()
            deadline = time.monotonic() + 2.0
            while not probes and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(probes)
            self.assertNotEqual(probes[0], main_thread)
            self.assertIsNone(monitor.poll())
            self.assertTrue(monitor.submit(white, sequence=2, captured_mono=.4, map_probe=sample_probe))
            event = None
            while event is None and time.monotonic() < deadline:
                event = monitor.poll()
                if event is None:
                    time.sleep(.01)
            self.assertIsNotNone(event)
            self.assertEqual(event.sequence, 2)
            self.assertEqual(event.reason, "white_frame")
            self.assertIsNone(monitor.poll())
            self.assertFalse(monitor.submit(white, sequence=3, captured_mono=.5))



    def test_source_switch_discards_a_completed_match_from_previous_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = InternationalAlert(directory, InternationalAlertConfig(confirm_frames=2))
            self.addCleanup(monitor.close)
            entered, release, accepted = threading.Event(), threading.Event(), threading.Event()
            self.addCleanup(release.set)
            white = np.full((96, 136, 3), 255, dtype=np.uint8)

            def delay(_):
                entered.set()
                release.wait(2)
                return None, None

            def note(_):
                accepted.set()
                return None, None

            self.assertTrue(monitor.begin())
            self.assertTrue(monitor.submit(white, sequence=1, captured_mono=.1, stream_epoch=1, map_probe=note))
            self.assertTrue(accepted.wait(1))
            accepted.clear()
            self.assertTrue(monitor.submit(white, sequence=2, captured_mono=.2, stream_epoch=1, map_probe=delay))
            self.assertTrue(entered.wait(1))
            self.assertTrue(monitor.submit(white, sequence=1, captured_mono=.3, stream_epoch=2, map_probe=note))
            release.set()
            self.assertTrue(accepted.wait(1))
            self.assertIsNone(monitor.poll())
            self.assertTrue(monitor.submit(white, sequence=2, captured_mono=.4, stream_epoch=2))
            deadline = time.monotonic() + 2
            event = None
            while event is None and time.monotonic() < deadline:
                event = monitor.poll()
                if event is None:
                    time.sleep(.01)
            self.assertIsNotNone(event)
            self.assertEqual(event.stream_epoch, 2)

