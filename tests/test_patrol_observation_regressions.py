"""Regression coverage for minimap observations and patrol position loss."""
from collections import deque
import math
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from test_combat_handoff_simulation import Simulation, load_bot_code


class YellowDotObservationTests(unittest.TestCase):
    def setUp(self):
        capture = Mock()
        capture.ready.return_value = True
        scope = dict(Capture=capture, DEFAULT_MINIMAP_RECT=(0, 0, 200, 140),
                     cv2=cv2, np=np, threading=threading, time=time, math=math,
                     deque=deque, _DEBUG_PROBE=False)
        exec(load_bot_code({"YellowDot"}), scope)
        self.dot = scope["YellowDot"]()
        self.dot.set_minimap_rect(0, 0, 120, 100)
        self.dot.tpl = np.array([
            [12, 12, 60, 60, 12, 12],
            [12, 90, 210, 210, 90, 12],
            [60, 210, 252, 252, 210, 60],
            [60, 210, 252, 252, 210, 60],
            [12, 90, 210, 210, 90, 12],
            [12, 12, 60, 60, 12, 12],
        ], dtype=np.uint8)

    def detect(self, x=None):
        # A non-blank gradient with no dot exercises the template miss path.
        gray = np.tile(np.arange(120, dtype=np.uint8) + 30, (100, 1))
        if x is not None:
            gray[47:53, x - 3:x + 3] = self.dot.tpl
        self.dot.cap.client.return_value = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return self.dot.detect()[:3]

    def test_first_high_score_after_standing_uses_current_center(self):
        for index, x in enumerate([30] * 4 + [40] * 3):
            found, pos, confidence = self.detect(x)
            self.assertGreater(confidence, .99)
            if index >= 2:
                self.assertTrue(found)
                self.assertEqual(pos, (x, 50))

    def test_weak_nearby_match_does_not_hide_a_full_score_point_farther_away(self):
        for _ in range(3):
            self.detect(15)
        gray = np.tile(np.arange(120, dtype=np.uint8) + 30, (100, 1))
        gray[47:49, 12:18] = self.dot.tpl[:2]
        local = cv2.matchTemplate(gray, self.dot.tpl, cv2.TM_CCOEFF_NORMED)
        self.assertTrue(.40 < local.max() < .70)
        gray[47:53, 102:108] = self.dot.tpl
        self.dot.cap.client.return_value = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.assertEqual(self.dot.detect()[:2], (True, (105, 50)))
        self.dot.set_minimap_rect(left=2)
        self.assertIsNone(self.dot.locked_pos)
        self.assertIsNone(self.dot.last_detected_pos)
        self.assertFalse(self.dot.candidates_history)

    def test_miss_blank_and_missing_capture_do_not_republish_history(self):
        for _ in range(4):
            found, pos, _ = self.detect(30)
        self.assertTrue(found)
        self.assertEqual(pos, (30, 50))
        self.assertEqual(self.detect()[:2], (False, None))
        self.assertFalse(self.dot.last_blank)
        for frame in (np.zeros((100, 120, 3), dtype=np.uint8), None):
            self.dot.cap.client.return_value = frame
            self.assertEqual(self.dot.detect()[:2], (False, None))


class PatrolObservationTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(9182)
        self.bot = bot = self.sim.bot
        bot.set_wps({"layers": [{"waypoints": [(40, 100), (90, 100)]}]})
        bot.tgt = (90, 100)
        bot.smart_monster = bot.blind_attack = bot.human_idle_on = False
        bot.dot = SimpleNamespace(detect=Mock(), cap=SimpleNamespace(frame_source_age=lambda: 0.))
        bot._check_buffs = lambda: None
        bot.kc.tick_flush = lambda: None
        bot.kc._stand_gate = Mock()

    def step(self, span=0., position=None):
        self.sim.advance(span)
        self.bot.dot.detect.return_value = (position is not None, position, .95 if position else 0., None)
        return self.bot._update_impl()

    def test_one_grace_per_loss_until_a_fresh_fix(self):
        self.step(position=(40, 100))
        self.assertEqual(self.step(.05)["event"], "moving_blind_grace")
        self.assertEqual(self.sim.keys.held, {"right"})
        self.assertEqual(self.step(.81)["event"], "blind_hold")
        self.assertFalse(self.sim.keys.held)
        self.assertEqual(self.step(.21)["event"], "lost_reset")
        for delay in (.01, .67, 1.1, 2.):
            self.assertEqual(self.step(delay)["event"], "blind_hold")
            self.assertFalse(self.sim.keys.held)
        self.step(.05, (45, 100))
        self.assertIsNone(self.bot.lost_t)
        self.assertEqual(self.step(.05)["event"], "moving_blind_grace")
        self.assertEqual(self.sim.keys.held, {"right"})

    def test_capture_freeze_cancels_a_queued_attack_and_invalidates_last_position(self):
        self.step(position=(40, 100))
        self.bot.dot.cap.frame_source_age = lambda: 9.
        self.sim.keys.commit_taps("a", (.2,))
        self.assertTrue(self.sim.keys.pending_burst)
        result = self.step(.1, (45, 100))
        self.assertEqual(result["event"], "vision_stale")
        self.assertFalse(self.sim.keys.pending_burst)
        self.assertFalse(result["found"])
        self.assertIsNone(result["position"])
        self.assertIsNone(self.bot.last)

    def test_stand_never_walks_on_last_position(self):
        self.bot.stand_mode = True
        self.bot.last = (40, 100)
        self.sim.keys.hold("right")
        for span in (0., .4, .7, .2):
            self.assertNotEqual(self.step(span)["event"], "moving_blind_grace")
            self.assertFalse(self.sim.keys.held)

    def test_arrival_and_stand_use_same_up_down_limits(self):
        bot = self.bot
        bot.stand_mode = True
        bot._stand_hold = Mock(return_value={"event": "stand_hold"})
        bot._state_jump_down = Mock(return_value={"event": "jump_down"})
        for dy, accepted in ((-3, True), (-2, True), (0, True), (1, True), (2, False), (-4, False)):
            with self.subTest(dy=dy):
                point = (90, 100 + dy)
                bot._stand_hold.reset_mock()
                self.assertEqual(bot._arrive_box_ok(*point, bot.tgt), accepted)
                bot._cruise(True, point)
                self.assertEqual(bot._stand_in_point, accepted)
                self.assertEqual(bot._stand_hold.called, accepted)

    def test_stale_background_result_does_not_refresh_position(self):
        bot = self.bot
        detector = SimpleNamespace(is_alive=lambda: True, get_all_results=Mock())
        bot._detection_thread = detector
        for age, expected in ((.26, False), (-.01, False), (.10, True)):
            with self.subTest(age=age):
                detector.get_all_results.return_value = (
                    True, (45, 100), .95, None, False, -1, -1, self.sim.clock.now - age)
                result = self.step(.0)
                detector.get_all_results.assert_called_with(with_dot_time=True)
                self.assertEqual(result["found"], expected)
                self.assertEqual(result["position"], (45, 100) if expected else None)
                self.assertEqual(result["confidence"], .95 if expected else 0.)
                self.assertEqual(bot.last, (45, 100) if expected else None)
                self.assertEqual(bot._dot_confidence, .95 if expected else 0.)
        self.assertFalse(self.step(.17)["found"])
        self.assertIsNotNone(bot.lost_t)
        bot.dot.detect.assert_not_called()

    def test_reconnected_capture_rejects_fresh_position_and_health_from_previous_epoch(self):
        source = SimpleNamespace(sample_issue=Mock(return_value=""))
        capture = SimpleNamespace(_frame_source=source)
        scope = dict(Capture=capture, threading=threading, time=self.sim.clock)
        exec(load_bot_code({"DetectionThread"}), scope)
        worker = scope["DetectionThread"](None, None, None)
        worker._dot_sample_at = self.sim.clock.now
        worker._result_source = source
        worker._result_sample = SimpleNamespace(epoch=2)
        worker._result.update(dot=(True, (10, 15), .91, None), hp=18, mp=12)
        self.assertTrue(worker.get_all_results()[0])
        source.sample_issue.return_value = "awaiting"
        self.assertEqual(worker.get_all_results(), (False, None, 0., None, False, -1, -1))
        source.sample_issue.return_value = ""
        capture._frame_source = object()
        self.assertFalse(worker.get_all_results(with_dot_time=True)[0])

    def test_detection_keeps_capture_time_even_on_repeat_frame(self):
        frame = object()
        captured = self.sim.clock.now - .32
        sample = SimpleNamespace(frame=frame, captured_mono=captured, epoch=2, sequence=17)
        capture = SimpleNamespace(begin_detection_tick=lambda: frame, _tick_sample=sample,
                                  end_detection_tick=Mock())
        scope = dict(Capture=capture, threading=threading, time=SimpleNamespace(
            monotonic=self.sim.clock.monotonic, sleep=lambda _: self.sim.advance(.1)))
        exec(load_bot_code({"DetectionThread"}), scope)
        self.bot.dot.detect.return_value = (True, (40, 100), .97, None)
        detector = scope["DetectionThread"](self.bot.dot, SimpleNamespace(detect=lambda: False),
                                             SimpleNamespace(detect=lambda: (-1, -1)))
        # Run two iterations synchronously, without starting a worker or touching capture hardware.
        detector._stop_event = Mock()
        detector._stop_event.is_set.side_effect = (False, False, True)
        detector.run()
        self.assertEqual(detector._error_count, 0)
        self.assertEqual(capture.end_detection_tick.call_count, 2)
        self.bot.dot.detect.assert_called_once_with()
        self.assertEqual(detector.get_all_results(with_dot_time=True)[-1], captured)
        self.assertEqual(len(detector.get_all_results()), 7)
        self.assertEqual(detector.get_all_results()[:3], (False, None, 0.))
