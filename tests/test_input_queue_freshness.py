from dataclasses import dataclass
import queue
import threading
from types import SimpleNamespace
import unittest

from test_combat_handoff_simulation import CONTROLLER_CODE, VirtualClock


class InputQueueFreshnessTest(unittest.TestCase):
    SEQUENCE = ("space", "ctrl", 133, 70, (12, 23, 33), (514, 628))

    def setUp(self):
        self.clock = VirtualClock(100.0)
        self.events = []
        backend = SimpleNamespace(
            mode="esp32",
            backend_name="esp32",
            esp32_jump_available=lambda: True,
            jump_attack=lambda *args: self.record("jump_attack", args),
            cancel_jump_attack=lambda: self.record("cancel"),
            key_down=lambda key: self.record("down", key),
            key_up=lambda key: self.record("up", key),
            tap=lambda key: self.record("tap", key),
        )
        scope = {
            "__name__": __name__,
            "dataclass": dataclass,
            "queue": queue,
            "threading": threading,
            "time": self.clock,
            "MOVEMENT_KEYS": frozenset(("left", "right", "up", "down")),
            "Human": SimpleNamespace(tap_hold=lambda: 0.1),
            "InputManager": lambda mode: backend,
            "StandGate": lambda bot: SimpleNamespace(request=lambda *args, **kwargs: True),
        }
        exec(CONTROLLER_CODE, scope)
        controller = scope["KeyCtrl"]
        start_writer = controller._start_writer
        controller._start_writer = lambda self: None
        self.keys = controller()
        self.start_writer = start_writer.__get__(self.keys)

    def record(self, *event):
        self.events.append(event)
        return True

    def take_buffer(self):
        pending = []
        while not self.keys._cmd_queue.empty():
            pending.append(self.keys._cmd_queue.get_nowait())
        return pending

    def take_board_jump(self, sequence=SEQUENCE):
        self.assertTrue(self.keys.queue_board_jump_attack(*sequence))
        return self.keys._cmd_queue.get_nowait()

    def test_jump_at_queue_age_limit_is_discarded(self):
        command = self.take_board_jump()
        self.assertTrue(self.keys.board_jump_active())
        self.clock.now += 0.25
        self.assertFalse(self.keys.board_jump_active())
        self.keys._dispatch_line(command)
        self.assertEqual(self.events, [])

    def test_expired_buffered_jump_does_not_cancel_its_replacement(self):
        old = self.take_board_jump()
        self.clock.now += 60
        replacement = ("space", "shift", *self.SEQUENCE[2:])
        new = self.take_board_jump(replacement)

        self.keys._dispatch_line(old)
        self.assertEqual(self.events, [])
        self.assertTrue(self.keys.board_jump_active())
        self.clock.now += 0.03
        self.keys._dispatch_line(new)
        self.assertEqual(self.events, [("jump_attack", replacement)])

    def test_fresh_jump_preserves_committed_duration_and_cancels_on_stop(self):
        command = self.take_board_jump()
        self.clock.now += 0.249
        self.keys._dispatch_line(command)
        self.keys._dispatch_line(command)
        self.assertEqual(self.events, [("jump_attack", self.SEQUENCE)])
        self.clock.now += 0.6
        self.assertTrue(self.keys.board_jump_active())
        self.assertFalse(self.keys.queue_board_jump_attack(*self.SEQUENCE))
        self.keys.release_all()
        self.assertEqual(self.events, [("jump_attack", self.SEQUENCE), ("cancel",)])
        self.assertFalse(self.keys.board_jump_active())

    def test_release_discards_old_direction_commands_but_keeps_ups(self):
        self.keys.hold("left")
        self.keys.tap("right", human=False)
        self.keys.tap("up")
        self.keys.delay_tap("down", 0)
        self.keys.tick_flush()
        buffered = self.take_buffer()
        self.assertEqual(len(buffered), 4)

        self.keys.release_all()
        self.keys._dispatch(buffered + self.take_buffer())
        self.assertCountEqual(self.events, [("up", "left"), ("up", "up")])
        self.assertIsNone(self.keys.last_direction_press()[0])

        self.keys.hold("right")
        self.keys._dispatch(self.take_buffer())
        self.assertEqual(self.events[-1], ("down", "right"))
        self.assertEqual(self.keys.last_direction_press(), ("right", self.clock.now))

    def test_release_preserves_a_key_up_already_in_the_writer_buffer(self):
        self.keys.tap("up")
        self.keys._dispatch(self.take_buffer())
        self.clock.now += 0.2
        self.keys.tick_flush()
        buffered = self.take_buffer()
        self.keys.release_all()
        self.keys._dispatch(buffered + self.take_buffer())
        self.assertEqual(self.events, [("down", "up"), ("up", "up")])

    def test_release_discards_buffered_hold_when_switching_direction(self):
        self.keys.hold("left")
        buffered = self.take_buffer()
        self.keys.release("left")
        self.keys.hold("right")
        self.keys._dispatch(buffered + self.take_buffer())
        self.assertEqual(self.events, [("up", "left"), ("down", "right")])
        self.assertEqual(self.keys.last_direction_press(), ("right", self.clock.now))

    def test_release_and_rehold_only_dispatches_the_new_press(self):
        self.keys.hold("left")
        buffered = self.take_buffer()
        self.keys.release("left")
        self.keys.hold("left")
        self.keys._dispatch(buffered)
        self.assertEqual(self.events, [])
        self.assertEqual(self.keys.last_direction_press(), (None, 0.0))
        self.keys._dispatch(self.take_buffer())
        self.assertEqual(self.events, [("up", "left"), ("down", "left")])

    def test_dispatched_hold_still_releases(self):
        self.keys.hold("left")
        self.keys._dispatch(self.take_buffer())
        self.keys.release("left")
        self.keys._dispatch(self.take_buffer())
        self.assertEqual(self.events, [("down", "left"), ("up", "left")])

    def test_release_does_not_invalidate_timed_movement(self):
        self.keys.hold("left")
        self.keys.delay_tap("left", 0)
        self.keys.tick_flush()
        buffered = self.take_buffer()
        self.keys.release("left")
        self.keys._dispatch(buffered + self.take_buffer())
        self.assertEqual(self.events, [("tap", "left"), ("up", "left")])

        self.keys.tap("left")
        self.keys._dispatch(self.take_buffer())
        self.clock.now += 0.2
        self.keys.tick_flush()
        self.keys._dispatch(self.take_buffer())
        self.assertEqual(self.events[-2:], [("down", "left"), ("up", "left")])

    def test_release_all_keeps_non_movement_taps_and_committed_attacks(self):
        self.keys.tap("ctrl", human=False)
        self.keys.commit_taps("shift", (0.2,))
        self.keys.release_all()
        self.keys._dispatch(self.take_buffer())
        self.clock.now += 0.25
        self.keys.tick_flush()
        self.keys._dispatch(self.take_buffer())
        self.clock.now += 0.2
        self.keys.tick_flush()
        self.keys._dispatch(self.take_buffer())
        self.assertEqual(self.events, [("tap", "ctrl"), ("down", "shift"), ("up", "shift")])

    def test_exit_flushes_private_and_shared_key_ups_without_presses(self):
        keys = self.keys
        writer_buffered = threading.Event()

        class PausedAfterFirstRead(queue.Queue):
            def get_nowait(self):
                if threading.current_thread() is keys._writer_thread and not writer_buffered.is_set():
                    writer_buffered.set()
                    if not keys._writer_stop.wait(2):
                        raise queue.Empty
                return super().get_nowait()

        keys.tap("up")
        keys._dispatch(self.take_buffer())
        self.clock.now += 0.2
        keys.tick_flush()
        waiting_key_up = self.take_buffer()[0]
        keys._cmd_queue = PausedAfterFirstRead()
        keys._cmd_queue.put(waiting_key_up)
        self.start_writer()
        self.addCleanup(keys.stop_writer)
        self.assertTrue(writer_buffered.wait(2))

        keys.hold("right")
        keys.tap("ctrl", human=False)
        keys.release_all()
        self.assertTrue(keys.queue_board_jump_attack(*self.SEQUENCE))
        keys.stop_writer()

        self.assertIsNone(keys._writer_thread)
        self.assertTrue(keys._cmd_queue.empty())
        self.assertEqual(self.events, [("down", "up"), ("up", "up"), ("up", "right")])
        self.start_writer()
        self.assertIsNone(keys._writer_thread)

    def test_exit_without_writer_flushes_releases_only(self):
        self.keys.hold("left")
        self.keys.tap("ctrl", human=False)
        self.assertTrue(self.keys.queue_board_jump_attack(*self.SEQUENCE))
        self.keys.release("left")
        self.keys.stop_writer()
        self.assertTrue(self.keys._cmd_queue.empty())
        self.assertEqual(self.events, [("up", "left")])


if __name__ == "__main__":
    unittest.main()
