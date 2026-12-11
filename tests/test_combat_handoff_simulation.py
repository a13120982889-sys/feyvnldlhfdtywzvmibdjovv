from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import random
import re
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vision_module.cw_minimap import MAX_MINIMAP_WIDTH
from vision_module.roi_manager import attack_box_bounds
from vision_module.standalone_role import LOST_STATIONARY_S_MAX_AGE, STATIONARY_WORLD_ESTIMATE_MAX_AGE


SOURCE = Path(__file__).resolve().parents[1] / "ceshi_latest.py"
TRIALS = 240
MIN_PASS_RATE = 0.98
HORIZONTAL = {"left", "right"}
BOARD_TRIALS = 100
BOARD_ENVIRONMENTS = (
    ("fast desktop", (0.016, 0.025), (0.001, 0.010)),
    ("variable frame delivery", (0.025, 0.070), (0.012, 0.045)),
    ("slow host and serial queue", (0.045, 0.095), (0.040, 0.075)),
)


def load_bot_code(names):
    source = ast.parse(SOURCE.read_text(encoding="utf-8-sig"), filename=str(SOURCE))
    body = [node for node in source.body if getattr(node, "name", None) in names
            or (isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and (target.id.startswith("STAND_") or target.id in names)
                for target in node.targets))]
    return compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec", dont_inherit=True)


BOT_CODE = load_bot_code({
    "_DirectionWatch", "AutoBot", "resolve_jump_attack_delay", "board_jump_duration_ms",
    "FAST_MOVE_COOLDOWN_DEFAULTS", "_parse_fast_move_cooldown", "resolve_fast_move_cooldowns",
})
CONTROLLER_CODE = load_bot_code({"BoardJumpAttack", "KeyCtrl", "board_jump_duration_ms"})


class VirtualClock:
    def __init__(self, start):
        self.now = start

    def monotonic(self):
        return self.now

    time = monotonic


@dataclass(frozen=True)
class BoardCommand:
    arrived_at: float
    jump: str
    attack: str
    hold_ms: int
    extra_ms: int
    delays_ms: tuple[int, ...]
    gaps_ms: tuple[int, ...]

    def scheduled_reports(self):
        now = self.arrived_at
        hold = self.hold_ms / 1000
        for index, delay in enumerate(self.delays_ms):
            reports = [(now, self.jump, True), (now + hold, self.jump, False)]
            attack_at = now + delay / 1000
            now = attack_at + hold
            reports.extend(((attack_at, self.attack, True), (now, self.attack, False)))
            if self.extra_ms:
                attack_at = now + self.extra_ms / 1000
                now = attack_at + hold
                reports.extend(((attack_at, self.attack, True), (now, self.attack, False)))
            yield from sorted(reports, key=lambda report: report[0])
            if index < len(self.gaps_ms):
                now += self.gaps_ms[index] / 1000


class KeyRecorder:
    def __init__(self, clock):
        self.clock = clock
        self.held = set()
        self.ack = (None, 0.0)
        self.turn_ack = None
        self.auto_ack = True
        self.direction_presses = []
        self.attacks = []
        self.pending_burst = []
        self.pending_jump = []
        self.board_mode = False
        self.board_transport_sec = 0.0
        self.board_commands = []
        self.board_events = []
        self.board_pending = []
        self.board_held = set()

    def get_pressed(self):
        return list(self.held)

    def movement_active(self):
        return bool({"left", "right", "up", "down"} & self.held)

    def last_direction_press(self):
        return self.ack

    def last_turn_ack(self):
        return self.turn_ack

    def hold(self, key, *, turn_request_id=None):
        if key not in self.held:
            self.held.add(key)
            if key in HORIZONTAL:
                self.direction_presses.append(key)
                if self.auto_ack:
                    self.ack = (key, self.clock.now)
                    if turn_request_id is not None:
                        self.turn_ack = (turn_request_id, *self.ack)

    def release(self, key):
        self.held.discard(key)

    def release_all(self):
        self.held.clear()
        self.clear_jump_attack()

    def tap(self, key):
        if key in HORIZONTAL:
            self.direction_presses.append(key)
        else:
            self.attacks.append(self.ack[0])

    def commit_taps(self, key, delays):
        self.pending_burst.extend(self.clock.now + delay for delay in delays)

    def queue_jump_attack(self, steps):
        self.pending_jump.extend(self.clock.now + delay for delay, _, _ in steps)
        self.attacks.append(self.ack[0])
        return True

    def board_jump_selected(self):
        return self.board_mode

    def board_jump_active(self):
        return bool(self.board_pending)

    def queue_board_jump_attack(self, jump, attack, hold_ms, extra_ms, delays_ms, gaps_ms):
        command = BoardCommand(self.clock.now + self.board_transport_sec, jump, attack,
                               hold_ms, extra_ms, tuple(delays_ms), tuple(gaps_ms))
        self.board_commands.append(command)
        self.board_pending.extend(command.scheduled_reports())
        self.attacks.append(self.ack[0])
        return True

    def clear_burst(self):
        self.pending_burst.clear()

    def clear_jump_attack(self):
        self.pending_jump.clear()
        self.board_pending.clear()
        for key in self.board_held:
            self.board_events.append((self.clock.now, key, False))
        self.board_held.clear()

    def clear_delayed(self):
        self.clear_burst()
        self.clear_jump_attack()

    def elapse(self):
        self.pending_burst = [due for due in self.pending_burst if due > self.clock.now]
        self.pending_jump = [due for due in self.pending_jump if due > self.clock.now]
        for report in self.board_pending:
            if report[0] <= self.clock.now:
                self.board_events.append(report)
                if report[2]:
                    self.board_held.add(report[1])
                else:
                    self.board_held.discard(report[1])
        self.board_pending = [report for report in self.board_pending if report[0] > self.clock.now]


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def other(side):
    return "left" if side == "right" else "right"


class Simulation:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.clock = VirtualClock(self.rng.uniform(120.0, 600.0))
        self.keys = KeyRecorder(self.clock)
        self.side = self.rng.choice(("left", "right"))
        self.sign = 1 if self.side == "right" else -1
        self.pattern = self.rng.choice(("normal", "jump"))
        self.span = self.rng.uniform(0.025, 0.085)
        self.x = self.rng.randint(140, 250)
        self.player_x = self.rng.randint(90, 450)
        self.player_y = self.rng.randint(80, 140)
        self.mob_width = self.rng.choice((18, 21, 26, 31, 38))
        self.mob_offset = self.rng.randint(32, 57)
        scope = {
            "__name__": __name__, "dataclass": dataclass, "deque": deque, "math": math,
            "KeyCtrl": lambda: self.keys, "time": self.clock,
            "attack_box_bounds": attack_box_bounds,
            "random": random.Random(seed ^ 0x4FA138),
            "Human": SimpleNamespace(reaction=lambda: 0.15, tap_hold=lambda: 0.15,
                                     switch_gap=lambda: 0.04, jitter=lambda value, *_: value),
            "JUMP_ATTACK_DEFAULT_DELAY": (0.18, 0.18),
            "MOVEMENT_KEYS": {"left", "right", "up", "down"},
            "STATIONARY_WORLD_ESTIMATE_MAX_AGE": STATIONARY_WORLD_ESTIMATE_MAX_AGE,
            "LOST_STATIONARY_S_MAX_AGE": LOST_STATIONARY_S_MAX_AGE,
            "MAX_MINIMAP_WIDTH": MAX_MINIMAP_WIDTH,
        }
        exec(BOT_CODE, scope)
        self.bot = scope["AutoBot"](None, None, None)
        self.bot.log = lambda message: None
        self.bot.st = self.bot.CRUISE
        self.bot.sub_st = self.bot.NAV_HORIZ
        self.bot.run = True
        self.bot._model_wanted = lambda: True
        self.bot.SMART_FAKE_ON = False
        self.bot.fast_move = False
        self.bot.attack_pattern = self.pattern
        self.bot.jump_attack_delay = (0.12, 0.21)
        self.bot.tgt = (self.x + 76 * self.sign, 100)
        self.bot.wps = [self.bot.tgt, (self.x - 39 * self.sign, 100)]
        self.bot._nav_t0 = self.clock.now

    def advance(self, span):
        self.clock.now += span
        self.keys.elapse()

    def mob_boxes(self, offset):
        offsets = offset if isinstance(offset, (list, tuple)) else (offset,) if offset is not None else ()
        return [(0.98, self.player_x + location - self.mob_width // 2,
                 self.player_y + 6, self.mob_width, 44) for location in offsets]

    def observe(self, face, offset, *, span=0.0, captured_at=None, timing=None, frame_data=None,
                player_visible=True, predicted_player=False, predicted_mob=False, update_bot=False):
        self.advance(span)
        now = self.clock.now
        player = SimpleNamespace(
            bbox=(self.player_x - 13, self.player_y, 26, 56), face=face,
            face_score=0.94, face_margin=0.22, locked=True, score=0.95, predicted=predicted_player,
        ) if player_visible else None
        mobs = self.mob_boxes(offset)
        if predicted_mob:
            mobs = [(*box, "pred") for box in mobs]
        vision = {"player": player, "monsters": mobs, "frame_ts": now,
                  "capture_ts": now if captured_at is None else captured_at}
        if timing is not None:
            vision["timing"] = timing
        if frame_data is not None:
            vision.update(frame_data)
        self.bot.set_vision(vision)
        if update_bot:
            return self.bot.update()
        return self.bot._smart_attack_tick()

    def use_board(self, environment, low=0.12, high=0.21):
        _, frame_intervals, serial_delays = environment
        self.pattern = "jump"
        self.span = self.rng.uniform(*frame_intervals)
        self.keys.board_mode = True
        self.keys.board_transport_sec = self.rng.uniform(*serial_delays)
        self.bot.set_attack_pattern("jump", low, high)

    def await_attack(self, side):
        count = len(self.keys.attacks)
        offset = self.mob_offset if side == "right" else -self.mob_offset
        for _ in range(120):
            self.observe(side, offset, span=self.span)
            if len(self.keys.attacks) > count:
                require(self.keys.attacks[-1] == side, f"attack issued while facing {self.keys.attacks[-1]}")
                return
        raise AssertionError(f"no attack after fresh confirmation of {side}")

    def navigate(self, x, *, span=0.0, fresh=True):
        self.advance(span)
        if fresh:
            self.bot._dot_sample_at = self.clock.now
        self.bot.last = (x, 100)
        return self.bot._state_nav_horiz(x, 100, self.bot.tgt)


def fresh_ack_and_frame(sim):
    side = sim.side
    offset = sim.sign * sim.mob_offset
    sim.keys.auto_ack = False
    sim.keys.ack = (side, sim.clock.now - sim.rng.uniform(0.03, 0.23))
    if sim.rng.choice((False, True)):
        sim.bot.hp_attack_on = True
        sim.bot.hp_attack_times = 2
        sim.bot.notify_hp_drop()
    sim.observe(None, offset)
    require(side in sim.keys.held, "direction request did not reach the fake input")
    sim.observe(None, offset, span=0.24)
    require(not sim.keys.attacks, "old direction acknowledgement authorized an attack")
    sent_at = sim.clock.now
    sim.keys.ack = (side, sent_at)
    sim.observe(None, offset, span=0.23,
                captured_at=sent_at - sim.rng.uniform(0.01, 0.16))
    require(not sim.keys.attacks, "republishing a frame captured before acknowledgement authorized an attack")
    if sim.rng.choice((False, True)):
        sim.observe(other(side), offset, span=sim.span)
        require(not sim.keys.attacks, "a reliable opposite pose authorized an attack")
    sim.keys.auto_ack = True
    sim.await_attack(side)


def crossing_cancels_queued_attacks(sim):
    sim.pattern = sim.bot.attack_pattern = "normal"
    side = sim.side
    sim.await_attack(side)
    queued = sim.keys.pending_jump if sim.pattern == "jump" else sim.keys.pending_burst
    require(queued, "initial attack had no pending inputs to cancel")
    count = len(sim.keys.attacks)
    sim.observe(side, -sim.sign * sim.mob_offset, span=sim.rng.uniform(0.018, 0.055))
    require(not sim.keys.pending_burst and not sim.keys.pending_jump, "old input queue survived a crossing")
    require(len(sim.keys.attacks) == count, "crossing authorized an immediate attack on the old facing")
    sim.await_attack(other(side))


def board_ranges_and_press_order(sim, environment):
    low, high, count = sim.rng.choice(((0.0, 0.0, 1), (0.01, 0.03, 2), (0.31, 0.12, 3),
                                      (0.15, 0.15, 4), (4.8, 5.0, 1), (-1.0, 7.0, 1)))
    sim.use_board(environment, low, high)
    sim.bot.SMART_ATTACK_TIMES = count
    sim.await_attack(sim.side)
    require(len(sim.keys.board_commands) == 1, "a round submitted more than one board command")
    require(not sim.keys.pending_jump and not sim.keys.pending_burst, "board round scheduled host key taps")
    command = sim.keys.board_commands[0]
    require(command.extra_ms == 0, "jump attack requested an extra press")
    require(len(command.delays_ms) == count and len(command.gaps_ms) == count - 1, "wrong cycle count")
    low, high = sorted((max(0, low), min(5, high)))
    require(all(round(low * 1000) <= delay <= round(high * 1000) for delay in command.delays_ms), "delay outside configured range")

    final_report_at = max(report[0] for report in sim.keys.board_pending)
    require(sim.bot._smart_burst_until >= final_report_at, "host hold expired before the board finished")
    for _ in range(12):
        sim.advance(sim.span * sim.rng.uniform(0.0, 4.0))
    sim.advance(max(0.0, final_report_at - sim.clock.now) + 0.002)
    jump_events = [at for at, key, down in sim.keys.board_events if down and key == command.jump]
    attack_events = [at for at, key, down in sim.keys.board_events if down and key == command.attack]
    require(len(jump_events) == count and len(attack_events) == count, "wrong number of key presses")
    for index, delay in enumerate(command.delays_ms):
        actual = attack_events[index] - jump_events[index]
        require(math.isclose(actual, delay / 1000, abs_tol=1e-9), "board delay changed with host polling")
    require(not sim.keys.board_held, "board left a key held after the round")


def board_waits_for_fresh_direction(sim, environment):
    sim.use_board(environment)
    fresh_ack_and_frame(sim)
    require(len(sim.keys.board_commands) == 1, "confirmed facing did not issue exactly one board command")


def board_switches_only_after_current_round(sim, environment):
    sim.use_board(environment)
    side = sim.side
    sim.await_attack(side)
    sim.keys.direction_presses.clear()
    finish = max(report[0] for report in sim.keys.board_pending)
    offset = sim.sign * sim.mob_offset
    sim.bot.set_attack_pattern("jump", 0.27, 0.27)
    for detected in (-offset, [offset, -offset], None, -offset):
        advance = min(sim.span, (finish - sim.clock.now) / 2)
        require(sim.observe(side, detected, span=advance) is not None, "ongoing round returned to navigation")
        require(len(sim.keys.board_commands) == 1, "crossing started another round before completion")
        require(not sim.keys.direction_presses, "crossing issued a direction change before completion")
        require(sim.keys.board_pending, "crossing canceled the active board round")
    sim.observe(side, -offset, span=max(0.0, finish - sim.clock.now - 0.002))
    require(len(sim.keys.board_commands) == 1 and not sim.keys.direction_presses,
            "the last milliseconds of an active jump allowed a turn or second command")
    sim.advance(max(0.0, finish - sim.clock.now) + 0.002)
    require(not sim.keys.board_held, "board completed the round with keys held")
    sim.await_attack(other(side))
    require(len(sim.keys.board_commands) == 2, "next round did not send exactly one command")
    require(sim.keys.board_commands[-1].delays_ms == (270,) * sim.bot.SMART_ATTACK_TIMES,
            "newly configured delay did not take effect next round")


def board_waits_when_target_leaves(sim, environment):
    sim.use_board(environment)
    sim.await_attack(sim.side)
    finish = max(report[0] for report in sim.keys.board_pending)
    sim.observe(sim.side, None, span=min(sim.span, (finish - sim.clock.now) / 2))
    require(sim.keys.board_pending and len(sim.keys.board_commands) == 1, "lost target canceled the active round")
    for _ in range(120):
        sim.observe(sim.side, None, span=sim.span)
        if not sim.bot._smart_active:
            break
    require(not sim.bot._smart_active, "combat did not return to patrol after the target left")
    require(len(sim.keys.board_commands) == 1 and not sim.keys.board_held, "missing target sent another round")


def board_stop_aborts_pending_attack(sim, environment):
    sim.use_board(environment, 0.4, 0.4)
    sim.await_attack(sim.side)
    command = sim.keys.board_commands[0]
    sim.advance(command.arrived_at - sim.clock.now + 0.03)
    require(command.jump in sim.keys.board_held, "simulation did not start the jump before stop")
    sim.bot.stop()
    require(not sim.bot.run and not sim.keys.board_pending and not sim.keys.board_held, "stop did not cancel or release board actions")
    sim.advance(6.0)
    require(not any(key == command.attack and down for _, key, down in sim.keys.board_events), "stopped combo leaked a deferred attack")


def centered_jitter_keeps_facing(sim):
    side = sim.side
    sim.await_attack(side)
    initial_attacks = len(sim.keys.attacks)
    sim.keys.direction_presses.clear()
    magnitude = sim.rng.randint(1, 7)
    for i in range(90):
        # An odd monster width puts its measured center half a pixel off the chosen integer.
        offset = (magnitude if i % 2 else -magnitude) * sim.sign
        require(sim.observe(side, offset, span=sim.span) is not None, "centered target handed control to navigation")
    require(other(side) not in sim.keys.direction_presses, "center jitter issued an opposite direction")
    require(len(sim.keys.attacks) > initial_attacks, "attacks did not continue during centered jitter")
    require(all(facing == side for facing in sim.keys.attacks), "center jitter reversed an attack")


def brief_hide_and_return(sim):
    side = sim.side
    offset = sim.sign * sim.mob_offset
    sim.await_attack(side)
    first_count = len(sim.keys.attacks)
    hide_span = sim.rng.uniform(0.10, 0.26)
    during_burst = sim.rng.choice((False, True))
    if not during_burst:
        sim.observe(side, offset, span=sim.bot._smart_burst_until - sim.clock.now - 0.03)
    missed_frames = sim.rng.randint(3, 8)
    for _ in range(missed_frames):
        predicted = sim.rng.choice((True, False))
        result = sim.observe(side, offset if predicted else None, span=hide_span / missed_frames,
                             player_visible=not (during_burst and sim.rng.choice((True, False))),
                             predicted_mob=predicted)
        require(result is not None, "brief hide returned control to navigation")
        require(len(sim.keys.attacks) == first_count, "missing monster caused a new attack")
    sim.await_attack(side)
    sim.keys.direction_presses.clear()
    for _ in range(150):
        sim.observe(side, None, span=sim.span)
        if not sim.bot._smart_active:
            break
    require(not sim.bot._smart_active, "continued absence never returned control to navigation")
    require(other(side) not in sim.keys.direction_presses, "loss steered the character in the opposite direction")


def repeated_minimap_or_single_bump(sim):
    sim.navigate(sim.x)
    sim.navigate(sim.x, span=sim.span)
    choice = sim.rng.randrange(4)
    if choice == 3:
        original_watch = sim.bot._dir_watch
        require(original_watch is not None, "navigation did not arm the watch before a combat pause")
        sim.keys.release_all()
        for _ in range(sim.rng.randint(22, 36)):
            sim.advance(0.10)
            sim.bot._nav_pause_freeze()
        require(sim.bot._dir_watch is None, "combat pause retained navigation direction history")
        require(sim.clock.now - sim.bot._nav_t0 < 0.25, "combat pause aged the navigation timeout")
    bump = sim.sign * sim.rng.randint(4, 10)
    bumped_x = sim.x - bump
    for i in range(38):
        x = sim.x + sim.sign * (i // 3) if choice == 0 else bumped_x
        fresh = i == 0 or choice != 1
        sim.navigate(x, span=sim.rng.uniform(0.06, 0.15), fresh=fresh)
        require(not sim.bot._tgt_repick_after, "by itself a repeated sample, forward step or one bump requested a repick")


def genuine_reverse_waits_for_a_new_sample(sim):
    sim.navigate(sim.x)
    sim.navigate(sim.x, span=sim.span)
    x = sim.x
    original_target = sim.bot.tgt
    for _ in range(50):
        x -= sim.sign * sim.rng.randint(1, 3)
        sim.navigate(x, span=sim.rng.uniform(0.09, 0.19))
        if sim.bot._tgt_repick_after:
            break
        sim.navigate(x, span=sim.span, fresh=False)
    require(sim.bot._tgt_repick_after, "persistent reverse movement was not detected")
    require(sim.bot.tgt == original_target and not sim.keys.held, "watchdog moved or changed target before getting a new sample")
    for _ in range(sim.rng.randint(2, 7)):
        sim.advance(sim.span)
        result = sim.bot._cruise(True, (x, 100))
        require(result["event"] == "wait_relock", "same minimap sample triggered a repick")
    sim.advance(sim.span)
    sim.bot.last = (x, 100)
    sim.bot._dot_sample_at = sim.clock.now
    result = sim.bot._cruise(True, sim.bot.last)
    require(result["event"] == "repick_after_relock", "fresh sample did not resume waypoint selection")


class BoardDispatchTest(unittest.TestCase):
    def setUp(self):
        self.commands = []
        self.clock = VirtualClock(140.0)
        input_manager = SimpleNamespace(mode="esp32", esp32_jump_available=lambda: True,
                                        jump_attack=lambda *args: self.commands.append(args) or True,
                                        cancel_jump_attack=lambda: self.commands.append("cancel") or True)
        scope = {"__name__": __name__, "dataclass": dataclass, "time": self.clock, "threading": threading, "queue": queue,
                 "InputManager": lambda mode: input_manager, "MOVEMENT_KEYS": {"left", "right", "up", "down"},
                 "StandGate": lambda bot: SimpleNamespace(request=lambda *args, **kwargs: True)}
        exec(CONTROLLER_CODE, scope)
        controller = scope["KeyCtrl"]
        controller._start_writer = lambda self: None
        self.keys = controller()
        self.keys._log = lambda *args, **kwargs: None
        self.sequence = ("space", "ctrl", 133, 70, (12, 23, 33), (514, 628))

    def test_turn_ack_only_identifies_its_successfully_dispatched_movement(self):
        self.keys._im.key_down = lambda key: self.commands.append(("down", key)) or key == "left"
        self.keys._im.key_up = lambda key: self.commands.append(("up", key))
        self.keys.hold("left", turn_request_id=37)
        self.assertIsNone(self.keys.last_turn_ack())
        self.clock.now += .03
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        sent_at = self.clock.now
        self.assertEqual(self.keys.last_turn_ack(), (37, "left", sent_at))
        self.assertEqual(self.keys.last_direction_press(), ("left", sent_at))

        self.keys.release("left")
        self.keys.hold("left")
        self.clock.now += .10
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.assertEqual(self.keys.last_direction_press(), ("left", self.clock.now))
        self.assertEqual(self.keys.last_turn_ack(), (37, "left", sent_at))

        self.keys.hold("right", turn_request_id=38)
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.assertEqual(self.keys.last_turn_ack(), (37, "left", sent_at))
        self.assertEqual(self.commands, [("down", "left"), ("up", "left"), ("down", "left"), ("down", "right")])

    def test_stopped_command_cannot_run_from_writer_buffer(self):
        self.assertTrue(self.keys.queue_board_jump_attack(*self.sequence))
        writer_item = self.keys._cmd_queue.get_nowait()
        self.keys.release_all()
        self.keys._dispatch_line(writer_item)
        self.assertEqual(self.commands, [])
        self.assertFalse(self.keys.board_jump_active())

    def test_board_combination_dispatches_once_and_stop_cancels_it(self):
        self.assertTrue(self.keys.queue_board_jump_attack(*self.sequence))
        writer_item = self.keys._cmd_queue.get_nowait()
        self.assertTrue(self.keys._cmd_queue.empty())
        self.keys._dispatch_line(writer_item)
        self.assertEqual(self.commands, [self.sequence])
        self.assertTrue(self.keys.board_jump_active())
        self.assertFalse(self.keys.queue_board_jump_attack(*self.sequence))
        self.keys.release_all()
        self.assertEqual(self.commands, [self.sequence, "cancel"])
        self.assertFalse(self.keys.board_jump_active())

    def test_board_schedules_custom_hp_taps_only_after_acknowledged_jump(self):
        self.assertTrue(self.keys.queue_board_jump_attack(*self.sequence, followup=("f4", (.24, .68))))
        self.assertEqual(self.keys._burst, [])
        self.clock.now += .18
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.assertEqual(self.commands, [self.sequence])
        duration = (sum(self.sequence[4]) + sum(self.sequence[5]) + 3 * (2 * self.sequence[2] + self.sequence[3])) / 1000
        release_at = self.clock.now + duration + .06
        self.assertEqual([key for _, key, _ in self.keys._burst], ["f4", "f4"])
        self.assertAlmostEqual(self.keys._burst[0][0], release_at + .24)
        self.assertAlmostEqual(self.keys._burst[1][0], release_at + .68)
        self.assertAlmostEqual(self.keys._board_jump_until, release_at + .68 + .20)
        self.keys.clear_delayed()
        self.assertEqual(self.keys._burst, [])

    def test_rejected_board_jump_does_not_submit_custom_hp_taps(self):
        self.keys._im.jump_attack = lambda *args: False
        self.assertTrue(self.keys.queue_board_jump_attack(*self.sequence, followup=("f4", (.24,))))
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.assertFalse(self.keys.board_jump_active())
        self.assertEqual(self.keys._burst, [])

    def test_stop_cancels_even_after_host_estimates_combo_has_ended(self):
        self.assertTrue(self.keys.queue_board_jump_attack(*self.sequence))
        self.keys._dispatch_line(self.keys._cmd_queue.get_nowait())
        self.clock.now += 10.0
        self.assertFalse(self.keys.board_jump_active())
        self.keys.release_all()
        self.assertEqual(self.commands, [self.sequence, "cancel"])


class CombatHandoffSimulationTest(unittest.TestCase):
    def test_startup_services_buffs_and_enters_patrol_without_a_pose_hold(self):
        sim = Simulation(9602)
        bot = sim.bot
        bot.st = bot.START_DELAY
        bot._start_delay_t0 = sim.clock.now
        bot._start_delay_sec = 4.
        bot.dot = SimpleNamespace(detect=lambda: (True, (90, 152), .91, None),
                                  cap=SimpleNamespace(frame_source_age=lambda: 0.))
        checks, targets = [], []
        bot._check_buffs = lambda: checks.append(sim.clock.now)
        bot._pick_next_target = lambda **kw: targets.append(kw)
        bot._enter_nav_horiz = lambda: None
        bot.kc.tick_flush = lambda: None
        bot._update_impl()
        self.assertEqual(bot.last, (90, 152))
        self.assertEqual(checks, [bot._start_delay_t0])
        self.assertEqual(bot.st, bot.START_DELAY)
        self.assertFalse(sim.keys.attacks)
        sim.advance(4.)
        bot._update_impl()
        self.assertEqual(bot.st, bot.CRUISE)
        self.assertEqual(len(targets), 1)

    def test_smart_attack_starts_without_waypoints_and_waits_for_a_real_target(self):
        sim = Simulation(9603)
        bot = sim.bot
        del bot._model_wanted  # Exercise the real mode gate as well as the update loop.
        bot.set_wps({"layers": [{"waypoints": []}]})
        bot.attack_pattern = "normal"
        bot.SMART_ATTACK_TIMES = 1
        bot.dot = SimpleNamespace(detect=lambda: (False, None, 0.0, None),
                                  cap=SimpleNamespace(frame_source_age=lambda: 0.0))
        human = bot.start.__globals__["Human"]
        human.next_idle_gap = lambda: 100.0
        human.session_len = lambda: 100.0
        bot.start_detection_thread = lambda: None
        bot.kc.hwnd = None
        bot.kc.tick_flush = lambda: None
        bot._pick_next_target = lambda **_: self.fail("Picked a waypoint on an empty route")
        bot._cruise = lambda *_: self.fail("Ran patrol navigation on an empty route")

        try:
            self.assertTrue(bot.start())
            self.assertEqual(bot.st, bot.START_DELAY)
            sim.advance(bot._start_delay_sec + .01)
            bot.update()
            self.assertEqual(bot.st, bot.CRUISE)

            bot._jp_seq = [["hold", "alt", .2, None]]
            bot._jp_keep = "left"
            bot.notify_hp_drop()
            offset = sim.sign * sim.mob_offset
            self.assertEqual(sim.observe(sim.side, None, update_bot=True)["event"], "smart_wait")
            self.assertEqual(sim.observe(sim.side, offset, predicted_mob=True, update_bot=True)["event"],
                             "smart_wait")
            self.assertIsNone(bot._jp_seq)
            self.assertFalse(sim.keys.held or sim.keys.direction_presses or sim.keys.attacks)
            self.assertFalse(sim.keys.pending_jump)

            for _ in range(25):
                sim.observe(sim.side, offset, span=.08, update_bot=True)
                if sim.keys.attacks:
                    break
            self.assertEqual(sim.keys.attacks, [sim.side])

            for _ in range(20):
                result = sim.observe(sim.side, None, span=.15, update_bot=True)
                if result["event"] == "smart_wait":
                    break
            self.assertEqual(result["event"], "smart_wait")
            self.assertEqual(sim.keys.attacks, [sim.side])
            self.assertFalse(sim.keys.held)
            self.assertIsNone(bot.tgt)
        finally:
            bot.stop()

    def test_no_waypoints_requires_smart_mode_and_visual_detection(self):
        for disabled_option in ({"vision_enabled": False}, {"blind_attack": True}, {"stand_mode": True}):
            with self.subTest(disabled_option=disabled_option):
                bot = Simulation(9604).bot
                del bot._model_wanted
                bot.set_wps({"layers": [{"waypoints": []}]})
                bot.run = False
                for option, value in disabled_option.items():
                    setattr(bot, option, value)
                self.assertFalse(bot.start())
                self.assertFalse(bot.run)

    def test_group_attack_chooses_one_key_per_round_from_the_current_count(self):
        sim = Simulation(9220)
        bot = sim.bot
        sim.keys.board_mode = True
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key(" F3 ")
        bot.SMART_ATTACK_TIMES = 1
        pressed, scheduled = [], []
        sim.keys.tap = pressed.append
        sim.keys.commit_taps = lambda key, delays: scheduled.append((key, tuple(delays)))
        side = sim.side
        offset = sim.sign * sim.mob_offset
        other_mob = offset + sim.sign * 10

        def attack_next(offsets):
            previous_attacks = len(pressed)
            for _ in range(50):
                sim.observe(side, offsets, span=.04)
                if len(pressed) > previous_attacks:
                    return
            self.fail("No attack followed the confirmed frame")

        attack_next((offset, other_mob))
        attack_next((offset,))
        self.assertEqual(pressed, ["f3", bot.akey])
        self.assertFalse(scheduled)
        self.assertEqual(bot._cur_attack_key, bot.akey)
        self.assertFalse(sim.keys.board_commands)

    def _start_group_debounce_round(self, *, timing=None):
        sim = Simulation(9340)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("s")
        bot.SMART_ATTACK_TIMES = 1
        bot._smart_turn_for_attack = lambda *_: True
        pressed = []
        sim.keys.tap = pressed.append
        near = sim.sign * sim.mob_offset
        pair = (near, near + sim.sign * 10)
        sim.observe(sim.side, pair, timing=timing)
        self.assertEqual(pressed, ["s"])
        return sim, pair, pressed, bot._smart_burst_until

    def test_group_keeps_s_after_two_brief_single_monster_captures(self):
        sim, pair, pressed, burst_end = self._start_group_debounce_round()
        sim.observe(sim.side, pair, span=burst_end - sim.clock.now - .05)
        sim.observe(sim.side, pair[:1], span=.025)
        self.assertEqual(pressed, ["s"])

        sim.observe(sim.side, pair[:1], span=.030)
        self.assertEqual(pressed, ["s", "s"])

    def test_group_falls_back_to_a_after_a_third_distinct_single_monster_capture(self):
        sim, pair, pressed, burst_end = self._start_group_debounce_round()
        sim.observe(sim.side, pair, span=burst_end - sim.clock.now - .08)
        for _ in range(2):
            sim.observe(sim.side, pair[:1], span=.028)
        self.assertEqual(pressed, ["s"])

        sim.observe(sim.side, pair[:1], span=.029)
        self.assertEqual(pressed, ["s", sim.bot.akey])

    def test_group_evidence_loss_blocks_s_and_requires_new_group_evidence(self):
        cases = {
            "zero targets": {},
            "predicted targets": {"predicted_mob": True},
            "missing owner": {"player_visible": False},
            "predicted owner": {"predicted_player": True},
        }
        for case, options in cases.items():
            with self.subTest(case=case):
                sim, pair, pressed, burst_end = self._start_group_debounce_round()
                sim.observe(sim.side, pair, span=burst_end - sim.clock.now - .05)
                sim.observe(sim.side, pair if options else None, span=.055, **options)
                self.assertEqual(pressed, ["s"])

                sim.observe(sim.side, pair[:1], span=.025)
                self.assertEqual(pressed, ["s", sim.bot.akey])

    def test_group_repeated_capture_does_not_use_up_distinct_single_monster_votes(self):
        for use_sequence in (False, True):
            with self.subTest(use_sequence=use_sequence):
                timing = {"capture_epoch": 1, "capture_sequence": 19} if use_sequence else None
                sim, pair, pressed, burst_end = self._start_group_debounce_round(timing=timing)
                if timing is not None:
                    timing = {**timing, "capture_sequence": 20}
                sim.observe(sim.side, pair, span=burst_end - sim.clock.now - .10, timing=timing)
                single_capture = sim.clock.now + .025
                if timing is not None:
                    timing = {**timing, "capture_sequence": 21}
                for _ in range(3):
                    sim.observe(sim.side, pair[:1], span=.025, timing=timing,
                                captured_at=None if use_sequence else single_capture)
                self.assertEqual(pressed, ["s"])

                if timing is not None:
                    timing = {**timing, "capture_sequence": 22}
                sim.observe(sim.side, pair[:1], span=.030, timing=timing)
                self.assertEqual(pressed, ["s", "s"])

    def test_group_repeated_two_monster_capture_does_not_refresh_expired_evidence(self):
        sim, pair, pressed, burst_end = self._start_group_debounce_round(
            timing={"capture_epoch": 1, "capture_sequence": 29}
        )
        timing = {"capture_epoch": 1, "capture_sequence": 30}
        sim.observe(sim.side, pair, span=burst_end - sim.clock.now - .275, timing=timing)
        for _ in range(4):
            sim.observe(sim.side, pair, span=.06, timing=timing)
        self.assertEqual(pressed, ["s"])

        sim.observe(sim.side, pair[:1], span=.04, timing={**timing, "capture_sequence": 31})
        self.assertEqual(pressed, ["s", sim.bot.akey])

    def test_symmetric_group_attack_casts_without_turning_between_targets(self):
        sim = Simulation(9341)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("s", symmetric_key=" S ")
        bot.SMART_ATTACK_TIMES = 1
        pressed = []
        sim.keys.tap = pressed.append

        sim.observe(None, (-8, 42))
        self.assertEqual(pressed, ["s"])
        for _ in range(2):
            for offsets in ((-42, 8), (-8, 42)):
                sim.observe(None, offsets, span=bot._smart_burst_until - sim.clock.now + .005)
        self.assertEqual(pressed, ["s"] * 5)
        self.assertEqual(sim.keys.direction_presses, [])
        self.assertFalse(sim.keys.held & HORIZONTAL)

    def test_directional_fallback_waits_through_symmetric_group_cast_hold(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=.50, hold=.90)
        bot = sim.bot
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08

        for sequence, elapsed in enumerate((.03, .13, .23, .33, .43, .53, .63, .83, .95, 1.05, 1.13), start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
        self.assertEqual(sim.keys.direction_presses, [])
        self.assertEqual(pressed, ["s"])

        self._observe_group_keyframe(sim, cast_at, 1.15, 13, -46)
        self.assertEqual(sim.keys.direction_presses, ["left"])
        self.assertEqual(pressed, ["s"])
        self._observe_group_keyframe(sim, cast_at, 1.25, 14, -46, face="left")
        self.assertEqual(pressed, ["s", bot.akey])

    def _symmetric_group_route(self, *, gap=.60, hold=.35):
        sim = Simulation(9344)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("s", symmetric_key="s")
        bot.SMART_ATTACK_TIMES = 1
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = gap
        bot.SMART_HOLD_MIN = bot.SMART_HOLD_MAX = hold
        bot.SMART_CLEAR_MIN = bot.SMART_CLEAR_MAX = .40
        bot.blind_attack = False
        bot.tgt = (sim.x + 76, 100)
        bot.wps = [bot.tgt, (sim.x - 39, 100)]
        bot.dot = SimpleNamespace(detect=lambda: (True, (sim.x, 100), .95, None))
        bot.kc.tick_flush = lambda: None
        pressed = []
        sim.keys.tap = pressed.append
        return sim, pressed

    def _start_symmetric_group_on_route(self, *, gap=.60, hold=.35):
        sim, pressed = self._symmetric_group_route(gap=gap, hold=hold)
        self._observe_group_keyframe(sim, sim.clock.now, .0, 1, (-46, 42))
        self.assertEqual(pressed, ["s"])
        return sim, pressed, sim.clock.now

    def _observe_group_keyframe(self, sim, cast_at, elapsed, sequence, offsets, *, observed_at=None,
                                dying=(), held=(), scope=("tomb-i", 1), owner=None,
                                owner_state="confirmed", owner_age=0., previous_empty=None,
                                face="right", map_id=None, visible_offsets=None, has_observation=True,
                                same_capture=False, snapshot_sequence=None, player_status=None, dying_supported=True,
                                continuity_at=None):
        captured = cast_at + (elapsed if observed_at is None else observed_at)
        player_box = (sim.player_x - 13, sim.player_y, 26, 56)
        live = tuple(sim.mob_boxes(offsets))
        observation = {
            "scope": scope, "capture_epoch": 1, "capture_sequence": sequence,
            "capture_ts": captured, "captured_mono": captured,
            "owner_state": owner_state, "owner_bbox": player_box if owner_state != "missing" else None,
            "owner_age_s": owner_age, "live_mobs": live, "live_count": len(live),
            "dying_mobs": tuple(sim.mob_boxes(dying)), "dying_supported": dying_supported,
        }
        if player_status is not None:
            observation["player_status"] = player_status
        if continuity_at is not None:
            observation.update(continuity_ts=cast_at + continuity_at, continuity_count=2)
        frame_data = {
            "group_observation": observation if has_observation else None,
            "group_hold_mobs": tuple(sim.mob_boxes(held)),
        }
        if previous_empty is not None:
            earlier_seq, earlier_at = previous_empty
            previous = {**observation, "capture_sequence": earlier_seq, "capture_ts": cast_at + earlier_at,
                        "captured_mono": cast_at + earlier_at, "live_mobs": (), "live_count": 0}
            frame_data["group_observations"] = (previous, observation)
        if owner is not None:
            frame_data["player"] = owner
        if map_id is not None:
            frame_data["map_id"] = map_id
        if visible_offsets is None and owner_state == "confirmed":
            visible_offsets = offsets
        return sim.observe(face, visible_offsets,
                           span=cast_at + elapsed - sim.clock.now, frame_data=frame_data,
                           captured_at=captured if same_capture else None,
                           timing={"capture_epoch": 1,
                                   "capture_sequence": sequence if snapshot_sequence is None else snapshot_sequence},
                           player_visible=owner_state != "missing",
                           update_bot=True)

    def test_single_bridge_is_limited_until_a_real_single_target_a(self):
        for target in (42, 68):
            with self.subTest(matches_previous=target == 42):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
                logs = []
                sim.bot.log = logs.append
                self._observe_group_keyframe(sim, cast_at, .21, 2, target, face="left")
                self.assertEqual(pressed, ["s", "s"])
                self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 1)

                self._observe_group_keyframe(sim, cast_at, .31, 3, target)
                self.assertEqual(pressed, ["s", "s"])
                self._observe_group_keyframe(sim, cast_at, .43, 4, target)
                self.assertEqual(pressed, ["s", "s", sim.bot.akey])
                self._observe_group_keyframe(sim, cast_at, .65, 5, target)
                self.assertEqual(pressed, ["s", "s", sim.bot.akey, sim.bot.akey])
                self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 1)
                self.assertEqual(sim.keys.direction_presses, [])

    def test_single_bridge_fallback_needs_a_fresh_alive_monster_in_the_same_engagement(self):
        for outcome in ("used capture", "different scope", "cleared", "dying"):
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
                self._observe_group_keyframe(sim, cast_at, .21, 2, 42, face="left")
                self.assertEqual(pressed, ["s", "s"])
                if outcome == "cleared":
                    self._observe_group_keyframe(sim, cast_at, .32, 3, None)
                self._observe_group_keyframe(
                    sim, cast_at, .43, 2 if outcome == "used capture" else 4, 42,
                    observed_at=.21 if outcome == "used capture" else None,
                    same_capture=outcome == "used capture",
                    scope=("tomb-i", 2 if outcome == "different scope" else 1),
                    dying=42 if outcome == "dying" else (),
                    face="left" if outcome in ("different scope", "cleared") else "right",
                )
                self.assertEqual(pressed, ["s", "s"])
                self.assertEqual(sim.keys.direction_presses, [])

    def test_single_bridge_fallback_still_waits_for_role_to_recover(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        self._observe_group_keyframe(sim, cast_at, .21, 2, 42, face="left")
        self._observe_group_keyframe(sim, cast_at, .30, 3, None, owner_state="missing")
        self.assertEqual(pressed, ["s", "s"])
        self._observe_group_keyframe(sim, cast_at, .43, 4, 42)
        self.assertEqual(pressed, ["s", "s", sim.bot.akey])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_single_bridge_still_requires_stable_single_target_before_turning(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=.35, hold=.12)
        bot = sim.bot
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
        self._observe_group_keyframe(sim, cast_at, .56, 2, -46)
        self.assertEqual(pressed, ["s", "s"])

        for sequence, elapsed in enumerate((.98, 1.12), start=3):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
            self.assertEqual(sim.keys.direction_presses, [])
            self.assertEqual(pressed, ["s", "s"])
        self._observe_group_keyframe(sim, cast_at, 1.28, 5, -46)
        self.assertEqual(sim.keys.direction_presses, ["left"])
        self.assertEqual(pressed, ["s", "s"])
        self._observe_group_keyframe(sim, cast_at, 1.39, 6, -46, face="left")
        self.assertEqual(pressed, ["s", "s", bot.akey])

    def test_group_in_place_single_fallback_attacks_on_first_ready_frame(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        self._observe_group_keyframe(sim, cast_at, .21, 2, 42)
        self.assertEqual(pressed, ["s", sim.bot.akey])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_group_single_fallback_preserves_requested_and_released_turn(self):
        for released in (False, True):
            with self.subTest(released=released):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0., hold=.08)
                bot = sim.bot
                bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
                logs = []
                bot.log = logs.append
                for sequence, elapsed in enumerate((.21, .33, .44, .55), start=2):
                    self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)

                request = bot._smart_turn_request
                request_id = bot._smart_turn_trace.request_id
                self.assertIsNotNone(request)
                if released:
                    sim.advance(.09)
                    bot._pause_smart_turn(sim.clock.now, reason="role_unconfirmed")
                    self.assertTrue(bot._smart_released_turn[2])
                else:
                    result = self._observe_group_keyframe(
                        sim, cast_at, .61, 7, -46, previous_empty=(6, .59))
                    self.assertEqual(result["event"], "smart_turn")
                    self.assertEqual(bot._symmetric_evidence.singles, 1)
                    self.assertIs(bot._smart_turn_request, request)

                result = self._observe_group_keyframe(
                    sim, cast_at, .66, 9, -46, previous_empty=(8, .635), face="left")
                self.assertEqual(bot._symmetric_evidence.singles, 1)
                self.assertEqual(result["event"], "smart_attack")
                self.assertEqual(pressed, ["s", "s", bot.akey])
                self.assertEqual(sim.keys.direction_presses, ["left"])
                self.assertTrue(any(f"request_id={request_id} event=verified" in line for line in logs))

    def test_smart_turn_same_side_retry_waits_300_ms_without_delaying_confirmation(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10

        sim.observe("left", 46)
        self.assertEqual(sim.keys.direction_presses, ["right"])
        for span in (.16, .075, .062):
            sim.observe("left", 46, span=span)
            self.assertEqual(sim.keys.direction_presses, ["right"])
            self.assertEqual(bot._smart_turn_tries, 1)
            self.assertEqual(sim.keys.attacks, [])

        sim.observe("left", 46, span=.004)
        self.assertEqual(sim.keys.direction_presses, ["right", "right"])
        sim.observe("right", 46, span=.12)
        self.assertEqual(sim.keys.attacks, ["right"])
        self.assertEqual(sim.keys.direction_presses, ["right", "right"])

    def test_smart_turn_rate_limit_is_per_side_and_survives_target_crossing(self):
        sim = Simulation(9346)
        sim.bot.set_attack_pattern("normal", .1, .2)
        sim.observe("left", 46)
        sim.observe("right", -46, span=.08)
        self.assertEqual(sim.keys.direction_presses, ["right", "left"])

        sim.observe("left", 46, span=.155)
        self.assertEqual(sim.keys.direction_presses, ["right", "left"])
        sim.observe("left", 46, span=.066)
        self.assertEqual(sim.keys.direction_presses, ["right", "left", "right"])

    def test_normal_turn_uses_late_matching_pose_without_repressing(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
        messages = []
        bot.log = messages.append
        start = sim.clock.now
        first_frame = {"capture_sequence": 1, "captured_mono": start, "capture_epoch": 4}
        sim.observe("left", 46, timing=first_frame)

        prior_frame = {"capture_sequence": 2, "captured_mono": start + .07, "capture_epoch": 4}
        sim.observe("left", 46, span=.16, captured_at=start + .07, timing=prior_frame)
        released_at = sim.clock.now
        self.assertEqual(sim.keys.held, set())
        self.assertEqual(sim.keys.direction_presses, ["right"])
        self.assertFalse(sim.keys.attacks)
        self.assertTrue(any("event=post_release_pose_wait" in row for row in messages))

        sim.observe("right", 46, span=.05, captured_at=start + .07, timing=prior_frame)
        self.assertFalse(sim.keys.attacks)
        too_early = {"capture_sequence": 3, "captured_mono": released_at + .01, "capture_epoch": 4}
        sim.observe("right", 46, span=.05, captured_at=released_at + .01, timing=too_early)
        self.assertFalse(sim.keys.attacks)

        new_frame = {"capture_sequence": 4, "captured_mono": released_at + .05, "capture_epoch": 4}
        sim.observe("right", 46, span=.05, captured_at=released_at + .05, timing=new_frame)
        self.assertEqual(sim.keys.attacks, ["right"])
        self.assertEqual(sim.keys.direction_presses, ["right"])
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([r["request_id"] for r in rows if r["event"] == "verified"], ["1"])
        self.assertTrue(any(r["event"] == "post_release_pose" and r["frame"] == "4" for r in rows))
        self.assertFalse(any(r["event"] == "cancelled" for r in rows))

    def test_normal_turn_keeps_first_request_after_early_opposite_then_uses_matching_pose(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
        messages = []
        bot.log = messages.append
        sim.observe("left", 46, timing={"capture_sequence": 1, "capture_epoch": 4})
        sim.observe("left", 46, span=.16, timing={"capture_sequence": 2, "capture_epoch": 4})
        released_at = sim.clock.now

        early = released_at + .042
        timing = {"capture_sequence": 3, "capture_epoch": 4, "captured_mono": early}
        for span in (.10, .055):
            sim.observe("left", 46, span=span, captured_at=early, timing=timing)
            self.assertEqual(sim.keys.direction_presses, ["right"])
            self.assertEqual(sim.keys.held, set())
            self.assertFalse(sim.keys.attacks)
        self.assertFalse(any("event=cancelled" in row for row in messages))
        self.assertEqual(sum("event=post_release_pose_deferred" in row for row in messages), 1)

        match = released_at + .071
        sim.observe("right", 46, span=.04, captured_at=match,
                    timing={"capture_sequence": 4, "capture_epoch": 4, "captured_mono": match})
        self.assertEqual(sim.keys.attacks, ["right"])
        self.assertEqual(sim.keys.direction_presses, ["right"])
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([row["request_id"] for row in rows if row["event"] == "verified"], ["1"])

    def test_normal_turn_first_retry_requires_late_opposite_with_a_new_capture(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
        messages = []
        bot.log = messages.append
        sim.observe("left", 46, timing={"capture_sequence": 1, "capture_epoch": 4})
        sim.observe("left", 46, span=.16, timing={"capture_sequence": 2, "capture_epoch": 4})
        released_at = sim.clock.now

        before_release = released_at - .005
        early = released_at + .052
        repeated_sequence = released_at + .10
        for span, stamp, sequence in ((.105, before_release, 3), (.04, early, 4),
                                      (.04, repeated_sequence, 4)):
            sim.observe("left", 46, span=span, captured_at=stamp,
                        timing={"capture_sequence": sequence, "capture_epoch": 4, "captured_mono": stamp})
            self.assertEqual(sim.keys.direction_presses, ["right"])
            self.assertFalse(sim.keys.attacks)

        late = released_at + .133
        sim.observe("left", 46, span=.04, captured_at=late,
                    timing={"capture_sequence": 5, "capture_epoch": 4, "captured_mono": late})
        self.assertEqual(sim.keys.direction_presses, ["right", "right"])
        self.assertFalse(sim.keys.attacks)
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([(row["request_id"], row["reason"]) for row in rows if row["event"] == "cancelled"],
                         [("1", "pose_opposite")])
        self.assertEqual([row["frame"] for row in rows if row["event"] == "post_release_pose"], ["5"])

        sim.observe("left", 46, span=.16, timing={"capture_sequence": 6, "capture_epoch": 4})
        retry_release = sim.clock.now
        early_retry = retry_release + .044
        sim.observe("left", 46, span=.08, captured_at=early_retry,
                    timing={"capture_sequence": 7, "capture_epoch": 4, "captured_mono": early_retry})
        self.assertEqual(sim.keys.direction_presses, ["right", "right"])
        self.assertFalse(sim.keys.attacks)
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([(row["request_id"], row["reason"]) for row in rows if row["event"] == "cancelled"],
                         [("1", "pose_opposite"), ("2", "pose_opposite")])

    def test_normal_turn_during_post_release_recheck_still_blocks_unknown_or_changed_scope(self):
        for changed_scope in (False, True):
            with self.subTest(changed_scope=changed_scope):
                sim = Simulation(9346)
                bot = sim.bot
                bot.set_attack_pattern("normal", .1, .2)
                bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
                messages = []
                bot.log = messages.append
                sim.observe("left", 46, timing={"capture_sequence": 1, "capture_epoch": 4})
                sim.observe("left", 46, span=.15, timing={"capture_sequence": 2, "capture_epoch": 4})
                sim.observe("right" if changed_scope else None, 46, span=.23,
                            timing={"capture_sequence": 3, "capture_epoch": 5 if changed_scope else 4})
                if not changed_scope:
                    self.assertTrue(bot._smart_released_turn is not None)
                    self.assertFalse(any("event=cancelled" in row for row in messages))
                    sim.observe("right", 46, span=.06, timing={"capture_sequence": 4, "capture_epoch": 4})
                self.assertEqual(sim.keys.direction_presses, ["right"])
                self.assertFalse(sim.keys.attacks)
                self.assertEqual(sim.keys.held, set())
                rows = self._turn_lifecycle_records(messages)
                cancelled = [row for row in rows if row["event"] == "cancelled"]
                self.assertEqual([row["reason"] for row in cancelled],
                                 ["position_or_scope_changed" if changed_scope else "post_release_pose_unavailable"])

    def test_normal_turn_keeps_eligible_target_on_requested_side(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.SMART_ATTACK_TIMES = 1
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .12
        messages = []
        bot.log = messages.append

        sim.observe("left", 46)
        sim.observe(None, [-24, 47], span=.08)
        self.assertEqual(sim.keys.direction_presses, ["right"])
        self.assertEqual(sim.keys.attacks, [])

        sim.observe("right", [-22, 51], span=.08)
        self.assertEqual(sim.keys.attacks, ["right"])
        self.assertTrue(any("blocker=turn_target_retained side=right" in line for line in messages))
        self.assertFalse(any("reason=target_direction_changed" in line for line in messages))

    def test_undispatched_normal_turn_does_not_block_return_to_same_side(self):
        sim = Simulation(9346)
        sim.bot.set_attack_pattern("normal", .1, .2)
        sim.keys.auto_ack = False
        messages = []
        sim.bot.log = messages.append

        sim.observe(None, 46)
        sim.observe(None, -46, span=.075)
        sim.observe(None, 46, span=.075)

        self.assertEqual(sim.keys.direction_presses, ["right", "left", "right"])
        self.assertEqual(sim.keys.attacks, [])
        rows = self._turn_lifecycle_records(messages)
        cancelled = [row for row in rows if row["event"] == "cancelled"]
        self.assertEqual([row["retry_guard_cleared"] for row in cancelled], ["1", "1"])

    def test_normal_near_center_target_wholly_to_one_side_does_not_use_old_direction(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        sim.mob_width = 4
        bot._smart_attack_face = bot._smart_turn_side = "left"
        sim.keys.ack = ("left", sim.clock.now - .15)

        sim.observe("left", 6)
        self.assertEqual(sim.keys.direction_presses, ["right"])
        self.assertEqual(sim.keys.attacks, [])

    def test_turn_followed_by_group_s_blocks_new_turns_for_900_ms(self):
        for side, target, opposite in (("right", 46, "left"), ("left", -46, "right")):
            with self.subTest(side=side):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0., hold=.08)
                bot = sim.bot
                bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
                for sequence, elapsed in enumerate((.21, .33, .44, .55), start=2):
                    self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
                self.assertEqual(sim.keys.direction_presses, ["left"])
                self.assertEqual(pressed, ["s", "s"])

                self._observe_group_keyframe(sim, cast_at, .57, 6, (-46, 42))
                self.assertEqual(pressed, ["s", "s", "s"])
                # The active facing can also change independently of the cancelled turn.
                sim.keys.ack = (opposite, sim.clock.now)
                for sequence, elapsed in enumerate((.65, .75, .85, .95, 1.05, 1.15, 1.25, 1.35, 1.45), start=7):
                    self._observe_group_keyframe(sim, cast_at, elapsed, sequence, target, face=opposite)
                self.assertEqual(sim.keys.direction_presses, ["left"])
                self._observe_group_keyframe(sim, cast_at, 1.48, 16, target, face=opposite)
                self.assertEqual(sim.keys.direction_presses, ["left", side])

    def test_completed_a_clears_turn_before_later_group_s(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0., hold=.08)
        bot = sim.bot
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
        for sequence, elapsed in enumerate((.21, .33, .44, .55), start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
        self._observe_group_keyframe(sim, cast_at, .66, 6, -46, face="left")
        self.assertEqual(pressed, ["s", "s", bot.akey])
        self._observe_group_keyframe(sim, cast_at, .88, 7, (-46, 42), face="left")
        self.assertEqual(pressed, ["s", "s", bot.akey, "s"])
        for sequence, elapsed in enumerate((.92, 1.02, 1.12, 1.20, 1.22), start=8):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, 46, face="left")
        self.assertEqual(sim.keys.direction_presses, ["left", "right"])

    def test_provisional_role_frame_cannot_record_fallback_group_evidence(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        bot = sim.bot
        state = bot._symmetric_evidence
        estimate = SimpleNamespace(bbox=None, predicted=True, locked=True, prediction_source="held")
        now = cast_at + .10
        vision = {
            "capture_ts": now,
            "timing": {"capture_epoch": 1, "capture_sequence": 2},
            "provisional_role_frame": True,
            "group_observation_required": False,
            "group_hold_mobs": tuple(sim.mob_boxes((-46, 42))),
        }

        self.assertIsNone(bot._observe_symmetric_targets(estimate, vision, now, 2))
        self.assertIs(bot._symmetric_evidence, state)
        self.assertEqual((state.sequence, state.stamp), (1, cast_at))
        self.assertEqual(pressed, ["s"])

    def test_confirmed_pair_after_bridge_restores_held_repeat_with_the_same_cooldown(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=.5)
        bot = sim.bot
        logs = []
        bot.log = logs.append
        self._observe_group_keyframe(sim, cast_at, .71, 2, 68, face="left")
        self.assertEqual(pressed, ["s", "s"])
        self.assertFalse(bot._symmetric_evidence.armed)
        deadline = bot._smart_tap_t
        consumed_at = bot._symmetric_evidence.consumed_at
        confirmed_pair = (-46, 42)
        estimate = SimpleNamespace(bbox=None, predicted=True, locked=True,
                                   last_confirmed_bbox=bot._vision["player"].bbox,
                                   prediction_source="held", predicted_feet=(sim.player_x, sim.player_y + 56))

        self._observe_group_keyframe(sim, cast_at, .95, 3, confirmed_pair)
        self.assertTrue(bot._symmetric_evidence.armed)
        self.assertTrue(bot._symmetric_evidence.bridge_used)
        self.assertEqual(bot._smart_tap_t, deadline)
        self.assertEqual(bot._symmetric_evidence.consumed_at, consumed_at)
        self._observe_group_keyframe(sim, cast_at, 1.10, 4, confirmed_pair, owner=estimate, owner_state="held",
                                     owner_age=.15)
        self.assertEqual(pressed, ["s", "s"])

        self._observe_group_keyframe(sim, cast_at, 1.27, 5, confirmed_pair)
        # Two visible targets are insufficient when only one matches the confirmed pair.
        self._observe_group_keyframe(sim, cast_at, 1.43, 6, (-46, 78), owner=estimate, owner_state="held",
                                     owner_age=.16)
        self.assertEqual(len(bot._symmetric_evidence.matched), 1)
        self.assertEqual(pressed, ["s", "s"])

        self._observe_group_keyframe(sim, cast_at, 1.47, 7, confirmed_pair, owner=estimate, owner_state="held",
                                     owner_age=.20)
        self.assertEqual(pressed, ["s", "s", "s"])
        self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 1)
        self.assertTrue(bot._symmetric_evidence.bridge_used)

    def test_bridge_rearm_requires_post_cast_confirmed_pair_without_death(self):
        cases = (
            ("buffered before cast", {"observed_at": .73}),
            ("stale", {"observed_at": .50}),
            ("old sequence", {"sequence": 2}),
            ("only one live target", {"offsets": 42}),
            ("different scope", {"scope": ("tomb-i", 2)}),
            ("death detected", {"dying": 68}),
            ("death observation unavailable", {"dying_supported": False}),
            ("held owner", {"owner_state": "held", "player_status": "estimated"}),
            ("world owner", {"owner_state": "world", "player_status": "estimated"}),
        )
        for label, options in cases:
            with self.subTest(label=label):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=.5)
                self._observe_group_keyframe(sim, cast_at, .76, 2, 68, observed_at=.71, same_capture=True, face="left")
                self.assertEqual(pressed, ["s", "s"])
                self.assertFalse(sim.bot._symmetric_evidence.armed)
                parameters = {"sequence": 3, "offsets": (-46, 42), **options}
                self._observe_group_keyframe(sim, cast_at, .85, same_capture=True,
                                             **parameters)
                self.assertEqual(pressed, ["s", "s"])
                self.assertFalse(sim.bot._symmetric_evidence.armed)
                self.assertTrue(sim.bot._symmetric_evidence.bridge_used)

    def test_bridge_rearm_requires_two_distinct_same_layer_in_range_targets(self):
        for case in ("duplicate", "different layer", "out of range", "valid pair"):
            with self.subTest(case=case):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=.5)
                bot = sim.bot
                self._observe_group_keyframe(sim, cast_at, .76, 2, 68, observed_at=.71, same_capture=True, face="left")
                self.assertEqual(pressed, ["s", "s"])
                self.assertFalse(bot._symmetric_evidence.armed)

                bot.attack_box_h = 400
                first, second = sim.mob_boxes((-46, 42))
                if case == "duplicate":
                    second = first
                elif case == "different layer":
                    second = (*second[:2], second[2] + 105, *second[3:])
                elif case == "out of range":
                    second = (second[0], second[1] + 500, *second[2:])

                sim.advance(.09)
                packet = {**bot._vision["group_observation"], "capture_sequence": 3,
                          "capture_ts": sim.clock.now, "captured_mono": sim.clock.now,
                          "live_mobs": (first, second)}
                bot._record_symmetric_keyframe(bot._symmetric_evidence, packet, sim.clock.now, 2)
                self.assertEqual(bot._symmetric_evidence.armed, case == "valid pair")
                self.assertTrue(bot._symmetric_evidence.bridge_used)

    def test_confirmed_multi_target_s_rearms_one_single_bridge(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        logs = []
        sim.bot.log = logs.append
        for sequence, (elapsed, targets) in enumerate(((.21, 68), (.43, (-46, 42)), (.65, 68)), start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, targets, face="left")
        self.assertEqual(pressed, ["s", "s", "s", "s"])
        self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 2)

        self._observe_group_keyframe(sim, cast_at, .87, 5, 68)
        self.assertEqual(pressed, ["s", "s", "s", "s", sim.bot.akey])
        self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 2)

    def test_world_estimate_s_does_not_rearm_a_spent_single_bridge(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        logs = []
        sim.bot.log = logs.append
        self._observe_group_keyframe(sim, cast_at, .21, 2, 68, face="left")
        self.assertEqual(pressed, ["s", "s"])
        estimate = SimpleNamespace(bbox=None, predicted=True, locked=True,
                                   last_confirmed_bbox=sim.bot._vision["player"].bbox,
                                   prediction_source="world", world_prediction_age_s=.22,
                                   predicted_feet=(sim.player_x, sim.player_y + 56))
        self._observe_group_keyframe(sim, cast_at, .43, 3, (-46, 42), owner=estimate,
                                     owner_state="world", owner_age=.22)
        self.assertEqual(pressed, ["s", "s", "s"])
        self.assertEqual(sum("evidence=world_estimate" in row for row in logs), 1)

        self._observe_group_keyframe(sim, cast_at, .65, 4, 68, face="left")
        self.assertEqual(pressed, ["s", "s", "s"])
        self.assertEqual(sum("evidence=single_bridge" in row for row in logs), 1)

    def test_cold_symmetric_group_rejects_missing_stale_and_dying_targets(self):
        for targets in (42, (-46, 42)):
            for evidence in ("missing", "stale", "wrong capture", "dying"):
                with self.subTest(targets=targets, evidence=evidence):
                    sim, pressed = self._symmetric_group_route()
                    sim.bot.wps = []
                    sim.bot.sub_st = None
                    when = sim.clock.now
                    self._observe_group_keyframe(sim, when, .31, 1, targets,
                                                 observed_at=0. if evidence == "stale" else .31,
                                                 dying=targets if evidence == "dying" else (),
                                                 has_observation=evidence != "missing",
                                                 snapshot_sequence=2 if evidence == "wrong capture" else None)
                    self.assertEqual(pressed, [])
                    self.assertEqual(sim.keys.direction_presses, [])

                    fresh = ((-66, 65) if isinstance(targets, tuple) else 65) if evidence == "dying" else targets
                    self._observe_group_keyframe(sim, when, .38, 3, fresh)
                    self.assertEqual(pressed, ["s" if isinstance(targets, tuple) else sim.bot.akey])
                    self.assertEqual(sim.keys.direction_presses, [])

    def test_cold_symmetric_group_aims_a_at_the_survivor_and_reports_death(self):
        sim, pressed = self._symmetric_group_route()
        bot = sim.bot
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
        logs = []
        bot.log = logs.append
        cast_at = sim.clock.now
        survivor, corpse = -46, 12
        self._observe_group_keyframe(sim, cast_at, .0, 1, (survivor, corpse), dying=corpse)
        self.assertEqual(pressed, [])
        self.assertEqual(sim.keys.direction_presses, ["left"])

        self._observe_group_keyframe(sim, cast_at, .12, 2, (survivor, corpse), dying=corpse, face="left")
        self.assertEqual(pressed, [bot.akey])
        attack, = [row for row in logs if "提交攻击" in row]
        self.assertIn("death_count=1", attack)
        target = re.search(r"\btarget_xy=(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)", attack)
        self.assertIsNotNone(target)
        _, x, y, width, height = sim.mob_boxes(survivor)[0]
        self.assertAlmostEqual(float(target.group(1)), x + width / 2, delta=.51)
        self.assertAlmostEqual(float(target.group(2)), y + height / 2, delta=.51)

    def test_post_s_first_empty_flash_spends_one_allowance_until_confirmed_multi_s(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        bot = sim.bot
        logs = []
        bot.log = logs.append
        bot._smart_burst_until = bot._smart_tap_t = cast_at + .13
        self._observe_group_keyframe(sim, cast_at, .12, 2, None)
        self.assertEqual(pressed, ["s"])
        self._observe_group_keyframe(sim, cast_at, .14, 2, None, observed_at=.12, same_capture=True)
        self.assertEqual(pressed, ["s", "s"])

        # Only an actual positively supported S can rearm the allowance.
        bot._smart_burst_until = bot._smart_tap_t = cast_at + .25
        self._observe_group_keyframe(sim, cast_at, .20, 3, (-46, 42))
        self._observe_group_keyframe(sim, cast_at, .26, 4, None)
        self.assertEqual(pressed, ["s", "s"])
        self._observe_group_keyframe(sim, cast_at, .30, 5, (-46, 42))
        bot._smart_burst_until = bot._smart_tap_t = cast_at + .41
        self._observe_group_keyframe(sim, cast_at, .42, 6, None)
        self.assertEqual(pressed, ["s", "s", "s", "s"])
        self.assertEqual(sum("evidence=empty_flash" in row for row in logs), 2)
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_empty_flash_is_vetoed_by_second_empty_any_dying_box_or_old_cast(self):
        for outcome in ("second empty", "matching death", "unrelated death", "old cast"):
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
                bot = sim.bot
                if outcome == "old cast":
                    bot._smart_burst_until = bot._smart_tap_t = cast_at + .46
                    self._observe_group_keyframe(sim, cast_at, .37, 2, (-46, 42))
                    self._observe_group_keyframe(sim, cast_at, .48, 3, None)
                else:
                    bot._smart_burst_until = bot._smart_tap_t = cast_at + .13
                    if outcome == "second empty":
                        self._observe_group_keyframe(sim, cast_at, .08, 2, None)
                        self._observe_group_keyframe(sim, cast_at, .14, 3, None)
                    else:
                        dying = -46 if outcome == "matching death" else 0
                        self._observe_group_keyframe(sim, cast_at, .14, 2, None, dying=dying)
                self.assertEqual(pressed, ["s"])
                self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_counts_two_empty_keyframes_delivered_in_one_update(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        sim.bot._smart_burst_until = sim.bot._smart_tap_t = cast_at + .13
        self._observe_group_keyframe(sim, cast_at, .14, 3, None, previous_empty=(2, .08))
        self.assertEqual(pressed, ["s"])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_requires_a_fresh_verified_same_episode_owner_estimate_and_support(self):
        for outcome in ("fresh", "held ROI", "extended", "expired", "unverified",
                        "different scope", "unrelated targets"):
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                pair = (-46, 42)
                last_confirmed = {"extended": .47, "expired": .41}.get(outcome, .68)
                self._observe_group_keyframe(sim, cast_at, last_confirmed, 2, pair)
                player_box = sim.bot._vision["player"].bbox
                verified = outcome not in ("unverified", "held ROI")
                estimate = SimpleNamespace(bbox=None, predicted=True, locked=True, last_confirmed_bbox=player_box,
                                           prediction_source="flow" if verified else "",
                                           predicted_feet=(sim.player_x, sim.player_y + 56) if verified else None)
                offsets = (-91, 95) if outcome == "unrelated targets" else pair if outcome != "unverified" else ()
                scope = ("tomb-i", 2 if outcome == "different scope" else 1)
                self._observe_group_keyframe(sim, cast_at, .82, 3, offsets, scope=scope, owner=estimate,
                                             owner_state="held" if outcome != "unverified" else "missing", held=offsets,
                                             owner_age=.82 - last_confirmed)
                self.assertEqual(pressed, ["s", "s"] if outcome in ("fresh", "held ROI", "extended") else ["s"])
                self.assertEqual(sim.keys.direction_presses, [])

    def test_regular_s_requires_single_monster_duration_and_distinct_keyframes_for_a(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        for elapsed in (.04, .14, .24, .34, .44, .54, .64, .74):
            self._observe_group_keyframe(sim, cast_at, elapsed, 2, 42, observed_at=.04, same_capture=True, face="left")
        self._observe_group_keyframe(sim, cast_at, .78, 3, 42, face="left")
        self._observe_group_keyframe(sim, cast_at, .82, 3, 42, observed_at=.78, same_capture=True, face="left")
        self.assertEqual(pressed, ["s", "s"])

        self.assertEqual(sim.bot._symmetric_evidence.singles, 1)
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_short_estimates_preserve_confirmed_single_votes_without_spending_them(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        player_box = sim.bot._vision["player"].bbox
        estimate = SimpleNamespace(bbox=None, predicted=True, locked=True, last_confirmed_bbox=player_box,
                                   prediction_source="flow", predicted_feet=(sim.player_x, sim.player_y + 56))
        for sequence, elapsed in enumerate((.04, .14, .24), start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, 42)
        for sequence, elapsed in enumerate((.34, .42), start=5):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, 42, owner=estimate,
                                         owner_state="held", owner_age=elapsed - .24)
            self.assertEqual(sim.bot._symmetric_evidence.singles, 3)
            self.assertTrue(sim.bot._group_owner_is_stable(sim.clock.now))

        for sequence, elapsed in enumerate((.46, .56, .66, .81), start=7):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, 42)
        self.assertEqual(pressed, ["s", sim.bot.akey])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_death_revokes_s_without_bypassing_single_target_fallback(self):
        for target in (42, -46):
            with self.subTest(target=target):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .08
                self._observe_group_keyframe(sim, cast_at, .65, 2, (-46, 42))
                self._observe_group_keyframe(sim, cast_at, .73, 3, None, owner_state="missing")
                dying = -46 if target == 42 else 42
                self._observe_group_keyframe(sim, cast_at, .82, 4, target, dying=dying, face="left" if target == 42 else "right")
                self.assertEqual(pressed, ["s", "s"])
                self.assertFalse(sim.bot._symmetric_evidence.armed)
                self.assertFalse(sim.bot._group_owner_is_stable(sim.clock.now))
                for sequence, elapsed in enumerate((.92, 1.02, 1.12, 1.22, 1.32, 1.42, 1.53), start=5):
                    self._observe_group_keyframe(sim, cast_at, elapsed, sequence, target,
                                                 face="left" if target == 42 else "right")
                    self.assertEqual(pressed, ["s", "s"])
                    self.assertEqual(sim.keys.direction_presses, [])

                self.assertTrue(sim.bot._group_owner_is_stable(cast_at + 1.14))
                self._observe_group_keyframe(sim, cast_at, 1.64, 12, target)
                if target < 0:
                    self.assertEqual(sim.keys.direction_presses, [])
                    self._observe_group_keyframe(sim, cast_at, 1.83, 13, target)
                    self.assertEqual(sim.keys.direction_presses, ["left"])
                    self.assertEqual(pressed, ["s", "s"])
                    self._observe_group_keyframe(sim, cast_at, 1.96, 14, target, face="left")
                else:
                    self.assertEqual(sim.keys.direction_presses, [])
                self.assertEqual(pressed, ["s", "s", sim.bot.akey])

    def test_post_s_bridge_rejects_stale_frames_and_boxes_also_detected_as_dying(self):
        for outcome in ("old keyframe", "dying singleton"):
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                self._observe_group_keyframe(sim, cast_at, .65, 2, (-46, 42))
                self._observe_group_keyframe(sim, cast_at, .82, 3, 42,
                                             observed_at=.54 if outcome == "old keyframe" else .82,
                                             dying=42 if outcome == "dying singleton" else ())
                self.assertEqual(pressed, ["s"])
                self.assertEqual(sim.keys.direction_presses, [])

    def _observe_lost_stationary(self, sim, cast_at, elapsed, sequence, targets, **options):
        return self._observe_group_keyframe(
            sim, cast_at, elapsed, sequence, targets, owner_state="lost_stationary", player_status="lost",
            owner=SimpleNamespace(bbox=None, locked=False, predicted=True), **options)

    def test_lost_stationary_casts_one_tap_until_a_new_confirmed_frame(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        pair = (-46, 42)
        logs = []
        sim.bot.log = logs.append
        sim.bot.SMART_ATTACK_TIMES = 3
        sim.bot.hp_attack_on = True
        sim.bot.hp_attack_times = 2
        sim.bot._hp_attack_until = cast_at + .85

        self._observe_lost_stationary(sim, cast_at, .63, 2, pair, owner_age=.68)
        self.assertEqual(pressed, ["s", "s"])
        self.assertFalse(sim.keys.pending_burst)
        self.assertTrue(any("lost_fallback=1" in line and "提交攻击 1 次" in line for line in logs))

        self._observe_lost_stationary(sim, cast_at, .87, 3, pair, owner_age=.87)
        self.assertEqual(pressed, ["s", "s"])
        sim.bot.SMART_ATTACK_TIMES = 1
        self._observe_group_keyframe(sim, cast_at, .90, 4, pair)
        self._observe_lost_stationary(sim, cast_at, 1.50, 5, pair, owner_age=.60)
        self.assertEqual(pressed, ["s", "s", "s", "s"])
        self.assertEqual(sum("lost_fallback=1" in line for line in logs), 2)
        self.assertEqual(sim.keys.direction_presses, [])

    def test_lost_stationary_needs_current_position_and_live_detection(self):
        for condition in ("stale", "different scope", "wrong capture", "expired", "dying",
                          "no dying class", "zero", "held", "moving", "turn since cast"):
            with self.subTest(condition=condition):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                if condition == "moving":
                    sim.keys.hold("left")
                if condition == "turn since cast":
                    sim.keys.ack = ("right", cast_at + .1)
                self._observe_group_keyframe(
                    sim, cast_at, .82, 2, None if condition == "zero" else (-46, 42),
                    owner_state="held" if condition == "held" else "lost_stationary", player_status="lost",
                    owner=SimpleNamespace(bbox=None, locked=False, predicted=True),
                    owner_age=.99 if condition == "expired" else .67,
                    observed_at=.55 if condition == "stale" else .79,
                    scope=("tomb-i", 2 if condition == "different scope" else 1),
                    snapshot_sequence=3 if condition == "wrong capture" else 2,
                    dying=16 if condition == "dying" else (), dying_supported=condition != "no dying class",
                )
                self.assertEqual(pressed, ["s"])

    def test_lost_stationary_single_uses_the_existing_bridge_allowance(self):
        for already_used in (False, True):
            with self.subTest(already_used=already_used):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
                logs = []
                sim.bot.log = logs.append
                if already_used:
                    self._observe_group_keyframe(sim, cast_at, .21, 2, 42, face="left")
                self._observe_lost_stationary(sim, cast_at, .61, 3, 42, owner_age=.61)
                self._observe_lost_stationary(sim, cast_at, .89, 4, 42, owner_age=.89)
                self.assertEqual(pressed, ["s", "s"])
                self.assertEqual(sum("evidence=single_bridge" in line for line in logs), 1)
                self.assertEqual(sum("lost_fallback=1" in line for line in logs), 0 if already_used else 1)
                self.assertEqual(sim.keys.direction_presses, [])

    def test_lost_stationary_zero_is_not_rearmed_by_later_detections(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
        self._observe_lost_stationary(sim, cast_at, .60, 2, (), owner_age=.60)
        self._observe_lost_stationary(sim, cast_at, .75, 3, (-46, 42), owner_age=.75)
        self.assertEqual(pressed, ["s"])

    def test_post_s_world_continuity_retains_targets_without_casting_on_old_boxes(self):
        for mode in ("fresh", "expired reference", "death"):
            with self.subTest(mode=mode):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0., hold=.0)
                box = sim.bot._vision["player"].bbox
                owner = SimpleNamespace(bbox=None, predicted=True, locked=True, last_confirmed_bbox=box,
                                        prediction_source="world", predicted_feet=(sim.player_x, sim.player_y + 56),
                                        world_prediction_age_s=.12, face="left", face_score=.94, face_margin=.22)
                bot = sim.bot
                bot._smart_burst_until = bot._smart_tap_t = cast_at + .08
                self._observe_group_keyframe(sim, cast_at, .09, 2, (), owner=owner, owner_state="world",
                                             owner_age=.09, continuity_at=0.,
                                             dying=42 if mode == "death" else ())
                self.assertEqual(pressed, ["s"])
                self.assertEqual(bot._symmetric_evidence.live, ())
                self.assertEqual(bot._symmetric_evidence.last_live_at, cast_at)
                self._observe_group_keyframe(sim, cast_at, .13, 3, (), owner=owner, owner_state="world",
                                             owner_age=.13, continuity_at=0.)
                self.assertEqual(pressed, ["s"])
                if mode == "expired reference":
                    self._observe_group_keyframe(sim, cast_at, .20, 4, (), owner=owner, owner_state="world",
                                                 owner_age=.20, continuity_at=0.)
                if mode == "fresh":
                    self.assertTrue(bot._symmetric_evidence.armed)
                    self._observe_group_keyframe(sim, cast_at, .16, 5, 42, owner=owner, owner_state="world",
                                                 owner_age=.16)
                    self.assertEqual(pressed, ["s", "s"])
                else:
                    self.assertFalse(bot._symmetric_evidence.armed)
                self.assertEqual(sim.keys.direction_presses, [])

    def test_group_world_single_repeats_once_only_with_fresh_live_match_and_facing(self):
        for outcome in ("matched", "cached pose", "stale", "dead", "opposite", "unmatched", "raw ack"):
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0., hold=0.)
                bot = sim.bot
                logs = []
                bot.log = logs.append
                self._observe_group_keyframe(sim, cast_at, .21, 2, 42, face="left")
                if outcome == "raw ack":
                    sim.keys.ack = ("right", cast_at + .25)
                self._observe_group_keyframe(sim, cast_at, .31, 3, (-46, 42),
                                             face=None if outcome == "raw ack" else "right")
                self.assertEqual(pressed, ["s", "s"])
                estimated_face = {"raw ack": None, "cached pose": None, "opposite": "left"}.get(outcome, "right")
                owner = SimpleNamespace(
                    bbox=None, locked=True, predicted=True, prediction_source="world",
                    last_confirmed_bbox=bot._vision["player"].bbox,
                    predicted_feet=(sim.player_x, sim.player_y + 56), world_prediction_age_s=.13,
                    face=estimated_face, face_score=.94, face_margin=.22,
                )
                result = self._observe_group_keyframe(
                    sim, cast_at, .44, 4, 68 if outcome == "unmatched" else 46,
                    observed_at=.15 if outcome == "stale" else None, same_capture=True,
                    dying=46 if outcome == "dead" else (),
                    owner=owner, owner_state="world", owner_age=.13,
                )
                can_cast = outcome in ("matched", "cached pose")
                expected = ["s", "s", bot.akey] if can_cast else ["s", "s"]
                self.assertEqual(pressed, expected)
                self.assertEqual(result["event"], "smart_attack" if can_cast else "smart_hold")

                if can_cast:
                    self.assertEqual(bot._symmetric_evidence.matched, tuple(sim.mob_boxes(46)))
                    owner.world_prediction_age_s = .36
                    self._observe_group_keyframe(sim, cast_at, .67, 5, 46,
                                                 owner=owner, owner_state="world", owner_age=.36)
                    self.assertEqual(pressed, expected)
                self.assertEqual(sum("evidence=group_world_single" in line for line in logs),
                                 int(can_cast))
                self.assertEqual(sim.keys.direction_presses, [])

    def test_world_estimate_after_nominal_limit_needs_extended_position_proof(self):
        for limit in (.55, .85):
            with self.subTest(limit=limit):
                sim, pressed, cast_at = self._start_symmetric_group_on_route(gap=0.)
                box = sim.bot._vision["player"].bbox
                owner = SimpleNamespace(bbox=None, locked=True, predicted=True, last_confirmed_bbox=box,
                                        prediction_source="world", predicted_feet=(sim.player_x, sim.player_y + 56),
                                        world_prediction_age_s=.76, world_prediction_limit_s=limit)
                self._observe_group_keyframe(sim, cast_at, .76, 2, (-46, 42), owner=owner,
                                             owner_state="world", owner_age=.76)
                self.assertEqual(pressed, ["s", "s"] if limit == .85 else ["s"])

    def test_post_s_world_estimate_recasts_only_with_fresh_evidence_and_without_movement(self):
        outcomes = ("fresh", "expired estimate", "old keyframe", "one target", "dying", "no proof", "moving")
        for outcome in outcomes:
            with self.subTest(outcome=outcome):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                pair = (-46, 42)
                last_confirmed = .25 if outcome == "expired estimate" else .32
                self._observe_group_keyframe(sim, cast_at, last_confirmed, 2, pair)
                player_box = sim.bot._vision["player"].bbox
                captured = .54 if outcome == "old keyframe" else .82
                estimate = SimpleNamespace(bbox=None, predicted=True, locked=True, last_confirmed_bbox=player_box,
                                           prediction_source="world", predicted_feet=(sim.player_x, sim.player_y + 56),
                                           world_prediction_age_s=None if outcome == "no proof" else .82 - last_confirmed)
                if outcome == "moving":
                    sim.keys.hold("left")
                self._observe_group_keyframe(sim, cast_at, .82, 3, 42 if outcome == "one target" else pair,
                                             observed_at=captured, owner=estimate, owner_state="world",
                                             owner_age=captured - last_confirmed, dying=42 if outcome == "dying" else ())
                self.assertEqual(pressed, ["s", "s"] if outcome == "fresh" else ["s"])
                self.assertEqual(sim.keys.direction_presses, ["left"] if outcome == "moving" else [])

    def test_post_s_does_not_start_a_turn_before_attack_is_due_after_target_switch(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .08
        sim.bot._smart_tap_t = cast_at + 1.50
        elapsed_frames = (.03, .13, .23, .33, .43, .53, .63, .73, .83, .93, 1.03, 1.13, 1.23, 1.33, 1.43, 1.48)
        for sequence, elapsed in enumerate(elapsed_frames, start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
        self.assertEqual(pressed, ["s"])
        self.assertEqual(sim.keys.direction_presses, [])

        self._observe_group_keyframe(sim, cast_at, 1.53, 18, -46)
        self.assertEqual(sim.keys.direction_presses, ["left"])
        self.assertEqual(pressed, ["s"])
        self._observe_group_keyframe(sim, cast_at, 1.63, 19, -46, face="left")
        self.assertEqual(pressed, ["s", sim.bot.akey])

    def test_post_s_one_empty_breaks_the_continuous_single_monster_vote(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        for sequence, (elapsed, targets) in enumerate(((.41, 42), (.53, 42), (.69, None), (.82, 42)), start=2):
            self._observe_group_keyframe(sim, cast_at, elapsed, sequence, targets, face="left")
        self.assertEqual(pressed, ["s", "s"])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_unconfirmed_owner_holds_two_seconds_and_waits_for_fresh_recovery(self):
        for name, options in (("missing", {"player_visible": False}),
                              ("predicted", {"predicted_player": True})):
            with self.subTest(owner=name):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()

                for elapsed in (.17, .46, .75, .82, 1.12, 1.90, 2.10):
                    result = sim.observe("right", (-46, 42), update_bot=True,
                                         span=cast_at + elapsed - sim.clock.now, **options)
                    self.assertEqual(result["event"], "smart_hold" if elapsed >= .82 else "smart_burst")

                for elapsed in (2.22, 2.45, 3.10):
                    result = sim.observe("right", None, update_bot=True,
                                         span=cast_at + elapsed - sim.clock.now, **options)
                    self.assertEqual(result["event"], "smart_wait_role")
                result = sim.observe("right", None, span=.04, captured_at=cast_at + 1.70, update_bot=True)
                self.assertEqual(result["event"], "smart_wait_role")
                self.assertEqual(pressed, ["s"])
                self.assertEqual(sim.keys.direction_presses, [])

                result = sim.observe("right", None, span=.04, update_bot=True)
                self.assertEqual(result["event"], "nav_horiz")
                self.assertEqual(sim.keys.direction_presses, ["right"])

    def test_subway_occlusion_uses_one_safe_horizontal_tap_after_two_seconds(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        bot = sim.bot
        bot._subway_recovery_terrain = {
            "source_pack": {"matches_installed": True},
            "minimap": {"mag": 4},
            "segments": [{"x1": 0, "y1": 198, "x2": 1000, "y2": 198}],
            "portals": [],
        }

        def obscured_at(elapsed, *, map_id="010003068", world_x=600.0, sample_age=0.0):
            at = cast_at + elapsed
            return sim.observe(
                "right", None, span=at - sim.clock.now, player_visible=False, update_bot=True,
                frame_data={"map_id": map_id,
                            "minimap_world_sample": (at - sample_age, world_x, 100.0)})

        obscured_at(.20)
        self.assertEqual(obscured_at(2.10)["event"], "smart_hold")
        self.assertEqual(obscured_at(2.21, sample_age=.3)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.33, map_id="010004134")["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.45, world_x=1010.0)["event"], "smart_wait_role")
        bot.dot.detect = lambda: (True, (sim.x, 100), .60, None)
        self.assertEqual(obscured_at(2.57)["event"], "smart_wait_role")
        self.assertEqual(pressed, ["s"])

        bot.dot.detect = lambda: (True, (sim.x, 100), .826, None)
        self.assertEqual(obscured_at(2.69)["event"], "smart_recover_role")
        self.assertEqual(pressed, ["s", "right"])
        self.assertEqual(obscured_at(3.70)["event"], "smart_wait_role")
        self.assertEqual(pressed, ["s", "right"])
        self.assertFalse(sim.keys.held)
        self.assertEqual(sim.observe("right", None, span=.10, update_bot=True)["event"], "nav_horiz")
        self.assertIsNone(bot._subway_recovery_deadline)

    def _start_tomb_route_lost_wait(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        terrain = {
            "map_id": "010004134", "source_pack": {"matches_installed": True},
            "minimap": {"mag": 4},
            "segments": [{"x1": 0, "y1": 195, "x2": 1000, "y2": 195}],
            "portals": [], "ladder_ropes": [],
        }
        bot = sim.bot
        bot.map_cfg = {"cw_map_id": terrain["map_id"], "jump_points": []}
        bot.layers = [{"waypoints": [(sim.x - 39, 100), (sim.x + 76, 100)]}]
        bot._route_recovery_terrain = terrain

        def obscured_at(elapsed, *, world_x=600., world_y=158., sampled_at=None, epoch=5, map_id="010004134"):
            stamp = cast_at + (elapsed if sampled_at is None else sampled_at)
            return sim.observe(
                "right", None, span=cast_at + elapsed - sim.clock.now,
                player_visible=False, update_bot=True,
                timing={"captured_mono": stamp, "capture_epoch": epoch},
                frame_data={"map_id": map_id, "minimap_world_sample": (stamp, world_x, world_y)})
        obscured_at(.20)
        return sim, pressed, obscured_at

    def test_tomb_occlusion_taps_toward_route_after_fresh_same_floor_proof(self):
        sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
        bot = sim.bot
        original_target = bot.tgt
        self.assertEqual(obscured_at(2.10)["event"], "smart_hold")
        self.assertEqual(obscured_at(2.21)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.30, sampled_at=2.21)["event"], "smart_wait_role")
        self.assertEqual(pressed, ["s"])
        self.assertEqual(obscured_at(2.36)["event"], "smart_recover_role")
        self.assertEqual(obscured_at(2.56)["event"], "smart_wait_role")
        self.assertEqual(pressed, ["s", "right"])
        self.assertEqual(bot.tgt, original_target)
        self.assertEqual(sim.observe("right", None, span=.10, update_bot=True)["event"], "nav_horiz")
        self.assertEqual(bot._route_recovery_attempts, 0)

    def test_tomb_route_recovery_uses_the_left_waypoint_over_the_longer_runway(self):
        sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
        sim.bot.tgt = (sim.x - 39, 100)
        self.assertEqual(obscured_at(2.21, world_x=350.)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.33, world_x=350.)["event"], "smart_recover_role")
        self.assertEqual(pressed, ["s", "left"])

    def test_tomb_route_recovery_cross_level_target_keeps_horizontal_motion(self):
        for nearby in (False, True):
            with self.subTest(nearby=nearby):
                sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
                bot = sim.bot
                x = sim.x if nearby else sim.x + 76
                bot.layers.append({"waypoints": [(x, 90)]})
                bot.tgt = (x, 90)
                bot._move_dir = "left"
                self.assertEqual(obscured_at(2.21)["event"], "smart_wait_role")
                self.assertEqual(obscured_at(2.35)["event"], "smart_recover_role")
                self.assertEqual(pressed, ["s", "left" if nearby else "right"])
                self.assertEqual(bot.tgt, (x, 90))

    def test_tomb_route_recovery_uses_safe_opposite_with_fresh_direction_proof(self):
        sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
        bot = sim.bot
        self.assertEqual(obscured_at(2.21)["event"], "smart_wait_role")
        bot._route_recovery_terrain["ladder_ropes"].append({"x": 640, "y1": 115, "y2": 195})
        self.assertEqual(obscured_at(2.33)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.46)["event"], "smart_recover_role")
        self.assertEqual(pressed, ["s", "left"])

    def test_tomb_route_recovery_retries_once_without_rearming_from_new_deadline(self):
        sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
        bot = sim.bot
        self.assertEqual(obscured_at(2.21)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(2.36)["event"], "smart_recover_role")
        self.assertEqual(obscured_at(3.25)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(3.32, sampled_at=3.25)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(3.40)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(3.54, sampled_at=3.40)["event"], "smart_wait_role")
        self.assertEqual(pressed, ["s", "right"])
        self.assertEqual(obscured_at(3.59)["event"], "smart_recover_role")
        self.assertEqual(pressed, ["s", "right", "right"])

        bot._smart_role_wait_deadline = sim.clock.now + .10
        self.assertEqual(obscured_at(4.60)["event"], "smart_wait_role")
        self.assertEqual(obscured_at(4.75)["event"], "smart_wait_role")
        stale = sim.clock.now - .30
        self.assertEqual(sim.observe("right", None, span=.04, captured_at=stale, update_bot=True)["event"],
                         "smart_wait_role")
        self.assertEqual(pressed, ["s", "right", "right"])
        self.assertEqual(bot._route_recovery_attempts, 2)
        self.assertEqual(sim.observe("right", None, span=.06, update_bot=True)["event"], "nav_horiz")
        self.assertEqual(bot._route_recovery_attempts, 0)

    def test_tomb_route_recovery_rejects_unproven_or_unsafe_motion(self):
        for case in ("cliff", "rope", "portal", "jump point", "stale", "moving", "held",
                     "new stream", "wrong map", "no topology", "buff", "board jump"):
            with self.subTest(case=case):
                sim, pressed, obscured_at = self._start_tomb_route_lost_wait()
                bot = sim.bot
                terrain = bot._route_recovery_terrain
                self.assertEqual(obscured_at(2.21)["event"], "smart_wait_role")
                sample = {}
                if case == "cliff":
                    terrain["segments"][0].update(x1=570, x2=630)
                elif case == "rope":
                    terrain["ladder_ropes"].append({"x": 600, "y1": 115, "y2": 195})
                elif case == "portal":
                    terrain["portals"].append({"x": 600, "y": 195, "type": 2})
                elif case == "jump point":
                    bot.map_cfg["jump_points"] = [{"x": sim.x, "y": 100}]
                elif case == "stale":
                    sample["sampled_at"] = 2.
                elif case == "moving":
                    sample["world_y"] = 170.
                elif case == "held":
                    sim.keys.hold("up")
                elif case == "new stream":
                    sample["epoch"] = 6
                elif case == "wrong map":
                    sample["map_id"] = "010004135"
                elif case == "no topology":
                    terrain.pop("ladder_ropes")
                elif case == "buff":
                    bot._buff_cast_until = sim.clock.now + 1.
                else:
                    sim.keys.board_pending.append((sim.clock.now + 1., "alt", True))
                wanted = "buff_cast" if case == "buff" else "smart_wait_role"
                self.assertEqual(obscured_at(2.31, **sample)["event"], wanted)
                self.assertEqual(pressed, ["s"])

    def test_post_s_confirmed_owner_resumes_patrol_when_fresh_observations_remain_empty(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        for elapsed in (.17, .46, .75, .82):
            sim.observe("right", None, span=cast_at + elapsed - sim.clock.now, update_bot=True)
        self.assertEqual(pressed, ["s"])
        self.assertEqual(sim.keys.direction_presses, [])

        for elapsed in (.86, .90, .95, 1.00):
            result = sim.observe("right", None, span=cast_at + elapsed - sim.clock.now, update_bot=True)
            if result["event"] == "nav_horiz":
                break
        else:
            self.fail("Confirmed empty observations did not hand control back to the route")
        self.assertEqual(pressed, ["s"])
        self.assertEqual(sim.keys.direction_presses, ["right"])

    def test_post_s_keeps_s_for_brief_opposite_single_without_turning(self):
        sim, pressed, cast_at = self._start_symmetric_group_on_route()
        self._observe_group_keyframe(sim, cast_at, .69, 2, (-46, 42))
        for sequence, elapsed in enumerate((.72, .76, .82), start=3):
            result = self._observe_group_keyframe(sim, cast_at, elapsed, sequence, -46)
        self.assertEqual(result["event"], "smart_attack")
        self.assertEqual(pressed, ["s", "s"])
        self.assertEqual(sim.keys.direction_presses, [])

    def test_post_s_keeps_attack_cadence_for_fresh_s_and_forward_a(self):
        for offsets, expected in (((-46, 42), "s"), (42, "a"), (9, "a")):
            with self.subTest(offsets=offsets):
                sim, pressed, cast_at = self._start_symmetric_group_on_route()
                for sequence, elapsed in enumerate((.03, .13, .23, .33, .43, .53, .63, .73, .83), start=2):
                    self._observe_group_keyframe(sim, cast_at, elapsed, sequence, offsets)
                self.assertEqual(pressed, ["s", expected])
                self.assertEqual(sim.keys.direction_presses, [])

    def test_symmetric_group_single_target_override_applies_only_to_verified_tomb_maps(self):
        tomb_ids = ("010004134", "010004135", "010004136")
        cases = [(tomb_id, True, "s") for tomb_id in tomb_ids]
        cases.extend(((None, True, "a"), ("010003061", True, "a"), (tomb_ids[0], False, "a")))
        for map_id, symmetric, expected in cases:
            with self.subTest(map_id=map_id, symmetric=symmetric):
                sim = Simulation(9345)
                bot = sim.bot
                bot.set_attack_pattern("group", .1, .2)
                bot.set_group_attack_key("s", symmetric_key="s" if symmetric else "")
                bot.cfg = {"group_min_targets_by_map": dict.fromkeys(tomb_ids, 1)}
                bot.current_map = "[010004134] Remains <Tomb> I"
                bot.SMART_ATTACK_TIMES = 1
                bot.wps = []
                bot.sub_st = None
                bot.kc.tick_flush = lambda: None
                pressed = []
                sim.keys.tap = pressed.append
                self._observe_group_keyframe(sim, sim.clock.now, .0, 1, 42, map_id=map_id)
                self.assertEqual(pressed, [expected])
                self.assertEqual(sim.keys.direction_presses, [])

    def _start_directional_group_fallback(self, *, group_key="s"):
        sim = Simulation(9342)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key(group_key)
        bot.SMART_ATTACK_TIMES = 1
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .08
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = 0.0
        bot.SMART_HOLD_MIN = bot.SMART_HOLD_MAX = .12
        pressed = []
        sim.keys.tap = pressed.append
        sim.observe(None, 46)
        sim.observe("right", 46, span=.10)
        self.assertEqual(pressed, [bot.akey])
        self.assertEqual(sim.keys.direction_presses, ["right"])
        return sim, pressed

    def test_directional_group_fallback_does_not_reverse_at_center_jitter(self):
        sim, pressed = self._start_directional_group_fallback()
        for offset in (-10, 10, -10, 10):
            sim.observe("right", offset, span=.60)
        self.assertEqual(pressed, [sim.bot.akey] * 5)
        self.assertEqual(sim.keys.direction_presses, ["right"])

    def test_directional_group_fallback_prefers_eligible_current_side(self):
        sim, pressed = self._start_directional_group_fallback(group_key=None)
        sim.observe("right", (-29, 54), span=.60)
        self.assertEqual(pressed, [sim.bot.akey, sim.bot.akey])
        self.assertEqual(sim.keys.direction_presses, ["right"])

    def test_directional_group_fallback_turns_for_a_sustained_opposite_only_target(self):
        sim, pressed = self._start_directional_group_fallback()
        previous_attack = sim.clock.now
        for elapsed in (.10, .25, .36):
            sim.observe("right", -46, span=previous_attack + elapsed - sim.clock.now)
            self.assertEqual(pressed, [sim.bot.akey])
            self.assertEqual(sim.keys.direction_presses, ["right"])

        for _ in range(12):
            sim.observe("right", -46, span=.05)
            if len(sim.keys.direction_presses) > 1:
                break
        self.assertEqual(sim.keys.direction_presses, ["right", "left"])
        self.assertEqual(pressed, [sim.bot.akey])

        sim.observe("left", -46, span=.10)
        self.assertEqual(pressed, [sim.bot.akey, sim.bot.akey])

    def test_due_buff_waits_for_attack_and_route_jump(self):
        sim = Simulation(9225)
        bot = sim.bot
        bot.set_buffs([{"key": "f8", "interval": 360}])
        keys = []
        sim.keys.tap = keys.append
        bot._check_buffs()
        self.assertFalse(keys)

        bot.buffs[0]["next_time"] = sim.clock.now
        bot._smart_burst_until = sim.clock.now + .2
        bot._check_buffs()
        self.assertFalse(keys)
        sim.advance(.25)
        bot._jp_seq = {"phase": 1}
        bot._check_buffs()
        self.assertFalse(keys)
        bot._jp_seq = None
        bot._check_buffs()
        self.assertEqual(keys, ["f8"])

    def test_group_count_excludes_predicted_and_outside_monsters(self):
        for kind in ("horizontal", "below_box", "above_box", "predicted"):
            with self.subTest(kind=kind):
                sim = Simulation(9221)
                bot = sim.bot
                bot.set_attack_pattern("group", .1, .2)
                bot.set_group_attack_key("f3")
                offset = sim.sign * sim.mob_offset
                sim.observe(sim.side, None)
                player = bot._vision["player"].bbox
                left, top, right, bottom = attack_box_bounds(player, bot.attack_range_px, bot.attack_box_h)
                width, height = sim.mob_width, 44
                x = sim.player_x + offset - width // 2
                y = sim.player_y + 6
                valid = (.98, x, y, width, height)
                if kind == "horizontal":
                    x = (left - 1 if sim.sign < 0 else right + 1) - width / 2
                elif kind == "below_box":
                    y = bottom - height / 2 + 1
                elif kind == "above_box":
                    y = top - height / 2 - 1
                ignored = (.97, x, y, width, height)
                if kind == "predicted":
                    ignored += ("pred",)
                bot._vision["monsters"] = [valid, ignored]
                pressed = []
                sim.keys.tap = pressed.append
                bot._smart_turn_for_attack = lambda *_: True
                bot._smart_attack_tick()
                self.assertEqual(pressed, [bot.akey])

    def test_group_counts_the_entire_red_box_across_sides_and_floors(self):
        for include_lower in (False, True):
            with self.subTest(include_lower=include_lower):
                sim = Simulation(9230)
                bot = sim.bot
                bot.set_attack_pattern("group", .1, .2)
                bot.set_group_attack_key("f3")
                bot.attack_box_h = 110
                sim.observe(sim.side, None)
                player = bot._vision["player"].bbox
                cx = sim.player_x
                _, top, _, bottom = attack_box_bounds(player, bot.attack_range_px, bot.attack_box_h)
                left_upper = (.96, cx - 45, top - 10, 20, 20)
                right_upper = (.96, cx + 20, top - 9, 20, 20)
                right_lower = (.96, cx + 20, bottom - 10, 20, 20)
                outside_top = (.96, cx - 10, top - 11, 20, 20)
                outside_bottom = (.96, cx - 10, bottom - 9, 20, 20)
                self.assertFalse(bot._same_layer(player, left_upper))
                self.assertFalse(bot._same_layer(player, right_upper))
                second = right_lower if include_lower else right_upper
                bot._vision["monsters"] = [left_upper, second, outside_top, outside_bottom]
                self.assertEqual(bot._group_mobs_in_box(player), [left_upper, second])
                self.assertTrue(bot._monster_in_box())
                pressed = []
                sim.keys.tap = pressed.append
                bot._smart_turn_for_attack = lambda *_: True
                bot._smart_attack_tick()
                self.assertEqual(pressed, ["f3"])

    def test_custom_y_is_total_height_centered_on_the_character(self):
        bot = Simulation(9231).bot
        bot.attack_box_y_custom = True
        bot.attack_box_h = 190
        player = (300, 220, 40, 50)
        self.assertEqual(attack_box_bounds(player, 280, 190), (40, 150, 600, 340))
        for y, expected in ((149, False), (150, True), (340, True), (341, False)):
            with self.subTest(y=y):
                self.assertEqual(bot._box_y_ok((.99, 318, y - 10, 18, 20), player), expected)

    def test_unbound_group_falls_back_and_empty_box_does_not_attack(self):
        sim = Simulation(9222)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key(None)
        bot._smart_turn_for_attack = lambda *_: True
        pressed = []
        sim.keys.tap = pressed.append
        edge = sim.sign * (bot.attack_range_px + 1)
        sim.observe(sim.side, (edge, edge + sim.sign * 8))
        self.assertFalse(pressed)
        offset = sim.sign * sim.mob_offset
        sim.observe(sim.side, (offset, offset + sim.sign * 8), span=.05)
        self.assertEqual(pressed, [bot.akey])

    def test_group_uses_the_fresh_count_after_turning(self):
        sim = Simulation(9223)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("f3")
        bot.SMART_TURN_HOLD_MIN = bot.SMART_TURN_HOLD_MAX = .16
        pressed = []
        sim.keys.tap = pressed.append
        offset = sim.sign * sim.mob_offset
        sim.observe(other(sim.side), (offset, offset + sim.sign * 10))
        self.assertFalse(pressed)
        sim.observe(sim.side, offset, span=.18)
        self.assertEqual(pressed, [bot.akey])

    def test_brief_monster_miss_does_not_restart_a_pending_turn(self):
        sim = Simulation(9168)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .16
        sim.keys.ack = (other(sim.side), sim.clock.now - .3)
        offset = sim.sign * sim.mob_offset
        sim.observe(None, offset)

        self.assertIn(sim.side, sim.keys.held)
        sim.observe(None, None, span=.09)
        self.assertIn(sim.side, sim.keys.held)
        self.assertFalse(sim.keys.board_commands)
        sim.observe(sim.side, offset, span=.09)
        self.assertEqual(len(sim.keys.board_commands), 1)
        self.assertEqual(len(sim.keys.direction_presses), 1)

    def test_an_out_of_range_monster_does_not_interrupt_a_pending_turn(self):
        sim = Simulation(9171)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .16
        offset = sim.sign * sim.mob_offset
        outside = sim.sign * (2 * sim.bot.attack_range_px + 40)
        sim.observe(other(sim.side), offset)
        turn = sim.bot._smart_turn_request

        sim.observe(None, outside, span=.09)
        self.assertIn(sim.side, sim.keys.held)
        self.assertEqual(sim.bot._smart_turn_request, turn)
        self.assertFalse(sim.keys.board_commands)
        sim.observe(sim.side, offset, span=.09)
        self.assertEqual(len(sim.keys.board_commands), 1)
        self.assertEqual(sim.keys.direction_presses, [sim.side])

    def test_configured_single_interval_survives_a_target_switch(self):
        sim = Simulation(9181)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        bot.normal_attack_interval = (.55, .55)
        tap = sim.keys.tap

        def tap_and_report_release(key):
            tap(key)
            return sim.clock.now + .14

        sim.keys.tap = tap_and_report_release
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset)
        sim.observe(sim.side, offset, span=.17)
        first_attack_at = sim.clock.now
        self.assertEqual(sim.keys.attacks, [sim.side])
        self.assertAlmostEqual(bot._normal_next_single_attack_at, first_attack_at + .55)

        sim.observe(sim.side, -offset, span=.11)
        self.assertEqual(sim.keys.direction_presses, [sim.side])
        self.assertAlmostEqual(bot._normal_turn_attack_until, first_attack_at + .35)
        # Freeing the normal slot still cannot interrupt the committed turn guard.
        bot._smart_burst_until = bot._smart_tap_t = 0.
        sim.observe(sim.side, -offset, span=.22)
        self.assertEqual(sim.keys.direction_presses, [sim.side])
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.observe(sim.side, -offset, span=.03)
        self.assertEqual(sim.keys.direction_presses, [sim.side, other(sim.side)])
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.observe(other(sim.side), -offset, span=.15)
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.observe(other(sim.side), -offset, span=.05)
        self.assertEqual(sim.keys.attacks, [sim.side, other(sim.side)])

    @staticmethod
    def _unstable_pose_recheck_sim():
        sim = Simulation(9186)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        bot.normal_attack_interval = (.22, .22)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .08
        tap = sim.keys.tap

        def tap_and_report_release(key):
            tap(key)
            return sim.clock.now + .12

        sim.keys.tap = tap_and_report_release
        return sim

    @staticmethod
    def _observe_recheck_target(sim, sequence, *, span=.25, face=None, epoch=1, fresh=True,
                                dying=False, offset=None):
        now = sim.clock.now + span
        player = SimpleNamespace(bbox=(sim.player_x - 13, sim.player_y, 26, 56), role_identity="owner",
                                 locked=True, predicted=False, face=face, face_score=.94, face_margin=.22)
        offset = sim.sign * 42 if offset is None else offset
        start = now if fresh else now - .30
        timing = {"capture_epoch": epoch, "capture_sequence": sequence, "captured_mono": start}
        packet = {
            "capture_epoch": epoch, "capture_sequence": sequence, "captured_mono": start, "capture_ts": start,
            "map_id": "map", "position_source": "confirmed", "owner_bbox": player.bbox, "owner_age_s": 0.,
            "dying_supported": True, "live_mobs": sim.mob_boxes(offset),
            "dying_mobs": sim.mob_boxes(offset) if dying else (),
        }
        return sim.observe(face, offset, span=span, captured_at=start, timing=timing,
                           frame_data={"map_id": "map", "player": player, "directional_observation": packet})

    def test_four_fresh_ack_only_attacks_request_one_same_side_recheck(self):
        sim = self._unstable_pose_recheck_sim()
        step = self._observe_recheck_target
        step(sim, 1)
        step(sim, 2, span=.13)
        for sequence in range(3, 6):
            step(sim, sequence)
        self.assertEqual(sim.keys.attacks, [sim.side] * 4)
        self.assertEqual(sim.keys.direction_presses, [sim.side])
        logs = []
        sim.bot.log = logs.append

        step(sim, 6, span=.12)
        self.assertEqual(sim.keys.direction_presses, [sim.side])
        step(sim, 7, span=.14)
        self.assertEqual(sim.keys.direction_presses, [sim.side, sim.side])
        self.assertEqual(sim.keys.attacks, [sim.side] * 4)
        step(sim, 8, span=.13)
        for sequence in range(9, 19):
            step(sim, sequence)
        self.assertGreater(len(sim.keys.attacks), 8)
        self.assertEqual(sim.keys.direction_presses, [sim.side, sim.side])
        lifecycle = self._turn_lifecycle_records(logs)
        self.assertEqual(sum(row["event"] == "submitted" and row.get("recheck") == "1"
                             for row in lifecycle), 1)
        self.assertTrue(any(row["event"] == "verified" and row.get("recheck") == "1"
                            and row.get("turn_proof") == "ack_hold" for row in lifecycle))

        sim.bot._smart_exit("test encounter cleared")
        self.assertIsNone(sim.bot._normal_turn_recheck)

    def test_unacknowledged_same_side_recheck_does_not_add_another_press(self):
        sim = self._unstable_pose_recheck_sim()
        step = self._observe_recheck_target
        step(sim, 1)
        step(sim, 2, span=.13)
        for sequence in range(3, 6):
            step(sim, sequence)
        sim.keys.auto_ack = False
        for sequence in range(6, 18):
            step(sim, sequence)
        self.assertGreater(len(sim.keys.attacks), 4)
        self.assertEqual(sim.keys.direction_presses, [sim.side, sim.side])

    def test_recheck_scope_and_matching_evidence_do_not_allow_unproved_targets(self):
        scenarios = ("reliable_pose", "duplicate_frame", "death_overlap", "new_capture",
                     "two_live_boxes", "side_edge")
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                sim = self._unstable_pose_recheck_sim()
                step = self._observe_recheck_target
                step(sim, 1)
                step(sim, 2, span=.13)
                for sequence in range(3, 6):
                    step(sim, sequence)
                self.assertEqual(len(sim.keys.attacks), 4)
                options = {}
                if scenario == "reliable_pose":
                    options["face"] = sim.side
                elif scenario == "death_overlap":
                    options["dying"] = True
                elif scenario == "new_capture":
                    options["epoch"] = 2
                elif scenario == "two_live_boxes":
                    options["offset"] = (sim.sign * 42, sim.sign * 58)
                elif scenario == "side_edge":
                    options["offset"] = sim.sign * 3
                step(sim, 5 if scenario == "duplicate_frame" else 6, **options)
                self.assertEqual(sim.keys.direction_presses, [sim.side])

    @staticmethod
    def _turn_lifecycle_records(messages):
        return [dict(re.findall(r"(\w+)=([^ ]+)", line)) for line in messages
                if line.startswith("[打怪诊断] 转身请求 ")]

    def test_turn_lifecycle_records_real_ack_and_first_qualified_frame_once(self):
        sim = Simulation(9173)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .12
        sim.keys.auto_ack = False
        messages = []
        bot.log = messages.append
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset)
        sim.advance(.02)
        sim.keys.ack = (sim.side, sim.clock.now)
        sim.keys.turn_ack = (999, *sim.keys.ack)
        sim.observe(sim.side, offset, span=.025)
        self.assertEqual([row["event"] for row in self._turn_lifecycle_records(messages)], ["submitted"])

        sim.advance(.008)
        actual_ack_at = sim.clock.now
        sim.keys.ack = (sim.side, actual_ack_at)
        sim.keys.turn_ack = (1, *sim.keys.ack)
        sim.observe(sim.side, offset, span=.07, captured_at=actual_ack_at + .02, timing={"capture_sequence": 2})
        self.assertEqual([row["event"] for row in self._turn_lifecycle_records(messages)], ["submitted", "ack"])
        sim.observe(sim.side, offset, span=.06, timing={"capture_sequence": 3})
        sim.observe(sim.side, offset, span=.02, timing={"capture_sequence": 4})
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([r["event"] for r in rows],
                         ["submitted", "ack", "first_post_ack_frame", "release_requested", "verified"])
        self.assertEqual({r["request_id"] for r in rows}, {"1"})
        self.assertAlmostEqual(float(rows[1]["monotonic_s"]), actual_ack_at, places=5)
        self.assertEqual(rows[2]["frame"], "3")
        self.assertEqual(rows[4]["matched_ack"], "1")
        self.assertEqual(rows[3]["event"], "release_requested")
        self.assertEqual(rows[2]["strong_pose"], "1")
        self.assertEqual(rows[2]["face_score"], "0.940")
        self.assertEqual(rows[2]["face_margin"], "0.220")
        self.assertEqual(rows[4]["turn_proof"], "pose")
        self.assertEqual(sim.keys.attacks, [sim.side])

    def test_turn_trace_survives_role_pause_and_does_not_log_release_twice(self):
        sim = Simulation(9197)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .12
        messages = []
        bot.log = messages.append
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset)
        sim.observe(None, offset, span=.13, predicted_player=True)
        sim.observe(None, offset, span=.10, predicted_player=True)
        sim.observe(sim.side, offset, span=.12)
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([r["event"] for r in rows],
                         ["submitted", "ack", "release_requested", "first_post_ack_frame", "verified"])
        self.assertEqual({r["request_id"] for r in rows}, {"1"})
        self.assertEqual(rows[2]["reason"], "role_unconfirmed")
        self.assertEqual(rows[2]["hold_completed"], "1")
        self.assertEqual(sim.keys.direction_presses, [sim.side])

    def test_turn_replacement_and_timeout_close_the_correct_request(self):
        sim = Simulation(9346)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        sim.keys.auto_ack = False
        messages = []
        bot.log = messages.append
        sim.observe("left", 46)
        sim.observe("right", -46, span=.08)
        sim.observe("right", -46, span=.68)
        rows = self._turn_lifecycle_records(messages)
        self.assertEqual([(r["request_id"], r["reason"]) for r in rows if r["event"] == "cancelled"],
                         [("1", "target_direction_changed"), ("2", "turn_timeout")])
        self.assertEqual([r["request_id"] for r in rows if r["event"] == "release_requested"], ["1", "2"])
        self.assertFalse(any(r["event"] == "ack" for r in rows))

    def test_normal_short_turn_still_waits_for_a_fresh_post_ack_frame(self):
        sim = Simulation(9173)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset)
        requested_at, hold = bot._smart_turn_request
        self.assertGreaterEqual(hold, .07)
        self.assertLessEqual(hold, .13)

        sim.observe(sim.side, offset, span=.05)
        self.assertFalse(sim.keys.attacks)
        sim.observe(sim.side, offset, span=.024, captured_at=requested_at + .02)
        self.assertFalse(sim.keys.attacks)
        sim.observe(sim.side, offset, span=.008)
        self.assertEqual(sim.keys.attacks, [sim.side])
        self.assertFalse(sim.keys.held & HORIZONTAL)

    def test_normal_turn_can_finish_at_minimum_with_fresh_reliable_pose_after_ack(self):
        cases = ("confirmed", "unknown", "opposite", "weak", "stale", "unacknowledged", "jump pattern")
        for condition in cases:
            with self.subTest(condition=condition):
                sim = Simulation(9173)
                bot = sim.bot
                bot.set_attack_pattern("jump" if condition == "jump pattern" else "normal", .12, .21)
                bot.SMART_ATTACK_TIMES = 1
                bot.SMART_NORMAL_TURN_HOLD_MIN = .10
                offset = sim.sign * 42
                sim.observe(other(sim.side), offset)
                requested_at, _ = bot._smart_turn_request
                bot._smart_turn_request = (requested_at, .20)
                sim.observe(sim.side, offset, span=.09)
                self.assertFalse(sim.keys.attacks)
                self.assertIn(sim.side, sim.keys.held)

                facing = sim.side
                if condition == "unknown":
                    facing = None
                elif condition == "opposite":
                    facing = other(sim.side)
                elif condition == "unacknowledged":
                    sim.keys.ack = (other(sim.side), requested_at)
                frame_data = None
                if condition == "weak":
                    weak_owner = SimpleNamespace(**vars(bot._vision["player"]))
                    weak_owner.face_score = .44
                    frame_data = {"player": weak_owner}
                captured_at = requested_at + .02 if condition == "stale" else None
                sim.observe(facing, offset, span=.02, captured_at=captured_at, frame_data=frame_data)

                if condition == "confirmed":
                    self.assertEqual(sim.keys.attacks, [sim.side])
                    self.assertFalse(sim.keys.held & HORIZONTAL)
                else:
                    self.assertFalse(sim.keys.attacks)
                    self.assertIn(sim.side, sim.keys.held)
                    if condition == "unacknowledged":
                        sim.keys.ack = (sim.side, sim.clock.now)
                    sim.observe(sim.side, offset, span=.22)
                    self.assertEqual(sim.keys.attacks, [sim.side])

    def test_normal_reentry_reuses_only_the_verified_turn_at_the_same_position(self):
        outcomes = ("same pose", "same world", "new ack", "stale frame", "opposite pose",
                    "opposite input", "crossed", "new map", "moved", "moved in world", "expired")
        for outcome in outcomes:
            with self.subTest(outcome=outcome):
                sim = Simulation(9193)
                bot = sim.bot
                bot.set_attack_pattern("normal", .12, .21)
                bot.SMART_ATTACK_TIMES = 1
                bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
                offset = sim.sign * 42
                sim.observe(other(sim.side), offset)
                ack_at = sim.keys.ack[1]
                pose_data = {"map_id": "map"}
                if outcome in ("same world", "moved in world"):
                    pose_data["minimap_world_sample"] = (sim.clock.now + .12, 100, 200)
                sim.observe(sim.side, offset, span=.12, frame_data=pose_data)
                self.assertEqual(sim.keys.attacks, [sim.side])
                bot._smart_exit(None)

                elapsed = .90 if outcome == "expired" else .38
                facing = sim.side
                new_pose_data = {"map_id": "different" if outcome == "new map" else "map"}
                if outcome in ("same world", "moved in world"):
                    world_x = 102 if outcome == "same world" else 160
                    new_pose_data["minimap_world_sample"] = (sim.clock.now + elapsed, world_x, 200)
                    facing = None
                if outcome == "new ack":
                    sim.keys.ack = (sim.side, sim.clock.now + .25)
                if outcome == "opposite input":
                    sim.keys.held.add(other(sim.side))
                if outcome == "opposite pose":
                    facing = other(sim.side)
                if outcome == "crossed":
                    offset = -offset
                if outcome in ("same world", "moved"):
                    sim.player_x += 40
                captured_at = ack_at + .01 if outcome == "stale frame" else None
                sim.observe(facing, offset, span=elapsed, captured_at=captured_at, frame_data=new_pose_data)

                ready = outcome in ("same pose", "same world")
                self.assertEqual(sim.keys.attacks, [sim.side] * (2 if ready else 1))
                self.assertEqual(sim.keys.direction_presses, [sim.side] if ready else [
                    sim.side, other(sim.side) if outcome == "crossed" else sim.side,
                ])

    def test_normal_turn_pauses_on_brief_occlusion_until_a_verified_frame(self):
        for acked in (False, True):
            with self.subTest(acked=acked):
                sim = Simulation(9195)
                bot = sim.bot
                bot.set_attack_pattern("normal", .12, .21)
                sim.keys.auto_ack = False
                offset = sim.sign * 42
                sim.observe(other(sim.side), offset)
                requested_at, _ = bot._smart_turn_request
                sim.advance(.245)
                if acked:
                    sim.keys.ack = (sim.side, sim.clock.now)

                sim.observe(None, offset, span=.02, predicted_player=True)
                self.assertFalse(sim.keys.held & HORIZONTAL)
                self.assertFalse(sim.keys.attacks)
                self.assertEqual(bot._smart_released_turn is not None, acked)

                sim.observe(sim.side, offset, span=.05, captured_at=requested_at + .265)
                self.assertFalse(sim.keys.attacks)
                self.assertEqual(sim.keys.held & HORIZONTAL, set() if acked else {sim.side})

                sim.observe(sim.side, offset, span=.025)
                self.assertEqual(sim.keys.attacks, [sim.side] if acked else [])
                self.assertEqual(sim.keys.direction_presses, [sim.side] * (1 if acked else 2))

    def test_completed_normal_turn_survives_388_ms_of_role_occlusion(self):
        outcomes = ("fresh", "stale then fresh", "same world", "expired", "new ack", "opposite pose",
                    "opposite input", "new map", "new epoch", "moved", "moved in world", "crossed")
        for outcome in outcomes:
            with self.subTest(outcome=outcome):
                sim = Simulation(9197)
                bot = sim.bot
                bot.set_attack_pattern("normal", .12, .21)
                bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .12
                offset = sim.sign * 42
                data = {"map_id": "map", "timing": {"capture_epoch": 1}}
                if outcome in ("same world", "moved in world"):
                    data["minimap_world_sample"] = (sim.clock.now, 100, 200)
                sim.observe(other(sim.side), offset, frame_data=data)

                sim.observe(None, offset, span=.13, predicted_player=True)
                released = bot._smart_released_turn
                self.assertTrue(released and released[2])
                self.assertFalse(sim.keys.held & HORIZONTAL)
                sim.observe(None, offset, span=.37, predicted_player=True)
                self.assertEqual(bot._smart_released_turn, released)
                self.assertFalse(sim.keys.held & HORIZONTAL)
                self.assertFalse(sim.keys.attacks)

                resume_after = .235 if outcome == "expired" else .018
                data = {"map_id": "other" if outcome == "new map" else "map",
                        "timing": {"capture_epoch": 2 if outcome == "new epoch" else 1}}
                if outcome in ("same world", "moved in world"):
                    world_x = 103 if outcome == "same world" else 161
                    data["minimap_world_sample"] = (sim.clock.now + resume_after, world_x, 200)
                if outcome == "new ack":
                    sim.keys.ack = (sim.side, sim.clock.now - .10)
                if outcome == "opposite input":
                    sim.keys.held.add(other(sim.side))
                if outcome in ("same world", "moved"):
                    sim.player_x += 60
                if outcome == "fresh":
                    sim.player_x += sim.sign * 15
                facing = other(sim.side) if outcome == "opposite pose" else None
                if outcome == "crossed":
                    offset = -offset

                stale = sim.clock.now - .26 if outcome == "stale then fresh" else None
                sim.observe(facing, offset, span=resume_after, captured_at=stale, frame_data=data)
                if outcome == "stale then fresh":
                    self.assertFalse(sim.keys.attacks)
                    self.assertEqual(sim.keys.direction_presses, [sim.side])
                    sim.observe(None, offset, span=.024, frame_data=data)

                ready = outcome in ("fresh", "stale then fresh", "same world")
                self.assertEqual(sim.keys.attacks, [sim.side] if ready else [])
                self.assertEqual(sim.keys.direction_presses, [sim.side] if ready else [
                    sim.side, other(sim.side) if outcome == "crossed" else sim.side,
                ])

    def test_388_ms_role_occlusion_does_not_complete_a_short_normal_turn(self):
        sim = Simulation(9198)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .12
        offset = sim.sign * 42
        logs = []
        bot.log = logs.append
        sim.observe(other(sim.side), offset)
        sim.observe(None, offset, span=.09, predicted_player=True, frame_data={
            "role_estimate_diagnostic": SimpleNamespace(reason="held", world_blocker="world_missing",
                                                       stationary_blocker="movement_input"),
            "directional_observation": {},
        })
        self.assertFalse(bot._smart_released_turn[2])
        self.assertFalse(sim.keys.held & HORIZONTAL)
        self.assertTrue(any("blocker=role_unconfirmed" in line
                            and "estimate_reason=held world_blocker=world_missing stationary_blocker=movement_input" in line
                            and "directional_observation=1 released_turn=incomplete" in line for line in logs))

        sim.observe(None, offset, span=.388)
        self.assertFalse(sim.keys.attacks)
        self.assertEqual(sim.keys.direction_presses, [sim.side, sim.side])

    def test_directional_attack_does_not_step_away_from_a_touching_monster(self):
        for side, offset in (("left", -12), ("right", 12)):
            with self.subTest(side=side):
                sim = Simulation(9175)
                bot = sim.bot
                bot.set_attack_pattern("normal", .12, .21)
                bot.SMART_ATTACK_TIMES = 1
                bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10

                sim.observe(side, offset)
                sim.observe(side, offset, span=.17)

                self.assertEqual(sim.keys.attacks, [side])
                self.assertNotIn(other(side), sim.keys.direction_presses)
                self.assertFalse(sim.keys.held & HORIZONTAL)

    def test_hp_drop_does_not_walk_back_but_still_adds_configured_attacks(self):
        sim = Simulation(9176)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .10
        bot.hp_attack_on = True
        bot.hp_attack_times = 2
        bot.notify_hp_drop()

        self.assertIsNone(sim.observe(sim.side, None))
        self.assertEqual(sim.keys.direction_presses, [])
        self.assertEqual(sim.keys.attacks, [])

        offset = sim.sign * 12
        sim.observe(sim.side, offset, span=.05)
        sim.observe(sim.side, offset, span=.17)

        self.assertEqual(sim.keys.attacks, [sim.side])
        self.assertEqual(len(sim.keys.pending_burst), 2)
        self.assertNotIn(other(sim.side), sim.keys.direction_presses)

    def test_configured_hp_key_only_replaces_extra_taps(self):
        sim = Simulation(9177)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 2
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = .25
        bot.hp_attack_on = True
        bot.hp_attack_times = 2
        bot.hp_attack_key = "f4"
        bot.notify_hp_drop()
        events, logs = [], []
        bot.kc.tap = lambda key: events.append((key, 0.0))
        bot.kc.commit_taps = lambda key, delays: events.extend((key, delay) for delay in delays)
        bot.log = logs.append
        mob = (None, 180, 70, 45, 30)
        bot._submit_smart_attack(sim.clock.now, mob, None, "", 1)
        self.assertEqual([key for key, _ in events], [bot._cur_attack_key, bot._cur_attack_key, "f4", "f4"])
        for (_, delay), expected in zip(events, (0., .45, .90, 1.35)):
            self.assertAlmostEqual(delay, expected)
        self.assertAlmostEqual(bot._smart_burst_tap_end, sim.clock.now + 1.55)
        self.assertTrue(any("掉血补按键 2 次 key=F4" in line for line in logs))
        self.assertTrue(any("提交攻击 2 次" in line for line in logs))
        events.clear()
        bot._submit_smart_attack(sim.clock.now, mob, None, "", 1)
        self.assertEqual([key for key, _ in events], [bot._cur_attack_key, bot._cur_attack_key])

    def test_custom_hp_key_after_host_jump_is_an_ordinary_tap(self):
        sim = Simulation(9178)
        bot = sim.bot
        bot.set_attack_pattern("jump", .15, .15)
        bot.SMART_ATTACK_TIMES = 1
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = .25
        bot.hp_attack_key = bot.akey
        jumps, followups = [], []

        def queue_jump(steps):
            jumps.extend(steps)
            return True

        bot.kc.queue_jump_attack = queue_jump
        bot.kc.commit_taps = lambda key, delays: followups.extend((key, delay) for delay in delays)
        self.assertEqual(bot._smart_burst_start(2), 1)
        self.assertEqual(jumps, [(0., bot.jkey, "jump_attack_jump"), (.15, bot.akey, "jump_attack_key")])
        self.assertEqual([key for key, _ in followups], [bot.akey, bot.akey])
        self.assertAlmostEqual(followups[0][1], .60)
        self.assertAlmostEqual(followups[1][1], 1.05)

    def test_lost_monster_holds_position_for_distinct_frames_before_leaving(self):
        sim = Simulation(9174)
        sim.bot._smart_active = True
        sim.bot._smart_seen_t = sim.clock.now - 1.0
        sim.keys.ack = (sim.side, sim.clock.now - .3)
        sim.bot.notify_hp_drop()

        self.assertEqual(sim.observe(sim.side, None), {"event": "smart_hold"})
        self.assertEqual(sim.bot._smart_missed, 1)
        for _ in range(3):
            sim.advance(.02)
            self.assertEqual(sim.bot._smart_attack_tick(), {"event": "smart_hold"})
        self.assertEqual(sim.bot._smart_missed, 1)
        self.assertFalse(sim.keys.held & HORIZONTAL)

        self.assertEqual(sim.observe(sim.side, None, span=.02), {"event": "smart_hold"})
        self.assertIsNone(sim.observe(sim.side, None, span=.02))
        self.assertFalse(sim.bot._smart_active)

    def test_turn_retry_keeps_control_while_the_target_is_in_range(self):
        sim = Simulation(9177)
        sim.bot._smart_turn_for_attack = lambda *_: None
        offset = sim.sign * sim.mob_offset
        self.assertEqual(sim.observe(sim.side, offset), {"event": "smart_hold"})
        self.assertTrue(sim.bot._smart_active)
        self.assertFalse(sim.keys.held & HORIZONTAL)

    def test_new_rope_attempt_waits_for_an_in_range_monster(self):
        sim = Simulation(9178)
        bot = sim.bot
        bot._smart_attack_tick = lambda: {"event": "smart_burst"}
        ready = []
        bot._climb_ready = lambda *_: ready.append(True) or ((97, 161), 1, 0)
        bot._enter_climbing = lambda *_: True
        bot._state_climbing = lambda *_: {"event": "climbing"}

        self.assertEqual(bot._cruise(True, (97, 161)), {"event": "smart_burst"})
        self.assertEqual(ready, [])
        bot._smart_attack_tick = lambda: None
        self.assertEqual(bot._cruise(True, (97, 161)), {"event": "climbing"})
        self.assertEqual(ready, [True])

    def test_route_jump_waits_for_combat_then_finishes_before_next_attack(self):
        sim = Simulation(9683)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        bot = sim.bot
        position = (sim.x, 100)
        point = {"kind": "right", "x": position[0], "y": position[1]}
        bot.maps = {"jump-test": {"jump_points": [point]}}
        bot.current_map = "jump-test"
        bot.dot = SimpleNamespace(detect=lambda: (True, position, .95, None))
        bot.kc.tick_flush = lambda: None
        player = SimpleNamespace(
            bbox=(sim.player_x - 13, sim.player_y, 26, 56), face=sim.side,
            face_score=.94, face_margin=.22, locked=True, score=.95, predicted=False,
        )
        mob = (.98, sim.player_x + sim.sign * 45 - 13, sim.player_y + 5, 26, 45)

        def update(mobs, interval=.04):
            sim.advance(interval)
            bot.set_vision({"player": player, "monsters": mobs, "frame_ts": sim.clock.now,
                            "capture_ts": sim.clock.now})
            return bot._update_impl()["event"]

        for _ in range(30):
            self.assertIn(update([mob]), {"smart_turn", "smart_attack", "smart_burst"})
            if sim.keys.board_commands:
                break
        self.assertEqual(len(sim.keys.board_commands), 1)
        self.assertTrue(sim.keys.board_pending)
        self.assertFalse(getattr(bot, "_jp_seq", None))
        self.assertEqual(update([]), "smart_burst")
        self.assertTrue(sim.keys.board_pending)

        for _ in range(70):
            if update([]) == "jump_point":
                break
        self.assertFalse(sim.keys.board_pending)
        self.assertEqual(bot._jp_pt, position)
        self.assertIn("right", sim.keys.held)
        jumped = False
        for _ in range(20):
            self.assertEqual(update([mob]), "jump_point")
            self.assertEqual(len(sim.keys.board_commands), 1)
            jumped |= bot._jp_jkey() in sim.keys.held
            if not bot._jp_seq:
                break
        self.assertTrue(jumped)
        self.assertFalse(bot._jp_seq)
        self.assertFalse(sim.keys.held)
        self.assertGreater(bot._jp_dir_cd_t, sim.clock.now + 4.)
        self.assertIn(update([mob]), {"smart_turn", "smart_attack", "smart_burst"})

    def test_route_jump_does_not_interrupt_legacy_attack_state(self):
        sim = Simulation(9684)
        bot = sim.bot
        position = (sim.x, 100)
        bot.maps = {"jump-test": {"jump_points": [
            {"kind": "left", "x": position[0], "y": position[1]},
        ]}}
        bot.current_map = "jump-test"
        bot.dot = SimpleNamespace(detect=lambda: (True, position, .95, None))
        bot.kc.tick_flush = lambda: None
        bot.blind_attack = True
        bot.last = position
        self.assertTrue(bot.trigger_road_attack())

        self.assertEqual(bot._update_impl()["event"], "attacking")
        self.assertEqual(sim.keys.held, {sim.side})
        self.assertFalse(getattr(bot, "_jp_seq", None))

        bot.st = bot.CRUISE
        self.assertEqual(bot._update_impl()["event"], "jump_point")
        self.assertTrue(bot._jp_seq)
        bot._road_attack_cd = 0.
        self.assertFalse(bot.trigger_road_attack())
        self.assertIn("left", sim.keys.held)

    def test_route_jump_waits_for_vertical_actions_and_preserves_rope_midpoint(self):
        sim = Simulation(9685)
        bot = sim.bot
        bottom = (sim.x, 120)
        midpoint = (sim.x, 110)
        top = (sim.x, 100)
        bot.maps = {"jump-test": {"climb": [bottom], "rope_tops": [top], "jump_points": [
            {"kind": "right", "x": x, "y": y} for x, y in (bottom, midpoint, top)
        ]}}
        bot.current_map = "jump-test"

        for state in (bot.NAV_VERT_ALIGN, bot.NAV_JUMP_DOWN, bot.NAV_JUMP_VERIFY):
            with self.subTest(state=state):
                bot.sub_st = state
                self.assertFalse(bot._try_start_jump_point(midpoint))
        bot.sub_st = bot.NAV_CLIMBING
        self.assertFalse(bot._try_start_jump_point(bottom))
        self.assertFalse(bot._try_start_jump_point(top))
        self.assertTrue(bot._try_start_jump_point(midpoint))

    def test_recorded_route_moves_up_after_matching_the_ground_waypoints(self):
        sim = Simulation(9179)
        bot = sim.bot
        left, right, upper_left, upper_right = (37, 159), (141, 160), (76, 140), (116, 138)
        bot._recorded_route = True
        bot._recorded_floor = None
        bot._recorded_visited = set()
        bot._recorded_direction = 1
        bot._layer_of = lambda y: int(y <= 150)
        bot.layers = [{"climb_points": [(97, 161)]}, {"climb_points": []}]
        bot.wps = [left, right, upper_left, upper_right]
        bot.tgt = left
        bot.blind_attack = False
        bot.last = (39, 161)
        bot._state_nav_horiz(*bot.last, left)
        self.assertEqual(bot._recorded_visited, {left})
        self.assertEqual(bot.tgt, right)

        bot.last = (139, 161)
        bot._state_nav_horiz(*bot.last, right)
        self.assertEqual(bot._recorded_visited, {left, right})
        self.assertIn(bot.tgt, (upper_left, upper_right))

    def test_rope_top_rejects_a_single_position_spike_and_waits_for_fresh_top(self):
        sim = Simulation(9175)
        bot = sim.bot
        bot.sub_st = bot.NAV_CLIMBING
        bot._climb_cp = (97, 161)
        bot._climb_t0 = sim.clock.now
        bot._climb_cur_layer = 0
        bot._climb_last_y = 147
        bot._layer_of = lambda y: int(y <= 150)
        bot.current_map = "tomb"
        bot.maps = {"tomb": {"layers": [{"climb_points": [(97, 161)]}, {}],
                             "rope_tops": [(97, 140)]}}
        bot._state_climbing.__globals__["Human"]._cg = lambda *_: .32
        notes = []
        bot.log = notes.append

        def tick_at(x, y, delay, *, fresh=True):
            sim.advance(delay)
            if fresh:
                bot._dot_sample_at = sim.clock.now
            bot._state_climbing(x, y, (76, 140))

        tick_at(59, 114, .01)
        tick_at(97, 144, .18)
        self.assertIsNone(bot._climb_success_t)
        tick_at(98, 142, .22)
        self.assertEqual(bot.sub_st, bot.NAV_CLIMBING)
        self.assertEqual(sim.keys.held, {"up"})

        tick_at(97, 141, .03)
        tick_at(97, 141, .33, fresh=False)
        self.assertEqual(bot.sub_st, bot.NAV_CLIMBING)
        self.assertIn("up", sim.keys.held)
        tick_at(97, 141, .01)
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertNotIn("up", sim.keys.held)
        self.assertTrue(any("爬到 L2" in message for message in notes))

    def test_recorded_rope_uses_the_nearby_ground_waypoint_for_entry_and_jump(self):
        for floor_y in (151, 152):
            with self.subTest(floor_y=floor_y):
                sim = Simulation(9210)
                bot = sim.bot
                rope = (88, 147)
                target = (101, 132)
                bot.set_wps({"recorded_route": True, "layer_bounds": [150], "layers": [
                    {"waypoints": [(29, 151), (129, 152)], "climb_points": [rope]},
                    {"waypoints": [(73, 130), target]},
                ]})
                bot.tgt = target
                self.assertEqual(bot._climb_ready(True, (87, floor_y)), (rope, 1, 0))
                self.assertIsNone(bot._climb_ready(True, (82, floor_y)))
                self.assertIsNone(bot._climb_ready(True, (88, 147)))
                self.assertTrue(bot._enter_climbing(87, 1, 0))
                bot._dot_sample_at = sim.clock.now
                bot._state_climbing(87, floor_y, target)
                self.assertIn(bot.jkey, sim.keys.held)
                self.assertEqual(bot.layers[0]["climb_points"], [rope])

                sim.advance(.55)
                bot._dot_sample_at = sim.clock.now
                bot._state_climbing(88, 149, target)
                sim.advance(.55)
                bot._dot_sample_at = sim.clock.now
                bot._state_climbing(88, 148, target)
                self.assertNotIn(bot.jkey, sim.keys.held)
                self.assertIn("up", sim.keys.held)

    def test_recorded_rope_keeps_accurate_bases_and_distant_waypoints(self):
        bot = Simulation(9211).bot
        layers = [{"waypoints": [(29, 151), (129, 152)]}, {"waypoints": [(101, 132)]}]
        bot.set_wps({"recorded_route": True, "layer_bounds": [150], "layers": layers})
        self.assertEqual(bot._climb_base_y((88, 152), 0), 152)
        self.assertEqual(bot._climb_base_y((80, 147), 0), 147)
        self.assertEqual(bot._climb_base_y((88, 142), 0), 142)
        bot.set_wps({"layer_bounds": [150], "layers": layers})
        self.assertFalse(bot._climb_gate_ok(88, 152, (88, 147), 0))

    def test_fast_move_cooldown_ranges_load_as_positive_ordered_pairs(self):
        scope = {"math": math}
        exec(load_bot_code({
            "FAST_MOVE_COOLDOWN_DEFAULTS", "_parse_fast_move_cooldown", "resolve_fast_move_cooldowns",
        }), scope)
        parse = scope["_parse_fast_move_cooldown"]
        resolve = scope["resolve_fast_move_cooldowns"]

        self.assertEqual(parse(("1.25", "2.5")), (1.25, 2.5))
        self.assertEqual(parse((2, 2)), (2.0, 2.0))
        for invalid in (None, (1,), ("", 2), (0, 1), (-1, 1), (2, 1),
                        ("nan", 2), (1, "inf")):
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse(invalid))
        self.assertEqual(resolve(None), {"闪现": (1., 1.5), "二段跳": (6., 6.)})
        self.assertEqual(resolve({"闪现": ["1.2", "2.2"], "二段跳": [4, 3]}),
                         {"闪现": (1.2, 2.2), "二段跳": (6., 6.)})

    def test_horizontal_flash_uses_selected_range_and_waits_for_a_new_position(self):
        for distance, direction, interval in ((40, "right", (1.0, 1.5)), (-40, "left", (1.2, 1.2))):
            with self.subTest(direction=direction):
                sim = Simulation(9180)
                bot = sim.bot
                bot._dot_confidence = .90
                bot.set_fast_move(True, "闪现", "f", {"闪现": interval})
                taps = []
                sim.keys.tap = taps.append
                randomizer = bot._do_horiz_nav.__func__.__globals__["random"]
                lower, upper = interval
                sampled = (lower + upper) / 2
                with patch.object(randomizer, "uniform", return_value=sampled) as draw:
                    bot._dot_sample_at = sim.clock.now
                    bot._do_horiz_nav(distance)
                    self.assertEqual(taps, ["f"])
                    self.assertIn(direction, sim.keys.held)
                    self.assertAlmostEqual(bot._next_dash_time, sim.clock.now + sampled)
                    if lower != upper:
                        draw.assert_called_once_with(lower, upper)

                    sim.advance(sampled / 2)
                    bot._do_horiz_nav(distance)
                    self.assertEqual(taps, ["f"])
                    sim.advance(sampled)
                    bot._do_horiz_nav(distance)
                    self.assertEqual(taps, ["f"])

                    bot._dot_sample_at = sim.clock.now
                    bot._do_horiz_nav(10 if distance > 0 else -10)
                    bot._do_horiz_nav(distance, tolerance=abs(distance))
                    bot._do_horiz_nav(distance, allow_dash=False)
                    self.assertEqual(taps, ["f"])
                    bot._do_horiz_nav(distance)
                    self.assertEqual(taps, ["f", "f"])

    def test_horizontal_double_jump_uses_its_own_cooldown_and_finishes_both_taps(self):
        for cooldown in (6.0, 0.1):
            with self.subTest(cooldown=cooldown):
                sim = Simulation(9181)
                bot = sim.bot
                bot._dot_confidence = .90
                bot.set_fast_move(True, "二段跳", "f", {"闪现": (1.2, 1.2), "二段跳": (cooldown, cooldown)})
                taps, delayed = [], []
                sim.keys.tap = taps.append
                sim.keys.delay_tap = lambda key, delay: delayed.append((key, delay))
                bot._dot_sample_at = sim.clock.now

                bot._do_horiz_nav(15)
                self.assertEqual(taps, [])
                bot._do_horiz_nav(40)
                self.assertEqual(taps, [bot.jkey])
                self.assertEqual(delayed, [(bot.jkey, .3)])
                if cooldown == 6.0:
                    self.assertAlmostEqual(bot._next_dash_time, sim.clock.now + 6.0)

                sim.advance(.2)
                bot._dot_sample_at = sim.clock.now
                bot._do_horiz_nav(40)
                self.assertEqual(taps, [bot.jkey])
                self.assertEqual(len(delayed), 1)
                sim.advance(cooldown + .5)
                bot._dot_sample_at = sim.clock.now
                bot._do_horiz_nav(40)
                self.assertEqual(taps, [bot.jkey, bot.jkey])
                self.assertEqual(delayed, [(bot.jkey, .3), (bot.jkey, .3)])

    def test_blind_grace_walks_without_using_fast_move(self):
        for mode in ("闪现", "二段跳"):
            with self.subTest(mode=mode):
                sim = Simulation(9182)
                bot = sim.bot
                bot._dot_confidence = .90
                bot.set_wps({"layers": [{"waypoints": [(40, 100), (90, 100)]}]})
                bot.tgt = (90, 100)
                bot.last = (40, 100)
                bot.smart_monster = bot.blind_attack = False
                bot.set_fast_move(True, mode, "f")
                bot._dot_sample_at = bot._blind_move_t = sim.clock.now
                taps = []
                sim.keys.tap = taps.append
                sim.keys.delay_tap = lambda key, delay: taps.append((key, delay))

                result = bot._cruise(False, None)

                self.assertEqual(result["event"], "moving_blind_grace")
                self.assertEqual(sim.keys.held & HORIZONTAL, {"right"})
                self.assertEqual(taps, [])

    def test_tomb_explicit_drop_stops_blind_movement_and_fast_move(self):
        sim = Simulation(9226)
        bot = sim.bot
        target = (36, 152)
        bot.set_wps({"recorded_route": True, "layer_bounds": [141], "layers": [
            {"waypoints": [target, (126, 152)]},
            {"waypoints": [(74, 131), (95, 131)], "drop_xs": [74, 95]},
        ]})
        bot.tgt = target
        bot.smart_monster = bot.blind_attack = False
        bot.fast_move, bot.move_type, bot.dash_key = True, "闪现", "f"
        bot._blind_move_t = sim.clock.now
        bot.last = (84, 131)
        sim.keys.hold("left")

        result = bot._cruise(False, None)
        self.assertEqual(result["event"], "jump_wait_position")
        self.assertFalse(sim.keys.held & HORIZONTAL)
        self.assertEqual(sim.keys.attacks, [])

        bot._dot_sample_at = sim.clock.now
        self.assertEqual(bot._cruise(True, (61, 131))["event"], "jump_align")
        self.assertIn("right", sim.keys.held)
        self.assertEqual(sim.keys.attacks, [])

        bot._dot_sample_at = sim.clock.now
        bot._cruise(True, (74, 131))
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_DOWN)
        self.assertEqual(bot._jump_start_y, 131)
        self.assertEqual(sim.keys.held, {"down"})
        sim.advance(.15)
        self.assertEqual(bot._cruise(False, None)["event"], "jump_wait_position")
        self.assertFalse(sim.keys.held)

        for elapsed in (.01, .31):
            sim.advance(elapsed)
            bot._dot_sample_at = sim.clock.now
            bot._cruise(True, (74, 131))
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        self.assertEqual(len(sim.keys.attacks), 1)

    def test_tomb_explicit_drop_verifies_fall_that_begins_while_braking(self):
        sim = Simulation(9227)
        bot = sim.bot
        target = (36, 152)
        bot.set_wps({"recorded_route": True, "layer_bounds": [141], "layers": [
            {"waypoints": [target, (126, 152)]},
            {"waypoints": [(74, 131), (95, 131)], "drop_xs": [74, 95]},
        ]})
        bot.tgt = target
        bot.smart_monster = bot.blind_attack = False

        def observe(point, elapsed=0):
            sim.advance(elapsed)
            bot.last = point
            bot._dot_sample_at = sim.clock.now
            return bot._cruise(True, point)["event"]

        self.assertEqual(observe((74, 131)), "jump_down")
        self.assertEqual(observe((70, 137), .14), "jump_verify")
        self.assertFalse(sim.keys.held & {"left", "right", "down"})
        self.assertEqual(sim.keys.attacks, [])
        self.assertEqual(observe((68, 152), .31), "jump_verify")
        self.assertEqual(observe((68, 152), .11), "jump_verify")
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertEqual(bot.tgt, target)

    def test_tomb_explicit_drop_retries_in_the_authored_column(self):
        sim = Simulation(9228)
        bot = sim.bot
        target = (36, 152)
        bot.set_wps({"recorded_route": True, "layer_bounds": [141], "layers": [
            {"waypoints": [target, (126, 152)]},
            {"waypoints": [(74, 131), (95, 131)], "drop_xs": [74, 95]},
        ]})
        bot.tgt = target
        bot.smart_monster = bot.blind_attack = False
        bot.fast_move, bot.move_type, bot.dash_key = True, "闪现", "f"
        bot._next_dash_time = 0

        def observe(point, elapsed):
            sim.advance(elapsed)
            bot.last = point
            bot._dot_sample_at = sim.clock.now
            return bot._cruise(True, point)["event"]

        self.assertEqual(observe((74, 131), 0), "jump_down")
        self.assertEqual(observe((74, 131), .31), "jump_down")
        self.assertEqual(observe((74, 131), 1.01), "jump_verify")
        self.assertEqual(bot._jump_fail_count, 1)
        self.assertEqual(observe((74, 131), .01), "jump_down")
        self.assertEqual(sim.keys.held, {"down"})
        self.assertEqual(len(sim.keys.attacks), 1)

        self.assertEqual(observe((74, 131), .31), "jump_down")
        self.assertEqual(observe((74, 141), .20), "jump_verify")
        self.assertEqual(observe((74, 152), .35), "jump_verify")
        self.assertEqual(observe((74, 152), .15), "jump_verify")
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertEqual(bot._jump_fail_count, 0)
        self.assertEqual(len(sim.keys.attacks), 2)

    def test_recorded_drop_waits_for_both_landings_in_tomb_replay(self):
        sim = Simulation(9212)
        bot = sim.bot
        target = (129, 152)
        bot.set_wps({"recorded_route": True, "layer_bounds": [150], "layers": [
            {"waypoints": [target]}, {"waypoints": [(101, 132)]},
        ]})
        bot.tgt = target
        bot._jump_fail_count = 2
        bot.JUMP_RETRY_INTERVAL = .48
        notes = []
        bot.log = notes.append

        def tick_at(y, delay):
            sim.advance(delay)
            bot._dot_sample_at = sim.clock.now
            bot._state_jump_verify(129, y, target)

        bot._enter_jump_verify()
        tick_at(134, 0)
        tick_at(134, .61)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        tick_at(141, .174)
        tick_at(146, .17)
        tick_at(146, .30)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_DOWN)
        self.assertEqual(bot._jump_fail_count, 0)

        bot._enter_jump_verify()
        tick_at(146, 0)
        tick_at(147, .524)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        tick_at(152, .295)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        tick_at(152, .179)
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertTrue(any("下跳成功" in line for line in notes))

    def test_recorded_drop_keeps_verifying_when_fall_begins_during_retry_prep(self):
        sim = Simulation(9214)
        bot = sim.bot
        target = (129, 151)
        bot.set_wps({"recorded_route": True, "layer_bounds": [141], "layers": [
            {"waypoints": [(32, 152), target]}, {"waypoints": [(104, 132)]},
        ]})
        bot.tgt = target
        bot.blind_attack = False
        bot.smart_monster = False

        def tick_at(y, delay=0):
            sim.advance(delay)
            bot.last = (128, y)
            bot._dot_sample_at = sim.clock.now
            return bot._cruise(True, bot.last)

        bot._enter_jump_down()
        tick_at(134)
        tick_at(134, .31)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        self.assertEqual(len(sim.keys.attacks), 1)
        tick_at(135, 1.05)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_DOWN)
        tick_at(135, .04)
        self.assertIn("down", sim.keys.held)

        self.assertEqual(tick_at(142, .07)["event"], "jump_verify")
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        self.assertEqual(bot.tgt, target)
        self.assertNotIn("down", sim.keys.held)
        self.assertEqual(len(sim.keys.attacks), 1)

        tick_at(148, .45)
        tick_at(151, .17)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        tick_at(151, .11)
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertEqual(tick_at(151, .02)["event"], "arrived_skip_attack")
        self.assertEqual(len(sim.keys.attacks), 1)

    def test_recorded_drop_steps_off_intermediate_ledge_inside_target_layer(self):
        sim = Simulation(9215)
        bot = sim.bot
        target = (129, 151)
        bot.set_wps({"recorded_route": True, "layer_bounds": [141], "layers": [
            {"waypoints": [(32, 152), target]}, {"waypoints": [(104, 132)]},
        ]})
        bot.tgt = target
        bot.blind_attack = False
        bot.smart_monster = False

        def tick_at(y, delay=0):
            sim.advance(delay)
            bot.last = (128, y)
            bot._dot_sample_at = sim.clock.now
            return bot._cruise(True, bot.last)

        bot._enter_jump_down()
        tick_at(134)
        tick_at(134, .31)
        self.assertEqual(len(sim.keys.attacks), 1)
        tick_at(142, .24)
        self.assertEqual(bot._layer_of(142), bot._layer_of(target[1]))
        tick_at(142, .51)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_DOWN)
        self.assertEqual(bot.tgt, target)
        tick_at(142, .02)
        self.assertIn("down", sim.keys.held)
        tick_at(142, .31)
        self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
        self.assertEqual(len(sim.keys.attacks), 2)
        tick_at(151, .27)
        tick_at(152, .11)
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertEqual(tick_at(151, .02)["event"], "arrived_skip_attack")

    def test_recorded_drop_retries_when_there_is_still_no_motion(self):
        for recorded, first_wait in ((True, .95), (False, .40)):
            with self.subTest(recorded=recorded):
                sim = Simulation(9213)
                bot = sim.bot
                bot._recorded_route = recorded
                bot.JUMP_RETRY_INTERVAL = .48
                bot._enter_jump_verify()
                for wait in (0, first_wait):
                    sim.advance(wait)
                    bot._dot_sample_at = sim.clock.now
                    bot._state_jump_verify(129, 134, (129, 152))
                self.assertEqual(bot.sub_st, bot.NAV_JUMP_VERIFY)
                sim.advance(.1)
                bot._dot_sample_at = sim.clock.now
                bot._state_jump_verify(129, 134, (129, 152))
                self.assertEqual(bot.sub_st, bot.NAV_JUMP_DOWN)
                self.assertEqual(bot._jump_fail_count, 1)

    def test_failed_rope_attempt_yields_to_a_visible_monster_at_the_base(self):
        sim = Simulation(9176)
        bot = sim.bot
        bot.smart_monster = True
        bot.vision_enabled = True
        sim.observe(sim.side, sim.sign * sim.mob_offset)
        bot.sub_st = bot.NAV_CLIMBING
        bot._climb_cp = (97, 161)
        bot._climb_cur_layer = 0
        bot._climb_t0 = sim.clock.now - 2.
        bot._climb_jump_t = sim.clock.now - .3
        bot._climb_fail_count = 2
        bot._climb_last_y = 161
        bot._dot_sample_at = sim.clock.now
        bot._layer_of = lambda y: int(y <= 150)
        bot.wps = [(37, 159), (76, 140)]
        bot.tgt = bot.wps[1]
        scope = []
        def pick(only_layer=None):
            scope.append(only_layer)
            bot.tgt = bot.wps[0]

        bot._pick_next_target = pick
        sim.keys.hold("up")
        self.assertEqual(bot._state_climbing(97, 161, bot.tgt), {"event": "climb_wait_combat"})
        self.assertEqual(scope, [0])
        self.assertEqual(bot.sub_st, bot.NAV_HORIZ)
        self.assertNotIn("up", sim.keys.held)

    def test_recorded_route_retries_the_same_upper_target_after_combat_at_rope(self):
        sim = Simulation(9176)
        bot = sim.bot
        ground, upper, rope = (32, 152), (70, 131), (88, 152)
        bot.smart_monster = bot.vision_enabled = True
        bot._recorded_route = True
        bot._recorded_floor = 0
        bot._recorded_visited = {ground}
        bot._layer_of = bot._layer_of_by_bounds = lambda y: int(y <= 140)
        bot.layers = [{"waypoints": [ground]}, {"waypoints": [upper]}]
        bot.wps = [ground, upper]
        bot.tgt = upper
        bot._pick_active_climb_point = lambda *_: rope
        sim.observe(sim.side, sim.sign * sim.mob_offset)
        bot.sub_st = bot.NAV_CLIMBING
        bot._climb_cp = rope
        bot._climb_cur_layer = 0
        bot._climb_t0 = sim.clock.now - 2.
        bot._climb_jump_t = sim.clock.now - .3
        bot._climb_fail_count = 2
        bot._climb_last_y = rope[1]
        bot._dot_sample_at = sim.clock.now
        sim.keys.hold("up")

        self.assertEqual(bot._state_climbing(*rope, upper), {"event": "climb_wait_combat"})
        self.assertEqual(bot.tgt, upper)
        self.assertEqual(bot._recorded_visited, {ground})
        self.assertNotIn("up", sim.keys.held)
        bot._smart_attack_tick = lambda: {"event": "smart_burst"}
        self.assertEqual(bot._cruise(True, rope), {"event": "smart_burst"})
        bot._smart_attack_tick = lambda: None
        self.assertEqual(bot._climb_ready(True, rope), (rope, 1, 0))

    def test_short_turn_releases_when_locked_position_is_occluded_and_requires_fresh_pose(self):
        for return_frame in ("matching", "unknown", "opposite", "stale", "before_settle"):
            with self.subTest(return_frame=return_frame):
                sim = Simulation(9172)
                sim.use_board(BOARD_ENVIRONMENTS[0])
                sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .16
                offset = sim.sign * sim.mob_offset
                sim.observe(other(sim.side), offset)
                sent_at = sim.keys.ack[1]
                prior = sim.bot._vision
                invisible = SimpleNamespace(**vars(prior["player"]))
                invisible.predicted = True
                invisible.nameplate_status = "人物已锁定"

                sim.advance(.025)
                sim.bot.set_vision({**prior, "player": invisible, "frame_ts": sim.clock.now,
                                    "capture_ts": sim.clock.now})
                sim.bot._smart_attack_tick()
                self.assertEqual(sim.keys.held & HORIZONTAL, set())
                self.assertFalse(sim.keys.board_commands)

                facing = {"unknown": None, "opposite": other(sim.side)}.get(return_frame, sim.side)
                stale = {"stale": sent_at - .01, "before_settle": sent_at + .01}.get(return_frame)
                sim.observe(facing, offset, span=.035, captured_at=stale)
                self.assertEqual(len(sim.keys.board_commands), int(return_frame == "matching"))
                if return_frame == "matching":
                    self.assertEqual(sim.keys.direction_presses, [sim.side])

    def test_verified_nameplate_center_corrects_facing_when_boxes_merge(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                sim = Simulation(9173)
                sim.use_board(BOARD_ENVIRONMENTS[0])
                side = "right" if sign == 1 else "left"
                sim.keys.ack = (other(side), sim.clock.now - .3)
                center, y = sim.player_x, sim.player_y
                player = SimpleNamespace(bbox=(center + sign * 8 - 20, y, 40, 56),
                                         nameplate_center_x=center, locked=True, predicted=False,
                                         face=other(side), face_score=.94, face_margin=.22)
                mob = (.91, center + sign * 11 - 12, y + 6, 24, 44)

                for _ in range(24):
                    sim.advance(.04)
                    now = sim.clock.now
                    face, sent_at = sim.keys.ack
                    if now - sent_at >= .06:
                        player.face = face
                    sim.bot.set_vision({"player": player, "monsters": [mob], "frame_ts": now, "capture_ts": now})
                    sim.bot._smart_attack_tick()
                    if sim.keys.board_commands:
                        break

                self.assertEqual(len(sim.keys.board_commands), 1)
                self.assertEqual(sim.keys.direction_presses, [side])
                self.assertEqual(sim.keys.attacks, [side])

    def test_short_released_turn_waits_for_post_settle_frame_without_pressed_keys(self):
        for outcome in ("fresh", "stale", "opposite", "crossed", "no_target"):
            with self.subTest(outcome=outcome):
                sim = Simulation(9176)
                sim.use_board(BOARD_ENVIRONMENTS[0])
                offset = sim.sign * sim.mob_offset
                sim.observe(other(sim.side), offset)
                sent_at = sim.keys.ack[1]
                snapshot = sim.bot._vision
                player = SimpleNamespace(**vars(snapshot["player"]))
                player.predicted = True
                player.nameplate_status = "人物已锁定"
                sim.advance(.0167)
                sim.bot.set_vision({**snapshot, "player": player, "frame_ts": sim.clock.now,
                                    "capture_ts": sim.clock.now})
                sim.bot._smart_attack_tick()
                released = sim.bot._smart_released_turn
                self.assertIsNotNone(released)
                self.assertFalse(released[2])

                sim.observe(sim.side, offset, span=.0167)
                self.assertFalse(sim.keys.board_commands)
                self.assertEqual(sim.bot._smart_released_turn, released)
                self.assertEqual(HORIZONTAL.intersection(sim.keys.get_pressed()), set())
                self.assertEqual(sim.keys.direction_presses, [sim.side])

                facing = other(sim.side) if outcome == "opposite" else sim.side
                target = -offset if outcome == "crossed" else offset
                captured_at = sent_at + .032 if outcome == "stale" else None
                sim.observe(facing, None if outcome == "no_target" else target,
                            span=.0167, captured_at=captured_at)
                self.assertEqual(len(sim.keys.board_commands), int(outcome == "fresh"))
                if outcome == "fresh":
                    self.assertEqual(sim.keys.direction_presses, [sim.side])
                    self.assertEqual(sim.keys.attacks, [sim.side])

    def test_occluded_position_stops_horizontal_movement_without_a_pending_turn(self):
        sim = Simulation(9174)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.observe(None, sim.sign * sim.mob_offset)
        sim.bot._smart_reset_turn()
        for key in ("left", "right", "shift"):
            sim.keys.hold(key)
        snapshot = sim.bot._vision
        player = SimpleNamespace(**vars(snapshot["player"]))
        player.predicted = True
        player.nameplate_status = "人物已锁定"

        sim.advance(.03)
        sim.bot.set_vision({**snapshot, "player": player, "frame_ts": sim.clock.now, "capture_ts": sim.clock.now})
        sim.bot._smart_attack_tick()

        self.assertEqual(sim.keys.get_pressed(), ["shift"])
        self.assertFalse(sim.keys.board_commands)

    def test_short_nameplate_occlusion_waits_without_releasing_combat_to_patrol(self):
        sim = Simulation(9333)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.observe(None, sim.sign * sim.mob_offset)
        bot = sim.bot
        bot._smart_active = True
        bot._smart_seen_t = sim.clock.now
        snapshot = bot._vision
        player = SimpleNamespace(**vars(snapshot["player"]))
        player.predicted = True
        player.nameplate_status = "人物已锁定"
        player.search_mode = "名牌已锁，短时遮挡"

        sim.advance(.55)
        bot.set_vision({**snapshot, "player": player, "frame_ts": sim.clock.now, "capture_ts": sim.clock.now})
        self.assertEqual(bot._smart_attack_tick(), {"event": "smart_hold"})
        self.assertTrue(bot._smart_active)
        self.assertFalse(sim.keys.board_commands)
        self.assertFalse(HORIZONTAL.intersection(sim.keys.get_pressed()))

    def test_group_combat_releases_held_direction_when_owner_disappears(self):
        sim = Simulation(9334)
        bot = sim.bot
        bot.attack_pattern = "group"
        bot._smart_active = True
        bot._smart_seen_t = sim.clock.now
        sim.keys.hold("left")

        for elapsed in (.30, .15):
            self.assertEqual(sim.observe(None, sim.mob_offset, span=elapsed, player_visible=False),
                             {"event": "smart_hold"})
            self.assertTrue(bot._smart_active)
            self.assertFalse(sim.keys.held & HORIZONTAL)
            self.assertFalse(sim.keys.attacks)
        self.assertEqual(sim.keys.direction_presses, ["left"])

    def test_group_review_waits_for_a_current_second_monster_and_has_a_deadline(self):
        for second_confirmed in (True, False):
            with self.subTest(second_confirmed=second_confirmed):
                sim = Simulation(9335)
                bot = sim.bot
                bot.set_attack_pattern("group", .1, .2)
                bot.set_group_attack_key("f3")
                bot._smart_turn_for_attack = lambda *_: True
                pressed = []
                sim.keys.tap = pressed.append
                sim.observe(sim.side, None)
                original = bot._vision
                candidates = [(0.9, sim.player_x + 22, sim.player_y, 20, 44),
                              (0.8, sim.player_x - 48, sim.player_y, 22, 45)]

                def evaluate(current, pending):
                    bot.set_vision({**original, "monsters": current, "group_review_pending": pending,
                                    "frame_ts": sim.clock.now, "capture_ts": sim.clock.now})
                    return bot._smart_attack_tick()

                self.assertEqual(evaluate(candidates[:1], True), {"event": "smart_hold"})
                sim.advance(.07)
                self.assertEqual(evaluate(candidates[:1], True), {"event": "smart_hold"})
                self.assertEqual(pressed, [])
                sim.advance(.005 if second_confirmed else .02)
                evaluate(candidates if second_confirmed else candidates[:1], not second_confirmed)
                self.assertEqual(pressed, ["f3" if second_confirmed else bot.akey])

    def test_held_targets_cannot_resume_group_combat_without_owner(self):
        for current_evidence in ("same", "gone", "unrelated", "stale"):
            with self.subTest(current_evidence=current_evidence):
                sim = Simulation(9336)
                bot = sim.bot
                bot.set_attack_pattern("group", .1, .2)
                bot.set_group_attack_key("f3")
                bot._smart_turn_for_attack = lambda *_: True
                sim.observe(sim.side, sim.sign * sim.mob_offset)
                mob = bot._vision["monsters"][0]
                bot._smart_burst_until = 0.
                before = list(sim.keys.attacks)
                sim.advance(.64)
                if current_evidence == "unrelated":
                    mob = (mob[0], mob[1] + 90, *mob[2:])
                stamp = sim.clock.now - (.26 if current_evidence == "stale" else 0.)
                snapshot = {"player": None, "monsters": [], "capture_ts": stamp, "frame_ts": stamp,
                            "group_hold_mobs": () if current_evidence == "gone" else (mob,)}
                bot.set_vision(snapshot)
                self.assertEqual(bot._smart_attack_tick(), {"event": "smart_hold"})
                self.assertEqual(sim.keys.attacks, before)
                sim.advance(2.01)
                bot.set_vision({**snapshot, "capture_ts": sim.clock.now})
                self.assertEqual(bot._smart_attack_tick(), {"event": "smart_wait_role"})
                self.assertEqual(sim.keys.attacks, before)
                self.assertFalse(sim.keys.held & HORIZONTAL)

    def test_completed_turn_waits_through_occlusion_for_a_fresh_owner_and_target(self):
        for outcome in ("fresh", "expired", "stale", "opposite", "new_ack", "no_target"):
            with self.subTest(outcome=outcome):
                sim = Simulation(9175)
                sim.use_board(BOARD_ENVIRONMENTS[0])
                sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .14
                offset = sim.sign * sim.mob_offset
                sim.observe(other(sim.side), offset)
                sent_at = sim.keys.ack[1]
                sim.observe(sim.side, offset, span=.07)
                sim.observe(sim.side, None, span=.10)
                released = sim.bot._smart_released_turn
                self.assertTrue(released and released[2])
                self.assertFalse(sim.keys.board_commands)

                sim.advance(.37 if outcome == "expired" else .18)
                if outcome == "new_ack":
                    sim.keys.ack = (other(sim.side), sim.clock.now)
                snapshot = sim.bot._vision
                player = SimpleNamespace(**vars(snapshot["player"]))
                player.predicted = True
                player.nameplate_status = "人物已锁定"
                sim.bot.set_vision({**snapshot, "player": player, "frame_ts": sim.clock.now,
                                    "capture_ts": sim.clock.now})
                sim.bot._smart_attack_tick()
                self.assertEqual(HORIZONTAL.intersection(sim.keys.get_pressed()), set())
                self.assertFalse(sim.keys.board_commands)
                expected = None if outcome in ("expired", "new_ack") else released
                self.assertEqual(sim.bot._smart_released_turn, expected)

                facing = other(sim.side) if outcome == "opposite" else sim.side
                target = None if outcome == "no_target" else offset
                captured_at = sent_at + .01 if outcome == "stale" else None
                sim.observe(facing, target, span=.038, captured_at=captured_at)
                self.assertEqual(len(sim.keys.board_commands), int(outcome == "fresh"))
                if outcome == "fresh":
                    self.assertEqual(sim.keys.direction_presses, [sim.side])
                    self.assertEqual(sim.keys.attacks, [sim.side])

    def test_old_monster_turn_is_released_without_an_attack(self):
        sim = Simulation(9170)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.observe(None, sim.sign * sim.mob_offset)
        sim.observe(None, None, span=.24)

        self.assertNotIn(sim.side, sim.keys.held)
        self.assertFalse(sim.keys.board_commands)

    def test_acknowledged_turn_survives_missing_monster_without_holding_key(self):
        sim = Simulation(9169)
        sim.use_board(BOARD_ENVIRONMENTS[0])
        sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .16
        offset = sim.sign * sim.mob_offset
        sim.observe(other(sim.side), offset)
        sim.observe(None, None, span=.24)

        self.assertNotIn(sim.side, sim.keys.held)
        self.assertFalse(sim.keys.board_commands)
        sim.observe(sim.side, offset, span=.10)
        self.assertEqual(len(sim.keys.board_commands), 1)
        self.assertEqual(len(sim.keys.direction_presses), 1)

    def test_new_opposite_pose_or_stale_capture_cannot_use_released_turn(self):
        for stale in (False, True):
            with self.subTest(stale=stale):
                sim = Simulation(9169)
                sim.use_board(BOARD_ENVIRONMENTS[0])
                sim.bot.SMART_TURN_HOLD_MIN = sim.bot.SMART_TURN_HOLD_MAX = .16
                offset = sim.sign * sim.mob_offset
                before_turn = sim.clock.now - .05
                sim.observe(other(sim.side), offset)
                sim.observe(None, None, span=.24)
                self.assertIsNotNone(sim.bot._smart_released_turn)
                sim.observe(sim.side if stale else other(sim.side), offset, span=.10,
                            captured_at=before_turn if stale else None)
                self.assertFalse(sim.keys.board_commands)

    def test_seeded_case_banks(self):
        cases = (
            ("fresh direction and frame", fresh_ack_and_frame, 211923),
            ("crossing cancels queued attacks", crossing_cancels_queued_attacks, 275191),
            ("center jitter keeps facing", centered_jitter_keeps_facing, 381328),
            ("brief hide and return", brief_hide_and_return, 435593),
            ("minimap repeats and single bump", repeated_minimap_or_single_bump, 568133),
            ("reverse waits for fresh minimap sample", genuine_reverse_waits_for_a_new_sample, 672037),
        )
        for name, scenario, bank_seed in cases:
            with self.subTest(case=name):
                seeds = random.Random(bank_seed).sample(range(2**31), TRIALS)
                failures = []
                for seed in seeds:
                    try:
                        scenario(Simulation(seed))
                    except AssertionError as error:
                        failures.append((seed, str(error)))
                passed = TRIALS - len(failures)
                rate = passed / TRIALS
                print(f"{name}: {passed}/{TRIALS} ({rate:.2%})", flush=True)
                self.assertGreaterEqual(rate, MIN_PASS_RATE, f"first failures: {failures[:8]}")

    def test_board_jump_across_environments(self):
        cases = (("configured delay and HID order", board_ranges_and_press_order, 805127),
                 ("fresh turn before sending", board_waits_for_fresh_direction, 856961),
                 ("crossing waits for the next round", board_switches_only_after_current_round, 912583),
                 ("target disappears during the round", board_waits_when_target_leaves, 1033447),
                 ("stop releases keys and cancels attack", board_stop_aborts_pending_attack, 1151043))
        total = len(cases) * len(BOARD_ENVIRONMENTS) * BOARD_TRIALS
        passed = 0
        for index, environment in enumerate(BOARD_ENVIRONMENTS):
            for name, scenario, bank_seed in cases:
                with self.subTest(environment=environment[0], case=name):
                    seeds = random.Random(bank_seed + index).sample(range(2**31), BOARD_TRIALS)
                    failures = []
                    for seed in seeds:
                        try:
                            scenario(Simulation(seed), environment)
                        except AssertionError as error:
                            failures.append((seed, str(error)))
                    successes = BOARD_TRIALS - len(failures)
                    passed += successes
                    rate = successes / BOARD_TRIALS
                    print(f"{environment[0]} / {name}: {successes}/{BOARD_TRIALS} ({rate:.2%})", flush=True)
                    self.assertGreaterEqual(rate, MIN_PASS_RATE, f"first failures: {failures[:8]}")
        print(f"ESP32 jump attack total: {passed}/{total} ({passed / total:.2%})", flush=True)


if __name__ == "__main__":
    unittest.main()

