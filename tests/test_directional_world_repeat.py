from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from test_combat_handoff_simulation import Simulation, other
from vision_module.standalone_role import RoleEstimateDiagnostic
from vision_module.vision_panel import VisionPanel


class DirectionalWorldRepeatTests(unittest.TestCase):
    def ready_combat(self):
        sim = Simulation(391)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = 0.
        bot.SMART_ATTACK_TIMES = 1
        offset = 36 * sim.sign
        sim.observe(sim.side, offset)
        sim.observe(sim.side, offset, span=.22)
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.advance(.21)
        return sim, offset

    def observe_world(self, sim, offset, condition="valid", *, seq=6):
        now = sim.clock.now
        owner = (sim.player_x - 13, sim.player_y, 26, 56)
        mobs = sim.mob_boxes(offset)
        timing = dict(capture_epoch=2, capture_sequence=seq, captured_mono=now)
        player = SimpleNamespace(bbox=None, locked=True, predicted=True, prediction_source="world")
        packet = dict(timing, map_id="tomb", capture_ts=now, owner_bbox=owner, owner_age_s=.12,
                      live_mobs=mobs, dying_mobs=(), dying_supported=True)
        captured_at = now
        if condition == "stale":
            packet["capture_ts"] = packet["captured_mono"] = now - .26
            captured_at = timing["captured_mono"] = packet["capture_ts"]
        elif condition == "mismatched frame":
            packet["capture_sequence"] = seq - 1
        elif condition == "mismatched epoch":
            packet["capture_epoch"] = 1
        elif condition == "mismatched map":
            packet["map_id"] = "elsewhere"
        elif condition == "old anchor":
            packet["owner_age_s"] = .26
        elif condition == "no death evidence":
            packet["dying_supported"] = False
        elif condition == "dying":
            packet["dying_mobs"] = mobs
        elif condition == "CV only":
            packet["live_mobs"] = [(*mob, "pred") for mob in mobs]
        elif condition == "wrong platform":
            score, x, y, width, height = mobs[0]
            packet["live_mobs"] = [(score, x, y + 150, width, height)]
        elif condition == "movement":
            sim.keys.hold("up")
        elif condition == "recent turn":
            sim.keys.ack = (sim.side, now - .03)
        elif condition == "opposite ACK":
            sim.keys.ack = (other(sim.side), now - .20)
        elif condition == "lost":
            player = None
        elif condition == "held":
            player.prediction_source = "held"
        return sim.observe(None, None, captured_at=captured_at, timing=timing,
                           frame_data={"player": player, "map_id": "tomb", "directional_world_observation": packet})

    def test_fresh_world_vote_repeats_only_once_without_hp_extras(self):
        sim, offset = self.ready_combat()
        bot = sim.bot
        log = []
        bot.log = log.append
        bot.SMART_ATTACK_TIMES = 3
        bot.hp_attack_on = True
        bot.hp_attack_key = "f4"
        bot.notify_hp_drop()
        hp_until = bot._hp_attack_until
        self.assertEqual(self.observe_world(sim, offset), {"event": "smart_attack"})
        self.assertEqual(sim.keys.attacks, [sim.side, sim.side])
        self.assertFalse(sim.keys.pending_burst)
        self.assertEqual(bot._hp_attack_until, hp_until)
        self.assertTrue(any("提交攻击 1 次" in line and "evidence=directional_world_estimate" in line
                            and "death_overlap=0" in line for line in log))
        bot._smart_burst_until = bot._smart_tap_t = 0.
        sim.advance(.04)
        self.assertEqual(self.observe_world(sim, offset, seq=7), {"event": "smart_hold"})
        self.assertEqual(sim.keys.attacks, [sim.side, sim.side])
        self.assertEqual(sim.keys.direction_presses, [sim.side])

    def test_weak_or_wrong_side_world_votes_wait_in_place(self):
        cases = (
            "stale", "mismatched frame", "mismatched epoch", "mismatched map", "old anchor",
            "no death evidence", "dying", "CV only",
            "wrong platform", "wrong side", "dead zone", "out of range", "no targets", "recent turn", "movement",
            "opposite ACK", "lost", "held",
        )
        for condition in cases:
            with self.subTest(condition=condition):
                sim, offset = self.ready_combat()
                offsets = {
                    "wrong side": -offset, "dead zone": 8 * sim.sign, "no targets": None,
                    "out of range": (sim.bot.attack_range_px + 10) * sim.sign,
                }
                self.assertEqual(self.observe_world(sim, offsets.get(condition, offset), condition),
                                 {"event": "smart_hold"})
                self.assertEqual(sim.keys.attacks, [sim.side])
                self.assertFalse(sim.keys.pending_burst)


class DirectionalWorldVisionTests(unittest.TestCase):
    def test_base_world_projection_keeps_current_frame_live_and_death_rows_together(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        dead = (0.91, 175, 50, 28, 35)
        panel.yolo = SimpleNamespace(supports_dying_observation=True, dying_detections=[dead])
        sample = SimpleNamespace(epoch=4, sequence=12, captured_at=1000.5, captured_mono=500.5,
                                 frame=np.zeros((120, 220, 3), dtype=np.uint8))
        live = (0.91, 122, 57, 30, 40)
        diagnostic = RoleEstimateDiagnostic(
            "world_prediction", lock_age_s=.11, anchor_age_s=.08, projection_delta_px=4,
            stationary_blocker="stationary_lease_unavailable",
            stationarity_trace=dict(direction=0, horizontal_moving=False, confirmed_feet=(90, 97)),
        )
        state = SimpleNamespace(locked=True, predicted=True, prediction_source="world",
                                extended_world_estimate=False, world_prediction_age_s=None,
                                predicted_feet=(94, 97), last_confirmed_bbox=(77, 43, 26, 54),
                                estimate_diagnostic=diagnostic)
        observation = panel._directional_world_observation(sample, state, "other", [live], check_level=False)
        self.assertEqual(observation["owner_bbox"], (81, 43, 26, 54))
        self.assertEqual(observation["capture_sequence"], 12)
        self.assertEqual(observation["live_mobs"], (live,))
        self.assertEqual(observation["dying_mobs"], (dead,))

        trace = diagnostic.stationarity_trace
        for replacement in (
                dict(reason="capture_not_new"), dict(projection_delta_px=25),
                dict(stationarity_trace=dict(trace, direction=1)),
                dict(stationarity_trace=dict(trace, horizontal_moving=True)), dict(stationarity_trace=dict(trace, horizontal_moving=None)),
                dict(world_blocker="minimap_world_unavailable"), dict(anchor_age_s=.21)):
            with self.subTest(replacement=replacement):
                state.estimate_diagnostic = replace(diagnostic, **replacement)
                self.assertIsNone(
                    panel._directional_world_observation(sample, state, "other", [live], check_level=False))
