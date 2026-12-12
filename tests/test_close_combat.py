"""Close-range occlusion through the real health-bar, preview and combat paths."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_combat_handoff_simulation import Simulation
from test_tomb_health_bar import wounded_dog_frame
from vision_module.monster_tracker import CloseTargetTracker, MonsterTracker
from vision_module.vision_panel import VisionPanel


class CloseCombatTests(unittest.TestCase):
    def start(self, group=False, taps=3):
        self.sim = sim = Simulation(2651)
        self.bot, self.keys = bot, keys = sim.bot, sim.keys
        sim.player_x, sim.player_y, sim.mob_width = 251, 120, 49
        bot.set_attack_pattern("group" if group else "normal", .1, .2)
        if group:
            bot.set_group_attack_key("f3", symmetric_key="f3")
            bot.cfg = {"group_min_targets_by_map": {"map": 1}}
        bot.SMART_ATTACK_TIMES = taps
        keys.ack = "right", sim.clock.now - .2
        self.panel = panel = VisionPanel.__new__(VisionPanel)
        panel.attack_range_px, panel.attack_box_h = bot.attack_range_px, bot.attack_box_h
        self.tracker = CloseTargetTracker()
        self.group, self.seq = group, 0
        self.frame = wounded_dog_frame()
        self.frame.flags.writeable = False
        for _ in range(10):
            self.tick(44)
            if keys.attacks:
                break
        self.assertEqual(len(keys.attacks), 1)
        self.assertIsNotNone(bot._close_attack)
        panel.report_monster_attack(bot._monster_attack, bot._close_attack)

    def tick(self, offset=None, dt=.04, dying=(), frame=None, epoch=1, predicted=False):
        sim = self.sim
        sim.advance(dt)
        self.seq += 1
        now = sim.clock.now
        owner = (sim.player_x - 13, sim.player_y, 26, 56)
        player = SimpleNamespace(bbox=owner, locked=True, predicted=False)
        sample = SimpleNamespace(sequence=self.seq, epoch=epoch, captured_mono=now)
        timing = dict(capture_sequence=self.seq, capture_epoch=epoch, captured_mono=now)
        rows = tuple(sim.mob_boxes(offset))
        if predicted:
            rows = tuple((*m, "pred") for m in rows)
        packet = dict(**timing, owner_bbox=owner, position_source="confirmed", owner_state="confirmed",
                      player_status="confirmed", owner_age_s=0., live_mobs=rows, live_count=len(rows),
                      scope=("map", epoch), capture_ts=now, map_id="map", dying_supported=True,
                      dying_mobs=tuple(sim.mob_boxes(dying)))
        with patch("vision_module.vision_panel.time.monotonic", return_value=now):
            self.contact = self.panel._observe_close_target(
                self.tracker, self.frame if frame is None else frame, player, sample,
                "map", self.group, packet, rows, True)
        data = {"map_id": "map", "close_contact": self.contact, "group_observation_required": self.group,
                "group_observation" if self.group else "directional_observation": packet}
        return sim.observe("right", offset, timing=timing, frame_data=data, predicted_mob=predicted)

    def test_hold_never_casts_or_moves_and_fresh_detection_can_resume(self):
        for group in (False, True):
            with self.subTest(group=group):
                self.start(group)
                self.assertTrue(self.keys.pending_burst)
                for _ in range(2):
                    self.assertEqual(self.tick(), {"event": "smart_hold"})
                    self.assertEqual(self.contact["pred"][1:], (271, 126, 49, 44, "pred"))
                    self.assertTrue(self.bot._smart_active)
                    self.assertFalse(self.keys.pending_burst)
                    self.assertFalse(self.keys.held)
                    self.assertEqual(len(self.keys.attacks), 1)
                for _ in range(22):
                    self.tick(44)
                    if len(self.keys.attacks) == 2:
                        break
                self.assertEqual(len(self.keys.attacks), 2)
                self.assertIsNone(self.contact["pred"])

    def test_lost_bar_death_and_expiry_revoke_hold_and_pending_attacks(self):
        for reason in ("bar_lost", "dying", "expired", "changed"):
            with self.subTest(reason=reason):
                self.start()
                self.tick()
                image = self.frame.copy()
                if reason == "bar_lost":
                    image[103:110, 269:324] = 0
                self.tick(-50 if reason == "changed" else None, frame=image,
                          dying=44 if reason == "dying" else (), dt=.15 if reason == "expired" else .04)
                self.assertEqual(self.contact["status"], reason)
                self.assertIsNone(self.contact["pred"])
                self.assertFalse(self.bot._smart_active)
                self.assertFalse(self.keys.pending_burst)
                self.sim.advance(2)
                self.assertEqual(len(self.keys.attacks), 1)

    def test_repeated_frame_does_not_renew_and_predictions_cannot_vote(self):
        self.start()
        self.tick(44, predicted=True)
        self.assertEqual(self.contact["status"], "held")
        self.assertEqual(self.tracker.misses, 1)
        self.sim.advance(.16)
        self.assertIsNone(self.bot._smart_attack_tick())
        self.assertFalse(self.bot._smart_active)
        self.assertEqual(len(self.keys.attacks), 1)

    def test_four_misses_max_and_no_cross_capture_hold(self):
        self.start()
        for _ in range(4):
            self.tick(dt=.015)
            self.assertEqual(self.contact["status"], "held")
        self.tick(dt=.015)
        self.assertEqual(self.contact["status"], "expired")
        self.assertFalse(self.bot._smart_active)
        self.start()
        self.tick(epoch=2)
        self.assertIsNone(self.contact)

    def test_tracker_requires_two_independent_hits_and_never_extrapolates_the_box(self):
        tracker = MonsterTracker({"track_enable": True})
        mob = (.91, 271, 126, 49, 44)
        tracker.update([mob], now=1.)
        self.assertFalse(tracker.update([], now=1.02))
        tracker.reset()
        tracker.update([mob], now=2.)
        tracker.update([(.93, 285, 126, 49, 44)], now=2.03)
        result = tracker.update([(*mob, "pred")], now=2.07)
        self.assertEqual(result[0][1:], (285, 126, 49, 44, "pred"))
        self.assertFalse(tracker.update([], now=2.22))

    def test_duplicate_capture_and_terminal_miss_cannot_rearm_a_target(self):
        self.start()
        self.tick()
        held = self.contact
        self.tick(dt=0.)
        self.assertIs(self.contact, held)
        self.assertEqual(self.tracker.misses, 1)
        blank = self.frame.copy()
        blank[103:110, 269:324] = 0
        self.tick(frame=blank)
        self.assertEqual(self.contact["status"], "bar_lost")
        self.tick()
        self.assertIsNone(self.contact["pred"])
        self.assertFalse(self.bot._smart_active)
        self.assertEqual(len(self.keys.attacks), 1)

    def test_single_stray_box_after_a_gap_cannot_seed_a_prediction(self):
        tracker = MonsterTracker({"track_enable": True})
        mob = (.94, 271, 126, 49, 44)
        tracker.update([mob], now=1.)
        tracker.update([], now=1.04)
        tracker.update([mob], now=1.08)
        self.assertEqual(tracker.update([], now=1.12), [])

    def test_confirmed_death_preempts_first_queued_tap_even_with_bar_still_on_screen(self):
        for group in (False, True):
            with self.subTest(group=group):
                self.start(group)
                self.assertTrue(self.keys.pending_burst)
                self.tick(44, dying=44)
                self.assertEqual(self.contact["status"], "dying")
                self.assertIsNone(self.contact["pred"])
                self.assertFalse(self.bot._smart_active)
                self.assertFalse(self.keys.pending_burst)
                self.sim.advance(1.5)
                self.assertEqual(len(self.keys.attacks), 1)
