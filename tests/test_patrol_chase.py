import unittest
from types import SimpleNamespace

import numpy as np

from test_combat_handoff_simulation import Simulation
from vision_module.frame_source import FrameSample
from vision_module.vision_panel import VisionPanel


class PatrolChaseTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(2651)
        self.bot, self.keys = self.sim.bot, self.sim.keys
        self.bot.set_wps({"layers": [{"waypoints": [(50, 116), (100, 116), (150, 116)]}]})
        self.bot.tgt = (150, 116)
        self.bot.blind_attack = False
        self.bot.human_idle_on = False
        self.bot.set_attack_pattern("normal", .1, .2)
        self.bot.SMART_ATTACK_TIMES = 1
        self.bot.SMART_CLEAR_MIN = self.bot.SMART_CLEAR_MAX = .4
        self.bot.SMART_NORMAL_TURN_HOLD_MIN = self.bot.SMART_NORMAL_TURN_HOLD_MAX = .13
        self.seq = 0

    def tick(self, mobs=(), *, x=100, y=116, face="right", dt=.05, estimated=False, age=0.,
             confidence=.95, dying=(), pred=False, dy=0, height=768, wrong=False, regular=False):
        bot = self.bot
        self.sim.advance(dt)
        now = self.sim.clock.now
        self.seq += 1
        bbox = (self.sim.player_x - 13, self.sim.player_y, 26, 56)
        owner = "held" if estimated else "confirmed"
        player = SimpleNamespace(bbox=bbox, locked=True, predicted=estimated, face=face,
                                 face_score=.94, face_margin=.5, prediction_source=owner,
                                 predicted_feet=(self.sim.player_x, self.sim.player_y+56))
        rows = tuple((a,b,c+dy,w,h) for a,b,c,w,h in self.sim.mob_boxes(mobs))
        if pred:
            rows = tuple((*row, "pred") for row in rows)
        group = bot.attack_pattern == "group"
        timing = dict(capture_sequence=self.seq, capture_epoch=1, captured_mono=now-age)
        packet = dict(**timing, capture_ts=now-age, owner_bbox=bbox, owner_state=owner,
                      scope=("map", 1), position_source=owner, player_status="estimated" if estimated else "confirmed",
                      owner_age_s=.05 if estimated else 0., live_mobs=rows, map_id="map",
                      dying_mobs=tuple(self.sim.mob_boxes(dying)), dying_supported=True)
        if group:
            panel = SimpleNamespace(cfg={}, attack_range_px=bot.attack_range_px, attack_box_h=bot.attack_box_h,
                                    yolo=SimpleNamespace(dying_detections=packet["dying_mobs"],
                                                         supports_dying_observation=True))
            sample = FrameSample(np.zeros((height, 1366, 3), dtype=np.uint8),
                                 self.seq, 1, now-age, now-age, now-age)
            held = (bbox, .05) if estimated else None
            packet = VisionPanel._make_group_observation(
                panel, ("map", 1), "map", sample, player, rows, held, rows)
        if wrong:
            packet["capture_sequence"] -= 1
        bot._vision = dict(player=player, map_id="map", monsters=rows, capture_ts=now-age, timing=timing,
                           regular_monsters_current=regular, frame_height=height,
                           group_observation_required=group and not regular)
        if not regular:
            bot._vision["group_observation" if group else "directional_observation"] = packet
        bot._dot_sample_at = now
        bot._dot_confidence = confidence
        point = (x, y) if x is not None else None
        if point and confidence >= .70:
            bot.last = point
        return bot._cruise(point is not None and confidence >= .70, point)["event"]

    def test_behind_then_enter_box_clear_and_resume(self):
        self.assertEqual(self.tick(), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})
        for x, dx in [(100, -180), (100, -175), (97, -130), (95, -100)]:
            self.assertEqual(self.tick(dx, x=x), "smart_chase")
        self.assertEqual(self.keys.held, {"left"})
        self.assertFalse(self.keys.attacks)
        self.assertFalse(self.bot._smart_active)
        for _ in range(8):
            self.tick(-48, x=92, face="left")
            if self.keys.attacks:
                break
        self.assertEqual(self.keys.attacks, ["left"])
        self.assertNotIn("left", self.keys.held)
        for _ in range(24):
            self.tick(-48, x=92, face="left", dying=-48, dt=.10)
            if "right" in self.keys.held:
                break
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.keys.attacks, ["left"])
        self.assertEqual(self.bot.tgt, (150, 116))

    def test_hysteresis_and_timeout(self):
        for mobs in [(-160, 168), (-162, 140), (-155, 151), (-154, 100)]:
            self.assertEqual(self.tick(mobs), "smart_chase")
            self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.assertEqual(self.tick(-151, dt=2.51), "patrol_wait_combat")
        self.assertEqual(self.tick(-151), "patrol_wait_combat")
        self.assertFalse(self.keys.held)
        self.assertIsNone(self.bot._smart_chase)
        self.assertEqual(self.tick(-151, dt=1.), "smart_chase")
        self.assertEqual(self.keys.held, {"left"})
        self.assertNotIn("right", self.keys.direction_presses)

    def test_single_miss_with_opposite_candidate_does_not_flip(self):
        self.tick((-150, 185))
        self.assertEqual(self.tick(170), "smart_chase")
        self.assertEqual(self.tick((-145, 165)), "smart_chase")
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.bot.tgt = (50, 116)
        self.assertEqual(self.tick(165, dt=.14), "smart_chase")
        self.assertNotIn("left", self.keys.held)
        self.assertEqual(self.tick(160, dt=.1), "smart_chase")
        self.assertEqual(self.keys.held, {"right"})

    def test_chase_estimate_cannot_extend_grace_with_new_combat_wait(self):
        self.tick(-180)
        self.tick(-45, estimated=True)
        self.assertEqual(self.keys.held, {"left"})
        self.tick(-45, estimated=True, dt=.08)
        self.assertFalse(self.keys.held)
        self.assertFalse(self.keys.attacks)

    def test_close_to_edge_does_not_push_outward_even_if_target_is_inside(self):
        self.bot.attack_range_px = 4
        self.assertNotEqual(self.tick(-10, x=51), "smart_chase")
        self.assertNotIn("left", self.keys.held)
        self.assertFalse(self.keys.attacks)

    def test_projection_uses_frame_height_and_map_magnification(self):
        self.assertEqual(self.tick(-180, x=90, height=384), "smart_chase")
        self.assertAlmostEqual(self.bot._smart_chase.target_x, 67.5)
        self.setUp()
        self.bot._route_recovery_terrain = {"minimap": {"mag": 3}}
        self.assertEqual(self.tick(-180, x=65), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})

    def test_no_chase_past_lane_or_on_untrusted_candidates(self):
        for kwargs in [dict(x=58), dict(x=49), dict(dy=150), dict(pred=True), dict(age=.26),
                       dict(dying=-180), dict(wrong=True), dict(estimated=True)]:
            with self.subTest(kwargs=kwargs):
                self.setUp()
                self.assertNotEqual(self.tick(-180, **kwargs), "smart_chase")
                self.assertNotIn("left", self.keys.held)
                self.assertFalse(self.keys.attacks)
        self.setUp()
        self.bot.SMART_FAKE_ON = True
        self.bot._smart_fake = [(self.sim.player_x - 180, self.sim.player_y + 28, self.sim.clock.now)]
        self.assertEqual(self.tick(-180), "nav_horiz")

    def test_boundaries_return_and_vertical_states_have_priority(self):
        self.assertEqual(self.tick(-150, x=158), "nav_horiz")
        self.assertEqual(self.tick(-150, x=158), "route_bounds_return")
        self.assertEqual(self.tick(-150, x=153), "route_bounds_return")
        self.assertIsNone(self.bot._smart_chase)
        for state in (self.bot.NAV_CLIMBING, self.bot.NAV_JUMP_DOWN, self.bot.NAV_JUMP_VERIFY,
                      self.bot.NAV_VERT_ALIGN, self.bot.NAV_STUCK):
            self.bot.sub_st = state
            self.bot._patrol_return_goal = None
            self.bot._patrol_point = (100, 116)
            self.assertIsNone(self.bot._smart_attack_tick())

    def test_group_wide_candidates_move_without_adding_attack_votes(self):
        self.bot.set_attack_pattern("group", .1, .2)
        self.assertEqual(self.tick(-170), "smart_chase")
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.bot._vision["group_observation"]["live_count"], 0)
        self.assertFalse(self.keys.attacks)
        self.assertNotEqual(self.tick(-170, dying=-170), "smart_chase")
        self.assertNotIn("left", self.keys.held)

    def test_group_chase_handoff_uses_only_in_box_count_for_skill(self):
        for symmetric in (False, True):
            for second, expected in [(-35, "f3"), (-145, None)]:
                with self.subTest(symmetric=symmetric, second=second):
                    self.setUp()
                    self.bot.set_attack_pattern("group", .1, .2)
                    self.bot.set_group_attack_key("f3", symmetric_key="f3" if symmetric else "")
                    taps = []
                    self.keys.tap = taps.append
                    self.tick()
                    for x, offsets in [(100, (-175, -205)), (100, (-173, -202)), (97, (-122, -154))]:
                        self.assertEqual(self.tick(offsets, x=x), "smart_chase")
                    self.assertEqual(self.keys.held, {"left"})
                    self.assertFalse(taps)
                    for _ in range(12):
                        self.tick((-58, second), x=93, face="left")
                        if taps:
                            break
                    self.assertIsNone(self.bot._smart_chase)
                    self.assertFalse(self.keys.held)
                    self.assertEqual(taps, [expected or self.bot.akey])

    def test_group_walk_stays_continuous_on_waypoint_and_brief_role_jitter(self):
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                self.setUp()
                self.bot.set_attack_pattern("group", .1, .2)
                self.bot.set_group_attack_key("f3", symmetric_key="f3" if symmetric else "")
                self.bot.tgt = (100, 116)
                self.bot._pick_next_target = lambda: setattr(self.bot, "tgt", (150, 116))
                self.tick(x=90)
                self.tick(x=99)
                self.assertEqual(self.tick(45, estimated=True), "patrol_wait_combat")
                self.assertEqual(self.keys.held, {"right"})
                self.tick(x=101)
                self.assertEqual(self.keys.direction_presses, ["right"])
                self.assertFalse(self.keys.attacks)

    def test_regular_fresh_detection_can_chase(self):
        self.assertEqual(self.tick(-180, regular=True), "smart_chase")
        self.assertEqual(self.keys.held, {"left"})

    def test_direction_preserved_for_both_waypoint_paths_and_exit(self):
        for y in (116, 118):
            with self.subTest(y=y):
                self.setUp()
                self.bot.tgt = (100, 116)
                self.bot._pick_next_target = lambda: setattr(self.bot, "tgt", (150, 116))
                self.tick(x=90)
                self.tick(x=99, y=y)
                self.assertEqual(self.keys.held, {"right"})
                self.bot._smart_exit("cleared")
                self.tick(x=101)
                self.assertEqual(self.keys.direction_presses, ["right"])
                self.bot.tgt = (50, 116)
                self.bot._smart_exit("reverse")
                self.assertFalse(self.keys.held)

    def test_short_estimate_keeps_walk_but_sustained_uncertainty_stops(self):
        self.tick()
        self.assertEqual(self.tick(45, estimated=True), "patrol_wait_combat")
        self.assertEqual(self.keys.held, {"right"})
        self.tick()
        self.assertEqual(self.keys.direction_presses, ["right"])
        self.tick(45, estimated=True)
        self.assertEqual(self.tick(45, estimated=True, dt=.13), "patrol_wait_combat")
        self.assertFalse(self.keys.held)
        self.assertFalse(self.keys.attacks)

    def test_chase_survives_single_estimate_but_stops_on_box_entry(self):
        self.tick(-180)
        self.tick(-180, estimated=True)
        self.tick(-172)
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.assertEqual(self.keys.held, {"left"})
        self.tick(-55, face="left")
        self.assertIsNone(self.bot._smart_chase)
        self.assertTrue(self.bot._smart_active)

    def test_group_return_ignores_brief_y_jitter_but_stops_at_destination(self):
        self.bot.set_attack_pattern("group", .1, .2)
        self.bot.set_group_attack_key("f3", symmetric_key="f3")
        self.tick(x=160)
        self.tick(x=160)
        self.assertEqual(self.tick(-180, x=159, y=118), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.tick(-180, x=156), "route_bounds_return")
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.tick(-180, x=147, y=118)
        self.assertFalse(self.keys.held)
        self.assertFalse(self.keys.attacks)

    def test_group_does_not_chase_on_invalid_or_outside_evidence(self):
        for kwargs in (dict(age=.26), dict(wrong=True), dict(dying=-180),
                       dict(pred=True), dict(dy=140), dict(x=58)):
            with self.subTest(kwargs=kwargs):
                self.setUp()
                self.bot.set_attack_pattern("group", .1, .2)
                self.bot.set_group_attack_key("f3", symmetric_key="f3")
                self.assertNotEqual(self.tick(-180, **kwargs), "smart_chase")
                self.assertNotIn("left", self.keys.held)
                self.assertFalse(self.keys.attacks)

    def test_short_dot_dropout_does_not_toggle_return(self):
        self.tick(x=160)
        self.tick(x=160)
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.tick(x=None), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.tick(x=158), "route_bounds_return")
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.tick(x=None)
        self.tick(x=None, dt=.1)
        self.assertFalse(self.keys.held)

    def test_current_map_lane_owns_motion_until_clear_even_during_cooldown(self):
        for pattern in ("normal", "group"):
            with self.subTest(pattern=pattern):
                self.setUp()
                b = self.bot
                b.set_wps({"layers": [{"waypoints": [(95, 149), (146, 148)]}]})
                b.tgt = (146, 148)
                b.set_attack_pattern(pattern, .1, .2)
                b.attack_range_px, b.attack_box_h = 280, 190
                b._directional_edge_until = self.sim.clock.now + .3
                self.assertEqual(self.tick(-320, x=121, y=148), "patrol_wait_combat")
                self.assertFalse(self.keys.held)
                self.assertEqual(self.tick(-320, x=121, y=148, dt=.3), "smart_chase")
                self.assertEqual(self.keys.held, {"left"})
                self.assertEqual(self.tick(-310, x=120, y=148, wrong=True), "patrol_wait_combat")
                self.assertFalse(self.keys.held)
                self.assertEqual(self.tick(-300, x=120, y=148), "smart_chase")
                self.assertNotIn("right", self.keys.direction_presses)
                self.assertEqual(self.tick(x=120, y=148, dt=.17), "patrol_wait_combat")
                self.assertFalse(self.keys.held)
                self.assertEqual(self.tick(x=120, y=148), "nav_horiz")
                self.assertEqual(self.keys.held, {"right"})

    def test_inside_lane_beats_nearer_outside_target_in_attack_box(self):
        for pattern in ("normal", "group"):
            with self.subTest(pattern=pattern):
                self.setUp()
                self.bot.set_attack_pattern(pattern, .1, .2)
                for _ in range(12):
                    self.tick((-60, 38), x=149, face="left")
                    if self.keys.attacks:
                        break
                self.assertEqual(len(self.keys.attacks), 1)
                self.assertLess(self.bot._monster_attack[1], self.sim.player_x)
                self.assertNotIn("right", self.keys.direction_presses)

    def test_terminal_close_contact_cannot_hand_control_to_waypoint_with_other_mob_alive(self):
        self.tick(-50, face="left")
        for _ in range(10):
            if self.bot._close_attack:
                break
            self.tick(-50, face="left")
        attack = self.bot._close_attack
        self.assertIsNotNone(attack)
        now = self.sim.clock.now
        def clear_previous(*args, **kwargs):
            self.bot._vision["close_contact"] = dict(submitted=attack.submitted, stamp=now+.05,
                                                   status="dying", deadline=now+.15)
            return real_tick(*args, **kwargs)
        real_tick = self.bot._smart_attack_tick
        self.bot._smart_attack_tick = clear_previous
        self.assertIn(self.tick(-165, dying=-50), ("smart_chase", "patrol_wait_combat"))
        self.assertNotIn("right", self.keys.direction_presses)
        self.assertEqual(self.bot.tgt, (150, 116))

    def test_lane_target_outside_reach_beats_close_outsider_and_stale_frames(self):
        for pattern in ("normal", "group"):
            for wait in (True, False):
                with self.subTest(pattern=pattern, wait=wait):
                    self.setUp()
                    self.bot.set_attack_pattern(pattern, .1, .2)
                    self.bot.wait_when_no_mob = wait
                    self.assertEqual(self.tick((-180, 42), x=149), "smart_chase")
                    self.assertEqual(self.keys.held, {"left"})
                    self.assertEqual(self.tick(x=147, wrong=True, dt=.45), "patrol_wait_combat")
                    self.assertFalse(self.keys.held)
                    self.assertEqual(self.tick(-130, x=146), "smart_chase")
                    self.assertNotIn("right", self.keys.direction_presses)
                    self.assertFalse(self.keys.attacks)

    def test_wait_in_lane_chases_clears_and_stops_without_advancing_waypoint(self):
        for pattern in ("normal", "group"):
            with self.subTest(pattern=pattern):
                self.setUp()
                self.bot.set_attack_pattern(pattern, .1, .2)
                self.bot.wait_when_no_mob = True
                self.assertEqual(self.tick(44, x=149), "wait_no_mob")
                self.assertEqual(self.tick(-185, x=149), "smart_chase")
                self.assertEqual(self.keys.held, {"left"})
                for _ in range(12):
                    self.tick(-41, face="left", x=140)
                    if self.keys.attacks:
                        break
                self.assertTrue(self.keys.attacks)
                for _ in range(30):
                    event = self.tick(dying=-41, x=140, dt=.15)
                    self.assertNotEqual(event, "nav_horiz")
                self.assertEqual(event, "wait_no_mob")
                self.assertEqual(self.bot.tgt, (150, 116))
                self.assertFalse(self.keys.held)
                self.assertNotIn("right", self.keys.direction_presses)
                self.bot.wait_when_no_mob = False
                self.assertEqual(self.tick(x=140), "nav_horiz")
                self.assertEqual(self.keys.held, {"right"})

    def test_coordinate_wait_recovers_small_overshoot_on_both_edges(self):
        for x, dx, side, back in [(93,400,"right",98), (94,400,"right",98),
                                   (147,-400,"left",143), (148,-400,"left",143)]:
            with self.subTest(x=x):
                self.setUp()
                self.bot.set_wps({"layers": [{"waypoints": [(95,149),(146,148)]}]})
                self.bot.tgt = (146,148)
                self.bot.wait_when_no_mob = True
                self.bot.attack_range_px = 280
                self.assertEqual(self.tick(dx, x=x, y=148), "patrol_wait_combat")
                self.assertFalse(self.keys.held)
                self.assertEqual(self.tick(dx, x=x, y=148), "route_bounds_return")
                self.assertEqual(self.keys.held, {side})
                self.tick(dx, x=back, y=148)
                self.assertEqual(self.tick(dx, x=back, y=148), "smart_chase")
                self.assertFalse(self.keys.attacks)

    def test_turn_pulse_survives_missing_side_without_extending_it_or_attacking_ghost(self):
        for wait in (True, False):
            for returns in (True, False):
                self.setUp()
                self.bot.wait_when_no_mob = wait
                self.tick(55)
                self.tick(-42, dt=.065)
                self.assertEqual(self.keys.direction_presses, ["right"])
                self.assertFalse(self.keys.attacks)
                for _ in range(3):
                    self.tick((55, -45) if returns else -45, dt=.065)
                if returns:
                    self.assertEqual(self.keys.direction_presses, ["right"])
                    self.assertEqual(self.keys.attacks, ["right"])
                else:
                    self.assertEqual(self.keys.direction_presses[:2], ["right", "left"])
                    self.assertNotIn("right", self.keys.attacks)

    def test_fresh_far_target_bypasses_empty_lane_hold_after_attack_cooldown(self):
        for pattern in ("normal", "group"):
            for wait in (True, False):
                self.setUp()
                b = self.bot
                b.wait_when_no_mob = wait
                b.set_attack_pattern(pattern, .1, .2)
                b._smart_active = True
                b._smart_seen_t = self.sim.clock.now
                b._smart_hold_until = self.sim.clock.now + .55
                b._smart_burst_until = self.sim.clock.now + .09
                self.assertEqual(self.tick(-210), "smart_burst")
                self.assertFalse(self.keys.held)
                self.assertEqual(self.tick(-210), "smart_chase")
                self.assertEqual(self.keys.held, {"left"})
                self.assertFalse(self.keys.attacks)

    def test_normal_lane_keeps_attacking_same_side_until_dead_then_switches(self):
        for wait in (True, False):
            self.setUp()
            self.bot.wait_when_no_mob = wait
            for i in range(15):
                self.tick(60 if i < 5 else (-30, 60), face="right", dt=.08)
            self.assertGreaterEqual(len(self.keys.attacks), 2)
            self.assertEqual(set(self.keys.attacks), {"right"})
            self.assertEqual(self.keys.direction_presses, ["right"])
            before = len(self.keys.attacks)
            for _ in range(10):
                self.tick(-30, dying=60, face="left", dt=.08)
            self.assertEqual(self.keys.direction_presses, ["right", "left"])
            self.assertEqual(set(self.keys.attacks[before:]), {"left"})
