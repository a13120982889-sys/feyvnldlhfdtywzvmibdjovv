import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from test_combat_handoff_simulation import Simulation


class PatrolCombatPriorityTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(2651)
        self.bot = self.sim.bot
        self.bot.set_wps({"layers": [{"waypoints": [(125, 116), (126, 116)]}]})
        self.bot.tgt = (126, 116)
        self.bot.blind_attack = False
        self.bot.set_attack_pattern("normal", .10, .20)
        self.bot.SMART_ATTACK_TIMES = 1
        self.bot.SMART_CLEAR_MIN = self.bot.SMART_CLEAR_MAX = .40
        self.bot.SMART_NORMAL_TURN_HOLD_MIN = self.bot.SMART_NORMAL_TURN_HOLD_MAX = .13
        self.keys = self.sim.keys
        self.sequence = 0

    def tick(self, *, seen=(), dead=(), offset=0., status="confirmed", in_packet=None, interval=.10,
             provisional=False, match_sequence=True, motion_position=(132, 116), death_supported=True,
             packet_available=True, regular_current=False, stop_source=None, stop_reason=None,
             stop_visual_age=.12, stop_matches=True, y_offset=0):
        self.sim.advance(interval)
        now = self.sim.clock.now
        self.bot._dot_sample_at = now
        self.bot._dot_confidence = .93
        self.sequence += 1
        group = self.bot.attack_pattern == "group"
        owner = (self.sim.player_x - 13, self.sim.player_y, 26, 56)
        player = SimpleNamespace(
            bbox=owner, face="right", face_score=.90, face_margin=.50, locked=True,
            predicted=status == "estimated", prediction_source="held" if status == "estimated" else "",
            predicted_feet=(self.sim.player_x, self.sim.player_y + 56) if status == "estimated" else None,
        ) if status != "lost" else None
        position = "held" if status == "estimated" else "confirmed"
        rows = tuple((score, x, y + y_offset, width, height)
                     for score, x, y, width, height in self.sim.mob_boxes(seen))
        packet = {
            "scope": ("map", 7), "map_id": "map", "capture_epoch": 7,
            "capture_sequence": self.sequence if match_sequence else self.sequence - 1,
            "capture_ts": now - offset, "captured_mono": now - offset,
            "owner_bbox": owner, "owner_age_s": .08 if status == "estimated" else 0.,
            "owner_state": position, "position_source": position, "player_status": status,
            "live_mobs": rows if in_packet is None else tuple(self.sim.mob_boxes(in_packet)),
            "dying_mobs": tuple(self.sim.mob_boxes(dead)), "dying_supported": death_supported,
        }
        self.bot._vision = {
            "map_id": "map", "player": player, "monsters": rows, "capture_ts": now - offset,
            "timing": {"capture_epoch": 7, "capture_sequence": self.sequence, "captured_mono": now - offset},
            "group_observation_required": group and packet_available, "provisional_role_frame": provisional,
            "regular_monsters_current": regular_current,
            "group_observation" if group else "directional_observation": packet if packet_available else None,
        }
        if stop_source is not None:
            self.bot._vision["patrol_stop_observation"] = {
                **packet, "position_source": stop_source, "owner_age_s": 0.0,
                "visual_lock_age_s": stop_visual_age, "live_mobs": rows,
            }
            self.bot._vision["role_estimate_diagnostic"] = SimpleNamespace(reason=stop_reason)
            if player is not None:
                player.prediction_source = stop_source
                player.patrol_stop_feet = player.predicted_feet if stop_matches else (-12, -12)
        return self.bot._cruise(True, motion_position)["event"]

    def prime_boundary(self):
        self.tick(status="lost")
        self.assertIsNone(self.bot._patrol_return_goal)

    def start_return(self):
        self.prime_boundary()
        self.assertEqual(self.tick(status="lost"), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})

    def test_live_target_preempts_return_without_selecting_nearer_death_box(self):
        self.prime_boundary()
        self.assertEqual(self.tick(seen=(-25, 60), dead=-25), "smart_turn")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.bot._smart_target_x, self.sim.player_x + 60)
        self.assertIsNone(self.bot._patrol_return_side)
        turn = self.bot._smart_turn_request
        self.assertEqual(self.tick(seen=(-25, 58), dead=-25, interval=.05), "smart_turn")
        self.assertIs(self.bot._smart_turn_request, turn)
        self.assertEqual(self.keys.held, {"right"})

        self.assertEqual(self.tick(seen=58, dead=58, interval=.03), "route_bounds_wait_attack")
        self.assertIs(self.bot._smart_turn_request, turn)
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.tick(seen=58, interval=.08), "smart_attack")
        self.assertEqual(len(self.keys.attacks), 1)

    def test_fresh_live_target_retains_cooldown_then_return_waits_out_committed_tap(self):
        receipt = self.keys.tap

        def accepted_tap(key):
            receipt(key)
            return self.sim.clock.now + .12

        self.keys.tap = accepted_tap
        self.bot.normal_attack_interval = (.30, .30)
        self.prime_boundary()
        self.assertEqual(self.tick(seen=55), "smart_turn")
        self.assertEqual(self.tick(seen=55, interval=.16), "smart_attack")
        self.assertEqual(self.tick(seen=55, interval=.03), "smart_burst")
        self.assertEqual(self.tick(seen=55, dead=55, interval=.02), "route_bounds_wait_attack")
        self.assertEqual(self.tick(seen=55, dead=55, interval=.16), "route_bounds_wait_attack")
        self.assertEqual(self.tick(seen=55, dead=55, interval=.12), "smart_hold")
        self.assertEqual(self.keys.held, set())

    def test_active_target_in_fifteen_percent_outer_reach_keeps_the_turn(self):
        self.bot.attack_range_px = 100
        self.prime_boundary()
        self.assertEqual(self.tick(seen=90), "smart_turn")
        turn = self.bot._smart_turn_request
        self.assertEqual(self.tick(seen=110, interval=.05), "smart_turn")
        self.assertIs(self.bot._smart_turn_request, turn)
        self.assertEqual(self.tick(seen=110, interval=.11), "smart_attack")
        self.assertEqual(len(self.keys.attacks), 1)

    def test_clear_requires_distinct_frames_after_last_seen_grace(self):
        self.prime_boundary()
        self.assertEqual(self.tick(seen=55), "smart_turn")
        self.assertEqual(self.tick(seen=55, dead=55, interval=.18), "smart_hold")
        self.assertEqual(self.tick(seen=55, dead=55, interval=.19), "smart_hold")
        self.assertEqual(self.bot._smart_missed, 0)
        self.assertEqual(self.tick(seen=55, dead=55, interval=.05), "smart_hold")
        self.assertEqual(self.bot._smart_missed, 1)
        self.assertEqual(self.tick(seen=55, dead=55, interval=.05, offset=.05), "smart_hold")
        self.assertEqual(self.bot._smart_missed, 1)
        self.assertEqual(self.tick(seen=55, dead=55, interval=.05), "smart_hold")
        self.assertEqual(self.bot._smart_missed, 2)
        self.assertEqual(self.tick(seen=55, dead=55, interval=.05), "route_bounds_return")
        self.assertFalse(self.bot._smart_active)
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.keys.attacks, [])

    def test_missing_evidence_preserves_real_turn_hold_and_has_absolute_clear_deadline(self):
        self.prime_boundary()
        self.assertEqual(self.tick(seen=55), "smart_turn")
        original_turn = self.bot._smart_turn_request
        self.assertEqual(self.tick(seen=55, interval=.05, packet_available=False), "route_bounds_wait_attack")
        self.assertIs(self.bot._smart_turn_request, original_turn)
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.tick(seen=55, interval=.10, packet_available=False), "route_bounds_wait_clear")
        self.assertIsNotNone(self.bot._smart_released_turn)
        self.assertTrue(self.bot._smart_released_turn[2])
        self.assertEqual(self.keys.held, set())
        for _ in range(4):
            self.assertEqual(self.tick(seen=55, packet_available=False), "route_bounds_wait_clear")
        self.assertEqual(self.tick(seen=55, interval=.12, packet_available=False), "route_bounds_return")
        self.assertFalse(self.bot._smart_active)
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.keys.attacks, [])

    def test_estimate_can_stop_once_briefly_without_starting_attack_or_turn(self):
        self.prime_boundary()
        real_tick = self.bot._smart_attack_tick
        self.bot._smart_attack_tick = Mock(wraps=real_tick)
        self.assertEqual(self.tick(seen=45, status="estimated"), "route_bounds_wait_combat")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.tick(seen=45, status="estimated", interval=.08), "route_bounds_wait_combat")
        self.assertEqual(self.tick(seen=45, status="estimated", interval=.11), "route_bounds_return")
        self.assertEqual(self.tick(seen=45, status="estimated", interval=.08), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})
        self.bot._smart_attack_tick.assert_not_called()
        self.assertEqual(self.keys.attacks, [])

    def test_estimate_requires_fresh_independent_evidence_and_usable_owner(self):
        for options in ({"offset": .26}, {"provisional": True}, {"match_sequence": False},
                        {"death_supported": False}, {"in_packet": ()}, {"dead": 45}):
            with self.subTest(options=options):
                self.setUp()
                self.prime_boundary()
                self.assertEqual(self.tick(seen=45, status="estimated", **options), "route_bounds_return")
                self.assertEqual(self.keys.held, {"left"})

    def test_estimated_pause_hands_over_only_when_confirmed(self):
        self.prime_boundary()
        self.assertEqual(self.tick(seen=45, status="estimated"), "route_bounds_wait_combat")
        self.assertFalse(self.bot._smart_active)
        self.assertEqual(self.tick(seen=45, status="confirmed", interval=.05), "smart_turn")
        self.assertTrue(self.bot._smart_active)
        self.assertEqual(self.keys.held, {"right"})

    def test_no_packet_fallback_requires_confirmed_fresh_backend_detection(self):
        for status, fresh, offset, eligible in (("confirmed", True, 0., True), ("confirmed", False, 0., False),
                                               ("estimated", True, 0., False), ("confirmed", True, .26, False)):
            with self.subTest(status=status, fresh=fresh, offset=offset):
                self.setUp()
                self.prime_boundary()
                event = self.tick(seen=50, status=status, offset=offset, packet_available=False, regular_current=fresh)
                self.assertEqual(event, "smart_turn" if eligible else "route_bounds_return")

    def test_authoritative_empty_packet_prevents_generic_fallback(self):
        self.prime_boundary()
        self.assertEqual(self.tick(seen=50, in_packet=(), regular_current=True), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})

    def test_inside_route_short_hold_requires_evidence_and_never_rearms_on_fresh_estimates(self):
        self.bot.set_wps({"layers": [{"waypoints": [(100, 116), (126, 116)]}]})
        self.bot.tgt = (126, 116)
        point = (109, 116)
        self.assertEqual(self.tick(status="lost", motion_position=point), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.tick(seen=55, status="estimated", packet_available=False,
                                   regular_current=True, motion_position=point), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})
        self.keys.release("right")
        self.assertEqual(self.tick(seen=55, status="estimated", motion_position=point), "patrol_wait_combat")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.tick(seen=55, status="estimated", motion_position=point, interval=.08), "patrol_wait_combat")
        self.assertEqual(self.tick(seen=55, status="estimated", motion_position=point, interval=.11), "nav_horiz")
        self.assertEqual(self.tick(seen=55, status="estimated", motion_position=point), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.keys.attacks, [])
        self.assertEqual(self.tick(status="confirmed", motion_position=point), "nav_horiz")
        self.assertEqual(self.tick(seen=55, status="estimated", motion_position=point), "patrol_wait_combat")

    def test_stop_only_packet_can_pause_estimated_but_never_authorizes_attack(self):
        for source, reason, is_provisional in (("world", "moving_world_observation", True),
                                               ("held", "world_settling_hold", True),
                                               ("flow", "optical_flow", False)):
            with self.subTest(source=source):
                self.setUp()
                self.prime_boundary()
                real_tick = self.bot._smart_attack_tick
                self.bot._smart_attack_tick = Mock(wraps=real_tick)
                settings = {"stop_source": source, "stop_reason": reason, "provisional": is_provisional,
                            "packet_available": False}
                self.assertEqual(self.tick(seen=45, status="estimated", **settings), "route_bounds_wait_combat")
                self.assertEqual(self.tick(seen=45, status="estimated", interval=.19, **settings), "route_bounds_return")
                self.bot._smart_attack_tick.assert_not_called()
                self.assertEqual(self.keys.attacks, [])

    def test_estimated_group_stop_uses_current_foot_proof_not_previous_box_range(self):
        self.bot.set_attack_pattern("group", .10, .20)
        self.bot.set_group_attack_key("s", symmetric_key="s")
        self.prime_boundary()
        self.assertEqual(self.tick(seen=45, status="estimated", in_packet=(),
                                   stop_source="flow", stop_reason="optical_flow"), "route_bounds_wait_combat")
        self.assertEqual(self.keys.attacks, [])
        self.assertFalse(self.bot._smart_active)

    def test_long_stop_only_world_needs_current_projection_and_validated_age(self):
        options = {"stop_source": "world", "stop_reason": "moving_world_observation",
                   "provisional": True, "packet_available": False}
        for age, offset, match, expected in ((2.5, .05, True, "route_bounds_return"),
                                             (2.4, 0., False, "route_bounds_return"),
                                             (2.4, 0., True, "route_bounds_wait_combat")):
            with self.subTest(age=age, offset=offset, match=match):
                self.setUp()
                self.prime_boundary()
                self.assertEqual(self.tick(seen=45, status="estimated", stop_visual_age=age, offset=offset,
                                           stop_matches=match, **options), expected)

    def test_stop_only_packet_cannot_override_untrusted_provisional_reason(self):
        for reason in ("capture_not_new", "minimap_excursion_pending", "world_projection_drift"):
            with self.subTest(reason=reason):
                self.setUp()
                self.prime_boundary()
                self.assertEqual(self.tick(seen=45, status="estimated", packet_available=False,
                                           provisional=True, stop_source="world", stop_reason=reason),
                                 "route_bounds_return")

    def test_owned_return_ignores_outside_box_and_unconfirmed_close_targets(self):
        self.start_return()
        goal = self.bot._patrol_return_goal
        for options in ({"seen": 80}, {"seen": 55, "y_offset": 41},
                        {"seen": 30, "status": "estimated"}, {"seen": 30, "offset": .26},
                        {"seen": 30, "in_packet": ()}, {"seen": 30, "dead": 30},
                        {"seen": 30, "packet_available": False, "regular_current": True}):
            with self.subTest(options=options):
                self.assertEqual(self.tick(**options), "route_bounds_return")
                self.assertEqual(self.bot._patrol_return_goal, goal)
                self.assertEqual(self.keys.held, {"left"})
                self.assertEqual(self.keys.attacks, [])
        self.assertFalse(self.bot._smart_active)

    def test_in_box_target_interrupts_latched_return_until_combat_clears(self):
        self.start_return()
        goal = self.bot._patrol_return_goal
        self.assertEqual(self.tick(seen=(-78, 62)), "smart_turn")
        self.assertEqual(self.bot._smart_target_x, self.sim.player_x + 62)
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.bot._patrol_return_goal, goal)
        turn = self.bot._smart_turn_request
        self.assertEqual(self.tick(seen=(-78, 62), interval=.06), "smart_turn")
        self.assertIs(self.bot._smart_turn_request, turn)
        self.assertEqual(self.tick(seen=(-78, 62), interval=.10), "smart_attack")
        self.assertEqual(len(self.keys.attacks), 1)
        for _ in range(11):
            event = self.tick(seen=-78, motion_position=(126, 116))
            self.assertEqual(self.bot._patrol_return_goal, goal)
            self.assertNotEqual(event, "smart_attack")
            if event == "route_bounds_return":
                break
        else:
            self.fail("An out-of-box monster prevented resuming the return")
        self.assertEqual(len(self.keys.attacks), 1)
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.tick(seen=-78, motion_position=(125, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertNotEqual(self.tick(seen=-78, motion_position=(125, 116)), "route_bounds_wait_position")
        self.assertIsNone(self.bot._patrol_return_goal)

    def test_estimated_fallback_cannot_use_an_unfiltered_previous_target_during_return(self):
        self.start_return()
        self.assertEqual(self.tick(seen=30), "smart_turn")
        self.assertEqual(self.tick(seen=30, interval=.16), "smart_attack")
        self.assertIsNotNone(self.bot._patrol_return_goal)
        self.tick(seen=(30, 72), status="estimated", interval=.12)
        self.bot._smart_burst_until = 0.
        unfiltered_repeat = Mock(return_value=True)
        self.bot._try_directional_world_repeat = unfiltered_repeat
        close_only = tuple(self.sim.mob_boxes(30))
        self.assertEqual(self.bot._smart_attack_tick(patrol_observation=(None, close_only))["event"], "smart_hold")
        unfiltered_repeat.assert_not_called()

    def test_latched_return_does_not_start_a_generic_fight_during_route_recovery(self):
        self.start_return()
        self.assertEqual(self.tick(seen=72), "route_bounds_return")
        self.bot.sub_st = self.bot.NAV_STUCK
        self.keys.release("left")
        self.assertIsNone(self.bot._smart_attack_tick())
        self.assertEqual(self.bot.sub_st, self.bot.NAV_STUCK)
        self.assertEqual(self.keys.attacks, [])
        self.assertEqual(self.keys.held, set())

    def test_symmetric_combat_during_return_counts_only_targets_in_visible_box(self):
        self.bot.set_attack_pattern("group", .10, .20)
        self.bot.set_group_attack_key("s", symmetric_key="s")
        self.start_return()
        self.assertEqual(self.tick(seen=(-58, 62, 82)), "smart_attack")
        self.assertEqual(self.bot._symmetric_evidence.live, tuple(self.sim.mob_boxes((-58, 62))))
        self.assertEqual(self.keys.held, set())
        self.assertEqual(len(self.keys.attacks), 1)
        self.assertIsNotNone(self.bot._patrol_return_goal)

    def test_symmetric_skill_uses_fresh_group_packet_while_outside(self):
        self.bot.set_attack_pattern("group", .10, .20)
        self.bot.set_group_attack_key("s", symmetric_key="s")
        self.prime_boundary()
        self.assertEqual(self.tick(seen=(-55, 60)), "smart_attack")
        self.assertEqual(len(self.keys.attacks), 1)
        self.assertEqual(self.keys.held, set())
