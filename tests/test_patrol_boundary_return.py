import unittest

from test_combat_handoff_simulation import Simulation


class PatrolBoundaryReturnTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(2651)
        self.bot = self.sim.bot
        self.bot.set_wps({"layers": [{"waypoints": [(125, 116), (126, 116)]}]})
        self.bot.tgt = (126, 116)
        self.bot._smart_attack_tick = lambda: {"event": "smart_attack"}
        self.keys = self.sim.keys

    def poll(self, point, *, fresh=True, confidence=.90, interval=.10):
        self.sim.advance(interval)
        if fresh:
            self.bot._dot_sample_at = self.sim.clock.now
        self.bot._dot_confidence = confidence
        return self.bot._cruise(point is not None, point)["event"]

    def test_one_pixel_span_waits_for_two_samples_and_returns_before_combat(self):
        self.assertEqual(self.poll((128, 116)), "smart_attack")
        self.assertEqual(self.poll((139, 116)), "smart_attack")
        self.assertEqual(self.poll((139, 116), fresh=False, interval=.02), "smart_attack")
        self.bot.fast_move = True
        self.bot.move_type = "闪现"
        self.assertEqual(self.poll((139, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.keys.attacks, [])
        self.assertEqual(self.bot.tgt, (126, 116))
        self.assertEqual(self.poll((128, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((126, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})
        self.assertEqual(self.poll((125, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((125, 116), fresh=False), "route_bounds_wait_position")
        self.assertEqual(self.poll((125, 116)), "smart_attack")
        self.assertIsNone(self.bot._patrol_return_goal)

    def test_left_boundary_returns_right_until_the_inner_half(self):
        self.assertEqual(self.poll((122, 116)), "smart_attack")
        self.assertEqual(self.poll((122, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.poll((124, 116)), "route_bounds_return")
        self.assertEqual(self.poll((125, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.poll((126, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((126, 116)), "smart_attack")
        self.assertEqual(self.poll((123, 116)), "smart_attack")

    def test_wide_lane_requires_three_pixels_inward_and_accepts_one_pixel_arrival_jitter(self):
        self.bot.set_wps({"layers": [{"waypoints": [(44, 116), (53, 116)]}]})
        self.bot.tgt = (53, 116)
        self.assertEqual(self.poll((40, 116)), "smart_attack")
        self.assertEqual(self.poll((41, 116)), "route_bounds_return")
        self.assertEqual(self.bot._patrol_return_goal, ((0, 44, 53), "right", 47))
        self.assertEqual(self.poll((44, 116)), "route_bounds_return")
        self.assertEqual(self.poll((45, 116)), "route_bounds_return")
        self.assertEqual(self.poll((46, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.poll((47, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((46, 116)), "smart_attack")
        self.assertIsNone(self.bot._patrol_return_goal)

    def test_overshoot_stops_immediately_and_needs_two_fresh_positions_before_reversing(self):
        self.assertEqual(self.poll((130, 116)), "smart_attack")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.poll((127, 116)), "route_bounds_return")
        self.assertEqual(self.poll((123, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((123, 116), fresh=False), "route_bounds_wait_position")
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.assertEqual(self.poll((127, 116)), "route_bounds_wait_position")
        self.assertEqual(self.poll((123, 116)), "route_bounds_wait_position")
        self.assertEqual(self.keys.direction_presses, ["left"])
        self.assertEqual(self.poll((123, 116)), "route_bounds_return")
        self.assertEqual(self.poll((124, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"right"})
        self.assertEqual(self.keys.direction_presses, ["left", "right"])
        self.assertEqual(self.poll((125, 116)), "route_bounds_wait_position")
        self.assertEqual(self.poll((125, 116)), "smart_attack")

    def test_return_from_a_long_position_pause_does_not_trigger_stuck_recovery(self):
        self.assertEqual(self.poll((130, 116)), "smart_attack")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.poll(None, interval=self.bot.STUCK_WINDOW_SEC + .2), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll((130, 116)), "route_bounds_wait_position")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.bot.sub_st, self.bot.NAV_HORIZ)
        self.assertEqual(self.keys.held, {"left"})

    def test_return_destination_latches_during_the_direction_key_switch_gap(self):
        hold_direction = self.bot._human_hold_dir
        self.bot._human_hold_dir = lambda side, now: False
        self.assertEqual(self.poll((130, 116)), "smart_attack")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.bot._patrol_return_goal, ((0, 125, 126), "left", 125.5))
        self.assertIsNone(self.bot._patrol_return_side)
        self.assertEqual(self.keys.held, set())
        self.bot._human_hold_dir = hold_direction
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})

    def test_stale_or_missing_position_releases_keys_until_new_confirmation(self):
        self.assertEqual(self.poll((129, 116)), "smart_attack")
        self.assertEqual(self.poll((129, 116)), "route_bounds_return")
        self.assertEqual(self.poll((129, 116), fresh=False, interval=.26), "route_bounds_wait_position")
        self.assertEqual(self.keys.held, set())
        self.assertEqual(self.poll(None), "route_bounds_wait_position")
        self.assertEqual(self.poll((129, 116), confidence=.50), "route_bounds_wait_position")
        self.assertEqual(self.poll((129, 116)), "route_bounds_wait_position")
        self.assertEqual(self.poll((129, 116)), "route_bounds_return")
        self.assertEqual(self.keys.direction_presses, ["left", "left"])

    def test_other_floor_and_degenerate_span_do_not_claim_movement(self):
        self.bot.set_wps({"layers": [{"waypoints": [(125, 116), (126, 116)]},
                                    {"waypoints": [(112, 92), (140, 92)]}]})
        self.bot.tgt = (126, 116)
        self.assertEqual(self.poll((146, 92)), "smart_attack")
        self.assertEqual(self.poll((146, 92)), "smart_attack")
        self.bot.set_wps({"layers": [{"waypoints": [(125, 116), (125, 116)]}]})
        self.bot.tgt = (125, 116)
        self.assertEqual(self.poll((133, 116)), "smart_attack")
        self.assertEqual(self.poll((133, 116)), "smart_attack")
        self.assertEqual(self.keys.direction_presses, [])

    def test_return_does_not_take_over_vertical_or_recovery_movement(self):
        self.assertEqual(self.poll((130, 116)), "smart_attack")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.keys.release("left")
        self.keys.hold("up")
        self.bot.sub_st = self.bot.NAV_CLIMBING
        self.assertIsNone(self.bot._patrol_bounds_return(True, (130, 116)))
        self.assertEqual(self.keys.held, {"up"})
        self.keys.release("up")
        self.bot.sub_st = self.bot.NAV_HORIZ
        self.bot._route_recovery_next_at = self.sim.clock.now + .5
        current_goal = self.bot._patrol_return_goal
        self.assertEqual(self.poll((130, 116)), "route_bounds_wait_attack")
        self.assertEqual(self.poll((130, 116)), "route_bounds_wait_attack")
        self.assertEqual(self.bot._patrol_return_goal, current_goal)
        self.assertEqual(self.keys.direction_presses, ["left"])

    def test_fresh_outside_position_takes_priority_over_passive_role_wait(self):
        self.bot._smart_role_wait_deadline = self.sim.clock.now - .20
        self.bot._smart_attack_tick = lambda: {"event": "smart_wait_role"}
        self.assertEqual(self.poll((130, 116)), "smart_wait_role")
        self.assertIsNotNone(self.bot._smart_role_wait_deadline)
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertIsNone(self.bot._smart_role_wait_deadline)
        self.assertEqual(self.keys.held, {"left"})

    def test_return_waits_for_committed_attack_to_finish(self):
        self.assertEqual(self.poll((130, 116)), "smart_attack")
        self.bot._smart_burst_tap_end = self.sim.clock.now + .25
        self.keys.hold("A")
        self.assertEqual(self.poll((130, 116)), "route_bounds_wait_attack")
        self.assertEqual(self.keys.held, {"A"})
        self.assertEqual(self.poll((130, 116)), "route_bounds_wait_attack")
        self.keys.release("A")
        self.assertEqual(self.poll((130, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})


if __name__ == "__main__":
    unittest.main()
