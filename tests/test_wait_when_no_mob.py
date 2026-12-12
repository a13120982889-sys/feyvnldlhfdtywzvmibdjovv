import unittest
from types import SimpleNamespace

from test_combat_handoff_simulation import Simulation


class WaitWhenNoMobTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(2651)
        self.bot = self.sim.bot
        self.keys = self.sim.keys
        self.bot.set_wps({"layers": [{"waypoints": [(100, 116), (140, 116)]}]})
        self.bot.tgt = (140, 116)
        self.bot.blind_attack = False
        self.bot.human_idle_on = False
        self.bot.set_attack_pattern("normal", .1, .2)

    def tick(self, *, point=(115, 116), seen=None, dying=None, current=True, stale_age=0.,
             packet=None, wrong_sequence=False, provisional=False, interval=.1):
        self.sim.advance(interval)
        now = self.sim.clock.now
        stamp = now - stale_age
        self.bot._dot_sample_at = now
        self.bot._dot_confidence = .93
        bbox = (self.sim.player_x - 13, self.sim.player_y, 26, 56)
        self.bot._vision = {
            "capture_ts": stamp, "map_id": "map", "regular_monsters_current": current,
            "timing": {"capture_epoch": 1, "capture_sequence": 8, "captured_mono": stamp},
            "player": SimpleNamespace(bbox=bbox, locked=True, predicted=False, face="right",
                                      face_score=.9, face_margin=.5),
            "monsters": self.sim.mob_boxes(seen), "provisional_role_frame": provisional,
            "group_observation_required": packet == "group",
        }
        if packet is not None:
            self.bot._vision[f"{packet}_observation"] = {
                "capture_ts": stamp, "captured_mono": stamp, "capture_epoch": 1,
                "capture_sequence": 7 if wrong_sequence else 8, "map_id": "map", "owner_bbox": bbox,
                "owner_state": "confirmed", "position_source": "confirmed", "owner_age_s": 0.,
                "live_mobs": tuple(self.sim.mob_boxes(seen)), "dying_mobs": tuple(self.sim.mob_boxes(dying)),
                "dying_supported": True,
            }
        return self.bot._cruise(True, point)["event"]

    def test_missing_or_off_setting_keeps_normal_horizontal_patrol(self):
        self.assertFalse(self.bot.wait_when_no_mob)
        self.assertEqual(self.tick(), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})
        del self.bot.wait_when_no_mob
        self.assertEqual(self.tick(), "nav_horiz")
        self.assertEqual(self.keys.held, {"right"})

    def test_wait_stops_only_horizontal_movement_and_fresh_target_wakes_attack(self):
        self.bot.wait_when_no_mob = True
        self.keys.hold("right")
        self.keys.hold("ctrl")
        self.assertEqual(self.tick(), "wait_no_mob")
        self.assertEqual(self.keys.held, {"ctrl"})
        self.keys.release("ctrl")
        for _ in range(22):
            self.assertEqual(self.tick(interval=.25), "wait_no_mob")
        self.assertLess(self.sim.clock.now - self.bot._nav_t0, .25)
        self.assertIsNone(self.bot._stuck_last_x)
        self.assertEqual(self.keys.attacks, [])
        self.assertEqual(self.tick(seen=45), "smart_turn")
        for _ in range(5):
            event = self.tick(seen=45)
            self.assertNotEqual(event, "wait_no_mob")
            if event == "smart_attack":
                break
        self.assertEqual(self.keys.attacks, ["right"])

    def test_enabled_wait_does_not_consume_first_outside_boundary_probe(self):
        self.bot.wait_when_no_mob = True
        self.assertNotEqual(self.tick(point=(149, 116)), "wait_no_mob")
        self.assertIsNotNone(self.bot._patrol_bounds_probe)
        self.assertEqual(self.tick(point=(149, 116)), "route_bounds_return")
        self.assertEqual(self.keys.held, {"left"})

    def test_unknown_or_stale_is_not_a_confirmed_empty_frame(self):
        self.bot.wait_when_no_mob = True
        self.assertEqual(self.tick(current=False), "patrol_wait_combat")
        self.assertEqual(self.tick(stale_age=.26), "patrol_wait_combat")
        self.assertEqual(self.tick(provisional=True), "patrol_wait_combat")
        self.assertEqual(self.tick(packet="directional", wrong_sequence=True), "patrol_wait_combat")
        self.assertFalse(self.keys.held)
        self.assertEqual(self.tick(packet="directional", current=False), "wait_no_mob")
        # 115 + 500/16 is outside the lane, 115 + 300/16 is inside.
        self.assertEqual(self.tick(packet="directional", current=False, seen=500), "wait_no_mob")
        self.assertEqual(self.tick(packet="directional", current=False, seen=300), "smart_chase")
        self.assertFalse(self.keys.attacks)

    def test_group_wait_uses_its_current_packet_and_respects_detected_live_target(self):
        self.bot.wait_when_no_mob = True
        self.bot.set_attack_pattern("group", .1, .2)
        self.assertEqual(self.tick(current=False, packet="group", wrong_sequence=True), "patrol_wait_combat")
        self.assertEqual(self.tick(current=False, packet="group"), "wait_no_mob")
        self.assertNotEqual(self.tick(current=False, packet="group", seen=50), "wait_no_mob")

    def test_wait_yields_when_navigation_or_combat_committed_its_keys(self):
        self.bot.wait_when_no_mob = True
        self.bot._buff_cast_until = self.sim.clock.now + .4
        self.assertNotEqual(self.tick(), "wait_no_mob")
        self.bot._buff_cast_until = 0.
        self.bot._attack_jump_until = self.sim.clock.now + .4
        self.assertNotEqual(self.tick(), "wait_no_mob")
        self.bot._attack_jump_until = 0.
        self.bot.vision_enabled = False
        self.assertEqual(self.tick(), "nav_horiz")
