from dataclasses import dataclass
from threading import Lock
import unittest

from test_combat_handoff_simulation import CONTROLLER_CODE, Simulation, other


class StationaryDirectionalCombatTests(unittest.TestCase):
    def confirmed_contact(self, *, tap_accepted=True):
        sim = Simulation(9220)
        bot = sim.bot
        tap = sim.keys.tap

        def queue_attack(key):
            if tap_accepted:
                tap(key)
                return sim.clock.now + .15
            return None

        sim.keys.tap = queue_attack
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        frame = {"map_id": "tomb", "timing": {"capture_epoch": 2}}
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset, frame_data=frame)
        self.assertFalse(bot._stationary_directional_combat())
        sim.observe(sim.side, offset, span=.19, frame_data=frame)
        self.assertEqual(sim.keys.attacks, [sim.side] if tap_accepted else [])
        self.assertEqual(bool(bot._stationary_directional_combat()), tap_accepted)
        return sim, frame

    def test_normal_confirmed_contact_can_retain_position_through_short_occlusion(self):
        sim, frame = self.confirmed_contact()
        offset = sim.sign * 42
        sim.observe(None, offset, span=.40, predicted_player=True, frame_data=frame)
        self.assertTrue(sim.bot._stationary_directional_combat())
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.advance(.599)
        self.assertTrue(sim.bot._stationary_directional_combat())
        sim.advance(.002)
        self.assertIsNone(sim.bot._stationary_directional_combat())

    def test_position_lease_expiry_starts_at_the_queued_confirmed_attack(self):
        sim, _ = self.confirmed_contact()
        bot = sim.bot
        contact = bot._directional_contact
        deadline = contact.submitted_at + 1.0
        bot._smart_prev_inrange = False
        bot._smart_inrange_t = 0.
        sim.advance(.60)
        self.assertAlmostEqual(bot._stationary_directional_combat(), deadline)

        bot._directional_world_repeat_used = True
        player = bot._vision_player()
        player.predicted = True
        bot._submit_smart_attack(sim.clock.now, sim.mob_boxes(sim.sign * 42)[0], player, "", 1,
                                 directional_followup=True)
        self.assertIs(bot._directional_contact, contact)
        self.assertAlmostEqual(bot._stationary_directional_combat(), deadline)
        self.assertTrue(bot._directional_world_repeat_used)
        sim.advance(.399)
        self.assertAlmostEqual(bot._stationary_directional_combat(), deadline)
        sim.advance(.002)
        self.assertIsNone(bot._stationary_directional_combat())

    def test_rejected_tap_does_not_grant_a_position_lease(self):
        sim, _ = self.confirmed_contact(tap_accepted=False)
        self.assertIsNone(sim.bot._stationary_directional_combat())

    def test_released_movement_needs_another_confirmed_attack(self):
        sim, frame = self.confirmed_contact()
        bot = sim.bot
        sim.keys.hold("down")
        self.assertIsNone(bot._stationary_directional_combat())
        sim.keys.release("down")
        sim.advance(.35)
        self.assertIsNone(bot._stationary_directional_combat())
        sim.observe(sim.side, sim.sign * 42, frame_data=frame)
        self.assertEqual(sim.keys.attacks, [sim.side, sim.side])
        self.assertAlmostEqual(bot._stationary_directional_combat(), sim.clock.now + 1.0)

    def test_navigation_or_changed_contact_revokes_stationary_lease(self):
        cases = ("moving", "new ack", "turn pending", "released turn", "climb", "jump", "different epoch",
                 "different map", "group", "stopped", "standing mode")
        for case in cases:
            with self.subTest(case=case):
                sim, _ = self.confirmed_contact()
                bot = sim.bot
                if case == "moving":
                    sim.keys.hold("down")
                elif case == "new ack":
                    sim.keys.ack = (sim.side, sim.clock.now + .01)
                elif case == "turn pending":
                    bot._smart_turn_request = (sim.clock.now, .12)
                elif case == "released turn":
                    bot._smart_released_turn = (sim.keys.ack[1], sim.clock.now, True)
                elif case == "climb":
                    bot.sub_st = bot.NAV_CLIMBING
                elif case == "jump":
                    bot._jp_seq = [object()]
                elif case == "different epoch":
                    bot._vision["timing"] = {"capture_epoch": 3}
                elif case == "different map":
                    bot._vision["map_id"] = "elsewhere"
                elif case == "group":
                    bot.attack_pattern = "group"
                elif case == "stopped":
                    bot.run = False
                elif case == "standing mode":
                    bot.stand_mode = True
                self.assertFalse(bot._stationary_directional_combat())


class MovementPermissionTests(unittest.TestCase):
    def test_outstanding_direction_tap_counts_as_movement(self):
        scope = {"__name__": __name__, "dataclass": dataclass,
                 "MOVEMENT_KEYS": {"left", "right", "up", "down"}}
        exec(CONTROLLER_CODE, scope)
        cls = scope["KeyCtrl"]
        keys = cls.__new__(cls)
        keys._pressed_lock = Lock()
        keys._tl = Lock()
        keys._pressed = set()
        keys._human_tap_down = {"a"}
        self.assertFalse(keys.movement_active())
        keys._human_tap_down.add("down")
        self.assertTrue(keys.movement_active())
        keys._human_tap_down.clear()
        keys._pressed.update(("left", "right"))
        self.assertTrue(keys.movement_active())
