from dataclasses import dataclass
from threading import Lock
import unittest

from test_combat_handoff_simulation import CONTROLLER_CODE, Simulation, other


class StationaryDirectionalCombatTests(unittest.TestCase):
    def confirmed_contact(self):
        sim = Simulation(9220)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        frame = {"map_id": "tomb", "timing": {"capture_epoch": 2}}
        offset = sim.sign * 42
        sim.observe(other(sim.side), offset, frame_data=frame)
        self.assertFalse(bot._stationary_directional_combat())
        sim.observe(sim.side, offset, span=.19, frame_data=frame)
        self.assertEqual(sim.keys.attacks, [sim.side])
        self.assertTrue(bot._stationary_directional_combat())
        return sim, frame

    def test_normal_confirmed_contact_can_retain_position_through_short_occlusion(self):
        sim, frame = self.confirmed_contact()
        offset = sim.sign * 42
        sim.observe(None, offset, span=.40, predicted_player=True, frame_data=frame)
        self.assertTrue(sim.bot._stationary_directional_combat())
        self.assertEqual(sim.keys.attacks, [sim.side])
        sim.advance(.38)
        self.assertFalse(sim.bot._stationary_directional_combat())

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
