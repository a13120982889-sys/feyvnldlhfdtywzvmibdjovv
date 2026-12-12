"""Confirmed directional attacks must use live detections and scoped turn evidence."""
import unittest
from types import SimpleNamespace

from test_combat_handoff_simulation import Simulation


class CombatScopeTests(unittest.TestCase):
    @staticmethod
    def make_sim():
        sim = Simulation(9186)
        bot = sim.bot
        bot.set_attack_pattern("normal", .12, .21)
        bot.SMART_ATTACK_TIMES = 1
        bot.normal_attack_interval = (.22, .22)
        bot.SMART_NORMAL_TURN_HOLD_MIN = bot.SMART_NORMAL_TURN_HOLD_MAX = .08
        tap = sim.keys.tap

        def tap_with_release(key):
            tap(key)
            return sim.clock.now + .12

        sim.keys.tap = tap_with_release
        return sim

    @staticmethod
    def step(sim, sequence, *, span=.35, role="owner", epoch=1, offsets=(42,), dead=(), **overrides):
        now = sim.clock.now + span
        player = SimpleNamespace(bbox=(sim.player_x - 13, sim.player_y, 26, 56), role_identity=role,
                                 locked=True, predicted=False, face=None, face_score=.0, face_margin=.0)
        timing = {"capture_epoch": epoch, "capture_sequence": sequence, "captured_mono": now}
        mobs = tuple(sim.sign * x for x in offsets)
        packet = dict(timing, capture_ts=now, map_id="map", owner_bbox=player.bbox,
                      owner_age_s=0., position_source="confirmed", dying_supported=True,
                      live_mobs=sim.mob_boxes(mobs), dying_mobs=sim.mob_boxes(tuple(sim.sign * x for x in dead)))
        packet.update(overrides)
        return sim.observe(None, mobs, span=span, timing=timing,
                           frame_data={"map_id": "map", "player": player, "directional_observation": packet,
                                       "minimap_world_sample": (now, 100, 200)})

    def test_dying_target_cannot_start_or_repeat_normal_attacks(self):
        sim = self.make_sim()
        self.step(sim, 1, dead=(42,))
        self.assertEqual(sim.keys.direction_presses, [])
        self.step(sim, 2)
        self.step(sim, 3, span=.13)
        self.assertEqual(sim.keys.attacks, [sim.side])
        self.step(sim, 4, dead=(42,))
        self.assertEqual(sim.keys.attacks, [sim.side])

    def test_live_target_beats_closer_dying_target(self):
        sim = self.make_sim()
        for frame in (1, 2):
            self.step(sim, frame, offsets=(-31, 60), dead=(-31,))
        self.assertEqual(sim.keys.direction_presses, [sim.side])
        self.assertEqual(sim.keys.attacks, [sim.side])

    def test_invalid_packet_cannot_fall_back_to_unfiltered_monsters(self):
        for overrides in ({"capture_sequence": 0}, {"owner_bbox": (0, 0, 30, 56)},
                          {"position_source": "world"}, {"live_mobs": ()}):
            with self.subTest(overrides=overrides):
                sim = self.make_sim()
                self.step(sim, 1, **overrides)
                self.assertEqual(sim.keys.direction_presses, [])
                self.assertEqual(sim.keys.attacks, [])

    def test_verified_turn_does_not_cross_scope_in_combat_or_reentry(self):
        for reentry in (False, True):
            for scope in ({"role": "another"}, {"epoch": 2}, {"role": None}, {"epoch": None}):
                with self.subTest(reentry=reentry, scope=scope):
                    sim = self.make_sim()
                    self.step(sim, 1)
                    self.step(sim, 2, span=.13)
                    self.assertEqual(sim.keys.attacks, [sim.side])
                    if reentry:
                        sim.bot._smart_exit(None)
                    self.step(sim, 3, **scope)
                    self.assertEqual(sim.keys.attacks, [sim.side])
                    self.assertIsNone(sim.bot._smart_verified_turn)
                    self.step(sim, 4, span=.13, **scope)
                    self.assertEqual(sim.keys.direction_presses, [sim.side, sim.side])
                    if not reentry:
                        self.step(sim, 5, span=.13, **scope)
                    self.assertEqual(sim.keys.attacks, [sim.side, sim.side])

    def test_unfinished_movement_or_changed_role_blocks_followup(self):
        for condition in ("tap", "role"):
            with self.subTest(condition=condition):
                sim = self.make_sim()
                self.step(sim, 1)
                self.step(sim, 2, span=.13)
                bot = sim.bot
                sim.advance(.29)
                now = sim.clock.now
                self.assertIsNotNone(bot._recent_directional_contact(now, bot._vision))
                if condition == "tap":
                    sim.keys.movement_active = lambda: True
                else:
                    bot._vision["player"].role_identity = "other"
                self.assertIsNone(bot._recent_directional_contact(now, bot._vision))
                self.assertIsNone(bot._stationary_directional_combat())

    def test_same_scope_keeps_turn_reuse(self):
        sim = self.make_sim()
        self.step(sim, 1)
        self.step(sim, 2, span=.13)
        sim.bot._smart_exit(None)
        self.step(sim, 3)
        self.assertEqual(sim.keys.attacks, [sim.side, sim.side])
        self.assertEqual(sim.keys.direction_presses, [sim.side])
