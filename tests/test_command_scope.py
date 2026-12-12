"""Regression tests for queued commands, capture clocks and post-teleport identity."""
import unittest
from time import perf_counter
from unittest.mock import Mock, patch

import test_input_queue_freshness as inputs
import test_minimap_scope as maps
import test_standalone_role_occlusion as occlusion
from test_combat_handoff_simulation import Simulation
from vision_module.player_localization_standalone.src.vision.tracker import TrackerResult


class CommandScopeRegressionTests(unittest.TestCase):
    def fixture(self, cls):
        case = cls()
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def test_reset_invalidates_buffered_keys_and_mouse_but_keeps_up_and_new_inputs(self):
        trial = self.fixture(inputs.InputQueueFreshnessTest)
        keys = trial.keys
        keys._im.mouse_move_rel = Mock()
        keys.tap("a")
        keys.mouse_move_rel(10, -10)
        keys.tap("s", human=False)
        old = trial.take_buffer()
        keys.clear_delayed()
        keys.release_all()
        keys.tap("b", human=False)
        keys._dispatch(old + trial.take_buffer())
        self.assertEqual(trial.events, [("up", "a"), ("tap", "b")])
        keys._im.mouse_move_rel.assert_not_called()

    def test_teleport_is_tagged_only_on_successful_send(self):
        trial = self.fixture(inputs.InputQueueFreshnessTest)
        keys = trial.keys
        keys.tap("space")
        keys._dispatch(trial.take_buffer())
        self.assertFalse(keys.last_teleport_at())
        keys.teleport_tap("space")
        self.assertFalse(keys.last_teleport_at())
        trial.clock.now += .04
        keys._dispatch(trial.take_buffer())
        sent = keys.last_teleport_at()
        self.assertEqual(sent, trial.clock.now)
        trial.clock.now += .25
        keys._im.key_down = Mock(return_value=False)
        keys.teleport_tap("space")
        keys._dispatch(trial.take_buffer())
        self.assertEqual(keys.last_teleport_at(), sent)

    def test_delayed_teleport_uses_dispatch_time_and_respects_cancel(self):
        trial = self.fixture(inputs.InputQueueFreshnessTest)
        keys = trial.keys
        keys.teleport_tap("space", .04)
        trial.clock.now += .06
        keys.tick_flush()
        pending = trial.take_buffer()
        keys.release_all()
        keys._dispatch(pending)
        self.assertFalse(keys.last_teleport_at())
        self.assertFalse(trial.events)
        keys.teleport_tap("space", .04)
        trial.clock.now += .06
        keys.tick_flush()
        self.assertFalse(keys.last_teleport_at())
        trial.clock.now += .03
        keys._dispatch(trial.take_buffer())
        self.assertEqual(keys.last_teleport_at(), trial.clock.now)
        self.assertEqual(trial.events, [("tap", "space")])

    def test_new_teleport_requires_visual_evidence_without_resetting_next_frame(self):
        trial = self.fixture(occlusion.StandaloneRoleOcclusionTests)
        trial.tracker.clock_offset = 1.75
        trial._seed_world_screen_observation(stationary=True)
        trial.locator.process = Mock(side_effect=trial._process)
        trial.packet["observed"] = False
        def step(at, epoch=14):
            return trial.tracker.update(trial.frame, at, map_id="1", stream_epoch=epoch,
                                        confirmed_map_id="1", teleport_at=10.07)
        step(10.05)
        self.assertNotIn("teleport_at", trial.locator.process.call_args.kwargs)
        observation = step(10.11)
        self.assertEqual(trial.locator.process.call_args.kwargs["teleport_at"], 11.82)
        self.assertIsNone(observation.predicted_feet)
        self.assertIsNone(observation.patrol_stop_feet)
        self.assertIsNone(trial.tracker._stationary_world_anchor)
        self.assertIsNone(trial.tracker._world_screen_anchor)
        trial.packet["observed"] = True
        self.assertIsNotNone(step(10.14).bbox)
        trial.packet["observed"] = False
        step(10.18)
        self.assertIsNotNone(trial.tracker.motion_reference)
        step(10.20, epoch=15)
        self.assertNotIn("teleport_at", trial.locator.process.call_args.kwargs)

    def test_locator_passes_teleport_to_real_guard(self):
        trial = self.fixture(maps.MinimapScopeTests)
        trial.seed()
        at = perf_counter()
        result = TrackerResult(inner_box=trial.box, is_detected=True, norm_pos=(.4, .6))
        with patch.object(trial.locator.tracker, "detect", return_value=result):
            _, packet = trial.locator.process(trial.frame, at, render=False, capture_epoch=7,
                                              teleport_at=at-.01)
        self.assertEqual(packet["world_context"]["teleport_at"], at-.01)
        self.assertTrue(trial.guard.uncertain)
        self.assertFalse(trial.detector._has_trusted_identity_anchor(packet["world_context"], at))

    def test_tap_with_no_held_direction_cannot_extend_stationary_lease(self):
        trial = self.fixture(occlusion.StandaloneRoleOcclusionTests)
        trial._configure_combat_jitter()
        obs = trial._jitter_observation(10.24, [(10.06, 0., 0.), (10.14, .4, 0.), (10.24, 0., 0.)],
                                        movement_active=True)
        self.assertEqual(obs.estimate_diagnostic.stationary_blocker, "movement_input")
        self.assertFalse(obs.estimate_diagnostic.stationary_jitter)
        self.assertIsNone(obs.lost_stationary_owner)
        self.assertIsNone(obs.world_prediction_age_s)
        sim = Simulation(9182)
        bot = sim.bot
        bot.run = bot.vision_enabled = bot._smart_active = True
        bot.attack_pattern = "group"
        bot.set_group_attack_key("s", symmetric_key="s")
        sim.keys.movement_active = lambda: True
        self.assertEqual(bot._stationary_symmetric_combat_blocker(), "movement_input")
