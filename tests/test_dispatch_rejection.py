"""Attack bookkeeping follows accepted queue entries, including partial bursts."""
import unittest
from unittest.mock import Mock

import test_certified_stationary_combat as certified
import test_input_queue_freshness as queue_tests
from test_combat_handoff_simulation import Simulation


class DispatchRejectionTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(9182)
        self.bot = self.sim.bot
        self.bot.set_attack_pattern("normal", .12, .21)
        self.bot.SMART_ATTACK_TIMES = 3
        self.bot.ATK_BURST_GAP_MIN = self.bot.ATK_BURST_GAP_MAX = .25
        self.target = self.sim.mob_boxes(32)[0]
        self.logs = []
        self.bot.log = self.logs.append

    def submit(self):
        return self.bot._submit_smart_attack(self.sim.clock.now, self.target, None, "", 1)

    def test_first_tap_refused_or_raises_preserves_state_and_hp(self):
        bot = self.bot
        bot.hp_attack_on, bot.hp_attack_key = True, "f4"
        bot.notify_hp_drop()
        bot._smart_burst_tap_end = 4.
        bot._smart_burst_until = bot._smart_tap_t = 5.
        bot._smart_hold_until = 6.
        bot._monster_attack = (3., 50.)
        before = bot._hp_attack_until
        self.sim.keys.tap = Mock(side_effect=[False, RuntimeError("queue closed")])
        for _ in range(2):
            self.assertEqual(self.submit(), 0)
            self.assertEqual(bot._smart_burst_tap_end, 4.)
            self.assertEqual(bot._smart_burst_until, 5.)
            self.assertEqual(bot._smart_tap_t, 5.)
            self.assertEqual(bot._smart_hold_until, 6.)
            self.assertEqual(bot._monster_attack, (3., 50.))
            self.assertEqual(bot._hp_attack_until, before)
        self.assertFalse(self.sim.keys.pending_burst)
        self.assertFalse(any("提交攻击" in s or "掉血补按键" in s for s in self.logs))
        self.assertEqual(sum("攻击未入队" in s for s in self.logs), 1)

    def test_rejected_symmetric_bridge_preserves_evidence_for_retry(self):
        bot = self.bot
        bot.set_attack_pattern("group", .10, .20)
        bot.set_group_attack_key("s", symmetric_key="s")
        state = bot._symmetric_evidence
        state.stamp, state.consumed_at = 20, 19
        state.targets = (self.target,)
        self.sim.keys.tap = Mock(side_effect=[False, None])
        args = (self.sim.clock.now, self.target, None, 1, {"capture_ts": self.sim.clock.now}, "single_bridge")
        self.assertFalse(bot._submit_symmetric_repeat(*args))
        self.assertEqual(state.consumed_at, 19)
        self.assertFalse(state.bridge_used)
        self.assertEqual(state.targets, (self.target,))
        self.assertTrue(bot._submit_symmetric_repeat(*args))
        self.assertTrue(state.bridge_used)
        self.assertEqual(state.consumed_at, 20)

    def test_rejected_directional_repeat_does_not_spend_attempt(self):
        trial = certified.CertifiedStationaryCombatTests()
        trial.start_combat()
        contact = trial.sim.bot._directional_contact
        trial.sim.keys.tap = Mock(side_effect=[False, trial.cast + .55])
        self.assertEqual(trial.observe(.30, trial.offset)["event"], "smart_hold")
        self.assertEqual(contact.estimated_attempts, 0)
        self.assertFalse(trial.sim.bot._directional_world_repeat_used)
        self.assertEqual(trial.observe(.45, trial.offset)["event"], "smart_attack")
        self.assertEqual(contact.estimated_attempts, 1)

    def test_rejected_confirmed_attack_returns_hold(self):
        trial = certified.CertifiedStationaryCombatTests()
        trial.start_combat()
        trial.sim.keys.tap = Mock(return_value=False)
        result = trial.observe(.40, trial.offset, certified=False, confirmed=True, age=0.)
        trial.sim.keys.tap.assert_called_once()
        self.assertEqual(result["event"], "smart_hold")

    def test_rejected_host_or_board_jump_does_not_fall_back_to_normal_tap(self):
        self.bot.set_attack_pattern("jump", .12, .21)
        self.sim.keys.queue_jump_attack = Mock(return_value=False)
        self.sim.keys.queue_board_jump_attack = Mock(return_value=False)
        for board in (False, True):
            self.sim.keys.board_mode = board
            self.assertEqual(self.submit(), 0)
            self.assertEqual(self.sim.keys.attacks, [])
            self.assertFalse(self.sim.keys.pending_burst)
        self.assertFalse(any("提交攻击" in s for s in self.logs))

    def test_rejected_tail_only_accounts_for_accepted_primary(self):
        self.sim.keys.commit_taps = Mock(side_effect=RuntimeError("closed"))
        self.assertEqual(self.submit(), 1)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, self.sim.clock.now + .20)
        self.assertEqual(len(self.sim.keys.attacks), 1)
        self.assertTrue(any("提交攻击 1 次" in s for s in self.logs))

    def test_refused_hp_tail_keeps_hp_request_and_primary_duration(self):
        self.bot.hp_attack_on, self.bot.hp_attack_key = True, "f4"
        self.bot.notify_hp_drop()
        deadline = self.bot._hp_attack_until
        self.sim.keys.commit_taps = Mock(side_effect=[True, False])
        self.assertEqual(self.submit(), 3)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, self.sim.clock.now + 1.10)
        self.assertEqual(self.bot._hp_attack_until, deadline)
        self.assertFalse(any("掉血补按键" in s for s in self.logs))

    def test_real_queue_failure_does_not_leave_phantom_key_or_jump(self):
        ctrl = queue_tests.InputQueueFreshnessTest()
        ctrl.setUp()
        keys = self.bot.kc = ctrl.keys
        keys._cmd_queue.put = Mock(side_effect=RuntimeError("closed"))
        self.assertEqual(self.submit(), 0)
        self.assertFalse(keys._human_tap_down)
        self.assertFalse(keys._scheduled)
        self.assertFalse(keys._burst)
        self.bot.set_attack_pattern("jump", .12, .21)
        self.assertEqual(self.submit(), 0)
        self.assertFalse(keys.board_jump_active())
        self.assertEqual(keys._cmd_queue.put.call_count, 2)

    def test_controller_rejections_are_explicit_and_batch_is_atomic(self):
        ctrl = queue_tests.InputQueueFreshnessTest()
        ctrl.setUp()
        keys = ctrl.keys
        with self.subTest(reason="bad delay"):
            self.assertIs(keys.commit_taps("a", [.12, "bad"]), False)
            self.assertFalse(keys._burst)
        keys._alert_inputs_paused = True
        self.assertIs(keys.tap("a"), False)
        self.assertIs(keys.commit_taps("a", [.20]), False)
        keys._alert_inputs_paused = False
        keys._stand_gate.request = Mock(return_value=False)
        self.assertIs(keys.tap("a"), False)
        self.assertTrue(keys._cmd_queue.empty())

    def test_stop_cancels_pending_attacks_but_still_releases_held_keys(self):
        ctrl = queue_tests.InputQueueFreshnessTest()
        ctrl.setUp()
        keys = self.bot.kc = ctrl.keys
        keys.tap("a")
        keys._dispatch(ctrl.take_buffer())
        keys.commit_taps("a", [.2, .4])
        keys.delay_tap("f4", .3)
        self.bot.stop()
        ctrl.clock.now += .5
        keys.tick_flush()
        keys._dispatch(ctrl.take_buffer())
        self.assertEqual(ctrl.events, [("down", "a"), ("up", "a")])
        self.assertFalse(keys._burst)
        self.assertFalse(keys._delayed)
        self.assertFalse(keys._human_tap_down)

    def test_clear_delayed_alone_preserves_scheduled_release(self):
        ctrl = queue_tests.InputQueueFreshnessTest()
        ctrl.setUp()
        keys = ctrl.keys
        keys.tap("a")
        keys._dispatch(ctrl.take_buffer())
        keys.commit_taps("a", [.2])
        keys.clear_delayed()
        ctrl.clock.now += .3
        keys.tick_flush()
        keys._dispatch(ctrl.take_buffer())
        self.assertEqual(ctrl.events, [("down", "a"), ("up", "a")])
        self.assertFalse(keys._human_tap_down)

    def test_cancel_failure_does_not_skip_host_queue_cleanup(self):
        ctrl = queue_tests.InputQueueFreshnessTest()
        ctrl.setUp()
        keys = self.bot.kc = ctrl.keys
        keys._cancel_board_jump_attack = Mock(side_effect=[RuntimeError("disconnected"), None])
        keys.tap("a")
        keys._dispatch(ctrl.take_buffer())
        keys.commit_taps("f4", [.2])
        self.bot.stop()
        ctrl.clock.now += .5
        keys.tick_flush()
        keys._dispatch(ctrl.take_buffer())
        self.assertEqual(ctrl.events, [("down", "a"), ("up", "a")])
        self.assertFalse(keys._burst)

    def test_board_rejected_followup_does_not_extend_jump_deadline(self):
        deadlines = []
        for followup in (None, ("f4", (.3, .7))):
            ctrl = queue_tests.InputQueueFreshnessTest()
            ctrl.setUp()
            keys = ctrl.keys
            keys.commit_taps = Mock(return_value=False)
            self.assertTrue(keys.queue_board_jump_attack(*ctrl.SEQUENCE, followup=followup))
            keys._dispatch(ctrl.take_buffer())
            self.assertTrue(keys.board_jump_active())
            deadlines.append(keys._board_jump_until)
        keys.commit_taps.assert_called_once()
        self.assertEqual(deadlines[0], deadlines[1])

    def test_legacy_stand_and_moving_rejections_do_not_charge_cooldown(self):
        bot = self.bot
        bot.at_t0, bot.kt = self.sim.clock.now, None
        bot._stand_dir_tapped = True
        bot._stand_atk_t = 0.
        bot._stand_jiggle_tick = lambda *args: False
        bot._pick_attack_key = lambda: None
        self.sim.keys.tap = Mock(side_effect=[False, RuntimeError("queue closed")])
        self.sim.keys.queue_board_jump_attack = Mock(return_value=False)
        self.sim.keys.queue_jump_attack = Mock(return_value=False)
        for pattern, board in (("normal", False), ("jump", False), ("jump", True)):
            with self.subTest(pattern=pattern, board=board):
                bot.set_attack_pattern(pattern, .12, .21)
                self.sim.keys.board_mode = board
                self.assertEqual(bot._stand_direction_attack({})["event"], "stand_attack_rejected")
                self.assertEqual(bot._atk()["event"], "attack_rejected")
                self.assertEqual(bot._attack_jump_until, 0.)
                self.assertEqual(bot._stand_attack_jump_until, 0.)
                self.assertEqual(bot._next_atk_tap_t, 0.)
                self.assertEqual(bot._stand_atk_t, 0.)
        self.assertEqual(self.sim.keys.tap.call_count, 2)

    def test_zero_delay_host_jump_is_success(self):
        self.bot.set_attack_pattern("jump", 0., 0.)
        self.bot.SMART_ATTACK_TIMES = 1
        self.assertEqual(self.submit(), 1)
        self.assertEqual(len(self.sim.keys.pending_jump), 2)

    def test_repeated_queue_rejections_do_not_blacklist_live_mob(self):
        bot, sim = self.bot, self.sim
        bot.SMART_FAKE_ON = True
        bot.SMART_GIVEUP_SEC = .3
        sim.keys.ack = sim.side, sim.clock.now - .3
        sim.keys.tap = Mock(return_value=False)
        for _ in range(10):
            sim.observe(sim.side, sim.sign * 42, span=.12)
        self.assertGreater(sim.keys.tap.call_count, 3)
        self.assertEqual(bot._smart_attack_acc, 0.)
        self.assertFalse(bot._smart_fake)



if __name__ == "__main__":
    unittest.main()
