import ast
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "ceshi_latest.py"


def load_combat_methods(clock, tap_hold, random_gap):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"), filename=str(SOURCE))
    selected = {"KeyCtrl": "tap", "AutoBot": "_smart_burst_start"}
    methods = [
        method
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in selected
        for method in node.body
        if isinstance(method, ast.FunctionDef) and method.name == selected[node.name]
    ]
    scope = {
        "time": SimpleNamespace(monotonic=clock),
        "Human": SimpleNamespace(tap_hold=tap_hold),
        "random": SimpleNamespace(uniform=random_gap),
    }
    unit = compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec")
    exec(unit, scope)
    return scope["tap"], scope["_smart_burst_start"]


class DirectionalSingleTapTimingTest(unittest.TestCase):
    def setUp(self):
        self.now = 42.0
        self.tap_hold = Mock(return_value=.12)
        self.random_gap = Mock(return_value=.60)
        self.tap, self.burst_start = load_combat_methods(
            lambda: self.now, self.tap_hold, self.random_gap,
        )
        self.controller = SimpleNamespace(
            _stand_gate=SimpleNamespace(request=Mock(return_value=True)),
            hwnd=1,
            _ensure_writer=Mock(),
            _tl=threading.Lock(),
            _scheduled=[],
            _human_tap_down=set(),
            _queue_key=Mock(),
            commit_taps=Mock(side_effect=lambda key, delays: self.followups.append((key, tuple(delays)))),
            board_jump_selected=Mock(return_value=False),
        )
        self.controller.tap = lambda key: self.tap(self.controller, key)
        self.followups = []
        self.bot = SimpleNamespace(
            kc=self.controller,
            attack_pattern="normal",
            hp_attack_key="",
            _cur_attack_key="a",
            _smart_burst_count=lambda: 1,
            _jump_attack_steps=Mock(return_value=None),
            ATK_BURST_GAP_MIN=.50,
            ATK_BURST_GAP_MAX=.70,
            normal_attack_interval=None,
            _normal_next_single_attack_at=0.,
            _normal_turn_attack_until=0.,
        )

    def test_uses_single_directional_taps_scheduled_release_plus_scaled_gap(self):
        self.assertEqual(self.burst_start(self.bot), 1)
        self.controller._queue_key.assert_called_once_with("a", "down")
        self.tap_hold.assert_called_once_with()
        self.random_gap.assert_called_once_with(.50, .70)
        release_at, key, action = self.controller._scheduled[0]
        self.assertEqual((key, action), ("a", "up"))
        self.assertAlmostEqual(release_at, 42.12)
        self.assertEqual(self.bot._smart_burst_tap_end, release_at)
        self.assertAlmostEqual(self.bot._smart_tap_t, 42.30)
        self.assertEqual(self.bot._smart_tap_t, self.bot._smart_burst_until)
        self.assertAlmostEqual(self.bot._normal_turn_attack_until, 42.30)

    def test_scales_custom_gap_endpoints(self):
        self.bot.ATK_BURST_GAP_MIN = .40
        self.bot.ATK_BURST_GAP_MAX = .80
        for endpoint, expected_tail in ((0, .12), (1, .24)):
            with self.subTest(endpoint=endpoint):
                self.random_gap.side_effect = lambda *bounds: bounds[endpoint]
                self.burst_start(self.bot)
                self.random_gap.assert_called_with(.40, .80)
                self.assertAlmostEqual(
                    self.bot._smart_tap_t - self.bot._smart_burst_tap_end, expected_tail,
                )

    def test_configured_target_includes_hold_and_uses_the_request_time(self):
        self.bot.normal_attack_interval = (.35, .50)
        self.random_gap.return_value = .45

        def tap_with_writer_delay(key):
            release_at = self.tap(self.controller, key)
            self.now += .04
            return release_at

        self.controller.tap = tap_with_writer_delay
        self.burst_start(self.bot)
        self.random_gap.assert_called_once_with(.35, .50)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.12)
        self.assertAlmostEqual(self.bot._smart_tap_t, 42.45)
        self.assertEqual(self.bot._smart_tap_t, self.bot._smart_burst_until)
        self.assertEqual(self.bot._normal_next_single_attack_at, self.bot._smart_burst_until)

    def test_configured_target_cannot_schedule_before_key_up(self):
        self.bot.normal_attack_interval = (.12, .14)
        self.random_gap.return_value = .13
        self.tap_hold.return_value = .20
        self.burst_start(self.bot)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.20)
        self.assertEqual(self.bot._smart_tap_t, self.bot._smart_burst_tap_end)

    def test_keeps_budget_for_group_and_single_tap_fallback(self):
        self.bot.normal_attack_interval = (.35, .50)
        self.burst_start(self.bot, group_key="s")
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.20)
        self.assertAlmostEqual(self.bot._smart_tap_t, 42.80)
        self.assertEqual(self.bot._normal_next_single_attack_at, 0.)
        self.bot.normal_attack_interval = None
        self.burst_start(self.bot, single_tap=True)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.20)
        self.assertAlmostEqual(self.bot._smart_tap_t, 42.80)

    def test_applies_configured_deadline_to_forced_normal_single_tap(self):
        self.bot.normal_attack_interval = (.35, .50)
        self.random_gap.return_value = .40
        self.burst_start(self.bot, single_tap=True)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.12)
        self.assertAlmostEqual(self.bot._smart_tap_t, 42.40)
        self.assertEqual(self.bot._normal_next_single_attack_at, self.bot._smart_tap_t)

    def test_keeps_multitap_and_hp_followup_scheduling(self):
        self.bot.normal_attack_interval = (.35, .50)
        self.burst_start(self.bot, 1)
        self.assertEqual(self.followups, [("a", (.80,))])
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 43.0)
        self.assertAlmostEqual(self.bot._smart_tap_t, 43.60)
        self.followups.clear()
        self.bot.hp_attack_key = "h"
        self.burst_start(self.bot, 1)
        self.assertEqual(self.followups, [("h", (.80,))])
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 43.0)
        self.assertAlmostEqual(self.bot._smart_tap_t, 43.60)

    def test_rejected_tap_preserves_the_accepted_jump_budget(self):
        self.bot.normal_attack_interval = (.35, .50)
        self.bot.attack_pattern = "jump"
        self.bot._jump_attack_steps.return_value = .30
        self.burst_start(self.bot)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.50)
        self.assertAlmostEqual(self.bot._smart_tap_t, 43.10)
        self.tap_hold.assert_not_called()
        self.bot.attack_pattern = "normal"
        self.bot._jump_attack_steps.return_value = None
        self.controller._stand_gate.request.return_value = False
        self.assertEqual(self.burst_start(self.bot), 0)
        self.assertAlmostEqual(self.bot._smart_burst_tap_end, 42.50)
        self.assertAlmostEqual(self.bot._smart_tap_t, 43.10)
        self.tap_hold.assert_not_called()


if __name__ == "__main__":
    unittest.main()
