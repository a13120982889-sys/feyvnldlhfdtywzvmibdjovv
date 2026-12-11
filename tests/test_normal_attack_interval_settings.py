import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "ceshi_latest.py"


class NormalAttackIntervalSettingsTest(unittest.TestCase):
    def setUp(self):
        module = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
        parse_interval = next(node for node in module.body if getattr(node, "name", None) == "_parse_fast_move_cooldown")
        app = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "App")
        apply_interval = next(node for node in app.body if getattr(node, "name", None) == "_apply_normal_attack_interval")
        self.save = Mock()
        scope = {
            "math": math,
            "save_config": self.save,
            "Theme": SimpleNamespace(TEXT2="muted", WARN="warning"),
        }
        exec(compile(ast.Module(body=[parse_interval, apply_interval], type_ignores=[]), str(SOURCE), "exec"), scope)
        self.app = SimpleNamespace(
            normal_attack_interval_low_var=Mock(),
            normal_attack_interval_high_var=Mock(),
            normal_attack_interval_notice=Mock(),
            bot=SimpleNamespace(normal_attack_interval=None),
            cfg={"normal_attack_interval": None},
        )
        self.apply_interval = scope["_apply_normal_attack_interval"]

    def enter(self, low, high, *, save=True):
        self.app.normal_attack_interval_low_var.get.return_value = low
        self.app.normal_attack_interval_high_var.get.return_value = high
        self.apply_interval(self.app, save=save)

    def test_valid_edit_applies_and_persists_then_blank_restores_automatic(self):
        self.enter(" 0.35 ", "0.5")
        self.assertEqual(self.app.bot.normal_attack_interval, (.35, .50))
        self.assertEqual(self.app.cfg["normal_attack_interval"], [.35, .50])
        self.save.assert_called_once_with(self.app.cfg)

        self.save.reset_mock()
        self.enter(" ", "")
        self.assertIsNone(self.app.bot.normal_attack_interval)
        self.assertIsNone(self.app.cfg["normal_attack_interval"])
        self.save.assert_called_once_with(self.app.cfg)

    def test_invalid_edits_keep_previous_setting_and_explain_inline(self):
        self.enter("0.40", "0.40", save=False)
        for low, high in (("0.4", ""), ("0.7", "0.3"), ("0", "1"), ("0.4", "inf"), ("nan", "1")):
            with self.subTest(low=low, high=high):
                self.enter(low, high)
                self.assertEqual(self.app.bot.normal_attack_interval, (.40, .40))
                self.assertEqual(self.app.cfg["normal_attack_interval"], [.40, .40])
                self.assertEqual(self.app.normal_attack_interval_notice.config.call_args.kwargs["fg"], "warning")
        self.save.assert_not_called()

        self.enter("0.4", "0.4")
        self.assertEqual(self.app.normal_attack_interval_notice.config.call_args.kwargs["fg"], "muted")
        self.save.assert_not_called()
