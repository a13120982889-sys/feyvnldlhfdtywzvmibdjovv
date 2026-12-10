import ast
import json
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from queue import Queue
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from test_combat_handoff_simulation import CONTROLLER_CODE, SOURCE, Simulation
from vision_module.standalone_role import RoleEstimateDiagnostic


class CombatLoggingTests(unittest.TestCase):
    def test_log_captures_time_before_ui_queue_and_keeps_consecutive_submissions(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
        app = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "App")
        methods = {"_log_allowed", "_log_type_key", "_format_log_entry", "log"}
        app.body = [node for node in app.body if getattr(node, "name", None) in methods]
        clock = SimpleNamespace(time_ns=lambda: 777_000_000, monotonic=lambda: 0,
                                strftime=time.strftime, localtime=time.localtime)
        namespace = {"time": clock, "threading": threading, "logger": Mock()}
        exec(compile(ast.Module(body=[app], type_ignores=[]), str(SOURCE), "exec"), namespace)
        instance = namespace["App"]()
        instance._log_ui = Mock()
        instance.LOG_COOLDOWN_SEC = 3.0
        message = "[打怪诊断] 提交攻击 1 次 key=S live_count=2"
        with redirect_stdout(StringIO()):
            emitter = threading.Thread(target=instance.log, args=(message,))
            emitter.start()
            emitter.join()
            clock.time_ns = lambda: 938_000_000
            instance.log(message)
        entries = [call.args[0] for call in instance._log_ui.call_args_list]
        self.assertCountEqual(entries, [(777, message), (938, message)])
        self.assertIn(".777] ", instance._format_log_entry((777, message)))

    def test_logs_cast_and_role_transitions_separately(self):
        sim = Simulation(4112)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("s", symmetric_key="s")
        bot.smart_monster = bot.vision_enabled = True
        bot.SMART_ATTACK_TIMES = 1
        messages = []
        bot.log = messages.append
        sim.observe(sim.side, (-55, 55))
        self.assertEqual(len(sim.keys.attacks), 1)
        self.assertTrue(any("提交攻击 1 次 key=S mode=symmetric" in line
                            and "live_count=2 player=confirmed estimated=0" in line for line in messages))

        snapshot = bot._vision
        player = SimpleNamespace(**vars(snapshot["player"]))
        player.predicted = True
        player.prediction_source = "world"
        bot.set_vision({**snapshot, "player": player, "timing": {"capture_sequence": 7}})
        bot._smart_attack_tick()
        extended = SimpleNamespace(**vars(player), world_prediction_age_s=.30, extended_world_estimate=True)
        bot.set_vision({**snapshot, "player": extended, "timing": {"capture_sequence": 8}})
        diagnostic = RoleEstimateDiagnostic("world_anchor_expired", lock_age_s=.44, anchor_age_s=.58,
                                            limit_s=.55, world_blocker="world_anchor_expired")
        bot.set_vision({**snapshot, "player": None, "role_estimate_diagnostic": diagnostic})
        bot._smart_attack_tick()
        self.assertEqual(len(sim.keys.attacks), 1)
        self.assertTrue(any("confirmed→estimated live_count=NA player=estimated estimated=1 frame=7" in line
                            and "prediction=world" in line for line in messages))
        exits = [line for line in messages if "estimated→lost live_count=NA player=lost estimated=0" in line]
        self.assertEqual(len(exits), 1)
        self.assertIn("estimate_exit=world_anchor_expired", exits[0])
        self.assertIn("estimate_lock_age_ms=440 estimate_anchor_age_ms=580 estimate_window_ms=550", exits[0])
        self.assertIn("world_550_eligible=0 world_550_used=1", exits[0])
        self.assertEqual(sum("confirmed→estimated" in line for line in messages), 1)

    def test_tomb_trace_keeps_aligned_boxes_and_limits_each_reason(self):
        sim = Simulation(4150)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.smart_monster = bot.vision_enabled = True
        bot._log_group_diagnostic.__func__.__globals__["json"] = json
        messages = []
        bot.log = messages.append
        mob = (.94, 640, 530, 28, 35)
        scope = ("local capture", "tomb-i", 1, 0)
        prior = {
            "capture_sequence": 44, "capture_ts": sim.clock.now - .12, "scope": scope,
            "owner_state": "confirmed", "owner_bbox": (600, 500, 42, 62), "live_mobs": (mob,),
            "group_diagnostic": {"attack_bounds": (320, 492, 901, 570), "recoveries": {"preview": "added"}},
        }
        state = SimpleNamespace(locked=True, predicted=True, prediction_source="world",
                                world_prediction_age_s=.08)

        def publish(sequence, owner, blocker=""):
            diag = SimpleNamespace(stationary_blocker=blocker,
                                   stationarity_trace={"stationary_axes": (True, not blocker)})
            packet = {
                "capture_sequence": sequence, "capture_epoch": 1, "capture_ts": sim.clock.now, "scope": scope,
                "owner_state": owner, "owner_bbox": (600, 500, 42, 62),
                "live_mobs": (mob,), "dying_mobs": (mob,),
                "group_diagnostic": {"recoveries": {"preview": "skipped_unconfirmed"}},
            }
            vision = {
                "map_id": "010004134", "player": state, "capture_ts": sim.clock.now,
                "timing": {"capture_sequence": sequence, "capture_epoch": 1}, "group_observation": packet,
                "group_observations": (prior, packet), "role_estimate_diagnostic": diag,
            }
            bot._vision = vision
            bot._role_estimate_log_detail(vision, state, "confirmed", "estimated", False)

        publish(45, "world")
        sim.advance(.25)
        publish(46, "world")
        publish(47, "held", "stationarity_unverified")
        sim.advance(.51)
        publish(48, "world")
        reports = [json.loads(message.split(" trace=", 1)[1]) for message in messages]
        self.assertEqual([row["group_frame"] for row in reports], [45, 47, 48])
        first = reports[0]
        self.assertEqual(first["previous_confirmed"]["frame"], 44)
        self.assertEqual(first["previous_confirmed"]["recoveries"], {"preview": "added"})
        self.assertEqual(first["group"]["recoveries"], {"preview": "skipped_unconfirmed"})
        self.assertTrue(first["combat_filtered_boxes"][0]["death_overlap"])
        self.assertEqual(reports[1]["stationarity"]["stationary_axes"], [True, False])
        self.assertIsNone(reports[-1]["previous_confirmed"])

    def test_recent_s_logs_actual_direction_queue_entry_with_decision_reason(self):
        sim = Simulation(8910)
        scope = {"dataclass": dataclass, "time": sim.clock, "MOVEMENT_KEYS": {"left", "right"}}
        exec(CONTROLLER_CODE, scope)
        controller = scope["KeyCtrl"].__new__(scope["KeyCtrl"])
        controller._movement_epoch = 1
        controller._cmd_queue = Queue()
        bot = sim.bot
        bot.kc = controller
        bot._last_symmetric_submission_at = sim.clock.now - .850
        messages = []
        bot.log = messages.append

        def resume_patrol():
            controller._queue_key("left", "down")
            controller._queue_key("a", "tap")
            return {"event": "nav_horiz"}

        bot._update_impl = resume_patrol
        self.assertEqual(bot.update(), {"event": "nav_horiz"})
        self.assertEqual(controller._cmd_queue.qsize(), 2)
        self.assertIsNone(controller._group_direction_trace)
        self.assertEqual(len(messages), 1)
        self.assertIn("key=left action=down reason=nav_horiz after_s_ms=850", messages[0])
        self.assertIn("live_count=NA player=lost estimated=0", messages[0])
