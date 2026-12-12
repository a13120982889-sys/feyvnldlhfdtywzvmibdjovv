import ast
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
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
        for diagnostic in ("[打怪诊断] 定位投影取证", "[打怪诊断] 群攻取证", "[名牌诊断]"):
            trace = f'{diagnostic} frame=1274 trace={{"samples":[0,1]}}'
            instance._log_ui.reset_mock()
            namespace["logger"].reset_mock()
            with redirect_stdout(StringIO()) as stdout:
                instance.log(trace)
            namespace["logger"].info.assert_called_once_with(trace)
            instance._log_ui.assert_not_called()
            self.assertEqual(stdout.getvalue(), "")

    def test_role_diagnostics_are_saved_with_loss_episodes(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
        install = next(node for node in tree.body if getattr(node, "name", None) == "_install_role_diagnostic_log")
        with TemporaryDirectory() as temp:
            logger = logging.Logger("role-diagnostics-test")
            namespace = {"Path": Path, "APP_DIR": temp, "logger": logger, "logging": logging}
            exec(compile(ast.Module(body=[install], type_ignores=[]), str(SOURCE), "exec"), namespace)
            namespace["_install_role_diagnostic_log"]()
            lines = ("[名牌诊断] tracker_status=lost trace={}",
                     "[打怪诊断] 定位复盘 event=lost_start episode_id=82",
                     "[打怪诊断] 定位复盘 event=lost_end episode_id=82 duration_ms=850")
            try:
                for line in lines:
                    logger.info(line)
                logger.info("unrelated line")
            finally:
                for handler in logger.handlers:
                    handler.close()
            text = (Path(temp) / "logs" / "nameplate-diagnostics.log").read_text(encoding="utf-8")
            self.assertEqual([row.split(" - ", 1)[1] for row in text.splitlines()], list(lines))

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

    def test_role_review_pairs_loss_and_records_last_confirmed_location(self):
        sim = Simulation(4112)
        bot = sim.bot
        bot.set_attack_pattern("normal", .1, .2)
        bot.vision_enabled = True
        messages = []
        bot.log = messages.append
        player = SimpleNamespace(locked=True, bbox=(10, 20, 30, 40))
        held = SimpleNamespace(locked=True, predicted=True, prediction_source="held")
        flow = SimpleNamespace(locked=True, predicted=True, prediction_source="flow")

        def publish(sequence, owner, *, span=0):
            sim.advance(span)
            stamp = sim.clock.now
            bot.set_vision({"capture_ts": stamp, "map_id": "tomb",
                            "timing": {"captured_mono": stamp, "capture_epoch": 3, "capture_sequence": sequence},
                            "minimap_world_sample": (stamp, 120, 250), "player": owner})

        publish(1, player)
        publish(2, held, span=.04)
        publish(3, flow, span=.05)
        publish(4, None, span=.20)
        publish(4, None, span=.06)
        publish(5, None, span=.10)
        publish(6, player, span=.16)

        starts = [row for row in messages if "event=lost_start" in row]
        ends = [row for row in messages if "event=lost_end" in row]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(ends), 1)
        self.assertIn("episode_id=1", starts[0])
        self.assertIn("last_confirmed_screen=25.0,60.0 last_confirmed_world=120.0,250.0", starts[0])
        self.assertIn("duration_ms=320 end_reason=visual_reacquired", ends[0])
        self.assertTrue(any("from_source=held estimate_source=flow" in row for row in messages))

    def test_projection_trace_keeps_excursion_and_drift_in_the_same_loss(self):
        sim = Simulation(4112)
        bot = sim.bot
        bot._review_role_projection.__func__.__globals__["json"] = json
        bot.set_attack_pattern("normal", .1, .2)
        bot.vision_enabled = True
        messages = []
        bot.log = messages.append
        held = SimpleNamespace(locked=True, predicted=True, prediction_source="held")
        history = [{"capture_mono_s": sim.clock.now, "world": [430.2, -279.0]}]

        def publish(frame, owner, reason, *, span=0, epoch=3, map_id="010004134", blocker=""):
            sim.advance(span)
            stamp = sim.clock.now
            diagnostic = RoleEstimateDiagnostic(
                reason, world_blocker=blocker, projection_delta_px=145.4 if blocker else 6.3,
                stationarity_trace={"projection_samples_250ms": history},
            )
            bot.set_vision({
                "capture_ts": stamp, "map_id": map_id, "player": owner, "role_estimate_diagnostic": diagnostic,
                "timing": {"captured_mono": stamp, "capture_epoch": epoch, "capture_sequence": frame},
            })

        publish(29217, held, "short_position_hold")
        publish(29218, held, "minimap_excursion_pending", span=.02)
        publish(29218, held, "minimap_excursion_pending")
        publish(29219, held, "minimap_excursion_pending", span=.02)
        publish(29225, held, "short_position_hold", span=.10, blocker="world_projection_drift")
        publish(29229, None, "world_projection_drift", span=.067, blocker="world_projection_drift")
        publish(29230, None, "world_projection_drift", span=.02, blocker="world_projection_drift")
        publish(1, None, "world_projection_drift", epoch=4, blocker="world_projection_drift")
        publish(2, None, "world_projection_drift", map_id="other", epoch=4, blocker="world_projection_drift")

        logs = [row for row in messages if "定位投影取证" in row]
        self.assertEqual(len(logs), 4)
        self.assertIn("player=estimated estimated=1 frame=29218", logs[0])
        self.assertIn("player=estimated estimated=1 frame=29225", logs[1])
        self.assertIn("player=lost estimated=0 frame=29229", logs[2])
        self.assertIn("frame=1", logs[3])
        self.assertIn("capture_epoch=4", logs[3])
        records = [json.loads(row.partition(" trace=")[2]) for row in logs]
        self.assertEqual(records[0]["reason"], "minimap_excursion_pending")
        self.assertEqual(records[1]["reason"], "world_projection_drift")
        self.assertEqual(records[1]["estimate_reason"], "short_position_hold")
        self.assertEqual(records[2]["projection_delta_px"], 145.4)
        self.assertEqual(records[2]["projection_samples_250ms"], history)

    def test_stationary_lease_review_logs_transitions_with_the_capture_frame(self):
        sim = Simulation(4112)
        bot = sim.bot
        bot.set_attack_pattern("group", .1, .2)
        bot.set_group_attack_key("s", symmetric_key="s")
        bot._smart_active = True
        bot._vision = {"capture_ts": sim.clock.now, "timing": {
            "capture_sequence": 10384, "captured_mono": sim.clock.now, "capture_epoch": 3,
        }}
        messages = []
        bot.log = messages.append

        app = next(node for node in ast.parse(SOURCE.read_text(encoding="utf-8-sig")).body
                   if isinstance(node, ast.ClassDef) and node.name == "App")
        app.body = [node for node in app.body if getattr(node, "name", None) == "_refresh_stationary_combat_lease"]
        namespace = {"time": SimpleNamespace(monotonic=lambda: sim.clock.now)}
        exec(compile(ast.Module(body=[app], type_ignores=[]), str(SOURCE), "exec"), namespace)
        instance = namespace["App"]()
        instance.bot = bot
        panel = SimpleNamespace(_nearby_map=("010004134",), _stationary_symmetric_combat_lease=None)

        def refresh(active):
            previous = panel._stationary_symmetric_combat_lease
            if active:
                start = previous[0] if previous and sim.clock.now < previous[1] else sim.clock.now
                panel._stationary_symmetric_combat_lease = (start, sim.clock.now + .25)
            else:
                panel._stationary_symmetric_combat_lease = None

        panel.set_stationary_symmetric_combat = Mock(side_effect=refresh)
        instance.vision_panel = panel
        instance._refresh_stationary_combat_lease(True)
        sim.advance(.12)
        instance._refresh_stationary_combat_lease(True)
        self.assertEqual(messages, [])

        sim.keys.hold("right")
        instance._refresh_stationary_combat_lease(True)
        instance._refresh_stationary_combat_lease(True)
        self.assertEqual(len(messages), 1)
        self.assertIn("reason=movement_input", messages[0])
        self.assertIn("event=lease_end", messages[0])
        self.assertIn("frame=10384", messages[0])
        self.assertIn("capture_epoch=3", messages[0])
        self.assertIn("restarted=0", messages[0])

        sim.keys.release("right")
        instance._refresh_stationary_combat_lease(True)
        sim.advance(.26)
        instance._refresh_stationary_combat_lease(True)
        instance._refresh_stationary_combat_lease(False)
        self.assertEqual(len(messages), 3)
        self.assertIn("reason=refresh_deadline_elapsed", messages[1])
        self.assertIn("restarted=1", messages[1])
        self.assertIn("reason=capture_actions_unready", messages[2])

        panel._nearby_map = ("010004135",)
        instance._refresh_stationary_combat_lease(True)
        instance._refresh_stationary_combat_lease(False)
        self.assertEqual(len(messages), 3)

    def test_health_review_deduplicates_producer_frames_and_ignores_old_scopes(self):
        sim = Simulation(4112)
        bot = sim.bot
        messages = []
        bot.log = messages.append
        start = sim.clock.now
        bot._review_health((1, 4, start, 100))
        bot._review_health((1, 4, start, 10))
        bot._review_health((1, 6, start + .11, 97))
        bot._review_health((1, 6, start + .11, 97))
        bot._review_health((2, 7, start + .22, 94))
        bot._review_health((2, 8, start + .90, 90))

        drops = [row for row in messages if "event=hp_drop" in row]
        self.assertEqual(len(drops), 1)
        self.assertIn("hp_before=100 hp_after=97", drops[0])
        self.assertIn("hp_frame=6 hp_epoch=1 knockback=unknown", drops[0])

    def test_wait_review_records_specific_blocker_and_long_interval_once(self):
        sim = Simulation(4112)
        bot = sim.bot
        messages = []
        bot.log = messages.append
        bot._vision = {"capture_ts": sim.clock.now, "monsters": sim.mob_boxes(42), "map_id": "tomb"}
        bot._combat_review_wait_hint = "role_unconfirmed", None
        bot._review_combat_wait({"event": "smart_hold"})
        sim.advance(1.1)
        bot._review_combat_wait({"event": "smart_hold"})
        sim.advance(.3)
        bot._review_combat_wait({"event": "smart_hold"})
        bot._review_combat_wait({"event": "smart_attack"})

        self.assertEqual(len(messages), 2)
        self.assertIn("event=wait_long", messages[0])
        self.assertIn("blocker=role_unconfirmed decision=smart_hold", messages[0])
        self.assertIn("duration_ms=1100 visible_boxes=1", messages[0])
        self.assertIn("event=wait_end", messages[1])
        self.assertIn("duration_ms=1400", messages[1])

    def test_submitted_attack_distinguishes_visual_proof_from_ack_hold(self):
        for matched_pose in (True, False):
            with self.subTest(matched_pose=matched_pose):
                sim = Simulation(4112)
                bot = sim.bot
                bot.set_attack_pattern("normal", .1, .2)
                bot.SMART_ATTACK_TIMES = 1
                messages = []
                bot.log = messages.append
                sim.observe("left" if sim.side == "right" else "right", sim.sign * 42)
                sim.observe(sim.side if matched_pose else None, sim.sign * 42, span=.16)
                attack = next(row for row in messages if "提交攻击" in row)
                expected = "pose" if matched_pose else "ack_hold"
                self.assertIn(f"attack_face={sim.side}", attack)
                self.assertIn(f"visual_face={sim.side if matched_pose else '-'}", attack)
                self.assertIn(f"turn_proof={expected}", attack)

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
