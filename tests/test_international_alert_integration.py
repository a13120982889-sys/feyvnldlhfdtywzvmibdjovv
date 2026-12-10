import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch


APP_ROOT = Path(__file__).resolve().parents[1]
APP_METHODS = {
    "_acknowledge_international_alert", "_poll_international_alert",
    "_trip_international_alert", "_start",
}


class InternationalAlertIntegrationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        source = APP_ROOT / "ceshi_latest.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        app = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "App")
        methods = [node for node in app.body if isinstance(node, ast.FunctionDef) and node.name in APP_METHODS]
        cls.globals = {
            "Path": Path,
            "APP_DIR": APP_ROOT,
            "Theme": SimpleNamespace(GOOD="good", WARN="warning"),
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), cls.globals)

    def test_alarm_pauses_input_before_ringing_and_ack_leaves_app_stopped(self):
        steps = Mock()
        sound = SimpleNamespace(start=steps.start_alarm, stop=steps.stop_alarm, last_error="")
        app = SimpleNamespace(
            bot=SimpleNamespace(run=True, kc=SimpleNamespace(pause_for_local_alert=steps.pause_input)),
            cfg={"international_alert_wav": "test.wav"}, _international_sound=sound,
            _international_audio=lambda: sound, _international_event=None,
            _international_source_scope=("camera", 9, "map", None),
            _reset_international_monitor=steps.reset_monitor, _international_banner=Mock(),
            _set_international_status=Mock(), tab_bar=Mock(), LOG_TAB=4, tab3="log",
            _section_bars={"log": Mock()}, log=Mock(),
        )

        def stop():
            app.bot.run = False
            steps.stop_app()

        app._stop = stop
        event = SimpleNamespace(reason="template", detail="Popup", template="popup", score=.91)
        evidence = Mock(side_effect=lambda *, target, **kwargs: SimpleNamespace(start=target))
        with patch.dict(self.globals, {"threading": SimpleNamespace(Thread=evidence)}), patch(
            "vision_module.international_alert.save_alert_frame", return_value=Path("proof.png")
        ) as save:
            self.globals["_trip_international_alert"](app, event)

        self.assertIs(app._international_event, event)
        self.assertFalse(app.bot.run)
        self.assertEqual([call[0] for call in steps.mock_calls], [
            "reset_monitor", "pause_input", "start_alarm", "stop_app",
        ])
        sound.start.assert_called_once_with("test.wav")
        save.assert_called_once_with(event, APP_ROOT / "alerts" / "international")

        self.globals["_start"](app)
        self.assertFalse(app.bot.run)
        self.assertIs(app._international_event, event)

        self.globals["_acknowledge_international_alert"](app)
        sound.stop.assert_called_once_with()
        self.assertIsNone(app._international_event)
        self.assertEqual(app._international_wait_for_clear, (("camera", 9), "template"))
        self.assertFalse(app.bot.run)
        app._international_banner.pack_forget.assert_called_once_with()

    def make_poll_app(self, *, running=True):
        source = SimpleNamespace(inner=SimpleNamespace(stream_epoch=9), wait_for_new_sample=Mock())
        worker = SimpleNamespace(template_count=0, poll=Mock(return_value=None), submit=Mock(), begin=Mock())
        return SimpleNamespace(
            bot=SimpleNamespace(run=running, map_cfg={"cw_map_id": "map"}), _frame_source=source, cfg={},
            _international_event=None, _international_source_scope=(source, 9, "map", None),
            _international_last_video_at=float("-inf"), _international_alert=worker,
            _international_monitor_status=None, _international_last_submit=0.0,
            _international_sequence=None, _international_map_probe=Mock(), _international_wait_for_clear=None,
            _trip_international_alert=Mock(), _reset_international_monitor=Mock(), _set_international_status=Mock(),
        )

    def test_poll_skips_stale_wrong_stream_and_invalid_capture_but_accepts_blank_video(self):
        app = self.make_poll_app()
        capture = app._frame_source.wait_for_new_sample
        poll = self.globals["_poll_international_alert"]
        frame = object()
        discarded = [(9, "video", 9.70), (9, "video", 10.10), (8, "video", 9.90),
                     (9, "no_signal", 9.90), (9, "hdcp", 9.90)]
        with patch.dict(self.globals, {"time": SimpleNamespace(monotonic=lambda: 10.0)}):
            for sequence, (epoch, signal, timestamp) in enumerate(discarded, start=1):
                capture.return_value = SimpleNamespace(
                    epoch=epoch, signal=signal, captured_mono=timestamp, sequence=sequence,
                    frame=frame, captured_at=1000.0,
                )
                poll(app)
            app._international_alert.submit.assert_not_called()
            capture.return_value = SimpleNamespace(
                epoch=9, signal="blank", captured_mono=9.90, sequence=6,
                frame=frame, captured_at=1001.0,
            )
            poll(app)
        capture.assert_called_with(5, timeout=0)
        app._international_alert.submit.assert_called_once_with(
            frame, sequence=6, captured_mono=9.90, captured_at=1001.0,
            stream_epoch=9, watch_anomalies=True, map_probe=app._international_map_probe,
        )

    def test_poll_delivers_pending_alarm_before_requesting_another_frame(self):
        app = self.make_poll_app()
        event = SimpleNamespace(reason="template")
        app._international_alert.poll.return_value = event
        self.globals["_poll_international_alert"](app)
        app._trip_international_alert.assert_called_once_with(event)
        app._frame_source.wait_for_new_sample.assert_not_called()

    def test_standby_submits_fresh_video_without_map_monitor_and_delivers_administrator_alarm(self):
        app = self.make_poll_app(running=False)
        capture = app._frame_source.wait_for_new_sample
        poll = self.globals["_poll_international_alert"]
        frame = object()
        with patch.dict(self.globals, {"time": SimpleNamespace(monotonic=lambda: 10.0)}):
            capture.return_value = SimpleNamespace(
                epoch=9, signal="blank", captured_mono=9.9, sequence=1,
                frame=frame, captured_at=1001.0,
            )
            poll(app)
            app._international_alert.submit.assert_not_called()
            capture.return_value.signal = "video"
            capture.return_value.sequence = 2
            poll(app)
        app._international_alert.submit.assert_called_once_with(
            frame, sequence=2, captured_mono=9.90, captured_at=1001.0,
            stream_epoch=9, watch_anomalies=False, map_probe=None,
        )
        event = SimpleNamespace(reason="administrator_bubble")
        app._international_alert.poll.return_value = event
        poll(app)
        app._trip_international_alert.assert_called_once_with(event)
        self.assertFalse(app.bot.run)

    def test_acknowledged_visual_alarm_is_rearmed_only_on_same_stream(self):
        poll = self.globals["_poll_international_alert"]
        for previous_epoch in (8, 9):
            with self.subTest(previous_epoch=previous_epoch):
                app = self.make_poll_app(running=False)
                app._international_source_scope = None
                app._international_wait_for_clear = ((app._frame_source, previous_epoch), "administrator_bubble")
                app._frame_source.wait_for_new_sample.return_value = None
                with patch.dict(self.globals, {"time": SimpleNamespace(monotonic=lambda: 10.0)}):
                    poll(app)
                self.assertEqual(app._international_alert.begin.call_args.kwargs["wait_for_clear"],
                                 "administrator_bubble" if previous_epoch == 9 else False)
                self.assertIsNone(app._international_wait_for_clear)
