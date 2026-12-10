import ast
from pathlib import Path
from queue import Empty, SimpleQueue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


def load_methods(filename, class_name, names):
    path = Path(__file__).resolve().parents[1] / filename
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"Empty": Empty, "time": SimpleNamespace(monotonic=lambda: 60.0),
             "threading": SimpleNamespace(Thread=Mock()), "Theme": SimpleNamespace(GOOD="green")}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    return scope


class MapTitleLockTests(unittest.TestCase):
    def test_start_without_waypoints_uses_visual_mode_and_skips_minimap_template(self):
        scope = load_methods("ceshi_latest.py", "App", {"_start", "_on_map"})
        scope["messagebox"] = Mock()
        scope["save_config"] = Mock()
        scope["Theme"].ACCENT = "green"
        app = Mock(dot=SimpleNamespace(tpl=None), _map_workshop=SimpleNamespace(recording_route=False),
                   _cw_map_catalog={"Forest": {}}, _atk2_visible=False, cfg={})
        app._source_ready.return_value = True, ""
        app._workshop_locked_map.return_value = "Forest"
        app._input_backend_value.return_value = "local"
        app._vision_switch_on.return_value = True
        app._ensure_vision_panel.return_value = True
        map_cfg = {"cw_map_id": "010002020", "layers": [{"waypoints": [], "cp_flash": True}]}
        app._refresh_map_list.return_value = {"Forest": map_cfg}
        app._needs_cw_world_projection.return_value = False
        app._on_map.side_effect = lambda **kwargs: scope["_on_map"](app, **kwargs)
        app.fast_move_var.get.return_value = "关"
        app._lie_alert.return_value = None
        app.bot.wps = []
        app.bot.can_start_without_waypoints.return_value = True
        app.bot.kc.board_jump_selected.return_value = False
        app.bot.start.return_value = True

        scope["_start"](app)

        app.bot.start.assert_called_once_with()
        app.bot.set_wps.assert_called_once_with(map_cfg)
        app._on_map.assert_called_once_with(_silent=False)
        app._warn_missing_rope_tops.assert_not_called()
        app.btn_stop.config.assert_called_once_with(state="normal")
        scope["messagebox"].showwarning.assert_not_called()

    def test_guided_map_read_falls_back_to_native_frame_when_uncertain(self):
        scan = load_methods("ceshi_latest.py", "App", {"_scan_main_map_title"})["_scan_main_map_title"]
        native, exact_frame = object(), object()
        box = (4, 28, 180, 145)
        catalog = {"Tomb III": {}}
        uncertain = SimpleNamespace(reason="ambiguous", score=.76)
        confirmed = SimpleNamespace(reason="exact", score=.96)
        reader = Mock()
        reader.match.side_effect = [uncertain, confirmed]
        app = SimpleNamespace(_map_title_generation=1, _map_title_lock=None,
                              _map_title_reader=reader, _map_title_result=SimpleQueue())
        scan(app, 1, ("source", 5), 1.0, native, catalog, (exact_frame, box))
        first, second = reader.match.call_args_list
        self.assertEqual(first.args, (exact_frame, catalog))
        self.assertEqual(first.kwargs, {"minimap_box": box})
        self.assertEqual(second.args, (native, catalog))
        self.assertIs(app._map_title_result.get_nowait()[3], confirmed)

    def test_main_window_drops_pending_result_and_resumes_fresh_scan_on_unlock(self):
        scope = load_methods("ceshi_latest.py", "App", {"_main_map_title_tick", "_confirm_main_map"})
        source = SimpleNamespace(stream_epoch=7)
        pending = SimpleQueue()
        pending.put((2, (source, 7), 58.0, "a different map", None))
        map_guidance = (object(), (4, 28, 180, 145))
        app = SimpleNamespace(
            _main_map_source_key=lambda: source, _sync_main_map_source=lambda: source,
            _map_title_source=source, _map_title_generation=2, _map_title_lock=None,
            _map_title_choice="Tomb III", _map_title_catalog={"Tomb III": {}}, _map_title_manual=True,
            _map_title_result=pending, _map_title_busy=True, _map_title_next_scan=0.0,
            map_var=Mock(), cmb_map=Mock(), _map_title_confirm=Mock(), _set_main_map_status=Mock(),
            _on_map=Mock(return_value=True), bot=SimpleNamespace(run=False), root=Mock(),
            _main_map_title_tick=Mock(), _apply_main_map_title=Mock(),
            _scan_main_map_title=Mock(), _read_main_map_frame=Mock(return_value=object()),
            vision_panel=SimpleNamespace(latest_minimap_frame=Mock(return_value=map_guidance)),
        )
        scope["_confirm_main_map"](app)
        self.assertEqual(app._map_title_lock, "Tomb III")
        self.assertEqual(app._map_title_generation, 3)
        scope["_main_map_title_tick"](app)
        self.assertFalse(app._map_title_busy)
        app._apply_main_map_title.assert_not_called()
        app._read_main_map_frame.assert_not_called()
        app.vision_panel.latest_minimap_frame.assert_not_called()
        scope["threading"].Thread.assert_not_called()
        app._set_main_map_status.assert_called_once_with("已锁定 Tomb III", "green")

        app._map_title_lock = None
        app._map_title_generation += 1
        pending.put((2, (source, 7), 58.0, "a different map", None))
        scope["_main_map_title_tick"](app)
        self.assertTrue(app._map_title_busy)
        app._apply_main_map_title.assert_not_called()
        app._read_main_map_frame.assert_called_once_with(native=True)
        scope["threading"].Thread.return_value.start.assert_called_once()
        self.assertEqual(scope["threading"].Thread.call_args.kwargs["args"][0], 4)
        self.assertIs(scope["threading"].Thread.call_args.kwargs["args"][-1], map_guidance)

    def test_standalone_editor_drains_result_without_checking_the_window_while_locked(self):
        scope = load_methods("map_editor.py", "MapEditor", {"_update_map_title"})
        pending = SimpleQueue()
        pending.put((1, "Tomb I", False))
        editor = SimpleNamespace(
            hwnd=4, _map_lock=("Tomb III", "010004136", 4), _map_title_epoch=1,
            _map_title_running=True, _map_title_manual=False, _map_title_results=pending,
            _game_header_visible=Mock(), cap=Mock(), _set_map_title_message=Mock(),
        )
        scope["_update_map_title"](editor)
        self.assertFalse(editor._map_title_running)
        self.assertTrue(pending.empty())
        editor._game_header_visible.assert_not_called()
        editor.cap.client.assert_not_called()
        editor._set_map_title_message.assert_not_called()
        scope["threading"].Thread.assert_not_called()
