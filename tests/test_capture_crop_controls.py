from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from test_capture_freshness import isolated_methods


class CaptureCropControlsTests(TestCase):
    def app_fixture(self, **cfg):
        names = ("_capture_crop_settings", "_apply_capture_crop", "_set_capture_visual_crop",
                 "_capture_has_frame", "_capture_status", "_source_ready", "_game_view_frame")
        scope = isolated_methods("ceshi_latest.py", "App", names)
        cls = type("CaptureControls", (), {name: scope[name] for name in names})
        app = cls()
        app.cfg = cfg
        app._capture_probe_busy = False
        app._capture_error = ""
        return app

    def test_automatic_selection_temporarily_ignores_saved_manual_bounds(self):
        manual = (.1, .2, .8, .9)
        app = self.app_fixture(capture_crop=manual, capture_auto_crop=True)
        card = SimpleNamespace(set_crop_mode=Mock())
        app._frame_source = SimpleNamespace(inner=card)
        app._apply_capture_crop()
        card.set_crop_mode.assert_called_once_with(visual_crop=False, crop_frac=manual, crop_to_window=False)

        app._set_capture_visual_crop(True)
        app._apply_capture_crop()
        card.set_crop_mode.assert_called_with(visual_crop=True, crop_frac=None, crop_to_window=False)
        self.assertEqual(app.cfg["capture_crop"], manual)

        app._set_capture_visual_crop(False)
        app._apply_capture_crop()
        card.set_crop_mode.assert_called_with(visual_crop=False, crop_frac=manual, crop_to_window=False)

    def test_crop_search_can_preview_raw_frame_without_being_ready_to_start(self):
        app = self.app_fixture(capture_visual_crop=True)
        card = SimpleNamespace(visual_crop=True, _last_raw=object())
        source = SimpleNamespace(inner=card, info=lambda: {"signal_status": "crop_searching"})
        app._frame_source = source

        self.assertEqual(app._source_ready(source), (False, "正在自动寻找游戏窗口"))
        self.assertIs(app._game_view_frame(), card._last_raw)

    def test_esp32_click_requires_current_visual_crop_and_uses_raw_rectangle(self):
        scope = isolated_methods("ceshi_latest.py", "KeyCtrl", ("_click_via_input",))
        card = SimpleNamespace(kind="capture_card", visual_crop=True, _crop_rect=None, crop_frac=None,
                               raw_size=lambda: (1280, 720),
                               info=lambda: {"signal_status": "video", "raw": (1920, 1080)})
        capture = SimpleNamespace(_frame_source=SimpleNamespace(inner=card, capture_issue=Mock(return_value="")),
                                  using_frame_source=lambda: True, REF_CLIENT_W=1366, REF_CLIENT_H=768)
        scope["Capture"] = capture
        controller = SimpleNamespace(_im=SimpleNamespace(mode="esp32", click=Mock(return_value=True)),
                                     _esp32_target_res=(1920, 1080))
        click = scope["_click_via_input"]
        self.assertFalse(click(controller, 0, 0, 0))
        card._crop_rect = (300, 40, 800, 450)
        capture._frame_source.capture_issue.return_value = "awaiting"
        self.assertFalse(click(controller, 0, 0, 0))
        controller._im.click.assert_not_called()

        capture._frame_source.capture_issue.return_value = ""
        self.assertTrue(click(controller, 0, 0, 0))
        controller._im.click.assert_called_once_with(0, 300, 40)
