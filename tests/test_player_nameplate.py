"""Render and expose current Maple_xfeat role evidence in the preview."""

import ast
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vision_module.game_view import GameViewWindow, MINIMAP_DOT
from vision_module.hybrid_preview import PreviewPacket
from vision_module.maple_role import RoleObservation
from vision_module.vision_panel import PlayerState, VisionPanel


class NameplatePreviewTests(unittest.TestCase):
    body = (218, 127, 44, 68)
    nameplate = (208, 198, 64, 14)

    def test_preview_draws_its_own_overlay_while_the_next_recognition_is_committing(self):
        from vision_module.frame_source import FrameSample
        import time

        now = time.monotonic()
        pixels = np.zeros((360, 640, 3), dtype=np.uint8)
        origin = FrameSample(pixels.copy(), 9, 4, time.time(), now - .06, now - .06)
        observed = FrameSample(pixels, 10, 4, time.time(), now - .03, now - .03)
        next_frame = FrameSample(pixels.copy(), 11, 4, time.time(), now, now)
        scope = ("010002023",)
        source = SimpleNamespace(sample_issue=lambda sample: "" if sample is next_frame else "stale")
        state = PlayerState(bbox=self.body, locked=True)
        panel = self.panel()
        panel._result_source = source
        panel._result_map = scope
        panel._last_capture_sample = observed
        panel._last_annot_ts = time.time()
        panel._last_annot_frame = pixels
        panel._last_overlay = ((10, 15, 20, 20, "#3cdc3c", ""),)
        panel.last_state = state
        panel.last_monsters = [(0.9, 10, 15, 20, 20)]
        dot = (23, 25, 10, 10, "#72f04c", MINIMAP_DOT)
        packet = PreviewPacket(next_frame, ((0.8, 12, 15, 20, 20, "pred"),), origin,
                               (220, 128, 44, 68), (),
                               ((*self.body, "#e6dc28", "NAME MATCH"),
                                (*self.nameplate, "#e6dc28", "NAMEPLATE"), dot), self.body)
        panel._hybrid_monster_preview = SimpleNamespace(latest=lambda requested: packet)

        rendered, overlay = panel.latest_detection_frame()
        self.assertIs(rendered, next_frame.frame)
        self.assertIn((12, 15, 20, 20, "#ffb400", ""), overlay)
        self.assertIn((220, 128, 44, 68, "#e6dc28", "NAME MATCH"), overlay)
        self.assertIn((210, 199, 64, 14, "#e6dc28", "NAMEPLATE"), overlay)
        self.assertIn(dot, overlay)
        self.assertIs(panel.latest()["player"], state)
        self.assertEqual(panel.latest()["monsters"], [(0.9, 10, 15, 20, 20)])
        panel._hybrid_monster_preview.latest = lambda requested: None
        self.assertIs(panel.latest_detection_frame()[0], next_frame.frame)
        source.sample_issue = lambda sample: "stale"
        self.assertIs(panel.latest_detection_frame()[0], observed.frame)

    def test_group_preview_includes_upper_platform_without_adding_attack_candidates(self):
        panel = self.panel()
        near = (.91, 250, 140, 39, 43)
        high = (.95, 130, 30, 40, 44)
        recovery = (.80, 360, 160, 39, 43)
        candidates = [near, recovery]
        rows = panel._preview_monster_rows(None, "010004136", None, candidates, (), True, (near, high))
        self.assertEqual(rows, (near, high, recovery))
        self.assertEqual(candidates, [near, recovery])

    @staticmethod
    def panel(*observations):
        panel = VisionPanel.__new__(VisionPanel)
        values = iter(observations)
        role = SimpleNamespace(last_named=float("-inf"))

        def update(frame, now, **context):
            observation = next(values)
            if observation.bbox is not None and observation.nameplate_box is not None:
                role.last_named = now
            return observation

        role.update = update
        panel._maple_role = role
        panel._nearby_map = ("010004136",)
        panel._res_lock = Lock()
        panel._result_is_current = lambda: True
        panel.vision_on = True
        panel.last_monsters = []
        panel.last_frame_ts = panel._last_capture_ts = 0.
        panel.cfg = {"preview_full": True}
        panel.attack_range_px = 120
        panel.attack_box_h = 70
        panel.yolo = SimpleNamespace(available=True, character_detections=(), minimap_box=None)
        panel._use_yolo = lambda: True
        panel._cw_yolo_selected = lambda: False
        panel._update_anchor = lambda x, y: (x, y)
        return panel

    @staticmethod
    def publish(panel, frame, now):
        panel._last_capture_sample = SimpleNamespace(frame=frame)
        panel.last_state = panel._track_nameplate_player(frame, PlayerState(), now)
        return panel.latest()["player"]

    def test_status_thumbnail_uses_confirmed_frame_then_original_crop(self):
        original = np.full((14, 64, 3), 92, dtype=np.uint8)
        original.setflags(write=False)
        panel = self.panel(
            RoleObservation(bbox=self.body, feet=(240, 195), last_bbox=self.body,
                            nameplate_box=self.nameplate, nameplate_template=original,
                            identity="character", calibrated=True, score=.96),
            RoleObservation(last_bbox=self.body, nameplate_template=original,
                            identity="character", calibrated=True),
        )
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        x, y, width, height = self.nameplate
        frame[y:y + height, x:x + width] = (31, 128, 223)
        active = self.publish(panel, frame, 10.)
        self.assertEqual(active.search_mode, "名牌跟踪")
        caption, crop = panel.latest_nameplate_crop()
        self.assertEqual(caption, "当前名牌")
        np.testing.assert_array_equal(crop, frame[y:y + height, x:x + width])
        self.assertFalse(np.shares_memory(crop, frame))

        self.publish(panel, np.zeros_like(frame), 10.2)
        caption, crop = panel.latest_nameplate_crop()
        self.assertEqual(caption, "锁定样本")
        np.testing.assert_array_equal(crop, original)
        self.assertFalse(crop.flags.writeable)
        panel._result_is_current = lambda: False
        self.assertIsNone(panel.latest_nameplate_crop())

    def test_minimized_preview_skips_render_and_resumes_on_restore(self):
        mode = ["iconic"]
        delays, rendered = [], []
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        view = GameViewWindow.__new__(GameViewWindow)
        view.window = SimpleNamespace(winfo_viewable=lambda: True,
                                      winfo_toplevel=lambda: SimpleNamespace(state=lambda: mode[0]))
        view.visible = True
        view._fps_n, view._fps_t, view._next_due = 1, 1, 1
        view.get_frame = lambda: frame
        view.get_overlay = None
        view._render = lambda image: rendered.append(image) or True
        view._update_display_status = lambda: None
        view._schedule = delays.append
        view._target_fps = 60

        view._tick()
        self.assertEqual(delays, [150])
        self.assertEqual(rendered, [])
        self.assertIsNone(view._fps_t)

        mode[0] = "normal"
        view._tick()
        self.assertIs(rendered[0], frame)
        self.assertLess(delays[-1], 150)

    def test_preview_holds_range_for_200ms_without_changing_nameplate_evidence(self):
        returned = (303, 127, 44, 68)
        panel = self.panel(
            RoleObservation(bbox=self.body, feet=(240, 195), last_bbox=self.body,
                            nameplate_box=self.nameplate, identity="character", calibrated=True, score=.94),
            RoleObservation(last_bbox=self.body, identity="character", calibrated=True),
            RoleObservation(last_bbox=self.body, identity="character", calibrated=True),
            RoleObservation(bbox=returned, feet=(325, 195), last_bbox=returned,
                            identity="character", calibrated=True, score=.92),
        )

        captions = []
        view = GameViewWindow.__new__(GameViewWindow)
        view._frame_size = (640, 360)
        view._fps = 60
        view.click_enabled = False
        view.embedded = True
        view.as_game_window = False
        view.bar = SimpleNamespace(config=lambda **values: captions.append(values["text"]))
        view._bar_text = None
        view.get_player_status = panel.latest_nameplate_status

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        sequence = ((10., self.body, True), (10.12, self.body, False),
                    (12.70, self.body, False), (12.74, returned, True))
        for now, expected_box, confirmed in sequence:
            with self.subTest(at=now):
                player = self.publish(panel, frame, now)
                self.assertTrue(player.locked)
                self.assertEqual(player.predicted, not confirmed)
                self.assertEqual(player.bbox, expected_box if confirmed else None)
                self.assertEqual(player.last_confirmed_bbox, None if confirmed else expected_box)
                self.assertEqual(player.role_identity, "character")
                if not confirmed:
                    expected_mode = "名牌已锁，短时遮挡" if now < 10.55 else "名牌已锁，等待位置"
                    self.assertEqual(player.search_mode, expected_mode)

                view._update_display_status()
                self.assertTrue(captions[-1].endswith("人物已锁定"), captions[-1])
                with patch("vision_module.vision_panel.time.monotonic", return_value=now):
                    preview = panel._prepare_preview(frame, player, [])
                self.assertEqual(preview["mode"], "人物已锁定")
                if not confirmed:
                    self.assertNotIn("0.00", preview["info"])
                pixels = np.asarray(preview["pil"])
                self.assertEqual(bool(np.any(np.all(pixels == (230, 40, 40), axis=2))), confirmed or now == 10.12)
                self.assertIs(panel.latest()["player"], player)
                self.assertEqual(player.predicted, not confirmed)
                colors = [rectangle[4] for rectangle in panel._overlay_rectangles(frame.shape, player, [])]
                self.assertEqual("#e62828" in colors, confirmed)
                self.assertEqual("#929ca9" in colors, not confirmed)

    def test_each_overlay_identifies_its_current_evidence(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        head = (225, 128, 30, 27)
        search = (116, 68, 257, 220)
        panel = self.panel(
            RoleObservation(bbox=self.body, feet=(240, 195), last_bbox=self.body,
                            nameplate_box=self.nameplate, calibrated=True, feature_bbox=head,
                            search_bbox=search, predicted_feet=(244, 195)),
            RoleObservation(bbox=self.body, feet=(240, 195), last_bbox=self.body,
                            calibrated=True, feature_bbox=head),
            RoleObservation(last_bbox=self.body, calibrated=True, predicted_feet=(264, 201)),
            RoleObservation(last_bbox=self.body, calibrated=True),
        )
        active = self.publish(panel, frame, 10.)
        overlay = panel._overlay_rectangles(frame.shape, active, [])
        self.assertIn((*search, "#52d9ff", "SEARCH ROI"), overlay)
        self.assertIn((*self.body, "#e6dc28", "NAME MATCH"), overlay)
        self.assertIn((*self.nameplate, "#e6dc28", "NAMEPLATE"), overlay)
        self.assertIn((*head, "#e577ef", "FEATURE"), overlay)
        self.assertIn((238, 189, 12, 12, "#e577ef", "PREDICTED FEET"), overlay)
        pixels = np.asarray(panel._prepare_preview(frame, active, [])["pil"])
        self.assertTrue(np.any(np.all(pixels == (229, 119, 239), axis=2)))
        self.assertTrue(np.any(np.all(pixels == (82, 217, 255), axis=2)))

        feature = self.publish(panel, frame, 10.1)
        overlay = panel._overlay_rectangles(frame.shape, feature, [])
        self.assertIn((*head, "#72f04c", "FEATURE LOCATED"), overlay)
        self.assertNotIn("NAMEPLATE", {box[-1] for box in overlay})
        estimated = self.publish(panel, frame, 10.2)
        overlay = panel._overlay_rectangles(frame.shape, estimated, [])
        self.assertEqual({box[-1] for box in overlay}, {"ESTIMATED", "PREDICTED FEET"})
        held = self.publish(panel, frame, 10.3)
        self.assertEqual(panel._overlay_rectangles(frame.shape, held, []), ((*self.body, "#929ca9", ""),))

    def test_annotated_preview_displays_the_exact_frame_used_to_draw_boxes(self):
        measured = np.zeros((16, 24, 3), dtype=np.uint8)
        newer = np.ones_like(measured)
        packets = [((2, 4, 7, 5, "#e6dc28", "NAME MATCH"),), ()]
        frames, overlays = [], []
        view = GameViewWindow.__new__(GameViewWindow)
        view.window = SimpleNamespace(winfo_viewable=lambda: True,
                                      winfo_toplevel=lambda: SimpleNamespace(state=lambda: "normal"))
        view.visible = True
        view._fps_n, view._fps_t, view._next_due = 0, None, 0.
        view.get_frame = lambda: newer
        view.get_detection_frame = lambda: (measured, packets[0]) if not frames else None
        view._render = lambda frame: frames.append(frame) or True
        view._update_overlay = overlays.append
        view._update_display_status = lambda: None
        view._schedule = lambda delay: None
        view._target_fps = 60
        view._tick()
        view._tick()
        self.assertIs(frames[0], measured)
        self.assertIs(frames[1], newer)
        self.assertEqual(overlays, packets)

    def test_uncalibrated_role_has_no_focus_box_or_thumbnail(self):
        panel = self.panel(RoleObservation())
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        player = self.publish(panel, frame, 10.)
        self.assertFalse(player.locked)
        self.assertEqual(panel.latest_nameplate_status(), "正在自动识别本人")
        self.assertIsNone(panel.latest_nameplate_crop())
        self.assertEqual(panel._overlay_rectangles(frame.shape, player, []), ())

    def test_capture_size_change_requests_recalibration_without_a_position(self):
        panel = self.panel(RoleObservation(calibration_size=(768, 1366)))
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        player = self.publish(panel, frame, 10.)
        self.assertFalse(player.locked)
        self.assertEqual(panel.latest_nameplate_status(), "请重新标定角色（原 1366 × 768）")
        self.assertIsNone(panel.latest_nameplate_crop())
        self.assertEqual(panel._overlay_rectangles(frame.shape, player, []), ())

    def test_app_status_exposes_only_current_validated_yellow_linkage(self):
        source = Path(__file__).resolve().parents[1] / "ceshi_latest.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        app_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "App")
        method = next(node for node in app_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_game_view_player_status")
        scope = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
        get_status = scope["_game_view_player_status"]

        state = PlayerState(nameplate_status="人物已锁定", yellow_status="黄点联动")
        panel = SimpleNamespace(latest=lambda: {"player": state})
        app = SimpleNamespace(vision_panel=panel)
        self.assertEqual(get_status(app), "人物已锁定  ·  黄点联动")
        state.yellow_status = "黄点已观测"
        self.assertEqual(get_status(app), "人物已锁定")
        state.nameplate_status = "请重新标定角色"
        self.assertEqual(get_status(app), "请重新标定角色")
        panel.latest = lambda: {"player": None}
        self.assertEqual(get_status(app), "")


if __name__ == "__main__":
    unittest.main()
