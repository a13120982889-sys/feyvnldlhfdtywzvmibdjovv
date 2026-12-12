"""Display-only scored overlays, including freshness and native size rendering."""
import time
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vision_module.game_view import GameViewWindow, MINIMAP_DOT, draw_preview
from vision_module.vision_panel import VisionPanel


class ScoredPreviewTests(unittest.TestCase):
    def setUp(self):
        self.panel = panel = VisionPanel.__new__(VisionPanel)
        panel.attack_range_px, panel.attack_box_h = 110, 98
        panel._res_lock = Lock()
        panel.vision_on = True
        panel._last_annot_frame = np.zeros((320, 480, 3), np.uint8)
        panel._last_annot_ts = time.time()
        panel.frame_source = panel._result_source = SimpleNamespace(
            sample_issue=lambda s: "", capture_issue=lambda: "")
        panel._last_capture_sample = object()
        panel._result_map = panel._nearby_map = ("map1",)
        panel._hybrid_monster_preview = Mock()
        self.state = SimpleNamespace(bbox=(209, 120, 40, 60), face="left",
                                     face_score=.46, face_margin=.12)
        self.rows = ((.812, 155, 133, 33, 43), (.51, 280, 142, 30, 40, "pred"))
        panel._preview_boxes = self.boxes()

    def boxes(self):
        return self.panel._scored_preview_boxes(self.state, self.rows, *self.panel._role_overlay_boxes(
            self.panel._last_annot_frame.shape, self.state))

    def test_measured_rows_and_facing_are_frozen_without_hybrid_replacement(self):
        self.state.face_margin = .11
        image, boxes = self.panel.latest_preview_frame()
        self.assertIs(image, self.panel._last_annot_frame)
        self.assertEqual([b[-1] for b in boxes], ["RANGE  1", "MON 0.81", "PRED", "PLAYER LEFT"])
        self.assertEqual(self.boxes()[-1][-1], "PLAYER")
        self.panel._hybrid_monster_preview.latest.assert_not_called()

    def test_minimap_ring_and_label_are_visible_at_preview_sizes(self):
        self.state.minimap_dot = (76, 131)
        dot = [box for box in self.boxes() if box[-1] == MINIMAP_DOT]
        self.assertEqual(len(dot), 1)
        for width in (480, 920, 1366):
            image = np.zeros((round(width * 768 / 1366), width, 3), np.uint8)
            x, y = round(76 * width / 1366), round(131 * len(image) / 768)
            image[y, x] = (0, 255, 255)
            draw_preview(image, dot, (0, 0, 1366, 768))
            self.assertEqual(image[y, x].tolist(), [0, 255, 255])
            green = image[:, :, 1] > 125
            self.assertGreater(green[y-9:y+10, x-9:x+10].sum(), 50)
            self.assertGreater(green[y-10:y+11, x+12:].sum(), 15)
        self.state.minimap_dot = None
        self.assertNotIn(MINIMAP_DOT, [box[-1] for box in self.boxes()])

    def test_feature_is_purple_and_uses_only_the_actual_match_score(self):
        self.state.score = .98
        self.state.feature_bbox = (217, 121, 23, 26)
        for tag in (None, (209, 185, 40, 10)):
            self.state.nameplate_tag_box = tag
            for value, label in ((.757, 'FEATURE 0.76'), (None, 'FEATURE'), (float('nan'), 'FEATURE')):
                self.state.feature_score = value
                matches = [row for row in self.boxes() if row[-1].startswith('FEATURE')]
                self.assertEqual(matches, [(*self.state.feature_bbox, '#e577ef', label)])
        self.state.feature_score = .84
        self.state.predicted = True
        self.assertFalse(any(row[-1].startswith('FEATURE') for row in self.boxes()))
        self.state.predicted, self.state.feature_bbox = False, None
        self.assertFalse(any(row[-1].startswith('FEATURE') for row in self.boxes()))

    def test_feature_label_switches_sides_at_the_edge_and_keeps_face_clear(self):
        for width in (480, 920, 1366):
            for left in (0, 1300):
                self.state.bbox = (left, 330, 65, 95)
                self.state.feature_bbox = (left+12, 331, 40, 54)
                self.state.feature_score = .74
                image = np.zeros((round(width*768/1366), width, 3), np.uint8)
                draw_preview(image, self.boxes(), (0, 0, 1366, 768))
                purple = np.all(image == (239, 119, 229), axis=2)
                outside = purple[:, :round(left*width/1366)] if left else purple[:, round(65*width/1366)+2:]
                self.assertGreater(outside.sum(), 20)
                self.assertTrue(purple[round(331*len(image)/768), round((left+12)*width/1366)])
                self.assertFalse(image[round(358*len(image)/768), round((left+32)*width/1366)].any())

    def test_rejects_stale_wrong_mode_or_changed_capture(self):
        p = self.panel
        for name, value in (("_role_reset_pending", True), ("_cap_failed", True),
                            ("_last_annot_ts", time.time() - 1), ("_nearby_map", ("map2",)),
                            ("_group_attack", True), ("frame_source", object())):
            with self.subTest(name=name):
                prev = getattr(p, name, False)
                setattr(p, name, value)
                self.assertIsNone(p.latest_preview_frame())
                setattr(p, name, prev)
        p.frame_source.sample_issue = lambda s: "stale"
        self.assertIsNone(p.latest_preview_frame())

    def test_both_previews_agree_and_native_frame_remains_read_only(self):
        p = self.panel
        self.state.feature_bbox, self.state.feature_score = (215, 121, 26, 31), .73
        p._preview_boxes = self.boxes()
        p.cfg, p._canvas_wh = {"preview_full": True}, (480, 320)
        p._update_anchor = lambda x, y: (x, y)
        frame = p._last_annot_frame
        frame.flags.writeable = False
        expected = np.asarray(p._prepare_preview(frame, self.state, self.rows)["pil"])
        win = GameViewWindow.__new__(GameViewWindow)
        win.canvas = SimpleNamespace(winfo_width=lambda: 480, winfo_height=lambda: 320)
        win._origin, win._last_wh, win._last_frame = (0, 0), (480, 320), None
        win._photo = Mock()
        self.assertTrue(win._render(frame, p._preview_boxes))
        actual = np.asarray(win._photo.paste.call_args.args[0])
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(actual.any())
        self.assertFalse(frame.any())
        win._render(frame, p._preview_boxes)
        self.assertEqual(win._photo.paste.call_count, 1)
        win._render(frame, ())
        self.assertEqual(win._photo.paste.call_count, 2)
        self.assertFalse(np.asarray(win._photo.paste.call_args.args[0]).any())
