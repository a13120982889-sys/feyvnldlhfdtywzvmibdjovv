"""Raster-only continuity. These boxes are never published as observations."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vision_module.game_view import (GameViewWindow, MINIMAP_DOT, PreviewContinuity,
                                     PreviewFrame, PreviewGuides)
from vision_module.vision_panel import VisionPanel


class PreviewContinuityTests(unittest.TestCase):
    player = (200, 120, 40, 60, "#ffe54b", "PLAYER LEFT")
    tag = (190, 185, 60, 14, "#e6dc28", "NAMEPLATE")
    feature = (207, 121, 23, 26, "#e577ef", "FEATURE 0.84")
    area = (110, 101, 220, 98, "#ff565b", "RANGE  1")
    dot = (52, 53, 10, 10, "#72f04c", MINIMAP_DOT)
    mob = (270, 130, 32, 40, "#56ff83", "MON 0.95")
    guide = PreviewGuides(player[:4], (106, 194), (286, 150), (), tag[:4])

    def setUp(self):
        self.paint = PreviewContinuity()
        self.rows = self.area, self.mob, self.player, self.tag, self.feature, self.dot
        self.paint.update(1, 10., self.rows, self.guide)

    def test_one_miss_maintains_boxes_tag_and_guides_but_time_limit_is_absolute(self):
        self.paint.update(1, 10.03, self.rows, self.guide)
        missing = (self.area, self.player)
        for stamp in (10.06, 10.12, 10.16):
            rendered, guide = self.paint.update(1, stamp, missing, None)
            self.assertCountEqual(rendered, self.rows)
            self.assertEqual(guide, self.guide)
        boxes, guide = self.paint.update(1, 10.23, missing, None)
        self.assertCountEqual(boxes, missing)
        self.assertIsNone(guide)
        self.assertEqual(len(missing), 2)

    def test_first_sighting_death_map_change_and_capture_gap_do_not_leave_ghosts(self):
        self.assertNotIn(self.mob, self.paint.update(1, 10.01, (), None)[0])
        for scope, stamp, gone in [(1, 10.09, (self.mob[:4],)), (2, 10.09, ()), (1, 11., ())]:
            with self.subTest(scope=scope, stamp=stamp):
                self.setUp()
                self.paint.update(1, 10.04, self.rows, self.guide)
                boxes, guide = self.paint.update(scope, stamp, (self.player,), None, gone)
                self.assertNotIn(self.mob, boxes)
                self.assertFalse(guide and guide.target)
                if not gone:
                    self.assertEqual(boxes, (self.player,))

    def test_score_order_and_pixel_jitter_stay_steady_while_real_motion_follows(self):
        other = (70, 130, 32, 40, "#56ff83", "MON 0.70")
        self.paint.update(1, 10.01, (*self.rows, other), self.guide)
        jitter = (272, 129, 33, 42, self.mob[4], "MON 0.73")
        player = (201, 119, 40, 60, self.player[4], "PLAYER")
        boxes, _ = self.paint.update(1, 10.03, (other, jitter, player), None)
        self.assertEqual([b for b in boxes if b[-1].startswith("MON")], [self.mob, other])
        self.assertIn(self.player, boxes)
        boxes, _ = self.paint.update(1, 10.05, ((230, *self.player[1:]),), None)
        self.assertIn((220, *self.tag[1:]), boxes)
        self.assertIn((237, *self.feature[1:]), boxes)

    def test_display_pair_keeps_raw_metadata_and_new_pixels_in_both_views(self):
        self.paint.update(1, 10.03, self.rows, self.guide)
        raw = self.area, self.player
        paint = self.paint.update(1, 10.07, raw, None)
        p = VisionPanel.__new__(VisionPanel)
        p._canvas_wh = 480, 320
        p.cfg = {"preview_full": True}
        p._update_anchor = lambda x, y: (x, y)
        player = SimpleNamespace(bbox=self.player[:4], locked=True)
        win = GameViewWindow.__new__(GameViewWindow)
        win.visible = win.raster_preview = True
        win.window = Mock()
        win.canvas = SimpleNamespace(winfo_width=lambda: 480, winfo_height=lambda: 320)
        win._origin, win._last_wh, win._last_frame = (0, 0), (480, 320), None
        win._photo = Mock()
        win._fps_n, win._fps_t, win._target_fps, win._next_due = 0, None, 60, 0
        win._schedule = win._update_display_status = Mock()
        for level in (5, 52):
            pixels = np.full((320, 480, 3), level, np.uint8)
            pixels.flags.writeable = False
            pair = PreviewFrame(pixels, raw, None, paint)
            self.assertIs(pair[1], raw)
            win.get_detection_frame = lambda: pair
            win._tick()
            large = np.asarray(win._photo.paste.call_args.args[0])
            small = np.asarray(p._prepare_preview(pixels, player, [], preview=(player, None, paint))["pil"])
            np.testing.assert_array_equal(large, small)
            self.assertEqual(large[0, 0, 0], level)
            self.assertTrue(np.all(pixels == level))
            self.assertFalse(pixels.flags.writeable)

    def test_combat_bridge_uses_only_fresh_support_for_known_mobs(self):
        self.paint.update(1, 10.04, self.rows, self.guide, combat=True)
        stranger = (120, *self.mob[1:])
        shifted = (278, *self.mob[1:])
        roi = (0, 0, 300, 300, "#52d9ff", "SEARCH ROI")
        empty = (*self.area[:4], "#ffbc49", "RANGE  0")
        for t in (10.14, 10.22, 10.34):
            boxes, guide = self.paint.update(1, t, (empty, self.player, roi), None,
                                             combat=True, support=(stranger, shifted))
            self.assertIn(self.feature, boxes)
            self.assertIn(self.tag, boxes)
            self.assertNotIn(roi, boxes)
            self.assertIn((*empty[:4], self.area[4], "RANGE  0"), boxes)
            self.assertTrue(guide.target)
            self.assertEqual(sum(b[-1].startswith("MON") for b in boxes), 1)
            self.assertNotIn(stranger, boxes)
        boxes, guide = self.paint.update(1, 10.36, (self.player,), None, (shifted[:4],),
                                        combat=True, support=(shifted,))
        self.assertFalse(guide and guide.target)
        self.assertFalse(any(b[-1].startswith("MON") for b in boxes))
        boxes, guide = self.paint.update(1, 10.41, (self.player,), None, combat=True)
        self.assertEqual(boxes, (self.player,))
        self.assertIsNone(guide)

    def test_combat_player_hold_never_renews_prediction_or_changes_state(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel._monster_attack = (10., 270)
        self.assertTrue(panel._combat_preview_active(10.3))
        self.assertFalse(panel._combat_preview_active(11.))
        real = SimpleNamespace(bbox=self.player[:4], locked=True, predicted=False, face="left")
        lost = SimpleNamespace(bbox=None, locked=True, predicted=True, predicted_feet=(220, 180))
        shape = (320, 480, 3)
        panel._preview_role(shape, real, 10., combat=True)
        for t in (10.08, 10.19, 10.28, 10.33):
            shown = panel._preview_role(shape, lost, t, combat=True)
            self.assertEqual(shown.bbox, real.bbox)
            self.assertEqual(shown.face, "left")
            self.assertIsNone(lost.bbox)
            self.assertTrue(lost.predicted)
        self.assertIs(panel._preview_role(shape, lost, 10.35, combat=True), lost)
