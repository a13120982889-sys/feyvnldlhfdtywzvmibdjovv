"""Display-only scored overlays, including freshness and native size rendering."""
import time
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_module.game_view import GameViewWindow, MINIMAP_DOT, draw_preview
from vision_module.hybrid_preview import PreviewPacket
from vision_module.vision_panel import PlayerState, VisionPanel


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

    def test_guide_uses_live_lock_or_chase_then_nearest_measured_target(self):
        p = self.panel
        self.state.locked = True
        now = time.monotonic()
        rows = ((.9, 238, 130, 20, 40, "pred"), (.9, 242, 210, 20, 40),
                (.9, 246, 130, 20, 40), (.9, 268, 130, 20, 40),
                (.9, 140, 130, 20, 40), (.9, 379, 130, 20, 40))
        packet = dict(dying_mobs=(rows[2],), patrol_mobs=rows, live_mobs=(), map_id="map1", capture_epoch=8)
        bot = p._preview_bot = SimpleNamespace(
            _smart_active=True, _smart_seen_t=now, _smart_target_x=390,
            SMART_FAKE_ON=True, SMART_FAKE_RADIUS=12, SMART_FAKE_TTL=3, _smart_fake=[(278, 150, now)])
        before = bot._smart_fake.copy()
        guides = p._debug_guides(self.state, (), packet)
        self.assertEqual(guides.target, (389, 150))
        self.assertEqual(guides.band, (106, 194))
        bot._smart_active = False
        self.assertEqual(p._debug_guides(self.state, (), packet).target, (150, 150))
        bot._patrol_point = (90, 125)
        bot._smart_chase = SimpleNamespace(target_x=100, seen_at=now, scope=("map1", 8, (0, 50, 110), 16))
        self.assertEqual(p._debug_guides(self.state, (), packet).target, (389, 150))
        bot._smart_chase.seen_at -= 1
        self.assertEqual(p._debug_guides(self.state, (), packet).target, (150, 150))
        self.assertEqual(bot._smart_fake, before)
        self.assertEqual(packet["live_mobs"], ())

    def test_guide_band_follows_group_or_custom_height_and_rejects_estimates(self):
        p = self.panel
        self.state.locked = True
        p.attack_box_h = 48
        high = ((.8, 110, 90, 30, 38),)
        self.assertIsNotNone(p._debug_guides(self.state, high).target)
        for group in (False, True):
            p._group_attack = group
            p._preview_bot = SimpleNamespace(attack_box_y_custom=not group)
            guide = p._debug_guides(self.state, high)
            self.assertEqual(guide.band, (126, 174))
            self.assertIsNone(guide.target)
        self.state.predicted = True
        self.assertIsNone(p._debug_guides(self.state, self.rows))
        self.state.predicted, self.state.locked = False, False
        self.assertIsNone(p._debug_guides(self.state, self.rows))

    def test_cropped_dashes_use_original_signed_pixels_and_leave_avatar_clear(self):
        self.state.bbox, self.state.locked = (400, 190, 40, 60), True
        rows = ((.88, 80, 200, 40, 40),)
        p = self.panel
        guide = p._debug_guides(self.state, rows)
        boxes = p._scored_preview_boxes(self.state, rows, *p._role_overlay_boxes((400, 600), self.state))
        source = (40, 80, 480, 280)
        plain = np.zeros((140, 240, 3), np.uint8)
        draw_preview(plain, boxes, source)
        painted = np.zeros_like(plain)
        with patch("vision_module.game_view.cv2.putText", wraps=cv2.putText) as put:
            draw_preview(painted, boxes, source, guide)
        captions = [call.args[1] for call in put.call_args_list]
        self.assertEqual(captions[-1], "dx:-320 dy:0")
        self.assertLess(captions.index("PLAYER LEFT"), len(captions)-1)
        self.assertLess(captions.index("MON 0.88"), len(captions)-1)
        for row in (48, 92):
            self.assertEqual(painted[row, 4].tolist(), [204, 171, 82])
        # Count distinct cyan dashes along the link, well away from the two boxes.
        bright = painted[70, 50:169, 0] > 125
        self.assertGreater(np.count_nonzero(bright[1:] & ~bright[:-1]), 7)
        np.testing.assert_array_equal(painted[58:82, 182:198], plain[58:82, 182:198])
        self.assertTrue(all(len(box) == 6 for box in boxes))

    def test_guides_are_paired_across_previews_and_invalidate_the_draw_cache(self):
        p = self.panel
        self.state.locked = True
        p.cfg = {"preview_full": True}
        p._update_anchor = lambda x, y: (x, y)
        frame = p._last_annot_frame
        frame.flags.writeable = False
        rows = ((.9, 32, 143, 32, 44),)
        p._preview_boxes = p._scored_preview_boxes(
            self.state, rows, *p._role_overlay_boxes(frame.shape, self.state))
        p._preview_guides = p._debug_guides(self.state, rows)
        pair = p.latest_preview_frame()
        source, boxes = pair
        self.assertIs(source, frame)
        self.assertIs(boxes, p._preview_boxes)
        self.assertEqual(pair.debug_guides.target, (48, 165))
        for width, height in ((480, 320), (384, 256)):
            p._canvas_wh = (width, height)
            win = GameViewWindow.__new__(GameViewWindow)
            win.canvas = SimpleNamespace(winfo_width=lambda: width, winfo_height=lambda: height)
            win._origin, win._last_wh, win._last_frame = (0, 0), (width, height), None
            win._photo = Mock()
            with patch("vision_module.game_view.cv2.putText", wraps=cv2.putText) as put:
                expected = np.asarray(p._prepare_preview(frame, self.state, rows)["pil"])
            self.assertIn("dx:-181 dy:15", [call.args[1] for call in put.call_args_list])
            win._render(source, boxes, pair.debug_guides)
            actual = np.asarray(win._photo.paste.call_args.args[0])
            np.testing.assert_array_equal(expected, actual)
            win._render(source, boxes, pair.debug_guides)
            self.assertEqual(win._photo.paste.call_count, 1)
            p.cfg["preview_debug_guides"] = False
            win._render(source, boxes)
            plain = np.asarray(win._photo.paste.call_args.args[0])
            np.testing.assert_array_equal(plain, np.asarray(p._prepare_preview(frame, self.state, rows)["pil"]))
            self.assertFalse(np.array_equal(plain, actual))
            p.cfg["preview_debug_guides"] = True
        self.assertFalse(frame.flags.writeable)
        self.assertFalse(frame.any())

    def test_predicted_frames_hold_facing_and_range_but_never_refresh_control(self):
        p, frame = self.panel, self.panel._last_annot_frame
        p.cfg, p._canvas_wh = {"preview_full": True}, (480, 320)
        p._update_anchor = lambda x, y: (x, y)
        p.last_frame_ts = p._last_capture_ts = time.time()
        p.last_monsters = []
        active = PlayerState(bbox=self.state.bbox, locked=True, face="left", face_score=.9, face_margin=.5)
        predicted = PlayerState(locked=True, predicted=True, last_confirmed_bbox=active.bbox,
                                predicted_feet=(239, 184), face="right", face_score=.9, face_margin=.5)
        frame.flags.writeable = False
        for elapsed in (0, .04, .13, .199, .201, .26):
            with self.subTest(elapsed=elapsed):
                p.last_state = state = active if elapsed == 0 else predicted
                with patch("vision_module.vision_panel.time.monotonic", return_value=10 + elapsed), patch(
                        "vision_module.vision_panel.draw_preview", wraps=draw_preview) as draw:
                    p._prepare_preview(frame, state, self.rows)
                boxes = draw.call_args.args[1]
                labels = [b[-1] for b in boxes]
                self.assertEqual("PLAYER LEFT" in labels, elapsed <= .20)
                self.assertEqual("ESTIMATED" in labels, elapsed > .20)
                self.assertEqual(any(label.startswith("RANGE") for label in labels), elapsed <= .20)
                if elapsed:
                    self.assertIsNone(draw.call_args.args[-1])
                    control = p.latest()
                    self.assertIs(control["player"], predicted)
                    self.assertTrue(control["player"].predicted)
                    self.assertIsNone(control["player"].bbox)
                    self.assertEqual(control["monsters"], [])
                    self.assertEqual(control["player"].face, "right")
                if 0 < elapsed <= .20:
                    player = next(b for b in boxes if b[-1] == "PLAYER LEFT")
                    self.assertEqual(player, (216, 123, 40, 60, "#ffe54b", "PLAYER LEFT"))
                    self.assertEqual(boxes[0][:2], (126, 104))
        self.assertFalse(frame.any())

    def test_missing_role_has_bounded_hold_and_cannot_cross_epoch_or_map(self):
        p = self.panel
        shape = p._last_annot_frame.shape
        sample = SimpleNamespace(epoch=4)
        self.state.locked = True
        lost = PlayerState(last_confirmed_bbox=self.state.bbox)
        p._preview_role(shape, self.state, 1., sample)
        held = p._preview_role(shape, lost, 1.12, sample)
        self.assertEqual(held.bbox, self.state.bbox)
        self.assertIsNone(lost.bbox)
        expired = p._preview_role(shape, lost, 1.21, sample)
        self.assertIs(expired, lost)
        self.assertEqual(p._role_overlay_boxes(shape, expired)[1][0][4], "#929ca9")
        p._preview_role(shape, self.state, 2., sample)
        self.assertIs(p._preview_role(shape, lost, 2.01, SimpleNamespace(epoch=5)), lost)
        p._preview_role(shape, self.state, 3., sample)
        p._nearby_map = ("map2",)
        self.assertIs(p._preview_role(shape, lost, 3.01, sample), lost)

    def test_hybrid_hold_moves_player_and_range_together_without_moving_minimap(self):
        origin = SimpleNamespace(sequence=8, captured_mono=10.)
        sample = SimpleNamespace(sequence=9, captured_mono=10.05)
        actor = (*self.state.bbox, "#e6dc28", "NAME MATCH")
        marker = (15, 30, 10, 10, "#72f04c", MINIMAP_DOT)
        search = (12, 20, 304, 240, "#52d9ff", "SEARCH ROI")
        area = (119, 101, 220, 98, "#e62828", "")
        packet = PreviewPacket(sample, (), origin, None, (), (marker, search, area, actor),
                               self.state.bbox, (214, 118, 40, 60))
        result = VisionPanel._hybrid_role_overlay(packet)
        self.assertEqual(result, (marker, search, (124, 99, *area[2:]), (214, 118, *actor[2:])))
        self.assertIsNone(packet.actor_box)
        sample.captured_mono = 10.21
        result = VisionPanel._hybrid_role_overlay(packet)
        self.assertEqual(result[-1][-1], "ESTIMATED")
        self.assertEqual(len(result), 3)

    def test_full_frame_outside_range_is_visible_without_changing_boxes_or_count(self):
        p = self.panel
        self.state.locked = True
        far = (.88, 397, 125, 36, 50)
        high = (.98, 390, 20, 38, 44)
        packet = dict(live_mobs=(), patrol_mobs=(), dying_mobs=())
        boxes = p._scored_preview_boxes(self.state, (), *p._role_overlay_boxes((320, 480), self.state))
        for p._group_attack in (True, False):
            guides = p._debug_guides(self.state, (), packet, full_mobs=(far, high, (*far, "pred")))
            self.assertEqual(guides.target, (415, 150))
            self.assertEqual([b[-1] for b in guides.outside], ["MON 0.88"])
            with patch("vision_module.game_view.cv2.putText", wraps=cv2.putText) as put:
                draw_preview(np.zeros_like(p._last_annot_frame), boxes, (0, 0, 480, 320), guides)
            labels = [c.args[1] for c in put.call_args_list]
            self.assertIn("dx:186 dy:0", labels)
            self.assertIn("MON 0.88", labels)
            self.assertIn("RANGE  0", labels)
            self.assertEqual([b[-1] for b in boxes], ["RANGE  0", "PLAYER LEFT"])
            self.assertFalse(packet["live_mobs"])

    def test_link_starts_at_nameplate_center_in_cropped_and_scaled_preview(self):
        p = self.panel
        self.state.locked = True
        self.state.nameplate_tag_box = (198, 184, 52, 16)
        guide = p._debug_guides(self.state, ((.9, 368, 130, 32, 40),))
        img = np.zeros((140, 220, 3), np.uint8)
        with patch("vision_module.game_view.cv2.putText", wraps=cv2.putText) as put:
            draw_preview(img, self.boxes(), (20, 40, 440, 280), guide)
        self.assertIn("dx:160 dy:-42", [call.args[1] for call in put.call_args_list])
        self.assertGreater(int(img[76, 102, 0]), 90)
        self.assertLess(int(img[55, 105, 0]), 50)
