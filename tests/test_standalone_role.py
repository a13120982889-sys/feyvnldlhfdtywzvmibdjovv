import json
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_module.standalone_role import RoleEstimateDiagnostic, StandaloneRoleTracker
from vision_module.vision_panel import VisionPanel
from vision_module.player_localization_standalone.src.vision.player_localizer import PlayerLocalizer
from vision_module.player_localization_standalone.src.vision.template_resolution import TemplateSources
from vision_module.player_localization_standalone.src.vision.tracker import MinimapTracker


class NameplateDiagnosticLoggingTests(TestCase):
    def setUp(self):
        self.logs = []
        self.tracker = StandaloneRoleTracker(None, logger=self.logs.append)
        self.addCleanup(self.tracker.close)

    def _capture(self, at, status, *, source="nametag_text", blocker=None, events=()):
        observed = status == "confirmed"
        report = {
            "found": observed,
            "observed": observed,
            "source": source,
            "selected": {"source": source, "feet": [180, 145]} if observed else None,
            "counts": {event["reason"]: 1 for event in events},
            "events": list(events),
            "continuity": list(events),
            "frame_at": at,
        }
        estimate = None
        if blocker:
            estimate = RoleEstimateDiagnostic(
                "short_window_expired", stationary_blocker=blocker,
            )
        self.tracker._log_nameplate_diagnostic(
            at, {"nameplate_diagnostics": report},
            map_id="010004134", stream_epoch=4, status=status, estimate=estimate,
        )

    def _trace(self, index):
        head, raw = self.logs[index].split(" trace=", 1)
        self.assertIn("[名牌诊断]", head)
        self.assertIn("map=010004134", head)
        self.assertIn("capture_epoch=4", head)
        return head, json.loads(raw)

    def test_loss_recovery_and_sustained_loss_samples_use_current_capture(self):
        miss = {"stage": "feature", "reason": "feature_continuity_no_match",
                "best_score": .64, "best_eligible_score": .64, "threshold": .68}
        self._capture(10., "confirmed")
        self._capture(10.2, "confirmed")
        self.assertEqual(self.logs, [])

        self._capture(10.3, "lost", source="none", blocker="minimap_motion_unverified", events=[miss])
        self._capture(10.6, "lost", source="none", blocker="minimap_motion_unverified", events=[miss])
        self.assertEqual(len(self.logs), 1)
        loss, trace = self._trace(0)
        self.assertIn("event=transition", loss)
        self.assertIn("tracker_status=lost", loss)
        self.assertIn("capture_mono_s=10.300000", loss)
        self.assertEqual(trace["events"], [miss])
        self.assertEqual(trace["estimate_reason"], "short_window_expired")
        self.assertEqual(trace["stationary_blocker"], "minimap_motion_unverified")

        lower_score = {**miss, "best_score": .59, "best_eligible_score": None}
        self._capture(11.4, "lost", source="none", blocker="minimap_motion_unverified", events=[lower_score])
        heartbeat, trace = self._trace(1)
        self.assertIn("event=sample", heartbeat)
        self.assertIn("capture_mono_s=11.400000", heartbeat)
        self.assertEqual(trace["events"], [lower_score])
        self.assertEqual(trace["continuity"], [lower_score])

        self._capture(11.45, "confirmed")
        recovered, trace = self._trace(2)
        self.assertIn("event=transition", recovered)
        self.assertIn("tracker_status=confirmed", recovered)
        self.assertEqual(trace["selected"]["source"], "nametag_text")
        self.assertEqual(trace["events"], [])
        self._capture(12.7, "confirmed")
        self.assertEqual(len(self.logs), 3)

    def test_healthy_feature_continuation_records_the_selected_source_and_score(self):
        self._capture(10., "confirmed")
        accepted = {"stage": "feature", "reason": "feature_continuity_accepted",
                    "score": .73, "threshold": .68}
        self._capture(10.2, "confirmed", source="two_stage_continuity_right", events=[accepted])
        self._capture(10.3, "confirmed", source="two_stage_continuity_right", events=[accepted])
        self.assertEqual(len(self.logs), 1)
        head, trace = self._trace(0)
        self.assertIn("event=continuity", head)
        self.assertIn("tracker_status=confirmed", head)
        self.assertEqual(trace["selected"]["source"], "two_stage_continuity_right")
        self.assertEqual(trace["events"], [accepted])
        self.assertEqual(trace["continuity"], [accepted])


class StandaloneRoleIntegrationTests(TestCase):
    def test_templates_load_from_unicode_directory(self):
        with TemporaryDirectory(prefix="角色标定-") as directory:
            pixels = np.full((12, 52, 3), (20, 95, 160), dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", pixels)
            self.assertTrue(ok)
            (Path(directory) / "player_nametag.png").write_bytes(encoded.tobytes())
            np.testing.assert_array_equal(TemplateSources(directory).read("player_nametag.png"), pixels)

    def test_minimap_rails_accept_hough_arrays_from_opencv_4_and_5(self):
        tracker = MinimapTracker()
        edges = np.zeros((200, 200), dtype=np.uint8)
        rails = np.array([[10, 80, 110, 80], [10, 143, 110, 143]], dtype=np.int32)
        with patch.object(cv2, "HoughLinesP", return_value=rails):
            flat = tracker._horizontal_frame_regions(edges, 85, 60)
        self.assertTrue(flat)
        with patch.object(cv2, "HoughLinesP", return_value=rails[:, None, :]):
            self.assertEqual(tracker._horizontal_frame_regions(edges, 85, 60), flat)

    def test_calibration_result_cannot_survive_a_map_round_trip(self):
        assets = SimpleNamespace(active=lambda: (None, None, False))
        tracker = StandaloneRoleTracker(assets)
        self.addCleanup(tracker.close)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        tracker.update(frame, 10., map_id="1")
        pending = Future()
        tracker.job = pending, frame, 10., tracker.scope_generation
        tracker.update(frame, 10.2, map_id="2")
        pending.set_result(("owner", SimpleNamespace(name="owner")))
        tracker.update(frame, 10.4, map_id="1")
        self.assertEqual(tracker.samples, [])


    def test_relock_invalidates_the_previous_vision_result_immediately(self):
        panel = SimpleNamespace(_res_lock=Lock(), _result_source=object())
        VisionPanel.reload_role_templates(panel, refresh_appearance=True)
        self.assertIsNone(panel._result_source)
        self.assertTrue(panel._role_reset_pending)
        self.assertTrue(panel._role_refresh_pending)
        VisionPanel.reload_role_templates(panel)
        self.assertFalse(panel._role_refresh_pending)

    def test_manual_relock_uses_known_owner_and_rejects_a_different_hud_name(self):
        tracker = StandaloneRoleTracker(None)
        tracker.reader = Mock()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        tracker.reader.read_hud.return_value = "other"
        self.assertEqual(tracker._read_identity(frame, (), None, "owner", True, same_owner=True),
                         ("other", None))
        tracker.reader.identify.assert_not_called()
        tracker.reader.read_hud.return_value = ""
        tracker._read_identity(frame, (), None, "owner", True, same_owner=True)
        tracker.reader.identify.assert_called_once_with(frame, (), "owner", minimap_box=None)

    def test_manual_relock_requests_refresh_while_the_existing_profile_is_active(self):
        profile = Path("previous")
        assets = SimpleNamespace(active=lambda: (profile, "owner", False))
        tracker = StandaloneRoleTracker(assets, refresh_appearance=True)
        self.addCleanup(tracker.close)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        locator = Mock(settings={}, detector=Mock(player_parts=[]))
        locator.process.return_value = None, {}
        with (patch.object(tracker, "_auto_calibrate", return_value=False) as scan,
              patch.object(tracker, "_locator", return_value=locator)):
            self.assertEqual(tracker.update(frame, 10., map_id="1").calibration_message, "正在重新锁定本人")
            self.assertTrue(scan.call_args.args[-1])
            self.assertTrue(scan.call_args.kwargs["same_owner"])
            tracker.update(frame, 18.1, map_id="1")
            self.assertFalse(tracker.refresh_appearance)
            self.assertFalse(scan.call_args.kwargs["same_owner"])
        self.assertEqual(assets.active()[0], profile)

    def test_auto_facing_labels_need_both_visual_walks_and_are_reset_on_scope_change(self):
        profile = Path("auto")
        assets = SimpleNamespace(active=lambda: (profile, "owner", False))
        geometry = SimpleNamespace(get=lambda _: {"map_id": 1}, close=Mock())
        logs = []
        tracker = StandaloneRoleTracker(assets, geometry, logger=logs.append)
        self.addCleanup(tracker.close)
        sprite = np.random.default_rng(20).integers(30, 230, (18, 16), dtype=np.uint8)
        mirrored = cv2.flip(sprite, 1)

        with TemporaryDirectory() as directory:
            detector = PlayerLocalizer(directory)
            detector.facing_templates_gray = {"right": sprite, "left": mirrored}
            detector.two_stage_profile = {"offset_from_feet_y": 33}
            detector.player_localization_is_fresh = lambda: True
            locator = SimpleNamespace(settings={}, detector=detector, process=Mock())

            def sample(at, direction, x, template, *, epoch=1, y=100, fresh=True, moving=True,
                       observed=True, screen_x=None):
                frame = np.zeros((240, 360, 3), dtype=np.uint8)
                screen_x = x if screen_x is None else screen_x
                feet = screen_x, 142
                frame[88:106, screen_x - 8:screen_x + 8] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
                stamp = at + tracker.clock_offset
                locator.process.return_value = None, {
                    "observed": observed, "name_loaded": True, "yellow": True,
                    "feet": feet, "player_bbox": (screen_x - 20, 84, 40, 58),
                    "world_context": {
                        "fresh": fresh, "map_id": 1, "world_basis": ("test",), "world": (x, y),
                        "observed_at": stamp if fresh else stamp - .15, "frame_at": stamp,
                        "steps": (8., 8.), "horizontal_moving": bool(direction),
                    },
                }
                return tracker.update(frame, at, map_id="1", confirmed_map_id="1", stream_epoch=epoch,
                                      direction=direction, movement_active=moving)

            with (patch.object(tracker, "_auto_calibrate", return_value=False),
                  patch.object(tracker, "_locator", return_value=locator)):
                sample(9.3, -1, 140, sprite, observed=False)
                # A centered camera keeps the measured feet still despite real yellow-dot movement.
                for at, x in ((9.4, 140), (9.47, 150), (9.54, 162)):
                    self.assertEqual(sample(at, 1, x, mirrored, screen_x=140).pose_status,
                                     "auto_facing_unverified")
                # Auto calibration used a mirrored left-facing capture under the "right" label.
                for at, x in ((10., 140), (10.07, 150), (10.14, 162)):
                    result = sample(at, 1, x, mirrored)
                    self.assertEqual((result.facing, result.face_score, result.face_margin), ("", 0., 0.))
                    self.assertEqual(result.pose_status, "auto_facing_unverified")
                sample(10.18, 1, 164, mirrored, observed=False)
                # A held direction and vertical falling motion cannot label the sprite.
                for at, x, y in ((10.25, 162, 100), (10.32, 150, 108), (10.39, 140, 116)):
                    self.assertEqual(sample(at, -1, x, sprite, y=y).pose_status, "auto_facing_unverified")
                sample(10.42, 0, 140, sprite, moving=False)
                # Movement from a stale minimap observation cannot label the sprite either.
                for at, x in ((10.46, 162), (10.53, 150), (10.60, 140)):
                    self.assertEqual(sample(at, -1, x, sprite, fresh=False).pose_status, "auto_facing_unverified")
                # Once both directions have fresh measured walks, future still frames use visual evidence.
                for at, x in ((10.67, 162), (10.74, 150), (10.81, 140)):
                    learned = sample(at, -1, x, sprite)
                self.assertEqual((learned.facing, learned.pose_status), ("left", "movement_calibrated_template"))
                standing = sample(10.88, 0, 140, mirrored, moving=False)
                self.assertEqual((standing.facing, standing.pose_status), ("right", "movement_calibrated_template"))
                self.assertGreater(standing.face_score, .95)
                self.assertGreater(standing.face_margin, .12)
                restarted = sample(11., 0, 140, mirrored, epoch=2, moving=False)
                self.assertEqual((restarted.facing, restarted.face_score, restarted.face_margin), ("", 0., 0.))
                self.assertEqual(restarted.pose_status, "auto_facing_unverified")

        self.assertTrue(any("reason=screen_x_insufficient direction=right" in line
                            and "raw_left=1.000" in line and "world_dx=22.00" in line
                            and "screen_dx=0.00" in line for line in logs))
        self.assertTrue(any("event=sample reason=role_unconfirmed direction=left" in line
                            and "raw_left=-" in line for line in logs))
        self.assertTrue(any("event=walk_reset reason=role_unconfirmed direction=right" in line
                            and "samples=3" in line and "estimate_reason=" in line for line in logs))
        self.assertTrue(any("event=walk_reset reason=horizontal_input_released direction=left" in line
                            and "samples=1" in line for line in logs))
        self.assertTrue(any("reason=world_y_shift direction=left" in line and "world_dy=8.00" in line
                            for line in logs))
        no_world = [line for line in logs if "reason=no_fresh_world direction=left" in line]
        self.assertEqual(len(no_world), 1)
        self.assertIn("raw_left=- raw_right=- margin=-", no_world[0])
        self.assertEqual(sum("event=label_learned" in line for line in logs), 2)
        self.assertTrue(any("reason=calibration_complete" in line
                            and "learned_left=right learned_right=left" in line for line in logs))
        self.assertTrue(any("event=labels_reset reason=scope_changed" in line
                            and "previous_left=right previous_right=left" in line for line in logs))

    def test_auto_facing_weak_scores_are_diagnostic_only_and_limit_repeated_logs(self):
        logs = []
        tracker = StandaloneRoleTracker(None, logger=logs.append)
        frame = np.zeros((160, 200, 3), dtype=np.uint8)
        detector = SimpleNamespace(last_feature_bbox=None)

        def weak_match(_gray, _feet):
            detector.last_facing_scores = .65, .21
            return "right", .65, False

        detector._detect_facing_direction = weak_match
        sample = ("test", (0., 0.), 8.)
        for at, side in ((10., 1), (10.02, 1), (10.04, 1), (10.06, -1), (11.05, 1)):
            self.assertEqual(tracker._facing(detector, frame, (90., 120.), at, False, side, sample),
                             ("", 0., 0., "auto_facing_unverified"))

        self.assertEqual(len(logs), 3)
        self.assertTrue(all("reason=weak_template_score" in line and "raw_left=0.210 raw_right=0.650 margin=0.440"
                            in line for line in logs))
        self.assertIn("direction=left", logs[1])
        self.assertIn("suppressed=2", logs[2])

    def test_map_geometry_load_preserves_the_current_visual_locator(self):
        tracker = StandaloneRoleTracker(None)
        geometry = {"map_id": 1}
        with patch("vision_module.standalone_role.PlayerLocator") as locator_type:
            initial = tracker._locator(Path("profile"), "1", None)
            self.assertIs(tracker._locator(Path("profile"), "1", geometry), initial)
            initial.attach_geometry.assert_called_once_with(geometry)
            initial.detector.reset_player_tracking.assert_not_called()
            locator_type.assert_called_once()
