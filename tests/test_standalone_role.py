from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_module.standalone_role import StandaloneRoleTracker
from vision_module.vision_panel import VisionPanel
from vision_module.player_localization_standalone.src.vision.template_resolution import TemplateSources
from vision_module.player_localization_standalone.src.vision.tracker import MinimapTracker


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

    def test_map_geometry_load_preserves_the_current_visual_locator(self):
        tracker = StandaloneRoleTracker(None)
        geometry = {"map_id": 1}
        with patch("vision_module.standalone_role.PlayerLocator") as locator_type:
            initial = tracker._locator(Path("profile"), "1", None)
            self.assertIs(tracker._locator(Path("profile"), "1", geometry), initial)
            initial.attach_geometry.assert_called_once_with(geometry)
            initial.detector.reset_player_tracking.assert_not_called()
            locator_type.assert_called_once()
