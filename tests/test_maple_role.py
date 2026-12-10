from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from dataclasses import replace

from vision_module.maple_role import MapleRoleTracker
from vision_module.maple_xfeat_upstream.adapter import PersonObservation


class MapleRoleTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((220, 360, 3), dtype=np.uint8)
        self.tag = (99, 140, 84, 17)
        x, y, w, h = self.tag
        self.plate = self.frame[y:y + h, x:x + w]
        cv2.putText(self.plate, "MyPlayer", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, .48, (210, 210, 210), 1)
        self.box = (117, 88, 48, 52)
        self.proof = PersonObservation(
            self.box, (141, 140), (119, 88, 30, 27), "right", 1., 1., "nameplate_votes",
            "nametag_full", ("nametag_full",), 1.7, self.tag, .92,
        )
        self.detector = Mock(ready=True, nameplate_template=self.plate.copy(), profile_id="my-player",
                             frame_size=self.frame.shape[:2])
        self.camera = Mock()
        self.camera.update.return_value = SimpleNamespace(camera=(22., 50.))
        self.yellow = Mock()
        self.yellow.detect.return_value = {"detected": True, "raw_world": (159., 115.)}
        with patch("vision_module.maple_role.UpstreamPersonDetector", return_value=self.detector):
            self.tracker = MapleRoleTracker("profile")
        self.addCleanup(self.tracker.close)

    def update(self, now, observation, *, proposals=()):
        self.detector.observe.return_value = observation
        with patch("vision_module.maple_role.create_localizer", return_value=self.camera), patch(
            "vision_module.maple_role.YellowWorldReference", return_value=self.yellow
        ):
            return self.tracker.update(self.frame, now, map_id="010004136", proposals=proposals)

    def test_calibrated_anchor_publishes_actual_feet_and_does_not_consume_duplicate(self):
        located = self.update(1., self.proof)
        self.assertEqual(located.feet, (141, 140))
        self.assertEqual(located.nameplate_box, self.tag)
        self.assertEqual(located.score, .92)
        held = self.update(1., self.proof)
        self.assertEqual(held.last_bbox, self.box)
        self.assertIsNone(held.bbox)
        self.detector.observe.assert_called_once()

    def test_yellow_checks_feature_continuation_but_does_not_confirm_rival(self):
        self.update(1., self.proof)
        self.update(1.1, self.proof)
        feature = PersonObservation(
            self.box, (141, 140), (119, 88, 30, 27), "right", 1.2, 1.2, "feature",
            "two_stage_feature", ("two_stage_feature",), .81,
        )
        resumed = self.update(1.2, feature, proposals=((.86, self.box),))
        self.assertEqual(resumed.yellow_status, "黄点联动")
        self.assertEqual(resumed.bbox, self.box)
        held = self.update(1.3, feature, proposals=((.86, self.box), (.92, (128, 90, 49, 50))))
        self.assertEqual(held.identity, "my-player")
        self.assertEqual(held.last_bbox, self.box)
        self.assertIsNone(held.bbox)
        self.assertIsNone(self.update(1.8, feature).bbox)

    def test_different_name_at_same_position_does_not_reassign_role(self):
        self.update(1., self.proof)
        self.update(1.1, self.proof)
        self.plate[:] = 0
        cv2.putText(self.plate, "OtherGuy", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, .48, (210, 210, 210), 1)
        result = self.update(1.2, self.proof)
        self.assertIsNone(result.bbox)
        self.assertEqual(result.last_bbox, self.box)

    def test_yellow_dot_without_map_assets_cannot_stand_in_for_world_coordinates(self):
        self.yellow.detect.return_value = {"detected": True, "raw_world": None}
        result = self.update(1.2, self.proof)
        self.assertEqual(result.bbox, self.box)
        self.assertEqual(result.yellow_status, "黄点已观测")

    def test_local_head_and_motion_continue_without_world_coordinates(self):
        self.detector.automatic_owner = "my-player"
        self.yellow.detect.return_value = {"detected": True, "raw_world": None}
        self.update(1., self.proof)
        moved = (129, 90, 48, 52)
        feature = (134, 91, 30, 27)
        self.detector.match_role_feature.return_value = (.92, feature)
        with patch("vision_module.maple_role.predict_actor_feet", return_value=(153., 142.)):
            followed = self.update(1.08, None, proposals=((.84, moved),))
            self.assertEqual(followed.bbox, moved)
            self.assertEqual(followed.feature_bbox, feature)
            self.assertIsNone(followed.nameplate_box)
            rival = (140, 92, 51, 50)
            self.assertIsNone(self.update(1.16, None, proposals=((.84, moved), (.90, rival))).bbox)
            self.assertIsNone(self.update(1.65, None, proposals=((.84, moved),)).bbox)

    def test_pet_overlap_uses_live_head_and_full_name_when_yolo_loses_the_owner(self):
        self.detector.automatic_owner = "my-player"
        self.yellow.detect.return_value = {"detected": True, "raw_world": None}
        self.update(1., self.proof)
        self.detector.match_role_feature.return_value = (.95, self.proof.feature_bbox)
        obstructed = replace(self.proof, nameplate_box=None, nameplate_score=None)
        with patch("vision_module.maple_role.predict_actor_feet", return_value=(141., 140.)):
            result = self.update(1.08, obstructed, proposals=((.44, (150, 90, 42, 57)),))
            self.assertEqual(result.bbox, self.box)
            self.assertIsNone(result.nameplate_box)
            result = self.update(1.16, obstructed, proposals=((.85, (150, 90, 42, 57)),))
            self.assertIsNone(result.bbox)
