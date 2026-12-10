from unittest import TestCase
from unittest.mock import Mock
import numpy as np

from vision_module.nearby_mob_detector import NearbyMobDetector
from vision_module.roi_manager import attack_box_bounds


class PrioritySkeletonCropTests(TestCase):
    scope = ("010004134", "group")
    player = (144, 115, 45, 60)
    measured = (280, 190)
    one = (1, .82, 270, 128, 324, 179)
    two = (1, .69, 360, 128, 420, 178)
    fallback = (.91, 110, 126, 35, 60)

    def setUp(self):
        self.frame = np.full((250, 480, 3), (22, 76, 122), dtype=np.uint8)
        self.detector = NearbyMobDetector(None, Mock(), skeleton_model_path="known")
        self.model = Mock()
        self.model.monster_ids = {1, 2}
        self.model.names = {1: "Skeledog", 2: "Zombie Lupin"}
        self.detector._preview_detector = self.model
        self.detector._run_tomb_group = Mock(return_value=(self.scope, 4., self.frame, (self.fallback,)))

    def bar(self, x):
        self.frame[104:111, x-2:x+53] = 99
        self.frame[106:109, x:x+47] = (6, 6, 6)
        self.frame[106:109, x:x+18] = (48, 201, 28)

    def run_crop(self, *boxes, others=()):
        self.model._onnx_forward.return_value = boxes
        return self.detector._run_priority_tomb_group(
            self.scope, 4., self.frame, bounds=attack_box_bounds(self.player, *self.measured),
            player=self.player, primary=(), player_candidates=others)[3]

    def test_two_distinct_current_hp_bars_confirm_specialist_group(self):
        self.bar(276)
        self.bar(368)
        boxes = self.run_crop(self.two, self.one)
        self.assertEqual([b[1:3] for b in boxes], [(270, 128), (360, 128)])
        self.detector._run_tomb_group.assert_not_called()

    def test_same_bar_or_defeated_proposal_cannot_create_two_targets(self):
        self.bar(276)
        duplicate = (1, .76, 278, 130, 315, 177)
        self.assertEqual(self.run_crop(self.one, self.two, duplicate), (self.fallback,))
        self.detector._run_tomb_group.assert_called_once()

    def test_other_actor_even_with_a_separate_bar_reverts_to_broad(self):
        self.bar(276)
        self.bar(368)
        self.assertEqual(self.run_crop(self.one, self.two, others=((360, 120, 60, 62),)), (self.fallback,))
        self.detector._run_tomb_group.assert_called_once()

    def test_unlisted_class_and_weak_model_do_not_use_their_health_bar(self):
        self.bar(276)
        self.bar(368)
        weak = (1, .64, 360, 128, 420, 178)
        other_species = (2, .92, 360, 128, 420, 178)
        self.assertEqual(self.run_crop(self.one, weak, other_species), (self.fallback,))

    def test_unavailable_specialist_leaves_broad_available(self):
        self.model._onnx_forward.side_effect = RuntimeError("stand-in unavailable model")
        self.assertEqual(self.run_crop(self.one, self.two), (self.fallback,))
        self.assertTrue(self.detector._group_specialist_failed)
