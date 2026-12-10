import unittest
from unittest.mock import Mock

import numpy as np

from vision_module.raffle_pose_gate import RafflePoseGate


class RafflePoseGateTests(unittest.TestCase):
    box = (.71, 20, 20, 50, 60)

    def setUp(self):
        self.gate = RafflePoseGate()
        self.gate._has_red_cap = Mock(return_value=True)
        self.gate._classify = Mock(side_effect=lambda frame, box: {
            80: "ambiguous", 120: "live", 160: "unrelated",
        }[int(frame[40, 40, 0])])
        self.scope = (object(), 0, "010006030")

    def check(self, appearance, at, *, scrolling=False, scope=None):
        frame = np.zeros((140, 170, 3), np.uint8)
        frame[20:80, 20:70] = appearance
        if scrolling:
            frame[:, 95:] = 180
        return self.gate.filter(frame, [self.box], at, self.scope if scope is None else scope)

    def test_new_ambiguous_pose_is_held_even_when_background_changes(self):
        self.assertEqual(self.check(80, 1.0), [])
        self.assertEqual(self.check(80, 1.15, scrolling=True), [])
        self.assertEqual(self.check(80, 1.35), [])
        self.gate._classify.assert_called_once()

    def test_release_needs_a_distinct_live_pose_and_fresh_time(self):
        self.assertEqual(self.check(80, 1.0), [])
        self.assertEqual(self.check(160, 1.12), [])
        self.assertEqual(self.check(120, 1.12), [])
        self.assertEqual(self.check(120, 1.14), [self.box])

    def test_stationary_active_and_nonraffle_poses_pass(self):
        self.assertEqual(self.check(120, 1.0), [self.box])
        self.assertEqual(self.check(120, 1.28), [self.box])
        self.assertEqual(self.check(80, 1.34), [self.box])
        self.assertEqual(self.check(80, 1.40), [])
        self.gate.reset()
        self.assertEqual(self.check(160, 1.41), [self.box])

    def test_capture_epoch_or_player_loss_resets_previous_confirmation(self):
        self.assertEqual(self.check(120, 1.0), [self.box])
        new_scope = (self.scope[0], 1, self.scope[2])
        self.assertEqual(self.check(80, 1.03, scope=new_scope), [])
        self.assertEqual(self.check(120, 1.14, scope=new_scope), [self.box])
        self.gate.reset()
        self.assertEqual(self.check(80, 1.16, scope=new_scope), [])

    def test_packaged_pose_bank_loads_both_groups(self):
        groups = self.gate._load()
        self.assertGreater(len(groups[True]), 0)
        self.assertGreater(len(groups[False]), 0)
        self.assertTrue(all(pose.image.shape == pose.mask.shape for group in groups.values() for pose in group))
