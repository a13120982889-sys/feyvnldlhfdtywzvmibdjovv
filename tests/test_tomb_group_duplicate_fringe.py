from unittest import TestCase
from unittest.mock import patch
import cv2
import numpy as np
from vision_module.tomb_scenery import filter_tomb_group_duplicates

class NestedTombGroupTests(TestCase):
    wide = (.12, 120, 92, 105, 51)
    narrow = (.14, 147, 91, 78, 52)
    other = (.91, 278, 92, 62, 51)

    def setUp(self):
        self.frame=np.full((225,385,3),(55,75,97),np.uint8)
        rough=np.random.default_rng(66107).integers(24,165,(34,23,3),dtype=np.uint8)
        self.frame[99:133,123:146]=rough
        patcher=patch("vision_module.tomb_scenery._group_fringe_templates", return_value=(
            (rough, cv2.cvtColor(rough,cv2.COLOR_BGR2GRAY), .93, .43),))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nested_weak_duplicate_is_replaced_by_the_tight_box(self):
        self.assertEqual(filter_tomb_group_duplicates(self.frame, [self.wide,self.other,self.narrow]),
                         [self.other,self.narrow])

    def test_unexplained_overlap_is_not_suppressed(self):
        self.frame[99:133,123:146]=(185,162,120)
        self.assertEqual(filter_tomb_group_duplicates(self.frame, [self.wide,self.narrow]),
                         [self.wide,self.narrow])

    def test_distinct_current_health_bars_win_even_when_the_fringe_matches(self):
        with patch("vision_module.tomb_scenery.monster_health_bar_for_box",
                   side_effect=[(164,65),(188,66)]):
            self.assertEqual(filter_tomb_group_duplicates(self.frame,[self.wide,self.narrow]),
                             [self.wide,self.narrow])

    def test_match_does_not_remove_high_confidence_or_use_a_predicted_box(self):
        high=(.81,*self.wide[1:5])
        predicted=(*self.narrow,"pred")
        self.assertEqual(filter_tomb_group_duplicates(self.frame,[high,self.narrow]),[high,self.narrow])
        self.assertEqual(filter_tomb_group_duplicates(self.frame,[self.wide,predicted]),[self.wide,predicted])
