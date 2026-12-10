from unittest import TestCase
import numpy as np
from vision_module.tomb_health_bar import monster_health_bar_centers, monster_health_bar_for_box

GREEN = (44, 210, 25)
RED = (15, 26, 183)


class JoinedTombHealthBars(TestCase):
    def setUp(self):
        self.frame = np.full((240, 420, 3), (22, 76, 122), dtype=np.uint8)

    def rim(self, x=100, y=99, finish=None):
        right = x + 54 if finish is None else finish
        self.frame[y - 2:y + 5, x - 2:right] = 102
        self.frame[y:y + 3, x:x + 48] = (7, 7, 7)

    def test_touching_green_and_red_share_one_center(self):
        self.rim()
        self.frame[99:102, 100:108] = GREEN
        self.frame[99:102, 108:128] = RED
        self.assertEqual(monster_health_bar_centers(self.frame), ((121, 100),))

    def test_shadowed_and_antialiased_seams_share_one_center(self):
        for seam in (((7, 7, 7), (7, 7, 7)), ((94, 170, 158), (14, 43, 134))):
            with self.subTest(seam=seam):
                self.rim()
                self.frame[99:102, 100:108] = GREEN
                self.frame[99:102, 108:110] = seam
                self.frame[99:102, 110:130] = RED
                self.assertEqual(monster_health_bar_centers(self.frame), ((121, 100),))
                self.assertEqual(monster_health_bar_for_box(self.frame, (99, 123, 45, 52)), (121, 100))

    def test_very_small_green_segment_can_join_remaining_red(self):
        self.rim()
        self.frame[99:102, 100:102] = GREEN
        self.frame[99:102, 103:130] = RED
        self.assertEqual(monster_health_bar_centers(self.frame), ((121, 100),))

    def test_entirely_red_fill_retains_the_same_center(self):
        self.rim()
        self.frame[99:102, 100:127] = RED
        self.assertEqual(monster_health_bar_centers(self.frame), ((121, 100),))

    def test_neutral_side_rims_keep_touching_bars_distinct(self):
        self.rim(finish=202)
        self.frame[99:102, 100:148] = GREEN
        self.frame[99:102, 148:150] = 102
        self.frame[99:102, 150:175] = RED
        self.assertEqual(monster_health_bar_centers(self.frame), ((121, 100), (171, 100)))

    def test_even_close_x_different_y_rims_remain_distinct(self):
        self.rim(x=124, y=98)
        self.frame[98:101, 124:140] = RED
        self.rim(x=139, y=106)
        self.frame[106:109, 139:165] = GREEN
        self.assertEqual(monster_health_bar_centers(self.frame), ((145, 99), (160, 107)))
