import unittest

from vision_module.vision_panel import VisionPanel


class RegionalPlatformFilterTests(unittest.TestCase):
    def test_same_floor_tall_monster_and_slope_pass_but_overlapping_ledge_does_not(self):
        player = (600, 450, 44, 64)
        tall_on_floor = (.81, 650, 387, 56, 127)
        slope_below = (.77, 748, 467, 39, 68)
        ledge_above = (.85, 670, 403, 34, 51)
        ledge_below = (.89, 680, 425, 58, 149)

        result = VisionPanel._filter_regional_level(
            player, [tall_on_floor, ledge_above, ledge_below, slope_below], 768)

        self.assertEqual(result, [tall_on_floor, slope_below])

    def test_900p_crop_matches_same_world_scale(self):
        player = (600, 450, 44, 64)
        same = (.8, 700, 443, 30, 77)
        upper = (.8, 700, 390, 30, 64)
        scale = 900 / 768
        convert = lambda box: (box[0], *(round(value * scale) for value in box[1:]))

        scaled_player = tuple(round(value * scale) for value in player)
        result = VisionPanel._filter_regional_level(scaled_player, [convert(same), convert(upper)], 900)

        self.assertEqual(result, [convert(same)])

    def test_low_confidence_ledge_box_cannot_extend_onto_player_floor(self):
        player = (620, 439, 42, 61)
        overestimated_ledge = (.334, 659, 364, 157, 101)
        same_floor = (.334, 659, 410, 115, 90)
        confident_upper_slope = (.61, 659, 396, 157, 69)
        result = VisionPanel._filter_regional_level(
            player, [overestimated_ledge, same_floor, confident_upper_slope], 768)
        self.assertEqual(result, [same_floor, confident_upper_slope])
