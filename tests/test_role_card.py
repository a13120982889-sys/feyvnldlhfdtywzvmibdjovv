from unittest import TestCase

import numpy as np

from vision_module.role_card import is_character_portrait_card


class CharacterCardTest(TestCase):
    def test_requires_gray_name_rail_and_framed_emblem_together(self):
        frame = np.full((768, 1366, 3), (125, 107, 76), dtype=np.uint8)
        box = (563, 357, 60, 68)
        x, y, width, height = box
        foot = y + height
        frame[foot - 2:foot + 26, x - 20:x + width + 20] = 187
        frame[foot + 5:foot + 17, x - 20:x + width + 20] = 113
        frame[y - 11:y + 10, x + 44:x + 67] = (50, 106, 168)
        frame[y - 8:y + 5, x + 48:x + 64] = (28, 154, 47)
        self.assertTrue(is_character_portrait_card(frame, box))

        without_rail = frame.copy()
        without_rail[foot - 2:foot + 26] = (125, 107, 76)
        self.assertFalse(is_character_portrait_card(without_rail, box))

        without_emblem = frame.copy()
        without_emblem[y - 17:y + 15] = (125, 107, 76)
        self.assertFalse(is_character_portrait_card(without_emblem, box))
        self.assertFalse(is_character_portrait_card(frame, (x, 745, width, height)))
