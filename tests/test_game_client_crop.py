
import unittest

import cv2
import numpy as np

from vision_module.game_client_crop import locate_game_client


def gameplay_image():
    image = np.full((768, 1366, 3), 78, dtype=np.uint8)
    image[18:64, 6:185] = (196, 146, 94)
    for x in (879, 951):
        cv2.rectangle(image, (x, 737), (x + 30, 757), (18, 133, 242), -1)
    return image


class GameClientCropTests(unittest.TestCase):
    def assert_matches_rectangle(self, observed, expected):
        self.assertIsNotNone(observed)
        x, y, w, h = observed
        expected_x, expected_y, expected_w, expected_h = expected
        for edge, expected_edge in zip((x, y, x+w, y+h),
                                       (expected_x, expected_y, expected_x+expected_w, expected_y+expected_h)):
            self.assertLessEqual(abs(edge-expected_edge), 1)

    def test_locates_translated_client_with_unrelated_desktop_chrome(self):
        game = gameplay_image()
        frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        x, y, w, h = 83, 73, 1366, 768
        frame[y-24:, :] = 30
        frame[y-24:y-21, :] = 220
        frame[y:y+h, x:x+w] = game
        self.assert_matches_rectangle(locate_game_client(frame), (x, y, w, h))

    def test_rescaled_translated_and_fullscreen_clients(self):
        for scale in (.75, 1.25):
            with self.subTest(scale=scale):
                w, h = round(1366*scale), round(768*scale)
                game = cv2.resize(gameplay_image(), (w, h))
                frame = np.full((1080, 1920, 3), 27, dtype=np.uint8)
                x, y = 102, 87
                frame[y:y+h, x:x+w] = game
                self.assert_matches_rectangle(locate_game_client(frame), (x, y, w, h))
        fullscreen = cv2.resize(gameplay_image(), (1920, 1080))
        self.assertEqual(locate_game_client(fullscreen), (0, 0, 1920, 1080))

    def test_requires_minimap_and_independently_locatable_window(self):
        game = gameplay_image()
        game[18:64, 6:185] = 78
        frame = np.full((1080, 1920, 3), 28, dtype=np.uint8)
        frame[73:841, 83:1449] = game
        self.assertIsNone(locate_game_client(frame))

        frame = np.full((1080, 1920, 3), 78, dtype=np.uint8)
        frame[91:137, 89:268] = (196, 146, 94)
        for x in (962, 1034):
            cv2.rectangle(frame, (x, 810), (x+30, 830), (18, 133, 242), -1)
        self.assertIsNone(locate_game_client(frame))
        self.assertIsNone(locate_game_client(np.zeros((1080, 1920, 3), dtype=np.uint8)))

    def test_does_not_choose_between_two_visible_game_clients(self):
        game = gameplay_image()
        frame = np.full((1080, 3000, 3), 28, dtype=np.uint8)
        frame[73:841, 24:1390] = game
        frame[109:877, 1500:2866] = game
        self.assertIsNone(locate_game_client(frame))
