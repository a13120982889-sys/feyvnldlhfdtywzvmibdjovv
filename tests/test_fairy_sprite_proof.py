import unittest
from unittest.mock import patch

import numpy as np

from vision_module.fairy_sprite_proof import FairyOwnerCalibration, _sprites, fairy_sprite_matches
from vision_module.nearby_mob_detector import NearbyMobDetector


class FairySpriteProofTests(unittest.TestCase):
    def test_current_nameplate_and_two_prior_clean_boxes_are_required(self):
        reference = FairyOwnerCalibration()
        map_context = ("010006121",)
        tagged_body = (641, 492, 45, 64)
        merged = (623, 493, 70, 69)
        self.assertIsNone(reference.observe(map_context, merged, tagged_body))
        self.assertIsNone(reference.observe(map_context, (637, 491, 54, 65), tagged_body))
        self.assertIsNone(reference.observe(map_context, (643, 491, 49, 64), tagged_body))
        self.assertEqual(reference.observe(map_context, merged, tagged_body), (636, 497, 54, 65))
        self.assertIsNone(reference.observe(map_context, merged, None))
        self.assertIsNone(reference.observe(("010006150",), merged, tagged_body))

    def test_matches_visible_sprite_pixels_but_not_background_or_a_fully_covered_sprite(self):
        background = np.full((150, 220, 3), 31, np.uint8)
        frame = background.copy()
        art = _sprites()[0]
        height, width = art.shape[:2]
        y, x = 42, 67
        alpha = art[:, :, 3, None].astype(np.float32) / 255.
        roi = frame[y:y + height, x:x + width]
        roi[:] = np.round(art[:, :, :3] * alpha + roi * (1. - alpha)).astype(np.uint8)
        box = (.91, x, y, width, height)
        partly_covered = (65, 37, 35, 66)
        frame[37:103, 65:100] = 114
        self.assertTrue(fairy_sprite_matches(frame, partly_covered, box))
        self.assertFalse(fairy_sprite_matches(background, partly_covered, box))
        self.assertFalse(fairy_sprite_matches(frame, (58, 36, 70, 73), box))

    def test_can_transiently_explain_only_the_confirmed_owners_merged_box(self):
        detector = NearbyMobDetector(None, lambda _: None)
        self.addCleanup(detector.close)
        owner = (623, 493, 70, 69)
        mask = (638, 497, 54, 65)
        frame = np.zeros((768, 1366, 3), np.uint8)
        first = (.98, 623, 498, 51, 52)
        second = (.99, 624, 498, 50, 54)
        verified = (.93, 624, 500, 52, 54)
        views = {640: [first], 896: [second]}
        with patch("vision_module.nearby_mob_detector.fairy_sprite_matches", return_value=[verified]) as proof:
            self.assertEqual(detector._prove_fairy_box(frame, owner, mask, (), (owner,), views), verified)
            proof.assert_called_once()
            self.assertIsNone(detector._prove_fairy_box(frame, owner, mask, (), (owner, verified[1:]), views))
            self.assertEqual(proof.call_count, 1)

    def test_does_not_publish_a_previous_frames_sprite_proof(self):
        detector = NearbyMobDetector(None, lambda _: None, regional_model_path="regional.onnx", regional_gpu_device=0)
        self.addCleanup(detector.close)
        frame = np.zeros((768, 1366, 3), np.uint8)
        owner = (623, 493, 70, 69)
        proof = (.93, 624, 500, 52, 54)
        context = ("010006121",)

        def probe(*_):
            if detector._fairy_views is not None:
                detector._fairy_views[640].append(proof)
                detector._fairy_views[896].append(proof)

        detector.set_fairy_owner_mask(frame, (638, 497, 54, 65))
        with patch.object(detector, "_detect_regional_once", side_effect=probe), \
             patch.object(detector, "_prove_fairy_box", return_value=proof) as fit:
            self.assertEqual(detector.update(frame, context, owner, (), (owner,)), proof)
            self.assertIsNone(detector.update(frame.copy(), context, owner, (), (owner,)))
            fit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
