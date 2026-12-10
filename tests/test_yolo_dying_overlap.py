from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from vision_module.yolo_detector import YoloDetector
from vision_module.vision_panel import PlayerState


class YoloDyingOverlapTests(TestCase):
    def setUp(self):
        self.detector = YoloDetector.__new__(YoloDetector)
        self.detector.cfg = {"yolo_conf": .25}
        self.detector.self_ids = [0]
        self.detector.monster_ids = [3]
        self.detector.minimap_id = None
        self.detector.names = {0: "character", 1: "environment", 2: "item", 3: "mob",
                               4: "npc", 5: "ui", 6: "pet", 7: "dying"}
        self.detector._in_name = "images"
        self.detector._in_w = 640
        self.detector._runtime_scaleup = False
        self.detector._session = Mock()
        self.frame = np.zeros((640, 640, 3), np.uint8)

    def predict(self, rows, **kwargs):
        raw = np.zeros((24, 4 + len(self.detector.names)), np.float32)
        for index, (center, label, confidence) in enumerate(rows):
            raw[index, :4] = center
            raw[index, 4 + label] = confidence
        self.detector._session.run.return_value = [raw.T[None]]
        return self.detector._onnx_forward(self.frame, **kwargs)

    def test_dying_overlap_removes_weak_box_only_in_opt_in(self):
        rows = [((100, 100, 48, 53), 3, .26), ((100, 100, 49, 52), 7, .46),
                ((135, 100, 48, 53), 3, .32), ((300, 100, 46, 51), 3, .65),
                ((300, 100, 46, 52), 7, .83), ((200, 100, 33, 52), 0, .91)]
        ordinary = self.predict(rows)
        opted_in = self.predict(rows, reject_dying_overlap=True)
        self.assertEqual(len(ordinary), 4)
        self.assertEqual([box[0] for box in opted_in], [0, 3, 3])
        self.assertEqual([round((box[2] + box[4]) / 2) for box in opted_in], [200, 300, 135])

    def test_similar_score_and_non_dying_class_do_not_veto(self):
        rows = [((100, 100, 48, 53), 3, .30), ((100, 100, 49, 52), 7, .41),
                ((200, 100, 48, 53), 3, .27), ((200, 100, 49, 52), 4, .87)]
        self.assertEqual(self.predict(rows, reject_dying_overlap=True), self.predict(rows))

    def test_minimap_box_stays_separate_from_character_and_monster_outputs(self):
        self.detector.names[8] = "minimap"
        self.detector.cw_model_path = Path("current.onnx")
        self.detector._resolve_class_ids()
        rows = [((85, 90, 156, 116), 8, .81), ((270, 235, 156, 116), 8, .99),
                ((68, 82, 118, 105), 8, .59), ((200, 200, 34, 48), 0, .86),
                ((298, 200, 44, 48), 3, .54), ((339, 200, 35, 45), 6, .94)]
        output = self.predict(rows)
        self.assertEqual([box[0] for box in output], [0, 3, 8])
        state, mobs = self.detector._assemble(PlayerState(), output, all_levels=True)
        self.assertIsNone(state.bbox)
        self.assertEqual(self.detector.player_candidates, ((183, 176, 34, 48),))
        self.assertEqual(self.detector.minimap_box, (7, 32, 156, 116))
        self.assertEqual(len(mobs), 1)

    def test_nearby_weak_track_cannot_reintroduce_rejected_dying_box(self):
        rows = [((100, 100, 48, 53), 3, .17), ((100, 100, 49, 52), 7, .46),
                ((137, 100, 49, 52), 3, .18)]
        result = self.predict(rows, reject_dying_overlap=True, weak_zone=(78, 75, 62, 48))
        self.assertEqual(len(result), 1)
        self.assertEqual(round((result[0][2] + result[0][4]) / 2), 137)

    def test_equivalent_monsters_combine_scores_for_the_same_box_only(self):
        self.detector.cfg["yolo_conf"] = .50
        self.detector.monster_ids = [1, 2, 3]
        raw = np.zeros((24, 12), np.float32)
        raw[:3, :4] = ((100, 100, 40, 50), (170, 160, 34, 50), (300, 300, 55, 60))
        raw[0, 5:7] = (.32, .28)
        raw[1, 6:8] = (.31, .30)
        raw[2, 7] = .72
        self.detector._session.run.return_value = [raw.T[None]]
        ordinary = self.detector._onnx_forward(self.frame)
        grouped = self.detector._onnx_forward(self.frame, equivalent_classes=((1, 2),))
        self.assertEqual([box[0] for box in ordinary], [3])
        self.assertEqual([box[0] for box in grouped], [3, 1])
        self.assertAlmostEqual(grouped[1][1], .60, places=5)
        self.assertEqual(ordinary, self.detector._onnx_forward(self.frame))
