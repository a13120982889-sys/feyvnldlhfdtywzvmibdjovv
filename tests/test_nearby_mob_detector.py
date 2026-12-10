from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vision_module.nearby_mob_detector import (
    NearbyMobDetector, _match_tomb_motion_sprite, filter_avatar_copies, match_recent_player,
    recheck_recent_player, regional_visual_family,
)


class DelayedExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, callback, *args):
        future = Future()
        future.set_running_or_notify_cancel()
        self.jobs.append((future, callback, args))
        return future

    def finish(self):
        future, callback, args = self.jobs.pop(0)
        future.set_result(callback(*args))

    def shutdown(self, **kwargs):
        pass


class NearbyMobDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = NearbyMobDetector(Path("test.onnx"), lambda _: None)
        self.addCleanup(self.detector.close)
        self.executor = DelayedExecutor()
        self.detector._executor = self.executor
        self.map = ("010004040",)
        self.player = (100, 40, 33, 56)
        self.mob = (0.73, 115, 60, 23, 35)
        self.frame = np.zeros((180, 300, 3), np.uint8)
        self.frame[60:95, 115:138] = np.random.default_rng(6354).integers(20, 240, (35, 23, 3), dtype=np.uint8)
        self.detector._detect = lambda frame, player, primary, player_candidates: self.mob

    def update(self, at, frame=None, primary=(), map_context=None, player_candidates=()):
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=at):
            return self.detector.update(self.frame if frame is None else frame,
                                        self.map if map_context is None else map_context,
                                        self.player, primary, player_candidates)

    def test_current_pixels_confirm_a_delayed_detection(self):
        self.assertIsNone(self.update(10))
        self.executor.finish()
        shifted = np.roll(self.frame, 4, axis=1)
        self.assertEqual(self.update(10.03, frame=shifted), (0.73, 119, 60, 23, 35))
        self.assertIsNone(self.update(10.04, frame=np.zeros_like(self.frame)))
        self.assertIsNone(self.update(10.05))

    def test_expired_result_does_not_match_even_identical_pixels(self):
        self.update(10)
        self.executor.finish()
        self.assertIsNone(self.update(10.15))

    def test_primary_detection_invalidates_pending_sample(self):
        self.update(10)
        self.assertIsNone(self.update(10.02, primary=(self.mob,)))
        self.executor.finish()
        self.assertIsNone(self.update(10.03))

    def test_visible_neighbor_does_not_block_missing_overlapping_mob(self):
        neighbor = (0.85, 63, 55, 28, 39)
        self.assertIsNone(self.update(10, primary=(neighbor,)))
        self.executor.finish()
        self.assertEqual(self.update(10.03, primary=(neighbor,)), self.mob)

    def test_one_pixel_touch_does_not_stop_recovery(self):
        touch = (0.88, 74, 54, 27, 41)
        self.assertFalse(self.detector._overlap_visible(self.player, (touch,)))

    def test_recent_player_needs_current_appearance(self):
        x, y, w, h = self.player
        before = self.frame.copy()
        before[y:y + h, x:x + w] = np.random.default_rng(84).integers(0, 240, (h, w, 3), dtype=np.uint8)
        self.assertEqual(match_recent_player(np.roll(before, 5, axis=1), before, self.player), (x + 5, y, w, h))
        self.assertIsNone(match_recent_player(np.zeros_like(before), before, self.player))
        other = (x - 39, y, w, h)
        self.assertEqual(recheck_recent_player(before, before, self.player, other, .033), (self.player, True))
        self.assertEqual(recheck_recent_player(before, before, self.player, other, .1), (None, False))

    def test_slow_frames_recover_only_a_unique_current_player(self):
        before = np.zeros_like(self.frame)
        x, y, w, h = self.player
        left, top = x + w // 4, y + h // 12
        right, bottom = x + 3 * w // 4, y + 7 * h // 12
        appearance = np.random.default_rng(94084).integers(20, 250, (bottom - top, right - left, 3), dtype=np.uint8)
        before[top:bottom, left:right] = appearance
        after = np.roll(before, 16, axis=1)

        self.assertEqual(recheck_recent_player(after, before, self.player, None, .15),
                         ((x + 16, y, w, h), False))
        self.assertEqual(recheck_recent_player(after, before, self.player, None, .201), (None, False))
        self.assertEqual(recheck_recent_player(np.zeros_like(after), before, self.player, None, .15),
                         (None, False))

        after[top:bottom, left - 16:right - 16] = appearance
        self.assertEqual(recheck_recent_player(after, before, self.player, None, .15), (None, False))

    def test_one_class_detection_cannot_replace_another_player(self):
        self.update(10)
        self.executor.finish()
        self.assertIsNone(self.update(10.03, player_candidates=(self.mob[1:5], self.player)))
        self.update(10.07)
        self.executor.finish()
        self.assertEqual(self.update(10.11, player_candidates=(self.player,)), self.mob)

    def test_single_mob_box_around_two_players_is_rejected(self):
        own = (100, 40, 42, 64)
        other = (58, 40, 42, 64)
        merged = (0.41, 58, 44, 84, 56)
        self.assertTrue(self.detector._other_player(merged, own, (own, other)))
        self.assertFalse(self.detector._other_player(merged, own, (own,)))

    def test_body_overlap_alone_does_not_reject_a_monster(self):
        own = (100, 40, 42, 64)
        body_overlap = (0.42, 103, 52, 36, 52)
        exact_actor = (0.79, 100, 40, 42, 64)
        self.assertFalse(self.detector._other_player(body_overlap, own, (own, (300, 40, 45, 65))))
        self.assertTrue(self.detector._other_player(exact_actor, own, (own,)))

    def test_tomb_soldier_requires_two_current_views_and_rejects_another_player(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        owner = (720, 509, 53, 63)
        other_player = (852, 501, 49, 72)
        model = SimpleNamespace(monster_ids=(28, 29), names={28: "Skeleton Soldier", 29: "Mummydog"})
        tight = [(28, .39, 295, 204, 360, 276), (28, .85, 452, 199, 501, 271),
                 (28, .82, 220, 200, 275, 277)]
        wide = [(28, .62, 297, 205, 362, 277), (28, .85, 452, 199, 501, 271),
                (29, .82, 220, 200, 275, 277)]
        self.detector.skeleton_model_path = "skeleton.onnx"
        with patch.object(self.detector, "_tomb_soldier_model", return_value=(model, ())), \
             patch.object(self.detector, "_regional_crop", side_effect=[(400, 302, 429, tight), (400, 302, 515, wide)]):
            found = self.detector.recover_tomb_soldiers(frame, owner, (), (other_player,))
        self.assertEqual(found, ((.39, 695, 506, 65, 72),))

    def test_tomb_soldier_replaces_only_a_weak_contained_duplicate(self):
        recovered = (.73, 758, 501, 77, 76)
        duplicate = (.15, 795, 530, 37, 49)
        strong = (.62, 765, 506, 31, 45)
        adjacent = (.26, 833, 521, 49, 55)
        self.assertEqual(self.detector.merge_tomb_soldiers((duplicate, strong, adjacent), (recovered,)),
                         (strong, adjacent, recovered))

    def test_wide_actor_box_uses_nearby_enemy_evidence(self):
        own = (100, 40, 60, 67)
        partial = (.45, 107, 43, 55, 58)
        nearby = (.83, 44, 42, 47, 62)
        outside = (.83, 301, 42, 47, 62)
        self.assertTrue(self.detector._other_player(partial, own, (own,)))
        self.assertTrue(self.detector._other_player(partial, own, (own,), (outside,)))
        self.assertFalse(self.detector._other_player(partial, own, (own,), (nearby,)))

    def test_same_costume_pixels_are_filtered_at_a_distinct_box(self):
        x, y, w, h = self.player
        look = np.random.default_rng(40).integers(10, 240, (h, w, 3), dtype=np.uint8)
        prior = self.frame.copy()
        prior[y:y + h, x:x + w] = look
        current = prior.copy()
        current[y:y + h, x + 55:x + 55 + w] = look
        copied = (.8, x + 55, y, w, h)
        accepted, rejected = filter_avatar_copies(current, self.player, prior, self.player, [copied, self.mob])
        self.assertEqual(accepted, [self.mob])
        self.assertEqual(rejected, (copied[1:5],))

    def test_only_supported_locked_map_and_current_player_can_recover(self):
        self.assertIsNone(self.update(10, map_context=(None,)))
        self.assertIsNone(self.update(10, map_context=("010004050",)))
        self.assertEqual(self.executor.jobs, [])
        self.update(10)
        self.executor.finish()
        self.detector.update(self.frame, self.map, None, ())
        self.assertIsNone(self.update(10.03, map_context=("010004010",)))

    def test_regional_model_needs_agreement_on_a_monster_from_that_map(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        player = (620, 430, 46, 64)
        mob = (.66, 650, 444, 38, 50)
        other = (.39, 651, 444, 38, 50)
        self.detector._regional_detector = SimpleNamespace()
        self.detector._regional_labels = {0: "skeledog", 1: "skeleton soldier", 2: "glowshroom"}
        with patch.object(self.detector, "_regional_view", side_effect=[[(0, mob)], [(0, other)]]) as views:
            accepted = self.detector._detect_regional(frame, "010004135", player)
            self.assertEqual(accepted, mob)
            self.assertEqual([call.args[4] for call in views.call_args_list], [640, 896])
            self.assertEqual(views.call_args.args[5], {0, 1})

        with patch.object(self.detector, "_regional_view", side_effect=[[(0, mob)], [(1, other)]]):
            self.assertIsNone(self.detector._detect_regional(frame, "010004135", player))

    def test_regional_sample_waits_for_its_current_map_and_floor(self):
        tomb = ("010004135",)
        forgotten = ("010006071",)
        self.detector.regional_model_path = Path("regional.onnx")
        self.detector._detect_regional = lambda frame, map_id, player, primary, actors: self.mob
        neighbor = (.88, 96, 54, 25, 30)
        self.assertIsNone(self.update(10, map_context=tomb, primary=(neighbor,)))
        self.executor.finish()
        self.assertEqual(self.update(10.03, map_context=tomb, primary=(neighbor,)), self.mob)
        self.assertIsNone(self.update(10.04, map_context=forgotten))
        self.executor.finish()
        self.player = (self.player[0], self.player[1] + 35, *self.player[2:])
        self.assertIsNone(self.update(10.06, map_context=forgotten))

    def test_tomb_hop_needs_fresh_ground_to_air_continuity(self):
        player = (620, 430, 46, 64)
        lower = (.95, 670, 452, 76, 42)
        near_ground = (.92, 673, 428, 76, 42)
        hop = (.90, 675, 408, 76, 42)
        upper_ledge = (.90, 675, 389, 76, 42)
        self.detector._remember_tomb_motion(player, (lower,), (), (), 10., 132)
        self.assertIsNone(self.detector._tomb_hop_origin(player, upper_ledge, self.detector._tomb_marks))
        self.detector._remember_tomb_motion(player, (near_ground,), (), (), 10.04, 132)
        self.assertEqual(self.detector._tomb_hop_origin(player, hop, self.detector._tomb_marks), 10.04)
        self.assertFalse(self.detector._regional_eligible(hop, player, (), ()))
        self.detector._remember_tomb_motion(player, (), (), (), 10.24, 132)
        self.assertIsNone(self.detector._tomb_hop_origin(player, hop, self.detector._tomb_marks))

    def test_tomb_motion_pixel_proof_rejects_native_death_pose(self):
        asset = Path(__file__).resolve().parents[1] / "vision_module/vision_assets/cw_tomb_motion.npz"
        with np.load(asset, allow_pickle=False) as data:
            figures = [data["skeledog_jump"], data["skeledog_die_0"]]
        for index, sprite in enumerate(figures):
            height, width = sprite.shape[:2]
            frame = np.full((220, 300, 3), 40, np.uint8)
            alpha = sprite[:, :, 3:4].astype(np.uint16)
            frame[80:80 + height, 110:110 + width] = (sprite[:, :, :3] * alpha + 40 * (255 - alpha)) // 255
            proof = _match_tomb_motion_sprite(frame, "skeledog", (.88, 110, 80, width, height))
            if index == 0:
                self.assertEqual(proof, (.88, 110, 80, width, height))
            else:
                self.assertIsNone(proof)

    def test_skeledog_uses_wider_overlap_views_in_tombs(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        player = (620, 430, 46, 64)
        mob = (.38, 650, 449, 46, 44)
        other = (.24, 652, 447, 45, 45)
        self.detector._regional_detector = SimpleNamespace()
        self.detector._regional_labels = {0: "skeledog", 1: "skeleton soldier"}
        self.detector._skeledog_label = 0

        with patch.object(self.detector, "_regional_view", side_effect=[[], [(0, mob)], [(0, other)]]) as views:
            self.assertEqual(self.detector._detect_regional(frame, "010004135", player), mob)
            self.assertEqual([call.args[4] for call in views.call_args_list], [640, 896, 768])
            self.assertEqual(views.call_args_list[0].args[5], {1})
        shifted = (.24, 667, 460, 45, 45)
        with patch.object(self.detector, "_regional_view", side_effect=[[], [(0, mob)], [(0, shifted)]]):
            self.assertIsNone(self.detector._detect_regional(frame, "010004135", player))

    def test_identical_wz_variants_agree_across_views_only_in_the_map_roster(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        self.detector._regional_detector = SimpleNamespace()
        names = {1: "Jr. Boogie 1", 2: "Jr. Boogie 2", 3: "Fairy 2", 4: "Fairy 4"}
        self.detector._regional_labels = {key: regional_visual_family(name) for key, name in names.items()}
        nearby = (.58, 116, 59, 23, 35)
        for map_id, labels in (("010006130", (1, 2)), ("010006150", (3, 4))):
            with self.subTest(map_id=map_id):
                detections = [[(labels[0], self.mob)], [(labels[1], nearby)]]
                with patch.object(self.detector, "_regional_view", side_effect=detections) as probe:
                    self.assertEqual(self.detector._detect_regional_once(frame, map_id, self.player, (), ()), self.mob)
                    self.assertEqual(probe.call_args.args[5], set(labels))
        with patch.object(self.detector, "_regional_view") as probe:
            self.assertIsNone(self.detector._detect_regional_once(frame, "010006010", self.player, (), ()))
            probe.assert_not_called()

    def test_close_up_requires_two_views_and_a_nearby_roster_target(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        self.detector._regional_detector = SimpleNamespace()
        self.detector._regional_labels = {1: "fairy", 2: "lupin"}
        other = (.62, 116, 59, 23, 35)
        with patch.object(self.detector, "_regional_view", side_effect=[[], [(2, self.mob)], [(2, other)]]) as probe:
            found = self.detector._detect_regional_once(frame, "010006050", self.player, (), ())
            self.assertEqual(found, self.mob)
            self.assertEqual([call.args[4] for call in probe.call_args_list], [640, 416, 560])
        with patch.object(self.detector, "_regional_view", side_effect=[[], [(2, self.mob)], []]):
            self.assertIsNone(self.detector._detect_regional_once(frame, "010006050", self.player, (), ()))

    def test_skeleton_rosters_keep_their_validated_model_after_map_changes(self):
        frame = np.zeros((768, 1366, 3), np.uint8)
        general, skeletons = Path("nearby.onnx"), Path("skeletons.onnx")
        self.detector.regional_model_path = general
        self.detector.skeleton_model_path = skeletons
        candidate = SimpleNamespace(backend="onnx", provider_used="CPUExecutionProvider",
                                    monster_ids=(), _ensure_loaded=lambda: True)
        with patch.object(self.detector, "_load_detector", return_value=candidate) as load:
            for map_id in ("010006050", "010004134", "010004140", "010006121"):
                self.detector._detect_regional_once(frame, map_id, self.player, (), ())
        self.assertEqual([call.args[0] for call in load.call_args_list], [general, skeletons, general])

    def test_warm_regional_gpu_probes_each_received_frame(self):
        tomb = ("010004135",)
        self.detector.regional_model_path = Path("regional.onnx")
        self.detector._regional_gpu_device = 0
        self.detector._regional_detector = SimpleNamespace()
        found_again = (.73, 119, 60, 23, 35)
        with patch.object(self.detector, "_detect_regional_once", side_effect=[self.mob, found_again, None]) as probe:
            self.assertEqual(self.update(10, map_context=tomb), self.mob)
            self.assertEqual(self.executor.jobs, [])
            shifted = np.roll(self.frame, 4, axis=1)
            self.assertEqual(self.update(10.03, frame=shifted, map_context=tomb), found_again)
            self.assertEqual(probe.call_count, 2)
            self.assertIsNone(self.update(10.07, frame=shifted, map_context=tomb))
            self.assertEqual(probe.call_count, 3)

    def test_regional_gpu_error_switches_to_cpu_worker(self):
        tomb = ("010004135",)
        self.detector.regional_model_path = Path("regional.onnx")
        self.detector._regional_gpu_device = 0
        self.detector._regional_detector = SimpleNamespace()
        with patch.object(self.detector, "_detect_regional_once", side_effect=[RuntimeError("provider"), self.mob]):
            self.assertIsNone(self.update(10, map_context=tomb))
            self.assertIsNone(self.detector._regional_gpu_device)
            self.assertEqual(len(self.executor.jobs), 1)
            self.executor.finish()
            self.assertEqual(self.update(10.03, map_context=tomb), self.mob)


if __name__ == "__main__":
    unittest.main()
