from concurrent.futures import TimeoutError
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from vision_module.nearby_mob_detector import NearbyMobDetector, _GROUP_PREVIEW_WAIT
from vision_module.tomb_health_bar import monster_health_bar_centers


class PreviewFuture:
    def __init__(self, output, ready):
        self.output = output
        self.ready = ready
        self.waits = []

    def done(self):
        return self.ready

    def result(self, timeout):
        self.waits.append(timeout)
        if not self.ready:
            raise TimeoutError
        return self.output

    def cancel(self):
        return False


class PreviewExecutor:
    def __init__(self, boxes=(), ready=True, *, barless=()):
        self.boxes = boxes
        self.ready = ready
        self.futures = []
        self.barless = barless

    def submit(self, callback, scope, started, frame):
        future = PreviewFuture((scope, started, frame, self.boxes, self.barless), self.ready)
        self.futures.append(future)
        return future

    def shutdown(self, **kwargs):
        pass


def scene(extra_bar=True):
    frame = np.full((240, 480, 3), (29, 85, 132), dtype=np.uint8)
    for x in (271, 351) if extra_bar else (271,):
        frame[103:110, x - 2:x + 53] = 96
        frame[105:108, x:x + 49] = (5, 5, 5)
        frame[105:108, x:x + 19] = (48, 201, 28)
    return frame


class TombGroupPriorityTests(TestCase):
    map_id = "010004134"
    player = (180, 116, 40, 60)
    primary = (.88, 271, 126, 49, 54)
    other = (.83, 351, 126, 49, 54)
    same_bar = (.95, 258, 126, 29, 19)
    attack_box = (220, 150)

    def setUp(self):
        self.detector = NearbyMobDetector(None, self.fail, skeleton_model_path="standard", tomb_group_model_path="broad")
        self.addCleanup(self.detector.close)
        self.detector._preview_map = (self.map_id, "group")
        self.detector._preview_next_at = 10.3

    def preview(self, frame, at=10., **kwargs):
        options = dict(player=self.player, for_group=True, group_attack_box=self.attack_box)
        options.update(kwargs)
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=at):
            return self.detector.preview_skeletons(frame, self.map_id, (self.primary,), **options)

    def test_current_frame_priority_reuses_one_idle_worker_and_keeps_distinct_mobs(self):
        executor = PreviewExecutor((self.same_bar, self.other))
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene()), (self.other,))
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])
        self.assertEqual(len(executor.futures), 1)

    def test_two_guides_without_model_evidence_do_not_make_a_second_mob(self):
        executor = PreviewExecutor()
        self.detector._preview_executor = executor
        self.assertEqual(len((self.primary, *self.preview(scene()))), 1)
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])

    def test_one_guide_or_another_guide_outside_the_attack_box_keeps_regular_cadence(self):
        executor = PreviewExecutor((self.other,))
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene(extra_bar=False)), ())
        self.assertEqual(self.preview(scene(), group_attack_box=(110, 150)), ())
        self.assertEqual(executor.futures, [])

    def test_another_actor_is_not_a_vote(self):
        executor = PreviewExecutor((self.other,))
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene(), player_candidates=(self.other[1:5],)), ())

    def test_timeout_stays_nonblocking_on_poll_and_new_frame_rechecks_health_bars(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene()), ())
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])
        self.assertEqual(self.preview(scene(), at=10.02), ())
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])
        executor.futures[0].ready = True
        self.assertEqual(self.preview(scene(extra_bar=False), at=10.08), ())
        self.assertEqual(len(executor.futures), 1)

    def test_reset_discards_an_inflight_result_on_the_same_map(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene()), ())
        self.detector.reset()
        executor.futures[0].ready = True
        self.assertEqual(self.preview(scene(), at=10.08), ())
        self.assertEqual(len(executor.futures), 2)

    def test_reset_can_reuse_inflight_preview_for_world_owner(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        frame = scene()
        self.assertEqual(self.preview(frame), ())

        self.detector.reset(preserve_preview=True)
        executor.futures[0].ready = True
        self.assertEqual(self.preview(frame, at=10.08), (self.other,))
        self.assertEqual(len(executor.futures), 1)

    def test_world_reuses_barless_worker_result_without_waiting_and_rematches_current_pixels(self):
        executor = PreviewExecutor(ready=False, barless=(self.other,))
        self.detector._preview_executor = executor
        original = scene(extra_bar=False)
        _, x, y, width, height = self.other
        texture = np.random.default_rng(22).integers(0, 255, (height, width, 3), dtype=np.uint8)
        original[y:y + height, x:x + width] = texture
        current = scene(extra_bar=False)
        current[y:y + height, x + 2:x + width + 2] = texture
        proof = dict(world_confirmed=(self.other,), world_dying=())

        self.assertEqual(self.preview(original, **proof), ())
        self.assertEqual(self.detector.group_preview_status, "inference_queued")
        self.assertEqual(executor.futures[0].waits, [])

        self.detector.reset(preserve_preview=True)
        executor.futures[0].ready = True
        self.assertEqual(self.preview(current, at=10.12, **proof), ((self.other[0], x + 2, y, width, height),))
        self.assertEqual(len(executor.futures), 1)

    def test_world_does_not_reuse_barless_cached_target_without_current_proof(self):
        frame = scene(extra_bar=False)
        self.detector._preview_sample = (self.detector._preview_map, 10., frame, (), (self.other,))
        with patch.object(self.detector, "_other_player", return_value=False):
            self.assertEqual(self.preview(frame), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.other,), world_dying=None), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.other,), world_dying=(self.other,)), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.primary,), world_dying=()), ())
            self.assertEqual(self.preview(frame, at=10.26, world_confirmed=(self.other,), world_dying=()), ())
        self.assertEqual(self.preview(
            frame, world_confirmed=(self.other,), world_dying=(), player_candidates=(self.other[1:5],)), ())

    def test_health_guides_roi_returns_frame_coordinates(self):
        self.assertEqual(monster_health_bar_centers(scene(), (340, 70, 420, 130)), ((372, 106),))
        self.assertEqual(monster_health_bar_centers(scene(), (430, 70, 460, 130)), ())


    def test_no_primary_can_verify_two_guided_targets_without_creating_votes_from_bars(self):
        executor = PreviewExecutor((self.primary,self.other))
        self.detector._preview_executor = executor
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=10.):
            self.assertEqual(self.detector.preview_skeletons(
                scene(), self.map_id, player=self.player, for_group=True,
                group_attack_box=self.attack_box), (self.primary,self.other))
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])
        self.assertFalse(self.detector.group_review_pending)

    def test_ready_primary_pair_does_not_use_the_worker(self):
        executor = PreviewExecutor()
        self.detector._preview_executor = executor
        self.detector._preview_next_at = 0
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=10.):
            self.assertEqual(self.detector.preview_skeletons(
                scene(), self.map_id, (self.primary,self.other), player=self.player,
                for_group=True, group_attack_box=self.attack_box), ())
        self.assertFalse(self.detector.group_review_pending)
        self.assertEqual(executor.futures, [])

    def test_running_older_job_sets_demand_without_enqueuing_another_job(self):
        executor = PreviewExecutor(ready=False)
        self.detector._preview_executor = executor
        self.detector._preview_next_at = 0
        self.assertEqual(self.preview(scene(extra_bar=False)), ())
        self.assertFalse(self.detector.group_review_pending)
        self.assertEqual(self.preview(scene(), at=10.03), ())
        self.assertTrue(self.detector.group_review_pending)
        self.assertEqual(len(executor.futures), 1)
        self.assertEqual(executor.futures[0].waits, [])
        executor.futures[0].ready = executor.ready = True
        executor.boxes = (self.other,)
        self.assertEqual(self.preview(scene(), at=10.12), (self.other,))
        self.assertFalse(self.detector.group_review_pending)
        self.assertEqual(len(executor.futures), 2)

    def test_result_timeout_publishes_pending_only_while_current_frame_has_two_guides(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene()), ())
        self.assertTrue(self.detector.group_review_pending)
        self.assertEqual(self.preview(scene(extra_bar=False), at=10.03), ())
        self.assertFalse(self.detector.group_review_pending)
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])

    def test_primary_health_bar_need_not_match_one_of_two_guides(self):
        executor = PreviewExecutor((self.other,))
        self.detector._preview_executor = executor
        with patch("vision_module.nearby_mob_detector.time.monotonic", return_value=10.):
            self.assertEqual(self.detector.preview_skeletons(
                scene(), self.map_id, ((.90,205,130,50,53),), player=self.player,
                for_group=True, group_attack_box=self.attack_box), (self.other,))
        self.assertEqual(executor.futures[0].waits, [_GROUP_PREVIEW_WAIT])
