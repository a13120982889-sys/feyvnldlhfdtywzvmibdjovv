from concurrent.futures import TimeoutError
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from vision_module.nearby_mob_detector import (
    NearbyMobDetector,
    _GROUP_PREVIEW_WAIT,
)
from vision_module.tomb_health_bar import monster_health_bar_centers


class PreviewFuture:
    def __init__(self, output, ready, ready_after):
        self.output = output
        self.ready = ready
        self.ready_after = ready_after
        self.waits = []

    def done(self):
        return self.ready

    def result(self, timeout):
        self.waits.append(timeout)
        if self.ready_after is not None and timeout >= self.ready_after:
            self.ready = True
        if not self.ready:
            raise TimeoutError
        return self.output

    def cancel(self):
        return False


class PreviewExecutor:
    def __init__(self, boxes=(), ready=True, *, barless=(), ready_after=None):
        self.boxes = boxes
        self.ready = ready
        self.ready_after = ready_after
        self.futures = []
        self.jobs = []
        self.barless = barless

    def submit(self, callback, scope, started, frame):
        self.jobs.append((callback, (scope, started, frame)))
        future = PreviewFuture((scope, started, frame, self.boxes, self.barless),
                               self.ready, self.ready_after)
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

    def test_world_rematches_current_pixels_after_async_result_is_ready(self):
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
        self.assertEqual(executor.futures[0].waits, [0.])
        self.assertEqual(len(executor.futures), 1)

    def test_world_returns_new_barless_candidate_when_worker_finishes_in_the_same_frame(self):
        executor = PreviewExecutor(barless=(self.other,))
        self.detector._preview_executor = executor
        proof = dict(world_confirmed=(self.other,), world_dying=())

        self.assertEqual(self.preview(scene(extra_bar=False), **proof), (self.other,))
        self.assertEqual(self.detector.group_preview_status, "current_candidate")
        self.assertEqual(executor.futures[0].waits, [0.])
        self.assertIsNone(self.detector._preview_pending)

    def test_world_never_waits_and_uses_current_death_proof(self):
        executor = PreviewExecutor(ready=False, barless=(self.other,))
        self.detector._preview_executor = executor
        frame = scene(extra_bar=False)
        proof = dict(world_confirmed=(self.other,), world_dying=())
        self.assertEqual(self.preview(frame, **proof), ())
        future = executor.futures[0]

        future.ready_after = .004
        self.assertEqual(self.preview(frame, at=10.03, **proof), ())
        self.assertEqual(self.detector.group_preview_status, "inference_pending")
        self.assertEqual(future.waits, [])
        future.ready = True
        self.assertEqual(self.preview(frame, at=10.04, world_confirmed=(self.other,), world_dying=(self.other,)), ())
        self.assertEqual(self.preview(frame, at=10.05, world_frame=True, world_confirmed=(self.other,)), ())
        self.assertEqual(self.preview(frame, at=10.08, **proof), (self.other,))
        self.assertEqual(future.waits, [0.])
        self.assertEqual(len(executor.futures), 1)

    def test_world_without_confirmed_reference_does_not_wait_for_priority_review(self):
        executor = PreviewExecutor(ready=False)
        self.detector._preview_executor = executor
        self.assertEqual(self.preview(scene(), world_frame=True, world_dying=()), ())
        self.assertEqual(self.detector.group_preview_status, "inference_queued")
        self.assertEqual(executor.futures[0].waits, [])

    def test_world_empty_refresh_keeps_current_pixel_match_until_original_frame_expires(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        original = scene()
        _, x, y, w, h = self.other
        texture = np.random.default_rng(14).integers(0, 255, (h, w, 3), dtype=np.uint8)
        original[y:y + h, x:x + w] = texture
        current = scene(extra_bar=False)
        current[y:y + h, x + 2:x + w + 2] = texture
        proof = dict(world_confirmed=(self.other,), world_dying=())

        self.assertEqual(self.preview(original), ())
        executor.futures[0].ready = True
        self.assertEqual(self.preview(current, at=10.12, **proof), ((self.other[0], x + 2, y, w, h),))
        executor.boxes = ()
        self.assertEqual(self.preview(scene(extra_bar=False), at=10.16, **proof), ())
        executor.futures[1].ready = True

        self.assertEqual(self.preview(current, at=10.20, **proof), ((self.other[0], x + 2, y, w, h),))
        self.assertEqual(self.detector._preview_sample[1], 10.)
        self.assertEqual(self.preview(current, at=10.21, player=(202, 116, 40, 60), **proof), ())
        self.assertEqual(self.preview(current, at=10.26, **proof), ())

    def test_world_preview_reports_queue_worker_and_collection_latency(self):
        messages = []
        self.detector.log = messages.append
        executor = PreviewExecutor(ready=False)
        self.detector._preview_executor = executor
        frame = scene(extra_bar=False)
        proof = dict(world_confirmed=(self.other,), world_dying=())

        def detect(scope, started, image, **options):
            return scope, started, image, (), (self.other,)

        high_res = "vision_module.nearby_mob_detector.time.perf_counter"
        with (patch.object(self.detector, "_run_priority_tomb_group", side_effect=detect),
              patch(high_res, side_effect=(10., 10.01, 10.061, 10.08))):
            self.assertEqual(self.preview(frame, **proof), ())
            self.assertEqual(self.preview(frame, at=10.05, **proof), ())
            future = executor.futures[0]
            callback, args = executor.jobs[0]
            future.output = callback(*args)
            future.ready = True
            self.assertEqual(self.preview(frame, at=10.08, **proof), (self.other,))

        self.assertEqual(future.waits, [0.])
        self.assertEqual(messages, [
            "[墓地补检耗时] jobs=1 queue_p50_ms=10.0 queue_p95_ms=10.0 worker_p50_ms=51.0 "
            "worker_p95_ms=51.0 collect_p50_ms=19.0 collect_p95_ms=19.0",
        ])

    def test_world_does_not_wait_for_confirmed_frame_job_still_running(self):
        executor = PreviewExecutor((self.other,), ready=False)
        self.detector._preview_executor = executor
        frame = scene()
        self.assertEqual(self.preview(frame), ())
        future = executor.futures[0]
        self.assertEqual(future.waits, [_GROUP_PREVIEW_WAIT])

        self.assertEqual(self.preview(frame, at=10.08, world_confirmed=(self.other,), world_dying=()), ())
        self.assertEqual(future.waits, [_GROUP_PREVIEW_WAIT])
        self.assertEqual(len(executor.futures), 1)

    def test_world_does_not_wait_for_job_invalidated_by_reset(self):
        executor = PreviewExecutor(ready=False, barless=(self.other,))
        self.detector._preview_executor = executor
        proof = dict(world_confirmed=(self.other,), world_dying=())
        self.assertEqual(self.preview(scene(extra_bar=False), **proof), ())
        self.detector.reset()
        self.assertEqual(self.preview(scene(extra_bar=False), at=10.02, **proof), ())
        self.assertEqual(executor.futures[0].waits, [])

    def test_world_does_not_reuse_barless_cached_target_without_current_proof(self):
        frame = scene(extra_bar=False)
        self.detector._preview_sample = (self.detector._preview_map, 10., frame, (), (self.other,))
        self.detector._preview_sample_owner = self.player
        with patch.object(self.detector, "_other_player", return_value=False):
            self.assertEqual(self.preview(frame), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.other,), world_dying=None), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.other,), world_dying=(self.other,)), ())
            self.assertEqual(self.preview(frame, world_confirmed=(self.primary,), world_dying=()), ())
            self.assertEqual(self.preview(frame, at=10.26, world_confirmed=(self.other,), world_dying=()), ())
        self.assertEqual(self.preview(
            frame, world_confirmed=(self.other,), world_dying=(), player_candidates=(self.other[1:5],)), ())

    def test_world_barless_match_does_not_duplicate_a_current_box_for_the_same_hint(self):
        frame = scene(extra_bar=False)
        self.detector._preview_sample = (self.detector._preview_map, 10., frame, (), (self.other,))
        self.detector._preview_sample_owner = self.player
        primary = (.89, 334, 126, 49, 54)
        shifted_match = (.83, 360, 126, 49, 54)
        with patch.object(self.detector, "_match", return_value=shifted_match):
            current = self.detector._preview_current_skeletons(
                frame, (primary,), self.player, (), True, 10., world_frame=True, bounds=(0, 0, 480, 240),
                world_confirmed=(self.other,), world_dying=())
        self.assertEqual(current, ())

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
