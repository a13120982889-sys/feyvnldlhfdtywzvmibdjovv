from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from vision_module.frame_source import FrameSample
from vision_module.standalone_role import RoleEstimateDiagnostic
from vision_module.vision_panel import PlayerState, VisionPanel, _GroupCandidateTrace
from vision_module.yolo_detector import YoloDetector


class GroupObservationTests(TestCase):
    def test_dying_output_is_separate_and_cleared_on_next_inference(self):
        detector = YoloDetector.__new__(YoloDetector)
        detector.backend = "onnx"
        detector.cfg = {"yolo_conf": .25}
        detector.self_ids = [0]
        detector.monster_ids = [1]
        detector.minimap_id = None
        detector.names = {0: "character", 1: "mob", 2: "dying", 3: "item"}
        detector.cw_model_path = "model.onnx"
        detector._grouped_mob_model = True
        detector.separates_pets = False
        detector._ensure_loaded = lambda: True
        detector._in_name = "images"
        detector._session = Mock()
        detector.inference_count = 0
        image = np.zeros((320, 640, 3), dtype=np.uint8)
        raw = np.zeros((16, 8), dtype=np.float32)
        raw[:4, :4] = ((100, 210, 40, 60), (100, 210, 40, 60),
                       (100, 210, 40, 60), (740, 210, 40, 60))
        raw[0, 5] = .42
        raw[1, 6] = .80
        raw[2, 6] = .71
        raw[3, 6] = .90
        detector._session.run.return_value = [raw.T[None]]

        _, ordinary = detector.detect(image)
        _, observed = detector.detect(image, collect_dying=True)
        self.assertEqual(observed, ordinary)
        self.assertEqual(observed, list(detector.preview_monsters))
        self.assertTrue(detector.supports_dying_observation)
        self.assertEqual(len(detector.dying_detections), 1)
        score, *bounds = detector.dying_detections[0]
        self.assertAlmostEqual(score, .80)
        self.assertEqual(bounds, [80, 20, 40, 60])
        self.assertEqual(observed[0][1:], (80, 20, 40, 60))

        detector._session.run.side_effect = RuntimeError("test inference failure")
        detector.detect(image, collect_dying=True)
        self.assertEqual(detector.inference_count, 2)
        self.assertEqual(detector.dying_detections, ())

    def test_packet_distinguishes_confirmed_held_and_missing_owner(self):
        pixels = np.zeros((320, 640, 3), dtype=np.uint8)
        sample = FrameSample(pixels, 42, 7, 100.0, 15.0, 15.0)
        dying = ((.87, 111, 105, 25, 46),)
        panel = SimpleNamespace(cfg={}, attack_range_px=50, attack_box_h=84,
                                yolo=SimpleNamespace(dying_detections=dying,
                                                     supports_dying_observation=True))
        owner = (112, 100, 24, 46)
        live = (.72, 151, 105, 24, 40)
        unrelated = (.63, 410, 115, 24, 40)
        predicted = (.66, 100, 105, 24, 40, "pred")
        scope = (80, 81, sample.epoch, 0)
        current = PlayerState(bbox=owner, locked=True)

        confirmed = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, current, (live, unrelated, predicted), None, ())
        held = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, PlayerState(predicted=True), (),
            (owner, .40), (live, unrelated, predicted))
        missing = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, PlayerState(), (live,), None, (live,))
        for result, mode, age in ((confirmed, "confirmed", 0.0), (held, "held", .40)):
            self.assertEqual(result["scope"], scope)
            self.assertEqual(result["owner_state"], mode)
            self.assertEqual(result["owner_age_s"], age)
            self.assertEqual(result["owner_bbox"], owner)
            self.assertEqual(result["live_count"], 1)
            self.assertEqual(result["live_mobs"], (live,))
            self.assertEqual(result["capture_sequence"], 42)
            self.assertEqual(result["captured_mono"], 15.0)
            self.assertEqual(result["dying_mobs"], dying)
        self.assertEqual(confirmed["patrol_mobs"], (live, unrelated))
        self.assertEqual(held["patrol_mobs"], ())
        self.assertEqual(missing["patrol_mobs"], ())
        self.assertEqual(missing["owner_state"], "missing")
        self.assertIsNone(missing["owner_bbox"])
        self.assertEqual(missing["live_mobs"], ())
        self.assertTrue(missing["dying_supported"])

    def test_stationary_world_observation_filters_current_mobs_at_predicted_feet(self):
        pixels = np.zeros((320, 640, 3), dtype=np.uint8)
        sample = FrameSample(pixels, 12, 4, 42., 15., 15.)
        panel = SimpleNamespace(cfg={}, attack_range_px=50, attack_box_h=84,
                                yolo=SimpleNamespace(dying_detections=(), supports_dying_observation=True))
        previous = (112, 100, 24, 46)
        old_mob = (.72, 94, 105, 24, 40)
        world_mob = (.71, 215, 105, 24, 40)
        predicted = (.70, 201, 110, 24, 44, "pred")
        owner = PlayerState(locked=True, predicted=True, last_confirmed_bbox=previous,
                            predicted_feet=(180, 146), prediction_source="world",
                            world_prediction_age_s=.42, extended_world_estimate=True)
        scope = (1, 2, 4, 0)
        result = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, owner, (), (previous, .42), (old_mob,),
            world_candidates=(world_mob, old_mob, predicted))
        self.assertEqual(result["owner_state"], "world")
        self.assertEqual(result["player_status"], "estimated")
        self.assertEqual(result["owner_bbox"], (168, 100, 24, 46))
        self.assertEqual(result["owner_age_s"], .42)
        self.assertEqual(result["live_mobs"], (world_mob,))

        lost = PlayerState(predicted=True, lost_stationary_owner=((168, 100, 24, 46), .72))
        current_lost = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, lost, (), (previous, .42), (old_mob,),
            world_candidates=(world_mob, old_mob))
        self.assertEqual((current_lost["player_status"], current_lost["owner_state"]), ("lost", "lost_stationary"))
        self.assertEqual(current_lost["owner_age_s"], .72)
        self.assertEqual(current_lost["live_mobs"], (world_mob,))

        fallback = VisionPanel._make_group_observation(
            panel, scope, "test_map", sample, PlayerState(predicted=True), (), (previous, .42), (old_mob,),
            world_candidates=(world_mob,))
        self.assertEqual((fallback["owner_state"], fallback["player_status"]), ("held", "lost"))
        self.assertEqual(fallback["live_mobs"], (old_mob,))

    def test_certified_group_projection_uses_only_current_candidates_and_revokes_packet(self):
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        sample = FrameSample(frame, 12, 4, 42., 15., 15.)
        moving = False
        panel = VisionPanel.__new__(VisionPanel)
        panel._res_lock = Lock()
        panel._result_is_current = lambda: True
        panel._nearby_map = panel._result_map = ("other",)
        panel._group_attack = panel._result_group_attack = True
        panel._stationary_symmetric_combat_lease = (14.8, 15.30)
        panel.role_movement_active = lambda: moving
        panel._nearby_mob = Mock()
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 50, 84
        dead = (.93, 170, 106, 24, 38)
        live = (.72, 151, 105, 24, 40)
        held = (.90, 118, 110, 24, 40)
        panel.yolo = SimpleNamespace(dying_detections=(dead,), supports_dying_observation=True)
        diagnostic = RoleEstimateDiagnostic(
            "certified_stationary_world", lock_age_s=.75, limit_s=1.,
            stationarity_trace=dict(direction=0, horizontal_moving=False))
        player = PlayerState(locked=True, predicted=True, prediction_source="world",
                             extended_world_estimate=True, certified_stationary_world=True,
                             last_confirmed_bbox=(112, 100, 24, 46), predicted_feet=(126, 146),
                             minimap_world_sample=(15., 210., 305.), world_prediction_age_s=.75,
                             world_prediction_limit_s=1., estimate_diagnostic=diagnostic)

        with patch("vision_module.vision_panel.time.monotonic", return_value=15.1):
            packet = panel._make_group_observation((1, 2, 4, 0), "other", sample, player, (),
                                                   (player.last_confirmed_bbox, .2), (held,),
                                                   world_candidates=(live,), recover_world_group=True)
            self.assertTrue(packet["certified_stationary_world"])
            self.assertEqual(packet["owner_state"], "world")
            self.assertEqual(packet["owner_age_s"], .75)
            self.assertEqual(packet["live_mobs"], (live,))
            self.assertEqual(packet["dying_mobs"], (dead,))
            panel._nearby_mob.preview_skeletons.assert_not_called()

            panel.last_state, panel.last_monsters = player, [held]
            panel.last_frame_ts = panel._last_capture_ts = 42.
            panel._last_capture_sample, panel._result_group_observation = sample, packet
            panel._result_timing = {"captured_mono": sample.captured_mono}
            panel._group_observations = (dict(packet, capture_sequence=11), packet)
            latest = panel.latest()
            self.assertIs(latest["player"], player)
            self.assertEqual(latest["group_observation"], packet)
            self.assertEqual(latest["group_observations"], (packet,))
            self.assertEqual(latest["monsters"], [])

            moving = True
            latest = panel.latest()
            self.assertIs(latest["player"], player)
            self.assertIsNone(latest["group_observation"])
            self.assertEqual(latest["group_observations"], ())

    def test_group_world_owner_respects_the_locators_frame_specific_limit(self):
        previous = (112, 100, 24, 46)
        old = PlayerState(locked=True, predicted=True, last_confirmed_bbox=previous,
                          predicted_feet=(124, 146), prediction_source="world", world_prediction_age_s=.70)
        self.assertIsNone(VisionPanel._group_world_owner(old))
        proven = replace(old, world_prediction_limit_s=.85)
        self.assertEqual(VisionPanel._group_world_owner(proven), (previous, .70))
        self.assertIsNone(VisionPanel._group_world_owner(replace(proven, world_prediction_age_s=.86)))

    def test_tomb_world_recovery_uses_projected_feet_and_keeps_group_filters(self):
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        sample = FrameSample(frame, 12, 4, 42., 15., 15.)
        previous = (112, 100, 24, 46)
        projected = (168, 100, 24, 46)
        current = (.71, 215, 105, 24, 40)
        recovered = (.83, 137, 105, 24, 40)
        outside = (.72, 94, 105, 24, 40)
        tiny = (.83, 192, 100, 9, 10)
        predicted = (.70, 181, 110, 24, 44, "pred")
        dying = ((.92, 137, 105, 24, 40),)
        player_candidates = (projected,)
        detector = Mock()
        detector.preview_skeletons.return_value = (recovered, outside, tiny, predicted)
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 50, 84
        panel.yolo = SimpleNamespace(dying_detections=dying, supports_dying_observation=True,
                                     player_candidates=player_candidates)
        panel._nearby_mob = detector
        panel._stationary_symmetric_combat_lease = (14.99, 15.25)
        state = PlayerState(locked=True, predicted=True, last_confirmed_bbox=previous,
                            predicted_feet=(180, 146), prediction_source="world",
                            world_prediction_age_s=.42, extended_world_estimate=True)
        scope = (1, 2, 4, 0)
        world_candidates = (outside, current)
        trace = _GroupCandidateTrace(world_candidates, confirmed=False, reference_frame=9)
        with patch("vision_module.vision_panel.time.monotonic", return_value=15.05):
            packet = panel._make_group_observation(
                scope, "010004134", sample, state, (), (previous, .42), (), world_candidates=world_candidates,
                group_trace=trace, recover_world_group=True,
            )

        detector.preview_skeletons.assert_called_once()
        args, kwargs = detector.preview_skeletons.call_args
        self.assertIs(args[0], frame)
        self.assertEqual(args[1], "010004134")
        self.assertEqual(tuple(args[2]), (current,))
        self.assertEqual(kwargs["player"], projected)
        self.assertEqual(kwargs["player_candidates"], player_candidates)
        self.assertTrue(kwargs["for_group"])
        self.assertEqual(kwargs["group_attack_box"], (50, 84))
        self.assertEqual((packet["player_status"], packet["owner_state"]), ("estimated", "world"))
        self.assertEqual(packet["owner_bbox"], projected)
        self.assertEqual(packet["live_mobs"], (current, recovered))
        self.assertEqual(packet["dying_mobs"], dying)
        self.assertEqual(packet["capture_sequence"], 12)
        self.assertEqual(packet["group_diagnostic"]["recoveries"]["group_preview"]["status"],
                         "returned_candidates")

    def test_tomb_world_recovery_needs_fresh_position_and_stationary_lease(self):
        sample = FrameSample(np.zeros((320, 640, 3), dtype=np.uint8), 12, 4, 42., 15., 15.)
        previous = (112, 100, 24, 46)
        fresh = PlayerState(locked=True, predicted=True, last_confirmed_bbox=previous,
                            predicted_feet=(180, 146), prediction_source="world",
                            world_prediction_age_s=.42, extended_world_estimate=True)
        held = PlayerState(predicted=True)
        lost = PlayerState(predicted=True, lost_stationary_owner=((168, 100, 24, 46), .60))
        detector = Mock()
        detector.preview_skeletons.return_value = ((.83, 137, 105, 24, 40),)
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 50, 84
        panel.yolo = SimpleNamespace(dying_detections=(), supports_dying_observation=True, player_candidates=())
        panel._nearby_mob = detector
        lease = (14.99, 15.35)
        for case, state, map_id, times, stationary_lease, expected_owner, expected_calls in (
            ("held", held, "010004134", (15.05,), lease, "held", 0),
            ("lost", lost, "010004134", (15.05,), lease, "lost_stationary", 0),
            ("different map", fresh, "010004135", (15.05,), lease, "world", 0),
            ("expired position", fresh, "010004134", (15.15,), lease, "world", 0),
            ("stale frame", fresh, "010004134", (15.26,), lease, "world", 0),
            ("revoked lease", fresh, "010004134", (15.05,), None, "world", 0),
            ("new lease", fresh, "010004134", (15.05,), (15.01, 15.35), "world", 0),
            ("lease expires during recovery", fresh, "010004134", (15.05, 15.09),
             (14.99, 15.08), "world", 1),
        ):
            with self.subTest(case=case), patch("vision_module.vision_panel.time.monotonic", side_effect=times):
                detector.reset_mock()
                panel._stationary_symmetric_combat_lease = stationary_lease
                packet = panel._make_group_observation(
                    (1, 2, 4, 0), map_id, sample, state, (), (previous, .42), (), recover_world_group=True)

                self.assertEqual(detector.preview_skeletons.call_count, expected_calls)
                self.assertEqual(packet["owner_state"], expected_owner)
                self.assertEqual(packet["live_mobs"], ())

    def test_confirmed_tomb_hints_need_current_pixel_proof_and_current_death_observation(self):
        owner = (240, 100, 40, 46)
        source_frame = np.zeros((320, 640, 3), dtype=np.uint8)
        rng = np.random.default_rng(4134)
        monsters = ((.81, 168, 104, 32, 42), (.76, 318, 102, 37, 43))
        for _, x, y, width, height in monsters:
            source_frame[y:y + height, x:x + width] = rng.integers(10, 220, (height, width, 3), dtype=np.uint8)
        current_frame = source_frame.copy()
        current_frame[92:104, 150:205] = 255  # Occluded health bar, unchanged visible sprite.
        zero_frame = np.zeros_like(source_frame)
        partial_frame = zero_frame.copy()
        partial_frame[104:146, 168:200] = source_frame[104:146, 168:200]
        previous = FrameSample(source_frame, 11, 4, 41.91, 14.91, 14.91)
        scope = (1, 2, 4, 0)
        detector = Mock()
        detector.preview_skeletons.return_value = ()
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 140, 84
        panel.yolo = SimpleNamespace(dying_detections=(), supports_dying_observation=True, player_candidates=())
        panel._nearby_mob = detector
        panel._stationary_symmetric_combat_lease = (14.90, 15.25)
        confirmed = panel._make_group_observation(
            scope, "010004134", previous, PlayerState(bbox=owner, locked=True), monsters, None, ())
        state = PlayerState(locked=True, predicted=True, last_confirmed_bbox=owner,
                            predicted_feet=(260, 146), prediction_source="world", world_prediction_age_s=.09,
                            estimate_diagnostic=RoleEstimateDiagnostic("world", minimap_delta_px=(1., .2)))
        cases = (
            ("matching pixels", current_frame, state, scope, 15.03, (), True, 2, monsters),
            ("completely hidden", zero_frame, state, scope, 15.03, (), True, 2, ()),
            ("one visible sprite", partial_frame, state, scope, 15.03, (), True, 2, (monsters[0],)),
            ("different capture scope", current_frame, state, (1, 2, 4, 1), 15.03, (), True, 0, ()),
            ("expired reference", current_frame, state, scope, 15.11, (), True, 0, ()),
            ("missing death observation", current_frame, state, scope, 15.03, (), False, 0, ()),
            ("death observed", current_frame, state, scope, 15.03, (monsters[0],), True, 0, ()),
            ("new position", current_frame, replace(state, predicted_feet=(260, 154)), scope, 15.03, (), True, 0, ()),
            ("yellow drift", current_frame, replace(
                state, estimate_diagnostic=RoleEstimateDiagnostic("world", minimap_delta_px=(2., 0.))),
             scope, 15.03, (), True, 0, ()),
        )
        for name, pixels, role, current_scope, now, dying, supported, hints, expected in cases:
            with self.subTest(name=name), patch("vision_module.vision_panel.time.monotonic", return_value=now):
                detector.reset_mock()
                panel.yolo.dying_detections = dying
                panel.yolo.supports_dying_observation = supported
                sample = FrameSample(pixels, 12, 4, 42., 15., 15.)
                packet = panel._make_group_observation(
                    current_scope, "010004134", sample, role, (), None, (), recover_world_group=True,
                    confirmed_reference=(confirmed, source_frame))
                options = detector.preview_skeletons.call_args.kwargs
                self.assertTrue(options["world_frame"])
                self.assertEqual(options["world_dying"], dying if supported else None)
                self.assertEqual(options["world_confirmed"], monsters if hints else ())
                self.assertEqual(packet["continuity_count"], hints)
                self.assertEqual(packet["live_mobs"], expected)
                self.assertEqual(packet["world_rematched_mobs"], expected)

    def test_single_confirmed_tomb_hint_requires_current_pixels_or_a_distinct_target(self):
        owner = (240, 100, 40, 46)
        known = (.81, 168, 104, 32, 42)
        distinct = (.76, 318, 102, 37, 43)
        prior_frame = np.zeros((320, 640, 3), dtype=np.uint8)
        rng = np.random.default_rng(4134)
        prior_frame[104:146, 168:200] = rng.integers(10, 220, (42, 32, 3), dtype=np.uint8)
        frame = prior_frame.copy()
        frame[102:145, 318:355] = rng.integers(10, 220, (43, 37, 3), dtype=np.uint8)
        previous = FrameSample(prior_frame, 11, 4, 41.91, 14.91, 14.91)
        sample = FrameSample(frame, 12, 4, 42., 15., 15.)
        hidden_sample = replace(sample, frame=np.zeros_like(frame))
        scope = (1, 2, 4, 0)
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 140, 84
        panel.yolo = SimpleNamespace(dying_detections=(), supports_dying_observation=True, player_candidates=())
        panel._nearby_mob = Mock()
        panel._stationary_symmetric_combat_lease = (14.90, 15.25)
        confirmed = panel._make_group_observation(
            scope, "010004134", previous, PlayerState(bbox=owner, locked=True), (known,), None, ())
        state = PlayerState(locked=True, predicted=True, last_confirmed_bbox=owner,
                            predicted_feet=(260, 146), prediction_source="world", world_prediction_age_s=.09,
                            estimate_diagnostic=RoleEstimateDiagnostic("world", minimap_delta_px=(0., 0.)))

        cases = (
            ("hint alone with hidden sprite", hidden_sample, (), (), (), ()),
            ("worker matched only the hidden hint", hidden_sample, (), (known,), (), ()),
            ("lone sprite rechecked on current frame", sample, (), (), (known,), (known,)),
            ("target already in current frame", sample, (known,), (known,), (known,), ()),
            ("pixel rematch and a distinct target", sample, (distinct,), (), (distinct, known), (known,)),
            ("worker recovery and a distinct target", sample, (distinct,), (known,), (distinct, known), ()),
        )
        for name, current, candidates, recovered, expected, rematched in cases:
            with self.subTest(name=name), patch("vision_module.vision_panel.time.monotonic", return_value=15.03):
                panel._nearby_mob.preview_skeletons.return_value = recovered
                packet = panel._make_group_observation(
                    scope, "010004134", current, state, (), None, (), world_candidates=candidates,
                    recover_world_group=True, confirmed_reference=(confirmed, prior_frame))
                self.assertEqual(panel._nearby_mob.preview_skeletons.call_args.kwargs["world_confirmed"], (known,))
                self.assertEqual(packet["continuity_count"], 1)
                self.assertCountEqual(packet["live_mobs"], expected)
                self.assertCountEqual(packet["world_rematched_mobs"], rematched)

    def test_world_group_trace_compares_current_candidates_and_names_dropping_stage(self):
        sample = FrameSample(np.zeros((320, 640, 3), dtype=np.uint8), 12, 4, 42., 15., 15.)
        panel = SimpleNamespace(cfg={}, attack_range_px=50, attack_box_h=84,
                                yolo=SimpleNamespace(dying_detections=(), supports_dying_observation=True))
        confirmed_box = (112, 100, 24, 46)
        world_mob = (.71, 215, 105, 24, 40)
        old_box_mob = (.72, 94, 105, 24, 40)
        tiny_mob = (.83, 192, 100, 9, 10)
        edge_mob = (.79, 113, 99, 30, 46)
        raw = [world_mob, old_box_mob, tiny_mob, edge_mob]
        trace = _GroupCandidateTrace(raw, confirmed=False, reference_frame=9)
        state = PlayerState(locked=True, predicted=True, last_confirmed_bbox=confirmed_box,
                            predicted_feet=(180, 146), prediction_source="world",
                            world_prediction_age_s=.42, extended_world_estimate=True)
        packet = VisionPanel._make_group_observation(
            panel, (1, 2, 4, 0), "test_map", sample, state, (), None, (),
            world_candidates=raw, group_trace=trace)
        self.assertEqual(packet["capture_sequence"], 12)
        self.assertEqual(packet["live_mobs"], (world_mob,))

        evidence = packet["group_diagnostic"]
        self.assertEqual(evidence["last_confirmed_frame"], 9)
        self.assertEqual(evidence["last_confirmed_bbox"], confirmed_box)
        self.assertEqual(evidence["last_confirmed_bounds"], (74, 81, 174, 165))
        self.assertEqual(evidence["projected_bbox"], (168, 100, 24, 46))
        self.assertEqual(evidence["projected_bounds"], (130, 81, 230, 165))
        self.assertEqual(evidence["attack_bounds"], evidence["projected_bounds"])
        self.assertEqual(evidence["raw_count"], 4)
        self.assertEqual(evidence["raw_boxes"], tuple(row[1:5] for row in raw))
        self.assertEqual(evidence["final_boxes"], (world_mob[1:5],))
        votes = {vote["box"]: (vote["in_actual"], vote["in_last_confirmed"])
                 for vote in evidence["raw_box_votes"]}
        self.assertEqual(votes[world_mob[1:5]], (True, False))
        self.assertEqual(votes[old_box_mob[1:5]], (False, True))
        self.assertEqual({stage["name"]: stage["removed_boxes"] for stage in evidence["stages"]}, {
            "projected_roi": (old_box_mob[1:5],),
            "minimum_size": (tiny_mob[1:5],),
            "attack_box_center": (edge_mob[1:5],),
        })
        self.assertEqual(evidence["recoveries"]["nearby_update"]["status"], "skipped_unconfirmed")
        self.assertEqual(evidence["recoveries"]["group_preview"]["status"], "skipped_unconfirmed")

    def test_held_group_trace_keeps_visual_projection_and_actual_box_separate(self):
        sample = FrameSample(np.zeros((320, 640, 3), dtype=np.uint8), 12, 4, 42., 15., 15.)
        panel = SimpleNamespace(cfg={}, attack_range_px=50, attack_box_h=84,
                                yolo=SimpleNamespace(dying_detections=(), supports_dying_observation=True))
        owner = (112, 100, 24, 46)
        mob = (.71, 215, 105, 24, 40)
        state = PlayerState(locked=True, predicted=True, last_confirmed_bbox=owner,
                            predicted_feet=(180, 146), prediction_source="world")
        packet = VisionPanel._make_group_observation(
            panel, (1, 2, 4, 0), "test_map", sample, state, (), (owner, .42), (),
            world_candidates=(mob,), group_trace=_GroupCandidateTrace((mob,), False, 9))
        self.assertEqual(packet["owner_state"], "held")
        self.assertEqual(packet["live_mobs"], ())
        evidence = packet["group_diagnostic"]
        self.assertEqual(evidence["owner_bbox"], owner)
        self.assertEqual(evidence["projected_bbox"], (168, 100, 24, 46))
        self.assertEqual(evidence["raw_box_votes"], ({
            "box": mob[1:5], "in_actual": False, "in_last_confirmed": False, "in_projection": True,
        },))

    def test_confirmed_group_trace_records_bounded_raw_and_separate_recoveries(self):
        sample = FrameSample(np.zeros((320, 640, 3), dtype=np.uint8), 12, 4, 42., 15., 15.)
        panel = SimpleNamespace(cfg={}, attack_range_px=50, attack_box_h=84,
                                yolo=SimpleNamespace(dying_detections=(), supports_dying_observation=True))
        owner = (112, 100, 24, 46)
        raw = [(.72, 291 + i * 3, 105, 24, 40) for i in range(12)]
        recovered = (.73, 115, 108, 24, 40)
        trace = _GroupCandidateTrace(raw, confirmed=True, reference_frame=12)
        trace.recovery("nearby_update", ())
        trace.recovery("group_preview", (recovered,))
        raw.append(recovered)
        packet = VisionPanel._make_group_observation(
            panel, (1, 2, 4, 0), "test_map", sample, PlayerState(bbox=owner, locked=True), raw, None, (),
            group_trace=trace)
        self.assertEqual(packet["live_mobs"], (recovered,))
        evidence = packet["group_diagnostic"]
        self.assertEqual(evidence["raw_count"], 12)
        self.assertLess(len(evidence["raw_boxes"]), evidence["raw_count"])
        self.assertNotIn(recovered[1:5], evidence["raw_boxes"])
        self.assertEqual(evidence["final_boxes"], (recovered[1:5],))
        self.assertEqual(evidence["recoveries"]["nearby_update"]["status"], "called_no_current_candidate")
        self.assertEqual(evidence["recoveries"]["group_preview"], {
            "status": "returned_candidates", "count": 1, "boxes": (recovered[1:5],),
        })
        self.assertEqual(evidence["stages"], ())

    def test_world_proof_is_revoked_immediately_and_cannot_leak_into_new_lease(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel._res_lock = Lock()
        panel._group_attack = panel._result_group_attack = True
        panel._result_is_current = Mock(return_value=True)
        panel.last_monsters = []
        panel.last_frame_ts = panel._last_capture_ts = 40.
        panel._result_timing = {"captured_mono": 20.01}
        diagnostic = RoleEstimateDiagnostic("world_prediction", lock_age_s=.42, anchor_age_s=.40, limit_s=.55)
        panel.last_state = PlayerState(locked=True, predicted=True, world_prediction_age_s=.42,
                                       extended_world_estimate=True, estimate_diagnostic=diagnostic)
        observation = {"owner_state": "world", "captured_mono": 20.01}
        panel._result_group_observation = observation
        panel._group_observations = (observation,)
        with patch("vision_module.vision_panel.time.monotonic", return_value=20.):
            panel.set_stationary_symmetric_combat(True)
            self.assertIs(panel.latest()["player"], panel.last_state)
            self.assertEqual(panel.latest()["group_observation"], observation)
            panel.set_stationary_symmetric_combat(False)
            revoked = panel.latest()
            self.assertIsNone(revoked["player"])
            self.assertIsNone(revoked["group_observation"])
            self.assertEqual(revoked["group_observations"], ())
            self.assertEqual(revoked["role_estimate_result"], "stationary_lease_revoked")
            self.assertIs(revoked["role_estimate_diagnostic"], diagnostic)
        with patch("vision_module.vision_panel.time.monotonic", return_value=20.05):
            panel.set_stationary_symmetric_combat(True)
            self.assertIsNone(panel.latest()["group_observation"])
            self.assertIsNone(panel.latest()["player"])

    def test_directional_stationary_estimate_revokes_without_creating_combat_proof(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel._res_lock = Lock()
        panel._group_attack = panel._result_group_attack = False
        panel._result_is_current = Mock(return_value=True)
        panel._nearby_map = ("010004134",)
        panel._result_map = panel._nearby_map
        panel.frame_source = object()
        panel.role_movement_active = Mock(return_value=False)
        panel._stationary_directional_combat_lease = None
        panel.last_monsters = []
        panel.last_frame_ts = panel._last_capture_ts = 40.
        panel._result_timing = {"captured_mono": 20.03}
        diagnostic = RoleEstimateDiagnostic("world_prediction", lock_age_s=.42, limit_s=.55)
        panel.last_state = PlayerState(locked=True, predicted=True, predicted_feet=(8, 11),
                                       extended_world_estimate=True, directional_stationary_estimate=True,
                                       estimate_diagnostic=diagnostic)
        with patch("vision_module.vision_panel.time.monotonic", return_value=20.) as monotonic:
            panel.set_stationary_directional_combat(True)
            monotonic.return_value = 20.05
            current = panel.latest()
            self.assertIs(current["player"], panel.last_state)
            self.assertIsNone(current["group_observation"])
            self.assertIsNone(current["directional_observation"])
            panel.role_movement_active.return_value = True
            moving = panel.latest()
            self.assertIsNone(moving["player"])
            self.assertEqual(moving["role_estimate_result"], "directional_stationary_lease_revoked")
            self.assertIs(moving["role_estimate_diagnostic"], diagnostic)
            panel.set_stationary_directional_combat(False)
            panel.role_movement_active.return_value = False
            panel.set_stationary_directional_combat(True)
            self.assertIsNone(panel.latest()["player"])  # Existing capture predates the new lease.
            panel._result_timing["captured_mono"] = 20.06
            monotonic.return_value = 20.07
            self.assertIs(panel.latest()["player"], panel.last_state)
            for blocker in ("new source", "new map", "expired"):
                with self.subTest(blocker=blocker):
                    old_source, old_context = panel.frame_source, panel._nearby_map
                    if blocker == "new source":
                        panel.frame_source = object()
                    elif blocker == "new map":
                        panel._nearby_map = ("010004135",)
                    else:
                        monotonic.return_value = 20.32
                    self.assertIsNone(panel.latest()["player"])
                    panel.frame_source, panel._nearby_map = old_source, old_context

    def test_directional_lease_renewal_cannot_outlive_confirmed_attack_deadline(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel._res_lock = Lock()
        panel._group_attack = False
        panel._nearby_map = ("010004134",)
        panel.frame_source = object()
        panel.role_movement_active = Mock(return_value=False)

        with patch("vision_module.vision_panel.time.monotonic", return_value=20.) as monotonic:
            panel.set_stationary_directional_combat(True, expires_at=20.10)
            monotonic.return_value = 20.08
            panel.set_stationary_directional_combat(True, expires_at=20.10)
            self.assertTrue(panel._directional_stationary_lease_active(panel, 20.05))
            monotonic.return_value = 20.10
            self.assertFalse(panel._directional_stationary_lease_active(panel, 20.05))
            panel.set_stationary_directional_combat(True, expires_at=20.10)
            self.assertIsNone(panel._stationary_directional_combat_lease)

    def test_history_is_bounded_distinct_scoped_and_separate_from_latest_frame(self):
        panel = VisionPanel.__new__(VisionPanel)
        panel._res_lock = Lock()
        panel._group_attack = panel._result_group_attack = True
        panel._result_is_current = Mock(return_value=True)
        panel.last_state = None
        panel.last_monsters = []
        panel.last_frame_ts = panel._last_capture_ts = 0.0
        original = (1, 2, 3, 0)

        for sequence in range(20):
            panel._publish_group_observation(original, {"scope": original, "capture_sequence": sequence})
        panel._publish_group_observation(original, {"scope": original, "capture_sequence": 19})
        info = panel.latest()
        self.assertIsNone(info["group_observation"])
        self.assertIsInstance(info["group_observations"], tuple)
        self.assertEqual([row["capture_sequence"] for row in info["group_observations"]], list(range(4, 20)))
        info["group_observations"][-1]["capture_sequence"] = -1
        self.assertEqual(panel.latest()["group_observations"][-1]["capture_sequence"], 19)

        new_scope = (1, 2, 4, 0)
        panel._publish_group_observation(new_scope, None)
        self.assertEqual(panel.latest()["group_observations"], ())
        panel._publish_group_observation(new_scope, {"scope": new_scope, "capture_sequence": 0})
        self.assertEqual(panel.latest()["group_observation"]["scope"], new_scope)
        panel._result_is_current.return_value = False
        self.assertEqual(panel.latest()["group_observations"], ())
        panel._result_is_current.return_value = True
        panel._clear_group_observations()
        panel._publish_group_observation(new_scope, {"scope": new_scope, "capture_sequence": 1})
        self.assertEqual(panel.latest()["group_observations"], ())
