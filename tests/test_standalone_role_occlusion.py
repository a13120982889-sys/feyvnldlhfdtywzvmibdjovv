import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_module.player_localization_standalone.src.vision.player_camera_prior import PlayerCameraPrior
from vision_module.player_localization_standalone.src.vision.player_localizer import PlayerLocalizer
from vision_module.standalone_role import STATIONARY_WORLD_JITTER_MAX_AGE, StandaloneRoleTracker


BODY = (150, 75, 44, 64)
FEET = (172, 139)


class StandaloneRoleOcclusionTests(TestCase):
    def setUp(self):
        self.calibrated_facing = True
        self.assets = SimpleNamespace(active=lambda: (Path("profile"), "owner", self.calibrated_facing))
        self.tracker = StandaloneRoleTracker(self.assets)
        self.tracker.clock_offset = 0.
        self.addCleanup(self.tracker.close)

        self.faces = (.91, .68)
        self.winning_face = "right"
        self.detector = SimpleNamespace(player_parts=[], last_feature_bbox=None,
                                        reset_player_tracking=Mock(),
                                        player_localization_is_fresh=lambda: True,
                                        _detect_facing_direction=Mock(side_effect=self._facing))
        self.packet = dict(name_loaded=True, observed=True, player_bbox=BODY, feet=FEET)
        self.world = None
        self.world_context = {}
        self.world_prior = {}
        self.locator = SimpleNamespace(detector=self.detector, settings={}, process=self._process)
        source = patch("vision_module.standalone_role.PlayerLocator", return_value=self.locator)
        source.start()
        self.addCleanup(source.stop)

        self.frame = np.zeros((240, 360, 3), dtype=np.uint8)
        random = np.random.default_rng(14)
        x, y, width, height = BODY
        self.frame[y:y + height, x:x + width] = random.integers(
            30, 200, (height, width, 3), dtype=np.uint8,
        )
        self.flash = self.frame.copy()
        self.flash[y:y + height, x:x + width] = 255

    def _facing(self, _gray, _feet):
        self.detector.last_facing_scores = self.faces
        self.detector.last_feature_bbox = (0, 0, 1, 1)
        return self.winning_face, max(self.faces), False

    def _process(self, frame, at, **_):
        packet = dict(self.packet)
        if self.world is not None:
            packet["world_context"] = dict(fresh=True, world=(200., 300.), map_id=1,
                                           frame_at=at, observed_at=at - self.world)
            packet["prior"] = dict(screen=(180., 142.), frame_at=at, estimated=True, anchored=True,
                                   anchor_age=.10)
            packet["world_context"].update(self.world_context)
            packet["prior"].update(self.world_prior)
        return frame, packet

    def test_verified_edge_name_keeps_visible_box_and_calibrated_feet(self):
        plate = np.zeros((13, 52, 3), np.uint8)
        self.detector.player_parts = [('nametag_full', plate, plate[..., 0], 0, -3)]
        evidence = dict(strong_glyph=True, complete=True, visible_plate=[314, 142, 46, 13], glyph_score=.94)
        self.packet.update(feet=(340, 139), player_bbox=(318, 75, 44, 64), detector_source='nametag_text',
                           nameplate_diagnostics={'selected': {'evidence': evidence}})
        observed = self.tracker.update(self.frame, 10., map_id="1")
        self.assertEqual(observed.nameplate_box, (314, 142, 46, 13))
        self.assertEqual(observed.feet, (340, 139))
        self.assertEqual(observed.score, .94)

    def _seed_world_screen_observation(self, *, stationary=False, prior_changes=None):
        maps = {map_id: {"map_id": int(map_id)} for map_id in ("1", "2")}
        self.tracker.geometry = SimpleNamespace(get=maps.get, close=Mock())
        self.world = 0.
        self.world_context = dict(world_basis=("test", 1, (3, 60, 99, 123)), steps=(8., 8.),
                                  horizontal_moving=not stationary)
        self.world_prior = dict(screen=FEET, anchor_age=0., source="background_flow",
                                yellow_moving=(True, False))
        self.world_prior.update(prior_changes or {})
        self.packet["camera_diagnostics"] = dict(flow_epoch=7, flow_valid=True, flow_at=9.95,
                                                  flow_offset=(10., 0.), flow_quality=.85)
        self.packet.update(yellow=True, observed=True)
        return self.tracker.update(self.frame, 10., map_id="1", confirmed_map_id="1", stream_epoch=14,
                                   direction=0 if stationary else 1, movement_active=not stationary)

    def _moving_world_observation(self, age, *, dx=80., dy=0., camera_dx=-8., direction=1,
                                  camera_changes=None, prior_changes=None, context_changes=None,
                                  map_id="1", stream_epoch=14, world_available=True, movement_active=True):
        now = 10. + age
        world = (200. + dx, 300. + dy)
        history = ((now - .10, (world[0] - direction * 10., world[1])),
                   (now - .05, (world[0] - direction * 5., world[1])), (now, world))
        self.world = 0. if world_available else None
        self.world_context.update(world=world, **(context_changes or {}))
        self.world_prior.update(screen=(FEET[0] + dx + camera_dx, FEET[1] + dy), anchor_age=age,
                                recent_raw_world=history)
        self.world_prior.update(prior_changes or {})
        self.packet["camera_diagnostics"] = dict(flow_epoch=7, flow_valid=True, flow_at=now - .04,
                                                  flow_offset=(10. + camera_dx, 0.), flow_quality=.85)
        self.packet["camera_diagnostics"].update(camera_changes or {})
        self.packet["observed"] = False
        return self.tracker.update(self.flash, now, map_id=map_id, confirmed_map_id=map_id,
                                   stream_epoch=stream_epoch, direction=direction, movement_active=movement_active)

    def test_visual_reacquire_anchor_uses_last_real_lock_and_clears_on_any_movement(self):
        self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
        self.packet["observed"] = False
        self.locator.process = Mock(wraps=self._process)
        self.tracker.update(self.flash, 10.718, map_id="1", confirmed_map_id="1", stream_epoch=14)
        hint = self.locator.process.call_args.kwargs["visual_reacquire_anchor"]
        self.assertEqual((hint.captured_at, hint.capture_epoch, hint.feet), (10., 14, FEET))
        self.assertEqual(self.tracker.last_lock, 10.)

        self.tracker.update(self.flash, 10.74, map_id="1", confirmed_map_id="1", stream_epoch=14,
                            movement_active=True)
        self.assertNotIn("visual_reacquire_anchor", self.locator.process.call_args.kwargs)
        self.tracker.update(self.flash, 10.75, map_id="1", confirmed_map_id="1", stream_epoch=14)
        self.assertNotIn("visual_reacquire_anchor", self.locator.process.call_args.kwargs)
        self.assertIsNone(self.tracker._visual_reacquire_anchor)

    def test_moving_world_projection_keeps_display_and_stop_only_proof_for_two_and_a_half_seconds(self):
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        samples = ((.30, 80., -8.), (.58, 115., -40.), (1., 155., -25.), (1.25, 190., -65.),
                   (1.55, 220., -105.), (1.82, 250., -140.), (2., 280., -165.),
                   (2.28, 310., -195.), (2.50, 330., -205.))
        for age, dx, camera_dx in samples:
            with self.subTest(age=age):
                result = self._moving_world_observation(age, dx=dx, camera_dx=camera_dx)
                self.assertEqual(result.prediction_source, "world")
                self.assertEqual(result.predicted_feet, (FEET[0] + dx + camera_dx, FEET[1]))
                self.assertEqual(result.last_bbox, BODY)
                self.assertEqual(result.estimate_diagnostic.reason, "moving_world_observation")
                self.assertEqual(result.estimate_diagnostic.limit_s, 2.5)
                self.assertEqual(result.patrol_stop_feet, result.predicted_feet)
                self.assertIsNone(result.bbox)
                self.assertIsNone(result.feet)
                self.assertIsNone(result.minimap_world_sample)
                self.assertIsNone(result.world_prediction_age_s)
                self.assertIsNone(result.lost_stationary_owner)
                self.assertFalse(result.certified_stationary_world)
                self.assertEqual(result.facing, "")
                self.assertEqual(self.tracker.last_lock, 10.)
        expired = self._moving_world_observation(2.501, dx=330., camera_dx=-205.)
        self.assertIsNone(expired.last_bbox)
        self.assertIsNone(expired.predicted_feet)
        self.assertIsNone(expired.patrol_stop_feet)
        self.assertIsNone(self.tracker._world_screen_anchor)

    def test_moving_projection_under_mismatched_input_requires_coherent_same_layer_motion(self):
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        still_directional = self._moving_world_observation(.30, movement_active=False)
        self.assertEqual(still_directional.estimate_diagnostic.reason, "moving_world_observation")
        history = ((10.45, (294., 300.)), (10.50, (302., 300.)), (10.55, (310., 300.)))
        measured_travel = self._moving_world_observation(.55, dx=110., camera_dx=-36., direction=0,
            prior_changes={"recent_raw_world": history}, context_changes={"horizontal_moving": False})
        self.assertEqual(measured_travel.estimate_diagnostic.reason, "moving_world_observation")
        unchanged_dot = self._moving_world_observation(.72, dx=110., camera_dx=-36., direction=0)
        self.assertIsNone(unchanged_dot.patrol_stop_feet)
        self.assertIsNone(unchanged_dot.predicted_feet)

    def test_confirmed_world_anchor_accepts_a_close_independent_older_fit_but_not_a_bad_fit(self):
        for age, x_diff, expected in ((.11, 2., True), (.121, 2., False), (.11, 13., False)):
            with self.subTest(age=age, x_diff=x_diff):
                self.tracker.calibration_scope = None
                confirmed = self._seed_world_screen_observation(prior_changes={
                    "anchor_age": age, "screen": (FEET[0] + x_diff, FEET[1])})
                self.assertEqual(confirmed.bbox, BODY)
                estimated = self._moving_world_observation(.3, prior_changes={"anchor_age": .3 + age})
                self.assertEqual(estimated.patrol_stop_feet is not None, expected)

    def test_verified_moving_snapshot_survives_duplicate_without_refreshing_its_scope_or_proof(self):
        with patch("vision_module.standalone_role.time.monotonic", return_value=50.) as clock:
            self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
            for age, dx in ((.30, 60.), (.60, 90.), (.85, 110.), (1.1, 130.)):
                fresh = self._moving_world_observation(age, dx=dx, camera_dx=-70.)
            anchor, projection = self.tracker._world_screen_anchor, self.tracker._last_world_projection
            clock.return_value = 50.03
            duplicate = self.tracker.update(self.flash, 11.1, map_id="1", confirmed_map_id="1",
                                            stream_epoch=14, direction=1, movement_active=True)
            self.assertEqual(duplicate.estimate_diagnostic.reason, "capture_not_new")
            self.assertEqual(duplicate.predicted_feet, fresh.predicted_feet)
            self.assertIsNone(duplicate.patrol_stop_feet)
            self.assertIsNone(duplicate.world_prediction_age_s)
            self.assertIsNone(duplicate.lost_stationary_owner)
            self.assertFalse(duplicate.certified_stationary_world)
            self.assertIs(self.tracker._world_screen_anchor, anchor)
            self.assertIs(self.tracker._last_world_projection, projection)
            clock.return_value = 50.06
            resumed = self._moving_world_observation(1.3, dx=140., camera_dx=-75.)
        self.assertEqual(resumed.estimate_diagnostic.reason, "moving_world_observation")
        self.assertEqual(resumed.patrol_stop_feet, resumed.predicted_feet)
        self.assertEqual(self.tracker.last_lock, 10.)

    def test_short_flash_hold_uses_current_aligned_world_only_to_certify_the_displayed_feet(self):
        for camera_dx, expected in ((-4., FEET), (4., None)):
            with self.subTest(camera_dx=camera_dx):
                self.tracker.calibration_scope = None
                seed = self._seed_world_screen_observation(stationary=True, prior_changes={"anchor_age": .11})
                self.assertEqual(seed.bbox, BODY)
                held = self._world_settling_observation(.15, camera_changes={"flow_quality": .85},
                    dx=6., camera_dx=camera_dx, prior_changes={"estimated": True, "source": "background_flow",
                        "anchor_age": .26})
                self.assertEqual(held.estimate_diagnostic.reason, "flash_hold")
                self.assertEqual(held.predicted_feet, FEET)
                self.assertEqual(held.patrol_stop_feet, expected)

    def test_idle_projection_uses_the_same_display_only_path_before_visual_recovery(self):
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        result = self._moving_world_observation(.45, dx=2., camera_dx=-1., direction=0,
                                                movement_active=False,
                                                context_changes={"horizontal_moving": False})
        self.assertEqual(result.estimate_diagnostic.reason, "moving_world_observation")
        self.assertEqual(result.predicted_feet, (FEET[0] + 1, FEET[1]))
        self.assertIsNone(result.minimap_world_sample)
        self.packet["observed"] = True
        confirmed = self.tracker.update(self.frame, 10.50, map_id="1", confirmed_map_id="1", stream_epoch=14)
        self.assertEqual((confirmed.bbox, confirmed.feet), (BODY, FEET))
        self.assertEqual(confirmed.minimap_world_sample, (10.50, 202., 300.))

    def _world_settling_observation(self, age, *, camera_changes=None, prior_changes=None,
                                    context_changes=None, **kwargs):
        prior = dict(estimated=False, source="flow_gap_hold", stationary=(False, True))
        prior.update(prior_changes or {})
        options = dict(dx=3., camera_dx=-2., direction=0, movement_active=False)
        options.update(kwargs)
        return self._moving_world_observation(
            age, prior_changes=prior, camera_changes={"flow_quality": .49, **(camera_changes or {})},
            context_changes={"horizontal_moving": False, **(context_changes or {})}, **options)

    def test_world_settling_holds_for_a_short_shaky_prior_after_input_releases(self):
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        self._moving_world_observation(.15, dx=3., camera_dx=-2.)
        for age in (.203, .312, .350):
            with self.subTest(age=age):
                held = self._world_settling_observation(age)
                self.assertEqual(held.estimate_diagnostic.reason, "world_settling_hold")
                self.assertEqual(held.estimate_diagnostic.world_blocker, "world_anchor_invalid")
                self.assertEqual(held.estimate_diagnostic.limit_s, .35)
                self.assertEqual(held.prediction_source, "held")
                self.assertEqual(held.predicted_feet, FEET)
                self.assertIsNone(held.patrol_stop_feet)
                self.assertEqual(held.last_bbox, BODY)
                self.assertIsNone(held.bbox)
                self.assertIsNone(held.minimap_world_sample)
                self.assertIsNone(held.world_prediction_age_s)
                self.assertIsNone(held.lost_stationary_owner)
                self.assertFalse(held.certified_stationary_world)
                self.assertFalse(held.extended_world_estimate)
                self.assertEqual(held.facing, "")
                self.assertEqual(self.tracker.last_lock, 10.)
        expired = self._world_settling_observation(.351)
        self.assertEqual(expired.estimate_diagnostic.reason, "short_window_expired")
        self.assertIsNone(expired.predicted_feet)
        self.assertIsNone(expired.last_bbox)

    def test_world_settling_stop_proof_requires_a_strong_current_camera_fit(self):
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        held = self._world_settling_observation(.30, camera_changes={"flow_quality": .85})
        self.assertEqual(held.estimate_diagnostic.reason, "world_settling_hold")
        self.assertEqual(held.patrol_stop_feet, held.predicted_feet)
        self.assertEqual(held.predicted_feet, FEET)
        self.assertFalse(held.certified_stationary_world)

    def test_current_actor_flow_alone_only_supplies_a_visual_search_hint(self):
        translated = cv2.warpAffine(self.frame, np.float32(((1., 0., 5.), (0., 1., 1.))), (360, 240))
        cases = (
            ("direct actor flow without yellow", translated, .30, {}, {}, "actor_flow_hold"),
            ("no yellow or actor flow", self.flash, .30, {}, {}, "short_window_expired"),
            ("grace expired", translated, .351, {}, {}, "short_window_expired"),
            ("movement without world coordinates", translated, .30, {"movement_active": True}, {}, "actor_flow_hold"),
            ("identity unresolved", translated, .30, {}, {"feature_identity_blocked": True}, "short_window_expired"),
        )
        for label, frame, age, input_state, overrides, reason in cases:
            with self.subTest(case=label):
                self.tracker.calibration_scope = None
                self.packet.pop("feature_identity_blocked", None)
                self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
                self.packet.update(observed=False, **overrides)
                self.world = None
                self.locator.process = Mock(wraps=self._process)
                result = self.tracker.update(frame, 10. + age, map_id="1", confirmed_map_id="1",
                                             stream_epoch=14, **input_state)
                self.assertEqual(result.estimate_diagnostic.reason, reason)
                self.assertIsNone(result.last_bbox)
                self.assertIsNone(result.predicted_feet)
                self.assertIsNone(result.patrol_stop_feet)
                self.assertIsNone(result.minimap_world_sample)
                self.assertIsNone(result.lost_stationary_owner)
                self.assertFalse(result.certified_stationary_world)
                if reason == "actor_flow_hold":
                    self.assertEqual(result.estimate_diagnostic.limit_s, .35)
                    self.assertEqual(result.prediction_source, "flow")
                    hint = self.locator.process.call_args.kwargs["actor_reacquire_feet"]
                    self.assertTrue(np.allclose(hint, (177., 140.), atol=.4))

    def test_moving_134px_world_drift_uses_flow_only_until_original_lock_expires(self):
        self.frame = np.pad(self.frame, ((0, 110), (0, 0), (0, 0)))
        translated = cv2.warpAffine(self.frame, np.float32(((1., 0., 9.), (0., 1., 2.))), (360, 350))
        self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
        self.packet.update(observed=False)
        self.world_prior.update(screen=(FEET[0] + 13.7, FEET[1] + 133.8))
        self.locator.process = Mock(wraps=self._process)

        for age in (.266, .34, .351):
            with self.subTest(age=age):
                self.world_prior["anchor_age"] = age
                result = self.tracker.update(translated, 10. + age, map_id="1", confirmed_map_id="1",
                                             stream_epoch=14, direction=1, movement_active=True)
                self.assertAlmostEqual(result.estimate_diagnostic.projection_delta_px, 134.5, places=1)
                self.assertEqual(result.estimate_diagnostic.world_blocker, "world_projection_drift")
                self.assertIsNone(result.bbox)
                self.assertIsNone(result.last_bbox)
                self.assertIsNone(result.predicted_feet)
                self.assertIsNone(result.patrol_stop_feet)
                self.assertIsNone(result.lost_stationary_owner)
                self.assertFalse(result.certified_stationary_world)
                self.assertEqual(self.tracker.last_lock, 10.)
                hint = self.locator.process.call_args.kwargs.get("actor_reacquire_feet")
                if age <= .35:
                    self.assertEqual(result.estimate_diagnostic.reason, "actor_flow_hold")
                    self.assertAlmostEqual(result.estimate_diagnostic.lock_age_s, age)
                    self.assertTrue(np.allclose(hint, (181., 141.), atol=.4))
                    self.assertIsNone(result.minimap_world_sample)
                else:
                    self.assertEqual(result.estimate_diagnostic.reason, "short_window_expired")
                    self.assertIsNone(hint)

    def test_single_yellow_hold_requires_stable_world_and_a_short_same_epoch_camera_gap(self):
        cases = (
            ("same world, briefly stale camera", {}, {}, "world_settling_hold"),
            ("camera epoch reset", {"flow_epoch": 8}, {}, "short_window_expired"),
            ("camera gap too late", {"flow_at": 10.02}, {}, "short_window_expired"),
            ("camera had shifted", {"flow_offset": (30., 0.)}, {}, "short_window_expired"),
            ("visible world displacement", {}, {"dx": 14.}, "short_window_expired"),
        )
        for label, camera, offsets, reason in cases:
            with self.subTest(case=label):
                self.tracker.calibration_scope = None
                self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
                result = self._certified_stationary_observation(
                    .30, camera_changes={"flow_at": 10.11, **camera}, **offsets)
                self.assertEqual(result.estimate_diagnostic.reason, reason)
                self.assertEqual(result.predicted_feet, FEET if reason == "world_settling_hold" else None)
                self.assertIsNone(result.patrol_stop_feet)
                self.assertFalse(result.certified_stationary_world)

    def test_world_settling_rejects_lost_world_changed_scope_or_active_motion(self):
        cases = (
            ("horizontal input", dict(direction=1, movement_active=True)),
            ("vertical input before displacement", dict(movement_active=True)),
            ("minimap still indicates motion", dict(context_changes={"horizontal_moving": True})),
            ("world unavailable", dict(world_available=False)),
            ("world timestamp stale", dict(context_changes={"observed_at": 10.20})),
            ("same-row displacement", dict(dx=15.)),
            ("layer edge", dict(dy=7.)),
            ("camera epoch changed", dict(camera_changes={"flow_epoch": 8})),
            ("camera moved sharply", dict(camera_dx=12.)),
            ("screen proposal left the near pose", dict(prior_changes={"screen": (208., 139.)})),
            ("world basis changed", dict(context_changes={"world_basis": ("changed",)})),
            ("map changed", dict(map_id="2")),
            ("capture epoch changed", dict(stream_epoch=15)),
            ("identity conflicting", dict(prior_changes={"conflicted": True})),
        )
        for name, arguments in cases:
            with self.subTest(case=name):
                self.tracker.calibration_scope = None
                self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
                rejected = self._world_settling_observation(.29, **arguments)
                self.assertNotEqual(rejected.estimate_diagnostic.reason, "world_settling_hold")
                self.assertIsNone(rejected.predicted_feet)
                self.assertIsNone(rejected.last_bbox)

    def test_moving_world_projection_requires_same_scope_fresh_camera_and_plausible_position(self):
        cases = (
            ("map changed", dict(map_id="2")),
            ("capture epoch changed", dict(stream_epoch=15)),
            ("world alignment changed", dict(context_changes={"world_basis": ("different",)})),
            ("camera reset", dict(camera_changes={"flow_epoch": 8})),
            ("flow stale", dict(camera_changes={"flow_at": 10.10})),
            ("flow not trusted", dict(camera_changes={"flow_valid": False})),
            ("weak camera flow", dict(camera_changes={"flow_quality": .3})),
            ("scale changed", dict(context_changes={"world_screen_scale": 1.2})),
            ("follow without flow", dict(prior_changes={"source": "map_follow"})),
            ("different visual anchor", dict(prior_changes={"anchor_age": .05})),
            ("projection disagreement", dict(prior_changes={"screen": (140., 139.)})),
            ("platform change", dict(dy=12.)),
            ("vertical input", dict(direction=0)),
            ("opposite travel", dict(dx=-48., camera_dx=0.)),
            ("opposite recent motion", dict(prior_changes={
                "recent_raw_world": ((10.20, (300., 300.)), (10.25, (290., 300.)), (10.30, (280., 300.))),
            })),
            ("unexplained world jump", dict(dx=125., camera_dx=-55.)),
            ("unexplained camera jump", dict(dx=70., camera_dx=120.)),
            ("old world sample", dict(context_changes={"observed_at": 10.25})),
            ("missing fresh world", dict(world_available=False)),
            ("missing recent history", dict(prior_changes={"recent_raw_world": ()})),
        )
        for label, arguments in cases:
            with self.subTest(case=label):
                self.tracker._clear_position()
                self.tracker.calibration_scope = None
                self.assertEqual(self._seed_world_screen_observation().bbox, BODY)
                result = self._moving_world_observation(.30, **arguments)
                self.assertIsNone(result.bbox)
                self.assertIsNone(result.last_bbox)
                self.assertIsNone(result.predicted_feet)
                self.assertNotEqual(result.estimate_diagnostic.reason, "moving_world_observation")

    def _certified_stationary_observation(self, age, *, prior_changes=None, **kwargs):
        now = 10. + age
        world = (200. + kwargs.get("dx", 2.), 300. + kwargs.get("dy", 0.))
        history = tuple((now - offset, world) for offset in (.15, .075, 0.))
        prior = dict(recent_raw_world=history, stationary=(True, True), yellow_moving=(False, False),
                     source="world_stationary")
        prior.update(prior_changes or {})
        context = {"horizontal_moving": False, **kwargs.pop("context_changes", {})}
        options = dict(dx=2., camera_dx=-1., direction=0, movement_active=False)
        options.update(kwargs)
        return self._moving_world_observation(
            age, prior_changes=prior, context_changes=context, **options)

    def test_certified_stationary_world_uses_current_sample_but_keeps_absolute_visual_age(self):
        self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
        for age in (.30, .65, 1.):
            with self.subTest(age=age):
                result = self._certified_stationary_observation(age)
                self.assertTrue(result.certified_stationary_world)
                self.assertTrue(result.extended_world_estimate)
                self.assertEqual(result.estimate_diagnostic.reason, "certified_stationary_world")
                self.assertEqual(result.estimate_diagnostic.world_blocker, "")
                self.assertEqual(result.estimate_diagnostic.stationary_blocker, "")
                self.assertEqual(result.estimate_diagnostic.stationarity_trace["confirmed_feet"], FEET)
                self.assertEqual(result.prediction_source, "world")
                self.assertEqual(result.predicted_feet, (FEET[0] + 1, FEET[1]))
                self.assertEqual(result.minimap_world_sample, (10. + age, 202., 300.))
                self.assertAlmostEqual(result.world_prediction_age_s, age)
                self.assertEqual(result.world_prediction_limit_s, 1.)
                self.assertEqual(result.patrol_stop_feet, result.predicted_feet)
                self.assertEqual(result.facing, "")
                self.assertIsNone(result.bbox)
                self.assertIsNone(result.feet)
                self.assertIsNone(result.lost_stationary_owner)
                self.assertEqual(self.tracker.last_lock, 10.)
        expired = self._certified_stationary_observation(1.01)
        self.assertFalse(expired.certified_stationary_world)
        self.assertIsNone(expired.world_prediction_age_s)
        self.assertIsNone(expired.minimap_world_sample)
        self.assertIsNone(expired.lost_stationary_owner)
        self.assertEqual(expired.estimate_diagnostic.reason, "moving_world_observation")
        self.assertEqual(expired.patrol_stop_feet, expired.predicted_feet)

    def test_certified_stationary_world_revokes_uncertain_pose_without_refreshing_anchor(self):
        cases = (
            ("movement command", dict(direction=1, movement_active=True)),
            ("vertical input before dot moves", dict(direction=0, movement_active=True)),
            ("vertical movement", dict(dy=7.)),
            ("world displacement", dict(dx=8., camera_dx=-1.)),
            ("camera discontinuity", dict(camera_changes={"flow_epoch": 8})),
            ("camera motion", dict(camera_dx=10.)),
            ("map changed", dict(map_id="2")),
            ("new capture epoch", dict(stream_epoch=15)),
            ("missing current world", dict(world_available=False)),
            ("insufficient stationary history", dict(prior_changes={"recent_raw_world": ()})),
            ("identity conflict", dict(prior_changes={"conflicted": True})),
        )
        for label, arguments in cases:
            with self.subTest(case=label):
                self.tracker.calibration_scope = None
                self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
                uncertain = self._certified_stationary_observation(.30, **arguments)
                self.assertFalse(uncertain.certified_stationary_world)
                self.assertIsNone(uncertain.world_prediction_age_s)
                self.assertIsNone(uncertain.lost_stationary_owner)
        # A late return to the same row cannot erase a real intervening move.
        self.tracker.calibration_scope = None
        self.assertEqual(self._seed_world_screen_observation(stationary=True).bbox, BODY)
        self._certified_stationary_observation(.12, direction=1, movement_active=True)
        without_visual = self._certified_stationary_observation(.55)
        self.assertFalse(without_visual.certified_stationary_world)
        self.assertIsNone(without_visual.world_prediction_age_s)

    def test_capture_not_new_holds_four_frames_without_renewing_world_or_crossing_scope(self):
        with patch("vision_module.standalone_role.time.monotonic", return_value=50.) as wall:
            self._configure_combat_jitter()
            self.packet["observed"] = True
            first = self.tracker.update(self.frame, 10., map_id="1", stream_epoch=1)
            self.assertEqual(first.bbox, BODY)
            anchor = self.tracker._stationary_world_anchor
            self.assertIsNotNone(anchor)
            for capture, received in ((10., 50.01), (9.99, 50.03), (10., 50.10), (10., 50.14)):
                wall.return_value = received
                held = self.tracker.update(self.flash, capture, map_id="1", stream_epoch=1)
                self.assertEqual(held.estimate_diagnostic.reason, "capture_not_new")
                self.assertEqual((held.prediction_source, held.last_bbox, held.predicted_feet), ("held", BODY, FEET))
                self.assertIsNone(held.bbox)
                self.assertIsNone(held.world_prediction_age_s)
                self.assertIsNone(held.lost_stationary_owner)
                self.assertIsNone(held.minimap_world_sample)
                self.assertEqual((self.tracker.last_capture, self.tracker.last_lock,
                                  self.tracker.last_capture_received), (10., 10., 50.))
                self.assertEqual(self.tracker._stationary_world_anchor, anchor)
            dropped = self.tracker.update(self.flash, 10., map_id="1", stream_epoch=1)
            self.assertEqual(dropped.estimate_diagnostic.reason, "capture_not_new")
            self.assertIsNone(dropped.last_bbox)
            self.packet["observed"] = False
            new_epoch = self.tracker.update(self.flash, 10., map_id="1", stream_epoch=2)
            self.assertIsNone(new_epoch.last_bbox)
            self.assertIsNone(new_epoch.predicted_feet)

    def test_moving_duplicate_retains_dated_anchors_until_fresh_capture(self):
        for movement in ({"direction": 1}, {"movement_active": True}):
            with self.subTest(movement=movement):
                with patch("vision_module.standalone_role.time.monotonic", return_value=50.) as wall:
                    self._configure_combat_jitter()
                    anchor = self.tracker._stationary_world_anchor
                    self.assertIsNotNone(anchor)
                    self.tracker._settling_world_anchor = anchor
                    wall.return_value = 50.04
                    held = self.tracker.update(self.flash, 9.99, map_id="1", **movement)
                    self.assertEqual(held.estimate_diagnostic.reason, "capture_not_new")
                    self.assertEqual((held.prediction_source, held.last_bbox, held.predicted_feet),
                                     ("held", BODY, FEET))
                    self.assertIsNone(held.bbox)
                    self.assertEqual(held.facing, "")
                    self.assertIsNone(held.world_prediction_age_s)
                    self.assertIsNone(held.lost_stationary_owner)
                    self.assertIsNone(held.minimap_world_sample)
                    self.assertIsNone(held.patrol_stop_feet)
                    self.assertIs(self.tracker._stationary_world_anchor, anchor)
                    self.assertIs(self.tracker._settling_world_anchor, anchor)
                    self.assertTrue(self.tracker._stationary_anchor_revoked)
                    self.assertEqual((self.tracker.last_capture, self.tracker.last_lock,
                                      self.tracker.last_capture_received), (10., 10., 50.))

                    wall.return_value = 50.06
                    self.packet["observed"] = True
                    confirmed = self.tracker.update(self.frame, 10.04, map_id="1")
                    self.assertEqual(confirmed.bbox, BODY)
                    self.assertEqual(self.tracker._stationary_world_anchor[2], 10.04)
                    self.assertFalse(self.tracker._stationary_anchor_revoked)

    def test_duplicate_grace_does_not_survive_real_time_stall(self):
        with patch("vision_module.standalone_role.time.monotonic", return_value=50.) as wall:
            self.tracker.update(self.frame, 10., map_id="1")
            wall.return_value = 50.151
            stale = self.tracker.update(self.flash, 10., map_id="1", movement_active=True)
        self.assertEqual(stale.estimate_diagnostic.reason, "capture_not_new")
        self.assertIsNone(stale.predicted_feet)

    def test_single_two_pixel_round_trip_holds_before_recovery_but_persistent_displacement_fails(self):
        for returns in (True, False):
            with self.subTest(returns=returns):
                self._configure_combat_jitter()
                lead = [(9.98, 0., 0.), (10.06, 0., 0.), (10.14, 0., 0.)]
                self.assertTrue(self._jitter_observation(10.14, lead).estimate_diagnostic.stationary_jitter)
                spike = [(10.22, 2., -2.)]
                provisional = self._jitter_observation(10.22, lead + spike)
                self.assertEqual((provisional.prediction_source, provisional.predicted_feet), ("held", FEET))
                self.assertEqual(provisional.estimate_diagnostic.reason, "minimap_outlier_pending")
                self.assertIsNone(provisional.world_prediction_age_s)
                self.assertIsNone(provisional.lost_stationary_owner)
                self.assertIsNone(provisional.minimap_world_sample)

                tail = [(10.26, 0., 0.) if returns else (10.26, 2., -2.)]
                recovered = self._jitter_observation(10.26, lead[1:] + spike + tail)
                if returns:
                    self.assertEqual(recovered.estimate_diagnostic.stationarity_trace["jitter_mode"],
                                     "isolated_outlier_recovered")
                    self.assertAlmostEqual(recovered.world_prediction_age_s, .26)
                    self.assertEqual(recovered.predicted_feet, FEET)
                else:
                    self.assertIsNone(recovered.world_prediction_age_s)
                    self.assertIsNone(recovered.lost_stationary_owner)
                    self.assertIsNone(recovered.predicted_feet)

    def test_active_tap_revokes_the_early_hold_for_an_isolated_minimap_outlier(self):
        self._configure_combat_jitter()
        lead = [(9.98, 0., 0.), (10.06, 0., 0.), (10.14, 0., 0.)]
        self.assertTrue(self._jitter_observation(10.14, lead).estimate_diagnostic.stationary_jitter)
        pending = self._jitter_observation(10.22, lead + [(10.22, 2., -2.)], movement_active=True)
        self.assertEqual(pending.estimate_diagnostic.reason, "minimap_excursion_pending")
        self.assertEqual(pending.estimate_diagnostic.stationarity_trace["jitter_mode"], "awaiting_outlier_return")
        self.assertIsNone(pending.predicted_feet)
        self.assertIsNone(pending.minimap_world_sample)
        self.assertIsNone(self.tracker._stationary_world_anchor)
        self.assertIsNone(self.tracker._settling_world_anchor)

    def test_short_window_and_soft_capture_gap_remain_eligible_with_strong_raw_proof(self):
        self._configure_combat_jitter()
        observation = self._jitter_observation(10.20, [(10.06, 0., 0.), (10.14, .4, 0.), (10.20, 0., 0.)])
        self.assertTrue(observation.estimate_diagnostic.stationary_jitter)
        observation = self._jitter_observation(10.34, [(10.14, .4, 0.), (10.20, 0., 0.), (10.34, 0., 0.)])
        self.assertTrue(observation.estimate_diagnostic.stationary_jitter)

    def test_confirmed_without_current_yellow_retains_recent_anchor_without_renewing_it(self):
        self.world = 0.
        self.world_context["horizontal_moving"] = False
        self.world_prior["camera_world"] = (28., 161.)
        self.tracker.update(self.frame, 10., map_id="1")
        first_anchor = self.tracker._stationary_world_anchor
        self.world = None
        self.tracker.update(self.frame, 10.09, map_id="1")
        self.assertEqual(self.tracker._stationary_world_anchor, first_anchor)
        self.assertEqual(first_anchor[2], 10.)
        self.tracker.update(self.frame, 10.24, map_id="1")
        self.assertIs(self.tracker._stationary_world_anchor, first_anchor)
        self.tracker.update(self.frame, 10.251, map_id="1")
        self.assertIsNone(self.tracker._stationary_world_anchor)

    def test_confirmed_non_subway_map_exposes_only_matching_current_minimap_sample(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _: {"map_id": 1}, close=Mock())
        self.world = 0.
        self.world_context["horizontal_moving"] = False
        self.packet["yellow"] = True
        first = self.tracker.update(self.frame, 10., map_id="1", confirmed_map_id="1")
        self.assertEqual(first.minimap_world_sample, (10., 200., 300.))
        wrong_map = self.tracker.update(self.frame, 10.02, map_id="1", confirmed_map_id="2")
        self.assertIsNone(wrong_map.minimap_world_sample)
        self.world = .02
        stale_yellow = self.tracker.update(self.frame, 10.10, map_id="1", confirmed_map_id="1")
        self.assertIsNone(stale_yellow.minimap_world_sample)

    def test_stationary_combat_extends_only_world_with_original_visual_age(self):
        self.tracker.update(self.frame, 10., map_id="1")
        self.packet["observed"] = False
        self.world = 0.
        self.world_context["horizontal_moving"] = False
        self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))
        for elapsed in (.24, .40, .549):
            result = self.tracker.update(
                self.flash, 10. + elapsed, map_id="1", stationary_symmetric_combat=True)
            self.assertEqual(result.prediction_source, "world")
            self.assertTrue(result.extended_world_estimate)
            self.assertEqual(result.estimate_diagnostic.reason, "world_prediction")
            self.assertEqual(result.estimate_diagnostic.limit_s, .55)
            self.assertAlmostEqual(result.estimate_diagnostic.lock_age_s, elapsed)
            self.assertAlmostEqual(result.world_prediction_age_s, elapsed)
            self.assertEqual(result.last_bbox, BODY)
            self.assertIsNone(result.bbox)
            self.assertEqual((result.facing, result.face_score, result.face_margin), ("", 0., 0.))
        expired = self.tracker.update(self.flash, 10.551, map_id="1", stationary_symmetric_combat=True)
        self.assertIsNone(expired.last_bbox)
        self.assertIsNone(expired.world_prediction_age_s)
        self.assertEqual(expired.estimate_diagnostic.reason, "world_window_expired")
        self.assertAlmostEqual(expired.estimate_diagnostic.lock_age_s, .551)

    def test_extended_estimate_stops_when_current_stationary_proof_or_permission_is_lost(self):
        cases = (
            (False, 0, 0., {}, {}, "short_window_expired", "stationary_lease_unavailable"),
            (True, 1, 0., {}, {}, "short_window_expired", "movement_input"),
            (True, 0, .02, {}, {}, "world_observation_not_current", "world_observation_not_current"),
            (True, 0, 0., {"horizontal_moving": True}, {}, "horizontal_motion_unverified",
             "horizontal_motion_unverified"),
            (True, 0, 0., {}, {"stationary": (True, False)}, "stationarity_unverified", "stationarity_unverified"),
            (True, 0, 0., {}, {"yellow_moving": (False, True)}, "minimap_motion_unverified",
             "minimap_motion_unverified"),
            (True, 0, 0., {}, {"anchor_age": .56}, "world_anchor_expired", ""),
            (True, 0, None, {}, {}, "minimap_world_unavailable", "world_observation_not_current"),
        )
        for case, (enabled, direction, freshness, context, prior, reason, stationary) in enumerate(cases):
            with self.subTest(enabled=enabled, direction=direction, freshness=freshness, context=context, prior=prior):
                self.tracker.calibration_scope = None
                self.packet["observed"] = True
                now = 10. + case
                self.tracker.update(self.frame, now, map_id="1")
                self.packet["observed"] = False
                self.world = freshness
                self.world_context = {"horizontal_moving": False, **context}
                self.world_prior = {"stationary": (True, True), "yellow_moving": (False, False), **prior}
                result = self.tracker.update(self.flash, now + .3, map_id="1", direction=direction,
                                             stationary_symmetric_combat=enabled)
                self.assertIsNone(result.last_bbox)
                self.assertIsNone(result.predicted_feet)
                self.assertEqual(result.estimate_diagnostic.reason, reason)
                self.assertEqual(result.estimate_diagnostic.stationary_blocker, stationary)
                self.assertEqual(result.estimate_diagnostic.limit_s, .55 if enabled and direction == 0 else .20)
                self.assertAlmostEqual(result.estimate_diagnostic.lock_age_s, .30)

    def test_directional_stationary_world_window_is_positional_only(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.world = 0.
        self.world_context["horizontal_moving"] = False
        self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))
        self.packet["yellow"] = True
        confirmed = self.tracker.update(self.frame, 10., map_id="1", confirmed_map_id="1")
        self.assertEqual(confirmed.bbox, BODY)
        self.packet["observed"] = False
        for age in (.24, .40, .549):
            observation = self.tracker.update(
                self.flash, 10. + age, map_id="1", confirmed_map_id="1", stationary_directional_combat=True)
            self.assertEqual(observation.prediction_source, "world")
            self.assertEqual(observation.last_bbox, BODY)
            self.assertIsNone(observation.bbox)
            self.assertIsNotNone(observation.minimap_world_sample)
            self.assertTrue(observation.extended_world_estimate)
            self.assertTrue(observation.directional_stationary_estimate)
            self.assertEqual(observation.estimate_diagnostic.limit_s, .55)
            self.assertIsNone(observation.world_prediction_age_s)
            self.assertIsNone(observation.lost_stationary_owner)
        expired = self.tracker.update(
            self.flash, 10.551, map_id="1", confirmed_map_id="1", stationary_directional_combat=True)
        self.assertEqual(expired.estimate_diagnostic.reason, "world_window_expired")
        self.assertIsNone(expired.predicted_feet)
        self.assertIsNone(expired.lost_stationary_owner)

    def test_directional_stationary_window_drops_invalid_proof(self):
        for case in ("permission revoked", "movement", "missing geometry", "wrong locked map",
                     "stale yellow", "horizontal unknown", "yellow moving", "unverified stationarity",
                     "camera drift", "identity conflict"):
            with self.subTest(case=case):
                self.tracker.calibration_scope = None
                self.tracker.locator = self.tracker.key = None
                self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
                self.packet = dict(name_loaded=True, observed=True, player_bbox=BODY, feet=FEET, yellow=True)
                self.world = 0.
                self.world_context = {"horizontal_moving": False}
                self.world_prior = {"stationary": (True, True), "yellow_moving": (False, False)}
                self.tracker.update(self.frame, 10., map_id="1", confirmed_map_id="1")
                self.packet["observed"] = False
                first = self.tracker.update(
                    self.flash, 10.24, map_id="1", confirmed_map_id="1", stationary_directional_combat=True)
                self.assertTrue(first.directional_stationary_estimate)
                if case == "missing geometry":
                    self.tracker.geometry.get = lambda _: None
                if case == "stale yellow":
                    self.world = .02
                if case == "horizontal unknown":
                    self.world_context["horizontal_moving"] = None
                if case == "yellow moving":
                    self.world_prior["yellow_moving"] = (False, True)
                if case == "unverified stationarity":
                    self.world_prior["stationary"] = (True, False)
                if case == "camera drift":
                    self.world_prior["screen"] = (FEET[0] + 22, FEET[1])
                if case == "identity conflict":
                    self.packet["conflicted"] = True
                observation = self.tracker.update(
                    self.flash, 10.36, map_id="1", confirmed_map_id="2" if case == "wrong locked map" else "1",
                    stationary_directional_combat=case != "permission revoked",
                    direction=1 if case == "movement" else 0)
                self.assertIsNone(observation.predicted_feet)
                self.assertIsNone(observation.lost_stationary_owner)
                self.assertFalse(observation.directional_stationary_estimate)
                if case != "identity conflict":
                    self.assertEqual(observation.estimate_diagnostic.limit_s, .20)

    def test_lost_stationary_owner_requires_continuous_current_world_proof(self):
        for interruption in ("none", "missing world", "movement", "drift", "capture gap"):
            with self.subTest(interruption=interruption):
                self.tracker.calibration_scope = None
                self.packet["observed"] = True
                self.world = 0.
                self.world_context = {"horizontal_moving": False}
                self.world_prior = {"stationary": (True, True), "yellow_moving": (False, False)}
                self.tracker.update(self.frame, 10., map_id="1")
                self.packet["observed"] = False
                self.tracker.update(self.flash, 10.17, map_id="1", stationary_symmetric_combat=True)
                if interruption != "capture gap":
                    self.world = None if interruption == "missing world" else 0.
                    if interruption == "drift":
                        self.world_context["world"] = (215., 300.)
                    self.tracker.update(self.flash, 10.34, map_id="1", stationary_symmetric_combat=True,
                                        direction=1 if interruption == "movement" else 0)
                self.world = 0.
                self.world_context.pop("world", None)
                self.tracker.update(self.flash, 10.51, map_id="1", stationary_symmetric_combat=True)
                lost = self.tracker.update(self.flash, 10.66, map_id="1", stationary_symmetric_combat=True)
                self.assertIsNone(lost.bbox)
                self.assertIsNone(lost.last_bbox)
                self.assertEqual(lost.estimate_diagnostic.reason, "world_window_expired")
                if interruption == "none":
                    owner_box, owner_age = lost.lost_stationary_owner
                    self.assertEqual(owner_box, (158, 78, 44, 64))
                    self.assertAlmostEqual(owner_age, .66)
                else:
                    self.assertIsNone(lost.lost_stationary_owner)
                self.tracker.update(self.flash, 10.84, map_id="1", stationary_symmetric_combat=True)
                expired = self.tracker.update(self.flash, 11.01, map_id="1", stationary_symmetric_combat=True)
                self.assertIsNone(expired.lost_stationary_owner)

    def _configure_combat_jitter(self, *, camera_x=28.):
        self.tracker.calibration_scope = None
        self.packet["observed"] = True
        self.world = 0.
        self.world_context = {"horizontal_moving": False, "steps": (16., 11.4)}
        self.world_prior = {"stationary": (False, True), "yellow_moving": (True, False),
                           "camera_world": (camera_x, 161.)}
        self.tracker.update(self.frame, 10., map_id="1")
        self.packet["observed"] = False

    def _jitter_observation(self, now, offsets, *, camera_x=28., screen=None, direction=0, combat=True,
                            confirmed_map_id=None, directional=False, movement_active=False):
        points = tuple((stamp, (200. + dx * 16., 300. + dy * 11.4)) for stamp, dx, dy in offsets)
        self.world_context["world"] = points[-1][1]
        wx, wy = points[-1][1]
        self.world_prior.update(recent_raw_world=points, camera_world=(camera_x, 161.),
                                screen=screen or (wx - camera_x, wy - 161.))
        return self.tracker.update(self.flash, now, map_id="1", direction=direction,
                                   stationary_symmetric_combat=combat and not directional,
                                   stationary_directional_combat=combat and directional,
                                   confirmed_map_id=confirmed_map_id, movement_active=movement_active)

    def test_projection_drift_keeps_dated_anchor_until_the_next_fresh_observation(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet.update(player_bbox=(BODY[0], FEET[1] - 54, BODY[2], 54), yellow=True)
        baseline = [(9.90, 0., 0.), (9.96, 0., 0.), (10., 0., 0.)]
        outlier = (10.031, -1., 4.)
        for recovery, combat in ((True, True), (True, False), (False, True)):
            with self.subTest(recovery=recovery, combat=combat):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                self.world_prior["anchor_age"] = .031
                suspect = self._jitter_observation(
                    10.031, [*baseline, outlier], screen=(FEET[0], FEET[1] + 50.1),
                    combat=False, confirmed_map_id="1")
                diagnosis = suspect.estimate_diagnostic
                self.assertEqual(diagnosis.reason, "world_projection_drift_pending")
                self.assertEqual(diagnosis.world_blocker, "world_projection_drift")
                self.assertAlmostEqual(diagnosis.projection_delta_px, 50.1)
                self.assertIs(self.tracker._stationary_world_anchor, anchor)
                self.assertIsNone(suspect.minimap_world_sample)
                self.assertIsNone(suspect.patrol_stop_feet)
                self.assertIsNone(suspect.world_prediction_age_s)
                self.assertIsNone(suspect.lost_stationary_owner)

                self.world_prior.update(anchor_age=.125, stationary=(True, True), yellow_moving=(False, False))
                next_offset = (10.125, 0., 0.) if recovery else (10.125, -1.5, 4.5)
                check = self._jitter_observation(
                    10.125, [*baseline, outlier, next_offset],
                    screen=(FEET[0], FEET[1] + (42.3 if recovery else 54.1)),
                    combat=combat, confirmed_map_id="1")
                diagnosis = check.estimate_diagnostic
                if recovery:
                    self.assertAlmostEqual(diagnosis.projection_delta_px, 42.3)
                    self.assertEqual(diagnosis.stationarity_trace["anchor_retained_reason"], "projection_drift_recovered")
                    self.assertEqual(check.prediction_source, "world")
                    self.assertEqual(check.predicted_feet, FEET if combat else (FEET[0], FEET[1] + 42.3))
                    self.assertEqual(self.tracker._stationary_world_anchor[:2], anchor[:2])
                else:
                    self.assertEqual(diagnosis.world_blocker, "world_projection_drift")
                    self.assertIsNone(check.minimap_world_sample)
                    self.assertIsNone(check.patrol_stop_feet)
                    self.assertIsNone(self.tracker._stationary_world_anchor)
                self.assertEqual(self.tracker.last_lock, 10.)

    def test_unresolved_minimap_excursion_holds_only_last_confirmed_pose(self):
        confirmed_box = (694, 508, 54, 68)
        confirmed_feet = (721, 576)
        raw_feet = (704.8517962709217, 544.5248633426226)
        self.frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.flash = self.frame.copy()
        self.packet.update(player_bbox=confirmed_box, feet=confirmed_feet, yellow=True)
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        # Frame 13029 logs the boxes and history timing, but not the raw batch.
        # Reconstruct an isolated excursion with the recorded timing and offset.
        offsets = [(9.946, 0., 0.), (10., 0., 0.), (10.041, 0., 0.), (10.071, 0., 0.), (10.18, -2., -2.)]
        for kind, options in (("stationary", {}), ("active tap", {"movement_active": True}),
                              ("camera drift", {"camera_x": 10.})):
            with self.subTest(kind=kind):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                self.world = None
                self.packet["observed"] = True
                self.tracker.update(self.frame, 10.055, map_id="1")
                self.assertIs(self.tracker._stationary_world_anchor, anchor)
                self.packet["observed"] = False
                self.world = 0.
                self.world_prior.update(stationary=(True, True), yellow_moving=(False, False), anchor_age=.125)

                pending = self._jitter_observation(10.18, offsets, screen=raw_feet,
                                                   confirmed_map_id="1", **options)
                self.assertEqual(pending.estimate_diagnostic.reason, "minimap_excursion_pending")
                self.assertAlmostEqual(pending.estimate_diagnostic.lock_age_s, .125)
                self.assertEqual(pending.estimate_diagnostic.stationarity_trace["raw_projected_feet"], raw_feet)
                self.assertIsNone(pending.bbox)
                self.assertIsNone(pending.world_prediction_age_s)
                self.assertIsNone(pending.lost_stationary_owner)
                self.assertIsNone(pending.minimap_world_sample)

                if kind == "stationary":
                    self.assertEqual((pending.prediction_source, pending.last_bbox, pending.predicted_feet),
                                     ("held", confirmed_box, confirmed_feet))
                    self.assertIs(self.tracker._stationary_world_anchor, anchor)
                else:
                    self.assertIsNone(pending.predicted_feet)
                    self.assertIsNone(self.tracker._stationary_world_anchor)
                    self.assertIsNone(self.tracker._settling_world_anchor)

                self.packet["observed"] = True
                self.world_context["world"] = (200., 300.)
                confirmed = self.tracker.update(self.frame, 10.21, map_id="1", confirmed_map_id="1")
                self.assertEqual(confirmed.bbox, confirmed_box)
                self.assertEqual(confirmed.minimap_world_sample, (10.21, 200., 300.))

    def test_recent_minimap_excursion_uses_only_the_short_visual_fallback(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet["yellow"] = True
        cases = (
            ("flash at 94 ms", .094, .6, True, False, "held", FEET),
            ("box at 31 ms", .031, 8.2, False, False, "", None),
            ("flow", .094, .6, False, False, "flow", (174, 141)),
            ("active tap", .094, .6, True, True, "", None),
        )
        for case, age, shift, flash, moving, source, feet in cases:
            with self.subTest(case=case):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                self.tracker._settling_world_anchor = anchor
                now = 10. + age
                # The live trace records the current dot and the elapsed age.
                # Two preceding excursions reproduce the history rejection.
                offsets = [(now - .18, 0., 0.), (now - .12, 2., 0.),
                           (now - .06, 2., 0.), (now, 0., 0.)]
                self.world_prior["anchor_age"] = age
                with (patch.object(self.tracker, "_white_flash", return_value=flash),
                      patch("vision_module.standalone_role.predict_actor_feet", return_value=feet)):
                    provisional = self._jitter_observation(
                        now, offsets, screen=(FEET[0] + shift, FEET[1]),
                        confirmed_map_id="1", movement_active=moving)

                diagnostic = provisional.estimate_diagnostic
                self.assertEqual(diagnostic.reason, "minimap_excursion_pending")
                self.assertEqual(diagnostic.stationarity_trace["jitter_reject_reason"], "minimap_excursion")
                self.assertEqual(diagnostic.minimap_delta_px, (0., 0.))
                self.assertAlmostEqual(diagnostic.projection_delta_px, shift)
                self.assertAlmostEqual(diagnostic.lock_age_s, age)
                if not moving:
                    self.assertEqual(diagnostic.limit_s, .20)
                self.assertEqual((provisional.prediction_source, provisional.last_bbox, provisional.predicted_feet),
                                 (source, None if moving else BODY, feet))
                self.assertIsNone(provisional.bbox)
                self.assertIsNone(provisional.world_prediction_age_s)
                self.assertIsNone(provisional.lost_stationary_owner)
                self.assertIsNone(provisional.minimap_world_sample)
                self.assertIsNone(provisional.patrol_stop_feet)
                if moving:
                    self.assertIsNone(self.tracker._stationary_world_anchor)
                    self.assertEqual(diagnostic.stationarity_trace["anchor_clear_reason"], "excursion_clear")
                else:
                    self.assertIs(self.tracker._stationary_world_anchor, anchor)
                    self.assertEqual(diagnostic.stationarity_trace["anchor_retained_reason"], "excursion_returned")
                self.assertIsNone(self.tracker._settling_world_anchor)
                self.assertEqual(self.tracker.last_lock, 10.)

                self.packet["observed"] = True
                confirmed = self.tracker.update(self.frame, now + .03, map_id="1", confirmed_map_id="1")
                self.assertEqual((confirmed.bbox, confirmed.feet), (BODY, FEET))
                self.assertEqual(confirmed.minimap_world_sample, (now + .03, 200., 300.))

    def test_returned_excursion_rechecks_the_anchor_before_using_world_position(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet["yellow"] = True
        for shift in (6.3, 145.4):
            with self.subTest(shift=shift):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                self.world_prior["anchor_age"] = .047
                with patch.object(self.tracker, "_white_flash", return_value=True):
                    first = self._jitter_observation(
                        10.047, [(9.88, 0., 0.), (9.92, 2., 0.), (9.967, 2., 0.), (10.047, 0., 0.)],
                        screen=(FEET[0] + 6.3, FEET[1]), confirmed_map_id="1")
                self.assertEqual(first.estimate_diagnostic.reason, "minimap_excursion_pending")
                self.assertEqual(first.prediction_source, "held")
                self.assertIs(self.tracker._stationary_world_anchor, anchor)
                self.assertIsNone(first.world_prediction_age_s)
                self.assertIsNone(first.minimap_world_sample)
                self.assertIsNone(first.patrol_stop_feet)
                self.assertIsNone(first.lost_stationary_owner)

                self.world_prior.update(anchor_age=.234, yellow_moving=(False, False))
                # Old outliers are now outside the history window. For the bad fit,
                # move the camera term as well as the raw prior point.
                camera_x = 28. + (145.4 if shift > 100. else 0.)
                next_observation = self._jitter_observation(
                    10.234, [(10.047, 0., 0.), (10.13, 0., 0.), (10.234, 0., 0.)],
                    camera_x=camera_x, screen=(FEET[0] - shift, FEET[1]), confirmed_map_id="1")
                diagnostic = next_observation.estimate_diagnostic
                self.assertEqual(diagnostic.minimap_delta_px, (0., 0.))
                if shift > 100.:
                    self.assertEqual(diagnostic.reason, "world_projection_drift_pending")
                    self.assertAlmostEqual(diagnostic.projection_delta_px, 145.4)
                    self.assertIsNone(next_observation.predicted_feet)
                    self.assertIsNone(next_observation.lost_stationary_owner)
                    self.assertIs(self.tracker._stationary_world_anchor, anchor)
                    self.world_prior["anchor_age"] = .281
                    repeated = self._jitter_observation(
                        10.281, [(10.047, 0., 0.), (10.13, 0., 0.), (10.234, 0., 0.), (10.281, 0., 0.)],
                        camera_x=camera_x, screen=(FEET[0] - shift, FEET[1]), confirmed_map_id="1")
                    self.assertEqual(repeated.estimate_diagnostic.reason, "world_projection_drift")
                    self.assertIsNone(self.tracker._stationary_world_anchor)
                else:
                    self.assertEqual(next_observation.prediction_source, "world")
                    self.assertEqual(next_observation.predicted_feet, FEET)
                    self.assertTrue(diagnostic.stationary_jitter)

    def test_short_minimap_excursion_tolerates_logged_dot_jumps_without_world_proof(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet["yellow"] = True
        cases = (
            (.187, (-2., 1.), 7.5, True),
            (.125, (2., -1.), 23.4, True),
            (.031, (-2., 1.), 19., True),
            (.125, (2., 2.), 23.4, False),
            (.125, (3., 1.), 23.4, False),
            (.156, (-2., 0.), 33., True),
            (.156, (-2., 0.), 34.1, False),
        )
        for age, dot, shift, accepted in cases:
            with self.subTest(age=age, dot=dot, shift=shift):
                self._configure_combat_jitter()
                now = 10. + age
                self.world_prior["anchor_age"] = age
                offsets = [(now - .18, 0., 0.), (now - .12, 2., 0.),
                           (now - .06, 2., 0.), (now, *dot)]
                with patch.object(self.tracker, "_white_flash", return_value=True):
                    observation = self._jitter_observation(
                        now, offsets, screen=(FEET[0] + shift, FEET[1]), confirmed_map_id="1")

                diagnostic = observation.estimate_diagnostic
                self.assertEqual(diagnostic.reason, "minimap_excursion_pending")
                self.assertEqual(diagnostic.stationarity_trace["jitter_reject_reason"], "minimap_excursion")
                self.assertAlmostEqual(diagnostic.projection_delta_px, shift)
                if accepted:
                    self.assertEqual(diagnostic.limit_s, .20)
                    self.assertEqual((observation.prediction_source, observation.last_bbox, observation.predicted_feet),
                                     ("held", BODY, FEET))
                else:
                    self.assertIsNone(observation.last_bbox)
                    self.assertIsNone(observation.predicted_feet)
                self.assertIsNone(observation.bbox)
                self.assertIsNone(observation.minimap_world_sample)
                self.assertIsNone(observation.world_prediction_age_s)
                self.assertIsNone(observation.lost_stationary_owner)
                self.assertIsNone(self.tracker._stationary_world_anchor)
                self.assertIsNone(self.tracker._settling_world_anchor)
                self.assertEqual(self.tracker.last_lock, 10.)

    def test_minimap_excursion_cannot_restore_the_short_fallback_at_516_ms(self):
        self._configure_combat_jitter()
        earlier = self._jitter_observation(
            10.35, [(10.19, 0., 0.), (10.27, 0., 0.), (10.35, 0., 0.)])
        self.assertEqual(earlier.prediction_source, "world")
        self.assertEqual(self.tracker._stationary_world_anchor[2], 10.35)

        pending = self._jitter_observation(
            10.516, [(10.35, 0., 0.), (10.406, 2., 0.), (10.46, 2., 0.), (10.516, 0., 0.)])
        self.assertEqual(pending.estimate_diagnostic.reason, "minimap_excursion_pending")
        self.assertAlmostEqual(pending.estimate_diagnostic.lock_age_s, .516)
        self.assertIsNone(pending.last_bbox)
        self.assertIsNone(pending.predicted_feet)
        self.assertIsNone(pending.world_prediction_age_s)
        self.assertIsNone(pending.lost_stationary_owner)
        self.assertIsNone(self.tracker._stationary_world_anchor)
        self.assertIsNone(self.tracker._settling_world_anchor)

    def test_directional_jitter_holds_the_dated_pose_without_publishing_world_evidence(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet["yellow"] = True
        self._configure_combat_jitter()
        anchor = self.tracker._stationary_world_anchor
        cases = (
            (10.14, [(10.04, 0., 0.), (10.14, 2., 1.)], 26.4, (True, False)),
            (10.31, [(10.23, 0., 0.), (10.31, .2, 0.)], 10.6, (False, False)),
            (10.549, [(10.48, 0., 0.), (10.549, .2, 0.)], 10.6, (False, False)),
        )
        for stamp, offsets, projection, moving in cases:
            self.world_prior["yellow_moving"] = moving
            hold = self._jitter_observation(stamp, offsets, screen=(FEET[0] + projection, FEET[1]),
                                            confirmed_map_id="1", directional=True)
            self.assertEqual(hold.estimate_diagnostic.reason, "stationary_anchor_hold")
            self.assertEqual(hold.estimate_diagnostic.limit_s, .55)
            self.assertEqual((hold.prediction_source, hold.last_bbox, hold.predicted_feet), ("held", BODY, FEET))
            self.assertTrue(hold.directional_stationary_estimate)
            self.assertIsNone(hold.world_prediction_age_s)
            self.assertIsNone(hold.lost_stationary_owner)
            self.assertIsNone(hold.minimap_world_sample)
            self.assertIs(self.tracker._stationary_world_anchor, anchor)
        expired = self._jitter_observation(10.551, [(10.551, .2, 0.)], confirmed_map_id="1", directional=True)
        self.assertIsNone(expired.predicted_feet)
        self.assertIsNone(expired.lost_stationary_owner)
        self.assertIsNone(self.tracker._stationary_world_anchor)

    def test_coherent_vertical_displacement_revokes_both_combat_anchors(self):
        for directional in (False, True):
            with self.subTest(directional=directional):
                self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
                self.packet["yellow"] = True
                self._configure_combat_jitter()
                self.world_prior["yellow_moving"] = (False, True)
                offsets = [(10.12, 0., 0.), (10.19, 0., .4), (10.25, 0., .9)]
                displaced = self._jitter_observation(10.25, offsets, confirmed_map_id="1", directional=directional)
                self.assertEqual(displaced.estimate_diagnostic.stationary_blocker, "minimap_vertical_motion")
                self.assertIsNone(displaced.predicted_feet)
                self.assertIsNone(displaced.lost_stationary_owner)
                self.assertIsNone(self.tracker._stationary_world_anchor)
                self.assertIsNone(self.tracker._settling_world_anchor)

    def test_directional_jitter_cannot_restore_a_pose_revoked_by_movement(self):
        self.tracker.geometry = SimpleNamespace(get=lambda _, data={"map_id": 1}: data, close=Mock())
        self.packet["yellow"] = True
        self._configure_combat_jitter()
        self._jitter_observation(10.22, [(10.22, 0., 0.)], direction=1, confirmed_map_id="1", directional=True)
        self.assertIsNone(self.tracker._stationary_world_anchor)
        self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))
        unconfirmed = self._jitter_observation(10.33, [(10.33, 0., 0.)], confirmed_map_id="1", directional=True)
        self.assertEqual(unconfirmed.estimate_diagnostic.stationary_blocker, "directional_stationary_anchor_unavailable")
        self.assertIsNone(unconfirmed.predicted_feet)
        self.assertFalse(unconfirmed.directional_stationary_estimate)
        self.packet["observed"] = True
        confirmed = self.tracker.update(self.frame, 10.36, map_id="1", confirmed_map_id="1")
        self.assertEqual(confirmed.bbox, BODY)
        self.packet["observed"] = False
        restored = self._jitter_observation(10.61, [(10.61, 0., 0.)], confirmed_map_id="1", directional=True)
        self.assertTrue(restored.directional_stationary_estimate)
        self.assertEqual(restored.predicted_feet, FEET)

    def test_combat_jitter_tolerance_keeps_position_anchored_through_both_windows(self):
        camera_x = 51.
        self._configure_combat_jitter(camera_x=camera_x)
        history = [(9.80, .9, 0), (9.86, 0, .6), (9.92, -.9, 0), (10., 0, 0)]
        for index in range(1, 18):
            stamp = 10. + index * .06
            dx, dy = ((1.35, .9), (0., 0.), (-1.35, -.9), (0., 0.))[(index - 1) % 4]
            history.append((stamp, dx, dy))
            recent = [item for item in history if stamp - item[0] <= .25]
            result = self._jitter_observation(stamp, recent, camera_x=camera_x)
            if index == 17:
                self.assertIsNone(result.last_bbox)
                self.assertIsNone(result.lost_stationary_owner)
                continue
            self.assertTrue(result.estimate_diagnostic.stationary_jitter)
            self.assertAlmostEqual(result.estimate_diagnostic.minimap_delta_px[0], dx)
            if stamp <= 10.85:
                self.assertEqual(result.predicted_feet, FEET)
                self.assertEqual(result.world_prediction_limit_s, STATIONARY_WORLD_JITTER_MAX_AGE)
                self.assertAlmostEqual(result.world_prediction_age_s, index * .06)
            else:
                self.assertIsNone(result.last_bbox)
                self.assertEqual(result.lost_stationary_owner[0], BODY)
                self.assertAlmostEqual(result.lost_stationary_owner[1], stamp - 10.)

    def test_transient_stationarity_blocker_keeps_pose_without_renewing_evidence(self):
        geometry = {"map_id": 1}
        self.tracker.geometry = SimpleNamespace(get=lambda _: geometry, close=Mock())
        self.packet["yellow"] = True
        self._configure_combat_jitter()
        anchor = self.tracker._stationary_world_anchor
        self.assertIsNotNone(anchor)
        for stamp in (10.22, 10.30, 10.42, 10.54):
            if stamp >= 10.30:
                self.world_prior.update(yellow_moving=(False, False), stationary=(False, True))
            hold = self._jitter_observation(stamp, [(stamp, .2, 0.)], confirmed_map_id="1")
            self.assertEqual(hold.estimate_diagnostic.reason, "stationary_anchor_hold")
            self.assertIn(hold.estimate_diagnostic.stationary_blocker,
                          ("minimap_motion_unverified", "stationarity_unverified"))
            self.assertEqual((hold.prediction_source, hold.last_bbox, hold.predicted_feet), ("held", BODY, FEET))
            self.assertIsNone(hold.world_prediction_age_s)
            self.assertIsNone(hold.lost_stationary_owner)
            self.assertIsNone(hold.minimap_world_sample)
            self.assertIs(self.tracker._stationary_world_anchor, anchor)
        expired = self._jitter_observation(10.551, [(10.551, .2, 0.)])
        self.assertIsNone(expired.predicted_feet)
        self.assertIsNone(expired.lost_stationary_owner)

    def test_combat_keeps_confirmed_pose_through_an_unsettled_minimap_nudge(self):
        for sign in (1., -1.):
            with self.subTest(side=sign):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                offsets = [(10.03, 0., 0.), (10.09, 0., 0.), (10.15, 0., 0.),
                           (10.18, sign * 1.13, -.02)]
                self._jitter_observation(10.18, offsets, camera_x=28. + sign * 10.,
                                         screen=(FEET[0] + sign * 1.3, FEET[1]))
                self.assertIs(self.tracker._stationary_world_anchor, anchor)
                offsets.append((10.235, sign * 1.13, -.02))
                hold = self._jitter_observation(10.235, offsets, camera_x=28. + sign * 10.,
                                                screen=(FEET[0] + sign * 9.2, FEET[1]))
                self.assertEqual(hold.estimate_diagnostic.reason, "stationary_anchor_hold")
                self.assertEqual(hold.estimate_diagnostic.stationarity_trace["jitter_mode"], "awaiting_settle")
                self.assertEqual((hold.prediction_source, hold.last_bbox, hold.predicted_feet), ("held", BODY, FEET))
                self.assertIsNone(hold.world_prediction_age_s)
                self.assertIsNone(hold.lost_stationary_owner)
                self.assertIsNone(hold.minimap_world_sample)
                self.assertIs(self.tracker._stationary_world_anchor, anchor)

    def test_two_vertical_quantization_samples_hold_but_sustained_deviation_does_not(self):
        self._configure_combat_jitter()
        anchor = self.tracker._stationary_world_anchor
        offsets = [(10.03, 0., 0.), (10.09, 0., 0.), (10.15, 0., 0.), (10.225, 0., 1.)]
        hold = self._jitter_observation(10.225, offsets, screen=(FEET[0] + 4., FEET[1] + 7.))
        self.assertEqual(hold.estimate_diagnostic.reason, "stationary_anchor_hold")
        self.assertEqual(hold.predicted_feet, FEET)
        self.assertIsNone(hold.world_prediction_age_s)
        self.assertIsNone(hold.lost_stationary_owner)
        self.assertIs(self.tracker._stationary_world_anchor, anchor)

        offsets.append((10.25, 0., 1.))
        repeated = self._jitter_observation(10.25, offsets, screen=(FEET[0] + 4., FEET[1] + 7.))
        self.assertEqual(repeated.estimate_diagnostic.reason, "stationary_anchor_hold")
        self.assertEqual(repeated.predicted_feet, FEET)
        self.assertIsNone(repeated.lost_stationary_owner)
        self.assertIs(self.tracker._stationary_world_anchor, anchor)

        offsets.append((10.28, 0., 1.))
        lost = self._jitter_observation(10.28, offsets, screen=(FEET[0] + 4., FEET[1] + 7.))
        self.assertEqual(lost.estimate_diagnostic.reason, "minimap_motion_unverified")
        self.assertIsNone(lost.predicted_feet)
        self.assertIsNone(lost.lost_stationary_owner)
        self.assertIs(self.tracker._stationary_world_anchor, anchor)

    def test_raw_projection_above_proof_limit_keeps_the_original_anchor(self):
        for blocked, dx, dy in ((True, 2., 1.), (False, -2., -2.)):
            with self.subTest(blocked=blocked, dx=dx, dy=dy):
                self._configure_combat_jitter()
                anchor = self.tracker._stationary_world_anchor
                if not blocked:
                    self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))

                offsets = [(10.04, 0., 0.), (10.14, dx, dy)]
                first = self._jitter_observation(10.14, offsets, screen=(FEET[0] + 26.4, FEET[1]))
                self.assertEqual(first.estimate_diagnostic.reason, "stationary_anchor_hold")
                self.assertEqual(first.predicted_feet, FEET)
                self.assertIsNone(first.world_prediction_age_s)
                self.assertIsNone(first.lost_stationary_owner)
                self.assertIs(self.tracker._stationary_world_anchor, anchor)

                later = self._jitter_observation(10.24, [(10.17, 0., 0.), (10.24, 0., 1.)],
                                                 screen=(FEET[0] + 26.4, FEET[1]))
                self.assertEqual(later.estimate_diagnostic.reason, "stationary_anchor_hold")
                self.assertIsNone(later.lost_stationary_owner)
                self.assertIs(self.tracker._stationary_world_anchor, anchor)

    def test_retained_anchor_requires_new_world_proof_to_supply_lost_position(self):
        self._configure_combat_jitter()
        anchor = self.tracker._stationary_world_anchor
        for stamp in (10.22, 10.34, 10.48):
            result = self._jitter_observation(stamp, [(stamp - .08, 0., 0.), (stamp, 0., 1.)],
                                              screen=(FEET[0] + 26.4, FEET[1]))
            self.assertEqual(result.estimate_diagnostic.reason, "stationary_anchor_hold")
            self.assertIsNone(result.world_prediction_age_s)
            self.assertIsNone(result.lost_stationary_owner)
            self.assertIs(self.tracker._stationary_world_anchor, anchor)

        firm = self._jitter_observation(10.52, [(10.37, 0., 0.), (10.44, 0., 0.), (10.52, 0., 0.)])
        self.assertEqual(firm.prediction_source, "world")
        self.assertTrue(firm.estimate_diagnostic.stationary_jitter)
        self.assertEqual(self.tracker._stationary_world_anchor[2], 10.52)
        self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))
        lost = self._jitter_observation(10.56, [(10.56, 0., 0.)])
        self.assertIsNone(lost.last_bbox)
        self.assertEqual(lost.estimate_diagnostic.reason, "world_window_expired")
        self.assertEqual(lost.lost_stationary_owner[0], BODY)
        self.assertAlmostEqual(lost.lost_stationary_owner[1], .56)

    def test_transient_stationarity_hold_yields_to_freshly_verified_world_projection(self):
        self._configure_combat_jitter()
        hold = self._jitter_observation(10.22, [(10.22, .2, 0.)])
        self.assertEqual(hold.estimate_diagnostic.reason, "stationary_anchor_hold")
        current = self._jitter_observation(10.31, [(10.12, .1, 0.), (10.22, .2, 0.), (10.31, .1, 0.)])
        self.assertEqual(current.prediction_source, "world")
        self.assertIsNotNone(current.world_prediction_age_s)
        self.assertEqual(self.tracker._stationary_world_anchor[2], 10.31)

    def test_combat_nudge_waits_for_settled_samples_then_keeps_both_age_limits(self):
        self._configure_combat_jitter()
        history = [(9.82, 0., 0.), (9.88, 0., 0.), (9.94, 0., 0.), (10., 0., 0.)]
        for index in range(1, 18):
            stamp = 10. + index * .06
            history.append((stamp, min(index * .15, .75), 0.))
            recent = [row for row in history if 0 <= stamp - row[0] <= .25]
            if index == 4:
                # The older per-axis gate can call a small nudge stationary
                # before the latest measured trajectory has actually settled.
                self.world_prior.update(stationary=(True, True), yellow_moving=(False, False))
            result = self._jitter_observation(stamp, recent)
            trace = result.estimate_diagnostic.stationarity_trace
            if 4 <= index <= 6:
                self.assertEqual(trace["jitter_mode"], "awaiting_settle")
                self.assertIsNone(result.world_prediction_age_s)
                self.assertIsNone(result.lost_stationary_owner)
            elif 7 <= index <= 14:
                self.assertEqual(trace["jitter_mode"], "settled_nudge")
                self.assertEqual(result.predicted_feet, (184., 139.))
                self.assertAlmostEqual(result.world_prediction_age_s, index * .06)
                self.assertTrue(result.extended_world_estimate)
            elif 15 <= index <= 16:
                self.assertIsNone(result.last_bbox)
                self.assertEqual(result.estimate_diagnostic.reason, "world_window_expired")
                owner_box, owner_age = result.lost_stationary_owner
                self.assertEqual(owner_box, (162, 75, 44, 64))
                self.assertAlmostEqual(owner_age, index * .06)
            elif index == 17:
                self.assertIsNone(result.lost_stationary_owner)

    def test_pending_combat_nudge_never_turns_into_a_proof_after_interruption(self):
        cases = (
            ("still moving", .15, 0., 28., {}, 10.48),
            ("different height", 0., .35, 28., {}, 10.48),
            ("outside horizontal envelope", .85, 0., 28., {}, 10.48),
            ("screen displacement", 0., 0., 12., {}, 10.48),
            ("input", 0., 0., 28., {"direction": 1}, 10.48),
            ("combat ended", 0., 0., 28., {"combat": False}, 10.48),
            ("stale anchor", 0., 0., 28., {}, 10.74),
        )
        for kind, extra_x, dy, camera_x, options, stamp in cases:
            with self.subTest(kind=kind):
                self._configure_combat_jitter()
                offsets = [(10.03, 0., 0.), (10.09, .2, 0.), (10.15, .4, 0.), (10.24, .7, 0.)]
                pending = self._jitter_observation(10.24, offsets)
                self.assertEqual(pending.estimate_diagnostic.stationarity_trace["jitter_mode"],
                                 "awaiting_settle")
                recent = [(stamp - .22, .7, dy), (stamp - .16, .7, dy),
                          (stamp - .08, .7, dy), (stamp, .7 + extra_x, dy)]
                result = self._jitter_observation(stamp, recent, camera_x=camera_x, **options)
                self.assertIsNone(result.world_prediction_age_s)
                self.assertIsNone(result.lost_stationary_owner)
                self.assertFalse(result.estimate_diagnostic.stationary_jitter)

    def test_combat_jitter_rejects_drift_stale_samples_and_invalid_projection(self):
        cases = (
            ("monotonic", (0., .4, .8, 1.2), {}, "minimap_motion_unverified"),
            ("persistent offset", (0., .4, 1.2, 1.2), {}, "minimap_motion_unverified"),
            ("outside envelope", (0., 1.6, 0., -.9), {}, "minimap_excursion_pending"),
            ("actual camera movement", (0., 1., 0., .9), {"camera_x": 5.}, "minimap_motion_unverified"),
            ("hard frame boundary", (0., 1., 0., .9), {"screen": (-1., 139.)}, "world_screen_out_of_frame"),
            ("movement key", (0., 1., 0., .9), {"direction": 1}, "short_window_expired"),
            ("non-combat", (0., 1., 0., .9), {"combat": False}, "short_window_expired"),
            ("sample gap", (0., 1., 0., .9), {}, "minimap_motion_unverified"),
        )
        for kind, offsets, options, reason in cases:
            with self.subTest(kind=kind):
                self._configure_combat_jitter()
                self.world_prior.update(yellow_moving=(False, False), stationary=(True, True))
                self._jitter_observation(10.12, [(10.12, 0., 0.)])
                self.world_prior.update(yellow_moving=(True, False), stationary=(False, True))
                times = (10.04, 10.21, 10.27, 10.30) if kind == "sample gap" else (10.08, 10.14, 10.22, 10.30)
                lost = self._jitter_observation(10.30, [(t, dx, 0.) for t, dx in zip(times, offsets)], **options)
                self.assertEqual(lost.estimate_diagnostic.reason, reason)
                self.assertFalse(lost.estimate_diagnostic.stationary_jitter)
                self.assertIsNone(lost.last_bbox)
                self.assertIsNone(lost.lost_stationary_owner)

    def test_stationarity_trace_separates_raw_and_applied_projection(self):
        now = 10.062
        short_history = [(now, 0., 0.)]
        complete_history = [(now - .2, 0., 0.), (now - .1, 0., 0.), (now, 0., 0.)]
        raw_feet = (181.1, FEET[1])
        cases = (
            (short_history, 28., "history_too_short", None, None, raw_feet, 0),
            (complete_history, 28., None, FEET, 0., FEET, 0),
            (complete_history, 11., "jitter_projection_drift", (189., FEET[1]), 17., raw_feet, 0),
            (complete_history, 28., "not_attempted", None, None, raw_feet, 1),
        )
        for history, camera_x, rejected, candidate, corrected_delta, applied, direction in cases:
            with self.subTest(rejected=rejected, direction=direction):
                self._configure_combat_jitter()
                self.world_prior.update(stationary=(True, False), stationary_age_s=(.4, .06),
                                        yellow_moving=(False, False))
                result = self._jitter_observation(
                    now, history, camera_x=camera_x, screen=raw_feet, direction=direction)
                diagnostic = result.estimate_diagnostic
                trace = diagnostic.stationarity_trace
                self.assertAlmostEqual(diagnostic.projection_delta_px, 9.1)
                self.assertEqual(trace["raw_projected_feet"], raw_feet)
                self.assertEqual(trace["jitter_projected_feet"], candidate)
                self.assertEqual(trace["jitter_projection_delta_px"], corrected_delta)
                self.assertEqual(trace["jitter_reject_reason"], rejected)
                self.assertEqual(trace["applied_projected_feet"], applied)
                self.assertEqual(result.predicted_feet, applied)
                self.assertEqual(trace["confirmed_feet"], FEET)
                self.assertEqual(trace["confirmed_bbox"], BODY)
                self.assertEqual(trace["stationary_axes"], (True, False))
                self.assertEqual(trace["stationary_age_s"], (.4, .06))
                self.assertEqual(trace["yellow_moving_axes"], (False, False))
                self.assertIs(trace["horizontal_moving"], False)
                self.assertIs(trace["stationary_combat_lease"], True)
                self.assertEqual(trace["direction"], direction)
                self.assertEqual(trace["history_count"], len(history))
                self.assertAlmostEqual(trace["history_span_s"], .2 if len(history) == 3 else 0.)
                if len(history) == 3:
                    self.assertAlmostEqual(trace["history_max_gap_s"], .1)
                else:
                    self.assertIsNone(trace["history_max_gap_s"])
                self.assertTrue(trace["confirmed_world_anchor_present"])
                self.assertTrue(trace["anchor_camera_present"])
                self.assertTrue(trace["current_camera_present"])
                self.assertEqual(diagnostic.stationary_blocker, "movement_input" if direction else
                                 "stationarity_unverified" if rejected else "")
                self.assertEqual(diagnostic.stationary_jitter, not rejected)

    def test_tomb_projection_trace_accounts_for_world_and_camera_after_the_anchor_is_cleared(self):
        map_id = "010004134"
        self.world = 0.
        self.world_context = {
            "map_id": map_id, "world_basis": (Path("private-profile"), map_id, (3, 60, 125, 77)),
            "steps": (16., 16.), "horizontal_moving": False,
        }
        self.world_prior = {
            "screen": (171., 138.), "world": (200., 300.), "camera_world": (29., 162.), "anchor_age": 0.,
            "stationary": (True, True), "yellow_moving": (False, False), "source": "world_stationary",
        }
        self.packet["camera_diagnostics"] = {"flow_quality": .92}
        self.tracker.update(self.frame, 10., map_id=map_id, stream_epoch=7)
        self.packet["observed"] = False
        self.world_prior["anchor_age"] = .21
        self.tracker.update(self.flash, 10.21, map_id=map_id, stream_epoch=7, stationary_symmetric_combat=True)
        self.world_context["world"] = (216., 332.)
        self.world_prior.update(
            screen=(193., 220.), world=(210., 340.), camera_world=(17., 120.), anchor_age=.31,
            stationary=(False, False), yellow_moving=(True, True), source="background_flow",
            recent_raw_world=((10.21, (200., 300.)), (10.31, (216., 332.))),
        )

        pending = self.tracker.update(self.flash, 10.31, map_id=map_id, stream_epoch=7, stationary_symmetric_combat=True)

        self.assertEqual(pending.estimate_diagnostic.reason, "world_projection_drift_pending")
        trace = pending.estimate_diagnostic.stationarity_trace
        self.assertEqual(trace["anchor_retained_reason"], "projection_drift_pending")
        self.assertIsNone(trace["anchor_clear_reason"])
        self.assertEqual(trace["projection_anchor"]["capture_mono_s"], 10.)
        self.assertEqual([row["capture_mono_s"] for row in trace["projection_samples_250ms"]], [10.21, 10.31])
        self.assertEqual(trace["recent_raw_world"][-1]["offset_px"], (1., 2.))
        self.assertEqual(trace["projection_components_px"], {
            "world": (10., 40.), "camera": (-12., -42.), "anchor_residual": (-1., -1.), "screen": (21., 81.),
        })
        self.assertNotIn("private-profile", json.dumps(trace))

        self.world_prior.update(anchor_age=.36,
                                recent_raw_world=((10.21, (200., 300.)), (10.31, (216., 332.)), (10.36, (216., 332.))))
        lost = self.tracker.update(self.flash, 10.36, map_id=map_id, stream_epoch=7, stationary_symmetric_combat=True)
        self.assertEqual(lost.estimate_diagnostic.reason, "world_projection_drift")
        trace = lost.estimate_diagnostic.stationarity_trace
        self.assertEqual(trace["anchor_clear_reason"], "world_projection_drift")
        self.assertEqual(trace["anchor_clear_at_mono_s"], 10.36)

    def test_camera_prior_publishes_each_axis_age_without_changing_stationarity(self):
        camera = PlayerCameraPrior()

        def update(stamp, world):
            return camera.update(dict(map_id=1, world=world, steps=(16., 16.), fresh=True,
                                      observed_at=stamp, frame_at=stamp), stamp, (240, 360, 3))

        update(1., (200., 300.))
        y_reset = update(1.125, (200., 333.))
        self.assertEqual(y_reset["stationary_age_s"], (.125, 0.))
        self.assertEqual(y_reset["stationary"], (False, False))
        still = update(1.375, (200., 333.))
        self.assertEqual(still["stationary_age_s"], (.375, .25))
        self.assertEqual(still["stationary"], (True, True))

    def test_same_estimate_duration_can_end_for_different_reasons(self):
        cases = (
            (True, 0., "world_prediction"),
            (True, None, "minimap_world_unavailable"),
            (False, 0., "short_window_expired"),
        )
        for allowed, world, reason in cases:
            with self.subTest(allowed=allowed, world=world):
                self.tracker.calibration_scope = None
                self.packet["observed"] = True
                self.tracker.update(self.frame, 10., map_id="1")
                self.packet["observed"] = False
                self.world = 0.
                self.world_context = {"horizontal_moving": False}
                self.world_prior = {"stationary": (True, True), "yellow_moving": (False, False)}
                before = self.tracker.update(self.flash, 10.06, map_id="1", stationary_symmetric_combat=True)
                self.assertEqual(before.prediction_source, "world")
                self.world = world
                after = self.tracker.update(self.flash, 10.303, map_id="1", stationary_symmetric_combat=allowed)
                self.assertEqual(after.estimate_diagnostic.reason, reason)
                self.assertAlmostEqual(after.estimate_diagnostic.lock_age_s, .303)
                self.assertEqual(after.last_bbox is not None, reason == "world_prediction")

    def test_verified_current_world_has_priority_over_white_flash(self):
        measured = self.tracker.update(self.frame, 10., map_id="1")
        self.assertEqual(measured.facing, "right")
        self.assertAlmostEqual(measured.face_score, .91)
        self.assertAlmostEqual(measured.face_margin, .23)
        self.assertIsNone(self.detector.last_feature_bbox)

        self.packet["observed"] = False
        self.world = 0.
        estimated = self.tracker.update(self.flash, 10.10, map_id="1")
        self.assertEqual(estimated.prediction_source, "world")
        self.assertEqual(estimated.estimate_diagnostic.limit_s, .20)
        self.assertIsNone(estimated.world_prediction_age_s)
        self.assertEqual(estimated.predicted_feet, (180., 142.))
        self.assertEqual(estimated.last_bbox, BODY)
        self.assertEqual((estimated.bbox, estimated.feet), (None, None))
        self.assertEqual((estimated.facing, estimated.face_score, estimated.face_margin), ("right", 0., 0.))
        self.detector._detect_facing_direction.assert_called_once()

        self.world = .30
        held = self.tracker.update(self.flash, 10.15, map_id="1")
        self.assertEqual(held.prediction_source, "held")
        self.assertEqual(held.predicted_feet, FEET)

        expired = self.tracker.update(self.flash, 10.201, map_id="1")
        self.assertEqual((expired.last_bbox, expired.predicted_feet, expired.facing), (None, None, ""))

    def test_current_frame_optical_flow_is_estimated_and_flash_only_holds_anchor(self):
        self.tracker.update(self.frame, 10., map_id="1")
        self.packet["observed"] = False
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 7], [0, 1, 3]]), (360, 240))
        estimate = self.tracker.update(shifted, 10.06, map_id="1")
        self.assertEqual(estimate.prediction_source, "flow")
        np.testing.assert_allclose(estimate.predicted_feet, (179, 142), atol=.7)
        self.assertIsNone(estimate.bbox)
        self.assertIsNone(estimate.feet)

        held = self.tracker.update(self.flash, 10.12, map_id="1")
        self.assertEqual(held.prediction_source, "held")
        self.assertEqual(held.predicted_feet, FEET)
        self.packet["observed"] = True
        self.packet["feet"] = (179, 142)
        recovered = self.tracker.update(shifted, 10.16, map_id="1")
        self.assertEqual((recovered.bbox, recovered.feet), (BODY, (179, 142)))
        self.assertIsNone(recovered.predicted_feet)

    def test_map_epoch_shape_and_conflict_drop_previous_anchor(self):
        changes = (
            dict(map_id="2"),
            dict(stream_epoch=7),
            dict(shape=(248, 360, 3)),
            dict(conflicted=True),
        )
        for i, change in enumerate(changes):
            with self.subTest(change=change):
                self.tracker.calibration_scope = None
                self.packet.update(observed=True, conflicted=False)
                now = 10. + i
                self.tracker.update(self.frame, now, map_id="1", stream_epoch=6)
                args = dict(map_id="1", stream_epoch=6)
                args.update({k: v for k, v in change.items() if k in args})
                self.packet.update(observed=False, conflicted=change.get("conflicted", False))
                frame = np.full(change.get("shape", self.frame.shape), 255, dtype=np.uint8)
                result = self.tracker.update(frame, now + .1, **args)
                self.assertEqual((result.last_bbox, result.predicted_feet, result.facing), (None, None, ""))

    def test_automatic_profile_cannot_publish_direction_confidence(self):
        self.calibrated_facing = False
        result = self.tracker.update(self.frame, 10., map_id="1")
        self.assertEqual(result.bbox, BODY)
        self.assertEqual((result.facing, result.face_score, result.face_margin), ("", 0., 0.))
        self.detector._detect_facing_direction.assert_not_called()

    def test_native_facing_hysteresis_does_not_publish_the_other_side_as_proof(self):
        self.tracker.update(self.frame, 10., map_id="1")
        self.faces = (.68, .91)
        pending = self.tracker.update(self.frame, 10.03, map_id="1")
        self.assertEqual((pending.facing, pending.face_score, pending.face_margin), ("right", 0., 0.))
        self.winning_face = "left"
        accepted = self.tracker.update(self.frame, 10.06, map_id="1")
        self.assertEqual(accepted.facing, "left")
        self.assertAlmostEqual(accepted.face_score, .91)

    def test_native_facing_templates_identify_two_current_frame_orientations(self):
        stamp = np.random.default_rng(20).integers(30, 230, (18, 16), dtype=np.uint8)
        opposite = cv2.flip(stamp, 1)
        with TemporaryDirectory() as assets:
            detector = PlayerLocalizer(assets)
            detector.facing_templates_gray = {"right": stamp, "left": opposite}
            detector.two_stage_profile = {"offset_from_feet_y": 33}
            self.locator.detector = detector
            detector.player_localization_is_fresh = lambda: True
            for at, template, expected in ((10., stamp, "right"), (10.03, opposite, "left")):
                frame = np.zeros_like(self.frame)
                frame[88:106, 164:180] = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
                observed = self.tracker.update(frame, at, map_id="1")
                self.assertEqual(observed.facing, expected)
                self.assertGreater(observed.face_score, .95)
                self.assertGreater(observed.face_margin, .1)
