"""Read-only capture/world adapter around the complete production localizer.

All identity decisions, template loading, camera/occlusion handling and UI
exclusion gates live in src.vision.player_localizer, not in this adapter.
"""
import copy
from dataclasses import dataclass
import json
import math
import time
from pathlib import Path

import cv2

from ..src.vision.player_localizer import PlayerLocalizer
from ..src.vision.player_camera_prior import render_scale_context
from ..src.vision.feature_identity import draw_feature_identity
from ..src.vision.minimap_canvas import match_opaque_viewport, opaque_canvas_score
from .performance import LabTimings
from ..src.vision.tracker import MinimapTracker
from ..src.vision.world_filter import InputAwareHorizontalKalman
from ..src.core.client_profiles import ClientProfiles
from .geometry import MinimapGeometry

ROOT = Path(__file__).resolve().parents[1]
PLAYER_CONFIG_KEYS = (
    'recognition_exclusion_regions', 'party_list_roi', 'preview_player_id_roi',
    'enable_two_stage_feature', 'player_feature_entry_threshold',
    'player_feature_identity_policy',
)


def load_player_config(profile, project_root=ROOT):
    """Read only player settings; never copy credentials or automation state."""
    path = ClientProfiles(project_root).paths(profile)['config']
    saved = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    return {key: copy.deepcopy(saved[key]) for key in PLAYER_CONFIG_KEYS if key in saved}


def draw_predicted_feet(canvas, prior):
    """Render model output independently of visual hits; never mutate the prior."""
    if not prior:
        return 'waiting'
    if prior.get('conflicted'):
        return 'conflicted'
    try:
        sx, sy = map(float, prior['screen'])
        if not math.isfinite(sx) or not math.isfinite(sy):
            return 'invalid'
    except (KeyError, TypeError, ValueError):
        return 'invalid'
    h, w = canvas.shape[:2]
    if not (0 <= sx < w and 0 <= sy < h):
        return 'outside'
    point = (min(w - 1, round(sx)), min(h - 1, round(sy)))
    scale = max(.7, w / 1280.)
    size, radius = max(20, round(22 * scale)), max(8, round(9 * scale))
    color = (255, 80, 255)
    cv2.drawMarker(canvas, point, (12, 16, 20), cv2.MARKER_CROSS, size, 6)
    cv2.drawMarker(canvas, point, color, cv2.MARKER_CROSS, size, 3)
    cv2.circle(canvas, point, radius, (12, 16, 20), 5)
    cv2.circle(canvas, point, radius, color, 2)
    anchored = bool(prior.get('anchored'))
    label = 'PREDICTED FEET' if prior.get('anchor_age') is not None or anchored else 'INITIAL FEET PRIOR'
    text_scale = .5 * scale
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, 1)
    tx = max(2, min(w - text_w - 2, point[0] + radius + 5))
    ty = max(text_h + 2, min(h - 4, point[1] + radius + text_h + 6))
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
        text_scale, (12, 16, 20), 4, cv2.LINE_AA)
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
        text_scale, color, 1, cv2.LINE_AA)
    return 'anchored' if anchored else 'unverified'


VISUAL_REACQUIRE_MIN_AGE = .60
VISUAL_REACQUIRE_MAX_AGE = .85


@dataclass(frozen=True)
class VisualReacquireAnchor:
    captured_at: float
    capture_epoch: int
    basis: tuple
    world: tuple[float, float]
    feet: tuple[float, float]

    def age_allows_reacquire(self, now):
        return VISUAL_REACQUIRE_MIN_AGE - 1e-9 <= now - self.captured_at <= VISUAL_REACQUIRE_MAX_AGE + 1e-9

    def matches_minimap(self, basis, world, steps):
        return basis == self.basis and all(
            abs(current - start) <= step + 1e-6 for current, start, step in zip(world, self.world, steps)
        )


class PlayerLocator:
    _NO_CAPTURE = object()
    _CANVAS_RECHECK_SECONDS = 4.0
    # A weak match can reuse the last verified box, but cannot renew its lease.
    _CANVAS_RECHECK_SCORE = .77

    def __init__(self, assets, settings, cache_path=None):
        self.settings = dict(settings)
        self.timing = LabTimings()
        config = load_player_config(settings['profile'])
        self.algorithms = dict(yellow=bool(settings.get('locate_yellow', True)),
            name=bool(settings.get('locate_name', False)),
            feature=bool(settings.get('locate_feature', False)))
        self.prediction_test = False
        config['player_localization_mode'] = 'world_camera' if self.algorithms['yellow'] else 'legacy'
        config['player_name_matching_enabled'] = self.algorithms['name']
        config['player_feature_matching_enabled'] = self.algorithms['feature']
        config['player_flow_resize_mode'] = settings.get('flow_resize_mode', 'two_stage')
        config['player_feature_identity_policy'] = settings.get('feature_identity_policy','balanced')
        self.detector = PlayerLocalizer(
            assets, config=config, player_feature_threshold=settings['feature_threshold'])
        # Explicit experiment selection overrides the saved desktop feature switch.
        self.detector.enable_two_stage_feature = self.algorithms['feature']
        self.base_exclusions = config.get('recognition_exclusion_regions', [])
        self.context = None
        self.detector.player_location_context_getter = lambda: self.context if self.algorithms['yellow'] else None
        self.cache_path = cache_path
        self.resolution_adaptive = ClientProfiles(ROOT).get(settings['profile']).get('format') == 'split_wz'
        self.frame_shape = None
        self.effective_minimap_scale = settings['minimap_scale']
        self.minimap_scale_fallbacks = tuple(settings.get('minimap_scale_fallbacks', ()))
        self._scaled_minimap = None
        self._next_scale_probe = float('-inf')
        self._yellow_diagnostic_at = {}
        self._minimap_capture_epoch = self._NO_CAPTURE
        self._verified_minimap_canvas = None
        self.screen_scale_context = render_scale_context((768,),adaptive=self.resolution_adaptive,
            correction=settings['world_screen_scale'],automatic=settings.get('world_screen_scale_auto',settings['world_screen_scale']==1.))
        self.geometry = MinimapGeometry(cache_path, settings['minimap_scale']) if cache_path else None
        self.registered_minimap = None
        if self.geometry:
            if self.geometry.map_id != int(settings['map_id']):
                raise ValueError('地图几何 ID 与所选地图不一致')
        self.tracker = self._new_tracker(self.effective_minimap_scale, self.geometry)
        self.kalman = self._new_kalman()
        if self.geometry:
            self.kalman.set_measurement_step(self.geometry.steps[0])

    def _new_tracker(self, scale, geometry):
        tracker = MinimapTracker(search_roi=(0, 0, 720, 540), enable_template_tracking=False)
        tracker.set_yellow_dot_algorithm(self.settings.get('yellow_algorithm', 'outlined'))
        tracker.yellow_diagnostics_enabled = bool(self.settings.get("yellow_diagnostics"))
        tracker.set_minimap_display_scale(scale, adaptive=self.resolution_adaptive)
        if geometry is not None:
            tracker.set_expected_canvas_image(geometry.grays[0], identity=(geometry.map_id, scale),
                image_variants=geometry.grays, opaque_mask=geometry.opaque)
        tracker.set_manual_inner_box(self.settings.get('minimap_roi'))
        return tracker

    def _new_kalman(self):
        return InputAwareHorizontalKalman(speed_percent=self.settings['speed_percent'],
            base_speed_px_s=self.settings['base_speed'])

    def attach_geometry(self, payload):
        """Install a verified map that finished loading after the visual locator."""
        geometry = MinimapGeometry(payload, self.effective_minimap_scale)
        if geometry.map_id != int(self.settings['map_id']):
            raise ValueError('地图几何 ID 与所选地图不一致')
        self.tracker = self._new_tracker(self.effective_minimap_scale, geometry)
        self.cache_path, self.geometry = payload, geometry
        self._scaled_minimap = None
        self._next_scale_probe = float('-inf')
        self._verified_minimap_canvas = None
        self.kalman = self._new_kalman()
        self.kalman.set_measurement_step(geometry.steps[0])

    def inherit_identity(self,previous):
        if (previous is not None and self.settings['profile']==previous.settings['profile']
                and self.settings.get('hwnd')==previous.settings.get('hwnd')):
            return self.detector.feature_identity.inherit(previous.detector.feature_identity)
        return False

    def set_prediction_test(self, enabled):
        if bool(enabled) == self.prediction_test:
            return
        self.prediction_test = bool(enabled)
        self.detector.visual_matching_suppressed = bool(enabled)
        with self.timing.lock:
            self.timing.samples.clear()
        with self.detector.player_stage_timings.lock:
            self.detector.player_stage_timings.samples.clear()
        self.detector._player_name_rescue.reset()

    def _adapt_resolution(self, shape):
        size = tuple(shape[:2])
        if size == self.frame_shape:
            return
        self._verified_minimap_canvas = None
        self._scaled_minimap = None
        self._next_scale_probe = float('-inf')
        scale = (size[0] / 768. if self.resolution_adaptive else 1.) * self.settings['minimap_scale']
        self.screen_scale_context = render_scale_context(size,adaptive=self.resolution_adaptive,
            correction=self.settings['world_screen_scale'],automatic=self.settings.get('world_screen_scale_auto',self.settings['world_screen_scale']==1.))
        self.tracker.set_minimap_display_scale(scale, adaptive=self.resolution_adaptive)
        if self.cache_path and abs(scale - self.effective_minimap_scale) > 1e-6:
            self.geometry = MinimapGeometry(self.cache_path, scale)
            g = self.geometry
            self.tracker.set_expected_canvas_image(g.grays[0], identity=(g.map_id, g.scale),
                image_variants=g.grays, opaque_mask=g.opaque)
        self.tracker.set_manual_inner_box(self.settings.get('minimap_roi'))
        if self.frame_shape is not None:
            self.detector.reset_player_tracking()
            self.kalman = self._new_kalman()
        if self.geometry:
            self.kalman.set_measurement_step(self.geometry.steps[0])
        self.effective_minimap_scale = scale
        self.frame_shape = size

    @staticmethod
    def _verified_full_minimap(frame, tracker, geometry):
        result = tracker.detect(frame)
        if result.inner_box is None:
            return None
        x, y, width, height = result.inner_box
        crop = frame[y:y + height, x:x + width]
        score = opaque_canvas_score(crop, geometry.grays[0], geometry.opaque, geometry.scale)
        # A partially visible map cannot establish the origin of a new scale.
        return result if score is not None and score >= .82 else None

    @staticmethod
    def _full_minimap_score(frame, geometry, box):
        x, y, width, height = box
        if (not (0 <= x and 0 <= y and x + width <= frame.shape[1] and y + height <= frame.shape[0])
                or (height, width) != geometry.grays[0].shape):
            return None
        crop = frame[y:y + height, x:x + width]
        return opaque_canvas_score(crop, geometry.grays[0], geometry.opaque, geometry.scale)

    def _remember_minimap_canvas(self, frame, frame_at, geometry, result):
        if self.settings.get('minimap_roi') or not self.resolution_adaptive:
            return
        box = result.inner_box
        anchor = self._verified_minimap_canvas
        if anchor is not None and (anchor[0] is not geometry or anchor[1] != box):
            self._verified_minimap_canvas = None
            anchor = None
        if (geometry is None or not getattr(result, 'is_detected', False)
                or getattr(result, 'yellow_algorithm', None) != 'outlined'):
            return
        if anchor is not None and 0 <= frame_at - anchor[2] < .30:
            return
        score = self._full_minimap_score(frame, geometry, box)
        if score is not None and score >= .82:
            self._verified_minimap_canvas = geometry, box, frame_at

    def _recheck_minimap_canvas(self, frame, frame_at, geometry, tracker):
        anchor = self._verified_minimap_canvas
        if (anchor is None or anchor[0] is not geometry
                or not 0 < frame_at - anchor[2] <= self._CANVAS_RECHECK_SECONDS):
            return None
        box = anchor[1]
        score = self._full_minimap_score(frame, geometry, box)
        if score is None or score < self._CANVAS_RECHECK_SCORE:
            return None
        x, y, width, height = box
        # A slightly shifted image must not silently inherit the old world origin.
        neighbors = ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
        for nx, ny in neighbors:
            neighbor_score = self._full_minimap_score(frame, geometry, (nx, ny, width, height))
            if neighbor_score is not None and neighbor_score > score + .01:
                return None
        result = tracker.detect(frame, verified_inner_box=box)
        if result.inner_box != box or not result.is_detected:
            return None
        if result.yellow_diagnostic is not None:
            result.yellow_diagnostic.update(
                canvas_recheck=True, canvas_recheck_score=round(score, 4),
                canvas_recheck_age_ms=round((frame_at - anchor[2]) * 1000),
            )
        return result

    def _observe_minimap(self, frame, frame_at, *, capture_epoch=None):
        if capture_epoch != self._minimap_capture_epoch:
            # None is also a valid (unversioned) session. Only the first frame
            # can use the tracker prepared by the constructor without a reset.
            if self._minimap_capture_epoch is not self._NO_CAPTURE:
                self.tracker = self._new_tracker(self.effective_minimap_scale, self.geometry)
                self._scaled_minimap = None
                self._next_scale_probe = float('-inf')
                self._yellow_diagnostic_at.clear()
                self.kalman.reset()
                if self.geometry:
                    self.kalman.set_measurement_step(self.geometry.steps[0])
                self.context = None
                self.detector.reset_player_tracking()
            self._verified_minimap_canvas = None
            self._minimap_capture_epoch = capture_epoch
        if self.registered_minimap is not None and self.geometry is not None:
            registered = self.registered_minimap(frame, self.geometry.canvas_artwork)
            if registered is not None:
                return registered, self.geometry
        if self._scaled_minimap is not None:
            tracker, geometry = self._scaled_minimap
            result = self._verified_full_minimap(frame, tracker, geometry)
            if result is not None:
                self._remember_minimap_canvas(frame, frame_at, geometry, result)
                return result, geometry
            recovered = self._recheck_minimap_canvas(frame, frame_at, geometry, tracker)
            if recovered is not None:
                return recovered, geometry
            self._scaled_minimap = None

        result = self.tracker.detect(frame)
        if result.inner_box is not None:
            self._remember_minimap_canvas(frame, frame_at, self.geometry, result)
        else:
            recovered = self._recheck_minimap_canvas(frame, frame_at, self.geometry, self.tracker)
            if recovered is not None:
                return recovered, self.geometry
        if (result.inner_box is not None or not self.geometry or not self.resolution_adaptive
                or self.settings.get('minimap_roi') or not self.minimap_scale_fallbacks
                or frame_at < self._next_scale_probe):
            return result, self.geometry

        self._next_scale_probe = frame_at + .65
        for adjustment in self.minimap_scale_fallbacks:
            scale = self.effective_minimap_scale * adjustment
            geometry = MinimapGeometry(self.cache_path, scale)
            tracker = self._new_tracker(scale, geometry)
            adjusted = self._verified_full_minimap(frame, tracker, geometry)
            if adjusted is not None:
                self._scaled_minimap = tracker, geometry
                return adjusted, geometry
        return result, self.geometry

    def _yellow_diagnostic(self, frame, frame_at, observation, geometry, world):
        details = getattr(observation, "yellow_diagnostic", None)
        if details is None:
            return None
        box = observation.inner_box
        if box is None:
            state = "inner_box_missing"
        elif observation.is_detected:
            state = "yellow_found" if world is not None else "yellow_found_world_missing"
        elif not details.get("mask_px"):
            state = "hsv_empty"
        elif details.get("ambiguous"):
            state = "outline_ambiguous"
        else:
            state = "outline_rejected"
        # Artwork can be expensive on wide, scrolling maps. Compare only
        # for sampled diagnostics and never use the result to change a track.
        age = frame_at - self._yellow_diagnostic_at.get(state, -math.inf)
        if 0 <= age < 1.:
            return None
        self._yellow_diagnostic_at[state] = frame_at
        score, offset = None, None
        canvas_check = "no_inner_box" if box is None else "no_wz_canvas"
        if box is not None and geometry is not None:
            x, y, width, height = box
            crop = frame[y:y+height, x:x+width]
            background = geometry.grays[0]
            if crop.shape[:2] == background.shape:
                score = opaque_canvas_score(crop, background, geometry.opaque, geometry.scale)
                if score is None:
                    canvas_check = "full_canvas_unscorable"
                else:
                    canvas_check = "full_canvas_match" if score >= .82 else "full_canvas_low_score"
            elif all(a <= b for a, b in zip(crop.shape[:2], background.shape)):
                for artwork in geometry.grays:
                    match = match_opaque_viewport(crop, artwork, geometry.opaque, geometry.scale)
                    if match is not None:
                        score, offset = match
                        break
                canvas_check = "viewport_match" if offset is not None else "viewport_unverified"
            else:
                canvas_check = "canvas_size_mismatch"
        return dict(details, state=state, inner_box=box, canvas_check=canvas_check, canvas_score=score,
                    canvas_offset=offset, native_scale=self.effective_minimap_scale,
                    minimap_scale=geometry.scale if geometry else self.effective_minimap_scale,
                    yellow=observation.is_detected, world_valid=world is not None,
                    yellow_subpixel=observation.subpixel_pos, yellow_confidence=observation.yellow_confidence)

    @staticmethod
    def _visual_reacquire_feet(anchor, context, geometry, capture_epoch, direction):
        if anchor is None or geometry is None or capture_epoch is None or direction:
            return None
        world = context.get("world")
        frame_at = context.get("frame_at")
        if (not context.get("fresh") or world is None or context.get("observed_at") != frame_at
                or capture_epoch != anchor.capture_epoch or not anchor.age_allows_reacquire(frame_at)):
            return None
        if (not anchor.matches_minimap(context.get("world_basis"), world, geometry.steps)
                or not geometry.same_reacquire_foothold(anchor.world, world)):
            return None
        return anchor.feet

    def process(self, frame, frame_at, direction=0, *, render=True, visual_frame=None, capture_epoch=None,
                visual_reacquire_anchor=None, actor_reacquire_feet=None, teleport_at=0.):
        total = time.perf_counter_ns()
        self.timing.current = {}
        started = time.perf_counter_ns()
        self._adapt_resolution(frame.shape)
        self.timing.add('resolution_adaptation', started)
        started = time.perf_counter_ns()
        tr, geometry = self._observe_minimap(frame, frame_at, capture_epoch=capture_epoch)
        self.timing.add('yellow_minimap', started)
        started = time.perf_counter_ns()
        minimap_scale = geometry.scale if geometry else self.effective_minimap_scale
        world = geometry.world(tr, frame) if geometry else None
        self.timing.add('world_conversion', started)
        started = time.perf_counter_ns()
        self.context = dict(fresh=world is not None, world=world,
            observed_at=frame_at, frame_at=frame_at, teleport_at=teleport_at,
            map_id=geometry.map_id if geometry else 0,
            world_basis=(self.settings['profile'], self.settings['map_id'], tuple(tr.inner_box or ()), minimap_scale),
            steps=geometry.steps if geometry else (1, 1),
            camera_bounds=geometry.bounds if geometry else {}, alignment_age_ms=0.)
        self.context.update(self.screen_scale_context)
        reacquire_feet = self._visual_reacquire_feet(
            visual_reacquire_anchor, self.context, geometry, capture_epoch, direction)
        if reacquire_feet is not None:
            self.context["visual_reacquire_feet"] = reacquire_feet
            self.context["visual_reacquire_source"] = "stationary_anchor"
        elif actor_reacquire_feet is not None:
            # The local identity search can use actor flow as a region of interest.
            self.context["visual_reacquire_feet"] = actor_reacquire_feet
            self.context["visual_reacquire_source"] = "actor_flow"
        if world is not None:
            if self.kalman.measurement_step_px != geometry.steps[0]:
                self.kalman = self._new_kalman()
                self.kalman.set_measurement_step(geometry.steps[0])
            self.kalman.set_direction(direction, timestamp=frame_at)
            filtered = self.kalman.correct_measurement(world[0], timestamp=frame_at)
            self.context.update(filtered_world=(filtered, world[1]), horizontal_moving=bool(direction))
        regions = list(self.base_exclusions) + [
            dict(zip(('x', 'y', 'w', 'h'), r), player=True, monster=False)
            for r in self.settings.get('excluded_rois', [])]
        self.detector.set_exclusion_regions(regions, minimap_box=tr.inner_box)
        self.timing.add('world_filter_context', started)
        started = time.perf_counter_ns()
        found, feet, bbox = self.detector.detect_player(frame if visual_frame is None else visual_frame)
        self.timing.add('player_detection', started)
        detector_timings = getattr(self.detector, 'last_player_timings_ms', {})
        # The production detector includes camera work. Keep its boundary, and
        # expose the remaining matching/validation work without double-counting.
        self.timing.current['player_matching'] = max(0.,
            self.timing.current['player_detection'] - detector_timings.get('background_flow', 0.)
            - detector_timings.get('camera_prior', 0.))
        prior = self.detector._player_camera_prior.packet
        raw_source = self.detector.last_player_source if found else 'none'
        observed = bool(found and self.detector.last_player_matched_this_frame)
        if raw_source == 'world_camera_estimate':
            source = 'estimated'
        elif found and not observed:
            source = 'retained'
        elif raw_source == 'nametag_feature_joint':
            source = 'joint_match'
        elif 'nametag' in raw_source:
            source = 'name_match'
        elif found:
            source = 'feature_match'
        else:
            source = 'none'
        feature_identity=copy.deepcopy(getattr(self.detector,'last_feature_identity',None))
        if raw_source.startswith('two_stage_identity_') and observed:
            source='feature_confirmed'
        elif feature_identity and feature_identity.get('state')=='pending' and not observed:
            source='feature_pending'
        yellow_only = self.algorithms['yellow'] and not (self.algorithms['name'] or self.algorithms['feature'])
        suppressed = bool(self.detector.visual_matching_suppressed or yellow_only)
        if self.prediction_test:
            source = 'prediction_test'
        elif yellow_only:
            source = 'yellow_only'
        for key, value in detector_timings.items():
            if key != 'localization_total':
                self.timing.current[key] = self.timing.current.get(key, 0.) + value
        self.timing.add('localization_total', total)
        timings = self.timing.finish()
        identity = self.detector.nameplate_identity
        packet = dict(source=source, detector_source=raw_source,
            visual_matching_suppressed=suppressed,
            algorithms=dict(self.algorithms),
            active_algorithms=dict(yellow=self.algorithms['yellow'],
                name=self.algorithms['name'] and not self.prediction_test,
                feature=self.algorithms['feature'] and not self.prediction_test),
            rescue=dict(busy=self.detector._player_name_rescue.busy,
                        last_ms=self.detector._player_name_rescue.elapsed_ms),
            implementation='src.vision.player_localizer.PlayerLocalizer',
            feet=feet, world=world, prior=prior, kalman=self.kalman.snapshot(advance=False),
            yellow=bool(tr.is_detected), minimap_box=tr.inner_box,
            search_roi=prior.get('roi') if prior else None, frame_at=frame_at,
            minimap_scale=minimap_scale, minimap_adaptive=self.resolution_adaptive,
            **self.screen_scale_context,
            minimap_status=('手动框选' if self.settings.get('minimap_roi') else '自动框选已确认')
                if tr.inner_box else '自动框选尚未确认',
            name_loaded=bool(identity and identity.gray is not None),
            feature_count=len(self.detector.facing_templates_gray),
            observed=observed, conflicted=self.detector.player_localization_conflicted,
            player_bbox=bbox, feature_bbox=self.detector.last_feature_bbox,
            feature_score=(getattr(self.detector, 'last_feature_score', None)
                           if self.detector.last_feature_bbox is not None else None),
            joint_identity=copy.deepcopy(self.detector.last_player_joint_evidence),
            feature_identity=feature_identity,
            feature_identity_blocked=getattr(self.detector,'feature_identity_blocked',False),
            template_resolution=copy.deepcopy(self.detector.template_resolution_status),
            nameplate_diagnostics=copy.deepcopy(self.detector.last_nameplate_diagnostics),
            yellow_subpixel=copy.deepcopy(getattr(tr,'subpixel_pos',None)),
            world_context=copy.deepcopy(self.context),
            yellow_diagnostic=self._yellow_diagnostic(frame, frame_at, tr, geometry, world),
            registered_minimap_world=world if tr.registered_full_canvas else None,
            camera_diagnostics=dict(flow_offset=tuple(self.detector._player_background_motion.offset),
                flow_epoch=self.detector._player_background_motion.epoch,
                flow_valid=self.detector._player_background_motion.valid,
                flow_at=self.detector._player_background_motion.at,
                flow_quality=self.detector._player_background_motion.quality,
                camera_variance=copy.deepcopy(self.detector._player_camera_prior.variance),
                follow_offset=copy.deepcopy(self.detector._player_camera_prior.follow),
                extrapolated=copy.deepcopy(self.detector._player_camera_prior.flow_extrapolated),
                visual_anchor_at=self.detector._player_camera_prior.visual_at),
            exclusions=self.detector.player_exclusions_for_frame(frame.shape),
            background_flow_executed='background_flow' in detector_timings,
            flow_resize_mode=self.detector._player_background_motion.resize_mode,
            flow_resize_method=self.detector._player_background_motion.last_resize_method,
            timings_ms=timings, timings_summary=self.timing.summary(),
            timings_groups=self.timing.grouped_summary())
        if packet['nameplate_diagnostics'] is not None:
            packet['nameplate_diagnostics']['frame_at']=frame_at
        if not render:
            return None, packet
        preview_started = time.perf_counter_ns()
        canvas = frame.copy()

        def box(rect, color, label):
            x, y, w, h = map(round, rect)
            cv2.rectangle(canvas, (x, y), (x+w, y+h), (0, 0, 0), 5)
            cv2.rectangle(canvas, (x, y), (x+w, y+h), color, 2)
            cv2.putText(canvas, label, (x, max(16, y-6)),
                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)

        if tr.inner_box:
            box(tr.inner_box, (40, 240, 60), 'MINIMAP')
            if getattr(tr, 'subpixel_pos', None):
                x, y, _, _ = tr.inner_box
                cv2.circle(canvas, (round(x+tr.subpixel_pos[0]), round(y+tr.subpixel_pos[1])),
                    7, (0, 255, 255), 2)
        if prior and prior['roi']:
            box(prior['roi'], (255, 210, 40), 'CAMERA SEARCH ROI')
        if bbox:
            color = (255, 180, 40) if source in ('estimated', 'retained', 'prediction_test', 'yellow_only','feature_pending') else (0, 255, 255)
            label = 'ESTIMATED / FEATURE PENDING' if source=='feature_pending' and raw_source=='world_camera_estimate' else source.upper()
            box(bbox, color, label)
        if found and self.detector.last_feature_bbox:
            box(self.detector.last_feature_bbox, (255, 80, 255), 'FEATURE')
        draw_feature_identity(canvas,feature_identity)
        # Draw last so the yellow match / feature rectangle cannot hide it.
        packet['camera_marker_status'] = draw_predicted_feet(canvas, prior)
        if suppressed:
            cv2.rectangle(canvas, (8,8), (min(canvas.shape[1]-1,760),42), (20,15,45), -1)
            label = ('F8 PREDICTION TEST: NAME + FEATURE MATCHING DISABLED' if self.prediction_test
                else 'YELLOW + CAMERA ONLY: NO VISUAL CORRECTION')
            cv2.putText(canvas, label, (16,31),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255,110,255), 2, cv2.LINE_AA)
        packet['runtime_timings_ms'] = dict(preview_draw=(time.perf_counter_ns()-preview_started)/1e6)
        return canvas, packet

