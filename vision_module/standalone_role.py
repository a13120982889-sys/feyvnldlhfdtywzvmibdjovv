"""Run the standalone locator on Halcyon's capture stream."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from map_title_match import register_wraith_minimap_artwork

from .cw_minimap import observe_yellow_dot
from .maple_auto_feature import build_calibration_feature, choose_calibration_pair
from .maple_auto_identity import AutoRoleIdentity
from .maple_role_motion import predict_actor_feet
from .player_localization_standalone.player_localization_lab.locator import PlayerLocator, VisualReacquireAnchor
from .player_localization_standalone.src.vision.player_camera_prior import PlayerCameraPrior
from .player_localization_standalone.src.vision.player_localizer import (
    FACING_SWITCH_MIN_MARGIN, FACING_SWITCH_MIN_SCORE,
)
from .player_localization_standalone.src.vision.player_name_identity import NameplateIdentity
from .player_localization_standalone.src.vision.tracker import TrackerResult

STATIONARY_WORLD_ESTIMATE_MAX_AGE = .55
STATIONARY_WORLD_JITTER_MAX_AGE = .85


@dataclass(frozen=True)
class RoleEstimateDiagnostic:
    reason: str
    lock_age_s: float | None = None
    anchor_age_s: float | None = None
    limit_s: float | None = None
    stationary_blocker: str = ""
    world_blocker: str = ""
    minimap_delta_px: tuple[float, float] | None = None
    projection_delta_px: float | None = None
    stationary_jitter: bool = False
    stationarity_trace: dict | None = None


@dataclass(frozen=True)
class RoleObservation:
    bbox: tuple | None = None
    last_bbox: tuple | None = None
    feet: tuple | None = None
    nameplate_box: tuple | None = None
    nameplate_template: object | None = None
    identity: str | None = None
    facing: str = ""
    calibrated: bool = False
    yellow_status: str = ""
    score: float = 0.
    calibration_size: tuple | None = None
    feature_bbox: tuple | None = None
    search_bbox: tuple | None = None
    predicted_feet: tuple | None = None
    minimap_dot: tuple | None = None
    minimap_world_sample: tuple[float, float, float] | None = None
    calibration_message: str = ""
    face_score: float = 0.
    face_margin: float = 0.
    prediction_source: str = ""
    world_prediction_age_s: float | None = None
    world_prediction_limit_s: float = STATIONARY_WORLD_ESTIMATE_MAX_AGE
    extended_world_estimate: bool = False
    directional_stationary_estimate: bool = False
    certified_stationary_world: bool = False
    patrol_stop_feet: tuple[float, float] | None = None
    estimate_diagnostic: RoleEstimateDiagnostic | None = None
    lost_stationary_owner: tuple[tuple, float] | None = None
    pose_status: str = ""
    feature_score: float | None = None


def locator_settings(map_id):
    return dict(profile="mscw", map_id=str(map_id or 0), hwnd=0, locate_yellow=True, locate_name=True,
                locate_feature=True, feature_threshold=.58, minimap_scale=1., minimap_roi=None,
                minimap_scale_fallbacks=(.975, .991),
                world_screen_scale=1., world_screen_scale_auto=True, base_speed=150., speed_percent=100.,
                excluded_rois=[], feature_identity_policy="balanced", yellow_algorithm="outlined",
                yellow_diagnostics=str(map_id).lstrip("0") == "10006110",
                flow_resize_mode="two_stage")


_DIM_NAME_GAMMA = .60
_DIM_NAME_TABLE = np.rint(255 * (np.arange(256) / 255.) ** _DIM_NAME_GAMMA).astype(np.uint8)
_OCCLUSION_SECONDS = .20
_DUPLICATE_CAPTURE_GRACE = .15
_DUPLICATE_CAPTURE_MAX_FRAMES = 4
LOST_STATIONARY_S_MAX_AGE = 1.0
_COMBAT_JITTER_MINIMAP_PX = 1.5
_COMBAT_SETTLED_WINDOW = .16
_COMBAT_SETTLED_SPREAD_PX = .40
_COMBAT_SETTLED_VERTICAL_PX = .20
_COMBAT_HISTORY_MIN_SPAN = .12
_COMBAT_HISTORY_MAX_GAP = .16
_CONFIRMED_WORLD_ANCHOR_GRACE = .25
_PROJECTION_TRACE_HISTORY_SECONDS = .25
_COMBAT_OUTLIER_PX = 2.
_SHORT_EXCURSION_MAX_VERTICAL_PX = 1.
_SHORT_EXCURSION_MAX_SCREEN_SHIFT = 34.
_WORLD_SETTLING_SECONDS = .35
_WORLD_OBSERVATION_SECONDS = 2.5
_CERTIFIED_WORLD_SECONDS = 1.
_WORLD_OBSERVATION_MAX_SPEED = 260.
_LOST_STATIONARY_MAX_SCREEN_SHIFT = 16.
_SUBWAY_WRAITH_MAP = "010003068"


def _subway_minimap_observation(frame, artwork):
    registration = register_wraith_minimap_artwork(frame, artwork, confirmed_map_id=_SUBWAY_WRAITH_MAP)
    if registration is None:
        return None
    x, y, width, height = registration.x, registration.y, registration.width, registration.height
    canvas = x, y, width, height
    result = TrackerResult(inner_box=canvas, registered_full_canvas=True)
    observed = observe_yellow_dot(frame, canvas, registered_canvas=True)
    if observed is not None:
        px, py = observed[0][0] - x, observed[0][1] - y
        result.is_detected = True
        result.pixel_pos = round(px), round(py)
        result.subpixel_pos = px, py
        result.norm_pos = px / width, py / height
    return result


def calibration_image(frame, nameplate):
    """Prepare a native-readable glyph crop without modifying the shared capture."""
    x, y, w, h = nameplate
    height, width = frame.shape[:2]
    for gamma in (1., _DIM_NAME_GAMMA):
        for horizontal, upper, lower in ((0, 0, 0), (0, 1, 2), (2, 2, 3), (5, 3, 4)):
            left, right = max(0, x - horizontal), min(width, x + w + horizontal)
            top, bottom = max(0, y - upper), min(height, y + h + lower)
            if right - left < 48:
                left = min(max(0, x + w // 2 - 24), max(0, width - 48))
                right = min(width, left + 48)
            if right - left < 48 or not 8 <= bottom - top <= 55:
                continue
            sample = frame[top:bottom, left:right]
            if gamma != 1.:
                sample = cv2.LUT(sample, _DIM_NAME_TABLE)
            if NameplateIdentity(sample).gray is not None:
                return (frame if gamma == 1. else cv2.LUT(frame, _DIM_NAME_TABLE),
                        (left, top, right - left, bottom - top), gamma)
    return None


@dataclass
class _FacingWalk:
    direction: int
    winner: str
    basis: object
    start_at: float
    last_at: float
    world: tuple
    feet: tuple
    samples: int = 1


@dataclass(frozen=True)
class _WorldScreenAnchor:
    basis: tuple
    world: tuple
    feet: tuple
    scale: float
    flow_epoch: int
    flow_offset: tuple
    prior_age: float


@dataclass(frozen=True)
class _WorldProjection:
    at: float
    world: tuple
    flow_offset: tuple
    feet: tuple


class StandaloneRoleTracker:
    def __init__(self, assets, geometry=None, *, logger=None, refresh_appearance=False):
        self.assets = assets
        self.geometry = geometry
        self.log = logger or (lambda _: None)
        self.reader = AutoRoleIdentity()
        self.worker = None
        self.job = None
        self.samples = []
        self.next_scan = 0.
        self.calibration_scope = None
        self._has_captured_poses = False
        self.scope_generation = 0
        self.scope_started = 0.
        self.refresh_appearance = refresh_appearance
        self.refresh_until = None
        self.last_capture = self.last_capture_received = float("-inf")
        self.duplicate_captures = 0
        self.clock_offset = time.perf_counter() - time.monotonic()
        self.locator = None
        self.key = None
        self._facing_walk = None
        self._walking_template_labels = {}
        self._facing_log_at = {}
        self._facing_log_suppressed = {}
        self._projection_history = deque(maxlen=32)
        self._confirmed_projection_sample = None
        self._nameplate_log_state = self._nameplate_log_sample = None
        self._stationary_world_anchor = self._settling_world_anchor = None
        self._stationary_anchor_clear_reason = None
        self._stationary_anchor_clear_at = None
        self._stationary_anchor_set_reason = None
        self._stationary_anchor_set_at = None
        self._clear_position()

    def _clear_stationary_anchor(self, reason, *, now=None, include_settling=True):
        if self._stationary_world_anchor is not None or (include_settling and self._settling_world_anchor is not None):
            self._stationary_anchor_clear_reason = reason
            self._stationary_anchor_clear_at = self.last_capture if now is None else now
        self._stationary_world_anchor = None
        self._projection_drift_sample = None
        if include_settling:
            self._settling_world_anchor = None

    def _set_stationary_anchor(self, anchor, reason):
        self._stationary_world_anchor = anchor
        self._projection_drift_sample = None
        self._stationary_anchor_set_reason = reason
        self._stationary_anchor_set_at = self.last_capture

    def _stationary_anchor_diagnostic(self):
        return dict(
            anchor_clear_reason=self._stationary_anchor_clear_reason,
            anchor_clear_at_mono_s=self._stationary_anchor_clear_at,
            anchor_set_reason=self._stationary_anchor_set_reason,
            anchor_set_at_mono_s=self._stationary_anchor_set_at,
        )

    def _clear_position(self, *, now=None, reason="scope_changed"):
        self.last_box = self.motion_reference = None
        walk, old_labels = self._facing_walk, self._walking_template_labels
        self._facing_walk = None
        self._walking_template_labels = {}
        if now is not None and (walk or old_labels):
            self._log_facing_calibration(now, "labels_reset" if old_labels else "walk_reset", reason,
                                         walk.direction if walk else 0, walk=walk,
                                         previous_labels=old_labels if old_labels else None)
        self._clear_stationary_anchor(reason, now=now)
        self._projection_history.clear()
        self._confirmed_projection_sample = None
        self._visual_reacquire_anchor = None
        self._visual_reacquire_logged_at = None
        self._visual_reacquire_events = set()
        self._world_screen_anchor = None
        self._last_world_projection = None
        self._stationary_anchor_revoked = False
        self._world_screen_stationary = False
        self.last_named = self.last_lock = self.last_facing_at = float("-inf")
        self.last_facing = ""

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
        if self.locator is not None:
            self.locator.detector.reset_player_tracking()
        if self.geometry is not None:
            self.geometry.close()

    def _read_identity(self, frame, proposals, minimap, known_name, refresh, same_owner=False):
        name = self.reader.read_hud(frame)
        if same_owner and name and known_name and name != known_name:
            return name, None
        name = (name or known_name) if refresh else name
        if not name or (name == known_name and not refresh):
            return name, None
        return name, self.reader.identify(frame, proposals, name, minimap_box=minimap)

    def _auto_calibrate(self, frame, now, proposals, minimap, profile, owner, scope, refresh, *, same_owner=False):
        if self.job is not None and self.job[0].done():
            future, image, stamp, old_scope = self.job
            self.job = None
            candidate = None
            if old_scope == scope and 0 <= now - stamp <= 1.8:
                try:
                    named, candidate = future.result()
                except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
                    self.log(f"人物标定暂不可用（{error}）")
                    self.next_scan = now + 5.
                else:
                    if owner and named == owner and candidate is None and not refresh:
                        self.samples.clear()
            if candidate is not None and candidate.name == owner and not refresh:
                candidate = None
            if candidate is not None:
                if self.samples and (self.samples[-1][2].name != candidate.name or stamp - self.samples[0][0] > 2.5):
                    self.samples.clear()
                self.samples.append((stamp, image, candidate))
                self.samples = self.samples[-5:]
                pair = choose_calibration_pair(self.samples) if len(self.samples) >= 3 else None
                if pair:
                    (_, image, candidate), (_, reference, previous) = pair
                    polygon = build_calibration_feature(image, candidate.bbox, reference=(reference, previous.bbox))
                    prepared = calibration_image(image, candidate.nameplate_box) if polygon else None
                    if prepared is not None and self.assets.save(
                            frame=prepared[0], nameplate=prepared[1], feet=candidate.feet, body=candidate.bbox,
                            polygon=polygon, facing="right", owner=candidate.name, facing_confirmed=False,
                            expected=profile, input_gamma=prepared[2]):
                        self.log("人物外观已更新，正在重新锁定" if same_owner else "人物已自动标定（独立定位器）")
                        self.samples.clear()
                        if self.worker is not None and hasattr(self.assets, "cleanup"):
                            self.worker.submit(self.assets.cleanup)
                        return True
        if self.job is None and (profile is None or owner or same_owner) and now >= self.next_scan:
            if self.worker is None:
                self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="StandaloneRoleCalibration")
            image = frame.copy()
            future = self.worker.submit(self._read_identity, image, (), minimap, owner, refresh,
                                        same_owner=same_owner)
            self.job = future, image, now, scope
            self.next_scan = now + (1.5 if profile is not None and not self.samples and not refresh else .22)
        return False

    def _locator(self, profile, map_id, world_geometry):
        key = profile, map_id, id(world_geometry) if isinstance(world_geometry, dict) else world_geometry
        if self.key != key:
            if (self.locator is not None and self.key[:2] == key[:2]
                    and self.key[2] is None and world_geometry is not None):
                self.locator.attach_geometry(world_geometry)
                self.key = key
                return self.locator
            if self.locator is not None:
                self.locator.detector.reset_player_tracking()
            self.locator = PlayerLocator(profile, locator_settings(map_id), world_geometry)
            self.key = key
            self._clear_position(now=self.last_capture, reason="locator_replaced")
        return self.locator

    def _recent_facing(self, now):
        return self.last_facing if 0 <= now - self.last_facing_at <= _OCCLUSION_SECONDS else ""

    def _log_facing_calibration(self, now, event, reason, direction, *, walk=None, feet=None,
                                world=None, step_x=None, scores=None, winner=None,
                                previous_labels=None, detail=""):
        side = "left" if direction == -1 else "right" if direction == 1 else "-"
        key = side, reason
        if (event not in ("label_learned", "labels_reset")
                and 0 <= now - self._facing_log_at.get(key, -math.inf) < 1.):
            self._facing_log_suppressed[key] = self._facing_log_suppressed.get(key, 0) + 1
            return
        self._facing_log_at[key] = now
        suppressed = self._facing_log_suppressed.pop(key, 0)
        labels = self._walking_template_labels
        msg = (f"[朝向校准] event={event} reason={reason} direction={side} template_side={winner or '-'}"
               f" learned_left={labels.get(-1, '-')} learned_right={labels.get(1, '-')}")
        if scores is None:
            msg += " raw_left=- raw_right=- margin=-"
        else:
            right, left = scores
            msg += f" raw_left={left:.3f} raw_right={right:.3f} margin={abs(right-left):.3f}"
        if walk is None:
            msg += " walk_age_ms=- samples=-"
        else:
            msg += f" walk_age_ms={round((now-walk.start_at)*1000)} samples={walk.samples}"
        if world is None or walk is None:
            msg += " world_dx=- world_dy=-"
        else:
            msg += f" world_dx={world[0]-walk.world[0]:.2f} world_dy={world[1]-walk.world[1]:.2f}"
        if feet is None or walk is None:
            msg += " screen_dx=- screen_dy=-"
        else:
            msg += f" screen_dx={feet[0]-walk.feet[0]:.2f} screen_dy={feet[1]-walk.feet[1]:.2f}"
        if step_x is not None:
            msg += f" world_x_min={max(14., step_x*1.5):.2f}"
        if previous_labels is not None:
            msg += f" previous_left={previous_labels.get(-1, '-')} previous_right={previous_labels.get(1, '-')}"
        self.log(f"{msg} suppressed={suppressed}{detail}")

    def _observe_facing_walk(self, direction, winner, feet, now, sample, scores):
        basis, world, step_x = sample
        walk = self._facing_walk
        shift_x = 0. if walk is None else direction * (world[0] - walk.world[0])
        reason = ""
        if walk is None:
            reason = "walk_started"
        elif walk.direction != direction:
            reason = "direction_changed"
        elif walk.winner != winner:
            reason = "template_side_changed"
        elif walk.basis != basis:
            reason = "world_basis_changed"
        elif not 0 < now - walk.last_at <= .12:
            reason = "sample_gap"
        elif now - walk.start_at > .45:
            reason = "walk_window_expired"
        elif not -3. <= shift_x <= 80.:
            reason = "world_x_out_of_range"
        elif abs(world[1] - walk.world[1]) > 4.:
            reason = "world_y_shift"
        elif abs(feet[1] - walk.feet[1]) > 5.:
            reason = "screen_y_shift"
        sample_log = dict(walk=walk, feet=feet, world=world, step_x=step_x, scores=scores, winner=winner)
        if reason:
            self._facing_walk = _FacingWalk(direction, winner, basis, now, now, world, feet)
            if walk is None:
                sample_log["walk"] = self._facing_walk
            self._log_facing_calibration(now, "walk_reset" if walk else "sample", reason, direction, **sample_log)
            return
        walk.last_at = now
        walk.samples += 1
        screen_shift = direction * (feet[0] - walk.feet[0])
        if walk.samples < 3:
            reason = "insufficient_samples"
        elif not now - walk.start_at >= .12:
            reason = "walk_duration_short"
        elif not screen_shift >= 6.:
            reason = "screen_x_insufficient"
        elif not shift_x >= max(14., step_x * 1.5):
            reason = "world_x_insufficient"
        if reason:
            self._log_facing_calibration(now, "sample", reason, direction, **sample_log)
            return
        # Both commanded directions must independently produce real movement
        # and support opposite visual labels before either is usable.
        if self._walking_template_labels.get(-direction) == winner:
            previous = self._walking_template_labels.copy()
            self._walking_template_labels.clear()
            self._log_facing_calibration(now, "labels_reset", "opposite_label_collision", direction,
                                         previous_labels=previous, **sample_log)
        learned = self._walking_template_labels.get(direction) != winner
        self._walking_template_labels[direction] = winner
        if learned:
            reason = "calibration_complete" if len(self._walking_template_labels) == 2 else "side_confirmed"
            self._log_facing_calibration(now, "label_learned", reason, direction, **sample_log)
        else:
            self._log_facing_calibration(now, "sample", "side_already_confirmed", direction, **sample_log)

    def _facing(self, detector, frame, feet, now, facing_confirmed, direction, walk_sample,
                walk_blocker="no_fresh_world"):
        automatic_ready = len(self._walking_template_labels) == 2
        if not (facing_confirmed or automatic_ready or walk_sample is not None):
            walk = self._facing_walk
            self._facing_walk = None
            if walk is not None or direction in (-1, 1):
                side = direction if direction in (-1, 1) else walk.direction
                self._log_facing_calibration(now, "walk_reset" if walk else "sample", walk_blocker,
                                             side, walk=walk, feet=feet)
            return "", 0., 0., "auto_facing_unverified"
        # Reset the diagnostic scores, including calls that exit without a usable crop.
        detector.last_facing_scores = (0., 0.)
        previous_feature = detector.last_feature_bbox
        previous_feature_score = getattr(detector, "last_feature_score", None)
        try:
            face, _, _ = detector._detect_facing_direction(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), feet)
        finally:
            detector.last_feature_bbox = previous_feature
            detector.last_feature_score = previous_feature_score
        right, left = detector.last_facing_scores
        margin = abs(right - left)
        score = max(right, left)
        winner = "right" if right > left else "left"
        reliable = math.isfinite(score) and math.isfinite(margin) and face == winner
        if not (facing_confirmed or automatic_ready):
            if reliable and score >= .75 and margin >= .12:
                self._observe_facing_walk(direction, winner, feet, now, walk_sample, (right, left))
            else:
                walk = self._facing_walk
                self._facing_walk = None
                if not math.isfinite(score) or not math.isfinite(margin):
                    reason = "invalid_scores"
                elif right == left == 0.:
                    reason = "no_usable_template_scores"
                elif score < .75:
                    reason = "weak_template_score"
                elif margin < .12:
                    reason = "weak_template_margin"
                else:
                    reason = "template_side_unstable"
                self._log_facing_calibration(now, "walk_reset" if walk else "sample", reason, direction,
                                             walk=walk, feet=feet, world=walk_sample[1], step_x=walk_sample[2],
                                             scores=(right, left), winner=winner)
            if len(self._walking_template_labels) < 2:
                return "", 0., 0., "auto_facing_unverified"
        if reliable and score >= FACING_SWITCH_MIN_SCORE and margin >= FACING_SWITCH_MIN_MARGIN:
            if not facing_confirmed:
                face = "right" if face == self._walking_template_labels[1] else "left"
            self.last_facing, self.last_facing_at = face, now
            return face, score, margin, "manual_template" if facing_confirmed else "movement_calibrated_template"
        return self._recent_facing(now), 0., 0., "weak_template_match"

    @staticmethod
    def _white_flash(previous, frame, box):
        x, y, width, height = box
        x1, x2 = max(0, x), min(frame.shape[1], x + width)
        y1, y2 = max(0, y), min(frame.shape[0], y + height)
        if x1 >= x2 or y1 >= y2:
            return False
        current = frame[y1:y2, x1:x2]
        before = previous[y1:y2, x1:x2]
        washed_out = np.all(current >= 235, axis=2) & ~np.all(before >= 220, axis=2)
        return washed_out.mean() >= .20

    @staticmethod
    def _minimap_pixel_offset(world, reference, steps):
        if len(steps) != 2 or not all(math.isfinite(step) and step > 0 for step in steps):
            return None
        return tuple((current - origin) / step for current, origin, step in zip(world, reference, steps))

    @staticmethod
    def _minimap_vertical_motion(anchor, history, step):
        _, reference, anchor_stamp, _, _ = anchor
        heights = [reference[1]]
        heights.extend(world[1] for stamp, world in history if stamp > anchor_stamp)
        travel = [abs(right - left) / step for left, right in zip(heights, heights[1:])]
        net = abs(heights[-1] - heights[0]) / step
        return net >= .75 and net >= .85 * sum(travel) and sum(delta > .125 for delta in travel) >= 2

    def _combat_jitter_projection(self, context, prior, now, native_stamp, trace, anchor):
        if anchor is None:
            trace["jitter_reject_reason"] = "anchor_missing"
            return None
        basis, reference, last_sample, anchor_camera, anchor_feet = anchor
        if (context.get("map_id"), context.get("world_basis")) != basis:
            trace["jitter_reject_reason"] = "anchor_basis_changed"
            return None
        sample_age = now - last_sample
        if not 0 < sample_age <= .25 and not (
                self._settling_world_anchor is None
                and self._can_hold_stationary_anchor(context, prior, now, self.motion_reference[1])):
            trace["jitter_reject_reason"] = "anchor_not_current"
            return None

        history = prior.get("recent_raw_world", ())
        if len(history) < 3:
            trace["jitter_reject_reason"] = "history_too_short"
            return None
        if history[-1][0] != native_stamp or history[-1][1] != tuple(context["world"]):
            trace["jitter_reject_reason"] = "history_tail_not_current"
            return None
        if not _COMBAT_HISTORY_MIN_SPAN <= native_stamp - history[0][0] <= .25:
            trace["jitter_reject_reason"] = "history_span_out_of_bounds"
            return None
        if any(not 0 < right[0] - left[0] <= _COMBAT_HISTORY_MAX_GAP
               for left, right in zip(history, history[1:])):
            trace["jitter_reject_reason"] = "history_gap_out_of_bounds"
            return None

        steps = context.get("steps", (1., 1.))
        offsets = [self._minimap_pixel_offset(world, reference, steps) for _, world in history]
        if any(offset is None for offset in offsets):
            trace["jitter_reject_reason"] = "minimap_scale_invalid"
            return None
        camera = prior.get("camera_world")
        if anchor_camera is None or camera is None:
            trace["jitter_reject_reason"] = "camera_missing"
            return None
        scale = PlayerCameraPrior._scale(context)
        feet = self.motion_reference[1]
        point = tuple(foot + (origin - current) * scale
                      for foot, origin, current in zip(anchor_feet, anchor_camera, camera))

        # Only an isolated return-to-anchor blip may be ignored. The current
        # outlier can hold the display briefly, but is never fresh world proof.
        outliers = [i for i, offset in enumerate(offsets) if max(map(abs, offset)) > _COMBAT_JITTER_MINIMAP_PX]
        if outliers:
            index = outliers[0]
            supported = (len(outliers) == 1 and index > 0 and max(map(abs, offsets[index])) <= _COMBAT_OUTLIER_PX + 1e-6
                         and all(max(map(abs, offset)) <= .5 for i, offset in enumerate(offsets) if i != index))
            if supported and index < len(offsets) - 1:
                offsets[index] = offsets[index - 1]
                trace["jitter_mode"] = "isolated_outlier_recovered"
            elif (supported and self._settling_world_anchor is None and now - last_sample <= _COMBAT_HISTORY_MAX_GAP
                  and math.dist(point, feet) <= _LOST_STATIONARY_MAX_SCREEN_SHIFT):
                trace["jitter_mode"] = "awaiting_outlier_return"
                trace["jitter_reject_reason"] = "minimap_excursion"
                return point
            else:
                trace["jitter_reject_reason"] = "minimap_excursion"
                return None
        needs_settle = self._settling_world_anchor is not None
        for axis in zip(*offsets):
            if max(abs(value) for value in axis) <= .5:
                continue
            travel = sum(abs(right - left) for left, right in zip(axis, axis[1:]))
            net = abs(axis[-1] - axis[0])
            if net >= .5 and net >= .85 * travel:
                trace["jitter_reject_reason"] = "minimap_monotonic_motion"
                needs_settle = True
            elif not any(abs(value) <= .5 and native_stamp - stamp <= .12
                         for (stamp, _), value in zip(history, axis)):
                trace["jitter_reject_reason"] = "minimap_no_recent_return"
                needs_settle = True

        if not needs_settle:
            return point

        # A stopped sideways nudge must stay on the original floor. Project the
        # new measured position, while keeping the original confirmation limit.
        if max(abs(y) for _, y in offsets) > _COMBAT_SETTLED_VERTICAL_PX:
            return None
        point = tuple(value + (current - original) * scale
                      for value, current, original in zip(point, context["world"], reference))
        if not math.dist(point, feet) <= _LOST_STATIONARY_MAX_SCREEN_SHIFT:
            trace["jitter_reject_reason"] = "jitter_projection_drift"
            return None

        start = max((index for index, (stamp, _) in enumerate(history)
                     if native_stamp - stamp >= _COMBAT_SETTLED_WINDOW), default=0)
        recent = offsets[start:]
        # Allow quantization spread, but still reject a coherent displacement
        # in the last tenth of a second even if the latest interval was flat.
        tail_start = max((index for index, (stamp, _) in enumerate(history) if native_stamp - stamp >= .10),
                         default=0)
        tail = offsets[tail_start:]
        tail_moves = any(abs(axis[-1] - axis[0]) > .125 and abs(axis[-1] - axis[0]) >= .85 * sum(
            abs(r - l) for l, r in zip(axis, axis[1:])) for axis in zip(*tail))
        if (len(recent) >= 3 and native_stamp - history[start][0] >= _COMBAT_HISTORY_MIN_SPAN
                and all(max(axis) - min(axis) <= _COMBAT_SETTLED_SPREAD_PX for axis in zip(*recent))
                and not tail_moves):
            trace["jitter_mode"] = "settled_nudge"
            return point
        trace["jitter_mode"] = "awaiting_settle"
        return None

    def _can_hold_stationary_anchor(self, context, prior, now, measured_feet, *, allow_nudge=False):
        anchor = self._stationary_world_anchor
        if anchor is None:
            return False
        basis, reference, last_sample, anchor_camera, anchor_feet = anchor
        camera = prior.get("camera_world")
        if ((context.get("map_id"), context.get("world_basis")) != basis
                or not 0 < now - last_sample <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
                or anchor_camera is None or camera is None):
            return False

        history = prior.get("recent_raw_world") or ()
        if history and (history[-1] != (context["observed_at"], tuple(context["world"]))
                        or any(not 0 < right[0] - left[0] <= _COMBAT_HISTORY_MAX_GAP
                               for left, right in zip(history, history[1:]))):
            return False
        steps = context.get("steps", (1., 1.))
        samples = [sample for _, sample in history] or [context["world"]]
        offsets = [self._minimap_pixel_offset(sample, reference, steps) for sample in samples]
        if any(offset is None or not all(map(math.isfinite, offset)) for offset in offsets):
            return False
        horizontal_limit = _COMBAT_JITTER_MINIMAP_PX if allow_nudge else .5
        excursions = [index for index, (dx, dy) in enumerate(offsets)
                      if abs(dx) > horizontal_limit + 1e-6 or abs(dy) > _COMBAT_SETTLED_VERTICAL_PX + 1e-6]
        if excursions:
            if not allow_nudge:
                return False
            slight_jitter = len(excursions) <= 2 and all(
                abs(dx) <= horizontal_limit + 1e-6 and abs(dy) <= 1. + 1e-6 for dx, dy in offsets
            )
            if not slight_jitter:
                # A single larger quantization step can preserve the display
                # while the surrounding measurements remain near the anchor.
                if len(excursions) != 1 or excursions[0] == 0:
                    return False
                index = excursions[0]
                if (max(map(abs, offsets[index])) > _COMBAT_OUTLIER_PX + 1e-6
                        or any(abs(dx) > .5 + 1e-6 or abs(dy) > _COMBAT_SETTLED_VERTICAL_PX + 1e-6
                               for other, (dx, dy) in enumerate(offsets) if other != index)):
                    return False
                offsets[index] = offsets[index - 1]
        if allow_nudge:
            for axis, limit in zip(zip(*offsets), (1., .75)):
                steps = [abs(right - left) for left, right in zip(axis, axis[1:])]
                net = abs(axis[-1] - axis[0])
                if net >= limit and net >= .85 * sum(steps) and sum(step > .125 for step in steps) >= 2:
                    return False
        scale = PlayerCameraPrior._scale(context)
        projected = tuple(foot + (origin - current) * scale
                          for foot, origin, current in zip(anchor_feet, anchor_camera, camera))
        return math.dist(projected, measured_feet) <= _LOST_STATIONARY_MAX_SCREEN_SHIFT

    def _lost_stationary_owner(self, context, now, point, age, anchor_age, *, stationary_jitter=False):
        anchor = self._stationary_world_anchor
        if anchor is None or not 0 < age <= LOST_STATIONARY_S_MAX_AGE:
            return None
        basis, world, last_sample, anchor_camera, anchor_feet = anchor
        # A jitter projection has already revalidated the old reference
        # against a complete sequence of current minimap samples.
        sample_limit = STATIONARY_WORLD_ESTIMATE_MAX_AGE if stationary_jitter else .25
        if ((context.get("map_id"), context.get("world_basis")) != basis
                or not 0 < now - last_sample <= sample_limit):
            return None
        steps = context.get("steps", (1., 1.))
        if not stationary_jitter and any(abs(current - original) > min(max(1., abs(step)), 8.)
                                         for current, original, step in zip(context["world"], world, steps)):
            return None
        if math.dist(point, self.motion_reference[1]) > _LOST_STATIONARY_MAX_SCREEN_SHIFT:
            return None
        self._set_stationary_anchor((basis, world, now, anchor_camera, anchor_feet), "lost_stationary_revalidated")
        width, height = self.last_box[2:]
        x, y = point
        return (round(x - width / 2), round(y - height), width, height), max(age, anchor_age)

    @staticmethod
    def _world_screen_sample(context, prior, camera, native_stamp):
        basis = context.get("map_id"), context.get("world_basis")
        epoch, offset = camera.get("flow_epoch"), camera.get("flow_offset")
        flow_at, quality = camera.get("flow_at"), camera.get("flow_quality")
        scale = context.get("world_screen_scale", 1.)
        if (basis[1] is None or epoch is None or not camera.get("flow_valid")
                or not isinstance(offset, (tuple, list)) or len(offset) != 2
                or not all(math.isfinite(value) for value in offset)
                or not isinstance(flow_at, (float, int)) or not 0 <= native_stamp - flow_at <= .15
                or not isinstance(quality, (float, int)) or not .55 <= quality <= 1.
                or not isinstance(scale, (float, int)) or not .1 <= scale <= 32.
                or prior.get("frame_at") != native_stamp or not prior.get("anchored")
                or not prior.get("estimated") or prior.get("conflicted")):
            return None
        return basis, tuple(context["world"]), scale, epoch, tuple(offset)

    @staticmethod
    def _current_world_history(prior, world, native_stamp):
        history = prior.get("recent_raw_world") or ()
        if (len(history) < 2 or history[-1] != (native_stamp, world)
                or not 0 < native_stamp - history[0][0] <= .25
                or any(not 0 < right[0] - left[0] <= .15 for left, right in zip(history, history[1:]))):
            return ()
        return history

    def _world_observation_pose(self, frame, now, packet, prior, *, direction, movement_active):
        anchor = self._world_screen_anchor
        age = now - self.last_lock
        if anchor is None or packet.get("feature_identity_blocked") or not 0 < age <= _WORLD_OBSERVATION_SECONDS:
            return None
        native_stamp = now + self.clock_offset
        context = packet["world_context"]
        camera = packet.get("camera_diagnostics") or {}
        epoch = camera.get("flow_epoch")
        teleport_at = context.get("teleport_at", 0.)
        if ((context.get("map_id"), context.get("world_basis")) != anchor.basis
                or context.get("world_screen_scale", 1.) != anchor.scale
                or (epoch is not None and epoch != anchor.flow_epoch)
                or isinstance(teleport_at, (int, float)) and self.last_lock + self.clock_offset < teleport_at <= native_stamp):
            self._world_screen_anchor = self._last_world_projection = None
            self._world_screen_stationary = False
            return None
        sample = self._world_screen_sample(context, prior, camera, native_stamp)
        prior_age = prior.get("anchor_age")
        if (sample is None or not isinstance(prior_age, (float, int)) or not math.isfinite(prior_age)
                or abs(prior_age - age - anchor.prior_age) > .03
                or prior.get("source") not in ("background_flow", "world_stationary")):
            return None
        _, world, scale, _, flow = sample
        if direction not in (-1, 0, 1):
            return None
        steps = context.get("steps", (1., 1.))
        if len(steps) != 2 or not all(math.isfinite(step) and step > 0 for step in steps):
            return None
        history = self._current_world_history(prior, world, native_stamp)
        if not history:
            return None
        dx, dy = (current - base for current, base in zip(world, anchor.world))
        camera_dx, camera_dy = (current - base for current, base in zip(flow, anchor.flow_offset))
        # This projection supports one horizontal band. A change of platform
        # needs a new confirmed screen anchor even if the yellow dot survives.
        height_limit = min(6., steps[1] * .5)
        moving_y = (prior.get("yellow_moving") or (False, False))[1]
        if (moving_y and abs(dy) > height_limit) or abs(camera_dy) > 10.:
            self._world_screen_anchor = self._last_world_projection = None
            self._world_screen_stationary = False
            return None
        if (moving_y or abs(dy) > height_limit
                or any(abs(point[1] - anchor.world[1]) > height_limit for _, point in history)):
            return None
        tolerance = min(24., max(4., steps[0] * 1.25))
        if (abs(dx) > _WORLD_OBSERVATION_MAX_SPEED * age + tolerance
                or abs(camera_dx) > 18. + _WORLD_OBSERVATION_MAX_SPEED * age * scale):
            return None
        recent_dx = world[0] - history[0][1][0]
        moving_x = (prior.get("yellow_moving") or (False, False))[0]
        # movement_active can mean a jump or rope input, and the two input
        # getters can sample adjacent ticks. Require measured X travel when
        # a broader action is active but no horizontal direction is known.
        if (direction * recent_dx < -tolerance
                or (movement_active and not direction and (not moving_x or abs(recent_dx) < steps[0] * .5))
                or any(abs(right[1][0] - left[1][0]) >
                       tolerance + _WORLD_OBSERVATION_MAX_SPEED * (right[0] - left[0])
                       for left, right in zip(history, history[1:]))):
            return None
        previous = self._last_world_projection
        if previous is None:
            return None
        gap = now - previous.at
        if gap < 0 or (age > _CERTIFIED_WORLD_SECONDS and gap > _WORLD_SETTLING_SECONDS):
            return None
        step_dx = world[0] - previous.world[0]
        if direction * step_dx < -tolerance:
            return None
        if (abs(step_dx) > tolerance + _WORLD_OBSERVATION_MAX_SPEED * gap
                or abs(flow[0] - previous.flow_offset[0]) > 18. + _WORLD_OBSERVATION_MAX_SPEED * gap * scale):
            self._world_screen_anchor = self._last_world_projection = None
            self._world_screen_stationary = False
            return None
        point = (anchor.feet[0] + dx * scale + camera_dx, anchor.feet[1] + dy * scale + camera_dy)
        prior_point = prior.get("screen")
        height, width = frame.shape[:2]
        agreement = min(36., max(18., max(steps) * scale * 1.5))
        if (not (0 <= point[0] < width and 0 <= point[1] < height)
                or prior_point is None or not all(math.isfinite(value) for value in prior_point)
                or math.dist(point, prior_point) > agreement):
            return None
        self._last_world_projection = _WorldProjection(now, world, flow, point)
        return point

    def _settling_world_feet(self, frame, now, packet, prior):
        anchor = self._world_screen_anchor
        if (anchor is None or packet.get("feature_identity_blocked")
                or not _OCCLUSION_SECONDS < now - self.last_lock <= _WORLD_SETTLING_SECONDS):
            return None
        native_stamp = now + self.clock_offset
        context = packet["world_context"]
        basis = context.get("map_id"), context.get("world_basis")
        scale = context.get("world_screen_scale", 1.)
        if ((basis, scale) != (anchor.basis, anchor.scale) or context.get("horizontal_moving") is not False
                or prior.get("frame_at") != native_stamp
                or (prior.get("yellow_moving") or (False, False))[1]):
            return None
        camera = packet.get("camera_diagnostics") or {}
        flow_at, offset = camera.get("flow_at"), camera.get("flow_offset")
        point = prior.get("screen")
        height, width = frame.shape[:2]
        if (camera.get("flow_epoch") != anchor.flow_epoch or not camera.get("flow_valid")
                or not isinstance(flow_at, (int, float)) or not 0 <= native_stamp - flow_at <= .18
                or offset is None or not all(math.isfinite(value) for value in offset)
                or math.dist(offset, anchor.flow_offset) > 10.
                or point is None or not all(math.isfinite(value) for value in point)
                or not (0 <= point[0] < width and 0 <= point[1] < height)
                or abs(point[0] - anchor.feet[0]) > 16. or abs(point[1] - anchor.feet[1]) > 7.):
            return None
        steps = context.get("steps", (1., 1.))
        if len(steps) != 2 or not all(math.isfinite(step) and step > 0 for step in steps):
            return None
        history = self._current_world_history(prior, tuple(context["world"]), native_stamp)
        # A nudge as the keys settle can move the dot by a quantization cell.
        # Keep the last visual feet and never use this history for combat.
        limits = min(steps[0], 9. / scale), min(steps[1] * .5, 4. / scale)
        if not history or any(abs(value - base) > limit for _, world in history
                              for value, base, limit in zip(world, anchor.world, limits)):
            return None
        target = tuple(foot + (world - base) * scale + current - old
                       for foot, world, base, current, old in
                       zip(anchor.feet, context["world"], anchor.world, offset, anchor.flow_offset))
        quality = camera.get("flow_quality")
        stop = (anchor.feet if isinstance(quality, (int, float)) and .55 <= quality <= 1.
                and native_stamp - flow_at <= .15 and math.dist(target, anchor.feet) <= 6.
                and math.dist(target, point) <= 6. else None)
        return anchor.feet, stop

    def _minimap_only_hold(self, now, packet, prior):
        """Keep a screen point briefly when fresh yellow proves the pose has not moved."""
        anchor = self._world_screen_anchor
        if anchor is None:
            return None
        context = packet["world_context"]
        camera = packet.get("camera_diagnostics") or {}
        native_stamp = now + self.clock_offset
        flow_at, flow_offset = camera.get("flow_at"), camera.get("flow_offset")
        if ((context.get("map_id"), context.get("world_basis")) != anchor.basis
                or context.get("world_screen_scale", 1.) != anchor.scale
                or context.get("horizontal_moving") is not False
                or camera.get("flow_epoch") != anchor.flow_epoch
                or not camera.get("flow_valid") or not isinstance(flow_at, (int, float))
                or not .15 < native_stamp - flow_at <= .24
                or not isinstance(flow_offset, (tuple, list)) or len(flow_offset) != 2
                or not all(math.isfinite(value) for value in flow_offset)
                or math.dist(flow_offset, anchor.flow_offset) > 6.
                or prior.get("frame_at") != native_stamp or prior.get("stationary") != (True, True)
                or prior.get("yellow_moving") != (False, False)):
            return None
        steps = context.get("steps", ())
        if len(steps) != 2 or not all(math.isfinite(step) and step > 0 for step in steps):
            return None
        history = self._current_world_history(prior, tuple(context["world"]), native_stamp)
        if not history:
            return None
        limits = (min(steps[0] * .5, 4. / anchor.scale), min(steps[1] * .35, 3. / anchor.scale))
        if any(abs(value - reference) > limit for _, point in history
               for value, reference, limit in zip(point, anchor.world, limits)):
            return None
        return anchor.feet

    def _certified_world_pose(self, frame, now, packet, prior, *, fresh_native_world, world_blocker):
        """Verify that a fresh minimap/camera pair still describes the last stationary pose."""
        if not self._world_screen_stationary or now - self.last_lock > _CERTIFIED_WORLD_SECONDS:
            return None
        anchor = self._world_screen_anchor
        native_stamp = now + self.clock_offset
        context = packet.get("world_context") or {}
        sample = (self._world_screen_sample(context, prior, packet.get("camera_diagnostics") or {}, native_stamp)
                  if fresh_native_world and not world_blocker else None)
        steps = context.get("steps", (1., 1.))
        if (anchor is None or sample is None or context.get("horizontal_moving") is not False
                or len(steps) != 2 or not all(math.isfinite(step) and step > 0 for step in steps)):
            self._world_screen_stationary = False
            return None
        basis, world, scale, epoch, flow = sample
        limits = (min(steps[0] * .5, 6. / scale), min(steps[1] * .4, 4. / scale))
        history = tuple(row for row in prior.get("recent_raw_world") or ()
                        if row[0] >= self.last_lock + self.clock_offset)
        if ((basis, scale, epoch) != (anchor.basis, anchor.scale, anchor.flow_epoch)
                or math.dist(flow, anchor.flow_offset) > 8.
                or any(abs(value - base) > limit for _, point in (*history, (native_stamp, world))
                       for value, base, limit in zip(point, anchor.world, limits))):
            self._world_screen_stationary = False
            return None
        if (prior.get("stationary") != (True, True) or prior.get("yellow_moving") != (False, False)
                or len(history) < 3 or history[-1][0] - history[0][0] < .12):
            return None
        if now - self.last_lock <= _OCCLUSION_SECONDS:
            return None
        point = self._world_observation_pose(frame, now, packet, prior, direction=0, movement_active=False)
        if point is None:
            return None
        if math.dist(point, anchor.feet) > 12. or math.dist(point, prior["screen"]) > 8.:
            self._world_screen_stationary = False
            return None
        return point

    def _record_projection_sample(self, now, packet, context, prior, *, stream_epoch, feet=None):
        camera = packet.get("camera_diagnostics") or {}
        row = dict(
            capture_mono_s=now, stream_epoch=stream_epoch,
            world_observed_at=context.get("observed_at"), prior_at=prior.get("frame_at"),
            map_id=context.get("map_id"), world=context.get("world"),
            used_world=prior.get("world"), yellow_px=packet.get("yellow_subpixel"),
            minimap_box=packet.get("minimap_box"), minimap_steps=context.get("steps"),
            camera_world=prior.get("camera_world"), camera_velocity=prior.get("camera_velocity"),
            prior_source=prior.get("source"), flow_offset=camera.get("flow_offset"),
            flow_epoch=camera.get("flow_epoch"), flow_valid=camera.get("flow_valid"),
            flow_at=camera.get("flow_at"), flow_quality=camera.get("flow_quality"),
            prior_flow_quality=prior.get("flow_quality"), flow_age_ms=prior.get("flow_age_ms"),
            flow_extrapolated=camera.get("extrapolated"),
            scale=PlayerCameraPrior._scale(context), prior_screen=prior.get("screen"),
            visual_feet=tuple(feet) if feet is not None else None,
        )
        sample = context.get("world_basis"), row
        self._projection_history.append(sample)
        while now - self._projection_history[0][1]["capture_mono_s"] > _PROJECTION_TRACE_HISTORY_SECONDS:
            self._projection_history.popleft()
        if feet is not None:
            self._confirmed_projection_sample = sample

    @staticmethod
    def _projection_components(current, confirmed):
        if current is None or confirmed is None:
            return None
        basis, current = current
        anchor_basis, confirmed = confirmed
        if (basis is None or basis != anchor_basis or current["scale"] != confirmed["scale"]
                or current["stream_epoch"] != confirmed["stream_epoch"]):
            return None
        world, anchor_world = current["used_world"], confirmed["used_world"]
        camera, anchor_camera = current["camera_world"], confirmed["camera_world"]
        feet = confirmed["visual_feet"]
        if any(value is None for value in (world, anchor_world, camera, anchor_camera, feet)):
            return None
        scale = current["scale"]
        world_px = tuple((value - origin) * scale for value, origin in zip(world, anchor_world))
        camera_px = tuple((value - origin) * scale for value, origin in zip(camera, anchor_camera))
        residual = tuple((w - c) * scale - foot for w, c, foot in zip(anchor_world, anchor_camera, feet))
        return dict(world=world_px, camera=camera_px, anchor_residual=residual,
                    screen=tuple(w - c + r for w, c, r in zip(world_px, camera_px, residual)))

    def _actor_reacquire_feet(self, frame, now):
        if (self.motion_reference is None or self.last_box is None
                or not _OCCLUSION_SECONDS < now - self.last_lock <= _WORLD_SETTLING_SECONDS):
            return None
        previous, measured_feet = self.motion_reference
        if self._white_flash(previous, frame, self.last_box):
            return None
        feet = predict_actor_feet(previous, frame, self.last_box, measured_feet)
        height, width = frame.shape[:2]
        if (feet is not None and 0 <= feet[0] < width and 0 <= feet[1] < height
                and math.dist(feet, measured_feet) <= max(40., self.last_box[3] * .85)):
            return feet
        return None

    def _occluded(self, frame, now, packet, prior, *, stationary_symmetric_combat=False,
                  stationary_directional_combat=False, direction=0, movement_active=False,
                  fresh_native_world=False, actor_reacquire_feet=None):
        age = now - self.last_lock
        directional = stationary_directional_combat and not stationary_symmetric_combat
        stationary_blocker = ""
        if direction != 0 or movement_active:
            stationary_blocker = "movement_input"
        elif not (stationary_symmetric_combat or directional):
            stationary_blocker = "stationary_lease_unavailable"
        max_age = _OCCLUSION_SECONDS if stationary_blocker else STATIONARY_WORLD_ESTIMATE_MAX_AGE
        anchor_age = prior.get("anchor_age")
        context = packet.get("world_context") or {}
        native_stamp = now + self.clock_offset
        world_blocker = ""
        minimap_delta = projection_delta = None
        stationary_jitter = False
        if not context.get("map_id") or context.get("world") is None:
            world_blocker = "minimap_world_unavailable"
        elif not PlayerCameraPrior.fresh(context, native_stamp):
            world_blocker = "minimap_world_stale_or_invalid"

        anchor = self._settling_world_anchor or self._stationary_world_anchor
        minimap_reference = self._stationary_world_anchor or anchor
        if (not world_blocker and minimap_reference is not None
                and minimap_reference[0] == (context["map_id"], context.get("world_basis"))):
            minimap_delta = self._minimap_pixel_offset(
                context["world"], minimap_reference[1], context.get("steps", (1., 1.))
            )

        raw_point = prior.get("screen")
        history = prior.get("recent_raw_world") or ()
        trace = dict(
            raw_projected_feet=raw_point, applied_projected_feet=None, jitter_projected_feet=None,
            jitter_projection_delta_px=None, jitter_reject_reason="not_attempted", jitter_mode=None,
            confirmed_feet=self.motion_reference[1] if self.motion_reference is not None else None,
            confirmed_bbox=self.last_box, stationary_axes=prior.get("stationary"),
            stationary_age_s=prior.get("stationary_age_s"), yellow_moving_axes=prior.get("yellow_moving"),
            horizontal_moving=context.get("horizontal_moving"), direction=direction,
            stationary_combat_lease=stationary_symmetric_combat or directional,
            stationary_directional_combat_lease=directional, history_count=len(history),
            history_span_s=history[-1][0] - history[0][0] if history else None,
            history_max_gap_s=max((right[0] - left[0] for left, right in zip(history, history[1:])), default=None),
            confirmed_world_anchor_present=anchor is not None,
            anchor_camera_present=anchor is not None and anchor[3] is not None,
            current_camera_present=prior.get("camera_world") is not None,
        )

        def estimate(reason, **fields):
            trace.update(self._stationary_anchor_diagnostic())
            if (str(context.get("map_id")).lstrip("0") == "10004134"
                    and (world_blocker == "world_projection_drift" or reason == "minimap_excursion_pending")):
                camera = packet.get("camera_diagnostics") or {}
                current = self._projection_history[-1] if self._projection_history else None
                confirmed = self._confirmed_projection_sample
                reference = None
                reference_kind = None
                if minimap_reference is not None and minimap_reference[0] == (context.get("map_id"), context.get("world_basis")):
                    reference = minimap_reference[1]
                    reference_kind = "stationary_anchor"
                elif confirmed is not None and confirmed[0] == context.get("world_basis"):
                    reference = confirmed[1]["world"]
                    reference_kind = "last_confirmed_frame"
                steps = context.get("steps", (1., 1.))
                trace.update(
                    capture_mono_s=now, native_capture_s=native_stamp, world=context.get("world"),
                    used_world=prior.get("world"), camera_world=prior.get("camera_world"),
                    anchor_camera=anchor[3] if anchor is not None else None,
                    camera_velocity=prior.get("camera_velocity"), prior_source=prior.get("source"),
                    flow_quality=camera.get("flow_quality"), prior_flow_quality=prior.get("flow_quality"),
                    projection_anchor=confirmed[1] if confirmed is not None else None,
                    projection_samples_250ms=tuple(row for _, row in self._projection_history),
                    projection_components_px=self._projection_components(current, confirmed),
                    minimap_history_reference=reference_kind,
                    minimap_reference_world=reference,
                    recent_raw_world=tuple(
                        dict(observed_at=stamp, world=world,
                             offset_px=self._minimap_pixel_offset(world, reference, steps)
                             if reference is not None else None)
                        for stamp, world in history
                    ),
                )
            return dict(fields, estimate_diagnostic=RoleEstimateDiagnostic(
                reason, age if math.isfinite(age) else None, anchor_age, max_age, stationary_blocker, world_blocker,
                minimap_delta, projection_delta, stationary_jitter, stationarity_trace=trace))

        if self.motion_reference is None:
            return estimate("visual_anchor_missing")
        if not 0 < age <= _WORLD_OBSERVATION_SECONDS:
            self._clear_stationary_anchor("observation_window_expired" if age > 0 else "invalid_lock_age")
            self._world_screen_anchor = self._last_world_projection = None
            self._world_screen_stationary = False
            if not age > 0:
                return estimate("invalid_lock_age")
            return estimate("short_window_expired" if stationary_blocker else "world_window_expired")
        extended = age > _OCCLUSION_SECONDS
        previous, measured_feet = self.motion_reference
        height, width = frame.shape[:2]
        max_shift = max(40., self.last_box[3] * .85)

        def in_frame(point):
            if point is None:
                return False
            x, y = point
            return 0 <= x < width and 0 <= y < height

        def bounded(point):
            return in_frame(point) and math.dist(point, measured_feet) <= max_shift

        options = dict(last_bbox=self.last_box, facing=self._recent_facing(now))

        def current_projection():
            if fresh_native_world:
                return self._world_observation_pose(frame, now, packet, prior, direction=direction,
                                                    movement_active=movement_active)
            return None

        def verified_stop(feet):
            projected = current_projection()
            if projected is not None and math.dist(feet, projected) <= 6.:
                return tuple(feet)
            return None

        def world_observation(feet):
            trace["applied_projected_feet"] = feet
            return estimate("moving_world_observation", last_bbox=self.last_box, predicted_feet=feet,
                            prediction_source="world", patrol_stop_feet=feet)

        def short_estimate(provisional_reason=None):
            if self._white_flash(previous, frame, self.last_box):
                return estimate(provisional_reason or "flash_hold", **options,
                                predicted_feet=measured_feet, prediction_source="held",
                                patrol_stop_feet=None if provisional_reason else verified_stop(measured_feet))
            flow_feet = predict_actor_feet(previous, frame, self.last_box, measured_feet)
            if bounded(flow_feet):
                return estimate(provisional_reason or "optical_flow", **options,
                                predicted_feet=flow_feet, prediction_source="flow",
                                patrol_stop_feet=None if provisional_reason else verified_stop(flow_feet))
            return estimate(provisional_reason or "short_position_hold", **options)

        point = raw_point
        if point is not None and all(math.isfinite(value) for value in point):
            projection_delta = math.dist(point, measured_feet)
        if not stationary_blocker:
            if context.get("observed_at") != native_stamp:
                stationary_blocker = "world_observation_not_current"
            elif context.get("horizontal_moving") is not False:
                stationary_blocker = "horizontal_motion_unverified"
            elif prior.get("yellow_moving") != (False, False) or self._settling_world_anchor is not None:
                stationary_blocker = "minimap_motion_unverified"
            elif prior.get("stationary") != (True, True):
                stationary_blocker = "stationarity_unverified"

        if not world_blocker:
            if context.get("frame_at") != native_stamp or prior.get("frame_at") != native_stamp:
                world_blocker = "world_prior_not_current"
            elif projection_delta is not None and not in_frame(point):
                world_blocker = "world_screen_out_of_frame"
            elif not prior.get("estimated") or not prior.get("anchored") or projection_delta is None:
                world_blocker = "world_anchor_invalid"

        confirmed_anchor = self._stationary_world_anchor
        drift_sample = self._projection_drift_sample
        can_hold_drift_reference = (
            confirmed_anchor is not None and minimap_delta is not None and not world_blocker
            and not direction and not movement_active and context.get("horizontal_moving") is False
            and context.get("observed_at") == native_stamp
            and 0 < now - confirmed_anchor[2] <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
            and age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
        )
        drift_recovered = (
            drift_sample is not None and can_hold_drift_reference and bounded(raw_point)
            and 0 < native_stamp - drift_sample[0] <= _COMBAT_HISTORY_MAX_GAP
            and max(map(abs, minimap_delta)) <= .5
        )
        if drift_recovered:
            # The current dot and screen fit agree again. Exclude the already
            # rejected sample when rechecking the original stationary anchor.
            prior = dict(prior, recent_raw_world=tuple(row for row in history if row[0] != drift_sample[1]))
            trace["anchor_retained_reason"] = "projection_drift_recovered"

        if age > _CERTIFIED_WORLD_SECONDS:
            self._clear_stationary_anchor("certified_window_expired")
            self._world_screen_stationary = False
            observed = current_projection()
            if observed is not None:
                max_age = _WORLD_OBSERVATION_SECONDS
                return world_observation(observed)
            return estimate("short_window_expired" if stationary_blocker else "world_window_expired")

        certified = (self._certified_world_pose(
            frame, now, packet, prior, fresh_native_world=fresh_native_world, world_blocker=world_blocker)
            if not direction and not movement_active else None)
        if certified is not None:
            max_age = _CERTIFIED_WORLD_SECONDS
            stationary_blocker = ""
            trace["applied_projected_feet"] = certified
            return estimate("certified_stationary_world", last_bbox=self.last_box, predicted_feet=certified,
                            prediction_source="world", world_prediction_age_s=age,
                            world_prediction_limit_s=max_age, extended_world_estimate=True,
                            certified_stationary_world=True, patrol_stop_feet=certified)

        stationary_history = prior.get("recent_raw_world") or ()
        if (not world_blocker and minimap_delta is not None and stationary_history
                and stationary_blocker in ("", "minimap_motion_unverified", "stationarity_unverified")
                and stationary_history[-1] == (context["observed_at"], tuple(context["world"]))
                and self._minimap_vertical_motion(minimap_reference, stationary_history, context.get("steps", (1., 1.))[1])):
            stationary_blocker = "minimap_vertical_motion"

        # A tap without a held direction can still expose a bad yellow-dot
        # sample. Run the rejection check, never award a stationary lease.
        check_tap = movement_active and not direction
        if stationary_symmetric_combat and not world_blocker and (check_tap or stationary_blocker in (
                "", "minimap_motion_unverified", "stationarity_unverified")):
            jitter_projection = self._combat_jitter_projection(context, prior, now, native_stamp, trace, anchor)
            trace["jitter_projected_feet"] = jitter_projection
            if trace["jitter_mode"] == "awaiting_settle":
                stationary_blocker = stationary_blocker or "minimap_motion_unverified"
            if trace["jitter_mode"] == "awaiting_outlier_return":
                stationary_blocker = "minimap_outlier_pending"
                if (not movement_active and in_frame(jitter_projection)
                        and age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE):
                    trace["applied_projected_feet"] = jitter_projection
                    return estimate("minimap_outlier_pending", **options, predicted_feet=jitter_projection,
                                    prediction_source="held")
            elif not check_tap and in_frame(jitter_projection):
                jitter_delta = math.dist(jitter_projection, measured_feet)
                trace["jitter_projection_delta_px"] = jitter_delta
                if jitter_delta <= _LOST_STATIONARY_MAX_SCREEN_SHIFT:
                    point = jitter_projection
                    stationary_blocker = ""
                    stationary_jitter = True
                    max_age = STATIONARY_WORLD_JITTER_MAX_AGE
                    trace["jitter_reject_reason"] = None
                    if trace["jitter_mode"] == "settled_nudge":
                        self._set_stationary_anchor(anchor, "settled_nudge")
                else:
                    trace["jitter_reject_reason"] = "jitter_projection_drift"
            elif jitter_projection is not None:
                trace["jitter_reject_reason"] = "jitter_projection_out_of_frame"
        hold_projection_reference = False
        if not world_blocker and not bounded(point):
            world_blocker = "world_projection_drift"
            if can_hold_drift_reference and stationary_blocker != "minimap_vertical_motion":
                shift = tuple(projected - measured for projected, measured in zip(point, measured_feet))
                started_at = drift_sample[0] if drift_sample else native_stamp
                repeated_drift = drift_sample is not None and sum(
                    current * previous for current, previous in zip(shift, drift_sample[2])) > 0.
                if not repeated_drift and native_stamp - started_at <= _COMBAT_HISTORY_MAX_GAP:
                    # Leave the confirmed coordinates and timestamp untouched.
                    self._projection_drift_sample = started_at, native_stamp, shift
                    trace["anchor_retained_reason"] = "projection_drift_pending"
                    hold_projection_reference = True
        else:
            self._projection_drift_sample = None

        if trace["jitter_reject_reason"] == "minimap_excursion" and world_blocker != "world_projection_drift":
            # An outlier rejected by the stationary estimator cannot become
            # current world evidence via the raw short-window projection.
            stationary_blocker = stationary_blocker or "minimap_excursion_pending"
            if (not movement_active and not direction and context.get("observed_at") == native_stamp
                    and context.get("horizontal_moving") is False and prior.get("yellow_moving") == (False, False)
                    and age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
                    and anchor_age is not None and 0 <= anchor_age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
                    and in_frame(measured_feet) and bounded(raw_point)
                    and self._can_hold_stationary_anchor(context, prior, now, measured_feet, allow_nudge=True)):
                trace["applied_projected_feet"] = measured_feet
                return estimate("minimap_excursion_pending", **options, predicted_feet=measured_feet,
                                prediction_source="held")
            # The dot can jump by a full vertical pixel. Let that frame use
            # the visual grace period while keeping its world fit provisional.
            short_excursion = (
                not extended and not movement_active and projection_delta is not None
                and projection_delta <= _SHORT_EXCURSION_MAX_SCREEN_SHIFT
                and minimap_delta is not None
                and abs(minimap_delta[0]) <= _COMBAT_OUTLIER_PX + 1e-6
                and abs(minimap_delta[1]) <= _SHORT_EXCURSION_MAX_VERTICAL_PX + 1e-6
            )
            keep_reference = drift_recovered or (
                short_excursion and not direction and self._stationary_world_anchor is not None
                and 0 < now - self._stationary_world_anchor[2] <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
                and context.get("observed_at") == native_stamp and context.get("horizontal_moving") is False
                and projection_delta <= _LOST_STATIONARY_MAX_SCREEN_SHIFT
                and all(abs(delta) <= .5 + 1e-6 for delta in minimap_delta)
            )
            # A current dot back at the old position can keep the dated reference
            # for the next frame. The history rejection still makes this frame provisional.
            if keep_reference:
                self._settling_world_anchor = None
                trace["anchor_retained_reason"] = "excursion_returned"
            else:
                self._clear_stationary_anchor("excursion_clear")
            if short_excursion:
                max_age = _OCCLUSION_SECONDS
                return short_estimate("minimap_excursion_pending")
            return estimate("minimap_excursion_pending")
        if directional and not (world_blocker or stationary_blocker) and projection_delta > _LOST_STATIONARY_MAX_SCREEN_SHIFT:
            stationary_blocker = "directional_stationary_projection_drift"

        # Keep the dated reference through a weak sample. Only a verified
        # projection can make it current again or supply a lost-position vote.
        retain_anchor = (
            confirmed_anchor is not None
            and not world_blocker
            and stationary_blocker in ("", "minimap_motion_unverified", "stationarity_unverified",
                                       "directional_stationary_projection_drift")
            and age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
            and confirmed_anchor[0] == (context.get("map_id"), context.get("world_basis"))
            and 0 < now - confirmed_anchor[2] <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
            and minimap_delta is not None
            and all(math.isfinite(delta) and abs(delta) <= _COMBAT_OUTLIER_PX + 1e-6 for delta in minimap_delta)
        )
        lost_owner = None
        if (stationary_symmetric_combat and not stationary_blocker and not world_blocker
                and anchor_age is not None and 0 <= anchor_age <= LOST_STATIONARY_S_MAX_AGE):
            lost_owner = self._lost_stationary_owner(context, now, point, age, anchor_age,
                                                     stationary_jitter=stationary_jitter)
            if lost_owner is not None:
                trace["applied_projected_feet"] = tuple(point)
        if lost_owner is None and not (retain_anchor or hold_projection_reference or drift_recovered):
            self._clear_stationary_anchor(world_blocker or "retain_anchor_false", include_settling=False)
        # Retain the original reference while checking a small nudge. Pending
        # positions never qualify as lost-stationary attack evidence.
        if not movement_active and trace["jitter_mode"] == "awaiting_settle" and not world_blocker:
            basis, reference, _, anchor_camera, anchor_feet = anchor
            self._settling_world_anchor = basis, reference, now, anchor_camera, anchor_feet
        else:
            self._settling_world_anchor = None
        if not extended and world_blocker == "world_projection_drift":
            return short_estimate("world_projection_drift_pending")
        uncertain_projection = not stationary_jitter and projection_delta is not None and (
            projection_delta > _LOST_STATIONARY_MAX_SCREEN_SHIFT
        )
        if (retain_anchor and lost_owner is None and in_frame(measured_feet)
                and ((extended and stationary_blocker) or uncertain_projection)
                and anchor_age is not None and 0 <= anchor_age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE
                and self._can_hold_stationary_anchor(context, prior, now, measured_feet, allow_nudge=True)):
            # Keep the confirmed pose without publishing world position proof.
            trace["applied_projected_feet"] = measured_feet
            return estimate("stationary_anchor_hold", **options, predicted_feet=measured_feet,
                            prediction_source="held", directional_stationary_estimate=directional)
        if directional:
            if not (world_blocker or stationary_blocker) and age <= STATIONARY_WORLD_ESTIMATE_MAX_AGE and not retain_anchor:
                stationary_blocker = "directional_stationary_anchor_unavailable"
            if stationary_blocker or world_blocker:
                max_age = _OCCLUSION_SECONDS
        if (fresh_native_world and extended and lost_owner is None and not hold_projection_reference
                and (age > max_age or world_blocker or stationary_blocker)):
            observed = current_projection()
            if observed is not None:
                max_age = _WORLD_OBSERVATION_SECONDS
                return world_observation(observed)
            held = (self._settling_world_feet(frame, now, packet, prior)
                    if not direction and not movement_active else None)
            if held is not None:
                feet, stop = held
                max_age = _WORLD_SETTLING_SECONDS
                trace["applied_projected_feet"] = feet
                return estimate("world_settling_hold", last_bbox=self.last_box,
                                predicted_feet=feet, prediction_source="held", patrol_stop_feet=stop)
        if (fresh_native_world and extended and age <= _WORLD_SETTLING_SECONDS and lost_owner is None
                and not hold_projection_reference
                and (age > max_age or world_blocker or stationary_blocker)
                and not direction and not movement_active and not packet.get("feature_identity_blocked")):
            held_feet = self._minimap_only_hold(now, packet, prior)
            if held_feet is not None:
                max_age = _WORLD_SETTLING_SECONDS
                trace["applied_projected_feet"] = held_feet
                return estimate("world_settling_hold", last_bbox=self.last_box, predicted_feet=held_feet,
                                prediction_source="held")
        if age <= max_age:
            anchor_limit = max_age if extended else _OCCLUSION_SECONDS
            if not world_blocker and (anchor_age is None or not 0 <= anchor_age <= anchor_limit):
                world_blocker = "world_anchor_expired"
            if not world_blocker and (not extended or not stationary_blocker):
                trace["applied_projected_feet"] = tuple(point)
                return estimate("world_prediction", **options, predicted_feet=tuple(point), prediction_source="world",
                                world_prediction_age_s=age if stationary_symmetric_combat and not stationary_blocker else None,
                                world_prediction_limit_s=max_age, extended_world_estimate=extended,
                                directional_stationary_estimate=directional and extended,
                                patrol_stop_feet=verified_stop(point) if not extended else None)
        if (extended and age <= _WORLD_SETTLING_SECONDS and lost_owner is None
                and actor_reacquire_feet is not None and not packet.get("feature_identity_blocked")):
            max_age = _WORLD_SETTLING_SECONDS
            return estimate("actor_flow_hold", prediction_source="flow")
        if hold_projection_reference:
            return estimate("world_projection_drift_pending")
        if not age <= max_age:
            return estimate("short_window_expired" if max_age == _OCCLUSION_SECONDS else "world_window_expired",
                            lost_stationary_owner=lost_owner)

        if extended:
            return estimate(world_blocker or stationary_blocker, lost_stationary_owner=lost_owner)
        return short_estimate()

    def _log_nameplate_diagnostic(self, now, packet, *, map_id, stream_epoch, status,
                                  prediction_source='', estimate=None):
        report = packet.get("nameplate_diagnostics")
        if not report:
            return
        state = (self.scope_generation, map_id, stream_epoch, status)
        previous = self._nameplate_log_state
        self._nameplate_log_state = state
        changed = state != previous
        source = packet.get("detector_source") or report.get("source") or "none"
        if changed and (status != "confirmed" or (previous and previous[-1] != "confirmed")):
            event = "transition"
        elif source.startswith("two_stage_continuity_"):
            event = "continuity"
        elif status != "confirmed":
            event = "sample"
        else:
            return
        reason = estimate.reason if estimate is not None else None
        attempts = tuple((row["reason"], row.get("blocker"))
                         for row in report.get("continuity", ()))
        signature = source, reason, attempts
        last = self._nameplate_log_sample
        if not changed and last is not None:
            last_at, last_signature = last
            interval = 1. if signature == last_signature else .25
            if now - last_at < interval:
                return
        trace = dict(report, detector_source=source, prediction_source=prediction_source or None,
                     estimate_reason=reason)
        if estimate is not None:
            trace.update(world_blocker=estimate.world_blocker or None,
                         stationary_blocker=estimate.stationary_blocker or None,
                         lock_age_s=estimate.lock_age_s,
                         anchor_clear_reason=(estimate.stationarity_trace or {}).get("anchor_clear_reason"))
        try:
            details = json.dumps(trace, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            details = json.dumps(dict(detector_source=source, estimate_reason=reason, trace_error="serialization"))
        self._nameplate_log_sample = now, signature
        self.log(f"[名牌诊断] event={event} map={map_id or '-'} capture_epoch={stream_epoch if stream_epoch is not None else '-'}"
                 f" capture_mono_s={now:.6f} tracker_status={status} trace={details}")

    def update(self, frame, now, *, map_id=None, proposals=(), minimap_box=None, direction=0, stream_epoch=None,
               stationary_symmetric_combat=False, stationary_directional_combat=False, confirmed_map_id=None,
               movement_active=False, teleport_at=0.):
        profile, owner, facing_confirmed = self.assets.active()
        scope = profile, map_id, tuple(frame.shape[:2]), stream_epoch
        if scope != self.calibration_scope:
            if self.locator is not None and self.calibration_scope is not None and stream_epoch != self.calibration_scope[3]:
                self.locator.detector.reset_player_tracking()
            self.calibration_scope = scope
            self._has_captured_poses = bool(profile and (Path(profile) / "pose_walk_left.png").is_file())
            self.scope_generation += 1
            self.scope_started = now
            self._teleport_at = 0.
            self.samples.clear()
            self.next_scan = now
            self.last_capture = self.last_capture_received = float("-inf")
            self.duplicate_captures = 0
            self._clear_position(now=now)
        if direction or movement_active:
            self._world_screen_stationary = False
            self._visual_reacquire_anchor = None
        received = time.monotonic()
        if now <= self.last_capture:
            self.duplicate_captures += 1
            receive_age = received - self.last_capture_received
            age = self.last_capture - self.last_lock + receive_age
            within_receive_grace = (profile is not None and self.motion_reference is not None
                                    and self.last_box is not None
                                    and self.duplicate_captures <= _DUPLICATE_CAPTURE_MAX_FRAMES
                                    and 0 <= receive_age <= _DUPLICATE_CAPTURE_GRACE
                                    and self.last_capture - now <= _DUPLICATE_CAPTURE_GRACE)
            projection = self._last_world_projection
            feet, limit = None, _OCCLUSION_SECONDS
            if within_receive_grace and 0 <= age <= _OCCLUSION_SECONDS:
                feet = self.motion_reference[1]
            elif (within_receive_grace and projection is not None and projection.at == self.last_capture
                  and 0 <= age <= _WORLD_OBSERVATION_SECONDS):
                feet, limit = projection.feet, _WORLD_OBSERVATION_SECONDS
            if direction or movement_active:
                self._stationary_anchor_revoked = True
            if not within_receive_grace or age > _CERTIFIED_WORLD_SECONDS:
                self._clear_stationary_anchor("duplicate_capture_expired")
            if age > _WORLD_OBSERVATION_SECONDS:
                self._world_screen_anchor = self._last_world_projection = None
            walk = self._facing_walk
            if walk is not None and len(self._walking_template_labels) < 2:
                self._log_facing_calibration(self.last_capture, "sample", "capture_not_new",
                                             walk.direction, walk=walk)
            return RoleObservation(calibrated=profile is not None, identity=Path(profile).name if profile else None,
                                   last_bbox=self.last_box if feet is not None else None,
                                   predicted_feet=feet, prediction_source="held" if feet is not None else "",
                                   estimate_diagnostic=RoleEstimateDiagnostic(
                                       "capture_not_new", lock_age_s=age if math.isfinite(age) else None,
                                       limit_s=limit if feet is not None else None,
                                       stationarity_trace=self._stationary_anchor_diagnostic()))
        self.last_capture, self.last_capture_received = now, received
        self.duplicate_captures = 0
        # Transport acknowledgement is an invalidation signal, never proof
        # of the destination. Do not apply a command to an older capture.
        if (isinstance(teleport_at, (float, int)) and self.scope_started < teleport_at <= now
                and teleport_at > self._teleport_at):
            self._teleport_at = teleport_at
            if self.last_lock < teleport_at:
                self._clear_stationary_anchor("teleport_sent", now=now)
                self._visual_reacquire_anchor = self._confirmed_projection_sample = None
                self._projection_history.clear()
                self._world_screen_anchor = self._last_world_projection = None
                self._world_screen_stationary = False
                self.motion_reference = self.last_box = None
                self._facing_walk = None
                self.last_facing, self.last_facing_at = "", float("-inf")
        if self._stationary_anchor_revoked:
            self._clear_stationary_anchor("movement_during_duplicate_capture")
            self._stationary_anchor_revoked = False
        if self.refresh_appearance and self.refresh_until is None:
            self.refresh_until = now + 8.
        if self.refresh_appearance and now >= self.refresh_until:
            self.refresh_appearance = False
            self.scope_generation += 1
            self.samples.clear()
            self.log("未能更新人物外观，请露出本人名牌后重试")
        manual_refresh = self.refresh_appearance
        # A transient flash cannot downgrade a multi-pose profile to a single still.
        # Keep checking the HUD for a different owner, even with a pose profile.
        refresh = manual_refresh or bool(owner and not self._has_captured_poses
                                         and now - max(self.last_lock, self.scope_started) > 1.)
        if getattr(self, "collecting_poses", False):
            if self.job is not None or self.samples:
                self.job = None
                self.samples.clear()
        elif self._auto_calibrate(frame, now, (), minimap_box, profile, owner, self.scope_generation, refresh,
                                same_owner=manual_refresh):
            self.refresh_appearance = False
            profile, owner, facing_confirmed = self.assets.active()
        refresh_message = "正在重新锁定本人" if self.refresh_appearance else ""
        switching = owner and self.samples and self.samples[-1][2].name != owner and len(self.samples) >= 2
        geometry = self.geometry.get(map_id) if self.geometry is not None else None
        if profile is None or switching:
            self._clear_stationary_anchor("identity_switching" if switching else "calibration_unavailable")
            self._world_screen_anchor = self._last_world_projection = None
            self._world_screen_stationary = False
            message = refresh_message or ("正在自动识别新角色" if switching else "等待清晰的本人名牌")
            return RoleObservation(calibration_message=message,
                                   estimate_diagnostic=RoleEstimateDiagnostic("calibration_unavailable"))
        locator = self._locator(profile, map_id, geometry)
        locator.registered_minimap = (
            _subway_minimap_observation if map_id == confirmed_map_id == _SUBWAY_WRAITH_MAP else None
        )
        height, width = frame.shape[:2]
        header, hud = round(.08 * height), round(.86 * height)
        locator.settings["excluded_rois"] = [(0, 0, width, header), (0, hud, width, height - hud)]
        gamma = self.assets.input_gamma(profile) if hasattr(self.assets, "input_gamma") else 1.
        visual_frame = cv2.LUT(frame, _DIM_NAME_TABLE) if gamma == _DIM_NAME_GAMMA else None
        native_stamp = now + self.clock_offset
        search_anchor = self._visual_reacquire_anchor
        search_options = (
            {"visual_reacquire_anchor": search_anchor}
            if search_anchor is not None and confirmed_map_id == map_id
            and search_anchor.age_allows_reacquire(native_stamp) else {}
        )
        if self._teleport_at:
            search_options["teleport_at"] = self._teleport_at + self.clock_offset
        actor_reacquire_feet = self._actor_reacquire_feet(frame, now)
        if actor_reacquire_feet is not None:
            search_options["actor_reacquire_feet"] = actor_reacquire_feet
        _, packet = locator.process(frame, native_stamp, direction=direction, render=False,
                                     visual_frame=visual_frame, capture_epoch=stream_epoch, **search_options)
        yellow_diagnostic = packet.get("yellow_diagnostic")
        if yellow_diagnostic is not None:
            details = json.dumps(yellow_diagnostic, ensure_ascii=False, separators=(",", ":"))
            self.log(f"[小地图黄点诊断] map={map_id} state={yellow_diagnostic['state']} trace={details}")
        detector = locator.detector
        part = next((row for row in detector.player_parts if row[0] == "nametag_full"), None)
        tag = part[1] if part else None
        tracker_box = packet.get("minimap_box")
        dot = packet.get("yellow_subpixel")
        minimap_dot = (tracker_box[0] + dot[0], tracker_box[1] + dot[1]) if tracker_box and dot else None
        yellow_status = "黄点联动" if packet.get("world") is not None else "黄点已观测" if packet.get("yellow") else ""
        prior = packet.get("prior") or {}
        minimap_world = packet.get("registered_minimap_world")
        context = packet.get("world_context") or {}
        world_scope_current = (
            map_id is not None and map_id != _SUBWAY_WRAITH_MAP
            and confirmed_map_id == map_id and isinstance(geometry, dict)
            and str(geometry.get("map_id")).lstrip("0") == str(map_id).lstrip("0")
            and str(context.get("map_id")).lstrip("0") == str(map_id).lstrip("0")
        )
        fresh_native_world = (
            world_scope_current and packet.get("yellow")
            and context.get("frame_at") == context.get("observed_at") == native_stamp
            and PlayerCameraPrior.fresh(context, native_stamp)
        )
        if minimap_world is None and fresh_native_world:
            minimap_world = tuple(context["world"])
        if (search_anchor is not None and fresh_native_world and not search_anchor.matches_minimap(
                context.get("world_basis"), context["world"], context.get("steps", (1., 1.)))):
            self._visual_reacquire_anchor = None
        options = dict(nameplate_template=tag, identity=Path(profile).name, calibrated=True,
                       calibration_message=refresh_message, yellow_status=yellow_status,
                       search_bbox=prior.get("roi"), minimap_dot=minimap_dot,
                       minimap_world_sample=(now, *minimap_world) if minimap_world is not None else None)
        if packet.get("conflicted") or (prior.get("conflicted") and not packet.get("observed")):
            self._clear_position(now=now, reason="identity_conflict")
            diagnostic = RoleEstimateDiagnostic("identity_conflict")
            self._log_nameplate_diagnostic(now, packet, map_id=map_id, stream_epoch=stream_epoch,
                                          status="lost", estimate=diagnostic)
            return RoleObservation(**options, estimate_diagnostic=diagnostic)
        bbox, feet = packet.get("player_bbox"), packet.get("feet")
        visually_confirmed = (packet.get("name_loaded") and packet.get("observed") and bbox is not None
                              and feet is not None and detector.player_localization_is_fresh())
        if search_options and context.get("visual_reacquire_feet") is not None:
            diagnostic = packet.get("nameplate_diagnostics") or {}
            searched = (diagnostic.get("counts") or {}).get("visual_reacquire_scan")
            used = (diagnostic.get("selected") or {}).get("visual_reacquire_scan")
            recovered_by_scan = bool(used and visually_confirmed)
            event = "reacquired" if recovered_by_scan else "scan" if searched else "eligible"
            search_source = context.get("visual_reacquire_source", "stationary_anchor")
            search_at = (self.last_lock + self.clock_offset if search_source == "actor_flow"
                         else search_anchor.captured_at)
            search_key = search_source, search_at
            if self._visual_reacquire_logged_at != search_key:
                self._visual_reacquire_logged_at = search_key
                self._visual_reacquire_events.clear()
            if event not in self._visual_reacquire_events:
                self._visual_reacquire_events.add(event)
                self.log(f"[视觉重搜] event={event} map={map_id} capture_mono_s={now:.6f}"
                         f" anchor_age_ms={round(1000 * (native_stamp - search_at))}"
                         f" capture_epoch={stream_epoch} source={search_source}")
        if str(context.get("map_id")).lstrip("0") == "10004134":
            self._record_projection_sample(now, packet, context, prior, stream_epoch=stream_epoch,
                                           feet=feet if visually_confirmed else None)
        if not visually_confirmed:
            walk = self._facing_walk
            self._facing_walk = None
            # Directional estimates require current yellow position on the confirmed map.
            # The positional extension does not mint combat proof for an estimated or lost frame.
            directional = (stationary_directional_combat and minimap_world is not None
                           and isinstance(geometry, dict) and map_id is not None
                           and all(value is not None and str(value).lstrip("0") == str(map_id).lstrip("0")
                                   for value in (confirmed_map_id, geometry.get("map_id"), context.get("map_id"))))
            occluded = self._occluded(
                frame, now, packet, prior, stationary_symmetric_combat=stationary_symmetric_combat,
                stationary_directional_combat=directional, direction=direction, movement_active=movement_active,
                fresh_native_world=fresh_native_world, actor_reacquire_feet=actor_reacquire_feet)
            occlusion_diagnostic = occluded["estimate_diagnostic"]
            if (not facing_confirmed and len(self._walking_template_labels) < 2
                    and (walk is not None or direction in (-1, 1))):
                side = direction if direction in (-1, 1) else walk.direction
                self._log_facing_calibration(now, "walk_reset" if walk else "sample", "role_unconfirmed",
                                             side, walk=walk, detail=f" estimate_reason={occlusion_diagnostic.reason}")
            if (occlusion_diagnostic.stationary_blocker == "minimap_outlier_pending"
                    or occlusion_diagnostic.reason in ("stationary_anchor_hold", "minimap_excursion_pending",
                                                        "moving_world_observation", "world_settling_hold",
                                                        "actor_flow_hold", "world_projection_drift_pending")):
                options["minimap_world_sample"] = None
            elif occluded.get("certified_stationary_world"):
                options["minimap_world_sample"] = (now, *context["world"])
            estimated = occluded.get("last_bbox") is not None or occlusion_diagnostic.reason == "actor_flow_hold"
            self._log_nameplate_diagnostic(now, packet, map_id=map_id, stream_epoch=stream_epoch,
                                          status="estimated" if estimated else "lost",
                                          prediction_source=occluded.get("prediction_source", ""),
                                          estimate=occlusion_diagnostic)
            return RoleObservation(**occluded, **options)
        self._log_nameplate_diagnostic(now, packet, map_id=map_id, stream_epoch=stream_epoch, status="confirmed")
        self.last_box = tuple(bbox)
        self.last_lock = now
        self._projection_drift_sample = None
        feet = tuple(feet)
        self.motion_reference = frame, feet
        basis = context.get("world_basis")
        self._visual_reacquire_anchor = (
            VisualReacquireAnchor(native_stamp, stream_epoch, basis, tuple(context["world"]), feet)
            if fresh_native_world and not (direction or movement_active)
            and stream_epoch is not None and basis is not None else None
        )
        camera = packet.get("camera_diagnostics") or {}
        anchor_age = prior.get("anchor_age")
        prior_point = prior.get("screen")
        sample = (self._world_screen_sample(context, prior, camera, native_stamp)
                  if (fresh_native_world and isinstance(anchor_age, (float, int)) and 0 <= anchor_age <= .12
                      and isinstance(prior_point, (tuple, list)) and len(prior_point) == 2
                      and all(math.isfinite(value) for value in prior_point) and math.dist(feet, prior_point) <= 12.)
                  else None)
        self._world_screen_anchor = self._last_world_projection = None
        self._world_screen_stationary = False
        if sample is not None:
            basis, world, scale, epoch, flow = sample
            self._world_screen_anchor = _WorldScreenAnchor(basis, world, feet, scale, epoch, flow, anchor_age)
            self._last_world_projection = _WorldProjection(now, world, flow, feet)
            self._world_screen_stationary = not (direction or movement_active) and context.get("horizontal_moving") is False
        previous_anchor = self._stationary_world_anchor
        self._settling_world_anchor = None
        keep_stationary_anchor = False
        if not (direction or movement_active) and context.get("horizontal_moving") is not True:
            fresh = (context.get("map_id") and context.get("frame_at") == context.get("observed_at") == native_stamp
                     and context.get("horizontal_moving") is False and PlayerCameraPrior.fresh(context, native_stamp))
            basis = context.get("map_id"), context.get("world_basis")
            camera = prior.get("camera_world") if prior.get("frame_at") == native_stamp else None
            same_anchor = (previous_anchor is not None and (not basis[0] or basis == previous_anchor[0])
                           and 0 < now - previous_anchor[2] <= _CONFIRMED_WORLD_ANCHOR_GRACE
                           and math.dist(feet, previous_anchor[4]) <= 4)
            offset = (self._minimap_pixel_offset(context["world"], previous_anchor[1], context.get("steps", (1., 1.)))
                      if fresh and same_anchor else None)
            jump = max(map(abs, offset)) if offset is not None else 0.
            if same_anchor and (not fresh or camera is None or _COMBAT_JITTER_MINIMAP_PX < jump <= _COMBAT_OUTLIER_PX):
                # An independently confirmed nearby screen pose can retain the
                # last valid reference without renewing its world observation.
                keep_stationary_anchor = True
            elif fresh and jump <= _COMBAT_JITTER_MINIMAP_PX:
                self._set_stationary_anchor((basis, tuple(context["world"]), now, camera, feet),
                                            "confirmed_current_sample")
                keep_stationary_anchor = True
        if not keep_stationary_anchor:
            reason = "confirmed_motion" if direction or movement_active or context.get("horizontal_moving") is True else "confirmed_anchor_unavailable"
            self._clear_stationary_anchor(reason, include_settling=False)
        walk_sample = None
        if direction not in (-1, 1):
            walk_blocker = "horizontal_input_released"
        elif not movement_active:
            walk_blocker = "movement_inactive"
        elif not world_scope_current:
            walk_blocker = "world_scope_unavailable"
        elif not packet.get("yellow"):
            walk_blocker = "yellow_missing"
        elif not fresh_native_world:
            walk_blocker = "no_fresh_world"
        else:
            walk_blocker = "invalid_world_basis"
            steps = context.get("steps") or ()
            basis = context.get("world_basis")
            if basis is not None and len(steps) == 2 and math.isfinite(steps[0]) and steps[0] > 0:
                walk_sample = basis, tuple(context["world"]), steps[0]
        facing, face_score, face_margin, pose_status = self._facing(
            detector, frame if visual_frame is None else visual_frame, feet, now,
            facing_confirmed, direction, walk_sample, walk_blocker)
        nameplate_box = None
        evidence = ((packet.get("nameplate_diagnostics") or {}).get("selected") or {}).get("evidence") or {}
        source = packet.get("detector_source", "")
        if part is not None and "nametag" in source:
            self.last_named = now
            _, pixels, _, offset_x, offset_y = part
            height, width = pixels.shape[:2]
            nameplate_box = (round(feet[0] - width / 2 + offset_x), round(feet[1] - offset_y), width, height)
            if source == "nametag_text" and evidence.get("visible_plate") and evidence.get("strong_glyph"):
                nameplate_box = tuple(evidence["visible_plate"])
            x, y, w, h = nameplate_box
            if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
                nameplate_box = None
        feature = (packet.get("feature_identity") or {}).get("candidate") or {}
        score = evidence.get("glyph_score") if nameplate_box else feature.get("score")
        return RoleObservation(bbox=self.last_box, last_bbox=self.last_box, feet=feet, nameplate_box=nameplate_box,
                               facing=facing, face_score=face_score, face_margin=face_margin, pose_status=pose_status,
                               feature_bbox=packet.get("feature_bbox"), feature_score=packet.get("feature_score"),
                               score=float(score or .85), **options)
