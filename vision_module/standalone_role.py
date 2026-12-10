"""Run the standalone locator on Halcyon's capture stream."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import numpy as np

from map_title_match import register_wraith_minimap_artwork

from .cw_minimap import observe_yellow_dot
from .maple_auto_feature import build_calibration_feature
from .maple_auto_identity import AutoRoleIdentity
from .maple_role_motion import predict_actor_feet
from .player_localization_standalone.player_localization_lab.locator import PlayerLocator
from .player_localization_standalone.src.vision.player_camera_prior import PlayerCameraPrior
from .player_localization_standalone.src.vision.player_localizer import (
    FACING_SWITCH_MIN_MARGIN, FACING_SWITCH_MIN_SCORE,
)
from .player_localization_standalone.src.vision.player_name_identity import NameplateIdentity
from .player_localization_standalone.src.vision.tracker import TrackerResult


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
    extended_world_estimate: bool = False
    estimate_diagnostic: RoleEstimateDiagnostic | None = None
    lost_stationary_owner: tuple[tuple, float] | None = None


def locator_settings(map_id):
    return dict(profile="mscw", map_id=str(map_id or 0), hwnd=0, locate_yellow=True, locate_name=True,
                locate_feature=True, feature_threshold=.58, minimap_scale=1., minimap_roi=None,
                minimap_scale_fallbacks=(.975, .991),
                world_screen_scale=1., world_screen_scale_auto=True, base_speed=150., speed_percent=100.,
                excluded_rois=[], feature_identity_policy="balanced", yellow_algorithm="outlined",
                flow_resize_mode="two_stage")


_DIM_NAME_GAMMA = .60
_DIM_NAME_TABLE = np.rint(255 * (np.arange(256) / 255.) ** _DIM_NAME_GAMMA).astype(np.uint8)
_OCCLUSION_SECONDS = .20
STATIONARY_WORLD_ESTIMATE_MAX_AGE = .55
LOST_STATIONARY_S_MAX_AGE = 1.0
_COMBAT_JITTER_MINIMAP_PX = 1.5
_COMBAT_SETTLED_WINDOW = .16
_COMBAT_SETTLED_SPREAD_PX = .125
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
            if right - left < 48 or not 8 <= bottom - top <= 55:
                continue
            sample = frame[top:bottom, left:right]
            if gamma != 1.:
                sample = cv2.LUT(sample, _DIM_NAME_TABLE)
            if NameplateIdentity(sample).gray is not None:
                return (frame if gamma == 1. else cv2.LUT(frame, _DIM_NAME_TABLE),
                        (left, top, right - left, bottom - top), gamma)
    return None


class StandaloneRoleTracker:
    def __init__(self, assets, geometry=None, *, logger=None):
        self.assets = assets
        self.geometry = geometry
        self.log = logger or (lambda _: None)
        self.reader = AutoRoleIdentity()
        self.worker = None
        self.job = None
        self.samples = []
        self.next_scan = 0.
        self.calibration_scope = None
        self.scope_generation = 0
        self.scope_started = 0.
        self.last_capture = float("-inf")
        self.clock_offset = time.perf_counter() - time.monotonic()
        self.locator = None
        self.key = None
        self._clear_position()

    def _clear_position(self):
        self.last_box = self.motion_reference = None
        self._stationary_world_anchor = self._settling_world_anchor = None
        self.last_named = self.last_lock = self.last_facing_at = float("-inf")
        self.last_facing = ""

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
        if self.locator is not None:
            self.locator.detector.reset_player_tracking()
        if self.geometry is not None:
            self.geometry.close()

    def _read_identity(self, frame, proposals, minimap, known_name, refresh):
        name = self.reader.read_hud(frame)
        name = (name or known_name) if refresh else name
        if not name or (name == known_name and not refresh):
            return name, None
        return name, self.reader.identify(frame, proposals, name, minimap_box=minimap)

    def _auto_calibrate(self, frame, now, proposals, minimap, profile, owner, scope, refresh):
        if self.job is not None and self.job[0].done():
            future, image, stamp, old_scope = self.job
            self.job = None
            candidate = None
            if old_scope == scope and 0 <= now - stamp <= 1.8:
                try:
                    named, candidate = future.result()
                except (ImportError, OSError, RuntimeError, ValueError) as error:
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
                self.samples = self.samples[-3:]
                if len(self.samples) == 3:
                    _, reference, previous = self.samples[0]
                    polygon = build_calibration_feature(image, candidate.bbox, reference=(reference, previous.bbox))
                    prepared = calibration_image(image, candidate.nameplate_box) if polygon else None
                    if prepared is not None and self.assets.save(
                            frame=prepared[0], nameplate=prepared[1], feet=candidate.feet, body=candidate.bbox,
                            polygon=polygon, facing="right", owner=candidate.name, facing_confirmed=False,
                            expected=profile, input_gamma=prepared[2]):
                        self.log("人物已自动标定（独立定位器）")
                        self.samples.clear()
                        return True
        if self.job is None and proposals and (profile is None or owner) and now >= self.next_scan:
            if self.worker is None:
                self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="StandaloneRoleCalibration")
            image = frame.copy()
            future = self.worker.submit(self._read_identity, image, tuple(proposals), minimap, owner, refresh)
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
            self._clear_position()
        return self.locator

    def _recent_facing(self, now):
        return self.last_facing if 0 <= now - self.last_facing_at <= _OCCLUSION_SECONDS else ""

    def _facing(self, detector, frame, feet, now, facing_confirmed):
        if not facing_confirmed:
            return "", 0., 0.
        # Reset the diagnostic scores, including calls that exit without a usable crop.
        detector.last_facing_scores = (0., 0.)
        previous_feature = detector.last_feature_bbox
        try:
            face, _, _ = detector._detect_facing_direction(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), feet)
        finally:
            detector.last_feature_bbox = previous_feature
        right, left = detector.last_facing_scores
        margin = abs(right - left)
        score = max(right, left)
        winner = "right" if right > left else "left"
        if (math.isfinite(score) and math.isfinite(margin) and face == winner
                and score >= FACING_SWITCH_MIN_SCORE and margin >= FACING_SWITCH_MIN_MARGIN):
            self.last_facing, self.last_facing_at = face, now
            return face, score, margin
        return self._recent_facing(now), 0., 0.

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

    def _combat_jitter_projection(self, context, prior, now, native_stamp, trace):
        anchor = self._stationary_world_anchor or self._settling_world_anchor
        if anchor is None:
            trace["jitter_reject_reason"] = "anchor_missing"
            return None
        basis, reference, last_sample, anchor_camera = anchor
        if (context.get("map_id"), context.get("world_basis")) != basis:
            trace["jitter_reject_reason"] = "anchor_basis_changed"
            return None
        if not 0 < now - last_sample <= .25:
            trace["jitter_reject_reason"] = "anchor_not_current"
            return None

        history = prior.get("recent_raw_world", ())
        if len(history) < 3:
            trace["jitter_reject_reason"] = "history_too_short"
            return None
        if history[-1][0] != native_stamp or history[-1][1] != tuple(context["world"]):
            trace["jitter_reject_reason"] = "history_tail_not_current"
            return None
        if not .16 <= native_stamp - history[0][0] <= .25:
            trace["jitter_reject_reason"] = "history_span_out_of_bounds"
            return None
        if any(not 0 < right[0] - left[0] <= .12 for left, right in zip(history, history[1:])):
            trace["jitter_reject_reason"] = "history_gap_out_of_bounds"
            return None

        steps = context.get("steps", (1., 1.))
        offsets = [self._minimap_pixel_offset(world, reference, steps) for _, world in history]
        if any(offset is None for offset in offsets):
            trace["jitter_reject_reason"] = "minimap_scale_invalid"
            return None
        if not all(abs(value) <= _COMBAT_JITTER_MINIMAP_PX for offset in offsets for value in offset):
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

        camera = prior.get("camera_world")
        if anchor_camera is None or camera is None:
            trace["jitter_reject_reason"] = "camera_missing"
            return None
        scale = PlayerCameraPrior._scale(context)
        feet = self.motion_reference[1]
        point = tuple(foot + (origin - current) * scale
                      for foot, origin, current in zip(feet, anchor_camera, camera))
        if not needs_settle:
            return point

        # A stopped sideways nudge must stay on the original floor. Project the
        # new measured position, while keeping the original confirmation limit.
        if max(abs(y) for _, y in offsets) > _COMBAT_SETTLED_SPREAD_PX:
            return None
        point = tuple(value + (current - original) * scale
                      for value, current, original in zip(point, context["world"], reference))
        if not math.dist(point, feet) <= _LOST_STATIONARY_MAX_SCREEN_SHIFT:
            trace["jitter_reject_reason"] = "jitter_projection_drift"
            return None

        start = max((index for index, (stamp, _) in enumerate(history)
                     if native_stamp - stamp >= _COMBAT_SETTLED_WINDOW), default=0)
        recent = offsets[start:]
        if (len(recent) >= 3
                and all(max(axis) - min(axis) <= _COMBAT_SETTLED_SPREAD_PX for axis in zip(*recent))):
            trace["jitter_mode"] = "settled_nudge"
            return point
        trace["jitter_mode"] = "awaiting_settle"
        return None

    def _lost_stationary_owner(self, context, now, point, age, anchor_age, *, stationary_jitter=False):
        anchor = self._stationary_world_anchor
        self._stationary_world_anchor = None
        if anchor is None or not 0 < age <= LOST_STATIONARY_S_MAX_AGE:
            return None
        basis, world, last_sample, anchor_camera = anchor
        if ((context.get("map_id"), context.get("world_basis")) != basis
                or not 0 < now - last_sample <= .25):
            return None
        steps = context.get("steps", (1., 1.))
        if not stationary_jitter and any(abs(current - original) > min(max(1., abs(step)), 8.)
                                         for current, original, step in zip(context["world"], world, steps)):
            return None
        if math.dist(point, self.motion_reference[1]) > _LOST_STATIONARY_MAX_SCREEN_SHIFT:
            return None
        self._stationary_world_anchor = basis, world, now, anchor_camera
        width, height = self.last_box[2:]
        x, y = point
        return (round(x - width / 2), round(y - height), width, height), max(age, anchor_age)

    def _occluded(self, frame, now, packet, prior, *, stationary_symmetric_combat=False, direction=0):
        age = now - self.last_lock
        stationary_blocker = ""
        if direction != 0:
            stationary_blocker = "movement_input"
        elif not stationary_symmetric_combat:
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

        anchor = self._stationary_world_anchor or self._settling_world_anchor
        if not world_blocker and anchor is not None and anchor[0] == (context["map_id"], context.get("world_basis")):
            minimap_delta = self._minimap_pixel_offset(context["world"], anchor[1], context.get("steps", (1., 1.)))

        raw_point = prior.get("screen")
        history = prior.get("recent_raw_world") or ()
        trace = dict(
            raw_projected_feet=raw_point, applied_projected_feet=None, jitter_projected_feet=None,
            jitter_projection_delta_px=None, jitter_reject_reason="not_attempted", jitter_mode=None,
            confirmed_feet=self.motion_reference[1] if self.motion_reference is not None else None,
            confirmed_bbox=self.last_box, stationary_axes=prior.get("stationary"),
            stationary_age_s=prior.get("stationary_age_s"), yellow_moving_axes=prior.get("yellow_moving"),
            horizontal_moving=context.get("horizontal_moving"), direction=direction,
            stationary_combat_lease=stationary_symmetric_combat, history_count=len(history),
            history_span_s=history[-1][0] - history[0][0] if history else None,
            history_max_gap_s=max((right[0] - left[0] for left, right in zip(history, history[1:])), default=None),
            confirmed_world_anchor_present=anchor is not None,
            anchor_camera_present=anchor is not None and anchor[3] is not None,
            current_camera_present=prior.get("camera_world") is not None,
        )

        def estimate(reason, **fields):
            return dict(fields, estimate_diagnostic=RoleEstimateDiagnostic(
                reason, age if math.isfinite(age) else None, anchor_age, max_age, stationary_blocker, world_blocker,
                minimap_delta, projection_delta, stationary_jitter, stationarity_trace=trace))

        if self.motion_reference is None:
            return estimate("visual_anchor_missing")
        if not 0 < age <= max(max_age, LOST_STATIONARY_S_MAX_AGE):
            self._stationary_world_anchor = self._settling_world_anchor = None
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

        if not world_blocker and stationary_blocker in ("", "minimap_motion_unverified", "stationarity_unverified"):
            jitter_projection = self._combat_jitter_projection(context, prior, now, native_stamp, trace)
            trace["jitter_projected_feet"] = jitter_projection
            if trace["jitter_mode"] == "awaiting_settle":
                stationary_blocker = stationary_blocker or "minimap_motion_unverified"
            if in_frame(jitter_projection):
                jitter_delta = math.dist(jitter_projection, measured_feet)
                trace["jitter_projection_delta_px"] = jitter_delta
                if jitter_delta <= _LOST_STATIONARY_MAX_SCREEN_SHIFT:
                    point = jitter_projection
                    stationary_blocker = ""
                    stationary_jitter = True
                    trace["jitter_reject_reason"] = None
                    if trace["jitter_mode"] == "settled_nudge":
                        self._stationary_world_anchor = anchor
                else:
                    trace["jitter_reject_reason"] = "jitter_projection_drift"
            elif jitter_projection is not None:
                trace["jitter_reject_reason"] = "jitter_projection_out_of_frame"
        if not world_blocker and not bounded(point):
            world_blocker = "world_projection_drift"

        lost_owner = None
        if (not stationary_blocker and not world_blocker
                and anchor_age is not None and 0 <= anchor_age <= LOST_STATIONARY_S_MAX_AGE):
            lost_owner = self._lost_stationary_owner(context, now, point, age, anchor_age,
                                                     stationary_jitter=stationary_jitter)
            if lost_owner is not None:
                trace["applied_projected_feet"] = tuple(point)
        else:
            self._stationary_world_anchor = None
        # Retain the original reference while checking a small nudge. Pending
        # positions never qualify as lost-stationary attack evidence.
        if trace["jitter_mode"] == "awaiting_settle" and not world_blocker:
            basis, reference, _, anchor_camera = anchor
            self._settling_world_anchor = basis, reference, now, anchor_camera
        else:
            self._settling_world_anchor = None
        if not age <= max_age:
            return estimate("short_window_expired" if max_age == _OCCLUSION_SECONDS else "world_window_expired",
                            lost_stationary_owner=lost_owner)

        anchor_limit = STATIONARY_WORLD_ESTIMATE_MAX_AGE if extended else _OCCLUSION_SECONDS
        if not world_blocker and (anchor_age is None or not 0 <= anchor_age <= anchor_limit):
            world_blocker = "world_anchor_expired"
        if not world_blocker and (not extended or not stationary_blocker):
            trace["applied_projected_feet"] = tuple(point)
            return estimate("world_prediction", **options, predicted_feet=tuple(point), prediction_source="world",
                            world_prediction_age_s=age if not stationary_blocker else None,
                            extended_world_estimate=extended)
        if extended:
            return estimate(world_blocker or stationary_blocker, lost_stationary_owner=lost_owner)
        if self._white_flash(previous, frame, self.last_box):
            return estimate("flash_hold", **options, predicted_feet=measured_feet, prediction_source="held")
        point = predict_actor_feet(previous, frame, self.last_box, measured_feet)
        if bounded(point):
            return estimate("optical_flow", **options, predicted_feet=point, prediction_source="flow")
        return estimate("short_position_hold", **options)

    def update(self, frame, now, *, map_id=None, proposals=(), minimap_box=None, direction=0, stream_epoch=None,
               stationary_symmetric_combat=False, confirmed_map_id=None):
        profile, owner, facing_confirmed = self.assets.active()
        scope = profile, map_id, tuple(frame.shape[:2]), stream_epoch
        if scope != self.calibration_scope:
            if self.locator is not None and self.calibration_scope is not None and stream_epoch != self.calibration_scope[3]:
                self.locator.detector.reset_player_tracking()
            self.calibration_scope = scope
            self.scope_generation += 1
            self.scope_started = now
            self.samples.clear()
            self.next_scan = now
            self.last_capture = float("-inf")
            self._clear_position()
        if now <= self.last_capture:
            self._settling_world_anchor = None
            return RoleObservation(calibrated=profile is not None, identity=Path(profile).name if profile else None,
                                   estimate_diagnostic=RoleEstimateDiagnostic("capture_not_new"))
        self.last_capture = now
        refresh = bool(owner and now - max(self.last_lock, self.scope_started) > 1.)
        if self._auto_calibrate(frame, now, proposals, minimap_box, profile, owner, self.scope_generation, refresh):
            profile, owner, facing_confirmed = self.assets.active()
        switching = owner and self.samples and self.samples[-1][2].name != owner and len(self.samples) >= 2
        geometry = self.geometry.get(map_id) if self.geometry is not None else None
        if profile is None or switching:
            self._stationary_world_anchor = self._settling_world_anchor = None
            return RoleObservation(calibration_message="正在自动识别新角色" if switching else "等待清晰的本人名牌",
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
        _, packet = locator.process(frame, now + self.clock_offset, direction=direction, render=False,
                                    visual_frame=visual_frame)
        detector = locator.detector
        part = next((row for row in detector.player_parts if row[0] == "nametag_full"), None)
        tag = part[1] if part else None
        tracker_box = packet.get("minimap_box")
        dot = packet.get("yellow_subpixel")
        minimap_dot = (tracker_box[0] + dot[0], tracker_box[1] + dot[1]) if tracker_box and dot else None
        yellow_status = "黄点联动" if packet.get("world") is not None else "黄点已观测" if packet.get("yellow") else ""
        prior = packet.get("prior") or {}
        minimap_world = packet.get("registered_minimap_world")
        options = dict(nameplate_template=tag, identity=Path(profile).name, calibrated=True,
                       yellow_status=yellow_status, search_bbox=prior.get("roi"), minimap_dot=minimap_dot,
                       minimap_world_sample=(now, *minimap_world) if minimap_world is not None else None)
        if packet.get("conflicted") or (prior.get("conflicted") and not packet.get("observed")):
            self._clear_position()
            return RoleObservation(**options, estimate_diagnostic=RoleEstimateDiagnostic("identity_conflict"))
        bbox, feet = packet.get("player_bbox"), packet.get("feet")
        if (not packet.get("name_loaded") or not packet.get("observed") or bbox is None or feet is None
                or not detector.player_localization_is_fresh()):
            occluded = self._occluded(
                frame, now, packet, prior, stationary_symmetric_combat=stationary_symmetric_combat,
                direction=direction)
            return RoleObservation(**occluded, **options)
        self.last_box = tuple(bbox)
        self.last_lock = now
        feet = tuple(feet)
        self.motion_reference = frame, feet
        self._stationary_world_anchor = self._settling_world_anchor = None
        context = packet.get("world_context") or {}
        native_stamp = now + self.clock_offset
        if (direction == 0 and context.get("map_id") and context.get("frame_at") == native_stamp
                and context.get("observed_at") == native_stamp and context.get("horizontal_moving") is False
                and PlayerCameraPrior.fresh(context, native_stamp)):
            basis = context["map_id"], context.get("world_basis")
            camera = prior.get("camera_world") if prior.get("frame_at") == native_stamp else None
            self._stationary_world_anchor = basis, tuple(context["world"]), now, camera
        facing, face_score, face_margin = self._facing(
            detector, frame if visual_frame is None else visual_frame, feet, now, facing_confirmed)
        nameplate_box = None
        source = packet.get("detector_source", "")
        if part is not None and "nametag" in source:
            self.last_named = now
            _, pixels, _, offset_x, offset_y = part
            height, width = pixels.shape[:2]
            nameplate_box = (round(feet[0] - width / 2 + offset_x), round(feet[1] - offset_y), width, height)
            x, y, w, h = nameplate_box
            if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
                nameplate_box = None
        evidence = ((packet.get("nameplate_diagnostics") or {}).get("selected") or {}).get("evidence") or {}
        feature = (packet.get("feature_identity") or {}).get("candidate") or {}
        score = evidence.get("glyph_score") if nameplate_box else feature.get("score")
        return RoleObservation(bbox=self.last_box, last_bbox=self.last_box, feet=feet, nameplate_box=nameplate_box,
                               facing=facing, face_score=face_score, face_margin=face_margin,
                               feature_bbox=packet.get("feature_bbox"), score=float(score or .85), **options)
