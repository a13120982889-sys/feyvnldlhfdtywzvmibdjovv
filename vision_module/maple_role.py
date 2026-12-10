"""Publish fresh Maple_xfeat role observations with independent minimap checks."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .maple_auto_calibration import MapleAutoCalibration
from .maple_role_motion import predict_actor_feet
from .maple_xfeat_upstream.adapter import UpstreamPersonDetector
from .maple_xfeat_upstream.location.halcyon import create_localizer
from .maple_xfeat_upstream.location.localizer import Pose
from .maple_xfeat_upstream.location.player_state import PlayerState, compare_coordinates
from .maple_yellow import YellowWorldReference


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
    calibration_message: str = ""


def _nameplate_agreement(frame, template, box):
    """Check both overall and individual glyph agreement at the upstream candidate."""
    x, y, width, height = box
    patch = frame[y:y + height, x:x + width]
    if patch.shape != template.shape or height < 5:
        return 0., 0.
    reference = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    reference = reference.astype(np.float32) - cv2.GaussianBlur(reference.astype(np.float32), (0, 0), 1.1)
    patch = patch.astype(np.float32) - cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 1.1)
    overall = float(cv2.matchTemplate(patch, reference, cv2.TM_CCOEFF_NORMED)[0, 0])
    weakest = 1.
    # A strong overall score can hide one changed letter in a long name.
    for start in range(2, width - 4, 4):
        old, new = reference[2:-2, start:start + 5], patch[2:-2, start:start + 5]
        energy = float(np.linalg.norm(old))
        if energy < 20.:
            continue
        agreement = float(np.sum(old * new)) / (energy * max(1., float(np.linalg.norm(new))))
        weakest = min(weakest, agreement)
    return overall, weakest


def _nearby_competitor(body, proposals):
    x, y, w, h = body
    close = 0
    for confidence, (bx, by, bw, bh) in proposals:
        if (confidence >= .50 and abs((bx + bw / 2) - (x + w / 2)) <= max(w, bw)
                and abs((by + bh) - (y + h)) <= .55 * max(h, bh)):
            close += 1
    return close > 1


class MapleRoleTracker:
    def __init__(self, template_dir):
        self.detector = UpstreamPersonDetector(template_dir=template_dir)
        self.auto_calibration = MapleAutoCalibration(template_dir)
        self.world = PlayerState()
        self.map_id = self.camera = self.yellow = None
        self.profile_id = None
        self.reset_position()

    def reset_position(self, *, keep_display_box=False):
        self.detector.reset()
        self.world.reset()
        if self.camera is not None:
            self.camera.reset()
        if not keep_display_box:
            self.last_box = None
        self.last_named = -math.inf
        self.last_capture = -math.inf
        self.motion_reference = None
        self.bias = deque(maxlen=6)

    def close(self):
        self.auto_calibration.close()
        if self.camera is not None:
            self.camera.close()
        self.detector.close()

    def reload(self):
        self.detector.reload()
        self.reset_position()

    def _change_map(self, map_id):
        if map_id == self.map_id:
            return
        if self.camera is not None:
            self.camera.close()
        self.camera = self.yellow = None
        self.map_id = map_id
        self.reset_position()
        if map_id:
            self.camera = create_localizer(map_id)
            self.yellow = YellowWorldReference(map_id)

    def _continue_local_role(self, frame, now, proposals, observation):
        if self.motion_reference is None or not 0 <= now - self.last_named <= .60:
            return None
        stamp, previous, old_box, old_feet = self.motion_reference
        if not 0 < now - stamp <= .24:
            return None
        old_height = old_box[3]
        local = []
        for confidence, body in proposals:
            x, y, w, h = body
            if confidence < .50 or not .67 * old_height <= h <= 1.44 * old_height:
                continue
            feet = x + w / 2, y + h
            if math.dist(feet, old_feet) <= max(48., old_height * .90):
                local.append((body, feet))
        native = (observation if observation is not None and observation.feature_bbox is not None
                  and "nametag_full" in observation.vote_parts and observation.vote_score >= 1.45 else None)
        if not local and native is None:
            return None
        predicted = predict_actor_feet(previous, frame, old_box, old_feet)
        hits = []
        for body, feet in local:
            center = predicted if predicted is not None else old_feet
            radius = max(13., old_height * (.26 if predicted is not None else .47))
            if math.dist(feet, center) > radius or _nearby_competitor(body, proposals):
                continue
            match = self.detector.match_role_feature(frame, body)
            if match is not None and match[0] >= (.80 if predicted is not None else .93):
                hits.append((match[0], body, feet, match[1]))
        if hits:
            return hits[0] if len(hits) == 1 else None
        if native is None:
            return None
        if any(confidence >= .50 and math.dist((x + w / 2, y + h), native.feet) <= old_height * .75
               for confidence, (x, y, w, h) in proposals):
            return None
        center = predicted if predicted is not None else old_feet
        radius = max(10., old_height * .22)
        if math.dist(native.feet, center) > radius or math.dist(native.feet, old_feet) > old_height * .9:
            return None
        # Pets or hit effects can hide the body from YOLO. Require a fresh costume match
        # in addition to the upstream full-name vote and the short motion continuity.
        match = self.detector.match_role_feature(frame, native.bbox)
        if match is None or match[0] < (.89 if predicted is not None else .94):
            return None
        return match[0], native.bbox, native.feet, match[1]

    def update(self, frame, now, *, map_id=None, proposals=(), minimap_box=None):
        self._change_map(map_id)
        ready = self.detector.ready
        calibration_size = self.detector.frame_size if ready else None
        can_track = ready and (calibration_size is None or tuple(frame.shape[:2]) == calibration_size)
        if frame.shape[0] >= 480:
            automatic = self.auto_calibration.update(
                frame, now, proposals, profile_id=self.detector.profile_id,
                known_owner=self.detector.automatic_owner if ready else None, usable=can_track,
                recently_locked=now - self.last_named <= .30, map_id=map_id, minimap_box=minimap_box,
                stored_nameplate=self.detector.nameplate_template if ready else None,
            )
            if automatic.saved:
                can_track = self.detector.ready
            if automatic.nameplate_sample is not None:
                self.detector.use_recent_nameplate(*automatic.nameplate_sample)
            if not can_track or automatic.switching:
                return RoleObservation(calibration_message=automatic.message)
        elif not can_track:
            return RoleObservation(calibration_size=calibration_size)
        template = self.detector.nameplate_template
        identity = self.detector.profile_id
        if self.profile_id != identity:
            self.profile_id = identity
            self.reset_position()
        if now <= self.last_capture:
            return RoleObservation(last_bbox=self.last_box, nameplate_template=template,
                                   identity=identity, calibrated=True)
        if now - self.last_capture > 1. and math.isfinite(self.last_capture):
            self.reset_position(keep_display_box=True)
        self.last_capture = now
        observation = self.detector.observe(frame, captured_at=now)
        exclusions = [box for confidence, box in proposals if confidence >= .45]
        if observation is not None:
            exclusions.append(observation.bbox)
        if minimap_box is not None:
            exclusions.append(minimap_box)
        pose = self.camera.update(frame, timestamp=now, exclude=exclusions) if self.camera is not None else Pose()
        yellow = self.yellow.detect(frame) if self.yellow is not None else {"detected": False}
        status = "黄点已观测" if yellow.get("detected") else ""
        dot = yellow.get("screen_pixel")
        minimap_dot = tuple(dot) if yellow.get("detected") and dot is not None else None
        have_world_reference = yellow.get("raw_world") is not None
        bbox = tag = None
        score = 0.
        agrees = False
        known_name = False
        delta = None
        if observation is not None:
            tag = observation.nameplate_box
            overall, weakest = (_nameplate_agreement(frame, template, tag)
                                if tag is not None and template is not None else (0., 0.))
            known_name = observation.nameplate_verified or (overall >= .87 and weakest >= .76)
            if have_world_reference and pose.camera is not None:
                delta = np.add(pose.camera, observation.feet) - yellow["raw_world"]
            agrees = delta is not None and len(self.bias) >= 2 and bool(np.all(
                np.abs(delta - np.median(self.bias, axis=0)) <= (40., 29.)))
            if known_name and (delta is None or len(self.bias) < 2 or agrees):
                bbox = observation.bbox
                score = observation.nameplate_score
                self.last_named = now
                if delta is not None and abs(delta[0]) <= 55. and abs(delta[1]) <= 145.:
                    self.bias.append(delta)
            elif ((tag is None or (overall >= .85 and weakest >= .62))
                  and observation.feature_bbox is not None and agrees and now - self.last_named <= .55
                  and not _nearby_competitor(observation.bbox, proposals)):
                bbox = observation.bbox
                score = max(0., min(1., observation.vote_score))
        feet = observation.feet if bbox is not None else None
        feature = observation.feature_bbox if bbox is not None else None
        facing = observation.facing if bbox is not None else ""
        source = observation.source if bbox is not None else ""
        automatic_profile = isinstance(self.detector.automatic_owner, str)
        if bbox is None and delta is None and automatic_profile:
            continued = self._continue_local_role(frame, now, proposals, observation)
            if continued is not None:
                score, bbox, feet, feature = continued
                known_name, facing, source = False, "", "feature"
        if bbox is not None and automatic_profile:
            self.motion_reference = now, frame, bbox, feet
        measured = ({"screen": feet, "bbox": bbox, "calibrated": True,
                     "source": source, "feature_bbox": feature} if bbox else None)
        player = self.world.update(measured, pose, now)
        comparison = (compare_coordinates(player, yellow, yellow.get("body_reference_offset_y", 45.))
                      if have_world_reference else None)
        if agrees and comparison is not None and comparison["kind"] == "measurement_comparison":
            status = "黄点联动"
        if bbox is None:
            predicted_feet = tuple(player["screen"]) if player["status"] == "PREDICTED" else None
            return RoleObservation(last_bbox=self.last_box, identity=identity, nameplate_template=template,
                                   calibrated=True, yellow_status=status, predicted_feet=predicted_feet,
                                   search_bbox=getattr(observation, "search_bbox", None), minimap_dot=minimap_dot)
        self.last_box = bbox
        return RoleObservation(bbox, bbox, feet, tag if known_name else None,
                               template, identity, facing,
                               calibrated=True, yellow_status=status, score=score,
                               feature_bbox=feature, search_bbox=getattr(observation, "search_bbox", None),
                               predicted_feet=getattr(observation, "search_feet", None), minimap_dot=minimap_dot)
