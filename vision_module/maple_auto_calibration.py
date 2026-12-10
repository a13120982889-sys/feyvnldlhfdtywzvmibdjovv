"""Build a Maple_xfeat calibration from independently identified own characters."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import cv2

from .maple_auto_feature import build_calibration_feature
from .maple_auto_identity import AutoRoleIdentity
from .maple_xfeat_upstream.adapter import save_upstream_calibration


@dataclass(frozen=True)
class AutoCalibrationStatus:
    saved: bool = False
    switching: bool = False
    message: str = "自动识别本人"
    nameplate_sample: tuple | None = None


def _nameplate_similarity(template, frame, nameplate):
    x, y, w, h = nameplate
    height, width = template.shape[:2]
    left, top = max(0, round(x + w / 2 - width / 2) - 8), max(0, round(y + h / 2 - height / 2) - 5)
    patch = frame[top:top + height + 10, left:left + width + 16]
    if patch.shape[0] < height or patch.shape[1] < width:
        return 0.
    return cv2.minMaxLoc(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED))[1]


class MapleAutoCalibration:
    def __init__(self, template_dir):
        self.template_dir = template_dir
        self.reader = AutoRoleIdentity()
        self.executor = None
        self.pending = None
        self.scope = None
        self.generation = 0
        self.last_frame_at = -math.inf
        self.next_sample_at = -math.inf
        self.samples = deque(maxlen=3)
        self.hud_name = None
        self.hud_repeats = 0
        self.switching = False
        self.inherited_owner = None
        self.checked_template = False
        self.recovering = False

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
        self.samples.clear()
        self.pending = None

    def _read(self, frame, proposals, known_owner, minimap_box, stored_nameplate, verify_existing):
        inherited = self.reader.read_nameplate(stored_nameplate) if stored_nameplate is not None else None
        expected = known_owner or inherited
        observed = self.reader.read_hud(frame)
        name = (observed or expected) if verify_existing else observed
        candidate = (self.reader.identify(frame, proposals, name, minimap_box=minimap_box)
                     if name and (verify_existing or name != expected) else None)
        return name, candidate, inherited

    def update(self, frame, now, proposals, *, profile_id, known_owner, usable, recently_locked,
               map_id=None, minimap_box=None, stored_nameplate=None):
        if now <= self.last_frame_at:
            return AutoCalibrationStatus(switching=self.switching)
        automatic_owner = known_owner
        scope = profile_id, map_id, tuple(frame.shape[:2])
        if self.scope is None or profile_id != self.scope[0]:
            self.inherited_owner = None
            self.checked_template = False
        if scope != self.scope or now - self.last_frame_at > 1.:
            self.scope = scope
            self.generation += 1
            self.samples.clear()
            self.hud_name = None
            self.hud_repeats = 0
            self.switching = False
            self.recovering = False
            self.next_sample_at = now
            if self.pending is not None and self.pending[0].cancel():
                self.pending = None
        self.last_frame_at = now
        sample = None
        if self.pending is not None and self.pending[0].done():
            job, generation, stamp, image, checked_template = self.pending
            self.pending = None
            if generation == self.generation and proposals and 0 <= now - stamp <= 1.5:
                try:
                    hud_name, candidate, inherited = job.result()
                except (ImportError, OSError, RuntimeError, ValueError):
                    self.next_sample_at = now + 2.
                else:
                    if checked_template:
                        self.inherited_owner = inherited
                        self.checked_template = True
                    if (usable and automatic_owner and hud_name == automatic_owner
                            and candidate is not None and candidate.name == automatic_owner):
                        sample = image, candidate.nameplate_box, candidate.feet
                        candidate = None
                    if self._accept_sample(image, stamp, hud_name, candidate, known_owner or self.inherited_owner):
                        if self._save(profile_id):
                            self.samples.clear()
                            self.switching = False
                            return AutoCalibrationStatus(saved=True)

        known_owner = known_owner or self.inherited_owner
        inspect_template = stored_nameplate is not None and not known_owner and not self.checked_template
        need_sample = not usable or self.switching or known_owner or not recently_locked or inspect_template
        recovering = bool(usable and automatic_owner and not recently_locked)
        if recovering and not self.recovering:
            self.next_sample_at = min(self.next_sample_at, now)
        self.recovering = recovering
        if need_sample and proposals and self.pending is None and now >= self.next_sample_at:
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MapleAutoCalibration")
            future = self.executor.submit(self._read, frame, tuple(proposals), known_owner, minimap_box,
                                          stored_nameplate if inspect_template else None,
                                          not usable or not recently_locked)
            self.pending = future, self.generation, now, frame, inspect_template
            stable_owner = usable and recently_locked and not self.switching and not self.samples
            self.next_sample_at = now + (1.5 if stable_owner else .18)
        message = "正在自动确认本人" if self.samples else "等待清晰的本人名牌"
        if self.switching:
            message = "正在自动识别新角色"
        return AutoCalibrationStatus(switching=self.switching, message=message, nameplate_sample=sample)

    def _accept_sample(self, frame, stamp, hud_name, candidate, known_owner):
        if not hud_name:
            return False
        if hud_name != self.hud_name:
            self.samples.clear()
            self.hud_name = hud_name
            self.hud_repeats = 0
        self.hud_repeats += 1
        if candidate is not None and candidate.name == hud_name:
            if self.samples and stamp - self.samples[0][0] > 2.5:
                self.samples.clear()
            self.samples.append((stamp, frame, candidate))
        if self.hud_repeats >= 2 and known_owner and hud_name == known_owner:
            self.switching = False
        elif known_owner and hud_name != known_owner and len(self.samples) >= 2:
            self.switching = True
        return len(self.samples) == self.samples.maxlen

    def _save(self, profile_id):
        ranked = []
        for current in self.samples:
            stamp, image, candidate = current
            x, y, w, h = candidate.nameplate_box
            plate = image[y:y + h, x:x + w]
            if plate.size == 0:
                continue
            matches = [(_nameplate_similarity(plate, other[1], other[2].nameplate_box), other[0], other)
                       for other in self.samples if other is not current]
            best, _, reference = max(matches)
            worst = min(match[0] for match in matches)
            if best >= .82 and worst >= .72:
                ranked.append((worst, best, stamp, image, candidate, reference))
        for _, _, _, image, candidate, reference in sorted(ranked, key=lambda row: row[:3], reverse=True):
            polygon = build_calibration_feature(image, candidate.bbox, reference=(reference[1], reference[2].bbox))
            if polygon:
                return save_upstream_calibration(
                    image, candidate.nameplate_box, candidate.feet, candidate.bbox, polygon, "right",
                    template_dir=self.template_dir, automatic_owner=self.hud_name, facing_confirmed=False,
                    expected_profile=profile_id,
                )
        return False
