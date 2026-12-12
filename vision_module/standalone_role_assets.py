"""Versioned calibration assets for Halcyon's standalone player locator."""

import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import RLock
import time
from uuid import uuid4

import cv2
import numpy as np

from .maple_auto_identity import AutoRoleIdentity
from .player_localization_standalone.player_localization_lab.calibration import polygon_mask, rectangle
from .player_localization_standalone.src.core.client_profiles import atomic_json
from .player_localization_standalone.src.vision.player_name_identity import NameplateIdentity
from .player_localization_standalone.src.vision.template_resolution import client_size, record_sources
from .standalone_role import _DIM_NAME_GAMMA, _DIM_NAME_TABLE, calibration_image


_REQUIRED_IMAGES = ('player_nametag.png', 'player_body.png', 'player_feature_right.png',
                    'player_feature_left.png', 'player_feature_mask_right.png', 'player_feature_mask_left.png')
_ACTIVE = 'active_profile.json'
_PROFILE = 'player_profile.json'
_ANY_PROFILE = object()
_EMPTY = None, None, False
_WRITE_LOCK = RLock()


def _json(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('角色标定记录格式无效')
    return data


def _selected(root, marker):
    name = _json(marker).get('directory')
    if not isinstance(name, str) or re.fullmatch(r'profile-[0-9a-f]{32}', name) is None:
        raise ValueError('角色标定索引格式无效')
    selected = root / name
    if selected.resolve().parent != root.resolve():
        raise ValueError('角色标定目录无效')
    return selected


def _read_image(path, flags=cv2.IMREAD_COLOR):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, flags) if data.size else None
    if image is None:
        raise ValueError(f'无法读取角色模板 {path.name}')
    return image


def _write_image(path, image):
    written, encoded = cv2.imencode('.png', image)
    if not written:
        raise OSError(f'无法保存角色模板 {path.name}')
    path.write_bytes(encoded.tobytes())


def _clear_nameplate_glare(tag):
    """Keep bright mist out of the stored ink mask without relaxing live checks."""
    original = NameplateIdentity(tag)
    if original.gray is None or original.polarity != "bright":
        return tag
    gray = cv2.cvtColor(tag, cv2.COLOR_BGR2GRAY)
    amount = min(48, int(np.median(gray)) - 90, int(np.percentile(gray, 95)) - 171)
    if amount <= 0:
        return tag
    adjusted = cv2.subtract(tag, (amount, amount, amount, 0))
    identity = NameplateIdentity(adjusted)
    if (identity.gray is not None and identity.polarity == "bright"
            and identity.white.sum() >= .38 * original.white.sum()
            and identity.assess(tag)["complete"]):
        return adjusted
    return tag


def _rect(box, shape, minimum, maximum):
    return rectangle(dict(zip(('x', 'y', 'w', 'h'), box, strict=True)), shape,
                     minimum=minimum, maximum=maximum)


class StandaloneRoleAssets:
    def __init__(self, config_dir):
        data_root = Path(config_dir).resolve() / '_data'
        self.root = data_root / 'standalone_role_templates'
        self.legacy = data_root / 'maple_xfeat_templates'
        self.marker = self.root / _ACTIVE
        self._signature = None
        self._legacy_checked = None
        self._active = _EMPTY
        self._input_gamma = 1.

    def active(self):
        """Return the immutable directory, known owner, and facing confirmation."""
        with _WRITE_LOCK:
            try:
                try:
                    info = self.marker.stat()
                except FileNotFoundError:
                    self._signature = None
                    self._active, self._input_gamma = _EMPTY, 1.
                    self._migrate_legacy()
                    if not self.marker.is_file():
                        return self._active
                    info = self.marker.stat()
                signature = info.st_mtime_ns, info.st_ino, info.st_size
                if signature != self._signature:
                    selected = _selected(self.root, self.marker)
                    if not all((selected / name).is_file() for name in _REQUIRED_IMAGES):
                        raise ValueError('角色标定模板不完整')
                    data = _json(selected / _PROFILE)
                    owner = data.get('automatic_owner')
                    self._input_gamma = _DIM_NAME_GAMMA if data.get('input_gamma') == _DIM_NAME_GAMMA else 1.
                    self._active = selected, owner if isinstance(owner, str) and owner else None, bool(data.get('facing_confirmed'))
                    self._signature = signature
            except (OSError, ValueError, TypeError, cv2.error):
                self._signature = None
                self._active, self._input_gamma = _EMPTY, 1.
            return self._active

    def input_gamma(self, profile):
        return self._input_gamma if profile == self._active[0] else 1.

    def cleanup(self, *, keep=3):
        """Only prune generated automatic profiles of the active character."""
        deleted = 0
        with _WRITE_LOCK:
            current, owner, _ = self.active()
            if not current or not owner or keep < 1 or self.root.resolve() != self.root:
                return 0
            managed = re.compile(
                r"(?:player_(?:body|hat|nametag|feature_(?:mask_)?(?:left|right))"
                r"|pose_(?:walk_left|walk_right|jump|attack|group_attack)(?:_[2-8])?"
                r"|skill_(?:attack|group_attack)_\d{2})"
                r"(?:__source_\d+x\d+_[0-9a-f]{12})?\.png")
            candidates = []
            try:
                for folder in self.root.glob('profile-*'):
                    if (folder == current or not re.fullmatch(r'profile-[0-9a-f]{32}', folder.name)
                            or not folder.is_dir() or folder.is_symlink() or folder.resolve() != folder):
                        continue
                    try:
                        data = _json(folder / _PROFILE)
                        if data.get('automatic_owner') != owner or data.get('facing_confirmed') is not False:
                            continue
                        candidates.append((float(data['created_at']), folder))
                    except (OSError, ValueError, TypeError, KeyError):
                        continue
                for _, folder in sorted(candidates, reverse=True)[keep-1:]:
                    if _selected(self.root, self.marker) != current:
                        break
                    files = list(folder.iterdir())
                    if any(f.is_symlink() or not f.is_file() or f.resolve().parent != folder
                           or (f.name not in (_PROFILE, 'player_template_sources.json')
                               and not managed.fullmatch(f.name)) for f in files):
                        continue
                    for f in files:
                        f.unlink()
                    folder.rmdir()
                    deleted += 1
            except (OSError, ValueError):
                pass  # A busy file must not invalidate an already published profile.
        return deleted

    def _commit(self, images, data, size):
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / ('profile-' + uuid4().hex)
        with TemporaryDirectory(prefix='.calibrating-', dir=self.root) as staging:
            directory = Path(staging)
            for name, image in images.items():
                _write_image(directory / name, image)
            atomic_json(directory / _PROFILE, data)
            if size is not None:
                record_sources(directory, images, size)
            directory.rename(target)
        atomic_json(self.marker, dict(directory=target.name))

    def _migrate_legacy(self):
        marker = self.legacy / _ACTIVE
        try:
            marker_info = marker.stat()
        except FileNotFoundError:
            try:
                marker_info = self.legacy.stat()
            except FileNotFoundError:
                return
        checked = marker_info.st_mtime_ns, marker_info.st_ino, marker_info.st_size
        if checked == self._legacy_checked:
            return
        self._legacy_checked = checked
        source = _selected(self.legacy, marker) if marker.is_file() else self.legacy
        data = _json(source / _PROFILE)
        images = {name: _read_image(source / name, cv2.IMREAD_GRAYSCALE if 'mask_' in name else cv2.IMREAD_COLOR)
                  for name in _REQUIRED_IMAGES}
        if (source / 'player_hat.png').is_file():
            images['player_hat.png'] = _read_image(source / 'player_hat.png')
        tag = images['player_nametag.png']
        gamma = 1.
        if NameplateIdentity(tag).gray is None:
            gamma = _DIM_NAME_GAMMA
            if NameplateIdentity(cv2.LUT(tag, _DIM_NAME_TABLE)).gray is None:
                return
            images = {name: image if 'mask_' in name else cv2.LUT(image, _DIM_NAME_TABLE)
                      for name, image in images.items()}
        size = None
        anchor_path = source / 'player.json'
        if anchor_path.is_file():
            anchor = _json(anchor_path)
            try:
                size = client_size(tuple(reversed(anchor.get('frame_size', ()))))
            except (TypeError, ValueError):
                pass
            offset = anchor.get('offset')
            anchor_image = source / 'player.png'
            if (size and isinstance(offset, list) and len(offset) == 2
                    and all(isinstance(value, (int, float)) and math.isfinite(value) for value in offset)
                    and abs(offset[0] - tag.shape[1] / 2) <= tag.shape[1] / 2 and abs(offset[1]) <= tag.shape[0]
                    and anchor_image.is_file() and np.array_equal(tag, _read_image(anchor_image))):
                data['nameplate_offset'] = [tag.shape[1] / 2 - offset[0], offset[1]]
        data['input_gamma'] = gamma
        data['facing_confirmed'] = bool(data.get('facing_confirmed', not data.get('automatic_owner')))
        self._commit(images, data, size)

    def save(self, *, frame, nameplate, feet, body, polygon, facing, owner=None, facing_confirmed=True,
             expected=_ANY_PROFILE, input_gamma=1., poses=None, pose_keys=None, pose_frame_counts=None, skill_sequences=None):
        """Validate and atomically publish a complete calibration from one capture."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3
                or facing not in ('left', 'right') or input_gamma not in (1., _DIM_NAME_GAMMA)):
            return False
        try:
            if expected is _ANY_PROFILE:
                # Manual selections may need more pixels around the glyph row or a brighter input.
                prepared = calibration_image(frame, nameplate)
                if prepared is None:
                    return False
                frame, nameplate, input_gamma = prepared
            size = client_size((frame.shape[1], frame.shape[0]))
            nx, ny, nw, nh = _rect(nameplate, frame.shape, (48, 8), (600, 55))
            bx, by, bw, bh = _rect(body, frame.shape, (16, 20), (512, 768))
            px, py = map(float, feet)
            if not (0 <= px < size[0] and 0 <= py < size[1]):
                return False
            tag = frame[ny:ny + nh, nx:nx + nw]
            if NameplateIdentity(tag).gray is None:
                return False
            if owner and not facing_confirmed and input_gamma == 1.:
                tag = _clear_nameplate_glare(tag)
            char = frame[by:by + bh, bx:bx + bw]
            (x, y, w, h), mask, points = polygon_mask([[int(a) - bx, int(b) - by] for a, b in polygon], char.shape)
            feature = char[y:y + h, x:x + w]
            gray = cv2.cvtColor(feature, cv2.COLOR_BGR2GRAY)
            if min(w, h) < 8 or cv2.meanStdDev(gray, mask=mask)[1][0, 0] < 4:
                return False
            flipped, flipped_mask = cv2.flip(feature, 1), cv2.flip(mask, 1)
            mirrored = [[w - 1 - a, b] for a, b in points]
            if facing == 'right':
                right, left, mr, ml, pr, pl = feature, flipped, mask, flipped_mask, points, mirrored
            else:
                right, left, mr, ml, pr, pl = flipped, feature, flipped_mask, mask, mirrored, points
            if owner is None and expected is _ANY_PROFILE:
                try:
                    owner = AutoRoleIdentity().read_nameplate(tag)
                except (ImportError, OSError, RuntimeError, ValueError):
                    pass
            x_offset = bx + x + w / 2 - px
            data = dict(char_w=bw, char_h=bh, feature_w=w, feature_h=h, calibrated_facing=facing,
                        feature_shape='polygon', feature_polygon_right=pr, feature_polygon_left=pl,
                        offset_from_center_x=x_offset if facing == 'right' else -x_offset,
                        offset_from_feet_y=py - (by + y + h), nameplate_offset=[nx + nw / 2 - px, py - ny],
                        feature_mask_pixels=cv2.countNonZero(mask), automatic_owner=owner,
                        facing_confirmed=bool(facing_confirmed), created_at=time.time(), input_gamma=input_gamma)
            images = dict(zip(_REQUIRED_IMAGES, (tag, char, right, left, mr, ml), strict=True))
            images['player_hat.png'] = right
            if poses:
                data['pose_keys'] = dict(pose_keys or {})
                data['pose_frame_counts'] = dict(pose_frame_counts or {})
                data['pose_templates'] = []
                data['pose_variants'] = []
                for label, crops in poses.items():
                    if label not in ('walk_left', 'walk_right', 'jump', 'attack', 'group_attack'):
                        return False
                    if not 1 <= len(crops) <= (8 if label in ('attack', 'group_attack') else 3):
                        return False
                    for i, crop in enumerate(crops):
                        suffix = f'_{i+1}' if i else ''
                        filename = f'pose_{label}{suffix}.png'
                        images[filename] = cv2.LUT(crop, _DIM_NAME_TABLE) if input_gamma != 1. else crop
                        data['pose_variants' if i else 'pose_templates'].append(filename)
            if skill_sequences:
                data['skill_sequences'] = {}
                for label, crops in skill_sequences.items():
                    if label not in ('attack', 'group_attack') or len(crops) > 12:
                        return False
                    names = []
                    for i, crop in enumerate(crops, 1):
                        name = f'skill_{label}_{i:02d}.png'
                        images[name] = crop
                        names.append(name)
                    data['skill_sequences'][label] = names
            with _WRITE_LOCK:
                if expected is not _ANY_PROFILE and self.active()[0] != expected:
                    return False
                self._commit(images, data, size)
        except (OSError, ValueError, TypeError, OverflowError, cv2.error):
            return False
        return True
