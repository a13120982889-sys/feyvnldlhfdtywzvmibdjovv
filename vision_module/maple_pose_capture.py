"""One-shot pose capture on the vision stream, independent of detector classes and Tk."""
import threading
import time

import cv2
import numpy as np

from .maple_auto_feature import build_calibration_feature, choose_calibration_pair
from .maple_auto_identity import AutoRoleIdentity
from .standalone_role import calibration_image


def pose_plan(jump, attack, pattern, group):
    actions = [("walk_left", "左走", "left", .32, .65),
               ("walk_right", "右走", "right", .32, .72),
               ("jump", "跳跃", jump, .10, 1.05),
               ("attack", "单攻", attack, .09, 1.20)]
    if pattern == "group":
        actions.append(("group_attack", "群攻", group, .09, 1.20))
    keys = set()
    result = []
    for tag, label, raw, hold, duration in actions:
        key = (raw or "").strip().lower()
        if not key or key in keys or key in ("up", "down"):
            raise ValueError(f"请先设置独立的{label}键")
        keys.add(key)
        result.append((tag, label, key, hold, duration))
    return result


def body_crop(frame, candidate):
    x, y, w, h = candidate.bbox
    return frame[y:y+h, x:x+w].copy()


def torso(crop):
    h, w = crop.shape[:2]
    return cv2.resize(crop[-round(.55*w):, w//4:3*w//4], (32, 36))


SKILLS = ("attack", "group_attack")


def looks_recovered(still, current):
    """Compare the central face and clothing against the pre-cast view."""
    def center(crop):
        w = crop.shape[1]
        return cv2.resize(crop[-round(.84*w):-round(.08*w), w//4:3*w//4], (34, 52))

    src, view = center(still), center(current)
    if np.abs(src.mean(axis=(0, 1))-view.mean(axis=(0, 1))).max() > 44:
        return False
    return max(cv2.minMaxLoc(cv2.matchTemplate(v, src[4:-4, 4:-4], cv2.TM_CCOEFF_NORMED))[1]
               for v in (view, cv2.flip(view, 1))) > .56


def skill_sequence(samples, limit=12):
    """Keep distinct stages across the entire cast, including full-screen flashes."""
    stages = []
    for stamp, crop in samples:
        if not stages or (stamp - stages[-1][0] >= .055 and
                          cv2.absdiff(torso(crop), torso(stages[-1][1])).mean() >= 6):
            stages.append((stamp, crop))
    if len(stages) > limit:
        stages = [stages[i] for i in np.linspace(0, len(stages)-1, limit).round().astype(int)]
    return [crop for _, crop in stages]


def select_motion(tag, baseline, frames):
    """Require visible motion in multiple new captures before accepting any pose."""
    start, still = baseline
    reference = torso(still)
    def core(crop):
        w = crop.shape[1]
        return cv2.resize(crop[-round(w*.8):, w//4:3*w//4], (34, 54))

    candidates = []
    original = core(still)
    for index, (feet, crop) in enumerate(frames):
        delta = cv2.absdiff(reference, torso(crop))
        change = float(np.mean(delta.max(axis=2) > 34))
        if change < .095:
            continue
        if tag == "jump" and start[1]-feet[1] < .12 * crop.shape[1]:
            continue
        if tag.startswith("walk_"):
            direction = -1 if tag == "walk_left" else 1
            if direction * (feet[0]-start[0]) < -3:
                continue
        if cv2.cvtColor(torso(crop), cv2.COLOR_BGR2GRAY).std() < 16:
            continue
        # A skill flash often produces the largest difference. Prefer early
        # motion with the original face and colour distribution still visible.
        current = core(crop)
        color_shift = float(np.abs(current.mean(axis=(0, 1))-original.mean(axis=(0, 1))).max())
        if (current.min(axis=2) > 205).mean() > .22 or color_shift > 59:
            continue
        if tag in ("attack", "group_attack"):
            face_error = float(cv2.absdiff(original[:24], current[:24]).mean())
            rank = min(.54, change) - color_shift/100 - face_error/200 - .20*index/len(frames)
        else:
            rank = min(.56, change) - color_shift/110 - .25 * abs(index/len(frames)-.5)
        candidates.append((rank, index, crop))
    if len(candidates) < 2:
        return []
    selected = []
    limit = 8 if tag in SKILLS else 3
    for _, index, crop in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(abs(index - i) < max(1, len(frames)//(2*limit+1))
               or cv2.absdiff(torso(crop), torso(other)).mean() < 9 for i, other in selected):
            continue
        selected.append((index, crop))
        if len(selected) == limit:
            break
    return [crop for _, crop in selected]


class PoseCapture:
    def __init__(self, panel, keyboard, actions):
        self.panel, self.keyboard, self.actions = panel, keyboard, actions
        self.assets = panel.standalone_role_assets
        self.reader = AutoRoleIdentity()
        self.cancel = threading.Event()
        self.status = "正在核对本人名牌"
        self.success = False
        self.frame_counts = {}
        self.sequences = {}
        self.unverified = None
        self.scope = None
        self.last_stamp = float("-inf")
        self.last_seen = 0.
        self.thread = threading.Thread(target=self.run, name="RolePoseCapture", daemon=True)

    def check(self):
        if self.cancel.is_set():
            raise RuntimeError("已取消采集")
        if not self.keyboard.input_available or getattr(self.keyboard, "_alert_inputs_paused", False):
            raise RuntimeError("输入通道不可用")

    def next_frame(self):
        self.check()
        packet = self.panel.role_pose_frame()
        if packet is None:
            return None
        stamp, epoch, frame, minimap = packet
        if stamp <= self.last_stamp or not 0 <= time.monotonic()-stamp <= .30:
            return None
        scope = epoch, frame.shape
        if self.scope is not None and scope != self.scope:
            raise RuntimeError("采集源或分辨率已变化")
        self.scope = scope
        self.last_stamp = stamp
        return frame, minimap

    def confirm(self, owner=None, count=3):
        samples = []
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            packet = self.next_frame()
            if packet is not None:
                frame, minimap = packet
                name = self.reader.read_hud(frame)
                if name and (owner is None or name == owner):
                    candidate = self.reader.identify(frame, (), name, minimap_box=minimap)
                    if candidate is not None:
                        if samples and samples[-1][2].name != name:
                            samples.clear()
                        samples.append((self.last_stamp, frame.copy(), candidate))
                        if len(samples) >= count and time.monotonic()-self.last_stamp < .24:
                            if count == 1 or choose_calibration_pair(samples):
                                return samples
                        samples = samples[-4:]
            self.cancel.wait(.04)
        raise RuntimeError("本人名牌或外观不清晰，请站定并露出名字")

    def observe(self):
        self.unverified = None
        packet = self.next_frame()
        if packet is not None:
            frame, minimap = packet
            current = self.reader.hud_glyph(frame)
            if (current is not None and abs(current.shape[1]-self.glyph.shape[1]) <= 3
                    and abs(current.shape[0]-self.glyph.shape[0]) <= 3):
                padded = cv2.copyMakeBorder(current, 3, 3, 3, 3, cv2.BORDER_REPLICATE)
                score = cv2.minMaxLoc(cv2.matchTemplate(padded, self.glyph, cv2.TM_CCOEFF_NORMED))[1]
                if score > .76:
                    role = self.reader.locate_glyph(frame, self.glyph, self.owner, minimap)
                    if role is not None:
                        self.last_seen = self.last_stamp
                        return role.feet, body_crop(frame, role)
                    self.unverified = frame
        if time.monotonic()-max(self.last_stamp, self.last_seen) > .45:
            raise RuntimeError("画面中断，已停止采集")
        return None

    def perform(self, action, baseline):
        tag, label, key, hold, duration = action
        self.status = f"采集{label} · {key.upper()}"
        frames = []
        self.check()
        if time.monotonic()-self.last_seen > .25:
            raise RuntimeError("画面过期，停止采集")
        # Extend the rest, never the key hold or the pose selection window.
        skill = tag in SKILLS
        rest = 1.5 if skill else 1.
        stages, clear_at = [], None
        begin = time.monotonic()
        held = False
        last = None
        try:
            self.keyboard.hold(key)
            held = True
            if key not in self.keyboard.get_pressed():
                raise RuntimeError(f"{label}键未按下")
            while True:
                elapsed = time.monotonic()-begin
                if elapsed >= duration + rest:
                    if not skill or (clear_at is not None and self.last_seen-clear_at >= .30
                                     and time.monotonic()-self.last_seen < .16):
                        break
                    if elapsed > 15.:
                        raise RuntimeError(f"{label}特效未结束或本人被遮挡，请待画面清晰后重试")
                if elapsed >= duration:
                    self.status = f"{label} · 等待特效消退" if skill else f"{label} · 等待动作结束"
                self.check()
                if held and time.monotonic()-begin >= hold:
                    self.keyboard.release(key)
                    held = False
                seen = self.observe()
                if seen is not None:
                    last = seen
                    offset = self.last_seen - begin
                    if skill:
                        clear = looks_recovered(baseline[1], seen[1])
                        if not clear or offset < .45:
                            clear_at = None
                        elif clear_at is None:
                            clear_at = self.last_seen
                        if offset >= .05:
                            stages.append((self.last_seen, seen[1]))
                            if offset <= duration-.18 or not clear:
                                frames.append(seen)
                    elif .05 <= offset <= duration-.18:
                        frames.append(seen)
                elif skill and self.unverified is not None:
                    # Only the separate skill gallery may use a last-seen anchor.
                    # Never enrol an unnamed crop for identity or movement.
                    clear_at = None
                    (x, y), previous = last or baseline
                    h, w = previous.shape[:2]
                    crop = self.unverified[y-h:y, x-w//2:x-w//2+w]
                    if crop.shape == previous.shape:
                        stages.append((self.last_stamp, crop.copy()))
                self.cancel.wait(.008)
        finally:
            if held:
                self.keyboard.release(key)
        # Wait with all keys released when a cloud or skill covered the label.
        # Never extend the movement or accept an estimated player position.
        deadline = time.monotonic() + 2.5
        while last is None or time.monotonic()-self.last_seen > .20:
            self.status = f"{label}后等待本人名牌恢复"
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{label}后未看清本人名牌")
            self.cancel.wait(.015)
            last = self.observe()
        if skill:
            self.sequences[tag] = skill_sequence(stages)
        self.frame_counts[tag] = self.frame_counts.get(tag, 0) + len(stages if skill else frames)
        return last, select_motion(tag, baseline, frames)

    def collect(self):
        self.check()
        expected = self.assets.active()[0]
        samples = self.confirm()
        self.frame_counts["standing"] = len(samples)
        stamp, image, candidate = samples[-1]
        self.owner = candidate.name
        self.glyph = self.reader.hud_glyph(image)
        self.last_seen = stamp
        baseline = candidate.feet, body_crop(image, candidate)
        poses, keys, missing = {}, {}, []
        for action in self.actions:
            tag, label, key, _, _ = action
            baseline, crops = self.perform(action, baseline)
            if not crops:
                if tag.startswith("walk_"):
                    raise RuntimeError(f"未看到{label}动作，请检查平台和键位")
                if tag == "jump":
                    baseline, crops = self.perform(action, baseline)
                    if not crops:
                        raise RuntimeError("未看到跳跃动作，请检查平台和键位")
                    poses[tag], keys[tag] = crops, key
                    continue
                # Fully covered casts may yield a sequence but no safe identity image.
                if len(self.sequences.get(tag, ())) >= 3:
                    keys[tag] = key
                else:
                    missing.append(label)
            else:
                poses[tag], keys[tag] = crops, key
        if missing:
            raise RuntimeError("未看清" + "、".join(missing) + "动作，请检查键位")
        self.status = "正在复核名牌和帽子"
        samples += self.confirm(self.owner, count=1)
        self.frame_counts["recheck"] = 1
        (_, frame, role), (_, other, previous) = choose_calibration_pair(samples)
        polygon = build_calibration_feature(frame, role.bbox, reference=(other, previous.bbox))
        prepared = calibration_image(frame, role.nameplate_box) if polygon else None
        self.check()
        if not prepared or not self.assets.save(
                frame=prepared[0], nameplate=prepared[1], input_gamma=prepared[2],
                feet=role.feet, body=role.bbox, polygon=polygon, facing="right",
                facing_confirmed=False, owner=self.owner, expected=expected, poses=poses, pose_keys=keys,
                pose_frame_counts=self.frame_counts, skill_sequences=self.sequences):
            raise RuntimeError("模板未通过校验或角色已变化")
        self.success = True
        saved = sum(map(len, poses.values()))
        skills = sum(map(len, self.sequences.values()))
        self.status = f"采样 {sum(self.frame_counts.values())} 帧 · 姿态 {saved} 张 · 技能过程 {skills} 张"

    def run(self):
        try:
            self.collect()
        except Exception as error:
            self.status = f"采集未保存 · {error}"
        finally:
            self.panel.collect_role_poses(False)
