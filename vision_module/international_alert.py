"""Passive, local-only monitoring of frames already delivered to Halcyon."""

import math
import stat
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


_REFERENCE_WIDTH = 1366
_WORK_WIDTH = 960
_TEMPLATE_SCALES = (0.72, 0.85, 1.0, 1.18, 1.38)
_MAX_VISUAL_EVIDENCE_GAP = 1.0
_MAX_MAP_EVIDENCE_GAP = 1.5
_TEMPLATE_REFRESH_S = 1.0
_BUBBLE_PROBE_INTERVAL_S = .45
_BUBBLE_MAX_EVIDENCE_GAP_S = 1.5
_BUBBLE_CONFIRMATIONS = 2
_ADMINISTRATOR_BUBBLE = "administrator_bubble"
_DETAILS = {
    _ADMINISTRATOR_BUBBLE: "检测到 Maple Administrator 的测谎气泡",
    "minimap_missing": "小地图连续无法定位",
    "map_mismatch": "当前地图与锁定地图不符",
    "white_frame": "游戏画面大面积纯白，疑似异常切图",
    "black_frame": "游戏画面大面积纯黑，疑似异常切图",
}


@dataclass(frozen=True)
class InternationalAlertConfig:
    threshold: float = 0.80
    confirm_frames: int = 3
    map_timeout_s: float = 3.0

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0.5 <= self.threshold <= 1.0:
            raise ValueError("弹窗相似度应在 0.50 到 1.00 之间")
        if self.confirm_frames not in (2, 3):
            raise ValueError("连续确认帧数应为 2 或 3")
        if not math.isfinite(self.map_timeout_s) or self.map_timeout_s <= 0:
            raise ValueError("小地图超时应大于 0 秒")


@dataclass(frozen=True)
class InternationalAlertEvent:
    reason: str
    detail: str
    captured_at: float
    frame: np.ndarray
    score: float | None = None
    template: str | None = None
    sequence: int | None = None
    captured_mono: float | None = None
    stream_epoch: object = None


@dataclass(frozen=True)
class _Template:
    path: Path
    gray: np.ndarray
    alpha: np.ndarray | None


def _template_files(directory):
    try:
        paths = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".png")
    except FileNotFoundError:
        return {}
    except OSError:
        return None

    files = {}
    for path in paths:
        try:
            info = path.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            files[path] = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
    return files


def _read_templates(paths):
    templates = []
    for path in paths:
        try:
            data = path.read_bytes()
            if not data:
                continue
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.dtype != np.uint8:
                continue
            if image.ndim == 2:
                gray, alpha = image, None
            else:
                gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
                alpha = image[:, :, 3] if image.shape[2] == 4 else None
            if alpha is not None:
                y, x = np.nonzero(alpha > 32)
                if len(x) < 64:
                    continue
                pixels = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
                gray, alpha = gray[pixels], alpha[pixels]
                visible = alpha > 32
                if gray[visible].std() < 5:
                    continue
                alpha = None if visible.all() else (visible * 255).astype(np.uint8)
            if min(gray.shape) < 8 or gray.std() < 5:
                continue
            templates.append(_Template(path, gray, alpha))
        except (OSError, ValueError, cv2.error):
            continue
    return tuple(templates)


def _solid_frame_reason(frame):
    # Full-frame coverage limits false alarms from caves, dialogue and black borders.
    sample = frame[::6, ::6]
    minimum = sample.shape[0] * sample.shape[1] * 0.89
    if np.count_nonzero(np.all(sample <= 12, axis=2)) >= minimum:
        return "black_frame"
    if np.count_nonzero(np.all(sample >= 240, axis=2)) >= minimum:
        return "white_frame"
    return None


class InternationalAlertDetector:
    """Frame detector with independent visual and navigation evidence clocks."""

    def __init__(self, template_dir, config=None, *, wait_for_clear=False):
        self.config = config or InternationalAlertConfig()
        self.templates = ()
        self._template_dir = Path(template_dir)
        self._template_files = {}
        self._scaled = {}
        self._waiting_for_clear = bool(wait_for_clear)
        self._wait_for_bubble_clear = wait_for_clear == _ADMINISTRATOR_BUBBLE
        self.reset()
        self.refresh_templates()

    def refresh_templates(self):
        files = _template_files(self._template_dir)
        if files is None or files == self._template_files:
            return False
        if self._visual_key is not None and self._visual_key[0] == "template":
            active = self._visual_key[1]
            if files.get(active) != self._template_files.get(active):
                self._visual_key = None
                self._visual_streak = 0

        existing = {template.path: template for template in self.templates}
        templates = []
        for path, stamp in files.items():
            if path in existing and stamp == self._template_files.get(path):
                templates.append(existing[path])
            else:
                templates.extend(_read_templates((path,)))
        self._template_files = files
        self.templates = tuple(templates)
        self._scaled.clear()
        return True

    def reset(self):
        self._last_sequence = None
        self._last_mono = None
        self._epoch = None
        self._visual_key = None
        self._visual_streak = 0
        self._map_failures = {}
        self._clear_streak = 0
        self._bubble_streak = 0
        self._last_bubble_mono = None

    def _find_template(self, frame):
        if not self.templates:
            return None, None
        height, width = frame.shape[:2]
        if width not in self._scaled:
            if len(self._scaled) >= 3:
                self._scaled.clear()
            self._scaled[width] = tuple(self._scale_templates(min(width, _WORK_WIDTH)))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if width > _WORK_WIDTH:
            gray = cv2.resize(gray, (_WORK_WIDTH, round(height * _WORK_WIDTH / width)), interpolation=cv2.INTER_AREA)
        best_score, best_template = self.config.threshold, None
        for template, needle, mask in self._scaled[width]:
            if needle.shape[0] > gray.shape[0] or needle.shape[1] > gray.shape[1]:
                continue
            if mask is None:
                result = cv2.matchTemplate(gray, needle, cv2.TM_CCOEFF_NORMED)
            else:
                result = cv2.matchTemplate(gray, needle, cv2.TM_CCOEFF_NORMED, mask=mask)
                np.nan_to_num(result, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, score, _, _ = cv2.minMaxLoc(result)
            if math.isfinite(score) and score >= best_score:
                best_score, best_template = score, template
        return (best_template, best_score) if best_template is not None else (None, None)

    def _scale_templates(self, width):
        for template in self.templates:
            original_height, original_width = template.gray.shape
            sizes = set()
            for multiplier in _TEMPLATE_SCALES:
                scale = multiplier * width / _REFERENCE_WIDTH
                size = (round(original_width * scale), round(original_height * scale))
                if min(size) < 7 or size in sizes:
                    continue
                sizes.add(size)
                needle = cv2.resize(template.gray, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                mask = None
                if template.alpha is not None:
                    mask = cv2.resize(template.alpha, size, interpolation=cv2.INTER_NEAREST)
                    if np.count_nonzero(mask) < 30 or needle[mask > 0].std() < 5:
                        continue
                elif needle.std() < 5:
                    continue
                yield template, needle, mask

    def _map_reason(self, now, minimap_ok, map_match):
        for reason, evidence in (("minimap_missing", minimap_ok), ("map_mismatch", map_match)):
            if evidence is True:
                self._map_failures.pop(reason, None)
                continue
            previous = self._map_failures.get(reason)
            if previous is not None and now - previous[1] > _MAX_MAP_EVIDENCE_GAP:
                previous = None
                self._map_failures.pop(reason, None)
            if evidence is not False:
                continue
            since, _, count = previous or (now, now, 0)
            self._map_failures[reason] = since, now, count + 1
            if count + 1 >= self.config.confirm_frames and now - since >= self.config.map_timeout_s:
                return reason
        return None

    def observe(self, frame, *, sequence, captured_mono, captured_at=None, stream_epoch=None,
                minimap_ok=None, map_match=None, watch_anomalies=True, administrator_bubble=None):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or min(frame.shape[:2]) < 8 or not math.isfinite(captured_mono)):
            self._clear_streak = 0
            return None
        if self._epoch != stream_epoch:
            self.reset()
            self._epoch = stream_epoch
        if self._last_sequence is not None and (sequence <= self._last_sequence or captured_mono <= self._last_mono):
            self._clear_streak = 0
            return None
        if self._last_mono is not None and captured_mono - self._last_mono > _MAX_VISUAL_EVIDENCE_GAP:
            self._visual_key = None
            self._clear_streak = 0
        self._last_sequence = sequence
        self._last_mono = captured_mono

        scene_reason = _solid_frame_reason(frame)
        template, score = self._find_template(frame) if scene_reason is None else (None, None)
        if administrator_bubble is not None:
            if (self._last_bubble_mono is not None
                    and captured_mono - self._last_bubble_mono > _BUBBLE_MAX_EVIDENCE_GAP_S):
                self._bubble_streak = 0
                if self._wait_for_bubble_clear:
                    self._clear_streak = 0
            self._last_bubble_mono = captured_mono

        if self._waiting_for_clear:
            if scene_reason is not None or template is not None or administrator_bubble is True:
                self._clear_streak = 0
            elif not self._wait_for_bubble_clear or administrator_bubble is False:
                self._clear_streak += 1
            required = _BUBBLE_CONFIRMATIONS if self._wait_for_bubble_clear else self.config.confirm_frames
            if self._clear_streak >= required:
                self._waiting_for_clear = False
            return None

        if administrator_bubble is not None:
            self._bubble_streak = self._bubble_streak + 1 if administrator_bubble else 0
        reason = scene_reason if watch_anomalies else None
        if template is not None:
            reason = "template"
        visual_key = (reason, template.path if template is not None else None) if reason else None
        if visual_key is None:
            self._visual_streak = 0
        elif visual_key == self._visual_key:
            self._visual_streak += 1
        else:
            self._visual_streak = 1
        self._visual_key = visual_key

        if watch_anomalies:
            map_reason = self._map_reason(captured_mono, minimap_ok, map_match)
        else:
            self._map_failures.clear()
            map_reason = None
        if self._visual_streak < self.config.confirm_frames:
            reason, template, score = map_reason, None, None
            if administrator_bubble is True and self._bubble_streak >= _BUBBLE_CONFIRMATIONS:
                reason = _ADMINISTRATOR_BUBBLE
        if reason is None:
            return None
        name = template.path.stem if template is not None else None
        if name == "maple-administrator-bubble":
            detail = _DETAILS[_ADMINISTRATOR_BUBBLE]
        elif name:
            detail = f"检测到测谎或警报提示（{name}，相似度 {score:.2f}）"
        else:
            detail = _DETAILS[reason]
        return InternationalAlertEvent(
            reason, detail, time.time() if captured_at is None else captured_at, frame.copy(),
            score, name, sequence, captured_mono, stream_epoch,
        )


@dataclass(frozen=True)
class _IncomingFrame:
    frame: np.ndarray
    sequence: int
    captured_mono: float
    captured_at: float | None
    stream_epoch: object
    minimap_ok: bool | None
    map_match: bool | None
    map_probe: object
    watch_anomalies: bool


class InternationalAlert:
    """A reusable, single-frame mailbox for monitoring without blocking the UI."""

    def __init__(self, template_dir, config=None, *, bubble_probe=None):
        self.template_dir = Path(template_dir)
        self._config = config or InternationalAlertConfig()
        self._bubble_probe = bubble_probe
        self._condition = threading.Condition()
        self._worker = None
        self._generation = 0
        self._active = False
        self._wait_for_clear = False
        self._closed = False
        self._pending = None
        self._event = None
        self._template_count = 0
        self._last_sequence = None
        self._last_epoch = None

    @property
    def template_count(self):
        with self._condition:
            return self._template_count

    def begin(self, config=None, *, wait_for_clear=False):
        with self._condition:
            if self._closed:
                return False
            if config is not None:
                self._config = config
            self._generation += 1
            self._active = True
            self._wait_for_clear = wait_for_clear
            self._event = self._pending = None
            self._last_sequence = self._last_epoch = None
            self._template_count = 0
            if self._worker is None:
                self._worker = threading.Thread(target=self._loop, name="international-alert", daemon=True)
                self._worker.start()
            self._condition.notify()
        return True

    def submit(self, frame, *, sequence, captured_mono, captured_at=None, stream_epoch=None,
               minimap_ok=None, map_match=None, map_probe=None, watch_anomalies=True):
        with self._condition:
            if not self._active or sequence is None:
                return False
            if (self._last_epoch == stream_epoch and self._last_sequence is not None
                    and sequence <= self._last_sequence):
                return False
            self._last_sequence, self._last_epoch = sequence, stream_epoch
            self._pending = _IncomingFrame(frame, sequence, captured_mono, captured_at, stream_epoch,
                                           minimap_ok, map_match, map_probe, watch_anomalies)
            self._condition.notify()
        return True

    def poll(self):
        with self._condition:
            event, self._event = self._event, None
            return event

    def reset(self):
        with self._condition:
            self._generation += 1
            self._active = False
            self._event = self._pending = None
            self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._active = False
            self._event = self._pending = None
            self._condition.notify()

    def _loop(self):
        generation = -1
        detector = None
        next_refresh_at = 0.0
        next_bubble_at = 0.0
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or (
                    self._active and (generation != self._generation or self._pending is not None)
                ))
                if self._closed:
                    return
                next_generation = self._generation
                config = self._config
                wait_for_clear = self._wait_for_clear
                sample, self._pending = self._pending, None
            refresh_count = generation != next_generation
            now = time.monotonic()
            if refresh_count:
                detector = InternationalAlertDetector(self.template_dir, config, wait_for_clear=wait_for_clear)
                generation = next_generation
                next_refresh_at = now + _TEMPLATE_REFRESH_S
                next_bubble_at = now
            elif now >= next_refresh_at:
                refresh_count = detector.refresh_templates()
                next_refresh_at = now + _TEMPLATE_REFRESH_S
            if refresh_count:
                with self._condition:
                    if self._generation == generation and self._active:
                        self._template_count = len(detector.templates)
            if sample is None:
                continue
            minimap_ok, map_match = sample.minimap_ok, sample.map_match
            if sample.watch_anomalies and sample.map_probe is not None:
                try:
                    observed_minimap, observed_map = sample.map_probe(sample.frame)
                    minimap_ok = observed_minimap if observed_minimap is not None else minimap_ok
                    map_match = observed_map if observed_map is not None else map_match
                except (ValueError, TypeError, OSError, RuntimeError, cv2.error):
                    pass
            administrator_bubble = None
            now = time.monotonic()
            if self._bubble_probe is not None and now >= next_bubble_at:
                next_bubble_at = now + _BUBBLE_PROBE_INTERVAL_S
                try:
                    found = self._bubble_probe(sample.frame)
                    administrator_bubble = None if found is None else bool(found)
                except (OSError, RuntimeError, TypeError, ValueError, cv2.error):
                    pass
            event = detector.observe(
                sample.frame, sequence=sample.sequence, captured_mono=sample.captured_mono,
                captured_at=sample.captured_at, stream_epoch=sample.stream_epoch, minimap_ok=minimap_ok,
                map_match=map_match, watch_anomalies=sample.watch_anomalies,
                administrator_bubble=administrator_bubble,
            )
            if event is None:
                continue
            with self._condition:
                if (self._generation == generation and self._active
                        and self._last_epoch == sample.stream_epoch):
                    self._event = event
                    self._active = False
                    self._pending = None


def save_alert_frame(event, output_dir):
    """Persist the original captured frame as a unique local PNG."""
    encoded, png = cv2.imencode(".png", event.frame)
    if not encoded:
        raise OSError("报警截图编码失败")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(event.captured_at).strftime("%Y%m%d-%H%M%S")
    destination = output_dir / f"{stamp}-{uuid.uuid4().hex[:8]}.png"
    pending = None
    try:
        with NamedTemporaryFile(dir=output_dir, suffix=".part", delete=False) as file:
            pending = Path(file.name)
            file.write(png.tobytes())
        pending.replace(destination)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return destination

