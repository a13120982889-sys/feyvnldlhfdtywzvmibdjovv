"""Connect Maple_xfeat's yellow-dot reference to Classic World's capture frames."""

from base64 import b64encode
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from map_title_match import register_cw_minimap

from .cw_minimap import minimap_rect, observe_yellow_dot
from .maple_xfeat_upstream.src.engine.platform_graph import PlatformGraphBuilder
from .maple_xfeat_upstream.src.vision.tracker import MinimapTracker


_LOGICAL_WIDTH = 1366
_LOGICAL_HEIGHT = 768
_ASSETS = Path(__file__).resolve().parent / "vision_assets"
_MINIMAP_SCORE = 0.73
_REGISTRATION_RETRY_SECONDS = 0.25


def _restore_capture_yellow(crop, candidate_sizes, witness):
    """Normalize the blue-channel spread of one HDMI yellow-dot component."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (22, 80, 185), (32, 255, 255))
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(yellow, connectivity=8)
    repair = None
    for label, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if (width, height) not in candidate_sizes or not 0.42 * width * height <= area <= 60:
            continue
        if math.dist(centroids[label], witness) > 1.5:
            continue
        region = np.s_[y:y + height, x:x + width]
        component = labels[region] == label
        colors = crop[region][component]
        blue, green, red = np.ptp(colors.astype(np.int16), axis=0)
        if not (48 < blue <= 76 and green <= 112 and red <= 96):
            continue
        if repair is not None:
            return None
        repair = region, component, int(np.median(colors[:, 0]))
    if repair is None:
        return None

    region, component, middle_blue = repair
    corrected = crop.copy()
    channel = corrected[region][:, :, 0]
    channel[component] = np.clip(channel[component], max(0, middle_blue - 23),
                                 min(255, middle_blue + 23))
    corrected_hsv = cv2.cvtColor(corrected[region], cv2.COLOR_BGR2HSV)
    if not np.array_equal(cv2.inRange(corrected_hsv, (22, 80, 185), (32, 255, 255)), yellow[region]):
        return None
    return corrected


class YellowWorldReference:
    """Run the upstream minimap reference and expose its independent measurement."""

    def __init__(self, map_id=None):
        map_text = str(map_id)
        valid_map_id = 1 <= len(map_text) <= 9 and map_text.isascii() and map_text.isdigit()
        self.map_id = map_text.zfill(9) if valid_map_id else None
        self.tracker = MinimapTracker(enable_template_tracking=False)
        self.graph = None
        self.canvas_size = None
        self._artwork_path = _ASSETS / f"maple_{self.map_id}_minimap.png"
        self._artwork = None
        self._alternates = ()
        self._box = None
        self._reference_tone = None
        self._reference_mask = None
        self._retry_registration_at = 0.0
        if self.map_id is not None:
            self._load_world_reference()

    def _load_world_reference(self):
        data_path = self._artwork_path.with_suffix(".json")
        if not data_path.is_file() or not self._artwork_path.is_file():
            return
        data = json.loads(data_path.read_text(encoding="utf-8"))
        artwork = self._artwork_path.read_bytes()
        data["miniMap"]["canvas"] = b64encode(artwork).decode("ascii")
        self.graph = PlatformGraphBuilder.build_from_map_dict(data)
        self.canvas_size = self.graph.get_minimap_canvas_size()
        self._artwork = cv2.imdecode(np.frombuffer(artwork, np.uint8), cv2.IMREAD_UNCHANGED)
        if self._artwork is None or self._artwork.ndim != 3 or self._artwork.shape[2] != 4:
            self._artwork = None
            self.graph = None
            return
        self._alternates = tuple(path for path in _ASSETS.glob("maple_*_minimap.png")
                                 if path != self._artwork_path)
        self.tracker.set_expected_canvas_image(self.graph.get_minimap_canvas_gray(), self.map_id,
                                               self.graph.get_minimap_canvas_gray_variants())

    def _register_full_canvas(self, frame):
        if self._box is not None:
            x, y, width, height = self._box
            tone = np.sqrt(cv2.cvtColor(frame[y:y + height, x:x + width],
                                        cv2.COLOR_BGR2GRAY).astype(np.float32))
            score = float(cv2.matchTemplate(tone, self._reference_tone, cv2.TM_CCOEFF_NORMED,
                                            mask=self._reference_mask)[0, 0])
            if math.isfinite(score) and _MINIMAP_SCORE <= score <= 1.001:
                return self._box, score
        now = time.perf_counter()
        if now < self._retry_registration_at:
            return None, None
        match = register_cw_minimap(frame, self._artwork_path, alternate_assets=self._alternates)
        if match is None:
            self._retry_registration_at = time.perf_counter() + _REGISTRATION_RETRY_SECONDS
            return None, None
        self._retry_registration_at = 0.0
        self._box = match.x, match.y, match.width, match.height
        template = cv2.resize(self._artwork, (match.width, match.height), interpolation=cv2.INTER_AREA)
        self._reference_tone = np.sqrt(cv2.cvtColor(template[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32))
        self._reference_mask = cv2.erode(cv2.inRange(template[:, :, 3], 222, 255), np.ones((3, 3), np.uint8))
        self.tracker.reset_map_calibration()
        return self._box, match.score

    def detect(self, frame):
        start = time.perf_counter()
        output = dict(detected=False, raw_world=None, snapped_world=None, body_reference_offset_y=45.0,
                      inner_box=None, dot_pixel=None, screen_pixel=None, conversion=None,
                      canvas_score=None, capture_color_normalized=False)
        if frame is not None and frame.ndim == 3 and frame.shape[2] == 3 and frame.size:
            self._detect_frame(frame, output)
        output["elapsed_ms"] = (time.perf_counter() - start) * 1000
        return output

    def _detect_frame(self, frame, output):
        height, width = frame.shape[:2]
        scale_x, scale_y = width / _LOGICAL_WIDTH, height / _LOGICAL_HEIGHT
        logical = frame if (width, height) == (_LOGICAL_WIDTH, _LOGICAL_HEIGHT) else cv2.resize(
            frame, (_LOGICAL_WIDTH, _LOGICAL_HEIGHT), interpolation=cv2.INTER_AREA)
        if self.graph is None:
            result = self.tracker.detect(logical)
            if result.inner_box is None:
                return
            x, y, box_width, box_height = result.inner_box
        else:
            box, score = self._register_full_canvas(logical)
            if box is None:
                return
            x, y, box_width, box_height = box
            crop = logical[y:y + box_height, x:x + box_width]
            self.tracker.set_manual_inner_box((0, 0, box_width, box_height))
            output["canvas_score"] = score
            result = self.tracker.detect(crop)
            if not result.is_detected:
                witness = observe_yellow_dot(logical, minimap_rect(logical))
                if witness is not None:
                    (dot_x, dot_y), _ = witness
                    corrected = _restore_capture_yellow(crop, self.tracker.yellow_candidate_sizes, (dot_x - x, dot_y - y))
                    if corrected is not None:
                        result = self.tracker.detect(corrected)
                        output["capture_color_normalized"] = bool(result.is_detected)

        left, top = round(x * scale_x), round(y * scale_y)
        right, bottom = round((x + box_width) * scale_x), round((y + box_height) * scale_y)
        output["inner_box"] = (left, top, right - left, bottom - top)
        if not result.is_detected or result.norm_pos is None:
            return

        dot_x, dot_y = result.subpixel_pos or result.pixel_pos
        output.update(detected=True, dot_pixel=[dot_x, dot_y],
                      screen_pixel=[(x + dot_x) * scale_x, (y + dot_y) * scale_y])
        if self.graph is not None:
            # The registered crop contains the whole canvas. Restore its WZ scale
            # before calling the upstream conversion, which also supports scrolling maps.
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, self.canvas_size, interpolation=cv2.INTER_AREA)
            conversion = {}
            world = self.graph.minimap_norm_to_world(*result.norm_pos, crop_gray_frame=gray, debug_out=conversion)
            snapped = self.graph.get_snapped_player_world_pos(*world)
            output.update(raw_world=list(map(float, world)), snapped_world=list(map(float, snapped)),
                          conversion=conversion)
