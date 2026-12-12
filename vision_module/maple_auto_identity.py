"""Bind a CW HUD character name to its matching in-world nameplate."""

from dataclasses import dataclass
from math import ceil, floor
from unicodedata import normalize

import cv2
import numpy as np

from .role_card import is_character_portrait_card


_HUD_JOB_TITLES = frozenset({
    "beginner", "warrior", "swordman", "swordsman", "magician", "archer", "bowman", "thief", "pirate",
    "fighter", "page", "spearman", "crusader", "hero", "paladin", "wizard", "mage", "archmage",
    "cleric", "priest", "bishop", "hunter", "crossbowman", "ranger", "sniper", "bowmaster", "marksman",
    "rogue", "assassin", "bandit", "hermit", "shadower", "brawler", "gunslinger", "marauder",
    "outlaw", "buccaneer", "corsair",
})


@dataclass(frozen=True)
class PlayerIdentity:
    name: str
    bbox: tuple[int, int, int, int]
    feet: tuple[int, int]
    nameplate_box: tuple[int, int, int, int]


def _name(text):
    if not isinstance(text, str):
        return None
    name = normalize("NFKC", text).strip().casefold()
    if 2 <= len(name) <= 24 and all(letter.isalnum() or letter in "_-" for letter in name):
        return name
    return None


def _image(frame):
    return isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0


def _scaled(frame, bounds):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bounds
    return (round(x1 * width / 1366), round(y1 * height / 768),
            round(x2 * width / 1366), round(y2 * height / 768))


def _patch(frame, rect):
    x, y, width, height = rect
    return frame[y:y + height, x:x + width]


def _text_image(image):
    return cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def _readable(image):
    return min(image.shape[:2]) >= 6 and int(image.max()) - int(image.min()) >= 32


def _tight_glyph_rows(frame, rect):
    x, y, width, height = rect
    gray = cv2.cvtColor(_patch(frame, rect), cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = gray - cv2.GaussianBlur(gray, (0, 0), 1.1)
    row_ink = np.count_nonzero((gray > 112) & (edge > 12), axis=1)
    rows = np.flatnonzero((row_ink >= max(2, width * .055)) & (row_ink < width * .65))
    if not rows.size:
        return rect
    parts = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    glyphs = max(parts, key=lambda part: (len(part), row_ink[part].sum()))
    pixels_per_768 = frame.shape[0] / 768
    if not max(5, 6 * pixels_per_768) <= len(glyphs) <= 13 * pixels_per_768:
        return rect
    pad = max(1, round(pixels_per_768))
    top = max(0, y + int(glyphs[0]) - pad)
    bottom = min(frame.shape[0], y + int(glyphs[-1]) + pad + 1)
    if bottom - top < 8:
        return rect
    return x, top, width, bottom - top


def _iou(left, right):
    ax, ay, aw, ah = left
    bx, by, bw, bh = right
    shared = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return shared / (aw * ah + bw * bh - shared)


class AutoRoleIdentity:
    def __init__(self):
        self._engine = None

    def _ocr(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(use_cls=False, det_limit_side_len=416, det_limit_type="max",
                                    intra_op_num_threads=2, inter_op_num_threads=1)
        return self._engine

    def read_nameplate(self, image):
        if not _image(image) or not _readable(image):
            return None
        results, _ = self._ocr()(_text_image(image), use_det=False, use_cls=False)
        if not results or results[0][1] < .84:
            return None
        return _name(results[0][0])

    def read_hud(self, frame):
        if not _image(frame):
            return None
        for first, last in ((745, 761), (749, 764)):
            x1, y1, x2, y2 = _scaled(frame, (367, first, 490, last))
            name = self.read_nameplate(frame[y1:y2, x1:x2])
            if name is not None and name not in _HUD_JOB_TITLES:
                return name
        # A title bar or a change in capture cropping shifts both HUD text rows together.
        x1, y1, x2, y2 = _scaled(frame, (350, 722, 510, 768))
        image = frame[y1:y2, x1:x2]
        if not _readable(image):
            return None
        observed, _ = self._ocr()(_text_image(image), use_cls=False)
        scale = 4 * frame.shape[0] / 768
        lines = [(min(point[0] for point in points), min(point[1] for point in points), _name(text))
                 for points, text, score in observed or () if score >= .88 and _name(text)]
        names = {name for x, y, name in lines if name not in _HUD_JOB_TITLES
                 and any(8 * scale <= y - other_y <= 18 * scale and abs(x - other_x) <= 7 * scale
                         for other_x, other_y, _ in lines)}
        return next(iter(names)) if len(names) == 1 else None

    @staticmethod
    def _candidate_boxes(frame, proposals, minimap_box):
        height, width = frame.shape[:2]
        scale = height / 768
        boxes = []
        for confidence, raw_box in sorted(proposals, key=lambda item: item[0], reverse=True):
            x, y, w, h = (round(value) for value in raw_box)
            box = (x, y, w, h)
            if (confidence < .40 or not (26 * scale <= w <= 99 * scale and 35 * scale <= h <= 112 * scale)
                    or x < 0 or y < 0 or x + w > width or y + h > height * .86
                    or is_character_portrait_card(frame, box)):
                continue
            if minimap_box is not None:
                mx, my, mw, mh = minimap_box
                if mx <= x + w / 2 <= mx + mw and my <= y + h / 2 <= my + mh:
                    continue
            if not any(_iou(box, other) >= .67 for other in boxes):
                boxes.append(box)
            if len(boxes) == 8:
                break
        return boxes

    @staticmethod
    def _region(frame, middle, baseline, width, start, height):
        x1, x2 = round(middle - width / 2), round(middle + width / 2)
        y1, y2 = round(baseline + start), round(baseline + start + height)
        if 0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]:
            return x1, y1, x2 - x1, y2 - y1
        return None

    def _read_near_feet(self, frame, boxes, hud_name):
        scale = frame.shape[0] / 768
        line_width = max(18, min(140, len(hud_name) * 6.55 + 7)) * scale
        crops = []
        for box in boxes:
            x, y, w, h = box
            for dx, dy in ((0., 2.), (.15, 2.), (-.15, 2.), (0., 5.)):
                rect = self._region(frame, x + w / 2 + w * dx, y + h, line_width, dy * scale, 15 * scale)
                if rect is not None and _readable(image := _patch(frame, rect)):
                    crops.append((box, rect, _text_image(image)))
        if not crops:
            return {}
        recognized, _ = self._ocr().text_rec([image for _, _, image in crops], return_word_box=True)
        result = {}
        for (box, rect, _), (text, score, position) in zip(crops, recognized):
            if score < .86 or _name(text) != hud_name or score <= result.get(box, (0., None))[0]:
                continue
            column_count, _, groups, _, glyph_scores = position
            columns = [column for group in groups for column in group]
            if not columns or min(glyph_scores, default=0.) < .55:
                continue
            x, y, w, h = rect
            pixel_per_column = w / column_count
            text_x = x + (min(columns) + max(columns) + 1) * pixel_per_column / 2
            if abs(text_x - box[0] - box[2] / 2) > max(8 * scale, box[2] * .22):
                continue
            left = max(x, floor(x + (min(columns) - 1.5) * pixel_per_column))
            right = min(x + w, ceil(x + (max(columns) + 2.5) * pixel_per_column))
            if right - left >= 15:
                result[box] = (score, _tight_glyph_rows(frame, (left, y, right - left, h)))
        return result

    def _find_nameplates(self, frame, boxes, hud_name):
        scale = frame.shape[0] / 768
        result = {}
        for box in boxes:
            x, y, w, h = box
            center, feet = x + w / 2, y + h
            width = max(w * 1.48, (len(hud_name) * 7 + 31) * scale)
            rect = self._region(frame, center, feet, width, -8 * scale, 32 * scale)
            if rect is None or not _readable(image := _patch(frame, rect)):
                continue
            lines, _ = self._ocr()(_text_image(image), use_cls=False)
            for points, text, score in lines or ():
                if score < .86 or _name(text) != hud_name:
                    continue
                x1 = rect[0] + floor(min(point[0] for point in points) / 4)
                y1 = rect[1] + floor(min(point[1] for point in points) / 4)
                x2 = rect[0] + ceil(max(point[0] for point in points) / 4)
                y2 = rect[1] + ceil(max(point[1] for point in points) / 4)
                if (abs((x1 + x2) / 2 - center) <= max(8 * scale, w * .22)
                        and feet - 5 * scale <= y1 <= feet + 13 * scale
                        and 8 * scale <= y2 - y1 <= 22 * scale and x2 - x1 >= 15):
                    result[box] = (score, _tight_glyph_rows(frame, (x1, y1, x2 - x1, y2 - y1)))
        return result

    @staticmethod
    def hud_glyph(frame):
        """The HUD and in-world label render the same font, including its exact spacing."""
        x1, y1, x2, y2 = _scaled(frame, (365, 746, 489, 765))
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        ink = gray > max(110, float(np.median(gray)) + 50)
        ink[ink.mean(axis=1) > .70] = False  # white window border
        rows = np.flatnonzero(ink.any(axis=1))
        if not rows.size:
            return None
        line = max(np.split(rows, np.flatnonzero(np.diff(rows) > 1)+1), key=len)
        ink[:line[0]] = False
        ink[line[-1]+1:] = False
        ys, xs = np.where(ink)
        scale = frame.shape[0] / 768
        if len(xs) < 18 or not 5 * scale <= np.ptp(ys) <= 12 * scale or np.ptp(xs) < 10 * scale:
            return None
        pad = max(1, round(2 * scale))
        return gray[max(0, ys.min()-pad):ys.max()+pad+1, max(0, xs.min()-pad):xs.max()+pad+1].copy()

    @staticmethod
    def locate_glyph(frame, glyph, name, minimap_box=None):
        if glyph is None:
            return None
        height, width = frame.shape[:2]
        scale = height / 768
        top, bottom = round(.10 * height), round(.86 * height)
        gray = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2GRAY)
        gh, gw = glyph.shape
        if gh >= len(gray) or gw >= width:
            return None
        scores = cv2.matchTemplate(gray, glyph, cv2.TM_CCOEFF_NORMED)
        if minimap_box is not None:
            mx, my, mw, mh = map(int, minimap_box)
            scores[max(0, my-top-gh):max(0, my+mh-top), max(0, mx-gw):mx+mw] = -1
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < .78:
            return None
        scores[max(0, y-gh//2):y+gh//2+1, max(0, x-gw//2):x+gw//2+1] = -1
        if cv2.minMaxLoc(scores)[1] >= max(.74, best-.10):
            return None
        y += top
        cx, feet = x + gw // 2, y - round(3 * scale)
        # Native CW sprite envelope, anchored at the name, independent of attack effects.
        half, h = round(34 * scale), round(96 * scale)
        if cx < half or cx + half > width or feet < h:
            return None
        # A low cap has an outline across the centre just above the face. Keep
        # the taller envelope if that edge is missing (pointed hats / hair).
        radius = max(1, round(10*scale))
        crown = frame[feet-round(68*scale):feet-round(52*scale), cx-radius:cx+radius]
        if len(crown) >= 6:
            row = cv2.cvtColor(crown, cv2.COLOR_BGR2GRAY).mean(axis=1)
            edge = max(2, round(3*scale))
            if np.any((row[:-edge] < 108) & (row[edge:] - row[:-edge] > 46)):
                h = round(68*scale)
        body = (cx-half, feet-h, 2*half, h)
        if any(is_character_portrait_card(frame, (cx-half, feet-n, 2*half, n))
               for n in (64, 74, 82) if feet >= n):
            return None
        return PlayerIdentity(name, body, (cx, feet), (x, y, gw, gh))

    def identify(self, frame, proposals, hud_name, *, minimap_box=None):
        if not _image(frame) or not (hud_name := _name(hud_name)):
            return None
        if not proposals:
            candidate = self.locate_glyph(frame, self.hud_glyph(frame), hud_name, minimap_box)
            if candidate is None:
                return None
            x, y, w, h = candidate.nameplate_box
            for pad in (0, 2):
                if x >= pad and self.read_nameplate(frame[y-1:y+h+1, x-pad:x+w+pad]) == hud_name:
                    return candidate
            return None
        boxes = self._candidate_boxes(frame, proposals, minimap_box)
        matches = self._read_near_feet(frame, boxes, hud_name)
        if not matches:
            matches = self._find_nameplates(frame, boxes, hud_name)
        if len(matches) != 1:
            return None
        (body, (_, nameplate)), = matches.items()
        x, y, width, height = body
        tx, ty, tw, _ = nameplate
        for other in boxes:
            if other == body:
                continue
            ox, oy, ow, oh = other
            if abs(ox + ow / 2 - tx - tw / 2) < ow * .20 and abs(oy + oh - y - height) < oh * .24:
                return None
        return PlayerIdentity(hud_name, body, (x + width // 2, min(y + height, ty)), nameplate)
