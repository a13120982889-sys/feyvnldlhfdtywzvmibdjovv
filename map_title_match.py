"""Offline OCR and conservative matching for the CW map catalog.

For image OCR, install rapidocr-onnxruntime==1.4.4 into the project's Python
environment. Its OCR weights are bundled in the wheel. Text-only matching
requires only the Python standard library.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import math
from pathlib import Path
import re
from threading import Lock
from typing import Iterable, Mapping
import unicodedata


_OCR_CONFIDENCE = 0.72
_FUZZY_CONFIDENCE = 0.82
_FUZZY_SIMILARITY = 0.90
_AMBIGUITY_MARGIN = 0.07
_TITLE_WORDS = re.compile(r"[^\W_]+")
_TITLE_NUMBERS = re.compile(r"\d+|\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b")
_ROMAN_SUFFIX = re.compile(r" (?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)$")
_ROMAN_OCR = re.compile(r"[ivxl1]{0,5}$")
_DIGITS = re.compile(r"\d+")
_CATALOG_LABEL = re.compile(r"^\[(\d{9})\]\s*(.+)$")


class OCRUnavailableError(RuntimeError):
    """The optional local OCR backend cannot start."""


@dataclass(frozen=True)
class OCRLine:
    text: str
    confidence: float = 1.0


@dataclass(frozen=True)
class MapTitleMatch:
    map_key: str | None = None
    map_id: str | None = None
    map_name: str | None = None
    score: float = 0.0
    reason: str = "not_found"
    candidates: tuple[str, ...] = ()
    lines: tuple[OCRLine, ...] = ()


@dataclass(frozen=True)
class MinimapRegistration:
    x: int
    y: int
    width: int
    height: int
    score: float


@dataclass(frozen=True)
class _CatalogEntry:
    key: str
    map_id: str | None
    name: str
    area: str


def _normalize(text: str) -> str:
    return " ".join(_TITLE_WORDS.findall(unicodedata.normalize("NFKC", text).casefold()))


def _without_spaces(text: str) -> str:
    return text.replace(" ", "")


def _compact_similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, _without_spaces(first), _without_spaces(second), autojunk=False).ratio()


def _confidence(value: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, numeric)) if math.isfinite(numeric) else 0.0


def _catalog_entries(catalog: Mapping[str, Mapping]) -> dict[str, list[_CatalogEntry]]:
    entries: dict[str, list[_CatalogEntry]] = {}
    for key, data in catalog.items():
        label = _CATALOG_LABEL.fullmatch(key)
        name = str(data.get("cw_map_name") or data.get("cw_map_title") or (label[2] if label else ""))
        map_id = str(data.get("cw_map_id") or (label[1] if label else "")) or None
        if normalized := _normalize(name):
            area = str(data.get("cw_area") or data.get("cw_region") or "")
            entries.setdefault(normalized, []).append(
                _CatalogEntry(key, map_id, name, _without_spaces(_normalize(area)))
            )
    return entries


def _ocr_lines(lines: str | Iterable[OCRLine | str]) -> list[OCRLine]:
    source = lines.splitlines() if isinstance(lines, str) else lines
    output = []
    for line in source:
        current = line if isinstance(line, OCRLine) else OCRLine(line)
        if normalized := _normalize(current.text):
            output.append(OCRLine(normalized, _confidence(current.confidence)))
    return output


def _best_by_area(entries: list[_CatalogEntry], areas: set[str]) -> list[_CatalogEntry]:
    if len(entries) <= 1:
        return entries
    in_area = [entry for entry in entries if entry.area in areas]
    return in_area or entries


def _resolved(entries: list[_CatalogEntry], score: float, reason: str) -> MapTitleMatch:
    candidates = tuple(entry.key for entry in entries)
    if len(entries) != 1:
        return MapTitleMatch(score=score, reason="ambiguous", candidates=candidates)
    candidate = entries[0]
    return MapTitleMatch(candidate.key, candidate.map_id, candidate.name, score, reason, candidates)


def match_map_title(
    lines: str | Iterable[OCRLine | str], catalog: Mapping[str, Mapping]
) -> MapTitleMatch:
    """Propose a unique map key from OCR evidence. Ambiguities require manual selection."""
    titles = _catalog_entries(catalog)
    observed = _ocr_lines(lines)
    if not titles or not observed:
        return MapTitleMatch()

    areas = {_without_spaces(line.text) for line in observed if line.confidence >= _OCR_CONFIDENCE}
    regions = {entry.area for entries in titles.values() for entry in entries if entry.area}
    indexed_titles: dict[str, list[str]] = {}
    for title in titles:
        indexed_titles.setdefault(_without_spaces(title), []).append(title)
    # OCR sometimes separates a title between two adjacent boxes. Join only for
    # exact matching so unrelated neighboring UI text cannot improve a fuzzy hit.
    evidence = observed + [
        OCRLine(first.text + " " + second.text, min(first.confidence, second.confidence))
        for first, second in zip(observed, observed[1:])
    ]
    exact: dict[str, float] = {}
    for line in evidence:
        # OCR sometimes drops spaces inside an otherwise correct title.
        for title in indexed_titles.get(_without_spaces(line.text), ()):
            if _DIGITS.findall(title) == _DIGITS.findall(line.text):
                exact[title] = max(line.confidence, exact.get(title, 0.0))

    def matches_region_only(title: str) -> bool:
        # Victoria Road, for example, is both an area heading and a map title.
        return _without_spaces(title) in regions and not any(
            entry.area in areas for entry in titles[title] if entry.area
        )

    viable_exact = {title: score for title, score in exact.items() if not matches_region_only(title)}
    if viable_exact:
        score = max(viable_exact.values())
        close_titles = [
            title for title, confidence in viable_exact.items() if score - confidence <= _AMBIGUITY_MARGIN
        ]
        close_entries = [entry for title in close_titles for entry in _best_by_area(titles[title], areas)]
        if score < _OCR_CONFIDENCE:
            return MapTitleMatch(score=score, reason="low_confidence",
                                 candidates=tuple(entry.key for entry in close_entries))
        return _resolved(close_entries, score, "exact")

    fuzzy: dict[str, tuple[float, float, float]] = {}
    for line in observed:
        if len(line.text) < 8:
            continue
        numbers = _TITLE_NUMBERS.findall(line.text)
        for title in titles:
            # Never guess a digit, numeric token position, or Roman-numbered area.
            if len(title) < 8 or _TITLE_NUMBERS.findall(title) != numbers or matches_region_only(title):
                continue
            similarity = max(
                SequenceMatcher(None, line.text, title, autojunk=False).ratio(),
                _compact_similarity(line.text, title),
            )
            if similarity < _FUZZY_SIMILARITY - _AMBIGUITY_MARGIN:
                continue
            score = similarity * line.confidence
            fuzzy[title] = max((score, similarity, line.confidence), fuzzy.get(title, (0.0, 0.0, 0.0)))
    if not fuzzy:
        if exact:
            return MapTitleMatch(
                score=max(exact.values()),
                reason="low_confidence",
                candidates=tuple(entry.key for title in exact for entry in titles[title]),
            )
        return MapTitleMatch()

    score, similarity, confidence = max(fuzzy.values())
    close_entries = [
        entry
        for title, (value, _, _) in fuzzy.items()
        if score - value <= _AMBIGUITY_MARGIN
        for entry in _best_by_area(titles[title], areas)
    ]
    if similarity < _FUZZY_SIMILARITY or confidence < _FUZZY_CONFIDENCE:
        return MapTitleMatch(score=score, reason="low_confidence",
                             candidates=tuple(entry.key for entry in close_entries))
    return _resolved(close_entries, score, "fuzzy")


def _upper_left(frame):
    height, width = frame.shape[:2]
    # Include margin for the dark bars around letterboxed capture previews.
    return frame[:max(1, round(height * 0.30)), :max(1, round(width * 0.48))]


def _minimap_header(crop):
    import cv2

    colors = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(colors, (84, 35, 110), (112, 115, 255))
    blue = cv2.morphologyEx(
        blue, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    )
    components = cv2.connectedComponentsWithStats(blue)[2][1:]
    headers = [
        (x, y, width, height, area) for x, y, width, height, area in components.tolist()
        if 65 <= width <= crop.shape[1] * 0.65 and 20 <= height <= crop.shape[0] * 0.55
        and 2.3 * height <= width <= 6 * height and area >= 0.48 * width * height
    ]
    return max(headers, key=lambda header: header[4])[:4] if headers else None


def _read_minimap_artwork(asset):
    import cv2
    import numpy as np

    if not asset:
        return None
    path = Path(asset)
    if path.drive.startswith("\\\\") or not path.is_file():
        return None
    try:
        template = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        return None
    if template is None or template.ndim != 3 or template.shape[2] != 4:
        return None
    return template


def _minimap_similarity(crop, asset, header) -> float:
    import cv2

    template = _read_minimap_artwork(asset)
    if template is None:
        return 0.0

    _, _, width, height = header
    template_height, template_width = template.shape[:2]
    # The classic minimap's header and the canvas beneath it scale together.
    canvas_width = template_width * width / 232
    canvas_height = template_height * height / 66
    if not (0.58 * width <= canvas_width <= 1.42 * width
            and 0.58 * crop.shape[0] <= canvas_height <= 1.42 * crop.shape[0]):
        return 0.0

    score = 0.0
    interior = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for width_scale in (0.90, 0.94, 0.97, 1.00, 1.03, 1.06):
        for height_scale in (0.92, 0.98, 1.04, 1.10):
            size = round(canvas_width * width_scale), round(canvas_height * height_scale)
            if size[0] > crop.shape[1] or size[1] > crop.shape[0]:
                continue
            scaled = cv2.resize(template, size, interpolation=cv2.INTER_AREA)
            opaque = cv2.inRange(scaled[:, :, 3], 221, 255)
            opaque = cv2.erode(opaque, interior)
            if cv2.countNonZero(opaque) < 0.16 * size[0] * size[1]:
                continue
            errors = cv2.matchTemplate(crop, scaled[:, :, :3], cv2.TM_SQDIFF_NORMED, mask=opaque)
            error = cv2.minMaxLoc(errors)[0]
            if math.isfinite(error):
                score = max(score, 1.0 - error)
    return score


def _classic_minimap_probe(frame, artwork_width):
    import cv2
    import numpy as np

    # Classic World's HUD uses 1366×768 logical pixels in full-game captures.
    normalized = cv2.resize(frame, (1366, 768), interpolation=cv2.INTER_AREA)
    width = max(220, round(artwork_width * 1.16) + 90)
    return np.sqrt(cv2.cvtColor(normalized[49:311, :width], cv2.COLOR_BGR2GRAY).astype(np.float32))


def _register_minimap_artwork(probe, artwork) -> MinimapRegistration | None:
    import cv2
    import numpy as np

    if min(artwork.shape[:2]) < 8:
        return None
    best = None
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for scale in (0.84, 0.90, 0.94, 0.97, 1.0, 1.03, 1.06, 1.10, 1.16):
        scaled = cv2.resize(artwork, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = scaled.shape[:2]
        if width > probe.shape[1] or height + 9 > probe.shape[0]:
            continue
        mask = cv2.erode(cv2.inRange(scaled[:, :, 3], 222, 255), kernel)
        if cv2.countNonZero(mask) < 0.15 * width * height:
            continue
        # Compare luminance structure so the dark Deep Passage terrain remains
        # identifiable even when the player and portal markers are brighter.
        tone = np.sqrt(cv2.cvtColor(scaled[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32))
        if tone[mask != 0].std() < 1.0:
            continue
        scores = cv2.matchTemplate(probe, tone, cv2.TM_CCOEFF_NORMED, mask=mask)[9:70, :91]
        scores[~np.isfinite(scores) | (scores > 1.001)] = -1
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if math.isfinite(score) and (best is None or score > best.score):
            best = MinimapRegistration(x, y + 58, width, height, max(0.0, min(1.0, score)))
    return best


def register_cw_minimap(frame, asset, *, alternate_assets=()) -> MinimapRegistration | None:
    """Locate authentic canvas art in 1366×768 logical coordinates."""
    if frame is None or not getattr(frame, "size", 0) or getattr(frame, "ndim", 0) != 3:
        return None
    artwork = _read_minimap_artwork(asset)
    if artwork is None:
        return None
    alternates = [other for path in alternate_assets if (other := _read_minimap_artwork(path)) is not None]
    probe = _classic_minimap_probe(frame, max(image.shape[1] for image in (artwork, *alternates)))
    match = _register_minimap_artwork(probe, artwork)
    if match is None or match.score < 0.73:
        return None
    for candidate in alternates:
        rival = _register_minimap_artwork(probe, candidate)
        if rival is not None and match.score - rival.score < .026:
            return None
    return match


_WRAITH_CANVAS_SIZE = (255, 66)


def _wraith_frame_edge(profile, start, stop, sign):
    import numpy as np

    slope = sign * np.diff(profile)
    section = slope[start:stop]
    index = start + int(np.argmax(section))
    strength = slope[index]
    if strength < 41:
        return None
    unrelated = np.abs(np.arange(start, stop) - index) > 3
    if np.any(unrelated) and strength - np.max(section[unrelated]) < 20:
        return None
    return index + 1


def _wraith_rail_similarity(a, b):
    import numpy as np

    a = a.astype(np.float32) - np.mean(a)
    b = b.astype(np.float32) - np.mean(b)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b)) / norm if norm else 0.0


def _wraith_rail_score(gray, template, left, top):
    import numpy as np

    height, width = template.shape
    rail_top, rail_bottom = (round(row * height / 66) for row in (38, 50))
    rail_left, rail_right = (round(col * width / 255) for col in (24, 232))
    patch = gray[top + rail_top:top + rail_bottom, left:left + width]
    reference = template[rail_top:rail_bottom]
    rail_reference = np.array_split(reference[:, rail_left:rail_right], 7, axis=1)
    rail_sample = np.array_split(patch[:, rail_left:rail_right], 7, axis=1)
    scores = sorted(_wraith_rail_similarity(expected, observed)
                    for expected, observed in zip(rail_reference, rail_sample))
    score = sum(scores[2:]) / 5
    # The run of bright track crosses the full canvas interior. Check a separate
    # inside/outside band at both ends to reject partial or longer lookalikes.
    peak_top, peak_bottom = (round(row * height / 66) for row in (42, 45))
    peak = gray[top + peak_top:top + peak_bottom, left:left + width]
    for [a, b], [c, d] in (((rail_left + 1, rail_left + 8), (rail_left - 8, rail_left - 2)),
                           ((rail_right - 8, rail_right - 1), (rail_right + 3, rail_right + 9))):
        if np.mean(peak[:, a:b]) - np.mean(peak[:, c:d]) < 19:
            return 0.0
    return score


def register_wraith_minimap(frame, asset, *, confirmed_map_id):
    """Register the rails after explicit identification of this map."""
    return register_wraith_minimap_artwork(frame, _read_minimap_artwork(asset),
                                          confirmed_map_id=confirmed_map_id)


def register_wraith_minimap_artwork(frame, artwork, *, confirmed_map_id):
    """Register an already loaded Area 3 canvas in logical capture coordinates."""
    import cv2
    import numpy as np

    if (confirmed_map_id != "010003068" or getattr(frame, "shape", None) != (768, 1366, 3)
            or getattr(artwork, "ndim", 0) != 3 or artwork.shape[:2] != _WRAITH_CANVAS_SIZE[::-1]
            or artwork.shape[2] < 3):
        return None
    crop = frame[:220, :330]
    header = _minimap_header(frame[:180, :550])
    if header is None:
        return None
    header_bottom = header[1] + header[3]
    if not 55 <= header_bottom <= 116:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    on_rows = np.median(gray[header_bottom + 8:header_bottom + 55], axis=0)
    on_cols = np.median(gray[:, 48:230], axis=1)
    left = _wraith_frame_edge(on_rows, 3, 32, -1)
    right = _wraith_frame_edge(on_rows, 240, 315, 1)
    upper = _wraith_frame_edge(on_cols, header_bottom - 10, header_bottom + 12, -1)
    bottom = _wraith_frame_edge(on_cols, header_bottom + 52, header_bottom + 79, 1)
    if any(value is None for value in (left, right, upper, bottom)):
        return None
    width = right - left
    if not 243 <= width <= 267:
        return None
    height = round(_WRAITH_CANVAS_SIZE[1] * width / _WRAITH_CANVAS_SIZE[0])
    if not -4 <= bottom - upper - height <= 2:
        return None
    artwork_gray = cv2.cvtColor(artwork[:, :, :3], cv2.COLOR_BGR2GRAY)
    candidates = []
    for rendered_height in range(height - 1, height + 2):
        template = cv2.resize(artwork_gray, (width, rendered_height), interpolation=cv2.INTER_AREA)
        for top in range(upper - 3, upper + 2):
            score = _wraith_rail_score(gray, template, left, top)
            # Express the template fit at the aspect ratio fixed by the side
            # rails. One row of resampling must not exaggerate the vertical scale.
            corrected_top = round(top + 43 * (rendered_height - height) / 66)
            candidates.append((score, corrected_top))
    score, top = max(candidates)
    plausible = [value for matching, value in candidates if matching >= score - .025]
    if score < .76 or max(plausible) - min(plausible) > 1:
        return None
    return MinimapRegistration(left, top, width, height, score)


def _numbered_minimap_match(frame, catalog, lines, primary):
    observed = [line for line in _ocr_lines(lines) if line.confidence >= _OCR_CONFIDENCE]
    areas = {_without_spaces(line.text) for line in observed}
    families: dict[tuple[str, str], list[_CatalogEntry]] = {}
    for title, entries in _catalog_entries(catalog).items():
        suffix = _ROMAN_SUFFIX.search(title)
        if suffix is None:
            continue
        base = _without_spaces(title[:suffix.start()])
        if len(base) < 8:
            continue
        for entry in entries:
            if entry.area in areas:
                families.setdefault((base, entry.area), []).append(entry)

    observed_titles = [(_without_spaces(line.text), line.confidence) for line in observed]
    eligible = []
    for (base, _), entries in families.items():
        title_score = max((confidence for text, confidence in observed_titles
                           if text.startswith(base) and _ROMAN_OCR.fullmatch(text[len(base):])), default=0.0)
        if len(entries) > 1 and title_score:
            eligible.append((title_score, entries))
    if len(eligible) != 1:
        return None
    title_score, entries = eligible[0]
    if primary.map_key is not None and primary.map_key not in {entry.key for entry in entries}:
        return None
    artworks = [_read_minimap_artwork(catalog[entry.key].get("cw_minimap_path")) for entry in entries]
    if any(artwork is None for artwork in artworks):
        return None
    probe = _classic_minimap_probe(frame, max(artwork.shape[1] for artwork in artworks))
    matches = [_register_minimap_artwork(probe, artwork) for artwork in artworks]
    if any(match is None for match in matches):
        return None
    ranked = sorted(zip(matches, entries), key=lambda pair: pair[0].score, reverse=True)
    best, entry = ranked[0]
    if best.score < 0.73 or best.score - ranked[1][0].score < 0.16:
        return None
    return _resolved([entry], (best.score + title_score) * 0.5, "minimap_confirmed")


class MapTitleReader:
    """Read the top-left game map title using a locally bundled CPU OCR model."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = Lock()

    def _recognize(self, image, *, detect=True) -> tuple[OCRLine, ...]:
        with self._lock:
            if self._engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR(use_cls=False, intra_op_num_threads=2, inter_op_num_threads=1)
                except Exception as error:
                    raise OCRUnavailableError(
                        "未能加载本地地图文字识别。请安装 rapidocr-onnxruntime==1.4.4 或手动选图。"
                    ) from error
            result, _ = self._engine(image, use_cls=False, use_det=detect)

        return tuple(
            OCRLine(str(text), _confidence(score))
            for *_, text, score in (result or ())
            if str(text).strip()
        )

    def read(self, frame, *, minimap_box=None) -> tuple[OCRLine, ...]:
        """Read the detected minimap or the usual upper-left title area."""
        import cv2

        if frame is None or not getattr(frame, "size", 0) or getattr(frame, "ndim", 0) != 3:
            return ()
        crop = _upper_left(frame)
        if minimap_box is not None:
            x, y, width, height = minimap_box
            guided = frame[max(0, y - 5):y + height + 5, max(0, x - 5):x + width + 5]
            if guided.size:
                crop = guided
        if int(crop.max()) - int(crop.min()) < 12:
            return ()
        image = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return self._recognize(image)

    def match(self, frame, catalog: Mapping[str, Mapping], *, minimap_box=None) -> MapTitleMatch:
        """Suggest a map from the full frame and leave confirmation to the caller."""
        lines = self.read(frame) if minimap_box is None else self.read(frame, minimap_box=minimap_box)
        primary = replace(match_map_title(lines, catalog), lines=lines)
        if frame is None or not getattr(frame, "size", 0) or frame.ndim != 3:
            return primary
        numbered = _numbered_minimap_match(frame, catalog, lines, primary) if lines else None
        if numbered is not None:
            return replace(numbered, lines=lines)
        if primary.map_key:
            return primary

        header = _minimap_header(_upper_left(frame))
        if not header:
            return primary
        x, y, width, height = header
        # The second text line is the map title. OCR it directly when the HUD's
        # tiny font or capture scaling prevented the text detector from finding it.
        tight = frame[y + round(height * 0.60):y + round(height * 0.87),
                      x + round(width * 0.18):x + round(width * 0.95)]
        padded = frame[y + round(height * 0.58):y + round(height * 0.86),
                       x + round(width * 0.18):x + round(width * 0.96)]
        stronger_lines = self._read_small_title(tight, padded)
        observed = _ocr_lines(lines + stronger_lines)
        # Minimap artwork can be shared by different numbered maps. Require the
        # primary text matcher for them. Otherwise require both OCR and artwork.
        title_lines = [line for line in observed if line.confidence >= 0.55
                       and len(line.text) >= 8 and not _TITLE_NUMBERS.search(line.text)]
        if not title_lines:
            return primary
        candidates = [
            entry for text, entries in _catalog_entries(catalog).items()
            if not _TITLE_NUMBERS.search(text)
            and any(_compact_similarity(text, line.text) >= 0.76 for line in title_lines)
            for entry in entries
        ]
        if not candidates:
            return primary

        canvas_top = y + height - 1
        canvas = frame[canvas_top:canvas_top + round(height * 1.44), x:x + width]
        ranked = sorted(
            ((_minimap_similarity(canvas, catalog[entry.key]["cw_minimap_path"], header), entry)
             for entry in candidates if catalog[entry.key].get("cw_minimap_path")),
            key=lambda pair: pair[0], reverse=True,
        )
        if not ranked or ranked[0][0] < 0.92:
            return primary
        score = ranked[0][0]
        competing = [other for value, other in ranked if score - value < _AMBIGUITY_MARGIN]
        result = _resolved(competing, score, "minimap_confirmed")
        return replace(result, lines=stronger_lines or lines)

    def _read_small_title(self, tight, padded) -> tuple[OCRLine, ...]:
        import cv2
        import numpy as np

        if not tight.size or not padded.size:
            return ()

        def recognize(image):
            border = tuple(int(value) for value in np.median(image.reshape(-1, 3), axis=0))
            image = cv2.copyMakeBorder(image, 4, 4, 7, 7, cv2.BORDER_CONSTANT, value=border)
            return self._recognize(image, detect=False)

        enlarged = cv2.resize(tight, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_LANCZOS4)
        observations = list(recognize(enlarged))
        # Convert the faint white strokes on the blue header to dark text on white.
        for image, offset in ((tight, 0.0), (padded, 7.0)):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            background = float(np.median(gray)) + offset
            contrast = np.uint8(np.clip(255 - (gray.astype(np.float32) - background) * 12, 0, 255))
            contrast = cv2.resize(contrast, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_NEAREST)
            observations.extend(recognize(cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)))
        return tuple(observations)

