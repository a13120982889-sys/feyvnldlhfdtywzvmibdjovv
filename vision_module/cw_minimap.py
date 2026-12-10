"""Recognize the right edge of a wide Classic World minimap."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


DEFAULT_MINIMAP_RECT = (3, 1, 237, 212)
MAX_MINIMAP_WIDTH = 1366 - DEFAULT_MINIMAP_RECT[0]
_TITLE_SEARCH_WIDTH = 760


@lru_cache(maxsize=1)
def _dot_template():
    path = Path(__file__).resolve().parent.parent / "templates" / "player_dot.png"
    try:
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    except OSError:
        return None


def observe_yellow_dot(frame, box, *, registered_canvas=False):
    """Read a unique current-frame dot from a minimap window or verified inner canvas."""
    if box is None:
        return None
    x, y, width, height = (int(round(value)) for value in box)
    if x < 0 or y < 0 or width < 60 or height < 54 or x + width > frame.shape[1] or y + height > frame.shape[0]:
        return None
    template = _dot_template()
    if template is None:
        return None
    if registered_canvas:
        left, top = x, y
        crop = frame[y:y + height, x:x + width]
    else:
        left, top = x + 6, y + round(height * .43)
        crop = frame[top:y + height - 5, left:x + width - 6]
    th, tw = template.shape
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    blue, green, red = np.moveaxis(crop.astype(np.int16), -1, 0)
    yellow = (red >= 176) & (green >= 148) & (red - blue >= 65) & (green - blue >= 45) & (abs(red - green) <= 53)
    cores = cv2.boxFilter(yellow.astype(np.uint8), cv2.CV_8U, (3, 3), normalize=False)
    response = cv2.matchTemplate(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), template, cv2.TM_CCOEFF_NORMED)
    cy, cx = th // 2, tw // 2
    response[cores[cy:cy + response.shape[0], cx:cx + response.shape[1]] < 5] = -1.
    _, score, _, (px, py) = cv2.minMaxLoc(response)
    if score < (.74 if registered_canvas else .75):
        return None
    response[max(0, py - th):py + th + 1, max(0, px - tw):px + tw + 1] = -1.
    if score - float(response.max()) < .075:
        return None
    return (float(left + px + cx), float(top + py + cy)), (width, height)


def minimap_rect(frame, legacy=DEFAULT_MINIMAP_RECT):
    """Return a capture rectangle in the original route coordinate system."""
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
            or frame.shape[0] < 158 or frame.shape[1] <= legacy[0] + legacy[2]):
        return legacy

    left, top, width, height = legacy
    title = frame[:84, :_TITLE_SEARCH_WIDTH].astype(np.int16)
    blue, green, red = np.moveaxis(title, -1, 0)
    orange = ((red >= 138) & (green >= 92) & (green - blue >= 23)
              & (red - green >= 24))
    components = cv2.connectedComponentsWithStats(orange.astype(np.uint8))[2][1:]
    right_edges = []
    for x, y, button_w, button_h, area in components.tolist():
        button_end = x + button_w
        right = button_end + 7
        if not (19 <= y <= 65 and 25 <= button_w <= 45 and 6 <= button_h <= 15
                and area >= 0.66 * button_w * button_h
                and left + width + 2 < right <= frame.shape[1]):
            continue

        cyan_button = (blue[y:y + button_h, x - 33:x - 15]
                       - red[y:y + button_h, x - 33:x - 15] > 65)
        light_title = np.min(title[y + 1:y + button_h - 1, 72:x - 33], axis=-1)
        if np.count_nonzero(cyan_button) < 35 or np.mean(light_title > 205) < 0.70:
            continue

        name_band = frame[y + button_h + 4:y + button_h + 28, 65:right - 11].astype(np.int16)
        band_blue, band_green, band_red = np.moveaxis(name_band, -1, 0)
        sky_blue = ((band_blue - band_red > 27) & (band_green - band_red > 18)
                    & (band_blue - band_green < 42))
        edge = frame[y + 63:y + 101, button_end + 1:button_end + 5]
        pale_edge = (np.min(edge, axis=-1) >= 160) & (np.ptp(edge, axis=-1) < 55)
        if np.mean(sky_blue) >= 0.56 and np.any(pale_edge.mean(axis=0) >= 0.80):
            right_edges.append(right)

    if len(right_edges) == 1:
        return left, top, right_edges[0] - left, height
    return legacy


def wide_minimap_dot_scores(image, gray, template):
    """Exclude non-yellow shapes and the border from wide CW dot matching."""
    response = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    horizontal_edges = (gray[:, 16:-11] >= 182).mean(axis=1) > 0.86
    header_rows = np.flatnonzero(horizontal_edges[68:135]) + 68
    if not header_rows.size:
        return np.zeros_like(response)
    groups = np.split(header_rows, np.flatnonzero(np.diff(header_rows) > 5) + 1)
    first_separator = groups[0]
    if len(first_separator) < 2:
        return np.zeros_like(response)

    body_top = first_separator[-1] + 1
    lower_edge = np.flatnonzero(horizontal_edges[body_top + 25:])
    body_bottom = body_top + 25 + lower_edge[0] if lower_edge.size else gray.shape[0]
    pixels = image[body_top:body_bottom, 14:-9].astype(np.int16)
    blue, green, red = np.moveaxis(pixels, -1, 0)
    yellow = ((red >= 176) & (green >= 145) & (red - blue >= 65)
              & (green - blue >= 40) & (red - 65 <= green) & (green <= red + 30))
    votes = cv2.boxFilter(yellow.astype(np.uint8), cv2.CV_8U, (3, 3),
                          normalize=False, borderType=cv2.BORDER_CONSTANT)
    allowed = np.zeros(gray.shape, dtype=bool)
    allowed[body_top:body_bottom, 14:-9] = yellow & (votes >= 3)
    center_y, center_x = template.shape[0] // 2, template.shape[1] // 2
    response[~allowed[center_y:center_y + response.shape[0],
                      center_x:center_x + response.shape[1]]] = 0.0
    return response
