from pathlib import Path

import cv2
import numpy as np


_GAME_WIDTH = 1366
_FRAME_WIDTH = 768
_SCALES = (1.0, 0.86, 1.16)
_HEADERS = (
    ("standby.png", "测谎开始提示", 0.88),
    ("sound.png", "听音测谎提示", 0.88),
    ("sound_game.png", "听音测谎窗口", 0.88),
    ("captcha.png", "文字输入窗口", 0.93),
)


def _read_template(path):
    try:
        pixels = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error):
        return None


def _resize_template(template, factor):
    height, width = template.shape
    return cv2.resize(template, (max(1, round(width * factor)), max(1, round(height * factor))),
                      interpolation=cv2.INTER_AREA if factor <= 1 else cv2.INTER_LINEAR)


def _find(frame, template):
    if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
        return 0.0, (0, 0)
    _, score, _, position = cv2.minMaxLoc(cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED))
    return score, position


def _verify_header(frame, preview, position, template, scale):
    height, width = frame.shape
    template = _resize_template(template, scale * width / _GAME_WIDTH)
    h, w = template.shape
    margin = max(4, round(width / 250))
    x = round(position[0] * width / preview.shape[1])
    y = round(position[1] * height / preview.shape[0])
    region = frame[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
    return _find(region, template)[0]


class PopupNoticeTemplates:
    def __init__(self, directory):
        directory = Path(directory)
        title = _read_template(directory / "guide_title.png")
        icons = _read_template(directory / "guide_icons.png")
        headers = [(label, threshold, _read_template(directory / filename))
                   for filename, label, threshold in _HEADERS]
        self._guides = []
        self._headers = []
        for scale in _SCALES:
            factor = scale * _FRAME_WIDTH / _GAME_WIDTH
            if title is not None and icons is not None:
                self._guides.append((_resize_template(title, factor), _resize_template(icons, factor)))
            self._headers.extend((label, threshold, _resize_template(template, factor), template, scale)
                                 for label, threshold, template in headers if template is not None)

    def __bool__(self):
        return bool(self._guides or self._headers)

    def match(self, frame):
        if frame is None or frame.ndim not in (2, 3) or min(frame.shape[:2]) < 32:
            return None
        native_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if float(np.ptp(native_gray)) < 12:
            return None
        height = max(1, round(native_gray.shape[0] * _FRAME_WIDTH / native_gray.shape[1]))
        gray = cv2.resize(native_gray, (_FRAME_WIDTH, height), interpolation=cv2.INTER_AREA)

        for title, icons in self._guides:
            score, (x, y) = _find(gray, icons)
            if score < 0.87:
                continue
            h, w = icons.shape
            nearby_title = gray[max(0, y - 4 * h):y, max(0, x - w // 2):x + w + w // 2]
            if _find(nearby_title, title)[0] >= 0.82:
                return "测谎说明窗口"

        for label, threshold, coarse, template, scale in self._headers:
            score, position = _find(gray, coarse)
            if score >= threshold:
                return label
            if score >= 0.68 and _verify_header(native_gray, gray, position, template, scale) >= threshold:
                return label
        return None
