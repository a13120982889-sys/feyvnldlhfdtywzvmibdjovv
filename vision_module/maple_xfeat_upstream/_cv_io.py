"""Windows path support for the vendored OpenCV file operations."""

from pathlib import Path

import cv2
import numpy as np


def __getattr__(name):
    return getattr(cv2, name)


def imread(filename, flags=cv2.IMREAD_COLOR):
    try:
        data = np.frombuffer(Path(filename).read_bytes(), np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error):
        return None


def imwrite(filename, image, params=()):
    path = Path(filename)
    try:
        ok, data = cv2.imencode(path.suffix, image, params)
        if ok:
            path.write_bytes(data.tobytes())
        return ok
    except (OSError, cv2.error):
        return False
