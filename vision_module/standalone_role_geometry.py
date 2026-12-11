"""Read native CW minimap geometry without waiting on the capture thread."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
from threading import Lock
import time

import cv2

from .player_localization_standalone.player_localization_lab.geometry import MinimapGeometry


_LAB_ROOT = Path(os.environ.get("HALCYON_WZ_LAB_ROOT", "wz-lab"))
_SPLIT_WZ_ROOT = Path(os.environ.get("HALCYON_WZ_SPLIT_ROOT", "wz-split"))
_IMG_ROOT = Path(os.environ.get("HALCYON_WZ_IMAGE_ROOT", "wz-images"))

# The standalone environment provides its own WZ parser and cryptography library.
# Keep those imports in its interpreter to avoid mixing both applications' modules.
_READ_GEOMETRY = """
import json
from pathlib import Path
import sys

root = Path.cwd()
sys.path.insert(0, str(root))
from src.vision.split_wz_reader import SplitWzReader
from src.vision.wz_map_reader import WzMapReader

map_id = int(sys.argv[1])
parser = root / 'wz_python_tool'
split_root, img_root = map(Path, sys.argv[2:4])
readers = []
if split_root.is_dir():
    readers.append(SplitWzReader(split_root, parser))
if img_root.is_dir():
    readers.append(WzMapReader(img_root, iv_hex='00000000', parser_root=parser))
for reader in readers:
    try:
        data = reader.load_map(map_id)
        minimap = data.get('miniMap') or {}
        if int(data.get('id', -1)) == map_id and minimap.get('canvas'):
            print(json.dumps(dict(map_id=map_id, minimap_meta=minimap,
                                  vr_bounds=data.get('vrBounds') or {},
                                  footholds=data.get('footholds') or []), allow_nan=False))
            break
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        continue
"""


class StandaloneRoleGeometry:
    def __init__(self, *, lab_root=_LAB_ROOT, split_root=_SPLIT_WZ_ROOT, img_root=_IMG_ROOT):
        self.lab_root = Path(lab_root)
        self.split_root = Path(split_root)
        self.img_root = Path(img_root)
        self.lock = Lock()
        self.executor = None
        self.pending = None
        self.cache = OrderedDict()
        self.closed = False

    def _load(self, map_id):
        try:
            lab_root = self.lab_root.resolve()
            python = lab_root / ".venv" / "Scripts" / "python.exe"
            if not python.is_file():
                return None
            child = subprocess.run(
                [str(python), "-I", "-B", "-c", _READ_GEOMETRY, str(map_id),
                 str(self.split_root.resolve()), str(self.img_root.resolve())],
                cwd=lab_root, capture_output=True, check=True, timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            data = json.loads(child.stdout)
            if not isinstance(data, dict) or data.get("map_id") != map_id:
                return None
            MinimapGeometry(data, 1.)
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, cv2.error):
            return None
        return data

    def get(self, map_id):
        digits = str(map_id)
        if not digits.isascii() or not digits.isdigit() or len(digits) > 9:
            return None
        map_id = int(digits)
        with self.lock:
            if self.closed:
                return None
            now = time.monotonic()
            if self.pending is not None and self.pending[1].done():
                previous_id, future = self.pending
                self.pending = None
                self.cache[previous_id] = (future.result(), now + 30.)
                self.cache.move_to_end(previous_id)
                if len(self.cache) > 12:
                    self.cache.popitem(last=False)
            if map_id in self.cache:
                data, retry_at = self.cache[map_id]
                self.cache.move_to_end(map_id)
                if data is not None or now < retry_at:
                    return data
            if self.pending is None:
                if self.executor is None:
                    self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="StandaloneRoleGeometry")
                self.pending = (map_id, self.executor.submit(self._load, map_id))
        return None

    def close(self):
        with self.lock:
            self.closed = True
            self.pending = None
            self.cache.clear()
            executor, self.executor = self.executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
