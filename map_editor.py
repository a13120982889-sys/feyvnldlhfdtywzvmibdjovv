# -*- coding: utf-8 -*-
"""
朦胧冒险岛视觉AI助手 - 地图工坊
可视化添加巡航点、爬绳点，保存到config.json
"""
import os, sys, json, time, math, threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, simpledialog, ttk
from PIL import Image, ImageTk
import cv2
from collections import deque
from queue import Empty, SimpleQueue
import numpy as np
from mss import mss
import win32gui

from cw_route_recorder import RouteRecorder
from cw_route_preview import CALIBRATED_DRAFT_MAPS, draft_same_platform_endpoint, load_reference_terrain, render_reference_terrain
from vision_module.cw_minimap import DEFAULT_MINIMAP_RECT, minimap_rect, wide_minimap_dot_scores

# ========== 名称 ==========
# ★ 2026-10-31（用户要求）：地图编辑器改名为「地图工坊」，并且**作为脚本模块**编进主程序
#   （不再单独打一个 exe 塞进去）。要换名字只改这一处。
EDITOR_NAME = "地图工坊"

# ========== 路径 ==========
def _runtime_dirs():
    """APP_DIR：对外配置目录。被主程序拉起时用 --config-dir 传入（主exe旁，config.json唯一外显）；
    独立运行/开发时退回自身目录。RES_DIR：内置资源目录(onefile临时解包目录)，模板在此。"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 解析 --config-dir 参数
    app_dir = None
    try:
        argv = sys.argv
        if "--config-dir" in argv:
            i = argv.index("--config-dir")
            if i + 1 < len(argv) and argv[i + 1]:
                app_dir = argv[i + 1]
    except Exception:
        app_dir = None
    if not app_dir:
        def _is_temp_extract(d):
            try:
                _dl = os.path.abspath(d).replace("/", "\\").lower()
            except Exception:
                return True
            return (("\\temp\\onefile_" in _dl) or ("\\onefile_" in _dl)
                    or ("\\_mei" in _dl) or _dl.startswith("\\windows\\temp"))

        def _first_ok(cands):
            for _c in cands:
                if not _c:
                    continue
                try:
                    _c = os.path.abspath(_c)
                except Exception:
                    continue
                if _is_temp_extract(_c):
                    continue
                return _c
            return None

        if "__compiled__" in globals() or getattr(sys, "frozen", False):
            # One-file builds keep persistent data next to the original executable.
            launch_dir = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv and sys.argv[0] else None
            app_dir = _first_ok((launch_dir, os.path.dirname(os.path.abspath(sys.executable))))
        else:
            app_dir = script_dir
        if not app_dir:
            # 最后兜底：持久目录（宁可不放在 exe 旁边，也绝不放临时解压目录）
            try:
                app_dir = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                                       "MapleBot")
                os.makedirs(app_dir, exist_ok=True)
            except Exception:
                app_dir = script_dir
        # 可写性检查：不可写才退到当前工作目录
        def _writable(d):
            try:
                _t = os.path.join(d, ".write_test_editor.tmp")
                with open(_t, "w", encoding="utf-8") as _f:
                    _f.write("x")
                os.remove(_t)
                return True
            except Exception:
                return False
        if not _writable(app_dir):
            try:
                _cwd = os.getcwd()
                if _writable(_cwd):
                    app_dir = _cwd
            except Exception:
                pass
    return app_dir, script_dir
APP_DIR, RES_DIR = _runtime_dirs()
BASE_DIR = APP_DIR
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
TPL_PATH = os.path.join(RES_DIR, "templates", "player_dot.png")

# ========== 主题 ==========
class Theme:
    BG = "#181D24"
    PANEL = "#1E2631"
    SURFACE = "#283342"
    INSET = "#111720"
    BORDER = "#364559"
    ACCENT = "#89B8FF"
    ACCENT_BG = "#263C5B"
    TEXT = "#EFF4FA"
    TEXT2 = "#A9B7C9"
    WARN = "#F19DA7"
    GOOD = "#78D3A9"
    ORANGE = "#E8BB78"
    PURPLE = "#CAB6F4"

LAYER_COLORS = ["#00E5FF", "#00E676", "#E040FB", "#FFD740", "#FF6E40", "#40C4FF"]
CLIMB_COLOR = "#FF9100"
ROPE_TOP_COLOR = "#FF2D95"      # 小地图预览里「绳子顶部」的画色（粉红，和巡航点/绳底都不同）
ROPE_TOP_MISSING_COLOR = "#FF3B30"   # 没设绳顶时的画色（红）

# ========== 现代风按钮 ==========
class ModernButton(tk.Canvas):
    def __init__(self, master, text="", command=None, bg_color=Theme.ACCENT,
                 fg_color=Theme.BG, font=("Microsoft YaHei UI", 10, "bold"),
                 radius=6, padx=16, pady=6, **kw):
        super().__init__(master, bg=kw.pop("parent_bg", Theme.BG),
                         highlightthickness=0, bd=0, **kw)
        self.command = command
        self.radius = radius
        self.fg = fg_color
        self.font = font
        self.base = bg_color
        self.hover = self._lighten(bg_color, 0.15)
        self.active = self._darken(bg_color, 0.2)
        self._pressing = False
        self._hovering = False
        self._enabled = True
        self.text = text
        # 用font metrics估算尺寸，避免update_idletasks在rebuild时触发全局刷新导致闪烁
        try:
            f = tkfont.Font(font=font)
            w = f.measure(text) + padx * 2
            h = f.metrics("linespace") + pady * 2
        except Exception:
            tmp = tk.Label(self, text=text, font=font)
            tmp.update_idletasks()
            w = tmp.winfo_reqwidth() + padx * 2
            h = tmp.winfo_reqheight() + pady * 2
            tmp.destroy()
        self.config(width=w, height=h)
        self.bind("<Configure>", self._draw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    @staticmethod
    def _lighten(c, pct):
        r, g, b = int(c[1:3],16), int(c[3:5],16), int(c[5:7],16)
        return f"#{int(r+(255-r)*pct):02x}{int(g+(255-g)*pct):02x}{int(b+(255-b)*pct):02x}"

    @staticmethod
    def _darken(c, pct):
        r, g, b = int(c[1:3],16), int(c[3:5],16), int(c[5:7],16)
        return f"#{int(r*(1-pct)):02x}{int(g*(1-pct)):02x}{int(b*(1-pct)):02x}"

    def _round_rect(self, x1, y1, x2, y2, r, **kw):
        pts = [x1+r,y1, x2-r,y1, x2,y1, x2,y1+r, x2,y2-r, x2,y2,
               x2-r,y2, x1+r,y2, x1,y2, x1,y2-r, x1,y1+r, x1,y1]
        return self.create_polygon(pts, smooth=True, **kw)

    def _draw(self, e=None):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 5 or h < 5: return
        if not self._enabled:
            color = Theme.INSET
        elif self._pressing:
            color = self.active
        elif self._hovering:
            color = self.hover
        else:
            color = self.base
        self._round_rect(1, 1, w-1, h-1, self.radius, fill=color, outline="")
        self.create_text(w/2, h/2, text=self.text,
                         fill=self.fg if self._enabled else Theme.TEXT2, font=self.font)

    def _on_enter(self, e):
        self._hovering = True
        if self._enabled: self._draw()
        self.config(cursor="hand2" if self._enabled else "")
    def _on_leave(self, e):
        self._hovering = False; self._pressing = False; self._draw()
        self.config(cursor="")
    def _on_press(self, e):
        if self._enabled:
            self._pressing = True; self._draw()
    def _on_release(self, e):
        was = self._pressing; self._pressing = False; self._draw()
        if was and self._enabled and self.command:
            self.command()

    def configure(self, **kw):
        need_redraw = False
        if "state" in kw:
            self._enabled = kw.pop("state") != "disabled"
            need_redraw = True
        if "text" in kw:
            self.text = kw.pop("text")
            need_redraw = True
        if need_redraw:
            self._draw()
        if kw:
            super().configure(**kw)
    config = configure

# ========== 截图 ==========
class Capture:
    # 与主脚本保持一致：识别区域偏移均按游戏客户区1366x768标定。
    # 换电脑(分辨率/Windows显示缩放DPI不同)时按实际客户区等比换算，并缩回参考尺寸，
    # 保证编辑器取到的点位坐标与主脚本巡航点处于同一套1366x768坐标系。
    REF_CLIENT_W = 1366
    REF_CLIENT_H = 768
    _sct = None
    _lock = threading.Lock()
    def __init__(self):
        if Capture._sct is None:
            Capture._sct = mss()
        self.sct = Capture._sct
    def region(self, d):
        with Capture._lock:
            try:
                return cv2.cvtColor(np.array(self.sct.grab(d)), cv2.COLOR_BGRA2BGR)
            except Exception:
                return None
    def client_size(self, hwnd):
        with Capture._lock:
            cx, cy = win32gui.ClientToScreen(hwnd, (0, 0))
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
        return cx, cy, cw, ch
    def client(self, hwnd, ox=0, oy=0, w=None, h=None, normalize=True):
        if not hwnd: return None
        try:
            cx, cy, cw, ch = self.client_size(hwnd)
            if cw and ch and cw >= 100 and ch >= 100:
                sx, sy = cw / Capture.REF_CLIENT_W, ch / Capture.REF_CLIENT_H
            else:
                sx, sy = 1.0, 1.0
            pl, pt = cx + ox * sx, cy + oy * sy
            pw, ph = (w * sx) if w else cw, (h * sy) if h else ch
            img = self.region({"left": int(round(pl)), "top": int(round(pt)),
                               "width": max(1, int(round(pw))),
                               "height": max(1, int(round(ph)))})
            if img is None:
                return None
            # 缩回参考尺寸，保证玩家坐标/鼠标取点/已画点位都在237x212参考系
            if normalize and w and h:
                tw, th = int(round(w)), int(round(h))
                if img.shape[1] != tw or img.shape[0] != th:
                    interp = cv2.INTER_AREA if img.shape[1] >= tw else cv2.INTER_LINEAR
                    img = cv2.resize(img, (tw, th), interpolation=interp)
            return img
        except Exception:
            return None

# ========== 黄点检测 ==========
class YellowDotSimple:
    """黄点检测：ROI搜索+全图搜索+静态重置+轨迹连贯性+锁定丢失，优先锁定动态黄点"""
    MINIMAP = {"left": 3, "top": 1, "width": 237, "height": 212}
    MATCH_THRESHOLD = 0.40
    SEARCH_RADIUS = 70
    STATIC_TIMEOUT = 3.0
    STATIC_DIST = 4.0
    LOCK_LOST_MAX = 8
    COHERENCY_THRESHOLD = 0.5

    def __init__(self, use_window_capture=True):
        self.cap = Capture() if use_window_capture else None
        self.hwnd = None
        self.tpl = None
        self.last_pos = None
        self.locked_pos = None
        self.lock_lost_count = 0
        self.static_start_pos = None
        self.static_timer_start = time.monotonic()
        self.candidates_history = deque(maxlen=8)

    def set_hwnd(self, h): self.hwnd = h
    def load(self, path):
        try:
            with open(path, "rb") as f:
                data = f.read()
            arr = np.frombuffer(data, np.uint8)
            tpl = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if tpl is None: return False
            self.tpl = tpl; return True
        except Exception: return False

    def _calc_coherency(self, pts):
        """3点轨迹连贯性：同向1分，垂直0.5分，反向0分"""
        p1, p2, p3 = pts[-3], pts[-2], pts[-1]
        dx1, dy1 = p2[0]-p1[0], p2[1]-p1[1]
        dx2, dy2 = p3[0]-p2[0], p3[1]-p2[1]
        d1 = math.hypot(dx1, dy1); d2 = math.hypot(dx2, dy2)
        if d1 < 2 and d2 < 2: return 1.0
        if d1 < 0.1 or d2 < 0.1: return 0.5
        dot = dx1*dx2 + dy1*dy2
        cos_a = max(-1.0, min(1.0, dot/(d1*d2)))
        return (cos_a + 1) / 2

    def _reset_lock(self):
        self.locked_pos = None
        self.lock_lost_count = 0
        self.candidates_history.clear()
        self.static_start_pos = None
        self.static_timer_start = time.monotonic()

    def detect(self, *, observed_only=False):
        # 解耦：只要已连接就始终抓小地图画面用于显示/鼠标取点；
        # 黄点模板缺失时只是不标玩家位置，绝不能因此黑屏不显示。
        if not self.hwnd or self.cap is None: return None
        frame = self.cap.client(self.hwnd, ox=0, oy=0, w=Capture.REF_CLIENT_W, h=Capture.REF_CLIENT_H)
        return self.detect_frame(frame, observed_only=observed_only)

    def detect_frame(self, frame, *, observed_only=False):
        if frame is None:
            return None
        x, y, width, height = minimap_rect(frame)
        return self.detect_minimap(frame[y:y + height, x:x + width], observed_only=observed_only,
                                   wide=width > DEFAULT_MINIMAP_RECT[2])

    def detect_minimap(self, img, *, observed_only=False, wide=False):
        if img is None or not img.size:
            return None
        if self.tpl is None:
            return (None, None, 0.0, img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = self.tpl.shape
        if gray.shape[0] < h or gray.shape[1] < w:
            return (None, None, 0.0, img)
        wide_scores = wide_minimap_dot_scores(img, gray, self.tpl) if wide else None
        now = time.monotonic()

        # 1. 模板匹配：ROI优先，失败全图
        pos = None; max_val = 0.0
        if self.last_pos is not None:
            cx0, cy0 = self.last_pos
            x1 = max(0, int(cx0 - self.SEARCH_RADIUS))
            y1 = max(0, int(cy0 - self.SEARCH_RADIUS))
            x2 = min(gray.shape[1], int(cx0 + self.SEARCH_RADIUS + w))
            y2 = min(gray.shape[0], int(cy0 + self.SEARCH_RADIUS + h))
            if x2-x1 >= w and y2-y1 >= h:
                if wide_scores is None:
                    res = cv2.matchTemplate(gray[y1:y2, x1:x2], self.tpl, cv2.TM_CCOEFF_NORMED)
                else:
                    res = wide_scores[y1:y2 - h + 1, x1:x2 - w + 1]
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv >= self.MATCH_THRESHOLD:
                    pos = (x1+ml[0]+w/2, y1+ml[1]+h/2); max_val = mv
        if pos is None:
            res = (wide_scores if wide_scores is not None
                   else cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED))
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv >= self.MATCH_THRESHOLD:
                pos = (ml[0]+w/2, ml[1]+h/2); max_val = mv

        # 2. 静态位置检测：3秒不动强制全图验证，防止锁到地图元素
        if pos is not None:
            if self.static_start_pos is None:
                self.static_start_pos = pos
                self.static_timer_start = now
            else:
                dist = math.hypot(pos[0]-self.static_start_pos[0], pos[1]-self.static_start_pos[1])
                if dist < self.STATIC_DIST:
                    if now - self.static_timer_start >= self.STATIC_TIMEOUT:
                        res_full = (wide_scores if wide_scores is not None
                                    else cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED))
                        _, fv, _, fl = cv2.minMaxLoc(res_full)
                        fp = (fl[0]+w/2, fl[1]+h/2)
                        if fv >= self.MATCH_THRESHOLD and math.hypot(fp[0]-pos[0], fp[1]-pos[1]) < 8:
                            self.static_timer_start = now
                        else:
                            self._reset_lock()
                            self.last_pos = None
                            return (None, None, max_val, img)
                else:
                    self.static_start_pos = pos
                    self.static_timer_start = now
            self.last_pos = pos

        # 3. 轨迹连贯性验证
        self.candidates_history.append(pos)
        recent = [p for p in self.candidates_history if p is not None]
        if len(recent) >= 3:
            coherency = self._calc_coherency(recent)
            if coherency > self.COHERENCY_THRESHOLD:
                self.locked_pos = recent[-1]
                self.lock_lost_count = 0

        # 4. 锁定丢失处理
        if self.locked_pos is not None and pos is None:
            self.lock_lost_count += 1
            if self.lock_lost_count >= self.LOCK_LOST_MAX:
                self._reset_lock()

        # 5. 返回
        if self.locked_pos is not None and not observed_only and (not wide or pos is not None):
            return (int(self.locked_pos[0]), int(self.locked_pos[1]), max_val, img)
        elif pos is not None:
            return (int(pos[0]), int(pos[1]), max_val, img)
        return (None, None, 0.0, img)

# ========== 地图数据 ==========
BUILTIN_MAPS = {'蚂蚁洞1（右下角）': {'layers': [{'waypoints': [[160, 153], [192, 154]], 'climb_points': [[181, 154]]},
                          {'waypoints': [[169, 140], [191, 140]], 'climb_points': []}],
               'layer_bounds': [147],
               'rope_tops': [[181, 140]],
               'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '野猪的领土': {'layers': [{'waypoints': [[89, 147], [115, 147]], 'climb_points': [[69, 143], [133, 143]]},
                      {'waypoints': [[103, 134]], 'climb_points': []}],
           'layer_bounds': [142],
           'rope_tops': [[69, 134], [133, 134]],
           'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '猴子森林2（闪现版）': {'layers': [{'waypoints': [], 'climb_points': [[62, 177]], 'cp_flash': False},
                           {'waypoints': [[78, 165]], 'climb_points': [], 'cp_flash': True},
                           {'waypoints': [[78, 158]], 'climb_points': [], 'cp_flash': True},
                           {'waypoints': [[78, 150]], 'climb_points': []}],
                'layer_bounds': [171, 161, 154],
                'rope_tops': [[62, 165]],
                'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '沼泽地2': {'layers': [{'waypoints': [], 'climb_points': [[39, 135]]},
                     {'waypoints': [], 'climb_points': [[50, 120]]},
                     {'waypoints': [[43, 97], [57, 97]], 'climb_points': [[66, 97]]},
                     {'waypoints': [[57, 79]], 'climb_points': []}],
          'layer_bounds': [127, 108, 88],
          'rope_tops': [[39, 120], [50, 97], [66, 79]],
          'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '鳄鱼潭2': {'layers': [{'waypoints': [], 'climb_points': [[163, 155]], 'wp_locked': True, 'cp_locked': True},
                     {'waypoints': [[174, 140], [156, 140]], 'climb_points': [], 'wp_locked': False}],
          'layer_bounds': [],
          'rope_tops': [[163, 140]],
          'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '地铁一号线2': {'layers': [{'waypoints': [[137, 128], [157, 128]], 'climb_points': [], 'cp_flash': True},
                       {'waypoints': [[137, 120], [157, 120]], 'climb_points': []}],
            'layer_bounds': [124],
            'rope_tops': [],
            'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '红螃蟹沙滩2（最下面）': {'layers': [{'waypoints': [[41, 167], [79, 167]],
                             'climb_points': [],
                             'wp_locked': True,
                             'cp_flash': False},
                            {'waypoints': [], 'climb_points': []}],
                 'layer_bounds': [162],
                 'rope_tops': [],
                 'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82}},
 '沼泽地1（站桩演示）': {'layers': [{'waypoints': [], 'climb_points': [[73, 139]]},
                           {'waypoints': [[87, 123]], 'climb_points': []}],
                'layer_bounds': [130],
                'rope_tops': [[73, 120]],
                'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82},
                'jump_points': [{'kind': 'right', 'x': 75, 'y': 120}]},
 '地铁一号线1': {'layers': [{'waypoints': [[150, 128]],
                        'climb_points': [[165, 128]],
                        'wp_locked': True,
                        'cp_locked': True},
                       {'waypoints': [[131, 120], [181, 120]],
                        'climb_points': [[143, 120], [173, 120]],
                        'wp_locked': True,
                        'cp_locked': True},
                       {'waypoints': [[154, 112]],
                        'climb_points': [[160, 112]],
                        'wp_locked': True,
                        'cp_locked': True},
                       {'waypoints': [[198, 97]], 'climb_points': [], 'wp_locked': True}],
            'layer_bounds': [],
            'kill_region': {'left': 1184, 'top': 528, 'width': 178, 'height': 82},
            'rope_tops': [[165, 120], [143, 112], [173, 112], [160, 97]],
            'jump_points': [{'kind': 'right', 'x': 179, 'y': 97}]}}

def _load_config():
    # 必须容忍 UTF-8 BOM：PowerShell 的 Set-Content -Encoding UTF8 在 PS5.1 下会写 BOM，
    # 用 encoding="utf-8" 读会直接失败，然后编辑器就会拿空的配置去覆盖，把地图清掉。
    # 2026-10-03 (user): 同目录没有配置文件就自己创建一个，有就照常使用。
    try:
        if not os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "w", encoding="utf-8") as _f:
                json.dump({}, _f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    if os.path.exists(CONFIG_PATH):
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                with open(CONFIG_PATH, "r", encoding=enc) as f:
                    return json.load(f)
            except Exception:
                continue
        # 文件存在却读不出来 -> 留一份原始备份，绝不静默用空配置覆盖
        try:
            import shutil as _sh
            _sh.copy2(CONFIG_PATH, CONFIG_PATH + ".broken")
            print("[WARN] config.json 解析失败，已备份为 config.json.broken")
        except Exception:
            pass
    return {}

def _save_config(cfg):
    # 原子写入：先写临时文件再 replace，避免主程序轮询时读到写一半的 JSON 而回退默认
    tmp_path = CONFIG_PATH + ".tmp"
    # 写前留一份上一版
    try:
        if os.path.exists(CONFIG_PATH) and _load_config():
            import shutil as _sh
            _sh.copy2(CONFIG_PATH, CONFIG_PATH + ".bak")
    except Exception:
        pass
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, CONFIG_PATH)

# 旧版本地图名 -> 现版本地图名（主脚本已改名，编辑器需对齐，否则内置修改会存到错误的键）
LEGACY_MAP_NAMES = {
    "蚂蚁洞1": "蚂蚁洞1（右下角）",
    "猴子森林2": "猴子森林2（闪现版）",
}
def _norm_map_keys(d):
    """把旧地图名迁移到新名；若新名已存在则保留新名，不覆盖"""
    out = {}
    for k, v in (d or {}).items():
        nk = LEGACY_MAP_NAMES.get(k, k)
        if nk not in out:
            out[nk] = v
    return out
# ★★★ 2026-10-17（用户要求）：地图数据**独立成一个文件**，固定放在 APP_DIR。
#   APP_DIR 来自 --config-dir（主程序拉起时传的就是 exe 目录）或 exe/脚本自身目录，
#   所以**不会**落到 Nuitka 的临时解压目录里（那目录退出就删，绝不能放地图）。
MAP_DATA_NAME = "地图数据.json"
MAP_DATA_PATH = os.path.join(APP_DIR, MAP_DATA_NAME)
MAP_DATA_DESC = "本文件由地图工坊维护，只放在程序同目录；只存地图，不要手工改结构。"


def read_map_data():
    """读同目录「地图数据.json」（容忍 BOM/编码差异）。读不出来返回 {}。"""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(MAP_DATA_PATH, "r", encoding=enc) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except Exception:
            continue
    return {}


def write_map_data(data):
    """**原子写**「地图数据.json」：tmp -> fsync -> 旧文件留 .bak -> replace。

    地图文件损坏等于整个巡航/爬绳失效，所以宁可多一次替换也不冒写半个文件的风险。
    """
    tmp = MAP_DATA_PATH + ".tmp"
    bak = MAP_DATA_PATH + ".bak"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    if os.path.exists(MAP_DATA_PATH):
        try:
            import shutil as _sh
            _sh.copy2(MAP_DATA_PATH, bak)
        except Exception:
            pass
    os.replace(tmp, MAP_DATA_PATH)
    return True


def ensure_map_data_file():
    """同目录没有「地图数据.json」就**创建**它：内置地图打底 + 把老 config.json 里的图并进来。

    只在文件不存在时创建；已存在一律不动（绝不覆盖用户改过的图）。
    老版本把图存在 config.json 的 custom_maps / builtin_overrides 里，这里一次性迁移，
    保证用户升级后"自己画的图"还在。
    """
    import copy as _copy
    try:
        if os.path.exists(MAP_DATA_PATH):
            return False
    except Exception:
        return False
    data = {"version": 1, "_说明": MAP_DATA_DESC,
            "maps": _copy.deepcopy(BUILTIN_MAPS)}
    try:
        _cfg = _load_config()
        for _src in ("custom_maps", "builtin_overrides"):
            for _n, _m in (_cfg.get(_src) or {}).items():
                if isinstance(_m, dict):
                    data["maps"][LEGACY_MAP_NAMES.get(_n, _n)] = _m
    except Exception:
        pass
    try:
        write_map_data(data)
        print("[INFO] 已创建 %s（%d 张图）" % (MAP_DATA_PATH, len(data["maps"])))
    except Exception as e:
        print("[WARN] 创建地图数据文件失败: %r" % (e,))
    return True


def load_maps():
    """加载独立地图文件。CW 目录中的地图名称与文件一致。"""
    import copy
    ensure_map_data_file()
    data = read_map_data()
    is_cw = data.get("catalog") == "cw"
    maps = {} if is_cw else copy.deepcopy(BUILTIN_MAPS)
    file_maps = data.get("maps")
    if isinstance(file_maps, dict):
        for name, mcfg in file_maps.items():
            if isinstance(mcfg, dict):
                maps[name if is_cw else LEGACY_MAP_NAMES.get(name, name)] = mcfg
    return maps

def _strip_ui_flags(mcfg):
    """剥离仅用于编辑器界面的锁定标记，便于和代码默认地图比较内容是否变化"""
    import copy
    c = copy.deepcopy(mcfg)
    for li in c.get("layers", []):
        li.pop("wp_locked", None)
        li.pop("cp_locked", None)
    return c

def save_maps(maps, replace=False):
    """把编辑器内存里的地图写回**同目录「地图数据.json」**（不再写 config.json）。

    ★ 2026-10-17（用户要求）：地图独立成文件。原来那两条防丢图语义**原样保留**：
      · replace=True  -> 磁盘**以本次内存为准**（恢复默认 / 删除地图 / 改名 这三条
                         "故意删除"的路径必须真的删掉，绝不能被回填复活）；
      · replace=False -> 磁盘上有、本实例内存里没有的一律保留（别处新加的图不被抹掉），
                         只额外补"整个缺 rope_tops 键"的情况（用户故意清空成空列表的不动）。
    """
    data = read_map_data()
    is_cw = data.get("catalog") == "cw"
    out = {}
    for raw_name, mcfg in maps.items():
        name = raw_name if is_cw else LEGACY_MAP_NAMES.get(raw_name, raw_name)
        # 旧名归一后若会和现有名字撞车，就保留原名 —— 别把用户自建的同名地图吞掉
        if name != raw_name and name in maps:
            name = raw_name
        if name not in out:
            out[name] = mcfg
    if not replace:
        try:
            for _n, _m in (data.get("maps") or {}).items():
                if _n not in out:
                    out[_n] = _m                      # 磁盘上有、本实例没见过 -> 保留
                elif isinstance(_m, dict) and "rope_tops" not in out[_n] and _m.get("rope_tops"):
                    out[_n]["rope_tops"] = _m["rope_tops"]   # 只补"整个缺键"的情况
        except Exception:
            pass
    data.setdefault("version", 1)
    data.setdefault("_说明", MAP_DATA_DESC)
    data["maps"] = out
    write_map_data(data)

# ========== 圆润色块 ==========
class RoundedFrame(tk.Canvas):
    def __init__(self, master, color, min_height=60, **kwargs):
        super().__init__(master, bg=Theme.BG, highlightthickness=0, bd=0, height=min_height, **kwargs)
        self.color = color
        self._min_height = min_height
        self._inner = tk.Frame(self, bg=Theme.SURFACE)
        self._inner.place(x=8, y=8)
        self._inner.bind("<Configure>", self._on_inner_config)
        self.bind("<Configure>", self._draw)
    def _on_inner_config(self, e):
        h = e.height + 16
        if h != self.winfo_height():
            self.config(height=max(h, self._min_height))
    def _draw(self, e=None):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10 or h < 10: return
        r = 10
        pts = [8+r,8, w-8-r,8, w-8,8, w-8,8+r, w-8,h-8-r, w-8,h-8,
               w-8-r,h-8, 8+r,h-8, 8,h-8, 8,h-8-r, 8,8+r, 8,8]
        self.create_polygon(pts, smooth=True, fill=self.color, outline="")
        pts2 = [10+r,10, w-10-r,10, w-10,10, w-10,10+r, w-10,h-10-r, w-10,h-10,
                w-10-r,h-10, 10+r,h-10, 10,h-10, 10,h-10-r, 10,10+r, 10,10]
        self.create_polygon(pts2, smooth=True, fill=Theme.SURFACE, outline="")
        self._inner.place(x=12, y=12, width=w-24)
    @property
    def inner(self):
        return self._inner

# ========== 新建地图弹窗 ==========
class NewMapDialog(tk.Toplevel):
    def __init__(self, parent, existing_names):
        super().__init__(parent)
        self.title("新建地图")
        self.configure(bg=Theme.BG)
        self.resizable(False, False)
        self.result = None
        self.existing = existing_names
        self.transient(parent)
        self.grab_set()

        frame = tk.Frame(self, bg=Theme.BG, padx=24, pady=20)
        frame.pack()

        tk.Label(frame, text="新建地图", bg=Theme.BG, fg=Theme.ACCENT,
                 font=("Microsoft YaHei", 14, "bold")).pack(pady=(0, 16))

        tk.Label(frame, text="地图名称:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(anchor="w")
        self.entry = tk.Entry(frame, width=24, bg=Theme.INSET, fg=Theme.TEXT,
                              insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 11),
                              relief="flat", highlightthickness=1,
                              highlightbackground=Theme.BORDER, highlightcolor=Theme.ACCENT)
        self.entry.pack(pady=(6, 16), ipady=4)
        self.entry.focus_set()

        btn_row = tk.Frame(frame, bg=Theme.BG)
        btn_row.pack()
        ModernButton(btn_row, text="确定", command=self._ok,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 10, "bold"), padx=24, pady=4).pack(side="left", padx=8)
        ModernButton(btn_row, text="取消", command=self._cancel,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 10), padx=24, pady=4).pack(side="left", padx=8)

        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")
        self.wait_window()

    def _ok(self):
        name = self.entry.get().strip()
        if not name:
            return
        if name in self.existing:
            tk.Label(self, text="名称已存在", bg=Theme.BG, fg=Theme.WARN,
                     font=("Microsoft YaHei", 8)).pack()
            return
        self.result = name
        self.destroy()

    def _cancel(self):
        self.destroy()


# ========== 确认弹窗 ==========
class ConfirmDialog(tk.Toplevel):
    def __init__(self, parent, title, message, confirm_text="确定", cancel_text="取消",
                 confirm_color=None):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=Theme.BG)
        self.resizable(False, False)
        self.result = False
        self.transient(parent)
        self.grab_set()

        if confirm_color is None:
            confirm_color = Theme.WARN

        frame = tk.Frame(self, bg=Theme.BG, padx=24, pady=20)
        frame.pack()

        tk.Label(frame, text=title, bg=Theme.BG, fg=Theme.ACCENT,
                 font=("Microsoft YaHei", 13, "bold")).pack(pady=(0, 12))
        tk.Label(frame, text=message, bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10), wraplength=300, justify="center").pack(pady=(0, 18))

        btn_row = tk.Frame(frame, bg=Theme.BG)
        btn_row.pack()
        ModernButton(btn_row, text=confirm_text, command=self._ok,
                     bg_color=confirm_color, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 10, "bold"), padx=24, pady=4).pack(side="left", padx=8)
        ModernButton(btn_row, text=cancel_text, command=self._cancel,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 10), padx=24, pady=4).pack(side="left", padx=8)

        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")
        self.wait_window()

    def _ok(self):
        self.result = True
        self.destroy()

    def _cancel(self):
        self.destroy()


# ========== 重命名弹窗 ==========
class RenameDialog(tk.Toplevel):
    def __init__(self, parent, old_name, existing_names):
        super().__init__(parent)
        self.title("重命名地图")
        self.configure(bg=Theme.BG)
        self.resizable(False, False)
        self.result = None
        self.existing = existing_names
        self.transient(parent)
        self.grab_set()

        frame = tk.Frame(self, bg=Theme.BG, padx=24, pady=20)
        frame.pack()

        tk.Label(frame, text="重命名地图", bg=Theme.BG, fg=Theme.ACCENT,
                 font=("Microsoft YaHei", 14, "bold")).pack(pady=(0, 16))

        tk.Label(frame, text=f"原名称: {old_name}", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(anchor="w")
        tk.Label(frame, text="新名称:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(anchor="w", pady=(8, 0))
        self.entry = tk.Entry(frame, width=24, bg=Theme.INSET, fg=Theme.TEXT,
                              insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 11),
                              relief="flat", highlightthickness=1,
                              highlightbackground=Theme.BORDER, highlightcolor=Theme.ACCENT)
        self.entry.pack(pady=(6, 6), ipady=4)
        self.entry.insert(0, old_name)
        self.entry.select_range(0, "end")
        self.entry.focus_set()
        self._warn_lbl = tk.Label(frame, text="", bg=Theme.BG, fg=Theme.WARN,
                                  font=("Microsoft YaHei", 8))
        self._warn_lbl.pack(pady=(0, 8))

        btn_row = tk.Frame(frame, bg=Theme.BG)
        btn_row.pack()
        ModernButton(btn_row, text="确定", command=self._ok,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 10, "bold"), padx=24, pady=4).pack(side="left", padx=8)
        ModernButton(btn_row, text="取消", command=self._cancel,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 10), padx=24, pady=4).pack(side="left", padx=8)

        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")
        self.wait_window()

    def _ok(self):
        name = self.entry.get().strip()
        if not name:
            self._warn_lbl.config(text="名称不能为空")
            return
        if name in self.existing:
            self._warn_lbl.config(text="名称已存在")
            return
        self.result = name
        self.destroy()

    def _cancel(self):
        self.destroy()

# ========== 主编辑器 ==========
class MapEditor:
    def __init__(self, root, *, frame_provider=None, map_lock_provider=None, on_save=None,
                 record_toolbar=None, patrol_running=None):
        self._embedded = map_lock_provider is not None
        self._frame_provider = frame_provider
        self._map_lock_provider = map_lock_provider
        self._on_save = on_save
        self._record_toolbar = record_toolbar
        self._patrol_running = patrol_running
        self._route_recorder = None
        self._route_undo = None
        self._embedded_map_key = None
        self._container = root
        self.root = root.winfo_toplevel() if self._embedded else root
        _cfg = _load_config()
        if not self._embedded:
            self._init_window(_cfg)

        self.hwnd = None
        self.dot = YellowDotSimple(use_window_capture=not self._embedded)
        self.cap = self.dot.cap
        if self._embedded and os.path.exists(TPL_PATH):
            self.dot.load(TPL_PATH)
        self.maps = load_maps()
        self._cw_catalog = read_map_data().get("catalog") == "cw"
        self._cw_saved_maps = json.loads(json.dumps(self.maps)) if self._cw_catalog or self._embedded else None
        self._map_lock = None
        self._map_title_candidate = None
        self._map_title_manual = False
        self._map_title_epoch = 0
        self._map_title_next = 0.0
        self._map_title_running = False
        self._map_title_unavailable = False
        self._map_title_results = SimpleQueue()
        self._map_title_reader = None
        self._map_reference_popup = None
        self.current_map = None
        self.map_data = None
        self._waypoint_pages = {}
        self._pick_mode = None
        self._mm_photo = None
        self._mm_display_rect = None
        self._running = True
        self._player_pos = None
        self._selected_target = None

        self._build_ui()
        if not self._embedded:
            self._refresh_map_list()
            if self._cw_catalog and self.maps:
                name = _cfg.get("map")
                self.map_var.set(name if name in self.maps else next(iter(self.maps)))
                self._on_map_select()
            if self._cw_catalog:
                self._set_map_title_message("连接游戏窗口后识别地图，也可手动选择地图。")
        self._tick()

    def _init_window(self, _cfg):
        root = self.root
        # ★★★ 2026-10-09（用户实测：单独打开编辑器"保存不了地图数据"，其实是它读到了
        #   另一份/空的 config.json）：把**配置目录**直接写进标题栏，一眼就能看出
        #   它读的是哪份配置，避免"保存了却不知道存哪去了"。
        # ★★★ 2026-10-09：用户实测"单独打开编辑器保存不了地图数据"，其实是它读到了
        #   另一份/空的 config.json。把**配置目录**显示在标题栏，一眼看清它读写哪份配置。
        #   注意：必须**延时**设置 —— 直接设会被后面的 title() 覆盖（实测被覆盖过）。
        try:
            def _set_cfg_title():
                try:
                    root.title("朦胧冒险岛视觉AI助手 - " + EDITOR_NAME + "   ·   配置目录：" + str(APP_DIR))
                except Exception:
                    pass
            root.after(1000, _set_cfg_title)
            _set_cfg_title()
        except Exception:
            pass
        self.root.title("朦胧冒险岛视觉AI助手 - " + EDITOR_NAME)
        self.root.configure(bg=Theme.BG)
        # 记住用户上次拉伸后的窗口尺寸（与主脚本共用 config.json）
        try:
            _ew = int(_cfg.get("editor_win_w", 1002))
            _eh = int(_cfg.get("editor_win_h", 865))
            _ew = max(860, _ew); _eh = max(680, _eh)
        except Exception:
            _ew, _eh = 1000, 800
        self.root.geometry(f"{_ew}x{_eh}")
        self.root.minsize(860, 680)

    def _build_source_toolbar(self):
        # ===== 顶部栏 =====
        top = tk.Frame(self.root, bg=Theme.BG)
        top.pack(fill="x", padx=10, pady=(10, 6))

        ModernButton(top, text="连接窗口", command=self._connect,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 12, "bold"), padx=20, pady=8).pack(side="left")
        # 连接窗口正下方：手动选择窗口（自动查找失败时兜底）
        top2 = tk.Frame(self.root, bg=Theme.BG)
        top2.pack(fill="x", padx=10, pady=(0, 4))
        ModernButton(top2, text="手动选择窗口", command=self._manual_select,
                     bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                     font=("Microsoft YaHei", 10, "bold"), padx=14, pady=4).pack(side="left")
        # 2026-10-03 (user): 操作提示搬到这里（原左下角提示块首次提示时自动隐藏）
        self.lbl_tip_title2 = tk.Label(top2, text="操作提示:", bg=Theme.BG, fg=Theme.ACCENT,
                                       font=("Microsoft YaHei", 10, "bold"))
        self.lbl_tip_title2.pack(side="left", padx=(22, 0))
        self.lbl_tip2 = tk.Label(top2, text="等待操作...", bg=Theme.BG, fg=Theme.TEXT2,
                                 font=("Microsoft YaHei", 10), anchor="w",
                                 justify="left", wraplength=700)
        self.lbl_tip2.pack(side="left", padx=(14, 0), pady=(2, 0))
        # 2026-10-03：界面建好后自动藏掉两块旧区域（不依赖任何用户操作）
        try:
            self.root.after(600, lambda: self._hide_old_blocks(0))
        except Exception:
            pass
        self.lbl_status = tk.Label(top, text="未连接", bg=Theme.BG, fg=Theme.WARN,
                                   font=("Microsoft YaHei", 10))
        self.lbl_status.pack(side="left", padx=10)

        tk.Label(top, text="地图:", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 10)).pack(side="left", padx=(20, 4))
        self.map_var = tk.StringVar()
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Editor.TCombobox", fieldbackground=Theme.INSET, foreground=Theme.TEXT,
                        background=Theme.SURFACE, bordercolor=Theme.BORDER, arrowcolor=Theme.TEXT2)
        self.cmb_map = ttk.Combobox(top, textvariable=self.map_var, state="readonly",
                                    width=16, font=("Microsoft YaHei", 10),
                                    style="Editor.TCombobox")
        self.cmb_map.pack(side="left")
        self.cmb_map.bind("<<ComboboxSelected>>", self._on_map_select)

        self.btn_new_map = ModernButton(top, text="新建", command=self._new_map,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 12, "bold"), padx=18, pady=8)
        self.btn_new_map.pack(side="left", padx=8)
        self.btn_delete_map = ModernButton(top, text="删除", command=self._delete_map,
                     bg_color=Theme.SURFACE, fg_color=Theme.WARN,
                     font=("Microsoft YaHei", 12, "bold"), padx=18, pady=8)
        self.btn_delete_map.pack(side="left")
        self.btn_rename_map = ModernButton(top, text="重命名", command=self._rename_map,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 11, "bold"), padx=14, pady=8)
        self.btn_rename_map.pack(side="left", padx=(8, 0))
        if self._cw_catalog:
            ModernButton(top2, text="查看参考小地图", command=self._preview_reference_minimap,
                         bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                         font=("Microsoft YaHei", 10, "bold"), padx=14, pady=4).pack(side="left", padx=(8, 0))
        else:
            ModernButton(top, text="恢复默认", command=self._restore_builtin,
                         bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                         font=("Microsoft YaHei", 11, "bold"), padx=14, pady=8).pack(side="left", padx=(8, 0))
        self.btn_save_map = ModernButton(top, text="保存", command=self._save,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 14, "bold"), padx=32, pady=10)
        self.btn_save_map.pack(side="right")
        if self._cw_catalog:
            title_bar = tk.Frame(self.root, bg=Theme.SURFACE)
            title_bar.pack(fill="x", padx=18, pady=(2, 4))
            self.lbl_map_title = tk.Label(title_bar, bg=Theme.SURFACE, fg=Theme.TEXT2, anchor="w",
                                          justify="left", wraplength=490, font=("Microsoft YaHei", 10))
            self.lbl_map_title.pack(side="left", fill="x", expand=True, padx=8, pady=4)
            for text, attr, command in (("重新识别", "btn_map_retry", self._retry_map_title),
                                        ("确认并锁定", "btn_map_confirm", self._confirm_map_title),
                                        ("解锁", "btn_map_unlock", self._unlock_map_title)):
                button = tk.Button(title_bar, text=text, command=command, bg=Theme.SURFACE, fg=Theme.TEXT,
                                   activebackground=Theme.ACCENT, activeforeground=Theme.BG,
                                   disabledforeground=Theme.TEXT2, padx=8, pady=2,
                                   highlightcolor=Theme.ACCENT, font=("Microsoft YaHei", 10))
                button.pack(side="left", padx=(0, 5), pady=4)
                setattr(self, attr, button)

    def _build_embedded_toolbar(self):
        top = tk.Frame(self._surface, bg=Theme.BG)
        top.pack(fill="x", padx=10, pady=(6, 2))
        record_toolbar = self._record_toolbar if self._record_toolbar is not None else top
        self._record_button = self._record_control(record_toolbar, "录制路线", self._toggle_route_recording)
        self._record_button.pack(side="left", padx=(3, 0))
        self._record_secondary = self._record_control(record_toolbar, "取消", self._undo_or_cancel_recording)
        self._record_message = tk.Label(record_toolbar, bg=Theme.BG, fg=Theme.GOOD, anchor="w",
                                       font=("Microsoft YaHei UI", 9))
        self._record_button.configure(state="disabled")
        self.btn_save_map = ModernButton(top, text="保存点位", command=self._save,
                                         bg_color=Theme.ACCENT, fg_color=Theme.BG,
                                         font=("Microsoft YaHei", 10, "bold"), padx=12, pady=5)
        self.btn_save_map.pack(side="right", padx=(5, 0))
        self.btn_save_map.configure(state="disabled")
        ModernButton(top, text="参考小地图", command=self._preview_reference_minimap,
                     bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                     padx=10, pady=5).pack(side="right")
        self.lbl_tip_title2 = None
        self.lbl_tip2 = tk.Label(top, bg=Theme.BG, fg=Theme.TEXT2, anchor="w",
                                 justify="left", wraplength=270, height=2, font=("Microsoft YaHei UI", 9))
        self.lbl_tip2.pack(side="left", fill="x", expand=True)

    @staticmethod
    def _record_control(parent, label, command):
        button = tk.Button(parent, text=label, command=command, takefocus=True, relief="flat", borderwidth=0,
                           bg=Theme.SURFACE, fg=Theme.TEXT, activebackground=Theme.ACCENT_BG,
                           activeforeground=Theme.TEXT, disabledforeground=Theme.TEXT2,
                           highlightbackground=Theme.BG, highlightcolor=Theme.ACCENT, highlightthickness=1,
                           padx=9, pady=4, font=("Microsoft YaHei UI", 9))
        button.bind("<Return>", lambda event: button.invoke())
        return button

    @property
    def recording_route(self):
        return self._route_recorder is not None

    def _sync_record_buttons(self):
        allowed = self._route_edit_allowed()
        recording = self.recording_route
        self._record_button.configure(text="结束录制" if recording else "录制路线",
                                      fg=Theme.WARN if recording else Theme.TEXT,
                                      state="normal" if allowed else "disabled")
        if allowed and (recording or self._route_undo is not None):
            self._record_secondary.configure(text="取消" if recording else "撤销草稿")
            self._record_secondary.pack(side="left", padx=(4, 0), after=self._record_button)
        else:
            self._record_secondary.pack_forget()
        self.btn_save_map.configure(state="normal" if allowed and not recording else "disabled")

    def _set_record_message(self, text, color=Theme.TEXT2):
        if text:
            self._record_message.configure(text=text, fg=color)
            self._record_message.pack(side="left", padx=(7, 0))
        else:
            self._record_message.pack_forget()

    def _toggle_route_recording(self):
        if not self._route_edit_allowed():
            return
        if self.recording_route:
            self._finish_route_recording()
            return
        if self._patrol_running is not None and self._patrol_running():
            self._show_tip("请先停止巡航，再手动走一遍路线。", Theme.WARN)
            self._set_record_message("请先停止巡航", Theme.WARN)
            return
        self._abort_pick_mode()
        self._route_recorder = RouteRecorder()
        self._sync_record_buttons()
        self._set_record_message("等待小地图坐标", Theme.ACCENT)
        self._show_tip("手动走过每层的两端。需要跨层时，沿绳子或梯子上去一遍。", Theme.ACCENT)

    def _finish_route_recording(self):
        recorder, self._route_recorder = self._route_recorder, None
        try:
            route = recorder.build()
        except ValueError as error:
            self._sync_record_buttons()
            self._set_record_message("录制未生成草稿", Theme.WARN)
            self._show_tip(str(error), Theme.WARN)
            self._refresh_mm_overlay()
            return
        self._route_undo = json.loads(json.dumps(self.map_data))
        self.map_data.update(route)
        self.map_data["recorded_route"] = True
        self._rebuild_layers()
        self._layer_choices["wp"].current(0)
        self._render_route_layer("wp")
        self._route_tabs.select(self._route_pages["wp"])
        self._sync_record_buttons()
        layers = len(route["layers"])
        points = sum(len(layer["waypoints"]) for layer in route["layers"])
        self._set_record_message(f"草稿 · {layers} 层 · {points} 点", Theme.GOOD)
        self._show_tip("已生成可编辑草稿，核对后点保存点位。", Theme.GOOD)
        self._refresh_mm_overlay()

    def _undo_or_cancel_recording(self):
        if self.recording_route:
            self._route_recorder = None
            self._show_tip("已取消录制。", Theme.TEXT2)
        elif self._route_undo is not None and self._route_edit_allowed():
            self.map_data, self._route_undo = self._route_undo, None
            self._rebuild_layers()
            self._show_tip("已恢复录制前的点位。", Theme.GOOD)
        self._sync_record_buttons()
        self._set_record_message("")
        self._refresh_mm_overlay()

    def _sample_recording(self, result):
        recorder = self._route_recorder
        if recorder is None:
            return
        now = time.monotonic()
        available = bool(result and result[0] is not None and result[2] >= .80)
        recorder.observe(now, result[:2] if available else None)
        if not available:
            message, color = "等待小地图坐标", Theme.WARN
        else:
            elapsed = int(now - recorder.samples[0][0]) if recorder.samples else 0
            message, color = f"录制中 {elapsed // 60:02d}:{elapsed % 60:02d}", Theme.ACCENT
        if self._record_message.cget("text") != message:
            self._set_record_message(message, color)

    def _build_embedded_ui(self):
        self._embedded_placeholder = tk.Label(
            self._container, text="请先在主窗口确认并锁定地图。",
            bg=Theme.BG, fg=Theme.TEXT2, anchor="w", font=("Microsoft YaHei UI", 10),
        )
        self._embedded_placeholder.pack(fill="x", padx=10, pady=8)
        self._surface = tk.Frame(self._container, bg=Theme.BG)
        self._build_embedded_toolbar()
        body = tk.Frame(self._surface, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self._map_editor_body = body

        minimap = tk.Frame(body, bg=Theme.BG)
        minimap.pack(side="left", anchor="n", padx=(0, 8))
        self.MM_DISPLAY_W, self.MM_DISPLAY_H = 150, 136
        self.mm_canvas = tk.Canvas(minimap, width=self.MM_DISPLAY_W, height=self.MM_DISPLAY_H,
                                   bg=Theme.INSET, highlightbackground=Theme.BORDER, highlightthickness=1)
        self.mm_canvas.pack()
        self.lbl_player_pos = tk.Label(minimap, text="玩家坐标: --", bg=Theme.BG, fg=Theme.TEXT2,
                                       font=("Consolas", 9))
        self.lbl_player_pos.pack(pady=(4, 0))

        style = ttk.Style(self._container)
        style.configure("Editor.TNotebook", background=Theme.BG, borderwidth=0)
        style.configure("Editor.TNotebook.Tab", padding=(9, 4), background=Theme.PANEL,
                        foreground=Theme.TEXT2)
        style.map("Editor.TNotebook.Tab", background=[("selected", Theme.ACCENT_BG)],
                  foreground=[("selected", Theme.ACCENT)])
        tabs = ttk.Notebook(body, style="Editor.TNotebook", takefocus=True)
        tabs.pack(side="left", fill="both", expand=True)
        self._route_cards = {}
        self._layer_choices = {}
        pages = {}
        for kind, label in (("wp", "巡航点"), ("cp", "爬绳点"), ("jp", "跳跃点")):
            page = tk.Frame(tabs, bg=Theme.BG)
            tabs.add(page, text=label)
            pages[kind] = page
        self._route_tabs = tabs
        self._route_pages = pages
        self.btn_set_wp2 = self._route_action(pages["wp"], "记录当前位置", self._record_wp_point)
        self.btn_rope_top2 = self._route_action(pages["cp"], "记录绳顶", self._record_rope_top_y)
        self.btn_rope_bot2 = self._route_action(pages["cp"], "记录绳底", self._record_cp_point)
        self._jump_buttons = []
        for kind, label in (("left", "左跳"), ("still", "原地跳"), ("right", "右跳")):
            button = self._route_action(pages["jp"], label, lambda kind=kind: self._record_jump_point(kind))
            self._jump_buttons.append(button)

        for kind in ("wp", "cp"):
            bar = tk.Frame(pages[kind], bg=Theme.BG)
            bar.pack(fill="x", padx=5, pady=(3, 3))
            choice = ttk.Combobox(bar, state="readonly", width=9, font=("Microsoft YaHei UI", 9))
            choice.pack(side="left")
            choice.bind("<<ComboboxSelected>>", lambda event, kind=kind: self._render_route_layer(kind))
            self._layer_choices[kind] = choice
            if kind == "wp":
                self._add_layer_button = ModernButton(
                    bar, text="添加楼层", command=self._add_layer, bg_color=Theme.SURFACE,
                    fg_color=Theme.ACCENT, font=("Microsoft YaHei UI", 9), padx=9, pady=3)
                self._add_layer_button.pack(side="right")
            self._route_cards[kind] = tk.Frame(pages[kind], bg=Theme.BG)
            self._route_cards[kind].pack(fill="x", padx=5)

        jump_nav = tk.Frame(pages["jp"], bg=Theme.BG)
        jump_nav.pack(fill="x", padx=5, pady=3)
        self._jump_choice = ttk.Combobox(jump_nav, values=("左", "原地", "右"), state="readonly",
                                        width=6, font=("Microsoft YaHei UI", 9))
        self._jump_choice.current(0)
        self._jump_choice.pack(side="left")
        self._jump_choice.bind("<<ComboboxSelected>>", lambda event: self._turn_jump_page(reset=True))
        self._jump_page = 0
        self._jump_prev = self._route_nav_button(jump_nav, "上一页", lambda: self._turn_jump_page(-1))
        self._jump_counter = tk.Label(jump_nav, bg=Theme.BG, fg=Theme.TEXT2, font=("Consolas", 9))
        self._jump_counter.pack(side="left", padx=3)
        self._jump_next = self._route_nav_button(jump_nav, "下一页", lambda: self._turn_jump_page(1))
        self._jump_points_host = tk.Frame(pages["jp"], bg=Theme.BG)
        self._jump_points_host.pack(fill="x", padx=5)

        self.btn_rec_point = self.btn_rec_wp = self.btn_rec_cp = self.btn_pick_big = None
        self.lbl_pick = self.lbl_pick_hint = self.lbl_tip2
        self.lbl_tip = self.lbl_tip_title = self._tip_after_id = None
        self._pick_active = False
        self._last_mm_img = None
        self._set_player_buttons_enabled(False)

    def _route_action(self, page, text, command):
        bar = getattr(page, "action_bar", None)
        if bar is None:
            bar = page.action_bar = tk.Frame(page, bg=Theme.BG)
            bar.pack(fill="x", padx=5, pady=(4, 0))
        button = ModernButton(bar, text=text, command=command, bg_color=Theme.SURFACE,
                              fg_color=Theme.TEXT, font=("Microsoft YaHei UI", 9), padx=6, pady=3)
        button.pack(side="left", padx=(0, 4))
        return button

    @staticmethod
    def _route_nav_button(parent, text, command):
        button = ModernButton(parent, text=text, command=command, bg_color=Theme.SURFACE,
                              fg_color=Theme.TEXT2, font=("Microsoft YaHei UI", 9), padx=5, pady=3)
        button.pack(side="left", padx=(4, 0))
        return button

    def _build_ui(self):
        if self._embedded:
            self._build_embedded_ui()
            return
        self._surface = self.root
        self._build_source_toolbar()

        body = tk.Frame(self._surface, bg=Theme.BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        # 左侧
        left = tk.Frame(body, bg=Theme.BG, width=460)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        tk.Label(left, text=" ",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(pady=(0, 6))

        mm_frame = tk.Frame(left, bg=Theme.BORDER, bd=2, relief="flat")
        mm_frame.pack()
        self.MM_DISPLAY_W, self.MM_DISPLAY_H = 430, 385
        self.mm_canvas = tk.Canvas(mm_frame, width=self.MM_DISPLAY_W, height=self.MM_DISPLAY_H,
                                   bg=Theme.INSET, highlightthickness=0, cursor="crosshair")
        self.mm_canvas.pack()
        self.mm_canvas.bind("<Button-1>", self._on_mm_click)
        self.mm_canvas.bind("<Button-3>", self._on_mm_right_click)

        self.lbl_pick = tk.Label(left, text="", bg=Theme.BG, fg=Theme.ORANGE,
                                 font=("Microsoft YaHei", 10), wraplength=440)
        self.lbl_pick.pack(pady=6)

        # 鼠标取点按钮（小地图窗口外右下角）
        # 2026-10-03 (用户要求)：玩家坐标放在这里 —— 小地图正下方、三个按钮正上方（红框位置）
        pf2 = tk.Frame(left, bg=Theme.BG)
        pf2.pack(fill="x", pady=(6, 0), padx=10)
        self.lbl_player_pos = tk.Label(pf2, text="玩家坐标: --", bg=Theme.BG, fg=Theme.TEXT,
                                       font=("Consolas", 12, "bold"))
        self.lbl_player_pos.pack(side="left")

        # 2026-10-08：高度 132 -> 250 —— 原来固定高度会把第4行（跳跃点按钮 + 跳跃点列表）裁掉，
        # 用户看到"有东西挡住按钮底部"就是这个。
        pick_ctrl = tk.Frame(left, bg=Theme.BG, height=250)
        pick_ctrl.pack(fill="x", pady=(6, 0), padx=10)
        pick_ctrl.pack_propagate(False)
        # 2026-10-03 (user request): remove the mouse-pick button entirely and put the
        # three stacked buttons here exactly as the user drew:
        #        绳子顶部   -> records ONLY the y; x is taken from the rope bottom
        #        设置点位   -> same as the old 玩家取点 / 记录点位
        #        绳子底部   -> recorded from the yellow dot, same as before
        self.btn_pick_big = None
        _bf2 = ("Microsoft YaHei UI", 10, "bold")
        self.btn_rope_top2 = ModernButton(pick_ctrl, text="绳子顶部",
                                          command=self._record_rope_top_y,
                                          bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                                          font=_bf2, padx=14, pady=5)
        self.btn_rope_top2.pack(fill="x", pady=(0, 3))
        self.btn_set_wp2 = ModernButton(pick_ctrl, text="设置点位",
                                        command=self._record_wp_point,
                                        bg_color=Theme.ACCENT, fg_color=Theme.BG,
                                        font=_bf2, padx=14, pady=5)
        self.btn_set_wp2.pack(fill="x", pady=(0, 3))
        self.btn_rope_bot2 = ModernButton(pick_ctrl, text="绳子底部",
                                          command=self._record_cp_point,
                                          bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                                          font=_bf2, padx=14, pady=5)
        self.btn_rope_bot2.pack(fill="x", pady=(0, 3))
        # ★ 2026-10-08（用户要求）：绳子底部下面加三个跳跃点按钮（左/原地/右）。
        #   高度和上面三个一致：同字体、同 pady。原地跳跃点换成橙色（用户要求换色）。
        # ★ 2026-10-08（用户要求：位置固定、和上面按钮中心对齐）：
        #   按钮和下面的列表放进**同一个 grid**，三列等宽（weight+uniform）——
        #   这样每列宽度固定，跳跃点数量 2 个还是 3 个，列的位置都不会变。
        _jpf = tk.Frame(pick_ctrl, bg=Theme.BG)
        _jpf.pack(fill="x", pady=(0, 2))
        for _i in range(3):
            _jpf.columnconfigure(_i, weight=1, uniform="jpcol")
        self._jump_buttons = []
        for _i, (_txt, _kind, _fg) in enumerate((("左跳跃点", "left", Theme.TEXT),
                                                 ("原地跳跃点", "still", Theme.ORANGE),
                                                 ("右跳跃点", "right", Theme.TEXT))):
            button = ModernButton(_jpf, text=_txt,
                         command=(lambda k=_kind: self._record_jump_point(k)),
                         bg_color=Theme.SURFACE, fg_color=_fg,
                         font=("Microsoft YaHei", 10, "bold"), padx=6, pady=5
                         )
            button.grid(row=0, column=_i, sticky="ew", padx=(0, 2))
            self._jump_buttons.append(button)
        # 跳跃点列表：同样三列（同一套等宽设置 -> 与按钮列严格对齐）
        self._jp_list_frame = tk.Frame(_jpf, bg=Theme.BG)
        self._jp_list_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        for _i in range(3):
            self._jp_list_frame.columnconfigure(_i, weight=1, uniform="jpcol")
        self._jp_cols = {}
        for _i, _kind in enumerate(("left", "still", "right")):
            # ★ 固定宽度（和按钮列同一套等宽 grid，且自己不再随内容伸缩）——
            #   空列也不会塌缩，所以 2 个点/3 个点时列的位置完全一样（用户要求）。
            _c = tk.Frame(self._jp_list_frame, bg=Theme.BG, width=140, height=26)
            _c.grid(row=0, column=_i, sticky="nw", padx=(0, 2))
            _c.grid_propagate(False)
            _c.pack_propagate(True)
            self._jp_cols[_kind] = _c
        self.lbl_pick_hint = tk.Label(pick_ctrl, text="", bg=Theme.BG, fg=Theme.ORANGE,
                                      font=("Microsoft YaHei", 10, "bold"))
        self.lbl_pick_hint.pack(side="bottom", padx=(0, 10))
        self._pick_active = False
        self._last_mm_img = None

        # 2026-10-03 (用户要求)：整块旧「玩家取点」窗口已删除，腾出空间。
        #   玩家坐标显示搬到顶部（与操作提示同一行）；属性名保留为 None，避免别处引用报错。
        # （玩家坐标已按要求搬到左下角红框位置，见下方 pf2）
        self.btn_rec_point = None
        self.btn_rec_wp = None
        self.btn_rec_cp = None
        self._set_player_buttons_enabled(False)

        # 右侧
        self.right_panel = tk.Frame(body, bg=Theme.BG)
        self.right_panel.pack(side="left", fill="both", expand=True, padx=(12, 0))

        # 2026-10-03 (用户要求)：左下角旧「操作提示」块整块删除，提示统一显示在顶部。
        self.lbl_tip = None
        self.lbl_tip_title = None
        self._tip_after_id = None
        # 方框下方独立提示
        tk.Label(left, text="",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9),
                 wraplength=440, justify="left", anchor="w").pack(fill="x", pady=(6, 0))

    def _set_player_buttons_enabled(self, enabled):
        state = "normal" if enabled and self._route_edit_allowed() else "disabled"
        for button in (self.btn_rec_point, self.btn_pick_big, self.btn_rope_top2, self.btn_set_wp2,
                       self.btn_rope_bot2, *self._jump_buttons):
            if button is not None:
                button.configure(state=state)

    def _hide_old_blocks(self, _try=0):
        """把左下角两块旧区域藏掉：旧「操作提示」块 + 旧「玩家取点」块。

        2026-10-03：提示已搬到顶部红框处；玩家取点已由三个新按钮接管。
        用定时器在界面建好之后执行（启动时不依赖任何用户操作），失败会重试几次。
        """
        try:
            # 先把重复的那颗「设置点位」（旧玩家取点块里的）直接点掉 —— 最安全、立即见效
            try:
                _rb = getattr(self, "btn_rec_point", None)
                if _rb is not None and _rb.winfo_ismapped():
                    _rb.pack_forget()
            except Exception:
                pass
            _all = True
            for _lbl in (getattr(self, "lbl_tip", None), None):
                if _lbl is None:
                    _all = False
                    continue
                try:
                    if _lbl.winfo_ismapped() == 0:
                        continue
                except Exception:
                    continue
                _w = _lbl
                _done = False
                for _ in range(5):
                    try:
                        _w = _w.master
                    except Exception:
                        break
                    if _w is None:
                        break
                    try:
                        if _w.winfo_class() == "Canvas":
                            _w.pack_forget()
                            _done = True
                            break
                    except Exception:
                        break
                if not _done:
                    _all = False
            if not _all and _try < 8:
                try:
                    self.root.after(250, lambda: self._hide_old_blocks(_try + 1))
                except Exception:
                    pass
        except Exception:
            pass

    def _show_tip(self, msg, color=None, duration=0):
        """在左下角提示方框显示消息（同时写到顶部红框处），永久停留直到被下一个提示覆盖"""
        try:
            if getattr(self, "lbl_tip2", None) is not None:
                self.lbl_tip2.config(text=str(msg), fg=(color or Theme.TEXT2))
        except Exception:
            pass
        if color is None:
            color = Theme.GOOD
        if getattr(self, "lbl_tip", None) is not None:
            self.lbl_tip.config(text=msg, fg=color)
        if self._tip_after_id:
            self.root.after_cancel(self._tip_after_id)
            self._tip_after_id = None

    # ========== 窗口连接 ==========
    def _find_kw(self, kw):
        def cb(hwnd, extra):
            try:
                if not win32gui.IsWindowVisible(hwnd): return True
                t = win32gui.GetWindowText(hwnd)
                if not t: return True
                if "脚本" in t and not t.startswith("游戏画面"):
                    return True
                for ex in ["调试", "python", "cmd", "powershell", "编辑器", "地图工坊"]:
                    if ex.lower() in t.lower(): return True
                if kw.lower() in t.lower():
                    l, top, r, b = win32gui.GetWindowRect(hwnd)
                    if r-l > 400 and b-top > 300: extra.append((hwnd, t))
            except Exception: pass
            return True
        res = []
        win32gui.EnumWindows(cb, res)
        return res[0] if res else (None, None)

    def _list_candidate_windows(self):
        """枚举所有可见、有一定尺寸的顶层窗口，供手动选择（排除自身/系统小窗）。"""
        res = []
        block = ["调试", "python", "cmd", "powershell", "编辑器", "地图工坊", "选择窗口",
                 "Windows Input", "MSCTFIME", "Default IME"]
        def cb(hwnd, extra):
            try:
                if not win32gui.IsWindowVisible(hwnd): return True
                t = win32gui.GetWindowText(hwnd)
                if not t: return True
                if "脚本" in t and not t.startswith("游戏画面"):
                    return True
                if any(b.lower() in t.lower() for b in block): return True
                l, top, r, b = win32gui.GetWindowRect(hwnd)
                if (r-l) > 320 and (b-top) > 240:
                    res.append((hwnd, t))
            except Exception:
                pass
            return True
        win32gui.EnumWindows(cb, res)
        return res

    def _attach_window(self, h, t):
        """连接到指定窗口：设置hwnd、尝试加载黄点模板、刷新状态与缩放提示。"""
        self.hwnd = h
        self.dot.set_hwnd(h)
        self.dot._reset_lock()
        self._player_pos = None
        self._last_mm_img = None
        if self._cw_catalog:
            self._map_lock = None
            self._retry_map_title()
            self._abort_pick_mode()
            self._rebuild_layers()
        if os.path.exists(TPL_PATH):
            ok = self.dot.load(TPL_PATH)
            if not ok:
                self._show_tip("黄点模板读取失败，小地图可显示但无法标玩家位置", Theme.WARN, 0)
        else:
            self._show_tip(f"未找到黄点模板 {TPL_PATH}，小地图可显示但无法标玩家", Theme.WARN, 0)
        self.lbl_status.config(text=f"已连接: {t[:20]}", fg=Theme.GOOD)
        # 打印客户区与相对1366x768的缩放比，便于在不同分辨率/DPI电脑核对
        try:
            _, _, cw, ch = self.dot.cap.client_size(h)
            sx, sy = cw / Capture.REF_CLIENT_W, ch / Capture.REF_CLIENT_H
            self._show_tip(f"已连接「{t[:16]}」客户区{cw}x{ch}，缩放x={sx:.3f} y={sy:.3f}"
                           + ("（非1.0已自动适配）" if abs(sx-1)>0.01 or abs(sy-1)>0.01 else ""),
                           Theme.GOOD, 0)
        except Exception:
            pass

    def _connect(self):
        for title in ("MapleStory Classic World", "新風之谷：經典版", "游戏画面", "冒险岛怀旧服", "Maple"):
            hwnd, text = self._find_kw(title)
            if hwnd:
                self._attach_window(hwnd, text)
                return
        self._show_tip("自动查找未命中，请点下方「手动选择窗口」", Theme.WARN, 0)

    def _manual_select(self):
        wins = self._list_candidate_windows()
        if not wins:
            self._show_tip("没有可选择的窗口，请先把游戏打开", Theme.WARN, 0)
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("手动选择游戏窗口")
        dlg.configure(bg=Theme.BG)
        dlg.transient(self.root); dlg.grab_set()
        dlg.geometry("420x360")
        dlg.resizable(True, True)
        tk.Label(dlg, text="在列表里点选游戏窗口，再点「连接选中窗口」",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 10)).pack(pady=(10, 6), padx=10, anchor="w")
        lf = tk.Frame(dlg, bg=Theme.BG); lf.pack(fill="both", expand=True, padx=10)
        lb = tk.Listbox(lf, bg=Theme.INSET, fg=Theme.TEXT, selectbackground=Theme.ACCENT_BG,
                        selectforeground=Theme.TEXT, font=("Microsoft YaHei UI", 10),
                        activestyle="none", borderwidth=0, highlightthickness=1,
                        highlightbackground=Theme.BORDER, highlightcolor=Theme.ACCENT)
        sb = tk.Scrollbar(lf, command=lb.yview); lb.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); lb.pack(side="left", fill="both", expand=True)
        for i, (h, t) in enumerate(wins):
            lb.insert("end", f"[{h}] {t}")
        if wins: lb.selection_set(0)

        def do_pick():
            sel = lb.curselection()
            if not sel:
                self._show_tip("请先选中一个窗口", Theme.WARN, 0); return
            h, t = wins[sel[0]]
            dlg.destroy()
            self._attach_window(h, t)

        bf = tk.Frame(dlg, bg=Theme.BG); bf.pack(fill="x", padx=10, pady=10)
        ModernButton(bf, text="连接选中窗口", command=do_pick,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG,
                     font=("Microsoft YaHei", 11, "bold"), padx=16, pady=6).pack(side="left")
        ModernButton(bf, text="取消", command=dlg.destroy,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                     font=("Microsoft YaHei", 11, "bold"), padx=16, pady=6).pack(side="left", padx=8)

    def _route_edit_allowed(self):
        if self._embedded:
            return bool(self.map_data and self.current_map == self._provided_map_key())
        if not self._cw_catalog:
            return True
        identity = str((self.map_data or {}).get("cw_map_id") or "")
        return self._map_lock == (self.current_map, identity, self.hwnd) and bool(self.map_data)

    def _require_map_lock(self):
        if self._route_edit_allowed():
            return True
        self._show_tip("请先确认并锁定地图，再修改或保存点位。", Theme.WARN, 3000)
        return False

    def _provided_map_key(self):
        try:
            name = self._map_lock_provider()
            return name if isinstance(name, str) and name else None
        except Exception:
            return None

    def show_prepared_route(self, name, map_data):
        if self.recording_route:
            return
        if self.current_map == name:
            self._commit_current_map()
        existing = self.maps.get(name) or {}
        if any(layer.get("waypoints") or layer.get("climb_points") for layer in existing.get("layers", ())):
            return
        if self._cw_saved_maps is not None:
            if existing != self._cw_saved_maps.get(name):
                return
            self._cw_saved_maps[name] = json.loads(json.dumps(map_data))
        if self.current_map == name or self._embedded_map_key == name:
            self._select_map(name, prepared=map_data)
        else:
            self.maps[name] = json.loads(json.dumps(map_data))

    def _sync_embedded_selection(self):
        name = self._provided_map_key()
        if name == self._embedded_map_key:
            return
        recording = self.recording_route
        self._route_recorder = None
        self._route_undo = None
        self._set_record_message("地图状态已变化，录制已取消" if recording else "", Theme.WARN)
        self._embedded_map_key = name
        self._player_pos = None
        self._last_mm_img = None
        self.dot._reset_lock()
        if name and name not in self.maps:
            disk_maps = read_map_data().get("maps") or {}
            entry = disk_maps.get(name)
            if isinstance(entry, dict):
                self.maps[name] = entry
                if self._cw_saved_maps is not None:
                    self._cw_saved_maps[name] = json.loads(json.dumps(entry))
        if name in self.maps and self.maps[name]:
            self._select_map(name)
            self._embedded_placeholder.pack_forget()
            self._surface.pack(fill="both", expand=True)
        else:
            self._abort_pick_mode()
            self._surface.pack_forget()
            self._embedded_placeholder.pack(fill="x", padx=10, pady=8)
        self._sync_record_buttons()
        self._set_player_buttons_enabled(bool(self.map_data))

    def _detect_embedded_minimap(self, *, observed_only=False):
        if self._frame_provider is None:
            return None
        frame = self._frame_provider()
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            return None
        size = (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H)
        if frame.shape[1::-1] != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        return self.dot.detect_frame(frame, observed_only=observed_only)

    def _set_map_title_message(self, text, color=Theme.TEXT2):
        self.lbl_map_title.configure(text=text, fg=color)
        locked = bool(self._map_lock)
        has_candidate = self._map_title_candidate in self.maps
        self.btn_map_confirm.configure(state="normal" if not locked and has_candidate else "disabled")
        self.btn_map_unlock.configure(state="normal" if locked else "disabled")
        self.btn_map_retry.configure(state="normal" if self.hwnd and not locked else "disabled")
        self.cmb_map.configure(state="disabled" if locked else "readonly")
        for button in (self.btn_new_map, self.btn_delete_map, self.btn_rename_map):
            button.configure(state="disabled" if locked else "normal")
        self.btn_save_map.configure(state="normal" if self._route_edit_allowed() else "disabled")
        self._set_player_buttons_enabled(bool(self.map_data))

    def _retry_map_title(self):
        if self._map_lock:
            return
        self._map_title_epoch += 1
        self._map_title_manual = False
        self._map_title_candidate = None
        self._map_title_unavailable = False
        self._map_title_next = 0.0
        if self.hwnd:
            self._set_map_title_message("等待识别游戏左上角地图名，也可手动选择。")
        else:
            self._set_map_title_message("连接游戏窗口后识别地图，也可手动选择地图。")

    def _confirm_map_title(self):
        name = self._map_title_candidate
        if self._map_lock or name not in self.maps:
            return
        if not self._map_title_manual and not self._game_header_visible():
            self._map_title_candidate = None
            self._set_map_title_message("请露出游戏左上角，或手动选择地图。", Theme.WARN)
            return
        self._map_title_epoch += 1
        self._map_lock = (name, str(self.maps[name].get("cw_map_id") or ""), self.hwnd)
        self.map_var.set(name)
        self._select_map(name)
        self._set_map_title_message(f"已锁定 {name}。可取点并保存。", Theme.GOOD)

    def _unlock_map_title(self):
        if not self._map_lock:
            return
        self._map_lock = None
        self._abort_pick_mode()
        self._retry_map_title()
        self._rebuild_layers()

    def _game_header_visible(self):
        if not self.hwnd:
            return False
        try:
            popup = self._map_reference_popup
            if popup is not None and popup.winfo_exists() and popup.winfo_viewable():
                return False
            if not win32gui.IsWindowVisible(self.hwnd) or win32gui.IsIconic(self.hwnd):
                return False
            left, top, width, height = self.cap.client_size(self.hwnd)
            if width < 320 or height < 240:
                return False
            source_window = win32gui.GetAncestor(self.hwnd, 2)
            for x in (0.02, 0.15, 0.30, 0.46):
                for y in (0.025, 0.15, 0.28):
                    hit = win32gui.WindowFromPoint((left + round(x * width), top + round(y * height)))
                    if not hit or win32gui.GetAncestor(hit, 2) != source_window:
                        return False
            return True
        except Exception:
            return False

    def _read_map_title(self, frame, catalog, epoch):
        if self._map_lock or epoch != self._map_title_epoch:
            self._map_title_results.put((epoch, None, False))
            return
        try:
            from map_title_match import MapTitleReader, OCRUnavailableError
            try:
                if self._map_title_reader is None:
                    self._map_title_reader = MapTitleReader()
                result = self._map_title_reader.match(frame, catalog)
            except OCRUnavailableError:
                self._map_title_results.put((epoch, None, True))
                return
        except ImportError:
            self._map_title_results.put((epoch, None, True))
            return
        except Exception as error:
            print(f"[Editor] map title OCR failed: {error}")
            result = None
        self._map_title_results.put((epoch, result, False))

    def _update_map_title(self):
        try:
            epoch, result, unavailable = self._map_title_results.get_nowait()
        except Empty:
            pass
        else:
            self._map_title_running = False
            if epoch == self._map_title_epoch and not self._map_lock and not self._map_title_manual:
                self._map_title_unavailable = unavailable
                self._map_title_candidate = None
                if unavailable:
                    self._set_map_title_message("地图文字识别暂不可用，请手动选择地图。", Theme.WARN)
                elif not self._game_header_visible():
                    self._set_map_title_message("请露出游戏左上角，或手动选择地图。", Theme.WARN)
                elif result and result.map_key in self.maps:
                    self._map_title_candidate = result.map_key
                    self._set_map_title_message(f"识别建议 {result.map_key}。请确认后锁定。", Theme.ACCENT)
                elif result and result.reason == "ambiguous":
                    self._set_map_title_message("地图名对应多张地图，请从列表按编号选择。", Theme.WARN)
                else:
                    self._set_map_title_message("未能确认地图名，可以手动选择地图。", Theme.WARN)
        now = time.monotonic()
        if (not self.hwnd or self._map_lock or self._map_title_manual or self._map_title_running
                or self._map_title_unavailable or now < self._map_title_next):
            return
        self._map_title_next = now + 3.0
        if not self._game_header_visible():
            self._map_title_candidate = None
            self._set_map_title_message("请露出游戏左上角，或手动选择地图。", Theme.WARN)
            return
        frame = self.cap.client(self.hwnd, normalize=False)
        if frame is None or not frame.size:
            self._map_title_candidate = None
            self._set_map_title_message("暂未收到游戏画面，可以手动选择地图。", Theme.WARN)
            return
        fields = ("cw_map_id", "cw_map_name", "cw_area", "cw_minimap_path")
        catalog = {name: {field: data.get(field) for field in fields}
                   for name, data in self.maps.items() if data.get("cw_map_id")}
        self._map_title_running = True
        try:
            threading.Thread(target=self._read_map_title,
                             args=(frame, catalog, self._map_title_epoch),
                             daemon=True, name="cw-map-title").start()
        except RuntimeError:
            self._map_title_running = False
            self._set_map_title_message("暂时无法开始识别，可以手动选择地图。", Theme.WARN)

    # ========== 地图选择 ==========
    def _refresh_map_list(self):
        if self._cw_catalog:
            self._name_map = {name: name for name in self.maps}
            self.cmb_map["values"] = list(self.maps)
            return
        names = [n for n in self.maps if n in BUILTIN_MAPS] + \
                [f"[自定义] {n}" for n in self.maps if n not in BUILTIN_MAPS]
        self.cmb_map['values'] = names
        self._name_map = {f"[自定义] {n}": n for n in self.maps if n not in BUILTIN_MAPS}
        for n in self.maps:
            if n in BUILTIN_MAPS:
                self._name_map[n] = n

    def _on_map_select(self, e=None):
        if self._cw_catalog and self._map_lock:
            self.map_var.set(self._map_lock[0])
            return
        display = self.map_var.get()
        name = getattr(self, '_name_map', {}).get(display, display)
        if name in self.maps:
            self._select_map(name)
            if self._cw_catalog and e is not None:
                self._propose_manual_map(name)

    def _select_map(self, name, *, prepared=None):
        self._commit_current_map()
        if prepared is not None:
            self.maps[name] = json.loads(json.dumps(prepared))
        self._abort_pick_mode()
        if name != getattr(self, "current_map", None) or prepared is not None:
            self._waypoint_pages.clear()
        self.current_map = name
        self.map_data = json.loads(json.dumps(self.maps[name]))
        self._last_cp_layer = 0
        if self._embedded:
            for choice in self._layer_choices.values():
                choice.set("")
            self._jump_choice.current(0)
            self._jump_page = 0
        self._sync_kr_ui()
        self._rebuild_layers()
        self._set_player_buttons_enabled(True)
        self._warn_missing_rope_tops()

    def _propose_manual_map(self, name):
        self._map_title_epoch += 1
        self._map_title_manual = True
        self._map_title_candidate = name
        self._set_map_title_message(f"手动选择 {name}。请确认后锁定。", Theme.ACCENT)

    def _preview_reference_minimap(self):
        data = self.map_data or {}
        views = {}
        path = data.get("cw_minimap_path")
        if path:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    scale = min(4.0, 760 / width, 520 / height)
                    views["原始小地图"] = (image.convert("RGBA").resize(
                        (max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.NEAREST),
                        "请在实时游戏小地图上取巡航点")
            except (OSError, ValueError):
                pass
        terrain = load_reference_terrain(data)
        if terrain is not None:
            views["原始地形"] = (render_reference_terrain(terrain), "蓝色平台 · 橙色绳索 · 白色传送口")
        if not views:
            self._show_tip("这张图没有可预览的原始地图素材。", Theme.WARN, 3000)
            return
        window = tk.Toplevel(self.root)
        previous = self._map_reference_popup
        if previous is not None and previous.winfo_exists():
            previous.destroy()
        self._map_reference_popup = window
        window.title(self.current_map)
        window.configure(bg=Theme.BG)
        window.transient(self.root)
        toolbar = tk.Frame(window, bg=Theme.BG)
        toolbar.pack(fill="x", padx=12, pady=(10, 0))
        label = tk.Label(window, bg=Theme.BG)
        label.pack(padx=12, pady=(12, 6))
        guide = tk.Label(window, bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10))
        guide.pack(padx=12, pady=(0, 12))

        def show_view(name):
            preview, note = views[name]
            label.image = ImageTk.PhotoImage(preview, master=window)
            label.configure(image=label.image)
            guide.configure(text=note)

        if len(views) > 1:
            for name in views:
                tk.Button(toolbar, text=name, command=lambda key=name: show_view(key)).pack(side="left", padx=(0, 5))
        if self._embedded and terrain is not None and data.get("cw_map_id") in CALIBRATED_DRAFT_MAPS:
            map_key = self.current_map
            tk.Button(toolbar, text="沿同层补点", command=lambda: self._extend_cw_patrol_draft(map_key, terrain, window)).pack(side="right")
        show_view(next(iter(views)))

    def _extend_cw_patrol_draft(self, map_key, terrain, window):
        if map_key != self.current_map or not self._route_edit_allowed():
            return
        data = self.map_data
        if data.get("cw_map_id") != terrain.get("map_id"):
            return
        saved_layers = (self._cw_saved_maps or {}).get(map_key, {}).get("layers", ())
        layers = data.get("layers", ())
        if any(layer.get("waypoints") or layer.get("climb_points") for layer in saved_layers):
            self._show_tip("这张图已有保存的路线，请直接修改点位。", Theme.WARN, 3500)
            return
        points = layers[0].get("waypoints", ()) if len(layers) == 1 and not layers[0].get("climb_points") else ()
        if len(points) != 1:
            self._show_tip("请先在实时小地图记录一个同层起点，再补第二个点。", Theme.WARN, 3500)
            return
        frame = self._frame_provider() if self._frame_provider else None
        if frame is None or not getattr(frame, "size", 0):
            self._show_tip("请等待可用的采集画面。", Theme.WARN, 3500)
            return
        if frame.shape[1::-1] != (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H):
            frame = cv2.resize(frame, (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H), interpolation=cv2.INTER_AREA)
        x, y, width, height = minimap_rect(frame)
        region = {"left": x, "top": y, "width": width, "height": height}
        observed = self.dot.detect_frame(frame, observed_only=True)
        if not observed or observed[0] is None or observed[2] < .85 or math.dist(observed[:2], points[0]) > 2:
            self._show_tip("请让角色站在刚记录的起点，确认小地图能看到黄点。", Theme.WARN, 3500)
            return
        from map_title_match import register_cw_minimap
        registration = register_cw_minimap(frame, data.get("cw_minimap_path"))
        endpoint = draft_same_platform_endpoint(terrain, registration, region, points[0])
        if endpoint is None:
            self._show_tip("无法确认有足够的连续平地，请手动补点。", Theme.WARN, 3500)
            return
        points.append(endpoint)
        self._rebuild_layers()
        window.destroy()
        self._show_tip("已补同层草稿点，请核对路线再保存。", Theme.GOOD, 3500)

    def _climb_points_flat(self):
        """[(层号, x, y), ...]：按层顺序摊平所有爬绳点（下标和 rope_tops 一一对应）。"""
        out = []
        try:
            for li, L in enumerate(self.map_data.get("layers") or []):
                for p in (L.get("climb_points") or []):
                    try:
                        out.append((li, int(p[0]), int(p[1])))
                    except Exception:
                        pass
        except Exception:
            pass
        return out

    def _map_rope_tops(self):
        """本图的 rope_tops（可能含 None）。"""
        try:
            rt = self.map_data.get("rope_tops")
            return rt if isinstance(rt, list) else []
        except Exception:
            return []

    def _layer_platform_y(self, idx):
        """第 idx 层的"平台 y"（算 layer_bounds 用）。没有就返回 None。

        ★★ 2026-10-06（用户要求）：某层**没有巡航点**时，用绳子反推它的平台位置：
          ① 优先"从下面爬上来的那根绳子的绳顶"（1→2 的顶 = 第 2 层平台）；
          ② 退一步用"本层爬绳点的底部"（最低那层就是用它自己）；
          ③ 都拿不到 -> None（调用方保持原样，不硬编）。
          1→2 的绳顶与 2→3 的绳底不一致时，**以 1→2 的绳顶为准**。
        """
        try:
            _lyrs = self.map_data.get("layers") or []
            if not (0 <= int(idx) < len(_lyrs)):
                return None
            idx = int(idx)
            L = _lyrs[idx]
            wps = []
            for p in (L.get("waypoints") or []):
                try:
                    wps.append(int(p[1]))
                except Exception:
                    pass
            if wps:
                return int(round(sum(wps) / float(len(wps))))
            flat = self._climb_points_flat()
            rt = self._map_rope_tops()
            if idx - 1 >= 0:
                for k, (_li, _cx, _cy) in enumerate(flat):
                    if _li != idx - 1:
                        continue
                    tv = rt[k] if k < len(rt) else None
                    ty = None
                    if isinstance(tv, (list, tuple)) and len(tv) >= 2:
                        try:
                            ty = int(tv[1])
                        except Exception:
                            ty = None
                    elif isinstance(tv, (int, float)):
                        ty = int(tv)
                    if ty is not None:
                        return ty
            _here = [cy for (_li, _cx, cy) in flat if _li == idx]
            if _here:
                return int(round(sum(_here) / float(len(_here))))
            return None
        except Exception:
            return None

    def _missing_rope_tops(self):
        """★ 2026-10-06（用户要求）：这张图里"只有绳子底部、没设绳子顶部"的爬绳点。

        返回 [(第几层, x, y), ...]（层号从 1 开始）。绳顶没设时主程序会退化成用
          "目标航点的 y"，两条都拿不到就会白爬到 15 秒超时，所以这里要提醒用户补。
        """
        try:
            rt = self.map_data.get("rope_tops")
            rt = rt if isinstance(rt, list) else []
            out = []
            idx = 0
            for li, L in enumerate(self.map_data.get("layers") or []):
                for p in (L.get("climb_points") or []):
                    ty = None
                    if idx < len(rt):
                        tv = rt[idx]
                        if isinstance(tv, (list, tuple)) and len(tv) >= 2:
                            ty = tv[1]
                        elif isinstance(tv, (int, float)):
                            ty = tv
                    if ty is None:
                        try:
                            out.append((li + 1, int(p[0]), int(p[1])))
                        except Exception:
                            out.append((li + 1, 0, 0))
                    idx += 1
            return out
        except Exception:
            return []

    def _warn_missing_rope_tops(self):
        """提醒有多少处绳顶还没设（打开地图/新建地图时各提醒一次）。"""
        try:
            miss = self._missing_rope_tops()
            if not miss:
                return 0
            desc = "、".join("第%d层(%d,%d)" % t for t in miss[:4])
            if len(miss) > 4:
                desc += " 等共 %d 处" % len(miss)
            self._show_tip(
                "⚠️ 有 %d 处爬绳点只设了绳子底部、还没设绳子顶部：%s —— 请点「绳子顶部」补上"
                % (len(miss), desc), Theme.WARN, 8000)
            return len(miss)
        except Exception:
            return 0

    def _new_map(self):
        self.manage_catalog("new")

    def _delete_map(self):
        self.manage_catalog("delete", self._name_map.get(self.map_var.get()))

    def _rename_map(self):
        self.manage_catalog("rename", self._name_map.get(self.map_var.get()))

    def _restore_builtin(self):
        self.manage_catalog("restore_defaults")

    def _catalog_change_allowed(self):
        if not self._cw_catalog:
            return True
        return not (self._provided_map_key() if self._embedded else self._map_lock)

    def _catalog_warning(self, text):
        if self._embedded:
            messagebox.showwarning("地图管理", text, parent=self.root)
        else:
            self._show_tip(text, Theme.WARN, 5000)

    def _write_catalog(self, data):
        try:
            write_map_data(data)
        except OSError as error:
            self._catalog_warning(f"地图目录保存失败：{error}")
            return False
        return True

    def manage_catalog(self, action, selected_name=None):
        """返回 (是否成功, 新建或改名后的地图键)。点位草稿仍由路线编辑器保存。"""
        if not self._catalog_change_allowed():
            return False, None
        if action == "restore_defaults":
            return self._restore_legacy_defaults(), None
        if action not in ("new", "rename", "delete"):
            return False, None

        disk_maps = read_map_data().get("maps")
        if not isinstance(disk_maps, dict):
            self._catalog_warning("地图文件暂不可读，请稍后再试。")
            return False, None
        existing_names = set(self.maps).union(disk_maps)
        if not self._cw_catalog:
            existing_names.update(LEGACY_MAP_NAMES)

        new_name = None
        if action == "new":
            new_name = NewMapDialog(self.root, existing_names).result
        else:
            if selected_name not in disk_maps:
                self._catalog_warning("请先选择要管理的地图。")
                return False, None
            if not self._cw_catalog and selected_name in BUILTIN_MAPS:
                self._catalog_warning("内置地图可以恢复默认设置。")
                return False, None
            if action == "rename":
                new_name = RenameDialog(self.root, selected_name, existing_names).result
            elif not ConfirmDialog(
                self.root, "删除地图", f"确定删除地图「{selected_name}」及其点位吗？",
                confirm_text="删除", confirm_color=Theme.WARN,
            ).result:
                return False, None
        if action != "delete" and not new_name:
            return False, None
        if not self._catalog_change_allowed():
            return False, None

        # 弹窗期间其他窗口可能保存地图。提交时从磁盘重新读取，保留其他地图。
        data = read_map_data()
        disk_maps = data.get("maps")
        if not isinstance(disk_maps, dict):
            self._catalog_warning("地图文件暂不可读，请稍后再试。")
            return False, None
        if (data.get("catalog") == "cw") != self._cw_catalog:
            self._catalog_warning("地图目录已更改，请重新打开地图工坊。")
            return False, None
        if new_name and (new_name in disk_maps or new_name in existing_names):
            self._catalog_warning("地图文件已有这个名称，请更换名称。")
            return False, None
        if action == "new":
            saved = {
                "layers": [{"waypoints": [], "climb_points": []}],
                "layer_bounds": [],
                "kill_region": {"left": 1184, "top": 528, "width": 178, "height": 82},
            }
        else:
            if selected_name not in disk_maps:
                self._catalog_warning("所选地图已移除，请重新选择。")
                return False, None
            saved = disk_maps.pop(selected_name)
        if new_name:
            disk_maps[new_name] = saved
        if not self._write_catalog(data):
            return False, None

        self._commit_current_map()
        draft = old_snapshot = None
        if action != "new":
            draft = self.maps.pop(selected_name, None)
            if self._cw_saved_maps is not None:
                old_snapshot = self._cw_saved_maps.pop(selected_name, None)
        if new_name:
            route = draft if draft is not None and draft != old_snapshot else saved
            self.maps[new_name] = json.loads(json.dumps(route))
            if self._cw_saved_maps is not None:
                self._cw_saved_maps[new_name] = saved
        if action != "new" and selected_name == self.current_map:
            self._abort_pick_mode()
            self.current_map = new_name
            self.map_data = self.maps.get(new_name)
        if self._embedded:
            self._sync_embedded_selection()
        else:
            self._refresh_map_list()
            if new_name:
                self.map_var.set(new_name if self._cw_catalog else f"[自定义] {new_name}")
                self._select_map(new_name)
                if self._cw_catalog:
                    self._propose_manual_map(new_name)
            else:
                self.map_var.set("")
                self._rebuild_layers()
                self._set_player_buttons_enabled(bool(self.map_data))
                if self._cw_catalog:
                    self._retry_map_title()
            messages = {
                "new": f"已新建地图「{new_name}」，请添加巡航点",
                "rename": f"已重命名 {selected_name} 为 {new_name}",
                "delete": f"已删除地图「{selected_name}」",
            }
            self._show_tip(messages[action], Theme.GOOD, 3000)
        return True, new_name

    def _restore_legacy_defaults(self):
        if self._cw_catalog:
            return False
        dialog = ConfirmDialog(
            self.root, "恢复默认地图", "将恢复全部内置地图的默认点位。自定义地图会保留。",
            confirm_text="恢复", confirm_color=Theme.ORANGE,
        )
        if not dialog.result:
            return False
        data = read_map_data()
        disk_maps = data.get("maps")
        if data.get("catalog") == "cw" or not isinstance(disk_maps, dict):
            self._catalog_warning("地图目录已更改，请重新打开地图工坊。")
            return False
        defaults = json.loads(json.dumps(BUILTIN_MAPS))
        for name in LEGACY_MAP_NAMES:
            disk_maps.pop(name, None)
        disk_maps.update(defaults)
        if not self._write_catalog(data):
            return False
        self._commit_current_map()
        self.maps.update(defaults)
        if self._cw_saved_maps is not None:
            self._cw_saved_maps.update(json.loads(json.dumps(defaults)))
        if self.current_map in defaults:
            self.map_data = json.loads(json.dumps(defaults[self.current_map]))
            self._rebuild_layers()
        if not self._embedded:
            self._refresh_map_list()
            self._show_tip("已恢复内置地图的默认点位", Theme.GOOD, 3000)
        return True

    def _commit_current_map(self):
        """把**当前图的内存改动**收进 self.maps（不写盘）。

        ★★ 2026-10-06 修 bug：编辑器里所有编辑都只改 `self.map_data`，只有按【保存】
          才写进 `self.maps` 并落盘。于是**切图 / 新建 / 改名**时，未保存的改动会被
          `self.map_data = …` 直接丢掉（静默丢数据，用户实测丢过整张图和绳顶）。
          切走之前先调这个，改动就留在内存里；之后按一次【保存】会把所有图一起写出去。
        """
        try:
            _old = getattr(self, "current_map", None)
            if _old and _old in self.maps and getattr(self, "map_data", None):
                self.maps[_old] = self.map_data
        except Exception:
            pass

    def _save(self):
        if self.recording_route:
            self._show_tip("请结束录制后再保存点位。", Theme.WARN)
            return
        if not self._require_map_lock():
            return
        if not self.current_map or not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN, 2000)
            return
        # 击杀区域保留默认值（不在编辑器中设置）
        if "kill_region" not in self.map_data:
            self.map_data["kill_region"] = {"left": 1184, "top": 528, "width": 178, "height": 82}
        # 防御性清理：开启闪现跨层的连接不允许携带爬绳点
        # ★★ 2026-10-06 修 bug：清爬绳点必须**同步删掉它配对的 rope_tops**，
        #   否则 rope_tops 与爬绳点按下标配对会整体前移 -> 后面每根绳的绳顶都配到别人身上。
        for _li, L in enumerate(self.map_data["layers"]):
            if L.get("cp_flash", False) and (L.get("climb_points") or []):
                self._drop_rope_tops_for_layer(_li)
                L["climb_points"] = []
        # 修复(评审MAJOR-5)：每层都必须 append 一个元素，否则长度和层号错位。
        # 原来某层只有 climb_points、没有 waypoints 时会跳过 append，
        # layer_bounds 的下标就和 layers 对不上了（数据一旦被消费就是错的）。
        # ★★ 2026-10-03（第三方审查 P3-5，复核确认为真 bug）：
        #   这里原来**无条件重算** layer_bounds 并写盘 —— 实测 8 张内置地图里 6 张会被改掉；
        #   最严重的是"鳄鱼潭2"：内置值是 `[]`，那是**有意为之**（主脚本 _layer_of_by_bounds
        #   明确规定"空/缺项/长度不符/非递减 -> 返回 None -> 退回旧算法判层"），
        #   编辑器点一次保存就写成 `[145]`，等于把"不用 bounds 判层"改成"用 bounds 判层"，
        #   是**行为变更**而不是噪声。
        #   现在只在"层数真的变了"时才重算写回，其余情况保留原值（含故意留空的 []）。
        _old_b = self.map_data.get("layer_bounds")
        _n_need = max(0, len(self.map_data["layers"]) - 1)
        _keep = (isinstance(_old_b, list)
                 and (len(_old_b) == 0 or len(_old_b) == _n_need))
        if not _keep:
            bounds = []
            _lyrs = self.map_data["layers"]
            for i in range(len(_lyrs) - 1):
                ups = [wp[1] for wp in (_lyrs[i + 1].get("waypoints") or [])]
                lows = [wp[1] for wp in (_lyrs[i].get("waypoints") or [])]
                # ★★ 2026-10-06（用户要求）：某层**没有巡航点**时，别拿"邻居层的点 ±5px"瞎猜，
                #   要用绳子反推它真实的平台位置（1→2 的绳顶 = 第 2 层平台；最低层用它自己的绳底；
                #   1→2 的绳顶和 2→3 的绳底不一致时**以 1→2 的绳顶为准**）。
                #   不这么做的后果：中间层没有巡航点时，层边界会被算偏 -> 主程序判层错位。
                _up_ref = max(ups) if ups else self._layer_platform_y(i + 1)
                _low_ref = min(lows) if lows else self._layer_platform_y(i)
                if _up_ref is not None and _low_ref is not None:
                    bounds.append(int((_up_ref + _low_ref) / 2))
                elif _low_ref is not None:
                    bounds.append(int(_low_ref - 5))
                elif _up_ref is not None:
                    bounds.append(int(_up_ref + 5))
                else:
                    bounds.append(None)           # 占位：保证下标 == 层号
            self.map_data["layer_bounds"] = bounds
            if _old_b != bounds:
                try:
                    self._show_tip("层数变化：已重算 layer_bounds", Theme.WARN, 4000)
                except Exception:
                    pass
        self.maps[self.current_map] = self.map_data
        try:
            save_maps({self.current_map: self.map_data} if self._cw_catalog or self._embedded else self.maps)
        except OSError as error:
            self._show_tip(f"地图保存失败：{error}", Theme.WARN, 5000)
            return
        if self._cw_saved_maps is not None:
            self._cw_saved_maps[self.current_map] = json.loads(json.dumps(self.map_data))
        if self._embedded:
            self._route_undo = None
            self._sync_record_buttons()
            self._set_record_message("")
        self._show_tip(f"地图「{self.current_map}」已保存", Theme.GOOD, 5000)
        if self._on_save is not None:
            try:
                self._on_save(self.current_map)
            except Exception as error:
                self._show_tip(f"地图已保存，主程序刷新失败：{error}", Theme.WARN, 5000)

    def _sync_kr_ui(self):
        pass  # 击杀区域UI已移除

    # ========== 层级编辑UI ==========
    # ★ 2026-10-06（用户要求）：**绳子顶部自动推导已删除**。
    #   原因（用户实测）：点 X 删掉绳顶后，推导马上按"上一层巡航点 Y 均值"把它原样补回来
    #   —— 表现就是"提示已删除，但坐标还在，点好几次都删不掉"。
    #   （旧代码想用 None 哨兵区分"用户明确删除"和"还没设"，但两者都是 None，
    #     推导函数拿到 None 无从分辨，于是照补 => 删除永远无效。）
    #   现在：内置地图的绳顶**已经烘焙进 BUILTIN_MAPS 的数据里**（见 map_editor.py 与
    #   ceshi_latest.py 两份 BUILTIN_MAPS 的 "rope_tops"，值就是原来推导出来的那些），
    #   之后绳顶**只认用户手填**；没设就是 None（界面显示"还没设"），绝不再自动补。
    #   新版流程：用户自己在地图工坊里手动把绳子顶部补上。
    def _derive_rope_tops(self):
        """占位：自动推导已按用户要求删除（保留空函数，避免旧调用点报错）。"""
        return

    def _drop_rope_tops_for_layer(self, layer_idx):
        """删掉某一层的全部爬绳点后，同步删掉 rope_tops 里对应的那几项（按下标配对）。"""
        try:
            rt = list(self.map_data.get("rope_tops") or [])
            if not rt:
                return
            _idxs, _k = [], 0
            for _li, _L in enumerate(self.map_data.get("layers") or []):
                _n = len(_L.get("climb_points") or [])
                if _li == int(layer_idx):
                    _idxs = list(range(_k, _k + _n))
                _k += _n
            for _i in sorted(_idxs, reverse=True):
                if 0 <= _i < len(rt):
                    del rt[_i]
            self.map_data["rope_tops"] = rt
        except Exception:
            pass

    def _sort_points_by_x(self):
        """按坐标左右排序显示（更左的排左边），一眼就能对上小地图。

        2026-10-03 用户要求：爬绳点与巡航点的显示顺序都跟随坐标左右。

        ★★ 2026-10-06 修 bug：原来这里注释写"主程序按坐标匹配（不按下标）"——
          对**巡航点**是对的，但对 **rope_tops 是错的**：主程序找绳顶的做法是
          "按坐标找最近的那个爬绳点 -> 取 rope_tops[那个下标]"（坐标找、下标取）。
          所以只排 climb_points、rope_tops 不动，就会把两根绳的绳顶**对调**。
          现在爬绳点是**带着自己的 rope_tops 一起排**，配对绝不会错位。
        """
        try:
            for L in (() if self.map_data.get("ordered_waypoints") is True else self.map_data.get("layers") or []):
                for key in ("waypoints",):        # 巡航点与 rope_tops 无关，照旧排
                    arr = L.get(key)
                    if isinstance(arr, list) and len(arr) > 1:
                        try:
                            arr.sort(key=lambda p: (int(p[0]), int(p[1])))
                        except Exception:
                            pass
            # ---- 爬绳点：有绳顶时连 rope_tops 一起排（按下标配对，必须同步搬）----
            _layers = self.map_data.get("layers") or []
            _rt0 = self.map_data.get("rope_tops")
            if isinstance(_rt0, list) and _rt0:
                _rt = list(_rt0)
                _total = sum(len(L.get("climb_points") or []) for L in _layers)
                while len(_rt) < _total:
                    _rt.append(None)          # 补齐占位，保证下标一定有效
                _base = 0
                for _L in _layers:
                    _cps = _L.get("climb_points") or []
                    if len(_cps) > 1:
                        _pairs = sorted(enumerate(_cps),
                                        key=lambda ip: (int(ip[1][0]), int(ip[1][1])))
                        _L["climb_points"] = [_p for _i, _p in _pairs]
                        _new_tops = [_rt[_base + _i] for _i, _p in _pairs]
                        for _j, _v in enumerate(_new_tops):
                            _rt[_base + _j] = _v
                    _base += len(_cps)
                self.map_data["rope_tops"] = _rt
            else:
                # ★ 没设过绳顶（空/缺键）-> 只排爬绳点的显示顺序，
                #   **绝不凭空造出 rope_tops**（保持"没设过就是空"的语义，主程序据此提醒）。
                for _L in _layers:
                    _cps = _L.get("climb_points") or []
                    if len(_cps) > 1:
                        try:
                            _cps.sort(key=lambda p: (int(p[0]), int(p[1])))
                        except Exception:
                            pass
        except Exception:
            pass

    def _show_config_hint_once(self):
        """启动后提示一次"用的是哪份配置 / 有没有地图"，避免用户以为"保存不了"。"""
        try:
            if getattr(self, "_cfg_hint_done", False):
                return
            self._cfg_hint_done = True
            _n = len(self.maps or {})
            self._show_tip("配置目录：%s（已载入 %d 张地图）" % (APP_DIR, _n), Theme.ACCENT, 6000)
        except Exception:
            pass

    def _rebuild_layers(self):
        # ★ 2026-10-06：不再自动补齐绳顶（用户要求删掉推导，绳顶只认手填/烘焙值）
        editable = self._route_edit_allowed()
        if editable:
            self._sort_points_by_x()
        if self._embedded:
            self._rebuild_embedded_layers()
            return
        for w in self.right_panel.winfo_children():
            w.destroy()
        # 取点槽位随地图变化自动更新
        if not self.map_data:
            tk.Label(self.right_panel, text="请选择或新建地图", bg=Theme.BG,
                     fg=Theme.TEXT2, font=("Microsoft YaHei", 14)).pack(pady=60)
            return
        layers = self.map_data["layers"]
        for i in range(len(layers)):
            color = LAYER_COLORS[i % len(LAYER_COLORS)]
            self._build_layer_block(i, layers[i], color)
            if i < len(layers) - 1:
                self._build_climb_block(i, i + 1)
        self._build_add_block(len(layers))
        if not editable:
            pending = self.right_panel.winfo_children()
            while pending:
                widget = pending.pop()
                if isinstance(widget, ModernButton) and not getattr(widget, "_waypoint_navigation", False):
                    widget.configure(state="disabled")
                pending.extend(widget.winfo_children())

        # ★ 2026-10-08（用户反馈："刚打开旧地图时跳跃点不显示，点一次记录才出来"）：
        #   以前只在"记录/删除"里刷新列表 -> 加载地图时不刷新。这里在每次重建层块后统一刷新，
        #   打开地图 / 切图 / 新建 / 删除 全部覆盖。
        try:
            self._refresh_jp_list()
        except Exception:
            pass
        # ★ 启动后提示一次"用的是哪份配置 / 载入了多少张地图"
        try:
            self._show_config_hint_once()
        except Exception:
            pass

    def _rebuild_embedded_layers(self):
        layers = (self.map_data or {}).get("layers") or []
        for kind, count in (("wp", len(layers)), ("cp", max(0, len(layers) - 1))):
            choice = self._layer_choices[kind]
            index = max(0, min(choice.current(), count - 1))
            labels = tuple(f"第 {i + 1} 层" if kind == "wp" else f"{i + 1} → {i + 2} 层"
                           for i in range(count))
            choice.configure(values=labels, state="readonly" if labels else "disabled")
            if labels:
                choice.current(index)
            else:
                choice.set("")
            self._render_route_layer(kind)
        self._add_layer_button.configure(
            state="normal" if 0 < len(layers) < 6 and self._route_edit_allowed() else "disabled")
        self._refresh_jp_list()

    def _render_route_layer(self, kind):
        parent = self._route_cards[kind]
        for child in parent.winfo_children():
            child.destroy()
        index = self._layer_choices[kind].current()
        if index < 0:
            tk.Label(parent, text="添加下一层后可编辑层间路线。", bg=Theme.BG, fg=Theme.TEXT2,
                     anchor="w").pack(fill="x", pady=6)
            return
        if kind == "wp":
            layer = self.map_data["layers"][index]
            self._build_layer_block(index, layer, LAYER_COLORS[index % len(LAYER_COLORS)], parent=parent)
        else:
            self._build_climb_block(index, index + 1, parent=parent)

    def _build_route_card(self, parent, height):
        if self._embedded:
            card = tk.Frame(parent, bg=Theme.SURFACE, padx=7, pady=5,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
            card.pack(fill="x")
            return card
        card = RoundedFrame(parent, Theme.BORDER, min_height=height)
        card.pack(side="bottom", fill="x", pady=3)
        return card.inner

    def _build_layer_block(self, idx, layer, color, *, parent=None):
        locked = layer.get("wp_locked", False)
        # 锁定时颜色变暗
        btn_color = Theme.BORDER if locked else color
        inner = self._build_route_card(self.right_panel if parent is None else parent, 70)
        hdr = tk.Frame(inner, bg=Theme.SURFACE); hdr.pack(fill="x")
        title_fg = Theme.TEXT2 if locked else color
        title_text = f"第 {idx+1} 层已完成" if locked else f"第 {idx+1} 层巡航点"
        tk.Label(hdr, text=title_text, bg=Theme.SURFACE, fg=title_fg,
                 font=("Microsoft YaHei", 11, "bold")).pack(side="left")
        points = layer["waypoints"]
        cnt = len(points)
        tk.Label(hdr, text=f"{cnt} 个", bg=Theme.SURFACE,
                 fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(side="left", padx=6)

        # 右侧按钮：设置完毕/取消完成
        btn_frame = tk.Frame(hdr, bg=Theme.SURFACE); btn_frame.pack(side="right")
        if locked:
            ModernButton(btn_frame, text="取消完成", command=lambda: self._toggle_wp_lock(idx),
                         bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                         font=("Microsoft YaHei", 10, "bold"), radius=6, padx=12, pady=4).pack(side="left")
        else:
            ModernButton(btn_frame, text="设置完毕", command=lambda: self._toggle_wp_lock(idx),
                         bg_color=Theme.SURFACE, fg_color=Theme.GOOD,
                         font=("Microsoft YaHei", 10, "bold"), radius=6, padx=12, pady=4).pack(side="left")
        pts_frame = tk.Frame(inner, bg=Theme.SURFACE); pts_frame.pack(fill="x", pady=(6, 2))
        last_page = max(0, (cnt - 1) // self.WAYPOINT_PAGE_SIZE)
        page = max(0, min(self._waypoint_pages.get(idx, 0), last_page))
        self._waypoint_pages[idx] = page
        if not points:
            tip = ("（已完成，0个巡航点）" if locked else "可记录当前位置或手动输入。"
                   if self._embedded else "点击「鼠标取点」在地图上点击，或点+手动输入")
            tk.Label(pts_frame, text=tip,
                     bg=Theme.SURFACE, fg=Theme.TEXT2,
                     font=("Microsoft YaHei", 9)).pack(anchor="w")
        else:
            start = page * self.WAYPOINT_PAGE_SIZE
            for pi in range(start, min(start + self.WAYPOINT_PAGE_SIZE, cnt)):
                pt = points[pi]
                if (pi - start) % 2 == 0:
                    row = tk.Frame(pts_frame, bg=Theme.SURFACE)
                    row.pack(anchor="w")
                if locked:
                    self._build_point_chip(row, pt, btn_color, None, "wp", idx, pi)
                else:
                    self._build_point_chip(row, pt, color, lambda p=pi: self._del_wp(idx, p), "wp", idx, pi)
        if not locked:
            self._build_add_point_btn(hdr if self._embedded else pts_frame, "wp", idx, color)
        if last_page:
            nav = tk.Frame(inner, bg=Theme.SURFACE)
            nav.pack(fill="x", pady=(2, 0))
            prev = self._route_nav_button(nav, "上一页", lambda: self._turn_waypoint_page(idx, -1))
            tk.Label(nav, text=f"{page + 1}/{last_page + 1}", bg=Theme.SURFACE,
                     fg=Theme.TEXT2, font=("Consolas", 9)).pack(side="left", padx=5)
            nxt = self._route_nav_button(nav, "下一页", lambda: self._turn_waypoint_page(idx, 1))
            prev._waypoint_navigation = nxt._waypoint_navigation = True
            prev.configure(state="normal" if page > 0 else "disabled")
            nxt.configure(state="normal" if page < last_page else "disabled")

    WAYPOINT_PAGE_SIZE = 4

    def _turn_waypoint_page(self, idx, step):
        self._waypoint_pages[idx] = self._waypoint_pages.get(idx, 0) + step
        if self._embedded:
            self._render_route_layer("wp")
        else:
            self._rebuild_layers()

    def _build_climb_block(self, from_layer, to_layer, *, parent=None):
        layer = self.map_data["layers"][from_layer]
        locked = layer.get("cp_locked", False)
        flash = layer.get("cp_flash", False)
        btn_color = Theme.BORDER if locked else Theme.ORANGE
        inner = self._build_route_card(self.right_panel if parent is None else parent, 56)
        hdr = tk.Frame(inner, bg=Theme.SURFACE); hdr.pack(fill="x")
        if locked:
            title_text = f"{'闪现跨层' if flash else '爬绳点'}已完成 ({from_layer+1}→{to_layer+1}层)"
            title_fg = Theme.TEXT2
        elif flash:
            title_text = f"可以用闪现跨层 ({from_layer+1}→{to_layer+1}层)"
            title_fg = Theme.PURPLE
        else:
            title_text = f"爬绳点 ({from_layer+1}→{to_layer+1}层)"
            title_fg = Theme.ORANGE
        tk.Label(hdr, text=title_text, bg=Theme.SURFACE,
                 fg=title_fg, font=("Microsoft YaHei", 10, "bold")).pack(side="left")
        if not flash:
            cnt = len(layer["climb_points"])
            tk.Label(hdr, text=f"({cnt}/2)" if cnt else "(0/2)", bg=Theme.SURFACE,
                     fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(side="left", padx=6)
        btn_frame = tk.Frame(inner if self._embedded else hdr, bg=Theme.SURFACE)
        btn_frame.pack(side="top" if self._embedded else "right", anchor="w")
        # 闪现跨层切换按钮（开启/关闭样式差异鲜明）
        ModernButton(btn_frame, text="可以用闪现跨层", command=lambda: self._toggle_cp_flash(from_layer),
                     bg_color=Theme.ACCENT_BG if flash else Theme.BG,
                     fg_color=Theme.ACCENT if flash else Theme.TEXT2,
                     font=("Microsoft YaHei", 10, "bold"),
                     radius=6, padx=14, pady=4).pack(side="left", padx=(0, 6))
        if locked:
            ModernButton(btn_frame, text="↩ 取消完成", command=lambda: self._toggle_cp_lock(from_layer),
                         bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                         font=("Microsoft YaHei", 9), radius=6, padx=8, pady=2).pack(side="left")
        else:
            ModernButton(btn_frame, text="设置完毕", command=lambda: self._toggle_cp_lock(from_layer),
                         bg_color=Theme.SURFACE, fg_color=Theme.GOOD,
                         font=("Microsoft YaHei", 10, "bold"), radius=6, padx=12, pady=4).pack(side="left")
        pts_frame = tk.Frame(inner, bg=Theme.SURFACE); pts_frame.pack(fill="x", pady=(6, 2))
        if flash:
            description = ("已开启闪现跨层，当前层无需爬绳点。" if self._embedded else
                           "（已开启闪现跨层：无需爬绳点，角色水平对齐后按闪现键跨越此层）")
            tk.Label(pts_frame, text=description,
                     bg=Theme.SURFACE, fg=Theme.PURPLE, font=("Microsoft YaHei", 9)).pack(anchor="w")
        else:
            cps = layer["climb_points"]
            if not cps:
                tip = ("（已完成）" if locked else "可记录绳底或手动输入。"
                       if self._embedded else "点击「鼠标取点」在地图上点击，或点+手动输入")
                tk.Label(pts_frame, text=tip, bg=Theme.SURFACE,
                         fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(anchor="w")
            else:
                # 2026-10-03 (user request): print the rope TOP above the rope BOTTOM.
                #   Labels 绳顶/绳底 sit on the left so the coordinate boxes shift right.
                #   At most 2 groups per layer (already capped by the (cnt/2) counter),
                #   so this block always fits and never overflows.
                for pi, pt in enumerate(cps):
                    _top = self._find_rope_top_for(pt)
                    _pair = tk.Frame(pts_frame, bg=Theme.SURFACE)
                    # 2026-10-03 (user): two groups side by side (not stacked) so the
                    # block does not get taller; inner order stays 绳顶 above 绳底.
                    _pair.pack(side="left", anchor="n", padx=(0, 3 if self._embedded else 16), pady=(0, 2))
                    _r1 = tk.Frame(_pair, bg=Theme.SURFACE); _r1.pack(anchor="w")
                    tk.Label(_r1, text="绳顶", bg=Theme.SURFACE, fg=Theme.PURPLE,
                             font=("Microsoft YaHei", 8)).pack(side="left", padx=(0, 4))
                    if _top is None:
                        tk.Label(_r1, text="(还没设)", bg=Theme.SURFACE, fg=Theme.TEXT2,
                                 font=("Microsoft YaHei", 8)).pack(side="left")
                    else:
                        self._build_point_chip(_r1, [int(pt[0]), int(_top)], CLIMB_COLOR,
                                               (None if locked else
                                                # ★ 2026-10-06：这里以前传的是"第几层里的第几个"（pi），
                                                #   而 _del_rope_top 按"全局第几个"用 —— 单层有爬绳点的图
                                                #   碰巧对得上，多层都有爬绳点的图（如沼泽地2）会删错别人的
                                                #   绳顶。改成传**爬绳点坐标**，由函数自己就近定位。
                                                (lambda p=(int(pt[0]), int(pt[1])):
                                                 self._del_rope_top(p))),
                                               "rt", from_layer, pi)   # ★ 传 "rt" 才会写回 rope_tops
                    _r2 = tk.Frame(_pair, bg=Theme.SURFACE); _r2.pack(anchor="w")
                    tk.Label(_r2, text="绳底", bg=Theme.SURFACE, fg=CLIMB_COLOR,
                             font=("Microsoft YaHei", 8)).pack(side="left", padx=(0, 4))
                    if locked:
                        self._build_point_chip(_r2, pt, btn_color, None, "cp", from_layer, pi)
                    else:
                        self._build_point_chip(_r2, pt, CLIMB_COLOR,
                                               lambda p=pi: self._del_cp(from_layer, p),
                                               "cp", from_layer, pi)
            if not locked:
                self._build_add_point_btn(btn_frame if self._embedded else pts_frame,
                                          "cp", from_layer, CLIMB_COLOR)

    def _find_rope_top_for(self, pt):
        """找某个爬绳点配对的绳子顶部 Y（按坐标最近匹配 rope_tops）。返回 None 表示还没设。"""
        try:
            rt = self.map_data.get("rope_tops") or []
            cps = []
            for L in (self.map_data.get("layers") or []):
                for p in (L.get("climb_points") or []):
                    cps.append((int(p[0]), int(p[1])))
            if not rt or not cps:
                return None
            i = min(range(len(cps)),
                    key=lambda k: (cps[k][0] - int(pt[0])) ** 2 + (cps[k][1] - int(pt[1])) ** 2)
            if i >= len(rt):
                return None
            tv = rt[i]
            if tv is None:
                return None                      # 用户明确删除（或还没设）
            if isinstance(tv, (list, tuple)):
                if len(tv) >= 2 and tv[1] is not None:
                    return int(tv[1])
                return None
            return int(tv)
        except Exception:
            return None

    def _del_rope_top(self, pt):
        if not self._require_map_lock():
            return
        """删掉某个爬绳点配对的绳顶。

        pt 可以是**爬绳点坐标** (x, y)（界面用这个），也可以是**全局下标** int（兼容老调用/自测）。
        rope_tops 与爬绳点**按下标一一配对**，所以这里先定位到那个下标，再写 None。
        """
        try:
            rt = self.map_data.get("rope_tops") or []
            cps = []
            for L in (self.map_data.get("layers") or []):
                for p in (L.get("climb_points") or []):
                    cps.append((int(p[0]), int(p[1])))
            if not (rt and cps):
                return
            if isinstance(pt, (list, tuple)):
                _qx, _qy = int(pt[0]), int(pt[1])
                j = min(range(len(cps)),
                        key=lambda k: (cps[k][0] - _qx) ** 2 + (cps[k][1] - _qy) ** 2)
            else:
                j = int(pt)
            if 0 <= j < len(cps):
                if j < len(rt):
                    # ★ 2026-10-06（用户实测"点了 X 还在、点好几次都删不掉"）：
                    #   真因是 _derive_rope_tops 会把 None 当成"还没设"又补回来。
                    #   推导已按用户要求**整个删除**，这里写 None = 这个爬绳点没有绳顶，
                    #   界面显示"还没设"，不会再被任何逻辑补回来。
                    #   （保留 None 而不是 del：rope_tops 与爬绳点按下标配对，
                    #     直接删元素会让后面的绳顶错位。）
                    rt[j] = None
                    self.map_data["rope_tops"] = rt
                    self._show_tip("已删除绳子顶部", Theme.WARN, 3000)
                    self._rebuild_layers()
        except Exception:
            pass

    def _build_add_block(self, next_layer_idx):
        # ★★ 2026-10-07（用户要求）：层数上限 4 -> **6**（编辑器最高 6 层）。
        if next_layer_idx > 5:
            return  # 已有 6 层，隐藏添加按钮
        btn = ModernButton(self.right_panel,
                           text=f"+ 添加爬绳点和第 {next_layer_idx+1} 层",
                           command=lambda: self._add_layer(),
                           bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                           font=("Microsoft YaHei", 12, "bold"),
                           radius=10, padx=24, pady=10)
        btn.pack(side="bottom", fill="x", pady=(6, 3))

    def _build_point_chip(self, parent, pt, color, del_cmd, ptype=None, layer_idx=None, pt_idx=None):
        """可编辑坐标chip：两个Entry输入x/y，限3位数，实时更新map_data"""
        locked = del_cmd is None or not self._route_edit_allowed()
        # 锁定时不显示灰色外框，只用低亮文字表示
        chip_bg = color if not locked else Theme.SURFACE
        chip = tk.Frame(parent, bg=chip_bg, bd=0)
        chip.pack(side="left", padx=(0, 2 if self._embedded else 6), pady=2)
        inner = tk.Frame(chip, bg=Theme.SURFACE)
        inner.pack(padx=(1 if not locked else 0), pady=(1 if not locked else 0))
        entry_bg = Theme.PANEL if locked else Theme.INSET
        entry_fg = Theme.TEXT2 if locked else Theme.TEXT
        vcmd = (self.root.register(self._validate_coord), "%P")
        x_var = tk.StringVar(value=str(pt[0]))
        y_var = tk.StringVar(value=str(pt[1]))
        def _on_change(*a):
            if locked or not self._route_edit_allowed():
                return
            if ptype and pt_idx is not None and (layer_idx is not None or ptype == "jp"):
                try:
                    nx = int(x_var.get())
                    ny = int(y_var.get())
                    if ptype == "rt":
                        # ★★ 2026-10-06（用户实测"手动输入的爬绳点保存不了"）：
                        #   绳子顶部这个坐标框以前传的是 ptype=None -> _on_change 直接跳过，
                        #   看着能编辑、其实改了**什么都不写**。现在写进 rope_tops[全局下标]，
                        #   x 按设计仍然取绳子底部的 x（绳是竖的，顶部 x 不可靠）。
                        _gi = 0
                        for _li, _L in enumerate(self.map_data.get("layers") or []):
                            if _li == int(layer_idx):
                                break
                            _gi += len(_L.get("climb_points") or [])
                        _gi += int(pt_idx)
                        _rt = self.map_data.get("rope_tops")
                        if not isinstance(_rt, list):
                            _rt = []
                            self.map_data["rope_tops"] = _rt
                        while len(_rt) <= _gi:
                            _rt.append(None)
                        _cps = self.map_data["layers"][int(layer_idx)]["climb_points"]
                        _cx = int(_cps[int(pt_idx)][0])
                        _rt[_gi] = [_cx, int(ny)]
                        return
                    if ptype == "jp":
                        # ★ 2026-10-08（用户要求："手动输入也要能保存"）：跳跃点是**扁平列表**，
                        #   这里按全局下标写回 x/y；层归属是显示时按 Y 就近算的，不写死。
                        _list = self.map_data.get("jump_points")
                        if not isinstance(_list, list):
                            _list = []
                            self.map_data["jump_points"] = _list
                        _gi2 = int(pt_idx)
                        if 0 <= _gi2 < len(_list) and isinstance(_list[_gi2], dict):
                            _list[_gi2]["x"] = int(nx)
                            _list[_gi2]["y"] = int(ny)
                        return
                    key = "waypoints" if ptype == "wp" else "climb_points"
                    self.map_data["layers"][layer_idx][key][pt_idx] = [nx, ny]
                except (ValueError, IndexError, TypeError, KeyError):
                    pass
        x_var.trace_add("write", _on_change)
        y_var.trace_add("write", _on_change)
        if not self._embedded:
            tk.Label(inner, text="(", bg=Theme.SURFACE, fg=entry_fg,
                     font=("Consolas", 9)).pack(side="left", padx=(4, 0))
        e_x = tk.Entry(inner, textvariable=x_var, width=3, bg=entry_bg, fg=entry_fg,
                       readonlybackground=Theme.PANEL,
                       font=("Consolas", 9), insertbackground=Theme.ACCENT,
                       relief="flat", justify="center",
                       validate="key", validatecommand=vcmd)
        e_x.pack(side="left", padx=(1, 1), pady=2)
        tk.Label(inner, text=",", bg=Theme.SURFACE, fg=entry_fg,
                 font=("Consolas", 9)).pack(side="left")
        e_y = tk.Entry(inner, textvariable=y_var, width=3, bg=entry_bg, fg=entry_fg,
                       readonlybackground=Theme.PANEL,
                       font=("Consolas", 9), insertbackground=Theme.ACCENT,
                       relief="flat", justify="center",
                       validate="key", validatecommand=vcmd)
        e_y.pack(side="left", padx=(1, 1), pady=2)
        if not self._embedded:
            tk.Label(inner, text=")", bg=Theme.SURFACE, fg=entry_fg,
                     font=("Consolas", 9)).pack(side="left", padx=(0, 2))
        if locked:
            e_x.config(state="readonly"); e_y.config(state="readonly")
        else:
            x_btn = tk.Label(inner, text="x", bg=Theme.SURFACE, fg=Theme.WARN,
                             font=("Microsoft YaHei", 9, "bold"), cursor="hand2")
            x_btn.pack(side="left", padx=(2, 4))
            x_btn.bind("<Button-1>", lambda e: del_cmd())

    def _validate_coord(self, val):
        """坐标输入验证：只允许0-3位数字"""
        if val == "":
            return True
        return val.isdigit() and len(val) <= 3

    def _build_add_point_btn(self, parent, ptype, layer_idx, color):
        """在坐标行末尾添加+号按钮，手动添加坐标点"""
        if not self._route_edit_allowed():
            return
        plus = tk.Label(parent, text="+ 输入" if self._embedded else "+", bg=Theme.SURFACE, fg=color,
                        font=("Microsoft YaHei", 9 if self._embedded else 11, "bold"), cursor="hand2")
        plus.pack(side="left", padx=(2, 2), pady=2)
        def _on_plus(e):
            if not self._require_map_lock():
                return
            # ★★ 2026-10-07（用户要求：编辑器不用人性化）：
            #   爬绳点**满了（两组）或已设置完毕**时，如果上面还有层能填，就**自动记到高一层**，
            #   而不是直接拒绝（用户实测"手动输入的爬绳点保存不了"就是这个原因）。
            _li = layer_idx
            if not self._slot_valid(ptype, _li):
                if ptype == "cp":
                    _nx = self._find_slot_of("cp", 1 + int(layer_idx))
                    if _nx is not None:
                        self._show_tip("第%d层已满/已完成，自动记到第%d层"
                                       % (layer_idx + 1, _nx + 1), Theme.ACCENT, 2500)
                        _li = _nx
                    else:
                        why = "已开启闪现跨层，无需爬绳点" if self.map_data["layers"][layer_idx].get("cp_flash") else "该层已设置完毕或点位已满"
                        self._show_tip(why, Theme.WARN, 2000)
                        return
                else:
                    self._show_tip("该层已设置完毕。", Theme.WARN, 2000)
                    return
            value = simpledialog.askstring("输入坐标", "输入小地图坐标 X, Y（例如 90, 120）", parent=self.root)
            if value is None:
                return
            try:
                x, y = map(int, value.replace("，", " ").replace(",", " ").split())
                if self._last_mm_img is not None:
                    height, width = self._last_mm_img.shape[:2]
                else:
                    width = Capture.REF_CLIENT_W - YellowDotSimple.MINIMAP["left"]
                    height = Capture.REF_CLIENT_H - YellowDotSimple.MINIMAP["top"]
                if not 0 <= x < width or not 0 <= y < height:
                    raise ValueError
            except ValueError:
                self._show_tip("请输入小地图范围内的 X、Y 坐标。", Theme.WARN, 3000)
                return
            self._add_point(ptype, _li, x, y)
            self._rebuild_layers()
        plus.bind("<Button-1>", _on_plus)

    # ========== 取点模式 ==========
    def _slot_valid(self, ptype, idx):
        """槽位是否仍可写入（单一事实来源）：
        wp：该层未“设置完毕”；
        cp：非最后一层、未开启闪现跨层、未“设置完毕”、爬绳点<2。"""
        layers = self.map_data["layers"]
        if idx is None or idx < 0 or idx >= len(layers):
            return False
        L = layers[idx]
        if ptype == "wp":
            return not L.get("wp_locked", False)
        # 爬绳点连接位于 idx -> idx+1 之间，最后一层没有
        if idx >= len(layers) - 1:
            return False
        return ((not L.get("cp_flash", False)) and
                (not L.get("cp_locked", False)) and
                len(L.get("climb_points", [])) < 2)

    def _find_next_pick_slot(self):
        """自动找到下一个取点槽位：从0层巡航点→0→1爬绳点→1层巡航点→...
        跳过已设置完毕/已开启闪现跨层/已满的槽位。"""
        n = len(self.map_data["layers"])
        for i in range(n):
            if self._slot_valid("wp", i):
                return ("wp", i)
            if self._slot_valid("cp", i):
                return ("cp", i)
        return None

    def _redirect_pick(self):
        """取点进行中，若当前槽位因切换闪现跨层/设置完毕而失效，
        自动跳到下一个有效槽位；没有可填槽位则结束取点。返回当前是否仍有有效槽位。"""
        if not getattr(self, "_pick_active", False):
            return False
        cur = self._pick_mode
        if cur and self._slot_valid(cur[0], cur[1]):
            return True
        nxt = self._find_next_pick_slot()
        if nxt is None:
            self._stop_pick_mode()
            self._show_tip("目标层已完成或已开启闪现跨层，且无其他可填槽位，取点结束", Theme.WARN, 2500)
            return False
        self._pick_mode = nxt
        return True

    def _toggle_pick_mode(self):
        if not self._require_map_lock():
            return
        """切换连续鼠标取点模式（自动按顺序填充）"""
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        if not self._pick_active:
            slot = self._find_next_pick_slot()
            if slot is None:
                self._show_tip("所有巡航点和爬绳点都已满或已完成", Theme.WARN)
                return
            ptype, layer_idx = slot
            self._pick_active = True
            self._pick_mode = (ptype, layer_idx)
            btn = self.btn_pick_big
            btn.base = Theme.WARN
            btn.hover = btn._lighten(Theme.WARN, 0.15)
            btn.active = btn._darken(Theme.WARN, 0.2)
            btn.text = "取点中..."
            btn._draw()
            self.mm_canvas.config(cursor="crosshair")
            self.lbl_pick_hint.config(text="点击上方小地图任意位置，可将位置记录成点位")
            type_name = "巡航点" if ptype == "wp" else "爬绳点"
            self._show_tip(f"正在取点：第{layer_idx+1}层{type_name}，点击小地图连续添加，再点按钮停止", Theme.ORANGE, 0)
        else:
            self._stop_pick_mode()

    def _stop_pick_mode(self):
        """退出取点模式"""
        self._pick_active = False
        self._pick_mode = None
        btn = self.btn_pick_big
        btn.base = Theme.ACCENT
        btn.hover = btn._lighten(Theme.ACCENT, 0.15)
        btn.active = btn._darken(Theme.ACCENT, 0.2)
        btn.text = "鼠标取点"
        btn._draw()
        self.mm_canvas.config(cursor="crosshair")
        self.lbl_pick_hint.config(text="")
        self._rebuild_layers()
        self._show_tip("取点结束", Theme.GOOD, 2000)

    def _abort_pick_mode(self):
        """切换/新建/删除地图时静默退出取点模式，避免旧地图的槽位残留到新地图"""
        self._pick_active = False
        self._pick_mode = None
        if hasattr(self, "btn_pick_big"):
            b = self.btn_pick_big
            try:
                b.base = Theme.ACCENT
                b.hover = b._lighten(Theme.ACCENT, 0.15)
                b.active = b._darken(Theme.ACCENT, 0.2)
                b.text = "鼠标取点"
                b._draw()
            except Exception:
                pass
        if hasattr(self, "lbl_pick_hint"):
            try: self.lbl_pick_hint.config(text="")
            except Exception: pass

    def _cancel_pick(self):
        if self._pick_active:
            self._stop_pick_mode()
        else:
            self._pick_mode = None
            self.lbl_pick.config(text="")

    def _on_mm_click(self, e):
        if not self._require_map_lock():
            return
        if (self._cw_catalog or self._embedded) and self._last_mm_img is None:
            self._show_tip("等待实时小地图画面后再取点。", Theme.WARN, 3000)
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        if not self._pick_mode or not self._pick_active:
            self._show_tip("请先点击「鼠标取点」按钮开始取点", Theme.WARN)
            return
        # 点击瞬间再次校验：期间可能切换了闪现跨层/设置完毕，失效则自动跳到下一槽位
        if not self._redirect_pick():
            return
        ptype, layer_idx = self._pick_mode
        point = self._minimap_display_point(e.x, e.y)
        if point is not None:
            self._add_point(ptype, layer_idx, *point)

    def _minimap_display_point(self, x, y):
        if self._mm_display_rect is None:
            return None
        x0, y0, shown_w, shown_h, source_w, source_h = self._mm_display_rect
        if not (x0 <= x < x0 + shown_w and y0 <= y < y0 + shown_h):
            return None
        return (x - x0) * source_w // shown_w, (y - y0) * source_h // shown_h

    def _on_mm_right_click(self, e):
        self._cancel_pick()

    def _add_point(self, ptype, layer_idx, x, y):
        if not self._require_map_lock():
            return
        # 防御性校验：闪现跨层/设置完毕/已满的槽位一律不写入
        if not self._slot_valid(ptype, layer_idx):
            nxt = self._find_next_pick_slot()
            if nxt is None:
                self._show_tip("该槽位已完成/已开启闪现跨层/已满，且无其他可填槽位", Theme.WARN, 2500)
                if getattr(self, "_pick_active", False):
                    self._stop_pick_mode()
                return
            ptype, layer_idx = nxt
            if getattr(self, "_pick_active", False):
                self._pick_mode = (ptype, layer_idx)
        if ptype == "wp":
            wps = self.map_data["layers"][layer_idx]["waypoints"]
            waypoint = [x, y]
            wps.append(waypoint)
            if self.map_data.get("ordered_waypoints") is not True:
                wps.sort(key=lambda point: (int(point[0]), int(point[1])))
            index = next(i for i, point in enumerate(wps) if point is waypoint)
            self._waypoint_pages[layer_idx] = index // self.WAYPOINT_PAGE_SIZE
            self._show_tip(f"已添加第{layer_idx+1}层巡航点: ({x}, {y})，继续点击连续添加", Theme.GOOD, 0)
        else:
            cps = self.map_data["layers"][layer_idx]["climb_points"]
            if len(cps) >= 2:
                self._show_tip("每层最多2个爬绳点", Theme.WARN)
                return
            cps.append([x, y])
            # ★ 2026-10-06：rope_tops 与爬绳点**按下标一一配对**，新增爬绳点必须补一个
            #   占位（None = 还没设），否则后面所有绳顶都错位一格。
            try:
                _rt = self.map_data.get("rope_tops")
                if not isinstance(_rt, list):
                    _rt = []
                _rt.append(None)
                self.map_data["rope_tops"] = _rt
            except Exception:
                pass
            self._show_tip(f"已添加第{layer_idx+1}→{layer_idx+2}层爬绳点: ({x}, {y})，继续点击连续添加", Theme.GOOD, 0)
        # 自动推进到下一个槽位
        next_slot = ((ptype, layer_idx) if self._slot_valid(ptype, layer_idx)
                     else self._find_next_pick_slot())
        if next_slot:
            self._pick_mode = next_slot
            ntype, nidx = next_slot
            tname = "巡航点" if ntype == "wp" else "爬绳点"
            if ntype == "wp":
                self._show_tip(f"已添加，下一个：第{nidx+1}层{tname}，继续点击添加", Theme.GOOD, 0)
            else:
                self._show_tip(f"已添加，下一个：第{nidx+1}→{nidx+2}层{tname}，继续点击添加", Theme.GOOD, 0)
        else:
            self._show_tip("已添加，所有点位已满或已完成，点击按钮停止取点", Theme.GOOD, 0)
        # 只重绘小地图，不rebuild面板
        self._refresh_mm_overlay()

    def _del_wp(self, layer_idx, pt_idx):
        if not self._require_map_lock():
            return
        del self.map_data["layers"][layer_idx]["waypoints"][pt_idx]
        self._show_tip(f"已删除第{layer_idx+1}层巡航点", Theme.TEXT2)
        self._rebuild_layers()

    def _del_cp(self, layer_idx, pt_idx):
        if not self._require_map_lock():
            return
        # ★★★ 2026-10-08（仿真复现用户操作抓到的第二处）：
        #   删掉下面那层的爬绳点之后，"上次记过的层"记忆还指着上面 -> 再点【绳子底部】
        #   会继续往上填（2→3），下面那层（1→2）永远补不回来。
        #   删除即视为"这一组重新来过"，把记忆归零，下次从最下面那层重新找。
        self._last_cp_layer = 0
        """删掉某个爬绳点 —— **同时删掉配对的绳子顶部**。

        ★ 2026-10-06（查"绳顶删不掉"时顺带查出来的另一个坑）：
          rope_tops 是**按下标**和爬绳点一一配对的（找绳顶时先按坐标找最近的爬绳点下标 i，
          再取 rt[i]）。以前删爬绳点只删 climb_points、rope_tops 不动，
          于是后面的绳顶全部错位一格 —— 再设/再删都会配到别人的绳顶上。
        """
        try:
            _bx, _by = self.map_data["layers"][layer_idx]["climb_points"][pt_idx]
            _cps = []
            for _L in (self.map_data.get("layers") or []):
                for _p in (_L.get("climb_points") or []):
                    _cps.append((int(_p[0]), int(_p[1])))
            _rt = self.map_data.get("rope_tops")
            if isinstance(_rt, list):
                _j = None
                for _k, _p in enumerate(_cps):
                    if _p == (int(_bx), int(_by)):
                        _j = _k
                        break
                if _j is not None and _j < len(_rt):
                    del _rt[_j]
                    self.map_data["rope_tops"] = _rt
        except Exception:
            pass
        del self.map_data["layers"][layer_idx]["climb_points"][pt_idx]
        self._show_tip(f"已删除第{layer_idx+1}层爬绳点（配对的绳子顶部一并删除）", Theme.TEXT2)
        self._rebuild_layers()

    def _toggle_wp_lock(self, idx):
        if not self._require_map_lock():
            return
        layer = self.map_data["layers"][idx]
        if layer.get("wp_locked", False):
            layer["wp_locked"] = False
            self._show_tip(f"↩ 第{idx+1}层巡航点已解锁，可继续编辑", Theme.ACCENT)
        else:
            layer["wp_locked"] = True
            self._show_tip(f"第{idx+1}层巡航点已标记完成", Theme.GOOD)
        self._rebuild_layers()
        if getattr(self, "_pick_active", False):
            self._redirect_pick()

    def _toggle_cp_lock(self, idx):
        if not self._require_map_lock():
            return
        # ★ 2026-10-08（同上）：取消完成 = 这一组要让用户重新编辑 -> 记忆归零，
        #   下次点【绳子底部】从最下面那层重新找，避免"永远补不回下面那层"。
        self._last_cp_layer = 0
        layer = self.map_data["layers"][idx]
        if layer.get("cp_locked", False):
            layer["cp_locked"] = False
            self._show_tip(f"↩ 第{idx+1}层爬绳点已解锁，可继续编辑", Theme.ACCENT)
        else:
            if not layer.get("cp_flash", False) and len(layer["climb_points"]) < 1:
                self._show_tip(f"第{idx+1}层爬绳点至少需要设置1个才能标记完成", Theme.WARN)
                return
            layer["cp_locked"] = True
            self._show_tip(f"第{idx+1}层爬绳点已标记完成", Theme.GOOD)
        self._rebuild_layers()
        if getattr(self, "_pick_active", False):
            self._redirect_pick()

    def _toggle_cp_flash(self, idx):
        """切换爬绳连接为闪现跨层模式"""
        if not self._require_map_lock():
            return
        layer = self.map_data["layers"][idx]
        layer["cp_flash"] = not layer.get("cp_flash", False)
        if layer["cp_flash"]:
            layer["climb_points"] = []
            self._show_tip(f"第{idx+1}→{idx+2}层已切换为闪现跨层模式", Theme.PURPLE)
        else:
            self._show_tip(f"第{idx+1}→{idx+2}层已改回爬绳模式", Theme.ACCENT)
        self._rebuild_layers()
        if getattr(self, "_pick_active", False):
            self._redirect_pick()

    def _add_layer(self):
        if not self._require_map_lock():
            return
        if not self.map_data: return
        if len(self.map_data["layers"]) >= 6:      # ★ 2026-10-07：4 -> 6（用户要求）
            self._show_tip("最多支持6层（1-6层）", Theme.WARN, 2000)
            return
        new_idx = len(self.map_data["layers"])
        self.map_data["layers"].append({"waypoints": [], "climb_points": []})
        self._rebuild_layers()
        if self._embedded:
            self._layer_choices["wp"].current(new_idx)
            self._render_route_layer("wp")
        self._show_tip(f"已添加第{new_idx+1}层，请添加爬绳点和航点", Theme.GOOD)

    # ========== 玩家取点 ==========
    def _find_next_wp_slot(self):
        """找到下一个空位：跳过已锁定的层，从最小层开始"""
        for i, layer in enumerate(self.map_data["layers"]):
            if not layer.get("wp_locked", False):
                return i
        return None

    def _find_next_cp_slot(self):
        """找到下一个爬绳点空位：跳过已锁定的层，每层最多2个"""
        for i, layer in enumerate(self.map_data["layers"]):
            if i < len(self.map_data["layers"]) - 1:
                if not layer.get("cp_locked", False) and len(layer["climb_points"]) < 2:
                    return i
        return None

    def _record_rope_top_y(self):
        """绳子顶部：只取当前黄点的 Y；X 直接用最近那个绳子底部的 X。

        用户规则（2026-10-03）：绳子在游戏里是竖的，所以顶部只要 Y；
        取绳顶时玩家站在绳子上，X 不可靠，直接用绳底的 X 最准。
        """
        if not self._require_map_lock():
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        position = self._point_position()
        if position is None:
            self._show_tip("未检测到玩家位置，请先连接游戏窗口", Theme.WARN)
            return
        _px, _py = position
        tops = self.map_data.get("rope_tops")
        if not isinstance(tops, list):
            tops = []
            self.map_data["rope_tops"] = tops
        # ★ 2026-10-03 修：按**就近绳底**写入它对应的下标（X 用绳底 X），
        #   原来是无脑 append -> 与绳底配对错乱（还会和绳底显示同一个坐标）。
        #   匹配时 x 权重更高（人站在绳子上，x 比 y 更能说明是哪根绳子）。
        cps = []
        for L in (self.map_data.get("layers") or []):
            for pt in (L.get("climb_points") or []):
                try:
                    cps.append((int(pt[0]), int(pt[1])))
                except Exception:
                    pass
        if not cps:
            self._show_tip("还没有绳子底部，请先在绳子底部点绳子底部", Theme.WARN, 4000)
            return
        i2 = min(range(len(cps)),
                 key=lambda k: ((cps[k][0] - int(_px)) ** 2) * 9
                 + (cps[k][1] - int(_py)) ** 2)
        while len(tops) < len(cps):
            tops.append(None)
        tops[i2] = [cps[i2][0], int(_py)]        # X 用绳底 X ✓
        self.map_data["rope_tops"] = tops
        self._show_tip("已记录绳子顶部 Y=%d，X 用绳子底部的 %d" % (int(_py), cps[i2][0]),
                       Theme.GOOD, 4000)
        self._rebuild_layers()

    def _find_slot_of(self, ptype, start=0):
        """只找指定类型（"wp" 巡航点 / "cp" 爬绳点）的可填层（从 start 层往上），没有返回 None。"""
        try:
            for i in range(max(0, int(start)), len(self.map_data.get("layers") or [])):
                if self._slot_valid(ptype, i):
                    return i
        except Exception:
            pass
        return None

    def _fresh_player_pos(self):
        """取点前**重新检测一次黄点**：优先用刚测到的，测不到才退回最近一次的值。

        ★★ 2026-10-06（用户反馈"录的是上面、显示在下面"）：编辑器里黄点坐标是 `_tick`
          每 **200ms** 更新一次的，而且**检测失败时保留上一次的值**。
          用户点按钮那一刻如果角色已经移动/跳起/下落，就会把**上一次**的位置记进去 ——
          看起来就像"点位被纠正到下面"。这里在真正写点之前再测一次，尽量用当下的黄点。
        """
        if self._cw_catalog or self._embedded:
            self._player_pos = None
            if not self._embedded and not self._game_header_visible():
                return None
        try:
            r = (self._detect_embedded_minimap(observed_only=True) if self._embedded
                 else self.dot.detect(observed_only=self._cw_catalog))
            if r and len(r) > 3 and r[3] is not None and r[0] is not None:
                self._player_pos = (r[0], r[1])
                self._player_pos_t = time.monotonic()
                self._last_mm_img = r[3]
        except Exception:
            pass
        return self._player_pos

    def _point_position(self):
        if self._cw_catalog or self._embedded:
            return self._fresh_player_pos()
        return self._player_pos

    def _player_pos_age(self):
        """最近一次**成功**检测黄点距今多少秒（很大 = 早就丢了锁，坐标是旧的）。"""
        try:
            import time as _t
            _t0 = getattr(self, "_player_pos_t", None)
            if _t0 is None:
                # 从没成功检测过 / 手工设过坐标：没有"变旧"的证据，按新鲜处理（别拦）
                return 0.0
            return max(0.0, _t.monotonic() - float(_t0))
        except Exception:
            return 9e9

    def _stale_pos_warn(self, what):
        """★ 黄点坐标太旧就别写：告诉用户为什么，让他们把黄点露出来再点一次。

        ★★ 2026-10-08（用户实测截图："点了绳子顶部，和绳子底部一样的数据"）：
          编辑器里黄点一旦**丢锁**（被特效/名字/UI 挡住、或人正在跳/下落），
          旧代码会**一直沿用上一次的坐标** -> 点按钮记下来的就是**上一个位置**，
          表现就是"我明明往上走了，记的还是下面"。
        """
        _age = self._player_pos_age()
        if _age <= 0.6:
            return False
        _msg = ("⚠️ 黄点当前没有检测到（已 %.1f 秒没有新坐标），为避免记错位置，"
                "这次【没有】记录%s：请让角色停稳、小地图上的黄点露出来，再点一次"
                % (_age, what))
        self._show_tip(_msg, Theme.WARN, 6000)
        return True

    def _record_wp_point(self):
        """设置点位：把玩家当前位置记录成**巡航点**（只填巡航点，不碰爬绳点）。"""
        if not self._require_map_lock():
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        position = self._point_position()
        if position is None:
            self._show_tip("未检测到玩家位置，请先连接游戏窗口", Theme.WARN)
            return
        px, py = position
        li = self._layer_choices["wp"].current() if self._embedded else self._find_next_wp_slot()
        if not self._slot_valid("wp", li):
            self._show_tip("请先选择未完成的楼层。", Theme.WARN, 3000)
            return
        self._add_point("wp", li, px, py)
        self._rebuild_layers()

    def _next_cp_layer(self, from_idx=0):
        """从 from_idx（含）往上找第一个还能填爬绳点的层；找不到返回 None。

        ★★ 2026-10-07（用户要求）：编辑器"不用人性化"—— 某层爬绳点已经**两组**了，
          即使没点「设置完毕」，点【绳子底部】也要**自动记到高一层**（1→2 满了记 2→3，
          其他层同理），不要来回找、不要乱跳到别的类型槽位。
        """
        try:
            n = len(self.map_data.get("layers") or [])
            for i in range(max(0, int(from_idx)), n):
                if self._slot_valid("cp", i):
                    return i
        except Exception:
            pass
        return None

    def _unlock_lowest_cp_layer(self):
        """★ 2026-10-08（用户实测：删掉 1→2 的爬绳点后再点"绳子底部"，
        记到的是 2→3，1→2 永远补不回来，只能重开编辑器）：

        根因：那一层还带着"已完成/锁定"标记，_slot_valid 认为它不可填，
        而 _next_cp_layer 只**往上**找 -> 直接跳到高一层。
        用户点【绳子底部】的意图就是要往爬绳点槽位里加，所以这里主动把
        **最下面那个"还能放下（少于2组）"的层**解锁，把点记回去。
        """
        try:
            for i, L in enumerate(self.map_data.get("layers") or []):
                if len(L.get("climb_points") or []) < 2:
                    L.pop("cp_locked", None)
                    L.pop("cp_done", None)
                    return i
        except Exception:
            pass
        return None

    def _record_cp_point(self):
        """绳子底部：把玩家当前位置记录成**爬绳点（绳底）**（只填爬绳点）。

        ★ 槽位顺序：从上一次记过的层**往上**找（层满自动进高一层）；
          上面都满了再从头扫一遍（下层没填满时仍可补）。
        """
        if not self._require_map_lock():
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        position = self._point_position()
        if position is None:
            self._show_tip("未检测到玩家位置，请先连接游戏窗口", Theme.WARN)
            return
        px, py = position
        li = self._next_cp_layer(0)   # ★ 2026-10-08：永远从最下面那层往上找第一个空位（下面空了就补回来；满了/被设置完毕就自动往上，行为不变）
        if li is None:
            li = self._next_cp_layer(0)
        if li is None:
            # ★ 找不到 -> 很可能下面那层被"已完成/锁定"挡住了（用户实测的 bug）。
            #   主动解锁最下面"还能放下"的层，把这次记录落回去。
            li = self._unlock_lowest_cp_layer()
            if li is not None:
                try:
                    self._show_tip("已解除第 %d 层爬绳点的锁定，本次记录落回该层" % (li + 1),
                                   Theme.WARN, 2500)
                except Exception:
                    pass
        if li is None:
            self._show_tip("爬绳点都已满或已完成（每层最多 2 组）", Theme.WARN, 3000)
            return
        self._add_point("cp", li, px, py)
        self._last_cp_layer = li          # 记住这层，下次点绳子底部就从这里往上找
        self._rebuild_layers()

    def _record_jump_point(self, kind):
        """★ 2026-10-08 跳跃点：把玩家当前位置记成跳跃点（kind = left/ still/ right）。

        存的是**扁平列表** map_data["jump_points"]，每项 {"kind","x","y"}；
        显示时按 Y 就近归到某一层（用户要求："Y 靠近哪一层就显示到哪一层"）。
        """
        if not self._require_map_lock():
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        position = self._point_position()
        if position is None:
            self._show_tip("未检测到玩家位置，请先连接游戏窗口", Theme.WARN)
            return
        px, py = position
        _list = self.map_data.get("jump_points")
        if not isinstance(_list, list):
            _list = []
            self.map_data["jump_points"] = _list
        _list.append({"kind": str(kind), "x": int(px), "y": int(py)})
        _tag = {"left": "左", "right": "右"}.get(str(kind), "原地")
        self._show_tip("已记录%s跳跃点 (%d, %d)（记得点保存）" % (_tag, int(px), int(py)),
                       Theme.GOOD, 2500)
        self._refresh_jp_list()
        self._rebuild_layers()

    def _refresh_jp_list(self):
        """在三个跳跃按钮下面显示当前地图的跳跃点（可改坐标、可删）。"""
        if self._embedded:
            self._render_jump_page()
            return
        _f = getattr(self, "_jp_list_frame", None)
        if _f is None:
            return
        try:
            for _c in (getattr(self, "_jp_cols", None) or {}).values():
                for _w in _c.winfo_children():
                    _w.destroy()
            # ★ 2026-10-08：用**固定的**三列（在 __init__ 里建好，等宽 grid）——
            #   左边那列就是左跳跃点、中间原地、右边右跳跃点，不用文字标注；
            #   列位置由 grid 的等宽设置决定，**不随跳跃点数量变化**（用户要求）。
            _cols = getattr(self, "_jp_cols", None)
            if not _cols:
                return
            _jps = (self.map_data or {}).get("jump_points") or []
            for _gi, _jp in enumerate(_jps):
                if not isinstance(_jp, dict):
                    continue
                _kn = str(_jp.get("kind", "still"))
                if _kn not in _cols:
                    _kn = "still"
                _row2 = tk.Frame(_cols[_kn], bg=Theme.BG)
                _row2.pack(fill="x", pady=(0, 1))
                self._build_point_chip(_row2,
                                       [int(_jp.get("x", 0)), int(_jp.get("y", 0))],
                                       "#FF2D95",
                                       (lambda g=_gi: self._del_jump_point(g)),
                                       "jp", None, _gi)
        except Exception:
            pass

    def _turn_jump_page(self, step=0, *, reset=False):
        self._jump_page = 0 if reset else self._jump_page + step
        self._render_jump_page()

    def _render_jump_page(self):
        for widget in self._jump_points_host.winfo_children():
            widget.destroy()
        kinds = ("left", "still", "right")
        kind = kinds[self._jump_choice.current()]
        matches = []
        for index, point in enumerate((self.map_data or {}).get("jump_points") or []):
            if not isinstance(point, dict):
                continue
            direction = point.get("kind", "still")
            if direction not in kinds:
                direction = "still"
            if kind == direction:
                try:
                    coordinate = (int(point.get("x", 0)), int(point.get("y", 0)))
                except (ValueError, TypeError):
                    continue
                matches.append((index, coordinate))

        page_size = 4
        last_page = max(0, (len(matches) - 1) // page_size)
        self._jump_page = max(0, min(self._jump_page, last_page))
        self._jump_counter.config(text=f"{self._jump_page + 1}/{last_page + 1}")
        self._jump_prev.configure(state="normal" if self._jump_page > 0 else "disabled")
        self._jump_next.configure(state="normal" if self._jump_page < last_page else "disabled")
        if not matches:
            tk.Label(self._jump_points_host, text="此方向还没有跳跃点。", bg=Theme.BG,
                     fg=Theme.TEXT2, anchor="w").pack(fill="x", pady=6)
            return

        start = self._jump_page * page_size
        for position, (index, coordinate) in enumerate(matches[start:start + page_size]):
            if position % 2 == 0:
                row = tk.Frame(self._jump_points_host, bg=Theme.BG)
                row.pack(anchor="w", pady=1)
            self._build_point_chip(row, coordinate, Theme.ACCENT,
                                   lambda index=index: self._del_jump_point(index), "jp", None, index)

    def _del_jump_point(self, gi):
        """删掉第 gi 个跳跃点。"""
        if not self._require_map_lock():
            return
        try:
            _list = self.map_data.get("jump_points") or []
            if 0 <= int(gi) < len(_list):
                _list.pop(int(gi))
                self._show_tip("已删除跳跃点", Theme.WARN, 1500)
                self._refresh_jp_list()
                self._rebuild_layers()
        except Exception:
            pass

    def _jump_point_layer(self, jp):
        """按 Y 就近把跳跃点归到某一层（Y 离哪层的点位最近就算哪层）。"""
        try:
            _y = float(jp.get("y"))
            _best, _bd = None, None
            for _i, _L in enumerate(self.map_data.get("layers") or []):
                _ys = []
                for _p in (_L.get("waypoints") or []):
                    _ys.append(float(_p[1]))
                for _p in (_L.get("climb_points") or []):
                    _ys.append(float(_p[1]))
                if not _ys:
                    continue
                _d = min(abs(_y - _v) for _v in _ys)
                if _bd is None or _d < _bd:
                    _best, _bd = _i, _d
            return _best
        except Exception:
            return None

    def _record_player_point(self):
        """记录玩家当前位置为点位，按自动顺序填充（与鼠标取点相同逻辑）"""
        if not self._require_map_lock():
            return
        if not self.map_data:
            self._show_tip("请先选择或新建地图", Theme.WARN)
            return
        position = self._point_position()
        if position is None:
            self._show_tip("未检测到玩家位置，请先连接游戏窗口", Theme.WARN)
            return
        px, py = position
        slot = self._find_next_pick_slot()
        if slot is None:
            self._show_tip("所有巡航点和爬绳点都已满或已完成", Theme.WARN)
            return
        ptype, layer_idx = slot
        self._add_point(ptype, layer_idx, px, py)
        self._rebuild_layers()

    # ========== 小地图刷新 ==========
    def _refresh_mm_overlay(self):
        """添加点后立即重绘小地图上的点位标记（不依赖检测帧）"""
        try:
            if hasattr(self, '_last_mm_img') and self._last_mm_img is not None:
                px, py = (self._player_pos if self._player_pos else (None, None))
                self._draw_mm(self._last_mm_img, px, py, None)
        except Exception:
            pass

    def _tick(self):
        if not self._running: return
        try:
            result = None
            if self._embedded:
                self._sync_embedded_selection()
                visible = self._surface.winfo_ismapped()
                if visible or self.recording_route:
                    result = self._detect_embedded_minimap(observed_only=True)
                if self.recording_route:
                    self._sample_recording(result)
                    if not visible:
                        result = None
            else:
                if self.hwnd and win32gui.IsWindow(self.hwnd):
                    result = self.dot.detect(observed_only=self._cw_catalog)
                elif self.hwnd:
                    self.hwnd = None
                    self.dot.set_hwnd(None)
                    self.lbl_status.configure(text="未连接", fg=Theme.WARN)
                    if self._cw_catalog:
                        if self._map_lock:
                            self._unlock_map_title()
                        else:
                            self._retry_map_title()
                if self._cw_catalog:
                    self._update_map_title()
            if result and result[3] is not None:
                px, py = result[0], result[1]
                self._player_pos = (px, py) if px is not None else None
                self._last_mm_img = result[3]
                self._draw_mm(result[3], px, py, result[2])
                if px is not None:
                    self.lbl_player_pos.config(text=f"玩家坐标: ({px}, {py})", fg=Theme.GOOD)
                else:
                    self.lbl_player_pos.config(text="玩家坐标: 未检测到", fg=Theme.WARN)
            else:
                self._player_pos = None
                if self._last_mm_img is not None:
                    self._last_mm_img = None
                    self._mm_display_rect = None
                    self.mm_canvas.delete("all")
                self.lbl_player_pos.config(text="玩家坐标: --", fg=Theme.TEXT2)
        except Exception as e:
            self._player_pos = None
            print(f"[Editor] tick error: {e}")
        if self._running:
            self.root.after(95 if self.recording_route else 200, self._tick)

    def _draw_mm(self, img, px, py, conf):
        display = img.copy()
        h, w = display.shape[:2]
        if self.recording_route:
            tail = self._route_recorder.samples[-80:]
            for (previous_at, x1, y1), (now, x2, y2) in zip(tail, tail[1:]):
                if now - previous_at <= .72 and max(abs(x2 - x1), abs(y2 - y1)) <= 10:
                    cv2.line(display, (x1, y1), (x2, y2), (255, 185, 137), 1, cv2.LINE_AA)
        route = self.map_data if self.map_data and self._route_edit_allowed() else {}
        if route:
            for li, layer in enumerate(self.map_data["layers"]):
                color_bgr = self._hex_to_bgr(LAYER_COLORS[li % len(LAYER_COLORS)])
                for wp in layer["waypoints"]:
                    # 2026-10-08（用户反馈"小地图上画的太大，啥都看不到了"）：整体缩小
                    cv2.circle(display, tuple(wp), 3, color_bgr, -1)
                    cv2.circle(display, tuple(wp), 4, (255,255,255), 1)
                    cv2.putText(display, str(li+1), (wp[0]+4, wp[1]-3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.28, color_bgr, 1)
                for cp in layer["climb_points"]:
                    # ★★ 2026-10-06（用户要求）：小地图预览里把「绳子顶部」也画出来。
                    #   一根绳子画成：绳底菱形 -> 竖直连线 -> 顶端三角，一眼看出它通到哪一层；
                    #   **没设绳顶**的画成红色并在旁边打 "?"（这正是用户最需要发现的）。
                    _top = self._find_rope_top_for(cp)
                    if _top is None:
                        cv2.drawMarker(display, tuple(cp),
                                       self._hex_to_bgr(ROPE_TOP_MISSING_COLOR),
                                       cv2.MARKER_DIAMOND, 6, 1)
                        cv2.putText(display, "?", (int(cp[0]) + 4, int(cp[1]) - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                                    self._hex_to_bgr(ROPE_TOP_MISSING_COLOR), 1)
                    else:
                        _cxx = int(cp[0])
                        cv2.line(display, (_cxx, int(cp[1])), (_cxx, int(_top)),
                                 self._hex_to_bgr(ROPE_TOP_COLOR), 1)
                        cv2.drawMarker(display, (_cxx, int(_top)),
                                       self._hex_to_bgr(ROPE_TOP_COLOR),
                                       cv2.MARKER_TRIANGLE_UP, 6, 1)
                        cv2.drawMarker(display, tuple(cp), self._hex_to_bgr(CLIMB_COLOR),
                                       cv2.MARKER_DIAMOND, 6, 1)
        # ★ 2026-10-08：跳跃点也画到预览上（很小的粉色点 + 左/中/右字）
        try:
            for _jp in (route.get("jump_points") or []):
                if not isinstance(_jp, dict):
                    continue
                _jx, _jy = int(_jp.get("x", 0)), int(_jp.get("y", 0))
                _kc = self._hex_to_bgr("#FF2D95")
                cv2.drawMarker(display, (_jx, _jy), _kc, cv2.MARKER_TILTED_CROSS, 6, 1)
                _kb = {"left": "L", "right": "R"}.get(str(_jp.get("kind")), "J")
                cv2.putText(display, _kb, (_jx + 3, _jy + 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.26, _kc, 1)
        except Exception:
            pass
        if px is not None and py is not None:
            cv2.circle(display, (px, py), 3, (0, 255, 255), -1)
            cv2.circle(display, (px, py), 4, (0, 255, 255), 1)
        canvas_w, canvas_h = self.MM_DISPLAY_W, self.MM_DISPLAY_H
        if self._embedded and w > YellowDotSimple.MINIMAP["width"]:
            available = self._map_editor_body.winfo_width()
            canvas_w = max(canvas_w, min(310, round(available * .36)))
            canvas_h = max(canvas_h, min(210, round(h * canvas_w / w)))
        scale = min(canvas_w / w, canvas_h / h)
        disp_w, disp_h = max(1, round(w * scale)), max(1, round(h * scale))
        x0, y0 = (canvas_w - disp_w) // 2, (canvas_h - disp_h) // 2
        self._mm_display_rect = (x0, y0, disp_w, disp_h, w, h)
        if (int(self.mm_canvas.cget("width")), int(self.mm_canvas.cget("height"))) != (canvas_w, canvas_h):
            self.mm_canvas.configure(width=canvas_w, height=canvas_h)
        display = cv2.resize(display, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self._mm_photo = ImageTk.PhotoImage(image=pil)
        self.mm_canvas.delete("all")
        self.mm_canvas.create_image(x0, y0, anchor="nw", image=self._mm_photo)

    def _hex_to_bgr(self, hex_color):
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (b, g, r)

    def _save_window_size(self):
        try:
            w = self.root.winfo_width()
            h = self.root.winfo_height()
            if w > 100 and h > 100:
                cfg = _load_config()
                cfg["editor_win_w"] = w
                cfg["editor_win_h"] = h
                _save_config(cfg)
        except Exception:
            pass

    def has_unsaved_changes(self):
        if self._cw_saved_maps is None:
            return False
        return (self.maps != self._cw_saved_maps
                or (self.current_map is not None and self.map_data != self._cw_saved_maps.get(self.current_map)))

    def on_close(self):
        if self._embedded:
            self._running = False
            self._route_recorder = None
            self._surface.destroy()
            self._embedded_placeholder.destroy()
            return True
        if self.has_unsaved_changes():
            dialog = ConfirmDialog(self.root, "关闭地图工坊", "还有未保存的地图点位。退出后将丢弃这些修改。",
                                   confirm_text="退出", cancel_text="继续编辑", confirm_color=Theme.WARN)
            if not dialog.result:
                return False
        self._running = False
        self._save_window_size()
        self.root.destroy()
        return True


def main():
    root = tk.Tk()
    app = MapEditor(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()

if __name__ == "__main__":
    main()
