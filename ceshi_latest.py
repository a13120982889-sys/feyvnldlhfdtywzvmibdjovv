# -*- coding: utf-8 -*-
"""
朦胧冒险岛视觉AI助手 v3.9.1

"""

import os, sys, time, math, threading, ctypes, random, queue, logging, subprocess
from pathlib import Path
from dataclasses import dataclass
import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque
from PIL import Image, ImageTk
import cv2, numpy as np
from mss import MSS
import win32gui, win32api, win32con
import json
from vision_module.cw_minimap import DEFAULT_MINIMAP_RECT, MAX_MINIMAP_WIDTH, minimap_rect, wide_minimap_dot_scores
from vision_module.roi_manager import attack_box_bounds
from vision_module.standalone_role import LOST_STATIONARY_S_MAX_AGE, STATIONARY_WORLD_ESTIMATE_MAX_AGE

# 修复：GBK 控制台下 print 含 emoji（✅❌）会抛 UnicodeEncodeError 导致启动崩溃，
# 统一把 stdout/stderr 切到 UTF-8（errors=replace 兜底），中文/emoji 日志都能正常输出。
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 独立视觉模块：模块代码在 vision_module/，UI嵌入主窗口，不创建第二个识别顶层窗口
try:
    from vision_module.vision_panel import VisionPanel
except Exception:
    VisionPanel = None

# 统一输入后端：本机 = Interception 驱动（唯一本机通道） / 双机 = net。
# ★ 本机 SendInput 通道已删除：驱动不可用时全部空操作 + 报错，绝不回退系统按键。
try:
    from input_driver.input_manager import InputManager
except Exception:
    InputManager = None

# HID 盒子（客户自备）：协议内部值只在输入模块里定义一次，主程序直接引用，
# ★ 这样主程序里不会出现第二份协议英文值（界面上只显示中文协议名）。
try:
    from input_driver.hidbox_backend import (PROTO_LABELS as HIDBOX_PROTO_LABELS,
                                             proto_of as hidbox_proto_of,
                                             DEFAULT_PROTO as HIDBOX_DEFAULT_PROTO)
except Exception:
    HIDBOX_PROTO_LABELS = {}
    HIDBOX_DEFAULT_PROTO = ""
    hidbox_proto_of = lambda _v: ""          # noqa: E731

# 协议下拉的界面文案（**只写中文**；后端模块没加载时兜底用这两条）
HIDBOX_PROTO_TEXTS = list(HIDBOX_PROTO_LABELS.values()) or ["标准协议（常用盒子）", "通用文本协议"]

# ★ 2026-10-11：GPT 留下的"首帧竞态排查探针"（YellowDot.detect 里每 2 秒写一次
#   debug_probe.log）。排查已经结束 —— 默认关掉，免得一直写盘。
#   需要再看的时候：在 config.json 里加 "debug_probe": true 即可（见 App.__init__）。
_DEBUG_PROBE = False


# 全局日志配置
def setup_logging():
    logger = logging.getLogger('MapleBot')
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        sh.setFormatter(formatter)
        logger.addHandler(sh)
    return logger

logger = setup_logging()

# C1修复：全局App引用，供心跳线程退出前执行清理（释放按键等）
_APP_INSTANCE = None
# C2修复：线程安全退出标志，心跳连续失败时通知主线程执行完整清理
_KAMI_EXIT_FLAG = threading.Event()

def _set_app_instance(app):
    global _APP_INSTANCE
    _APP_INSTANCE = app

def _release_all_keys():
    """C1修复：心跳退出前强制释放所有按键，防止角色永久卡住"""
    global _APP_INSTANCE
    if _APP_INSTANCE is None:
        return
    try:
        _APP_INSTANCE.bot.kc.release_all()
    except Exception:
        pass
    try:
        _APP_INSTANCE.bot.kc.stop_writer()
    except Exception:
        pass
    try:
        _im = getattr(_APP_INSTANCE.bot.kc, "_im", None)
        if _im is not None and hasattr(_im, "close"):
            _im.close()
    except Exception:
        pass
    # M3修复：stop_writer() 已 join 写线程并同步排空队列，无需额外 sleep 阻塞心跳线程

try: ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    logger.exception("SetProcessDPIAware 失败")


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

class ModernButton(tk.Canvas):
    def __init__(self, master, text="", command=None, bg_color=Theme.ACCENT,
                 fg_color=Theme.BG, font=("Microsoft YaHei UI", 10, "bold"),
                 radius=6, padx=16, pady=7, **kw):
        parent_bg = kw.pop("parent_bg", Theme.BG)
        super().__init__(master, bg=parent_bg, highlightbackground=parent_bg,
                         highlightcolor=Theme.ACCENT, highlightthickness=1, bd=0,
                         takefocus=True, **kw)
        self.command = command
        self.radius = radius
        self.fg = fg_color
        self.font = font
        self._padx = padx
        self.base = bg_color
        self._pressing = False
        self._armed = False   # 按下即武装：拖动/移出不清除，避免第一次点击被吞
        self._hovering = False
        self._enabled = True
        self.text = text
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
        self.bind("<KeyRelease-Return>", self._invoke)
        self.bind("<KeyRelease-space>", self._invoke)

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

    def set_enabled(self, on=True):
        self.configure(state="normal" if on else "disabled")

    def set_text(self, text):
        """改按钮文字（按新文字重排宽度）。"""
        try:
            self.text = str(text)
            tmp = tk.Label(self, text=self.text, font=self.font)
            tmp.update_idletasks()
            w = tmp.winfo_reqwidth() + self._padx * 2
            tmp.destroy()
            self.config(width=w)
        except Exception:
            pass
        try:
            self._draw()
        except Exception:
            pass

    def _draw(self, e=None):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 5 or h < 5: return
        if not self._enabled:
            color = Theme.INSET
            text_color = Theme.TEXT2
        elif self._pressing:
            color = self._darken(self.base, 0.13)
            text_color = self._contrasting_text(color)
        elif self._hovering:
            color = self._lighten(self.base, 0.12)
            text_color = self._contrasting_text(color)
        else:
            color = self.base
            text_color = self._contrasting_text(color)
        self._round_rect(1, 1, w-1, h-1, self.radius, fill=color, outline="")
        self.create_text(w/2, h/2, text=self.text, fill=text_color, font=self.font)

    def _contrasting_text(self, background):
        def luminance(color):
            channels = (value / 65535 for value in self.winfo_rgb(color))
            rgb = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
                   for value in channels]
            return sum(value * weight for value, weight in zip(rgb, (0.2126, 0.7152, 0.0722)))

        bg_lum = luminance(background)
        fg_lum = luminance(self.fg)
        if (max(bg_lum, fg_lum) + 0.05) / (min(bg_lum, fg_lum) + 0.05) >= 4.5:
            return self.fg
        return "#000000" if bg_lum >= 0.18 else "#FFFFFF"

    def _on_leave(self, e):
        # 只清视觉按下态，不清武装态（Tk按下后有隐式抓取，release仍会回到本控件）
        self._hovering = False; self._pressing = False; self._draw()
        self.config(cursor="")
    def _on_enter(self, e):
        self._hovering = True
        if self._enabled:
            if self._armed: self._pressing = True
            self._draw()
        self.config(cursor="hand2" if self._enabled else "")
    def _on_press(self, e):
        if self._enabled:
            self._pressing = True; self._armed = True; self._draw()

    def _invoke(self, _event=None):
        if self._enabled and self.command:
            self.command()
        return "break"

    def _on_release(self, e):
        armed = self._armed
        self._pressing = False; self._armed = False; self._draw()
        # 释放点仍在控件范围内才算一次有效点击（按下去拖很远再松开视为取消）
        inside = True
        try:
            w, h = self.winfo_width(), self.winfo_height()
            inside = (-2 <= e.x <= w + 2) and (-2 <= e.y <= h + 2)
        except Exception:
            inside = True
        if armed and inside:
            self._invoke()

    def configure(self, **kw):
        need_redraw = False
        if "state" in kw:
            self._enabled = kw.pop("state") != "disabled"
            kw["takefocus"] = self._enabled
            kw["cursor"] = "hand2" if self._enabled else ""
            need_redraw = True
        if "text" in kw:
            self.text = kw.pop("text")
            need_redraw = True
        if need_redraw:
            self._draw()
        if kw:
            super().configure(**kw)
    config = configure

KEY_LIST = [
    "`", "a","b","c","d","e","f","g","h","i","j","k","l","m",
    "n","o","p","q","r","s","t","u","v","w","x","y","z",
    "f1","f2","f3","f4","f5","f6","f7","f8","f9","f10","f11","f12",
    "alt","shift","ctrl","enter","esc","space","left","right","up","down",
    "ins","del","home","end","pgup","pgdn"
]
POTION_HOTKEYS = ("关闭", "Ctrl+F6", "Ctrl+F7", "Ctrl+F8", "Ctrl+F9", "Ctrl+F10", "Ctrl+F11", "Ctrl+F12")
DEFAULT_POTION_HOTKEY = "Ctrl+F8"

def apply_dark_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TCombobox",
        fieldbackground=Theme.INSET, foreground=Theme.TEXT,
        background=Theme.SURFACE, bordercolor=Theme.BORDER,
        lightcolor=Theme.BORDER, darkcolor=Theme.BORDER,
        arrowcolor=Theme.TEXT2, padding=(7, 4))
    style.map("TCombobox",
        fieldbackground=[("disabled", Theme.PANEL), ("readonly", Theme.INSET)],
        selectbackground=[("readonly", Theme.ACCENT_BG)],
        selectforeground=[("readonly", Theme.TEXT)],
        foreground=[("disabled", Theme.TEXT2)],
        bordercolor=[("focus", Theme.ACCENT)],
        lightcolor=[("focus", Theme.ACCENT)],
        darkcolor=[("focus", Theme.ACCENT)])
    root.option_add("*TCombobox*Listbox.background", Theme.INSET)
    root.option_add("*TCombobox*Listbox.foreground", Theme.TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", Theme.ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", Theme.BG)

def _wheel_guard(cmb, _event):
    """列表收起时避免误用滚轮改值。"""
    try:
        dropdown = cmb.tk.call("ttk::combobox::PopdownWindow", cmb)
        if dropdown and cmb.tk.call("winfo", "ismapped", dropdown):
            return None
    except tk.TclError:
        pass
    return "break"


class CyberDropdown(tk.Frame):
    def enable(self, on=True):
        """可用/变暗（双机时「预览帧率」跟着游戏窗口走）。"""
        try:
            self.cmb.configure(state=("readonly" if on else "disabled"))
        except Exception:
            pass
    def __init__(self, master, variable, values, width=8, state="readonly", command=None, **kwargs):
        super().__init__(master, bg=Theme.BG, **kwargs)
        self.var = variable
        self.cmb = ttk.Combobox(self, textvariable=variable, values=values,
                                state=state, width=width, font=("Microsoft YaHei UI", 10))
        self.cmb.pack(fill="both", expand=True)
        # ★ 滚轮守卫：没打开时不吃滚轮（详见 _wheel_guard 注释）
        try:
            self.cmb.bind("<MouseWheel>", lambda e: _wheel_guard(self.cmb, e), add="+")
        except Exception:
            pass
        # ★ 选中立刻回调。画面来源那种下拉框必须"选了就生效"：
        #   以前没有回调，改完什么都不发生，要等点「开始」才应用 ——
        #   结果"先选双机、再改回单机"时脚本不会去连本机窗口（用户实测只能重启）。
        #   变量在这一刻已经更新，所以回调里直接读 variable.get() 就是新选项。
        if command is not None:
            self.cmb.bind("<<ComboboxSelected>>", lambda _e: command(variable.get()))
        # ★★★ 2026-10-13（用户反馈：站桩模式一开，识别**功能**确实关了，但「视觉识别」
        #   下拉框没跟着切换）：ttk.Combobox 在 readonly 状态下，程序里改 textvariable
        #   有时不会刷新显示。这里给变量挂一道 trace，变量一变就把显示同步过去 ——
        #   一次修好所有 CyberDropdown（画面来源/职业/攻击方向/服务器…全都受益）。
        try:
            self._sync_show = lambda *a: self._sync_display()
            self.var.trace_add("write", self._sync_show)
            self._sync_display()
        except Exception:
            pass

    def _sync_display(self):
        """把变量的当前值同步到下拉框的显示上（程序改 var 时也一定看得出变化）。"""
        try:
            v = self.var.get()
            if str(self.cmb.get()) != str(v):
                self.cmb.set(v)
        except Exception:
            pass
    @property
    def lbl(self): return self.cmb
    @property
    def arrow(self): return self.cmb
    def set_values(self, values):
        self.cmb['values'] = values


class KeyBindingButton(tk.Button):
    _MODIFIERS = {"control_l": "ctrl", "control_r": "rctrl", "shift_l": "shift", "shift_r": "rshift",
                  "alt_l": "alt", "alt_r": "ralt"}
    _OWN_MODIFIER = {"ctrl": 4, "rctrl": 4, "shift": 1, "rshift": 1, "alt": 0x20088, "ralt": 0x2008C}
    _KEYPAD = {f"kp_{symbol}": f"numpad{i}" for i, navigation in enumerate(
        ("insert", "end", "down", "next", "left", "begin", "right", "home", "up", "prior"))
        for symbol in (i, navigation)}
    _KEYPAD.update({"kp_enter": "numpadenter", "kp_decimal": "numpaddot", "kp_delete": "numpaddot",
                    "kp_add": "numpadadd", "kp_subtract": "numpadsub", "kp_multiply": "numpadmul",
                    "kp_divide": "numpaddiv", "kp_page_down": "numpad3", "kp_page_up": "numpad9"})
    _WINDOWS_VK = {0x60 + i: f"numpad{i}" for i in range(10)}
    _WINDOWS_VK.update({0x6A: "numpadmul", 0x6B: "numpadadd", 0x6C: "numpaddot", 0x6D: "numpadsub",
                        0x6E: "numpaddot", 0x6F: "numpaddiv", 0xA0: "shift", 0xA1: "rshift",
                        0xA2: "ctrl", 0xA3: "rctrl", 0xA4: "alt", 0xA5: "ralt"})
    _KEYSYM = {"return": "enter", "escape": "esc", "insert": "ins", "delete": "del",
               "prior": "pgup", "next": "pgdn", "page_up": "pgup", "page_down": "pgdn",
               "grave": "`", "minus": "-", "equal": "=", "bracketleft": "[", "bracketright": "]",
               "backslash": "\\", "semicolon": ";", "apostrophe": "'", "comma": ",",
               "period": ".", "slash": "/", "control": "ctrl", "option": "alt", "caps_lock": "capslock",
               "num_lock": "numlock", "scroll_lock": "scrolllock", "print": "printscreen",
               "alt_graph": "ralt", "iso_level3_shift": "ralt", "lctrl": "ctrl", "lalt": "alt", "lshift": "shift",
               **_MODIFIERS, **_KEYPAD}
    _SINGLE_KEYS = set(KEY_LIST) | set("0123456789-=[]\\;'`,./") | set(_KEYSYM.values()) | {"tab", "backspace", "pause"}
    _MODIFIER_MASK = 0x0001 | 0x0004 | 0x0008 | 0x0080 | 0x20000

    def __init__(self, master, variable, *, width=9, shortcut=False, on_change=None):
        self.variable = variable
        self._text = tk.StringVar(master)
        self._shortcut = shortcut
        self._on_change = on_change
        self._recording = False
        self._pending = None
        self._activation = None
        self._on_cancel = None
        super().__init__(master, textvariable=self._text, command=self._toggle_capture, width=width,
                         bg=Theme.INSET, fg=Theme.TEXT, activebackground=Theme.SURFACE,
                         activeforeground=Theme.TEXT, disabledforeground=Theme.TEXT2,
                         font=("Microsoft YaHei UI", 10), anchor="w", padx=7, pady=4,
                         bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=Theme.BORDER, highlightcolor=Theme.ACCENT, takefocus=True)
        self._windows_keys = self.tk.call("tk", "windowingsystem") == "win32"
        self._trace = self.variable.trace_add("write", self._sync_display)
        self._sync_display()
        self.bind("<KeyPress>", self._capture_press)
        self.bind("<KeyRelease>", self._capture_release)
        self.bind("<Button-3>", self._edit_key_name)
        self.bind("<FocusOut>", self._cancel)
        self.bind("<Unmap>", self._cancel)
        self.bind("<Destroy>", self._on_destroy)

    def _sync_display(self, *_args):
        if not self._recording:
            self._text.set(self.variable.get() or "点击录入")

    def set_enabled(self, enabled):
        if not enabled:
            self._cancel()
        self.configure(state="normal" if enabled else "disabled", takefocus=enabled)

    def record(self, on_cancel=None):
        if str(self.cget("state")) == "disabled":
            return
        self._recording, self._on_cancel = True, on_cancel
        self._pending = None
        self._text.set("按 Ctrl+F6–F12" if self._shortcut else "请按键…")
        self.configure(bg=Theme.ACCENT_BG)
        self.focus_set()

    def _toggle_capture(self):
        if self._recording:
            self._edit_key_name()
        else:
            self.record()

    def _typed_key(self, text):
        name = text.strip().lower()
        if self._shortcut:
            if name in ("delete", "del", "off", "关闭"):
                return "关闭"
            return next((key for key in POTION_HOTKEYS if key.lower() == name.replace(" ", "")), None)
        name = self._KEYSYM.get(name, name)
        return name if name in self._SINGLE_KEYS else None

    def _save_binding(self, key):
        self.variable.set(key)
        if self._on_change is not None:
            self._on_change()

    def _edit_key_name(self, _event=None):
        if str(self.cget("state")) == "disabled":
            return "break"
        from tkinter import simpledialog

        on_cancel = self._on_cancel
        self._finish()
        value = self.variable.get()
        hint = ("输入 Ctrl+F6 至 Ctrl+F12，或输入 关闭。" if self._shortcut
                else "输入键名，如 a、shift、f1 或 numpad1。")
        prompt = hint
        while True:
            value = simpledialog.askstring("输入键名", prompt, initialvalue=value, parent=self.winfo_toplevel())
            if value is None:
                if on_cancel is not None:
                    on_cancel()
                return "break"
            key = self._typed_key(value)
            if key is not None:
                self._save_binding(key)
                return "break"
            prompt = "这个键名不支持。\n" + hint

    def _finish(self):
        self._recording = False
        self._pending = None
        self._activation = None
        self._on_cancel = None
        self.configure(bg=Theme.INSET)
        self._sync_display()

    def _cancel(self, _event=None):
        if self._recording:
            callback = self._on_cancel
            self._finish()
            if callback is not None:
                callback()

    def _on_destroy(self, _event):
        self.variable.trace_remove("write", self._trace)

    def _capture_press(self, event):
        symbol = event.keysym.lower()
        if not self._recording:
            if symbol == "f2" and not event.state & self._MODIFIER_MASK:
                return self._edit_key_name()
            if symbol in ("return", "space") and str(self.cget("state")) != "disabled":
                self.record()
                self._activation = symbol
                return "break"
            return None
        if symbol == self._activation:
            return "break"

        modifiers = event.state & self._MODIFIER_MASK
        keycode = getattr(event, "keycode", None)
        key = self._KEYSYM.get(symbol, symbol)
        if symbol == "escape" and not modifiers:
            self._pending = (symbol, keycode, None)
            return "break"
        if self._shortcut:
            if symbol in self._MODIFIERS:
                self._pending = None
                return "break"
            key = f"Ctrl+{symbol.upper()}" if modifiers == 4 else ""
            if symbol == "delete" and not modifiers:
                key = "关闭"
            allowed = key in POTION_HOTKEYS
        else:
            if self._windows_keys:
                key = self._WINDOWS_VK.get(keycode, key)
            own_modifier = self._OWN_MODIFIER.get(key, 0)
            single_key = modifiers & ~own_modifier == 0
            bind_escape = symbol == "escape" and modifiers == 1
            allowed = key in self._SINGLE_KEYS and (single_key or bind_escape)
        self._pending = (symbol, keycode, key) if allowed else None
        if not allowed:
            self._text.set("按 Ctrl+F6–F12" if self._shortcut else ("请按单键" if modifiers else "右键输入"))
        return "break"

    def _capture_release(self, event):
        if not self._recording:
            return None
        symbol = event.keysym.lower()
        if symbol == self._activation:
            self._activation = None
        keycode = getattr(event, "keycode", None)
        if self._pending and (keycode and keycode == self._pending[1] or symbol != "??" and symbol == self._pending[0]):
            key = self._pending[2]
            if key is None:
                self._cancel()
            else:
                self._finish()
                self._save_binding(key)
        return "break"


# ================================================================
# 卡密通验证模块 (精简版)
# ================================================================
import datetime, hashlib, hmac, base64, urllib.request, urllib.parse, ssl, gzip, zlib, uuid
import random as _random_mod

class KamiConfig:
    USER_ID = os.environ.get("HALCYON_LICENSE_USER_ID", "").strip()
    APP_NAME = "a"
    SIGN_KEY = os.environ.get("HALCYON_LICENSE_SIGN_KEY", "")
    TIMESTAMP_MAX_DIFF = 120
    ENABLE_CACHE = True
    DEBUG_MODE = False
    GUI_TITLE = "Halcyon"      # 验证窗口标题
    CLIENT_VERSION = "3.92"          # ★ 客户端版本号（要和卡密后台「版本管理」一致）
    ENFORCE_VERSION = True           # True = 低于后台版本号就拒绝运行（强制更新）
    GUI_WIDTH = 420
    GUI_HEIGHT = 330
    REQUEST_TIMEOUT = 20
    MAX_RETRIES = 3
    VERIFY_COOLDOWN = 50
    # ★ 2026-10-17（用户要求：别太频繁，不然可能被封号）：
    #   本地**全局**限流 —— 距上次访问卡密服务器不足这么多秒，直接不发请求。
    #   拦在 _kami_urlopen（所有卡密请求的唯一出口），所以启动验证、版本检查、
    #   心跳、自助解绑全都受这一条约束，不会出现"同一次启动里几个路径叠着打"。
    #   注意：_kami_urlopen 内部的失败重试不受这条限制（那是同一次逻辑请求的重连），
    #   否则网络抖一下就得等 50 秒。
    MIN_REQUEST_INTERVAL = 50
    HEARTBEAT_INTERVAL = 60
    HEARTBEAT_INITIAL_DELAY = 60
    MAX_HEARTBEAT_FAILS = 10
    # C1修复：域名与API路径用字节混淆，防止打包后 strings 直接提取
    # ★ 域名候选表：按顺序探测，第一个能通的就用。
    #   用户要求首选 授权服务域名，其余作为备用。
    _DOMAIN_PRIMARY = os.environ.get("HALCYON_LICENSE_DOMAIN", "").strip()
    _DOMAIN_LIST = (_DOMAIN_PRIMARY,)
    _DOMAIN_MAIN = _DOMAIN_PRIMARY                       # 首选（兼容旧引用）
    _DOMAIN_FALLBACK = _DOMAIN_PRIMARY
    _PING_PATH = os.environ.get("HALCYON_LICENSE_PING_PATH", "")
    _API_PATH = os.environ.get("HALCYON_LICENSE_API_PATH", "")
    _CHECK_PHP = os.environ.get("HALCYON_LICENSE_CHECK_PATH", "")

_KAMI_DOMAIN = None

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Cache-Control": "no-cache",
    # ★ 2026-10-06（对接服务端新版）：声明客户端支持 RSA 非对称签名，
    #   服务端据此在响应体尾部附加 `|alg=RS256|rsa=<b64>`。
    #   老客户端不带这个头，服务端返回与原版逐字节一致，互不影响（可平滑升级）。
    "X-Kami-SigVer": "2",
}


def _kami_log(msg):
    if KamiConfig.DEBUG_MODE:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}")


def _kami_get_utc_timestamp():
    try:
        return int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    except AttributeError:
        return int((datetime.datetime.utcnow() - datetime.datetime(1970, 1, 1)).total_seconds())


def _kami_probe_domain():
    """按顺序探测域名，第一个能通的就用（首选 授权服务域名，其余备选）。

    ★ 改成列表循环的原因：以前只有"主 + 一个备用"两个，主域名一挂就只能退到
      那唯一一个备用；现在可以放多个备选，按顺序试，谁通就用谁。
      探测结果会缓存（_KAMI_DOMAIN），一次运行只探一次。
    """
    global _KAMI_DOMAIN
    if _KAMI_DOMAIN is not None:
        return _KAMI_DOMAIN
    cands = tuple(getattr(KamiConfig, "_DOMAIN_LIST", ()) or ()) or \
        (KamiConfig._DOMAIN_MAIN, KamiConfig._DOMAIN_FALLBACK)
    for d in cands:
        for _ in range(2):          # 每个域名试两次，抖动时给一次重试机会
            try:
                req = urllib.request.Request(f"https://{d}{KamiConfig._PING_PATH}")
                for k, v in _BROWSER_HEADERS.items():
                    req.add_header(k, v)
                ctx = ssl.create_default_context()
                with urllib.request.urlopen(req, timeout=5, context=ctx) as r:
                    if r.read().decode().strip() == "ok":
                        _KAMI_DOMAIN = d
                        _kami_log(f"域名探测通过: {_KAMI_DOMAIN}")
                        return _KAMI_DOMAIN
            except Exception:
                pass
    # 全都不通也先用首选，让后面的请求自己报错（至少错误信息指向首选域名）
    _KAMI_DOMAIN = cands[0]
    _kami_log(f"域名探测全部失败，仍使用首选: {_KAMI_DOMAIN}")
    return _KAMI_DOMAIN


class _KamiThrottled(Exception):
    """本地限流：距上次访问卡密服务器不足 MIN_REQUEST_INTERVAL 秒。

    ★ 这是**本地**判断，压根没发请求，所以服务端不会因此记一次访问。
      调用方要把它和"真的被服务端拒绝"区分开：
        · 心跳遇到它 -> 跳过这一轮，**不能**计入 fail_count（否则会被误判成
          连续失败而把用户踢下线）
        · 手动验证遇到它 -> 给用户一句明确的"请 X 秒后再试"
    """

    def __init__(self, wait_s):
        super().__init__("本地限流，还需等待 %.0f 秒" % (wait_s,))
        self.wait_s = float(wait_s)


# 上一次真正发起卡密请求的时间（进程级；重启后归零 —— 跨重启的重复验证
# 由服务端自己的 too_frequent 兜着，本地不再持久化，免得启动被自己的文件挡住）
_KAMI_LAST_REQ = {"ts": 0.0}

# 版本检查的"顺风车"额度：每个进程只放行一次（见 _kami_urlopen 的 bypass_throttle）
_KAMI_BURST = {"left": 1}


def _kami_min_interval():
    try:
        return max(0.0, float(getattr(KamiConfig, "MIN_REQUEST_INTERVAL", 50)))
    except Exception:
        return 50.0


def _kami_throttle_left():
    """还要等多少秒才能发下一个请求；0 表示可以发。"""
    last = _KAMI_LAST_REQ.get("ts") or 0.0
    if last <= 0:
        return 0.0
    return max(0.0, _kami_min_interval() - (time.time() - last))


def _kami_throttle_touch():
    _KAMI_LAST_REQ["ts"] = time.time()


def _kami_urlopen(url, timeout=None, max_retries=None, bypass_throttle=False):
    """返回 (data, xsign2) 元组；成功时 data 为 bytes、xsign2 为响应头值，失败时 data=None、xsign2=''。

    ★ 2026-10-17：进门前先过**全局限流**（见 KamiConfig.MIN_REQUEST_INTERVAL）。
      限流命中时抛 _KamiThrottled —— 调用方必须区别对待（见该类注释）。
      一进函数就打时间戳：**不管这次成功还是失败都算一次访问**，宁可保守。

    ★ bypass_throttle：只给"版本检查"用，而且**每个进程只放行一次**。
      原因：_do_verify 的顺序是"先验证卡密、再查版本"，版本检查必然落在
      50 秒窗口里；如果它也一律被限流，**强制更新检查就永远不会生效**。
      放行一次的总量上限是 2 个请求（登录那一下），稳态仍然是 50 秒 1 个。
      域名探测（_kami_probe_domain）走的是它自己的 urlopen、每进程只探一次，
      不占这里的额度。
    """
    if bypass_throttle and _KAMI_BURST.get("left", 0) > 0:
        _KAMI_BURST["left"] = _KAMI_BURST.get("left", 0) - 1
        _kami_log("本地限流：本次为版本检查放行一次（每进程仅一次）")
    else:
        _wait = _kami_throttle_left()
        if _wait > 0:
            _kami_log("本地限流：距上次请求不足 %.0f 秒，本次不发（还需 %.0f 秒）"
                      % (_kami_min_interval(), _wait))
            raise _KamiThrottled(_wait)
    _kami_throttle_touch()
    timeout = timeout or KamiConfig.REQUEST_TIMEOUT
    max_retries = max_retries or KamiConfig.MAX_RETRIES
    _kami_log(f"请求: {url[:100]}...")
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url)
            for k, v in _BROWSER_HEADERS.items():
                req.add_header(k, v)
            time.sleep(_random_mod.uniform(0.1, 0.5))
            ctx = ssl.create_default_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = resp.read()
                xs = resp.headers.get('X-Sign2', '')
                ce = resp.headers.get('Content-Encoding', '')
                if 'gzip' in ce:
                    data = gzip.decompress(data)
                elif 'deflate' in ce:
                    try:
                        data = zlib.decompress(data)
                    except zlib.error:
                        data = zlib.decompress(data, -15)  # M2修复：raw deflate 兼容
                _kami_log(f"响应: {len(data)} bytes")
                return data, xs  # M8修复：返回局部 xsign2，消除全局共享竞态
        except Exception as e:
            _kami_log(f"请求失败 ({attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return None, ''


def _kami_get_machine_code():
    try:
        mac = uuid.UUID(int=uuid.getnode()).hex[-12:].upper()
        return mac + "MAC"
    except Exception:
        return "FFFFFFFFFFFFMAC"


# 上一次验签失败的原因（给界面提示用）。
#   code  : no_sign / sign_mismatch / ts_missing / ts_bad / ts_skew
#   detail: 人类可读的补充（比如"相差 480 秒"）
_KAMI_VERIFY_FAIL = {"code": "", "detail": ""}


# ================================================================
# ★★ 2026-10-06（用户要求：服务端已换成 RSA-2048 非对称签名，改用新对接）
#
#   旧方案（对称）：本地 = MD5(正文 + 客户端内置 SIGN_KEY)，和服务器返回的 sign 比。
#     致命弱点：SIGN_KEY 必须内置于客户端 —— 谁把它从 exe 里挖出来，谁就能伪造一份
#     "ok|…" 响应（改 hosts / 挂代理指向自己的服务器都行），客户端根本分辨不出。
#     X-Sign2 头也是同一把对称密钥的另一种传法，安全性等价，不是加固。
#
#   新方案（非对称，本段实现）：客户端只内置**公钥**；服务端用私钥对
#     `用户ID|应用名|卡密|正文` 签名，客户端用公钥验签。
#     · 没有服务端私钥就伪造不出签名 -> 伪造/篡改/中间人都过不了；
#     · 签名绑定 用户ID+应用名+卡密 -> 一份合法响应不能跨应用/跨卡密重放；
#     · 签名随正文同体传输（`|rsa=`），删掉即校验失败，绕不过去；
#     · RSA-2048 / PKCS#1 v1.5 / SHA-256，纯标准库实现，无第三方依赖。
#   对接文档：项目根目录 `Python验证模块RSA-2048非对称签名.py`（服务端提供）。
#   注意：本文件里**不要再放任何私钥**，公钥可以公开。
# ================================================================
_KAMI_PUBKEY_N_HEX = (
    "9995177280ab699f1a4951dfeb8e0986913faa83bdd8bee3b64ff61ebf9b5738"
    "86544220aad92761e0f25aace25fbf8ea5729a67c3a2db652413bbeeb51cc1ede"
    "1bd3ff70211cb926e3bfb91d57581760173c01605cbccc16d555907d4711019df"
    "d5873acc50d6c20d158b47a129a4daba7c03fd649a368108dae61907d8d48da"
    "aa89fb667716d14ab0af39947b79f69d9d95b5a98cf91cc46cb5cd449d2756ac"
    "76b58bf6491ebddbdaccc24c31f969bd97d416de153d2f91e30c4678f717fbbad"
    "8ff8d6b11290ade2a9e24e90df5a6ffcd0cdb70516ed1aa82c38f6ef908f931"
    "5774a1d975d81af2f41e7b9ac6c4db0431e87bd031de59e3b11b401a9314c4f"
)
_KAMI_PUBKEY_E_HEX = "010001"
# DigestInfo 前缀（SHA-256 的 ASN.1 头），PKCS#1 v1.5 校验用
_KAMI_SHA256_DIGESTINFO_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


def _kami_consttime_eq(a, b):
    """常数时间比较（避免用 == 比较签名时泄露信息）。"""
    if len(a) != len(b):
        return False
    _r = 0
    for _x, _y in zip(a, b):
        _r |= _x ^ _y
    return _r == 0


def _kami_rsa_verify_sha256(message, signature):
    """RSA-2048 / PKCS#1 v1.5 / SHA-256 验签（纯标准库，无第三方依赖）。

    只做一件事：用内置公钥把签名"还原"成 EM，再检查它是不是规范的
      EM = 0x00 || 0x01 || PS(0xFF…) || 0x00 || DigestInfo(SHA-256(message))
    （长度、m<n、PS 至少 8 字节都要检查），任何一步不符就判失败。
    """
    try:
        _n = int(_KAMI_PUBKEY_N_HEX, 16)
        _e = int(_KAMI_PUBKEY_E_HEX, 16)
    except Exception:
        return False
    _k = (_n.bit_length() + 7) // 8
    if len(signature) != _k:
        return False
    _m = int.from_bytes(signature, "big")
    if _m >= _n:
        return False
    _em = pow(_m, _e, _n).to_bytes(_k, "big")
    if _em[0] != 0 or _em[1] != 1:
        return False
    _sep = _em.find(b"\x00", 2)
    if _sep < 10:          # PS 至少 8 字节
        return False
    _expected = _KAMI_SHA256_DIGESTINFO_PREFIX + hashlib.sha256(message).digest()
    return _kami_consttime_eq(_em[_sep + 1:], _expected)


def _kami_extract_rsa_from_body(tail):
    """从响应尾部 `|sign=<md5>|alg=RS256|rsa=<b64>` 里取出 RSA 签名。

    签名和正文同体传输（不依赖 HTTP 头），所以删掉/截断都会导致验签失败，绕不过去。
    """
    _marker = "|rsa="
    _i = tail.find(_marker)
    if _i == -1:
        return ""
    return tail[_i + len(_marker):].strip()


def _kami_fail_hint():
    """把"验签失败"翻译成用户能照着做的提示。

    以前三种完全不同的失败原因统一显示「签名校验失败」，用户看不懂，
    排查只能靠日志（而 DEBUG_MODE 默认是关的、打包后又没有控制台）。
    实测结论（2026-09-26）：客户端对返回做三件事 ——
      ① 找 |sign=   ② 用内置密钥核对 MD5   ③ 比对服务器时间戳（允许 ±120 秒）
    任何一步不过都会走到这里，但原因和三者的处理办法完全不同：
      · 没有签名   -> 收到的根本不是卡密服务器的响应（拦截/劫持/连错服务器）
      · 签名不匹配 -> 响应内容被改写过（安全软件 HTTPS 扫描、公司网关）
      · 时间戳超限 -> 客户机系统时间不准（这条最常见，也最容易自己修）
    """
    code = str(_KAMI_VERIFY_FAIL.get("code") or "")
    detail = str(_KAMI_VERIFY_FAIL.get("detail") or "")
    if code == "no_sign":
        return ("网络返回异常：收到的不是卡密服务器的响应。\n"
                "请关闭安全软件的「网页/HTTPS 扫描」，或换网络（手机热点）后重试。")
    if code == "no_rsa":
        return ("服务器没有返回非对称签名：可能连到了旧服务器，或响应被拦截改写。\n"
                "请换网络（手机热点）后重试；仍不行请联系客服确认服务端已升级。")
    if code == "rsa_bad":
        return ("响应签名校验失败：返回内容被改写过，或不属于本用户/应用/卡密。\n"
                "请关闭安全软件/加速器的「网页/HTTPS 扫描」，或换网络后重试。")
    if code == "sign_mismatch":
        return ("响应校验不匹配：返回内容被改写过。\n"
                "请关闭安全软件/加速器/公司网关的网页防护，或换网络后重试。")
    if code in ("ts_missing", "ts_bad"):
        return ("服务器返回格式异常（可能被拦截改写）。\n"
                "请换网络后重试；仍不行请联系客服。")
    if code == "ts_skew":
        return ("系统时间不准：本机与服务器相差 %s 秒。\n"
                "请右键任务栏时间 -> 调整日期/时间 -> 打开「自动设置时间」"
                "并点「立即同步」，然后重试。" % (detail or "很多"))
    return "签名校验失败"


def _kami_verify_response(raw_body, xsign2_header="", sign_key=None, card=""):
    """校验服务器返回，返回业务正文（失败返回 ""）。

    ★★ 2026-10-06（用户要求：服务端已换成 RSA-2048 非对称签名，改用新对接）：
      **只认 RSA 签名**。旧版是 MD5(正文 + 客户端内置 SIGN_KEY) —— 密钥必须内置在
      客户端里，谁挖出来谁就能伪造一份 "ok|…" 响应（改 hosts / 挂代理指向自己的
      服务器都行），客户端分辨不出。现在客户端只有**公钥**，没有服务端私钥就伪造
      不出签名；签名还绑定了 用户ID|应用名|卡密|正文，跨应用/跨卡密重放也会失败。
      · 服务端没给 RSA 签名 -> 直接拒绝（**不再退回 MD5**，否则等于留后门）。
      · xsign2_header / sign_key 参数保留只为兼容老调用点，已经不参与判定。
    """
    _KAMI_VERIFY_FAIL["code"] = ""
    _KAMI_VERIFY_FAIL["detail"] = ""
    pos = raw_body.find("|sign=")
    if pos == -1:
        _kami_log("签名验证失败: 返回数据缺少签名")
        _KAMI_VERIFY_FAIL["code"] = "no_sign"
        return ""
    body = raw_body[:pos]          # {业务数据}|{时间戳}
    tail = raw_body[pos:]          # |sign=<md5>|alg=RS256|rsa=<b64>
    last_pipe = body.rfind("|")
    if last_pipe == -1:
        _kami_log("时间戳验证失败: 缺少时间戳")
        _KAMI_VERIFY_FAIL["code"] = "ts_missing"
        return ""
    ts_str = body[last_pipe + 1:]
    if not ts_str.isdigit():
        _kami_log("时间戳验证失败: 格式错误")
        _KAMI_VERIFY_FAIL["code"] = "ts_bad"
        return ""
    server_ts = int(ts_str)
    local_ts = _kami_get_utc_timestamp()
    diff = abs(local_ts - server_ts)
    if diff > KamiConfig.TIMESTAMP_MAX_DIFF:
        _kami_log(f"时间戳验证失败: 相差 {diff} 秒")
        _KAMI_VERIFY_FAIL["code"] = "ts_skew"
        _KAMI_VERIFY_FAIL["detail"] = str(diff)
        return ""
    _kami_log(f"时间戳验证通过 (相差 {diff} 秒)")
    # ===== 非对称验签：唯一判据（没有它就直接拒） =====
    _sig_b64 = _kami_extract_rsa_from_body(tail) or ""
    if not _sig_b64:
        _kami_log("响应体里没有 RSA 非对称签名，拒绝（不退回对称 MD5）")
        _KAMI_VERIFY_FAIL["code"] = "no_rsa"
        return ""
    _signed = "%s|%s|%s|%s" % (KamiConfig.USER_ID, KamiConfig.APP_NAME, card, body)
    try:
        _sig = base64.b64decode(_sig_b64)
    except Exception:
        _sig = b""
    if _sig and _kami_rsa_verify_sha256(_signed.encode("utf-8"), _sig):
        _kami_log("RSA-SHA256 非对称签名验证通过")
        return body[:last_pipe]
    _kami_log("RSA 签名验证失败（被篡改/伪造，或不属于本用户/应用/卡密）")
    _KAMI_VERIFY_FAIL["code"] = "rsa_bad"
    return ""


def _kami_parse_remaining(resp):
    if not resp or "|" not in resp:
        return None
    parts = resp.split("|")
    if "bypass" in resp:
        return "验证已关闭"
    if len(parts) >= 2 and parts[1] == "permanent":
        return "永久有效"
    if len(parts) >= 3 and parts[2] == "permanent":
        return "永久有效"
    total_mins = None
    if len(parts) >= 4 and parts[3].isdigit():
        total_mins = int(parts[3])
    elif len(parts) >= 2 and parts[1].isdigit():
        total_mins = int(parts[1]) * 1440
    if total_mins is None:
        return None
    days = total_mins // 1440
    hours = (total_mins % 1440) // 60
    mins = total_mins % 60
    if days > 0:
        result = f"剩余 {days} 天"
        if hours > 0:
            result += f" {hours} 小时"
        if mins > 0:
            result += f" {mins} 分钟"
        return result
    elif hours > 0:
        result = f"剩余 {hours} 小时"
        if mins > 0:
            result += f" {mins} 分钟"
        return result
    else:
        return f"剩余 {mins} 分钟"


def _kami_translate_error(code):
    msg_map = {
        "already_online": "该卡密已在线",
        "online_limit_reached": "在线设备数已满",
        "invalid_card": "卡密无效",
        "expired": "卡密已过期",
        "banned": "卡密已被禁用",
        "device_mismatch": "设备不匹配",
        "missing_params": "参数不完整",
        "too_frequent": "验证过于频繁，请50秒后再试",
        "system_locked": "系统已被管理员锁死",
    }
    return msg_map.get(code, code)


def _kami_cache_path():
    try:
        cache_dir = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), 'KamiCache')
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"{KamiConfig.APP_NAME}.cache")
    except Exception:
        return None


def _kami_cache_key():
    """Derive a machine-specific cache key from machine code (not SIGN_KEY)."""
    mac = _kami_get_machine_code()
    return hashlib.pbkdf2_hmac('sha256', mac.encode('utf-8'), b'kami_cache_v1', 100000)


def _kami_save_cache(card):
    """把卡密记到本机，返回 True/False（调用方可以把「存不上」说出来）。

    ★ 2026-10-06（用户反馈：主程序不记住卡密了）：以前这里**不返回**成败，
      而界面上「记住卡密」默认是**不勾**的（没有缓存时 value=bool(None)=False），
      于是第一次验证不会保存，下次还是没有缓存，复选框又默认不勾，成了死循环，
      用户每次都得重输卡密。现在：复选框默认勾选，并且这里把成败返回出去。
    """
    if not KamiConfig.ENABLE_CACHE:
        return False
    path = _kami_cache_path()
    if not path:
        return False
    try:
        data = f"{card}|{KamiConfig.USER_ID}|{KamiConfig.APP_NAME}".encode('utf-8')
        key = _kami_cache_key()
        encrypted = bytes(b ^ key[i % len(key)] for i, b in enumerate(data))
        h = hmac.new(key, encrypted, hashlib.sha256).digest()
        with open(path, "wb") as f:
            f.write(h + encrypted)
        _kami_log(f"卡密已缓存: {card[:4]}****")
        return True
    except Exception as e:
        _kami_log(f"缓存保存失败: {e}")
        return False


def _kami_clear_cache():
    """删掉本机缓存的卡密。

    ★ 2026-10-06（修"解绑本机"时一起加的）：解绑成功后本机已经用不了这张卡密了，
      缓存还留着的话，下次启动会拿它自动验证 -> 必然失败，用户会以为是脚本坏了。
    """
    try:
        path = _kami_cache_path()
        if path and os.path.exists(path):
            os.remove(path)
            _kami_log("已清除本地卡密缓存")
            return True
    except Exception as e:
        _kami_log(f"清除缓存失败: {e}")
    return False


def _kami_load_cache():
    if not KamiConfig.ENABLE_CACHE:
        return None
    path = _kami_cache_path()
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) < 33:
            _kami_log("缓存格式无效或过旧")
            return None
        key = _kami_cache_key()
        stored_hmac = raw[:32]
        encrypted = raw[32:]
        expected_hmac = hmac.new(key, encrypted, hashlib.sha256).digest()
        if not hmac.compare_digest(stored_hmac, expected_hmac):
            _kami_log("缓存HMAC校验失败，可能被篡改")
            return None
        decrypted = bytes(b ^ key[i % len(key)] for i, b in enumerate(encrypted))
        parts = decrypted.decode("utf-8").split("|")
        if len(parts) >= 3 and len(parts[0]) >= 6 and parts[1] == KamiConfig.USER_ID and parts[2] == KamiConfig.APP_NAME:
            _kami_log("从缓存加载卡密")
            return parts[0]
    except Exception as e:
        _kami_log(f"缓存加载失败: {e}")
    return None


# ============================================================================
# ★ 2026-10-17 防护加固：模型密钥的"下发 / 刷新 / 失效"
#
#   目标流程（服务端就是那个网站后端，PHP 侧）：
#     1) 服务端自己留一把模型主密钥 K（只在服务端，不进客户端）
#     2) 用 K 重新加密所有模型（D:\maple_ai\encrypt_models.py 传 K 重跑）
#     3) 服务端在**卡密验证响应和心跳响应里都**追加 mk=<hex>
#        （可选再给 mk_ttl=<秒>，建议取 3 倍心跳间隔）
#
#   客户端这边：
#     · 心跳调用的就是 kami_verify_card()，所以每次心跳都会顺手刷新密钥和有效期；
#       心跳一停 / 卡密被停，密钥就自然过期 —— 这才是"心跳下发密钥"比
#       "心跳返回一个 OK"强的地方：补掉判断也变不出密钥。
#     · 服务端没给 mk 时，行为跟以前**完全一样**（退回内置密钥），老服务器不受影响。
#     · 只有服务端明确判死卡密时才主动清空内存里的密钥。
# ============================================================================

# 服务端明确判死卡密的错误码 —— 只有这些才清空已下发的模型密钥。
# ★ already_online / too_frequent / online_limit_reached / missing_params /
#   system_locked 都是**临时状态**，绝不能清，否则正常用户会被误伤。
_KAMI_KEY_DEAD_CODES = ("invalid_card", "expired", "banned", "device_mismatch")


def _import_model_crypt():
    """统一入口导入 model_crypt。

    ★ 2026-10-17（行为验证抓出来的真 bug）：**必须优先用包限定导入**
      （vision_module.model_crypt），因为 yolo_detector 用的是
      `from . import model_crypt` —— 两边得是**同一个模块对象**。
      以前这里是 sys.path + `import model_crypt`，会加载出第二个模块对象：
      密钥设进 A、解模型时从 B 读，于是 mk 功能静默失效（模型一直是用内置
      密钥解开的，所以没人发现）。
      model_crypt 内部现在也把密钥状态放进了进程级共享字典，双保险。
    """
    try:
        from vision_module import model_crypt as _mc
        return _mc
    except Exception:
        pass
    import sys as _s
    _vp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_module")
    if _vp not in _s.path:
        _s.path.insert(0, _vp)
    import model_crypt as _mc
    return _mc


def _kami_model_key_fields(biz):
    """从卡密返回的 ok|... 里解析模型密钥相关字段。

        mk=<hex>         模型密钥（明文下发；最弱，能被换机器用）
        mkw=<base64>     **按机器包过的**模型密钥（推荐）：客户端用
                         (机器码 + 卡密) 解包，换台机器就解不开
        mks=<字符串>     包密钥用的盐（可选，服务端和客户端原样按 UTF-8 用）
        mk_ttl=<秒>      这把密钥还能用多久（可选，建议 3 倍心跳间隔）
        mk_exp=<unix秒>  绝对过期时间（可选，优先于 mk_ttl）

    ★ mkw 与 mk 二选一即可；两个都有时 **mkw 优先**。
      为什么推荐 mkw：服务端一旦用机器绑定卡密，明文 mk 会让"绑定"形同虚设 ——
      在绑定机器上抓到一次 mk 就能拿到任意机器上用。包一层之后，
      抓到的那串东西换机器就作废（详见 model_crypt 里那段注释）。

    解析不出来就是 None —— 老服务器不带这些字段照常工作。
    """
    out = {"mk": None, "mkw": None, "mks": "", "ttl": None, "exp": None}
    try:
        for part in str(biz or "").split("|"):
            p = part.strip()
            if p.startswith("mk_ttl=") and len(p) > 7:
                try:
                    out["ttl"] = float(p[7:].strip())
                except Exception:
                    pass
            elif p.startswith("mk_exp=") and len(p) > 7:
                try:
                    out["exp"] = float(p[7:].strip())
                except Exception:
                    pass
            elif p.startswith("mks=") and len(p) > 4:
                out["mks"] = p[4:].strip()
            elif p.startswith("mkw=") and len(p) > 4:
                out["mkw"] = p[4:].strip()
            elif p.startswith("mk=") and len(p) > 3:
                out["mk"] = p[3:].strip()
    except Exception:
        pass
    return out


def _kami_model_key(biz):
    """从卡密返回的 `ok|...` 里取模型解密密钥（没有就返回 None）。

    约定：服务端在 ok 后面追加一段 `mk=<hex>`，例如
        ok|permanent|1|43200|mk=831eae8a960af0166dab9e740ed3fe31...
    ★ 只解析已有响应，**不发起任何新请求** —— 卡密接口有频率限制，
      频繁访问（小于 50 秒）会被封号，所以密钥必须搭验证的顺风车。
    """
    try:
        s = str(biz or "")
        for part in s.split("|"):
            p = part.strip()
            if p.startswith("mk=") and len(p) > 3:
                return p[3:].strip()
    except Exception:
        pass
    return None


def kami_verify_card(card):
    _kami_log(f"验证卡密: {card[:4]}****")
    mac = _kami_get_machine_code()
    t = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    domain = _kami_probe_domain()
    url = f"https://{domain}{KamiConfig._API_PATH}{KamiConfig.USER_ID}/{KamiConfig._CHECK_PHP}"
    params = {"card": card, "mac": mac, "app": KamiConfig.APP_NAME, "heart": "1", "t": t, "_t": int(time.time())}
    full_url = url + "?" + urllib.parse.urlencode(params)
    # M10修复：_kami_urlopen 内部已有重试，外层不再重复循环（原 3×3=9 次降至 3 次）
    try:
        data, xs = _kami_urlopen(full_url)
        if data:
            raw_body = data.decode("utf-8")
            _kami_log(f"原始返回: {raw_body}")
            biz = _kami_verify_response(raw_body, xs, card=card)  # ★ 2026-10-06：RSA 验签要把卡密绑进签名
            if not biz:
                # ★ 不再统一显示"签名校验失败"：把真实原因和对应做法带出来
                #   （三种原因的处理方式完全不同，混在一起用户没法自己解决）
                _hint = _kami_fail_hint()
                _kami_log(f"验签失败 -> {_KAMI_VERIFY_FAIL.get('code')} | {_hint}")
                return {'success': False, 'message': _hint, 'remaining': None,
                        'raw': raw_body, 'card': card,
                        'reason': _KAMI_VERIFY_FAIL.get("code"),
                        'detail': _KAMI_VERIFY_FAIL.get("detail")}
            if "system_locked" in biz:
                return {'success': False, 'message': '系统已被管理员锁死', 'remaining': None, 'raw': raw_body, 'card': card}
            if biz.startswith("ok|") or "bypass" in biz:
                remaining = _kami_parse_remaining(biz)
                # ★ ② 模型密钥：**不额外发任何请求**，只从这次已有的验证返回里顺带取。
                #   服务端只要在 ok 后面多加一段 `mk=<hex>` 即可；
                #   取不到就退回内置密钥，老服务器照常能用。
                #   注意：签到/心跳本身有频率限制（这里 60 秒一次，手动验证 50 秒冷却），
                #   所以绝不能为了拿密钥去额外请求，否则会被判定频繁访问而封号。
                try:
                    _f = _kami_model_key_fields(biz)
                    _mc = _import_model_crypt()
                    _key = None
                    _src = ""
                    if _f["mkw"]:
                        # ★ 推荐方式：按机器包过的密钥，用 (机器码 + 卡密) 解包。
                        #   换台机器/换张卡密都解不开 —— 这样卡密的机器绑定才有意义。
                        _key = _mc.unwrap_key_for_machine(
                            _f["mkw"], _kami_get_machine_code(), card,
                            (_f["mks"] or "").encode("utf-8"))
                        _src = "客户端解包 mkw"
                        if _key is None:
                            _kami_log("⚠ mkw 解包失败（机器码或卡密不匹配？）")
                    elif _f["mk"]:
                        _key = _f["mk"]
                        _src = "明文 mk"
                    if _key:
                        _mc.set_license_key(_key, ttl_s=_f["ttl"], expires_at=_f["exp"])
                        _st = _mc.key_state()
                        _kami_log("已收到服务器下发的模型密钥（%s；%s）"
                                  % (_src,
                                     ("有效期还有约 %.0f 秒" % _st["ttl_left_s"])
                                     if _st.get("ttl_left_s") is not None
                                     else "服务端未指定有效期"))
                    elif _mc.enforce_server_key():
                        # 强制模式下服务端必须每次都带可用密钥；不带就清掉旧的，
                        # 免得一份旧密钥在内存里无限续命。
                        _mc.clear_license_key()
                        _kami_log("⚠ 服务端未下发可用模型密钥（已开启强制模式），旧密钥已清空")
                except Exception as e:
                    _kami_log(f"模型密钥处理失败: {e}")
                return {'success': True, 'message': '验证成功', 'remaining': remaining, 'raw': raw_body, 'card': card}
            if "error|" in biz:
                error_code = biz.split("|")[1] if len(biz.split("|")) > 1 else ""
                # ★ 2026-10-17 防护加固：服务端明确判死卡密 -> 顺手丢掉内存里的模型密钥。
                #   只有 invalid_card / expired / banned / device_mismatch 四个算判死；
                #   already_online / too_frequent 之类的临时状态**不清**，避免误伤。
                if error_code in _KAMI_KEY_DEAD_CODES:
                    try:
                        _import_model_crypt().clear_license_key()
                        _kami_log("卡密已被服务端判死(%s)，已清空模型密钥" % error_code)
                    except Exception:
                        pass
                return {'success': False, 'message': _kami_translate_error(error_code), 'remaining': None, 'raw': raw_body, 'card': card}
            return {'success': False, 'message': biz, 'remaining': None, 'raw': raw_body, 'card': card}
    except _KamiThrottled as _th:
        # ★ 本地限流：没发请求，也**不算被服务端拒绝**。
        #   心跳会据此跳过这一轮（不计 fail_count），手动验证会显示等待秒数。
        _kami_log("本地限流，本次验证未发请求（还需 %.0f 秒）" % _th.wait_s)
        return {'success': False, 'throttled': True, 'wait': int(_th.wait_s) + 1,
                'message': '请求过于频繁，请 %d 秒后再试' % (int(_th.wait_s) + 1),
                'remaining': None, 'raw': None, 'card': card}
    except Exception as e:
        _kami_log(f"验证异常: {e}")
    return {'success': False, 'message': '验证超时或服务器无响应', 'remaining': None, 'raw': None, 'card': card}


def _kami_short_raw(raw, limit=160):
    """给界面用的"服务器原文"摘要。

    ★ 2026-10-17 修复（用户反馈：解绑成功也弹一大段，看起来像失败）：
      原始响应尾部本来就跟着 `|sign=<md5>|alg=RS256|rsa=<几百字符 base64>`，
      把它整段塞进弹窗，正常人只会以为出错了。这里把签名尾巴切掉再截断，
      完整的原文仍然进日志（_kami_log 里已经打了）。
    """
    s = str(raw or "")
    for marker in ("|sign=", "|alg=", "|rsa="):
        i = s.find(marker)
        if i >= 0:
            s = s[:i]
            break
    s = s.strip()
    return s[:limit]


def kami_self_unbind(card):
    """自助解绑：把卡密和本机解绑（服务端会按后台规则扣时长，当前设置是 6 小时）。

    接口：check.php?act=self_unbind&card=卡密&mac=mac&app=a
    返回 {'success': bool, 'message': str, 'raw': str}
    """
    card = (card or "").strip()
    if not card:
        return {'success': False, 'message': '请输入卡密', 'raw': None}
    mac = _kami_get_machine_code()
    domain = _kami_probe_domain()
    url = f"https://{domain}{KamiConfig._API_PATH}{KamiConfig.USER_ID}/{KamiConfig._CHECK_PHP}"
    params = {
        "act": "self_unbind",
        "card": card,
        "mac": mac,
        "app": KamiConfig.APP_NAME,
        "t": datetime.datetime.now().strftime("%Y%m%d%H%M%S"),
        "_t": int(time.time()),
    }
    full_url = url + "?" + urllib.parse.urlencode(params)
    _kami_log(f"自助解绑请求: {full_url}")
    try:
        data, _xs = _kami_urlopen(full_url)
        if not data:
            return {'success': False, 'message': '服务器无响应', 'raw': None}
        raw = data.decode("utf-8", "replace")
        _kami_log(f"解绑返回: {raw}")
        # ★★ 2026-10-06 修了两个 bug：
        #   ① 旧代码用"返回值里有没有 ok / fail / not 这些子串"来判断成败 ——
        #      而响应尾部现在跟着 `|rsa=<几百字符 base64>`，随机字母里**很可能**出现
        #      "fail"/"not"，于是"解绑成功"被误判成失败（时好时坏，正是这类 bug 的样子）。
        #   ② 旧代码**不验签**：任何含 "ok" 的响应都被当成解绑成功。
        #   现在：先按同一套 RSA 规则验签（和卡密验证共用），再严格按格式判定 ——
        #   服务端返回就是 `ok|xxx|<时间戳>|sign=..|alg=RS256|rsa=..`（实测确认）。
        _biz = _kami_verify_response(raw, card=card)
        if not _biz:
            _kami_log(f"解绑响应验签失败 -> {_KAMI_VERIFY_FAIL.get('code')}")
            return {'success': False, 'message': _kami_fail_hint(), 'raw': raw,
                    'reason': _KAMI_VERIFY_FAIL.get("code"),
                    'detail': _KAMI_VERIFY_FAIL.get("detail")}
        _biz = _biz.strip()
        # ★★ 2026-10-17 修复（用户反馈："解绑成功也弹一大段，看起来像失败"）：
        #   根因：_kami_verify_response 会把末尾的**时间戳**剥掉，
        #   所以服务端回 `ok|<时间戳>|sign=..|rsa=..` 时，剩下的业务数据就是
        #   光秃秃的 `ok`（没有竖线）。而旧代码只认 startswith("ok|"),
        #   于是**成功的解绑被判成失败**，还把整段原文弹给用户看。
        #   现在：ok / ok|xxx 都算成功；用户消息一律用干净文案，
        #   绝不把业务原文（可能带 mk= 之类字段）当消息显示。
        _low = _biz.lower()
        if _low == "ok" or _low.startswith("ok|"):
            _tail = _biz[3:].strip() if len(_biz) > 3 else ""
            # 服务端在人话位置给了一句短消息就用它（例如 ok|解绑成功），
            # 否则（带 = 号的字段、带竖线的字段表、太长）一律用固定文案。
            if _tail and "=" not in _tail and "|" not in _tail and len(_tail) <= 40:
                _msg = _tail
            else:
                _msg = "解绑成功"
            # 解绑成功后本机已经用不了这张卡密了 —— 清掉本地缓存，
            # 否则下次启动会拿缓存的卡密自动验证，然后必然失败，用户看不懂。
            try:
                _kami_clear_cache()
                _kami_log("解绑成功，已清除本机缓存的卡密")
            except Exception:
                pass
            return {'success': True, 'message': _msg, 'raw': raw}
        if "error|" in _biz:
            _code = _biz.split("|")[1] if len(_biz.split("|")) > 1 else ""
            return {'success': False, 'message': _kami_translate_error(_code), 'raw': raw}
        if "bypass" in _biz.lower():
            return {'success': True, 'message': '解绑成功（验证已关闭）', 'raw': raw}
        # 认不出的返回：消息截短（别把整段甩到弹窗上），原文进日志备查
        _kami_log(f"解绑返回无法识别: {_biz[:200]}")
        return {'success': False,
                'message': (_biz[:80].strip() or "未知返回"),
                'raw': raw}
    except _KamiThrottled as _th:
        # ★ 本地限流：给用户一句明确的，别显示成"解绑请求失败: 本地限流..."
        return {'success': False,
                'message': '操作太频繁，请 %d 秒后再试' % (int(_th.wait_s) + 1),
                'raw': None}
    except Exception as e:
        _kami_log(f"解绑异常: {e}")
        return {'success': False, 'message': '解绑请求失败：%s' % str(e)[:80], 'raw': None}


def _ver_tuple(v):
    """'3.92' -> (3, 92)，方便比大小"""
    out, cur = [], ""
    for ch in str(v):
        if ch.isdigit():
            cur += ch
        elif cur:
            out.append(int(cur)); cur = ""
    if cur:
        out.append(int(cur))
    return tuple(out) or (0,)


def kami_check_version(timeout=8):
    """检查客户端版本。

    返回 (是否放行, 服务器版本, 说明)
    ★ 网络失败一律放行（fail-open）：不能因为一次网络抖动把所有用户挡在门外。
    """
    if not getattr(KamiConfig, "ENFORCE_VERSION", True):
        return True, "", "未启用版本检查"
    try:
        domain = _kami_probe_domain()
        url = f"https://{domain}{KamiConfig._API_PATH}{KamiConfig.USER_ID}/{KamiConfig._CHECK_PHP}"
        params = {"act": "get_version", "app": KamiConfig.APP_NAME, "_t": int(time.time())}
        data, _xs = _kami_urlopen(url + "?" + urllib.parse.urlencode(params),
                                  timeout=timeout, max_retries=1,
                                  bypass_throttle=True)
        if not data:
            return True, "", "拿不到版本号，跳过检查"
        server_v = data.decode("utf-8", "replace").strip()
        if not server_v:
            return True, "", "服务器版本号为空，跳过检查"
        local_v = str(getattr(KamiConfig, "CLIENT_VERSION", "0") or "0")
        if _ver_tuple(server_v) > _ver_tuple(local_v):
            _kami_log(f"版本过旧: 本地 {local_v} < 服务器 {server_v}")
            return False, server_v, f"发现新版本 {server_v}（你当前是 {local_v}）"
        _kami_log(f"版本检查通过: 本地 {local_v} / 服务器 {server_v}")
        return True, server_v, ""
    except _KamiThrottled as _th:
        # ★ 本地限流：这是**预期内**的（版本检查排在心跳/验证后面很常见），
        #   直接放行，不要报成"异常"吓人。
        _kami_log("版本检查本地限流，跳过（还需 %.0f 秒）" % _th.wait_s)
        return True, "", "请求过于频繁，跳过版本检查"
    except Exception as e:
        _kami_log(f"版本检查异常（放行）: {e}")
        return True, "", "版本检查异常，跳过"


def kami_start_heartbeat(card, on_fail=None, pre_exit=None):
    def heartbeat_loop():
        global _KAMI_EXIT_FLAG
        _KAMI_EXIT_FLAG.clear()  # M7修复：重置退出标志，确保重新验证后心跳可正常启动
        # C2修复：使用 Event.wait() 替代 time.sleep()，收到退出信号时立即响应
        if _KAMI_EXIT_FLAG.wait(KamiConfig.HEARTBEAT_INITIAL_DELAY):
            if pre_exit:
                try:
                    pre_exit()
                except Exception:
                    logger.exception("心跳 pre_exit 回调异常")
            return
        fail_count = 0
        _kami_log(f"心跳已启动 (间隔: {KamiConfig.HEARTBEAT_INTERVAL}s)")
        while True:
            if _KAMI_EXIT_FLAG.wait(KamiConfig.HEARTBEAT_INTERVAL):
                # 退出前执行 pre_exit 回调（例如释放按键）
                if pre_exit:
                    try:
                        pre_exit()
                    except Exception:
                        logger.exception("心跳 pre_exit 回调异常")
                return
            try:
                result = kami_verify_card(card)
                if result.get('throttled'):
                    # ★ 2026-10-17（用户要求：别太频繁，不然可能被封号）：
                    #   本地限流 -> 这一轮根本没发请求，**绝不能计入 fail_count**，
                    #   否则连跳 10 次就把正常用户踢下线了。
                    #   也不清零 fail_count（这一轮没拿到任何新信息）。
                    _kami_log("心跳跳过：本地限流（%s）" % result.get('message', ''))
                    continue
                if result['success']:
                    fail_count = 0
                    _kami_log(f"心跳成功: {result.get('remaining', 'OK')}")
                else:
                    fail_count += 1
                    _kami_log(f"心跳失败 ({fail_count}/{KamiConfig.MAX_HEARTBEAT_FAILS}): {result['message']}")
                    if fail_count >= KamiConfig.MAX_HEARTBEAT_FAILS:
                        _kami_log(f"心跳连续失败 {KamiConfig.MAX_HEARTBEAT_FAILS} 次，通知主线程退出")
                        try:
                            if on_fail:
                                on_fail(result['message'])
                        except Exception:
                            logger.exception("心跳on_fail回调异常")
                        # C2修复：通知主线程执行完整清理，不再直接os._exit(0)
                        _KAMI_EXIT_FLAG.set()
                        # 退出前执行 pre_exit 回调
                        if pre_exit:
                            try:
                                pre_exit()
                            except Exception:
                                logger.exception("心跳 pre_exit 回调异常")
                        return
            except Exception as e:
                fail_count += 1
                _kami_log(f"心跳异常 ({fail_count}/{KamiConfig.MAX_HEARTBEAT_FAILS}): {e}")
                if fail_count >= KamiConfig.MAX_HEARTBEAT_FAILS:
                    _kami_log(f"心跳连续失败 {KamiConfig.MAX_HEARTBEAT_FAILS} 次，通知主线程退出")
                    try:
                        if on_fail:
                            on_fail(str(e))
                    except Exception:
                        logger.exception("心跳on_fail回调异常")
                    # C2修复：通知主线程执行完整清理，不再直接os._exit(0)
                    _KAMI_EXIT_FLAG.set()
                    # 退出前执行 pre_exit 回调
                    if pre_exit:
                        try:
                            pre_exit()
                        except Exception:
                            logger.exception("心跳 pre_exit 回调异常")
                    return
    t = threading.Thread(target=heartbeat_loop, daemon=True)
    t.start()
    return t


class KamiAuthWindow:
    """卡密验证窗口——适配 Theme 配色，精简布局（420x300）。"""

    def __init__(self, on_success=None, on_fail=None, on_heartbeat_fail=None):
        self.on_success = on_success
        self.on_fail = on_fail
        self.on_heartbeat_fail = on_heartbeat_fail
        self.result = None
        self._last_verify_time = None
        self.heartbeat_thread = None
        self.verified = False
        self.verified_card = None
        self.remaining_time = None
        self.cached_card = _kami_load_cache()
        self.verifying = False

        self.root = tk.Tk()
        self.root.title(KamiConfig.GUI_TITLE)
        # --- 新增：设置验证窗口图标 ---
        try:
            self.root.iconbitmap(ICON_PATH)  # 如果使用 PNG，替换为：self.root.iconphoto(True, tk.PhotoImage(file=ICON_PATH))
        except Exception:
            pass  # 找不到图标时不报错
        # --- 新增结束 ---

        w, h = KamiConfig.GUI_WIDTH, KamiConfig.GUI_HEIGHT
        self.root.geometry(f"{w}x{h}")
        self.root.resizable(False, False)
        self.root.configure(bg=Theme.BG)
        apply_dark_theme(self.root)
        # 使用 Tk 内置的 PlaceWindow 命令居中窗口（自动处理屏幕和任务栏）
        self.root.update_idletasks()  # 确保窗口尺寸信息被计算
        # 根窗口的Tcl路径固定为 "."，避免 winfo_pathname() 需要 id 参数的兼容性问题
        self.root.eval('tk::PlaceWindow . center')
        self.root.attributes('-topmost', True)
        self.root.focus_force()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)  # MAJOR-1修复：X按钮也触发_on_close，防止绕过验证


        self._build_ui()
        if self.cached_card:
            self.card_entry.insert(0, self.cached_card)
            self.remember_var.set(True)

    def _build_ui(self):
        tk.Label(self.root, text="软件验证", font=("Microsoft YaHei", 16, "bold"),
                 fg=Theme.ACCENT, bg=Theme.BG).pack(pady=(15, 8))

        self.time_label = tk.Label(self.root, text="", font=("Microsoft YaHei", 10, "bold"),
                                   fg=Theme.GOOD, bg=Theme.BG)
        self.time_label.pack(pady=(0, 5))

        tk.Label(self.root, text="请输入卡密", font=("Microsoft YaHei", 11, "bold"),
                 fg=Theme.TEXT, bg=Theme.BG).pack(pady=(5, 3))
        self.card_entry = tk.Entry(self.root, width=24, font=("Microsoft YaHei", 12),
                                   justify="center", bd=2, relief="solid",
                                   bg="#151525", fg=Theme.TEXT,
                                   insertbackground=Theme.ACCENT)
        self.card_entry.pack(pady=(0, 5))
        self.card_entry.focus()

        # ★ 2026-10-06（用户反馈：不记住卡密了）：默认值从 bool(cached_card) 改成 True。
        #   旧写法在「没有缓存」时默认**不勾**，而只有勾了才保存，于是每次都得重输。
        #   现在默认记住；不想要的人自己取消勾选，取消后会清掉本机缓存。
        self.remember_var = tk.BooleanVar(value=True)
        tk.Checkbutton(self.root, text="记住卡密", variable=self.remember_var,
                       font=("Microsoft YaHei", 9), fg=Theme.TEXT2,
                       bg=Theme.BG, activebackground=Theme.BG,
                       selectcolor=Theme.SURFACE).pack(pady=(0, 8))

        btn_frame = tk.Frame(self.root, bg=Theme.BG)
        btn_frame.pack(pady=(0, 10))
        ModernButton(btn_frame, text="验证登录",
                     bg_color=Theme.GOOD, fg_color="#FFFFFF",
                     font=("Microsoft YaHei", 11, "bold"), radius=17,
                     command=self._do_verify).pack(side="left", padx=6)
        ModernButton(btn_frame, text="退出",
                     bg_color=Theme.WARN, fg_color="#FFFFFF",
                     font=("Microsoft YaHei", 11, "bold"), radius=17,
                     command=self._on_close).pack(side="left", padx=6)

        self.status_label = tk.Label(self.root, text="",
                                     font=("Microsoft YaHei", 9),
                                     fg=Theme.TEXT2, bg=Theme.BG,
                                     wraplength=380, justify="center")
        self.status_label.pack(pady=(5, 0))

        # 右下角：自助解绑（低调，不抢主按钮）
        corner = tk.Frame(self.root, bg=Theme.BG)
        corner.pack(side="bottom", fill="x", padx=10, pady=(0, 8))
        ModernButton(corner, text="解绑本机", command=self._do_unbind,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT2,
                     font=("Microsoft YaHei", 8), radius=10,
                     padx=8, pady=2).pack(side="right")

        self.root.bind("<Return>", lambda e: self._do_verify())
        # 已取消自动验证：即使有缓存卡密也只预填，必须用户点击“验证登录”才发起验证

    def _do_unbind(self):
        """自助解绑：二次确认后调服务端（放后台线程，不卡界面）"""
        if getattr(self, "_unbinding", False):
            return
        card = self.card_entry.get().strip()
        if not card:
            self.status_label.config(text="请先输入卡密", fg=Theme.WARN)
            return
        tip = ("自助解绑会把这张卡密和本机解绑，之后可以在别的电脑上用。\n\n"
               "自助解绑会扣除6小时时长\n"
               "每张卡密每天的自助解绑次数为10次\n\n"
               "确定要解绑吗？")
        try:
            if not messagebox.askyesno("解绑本机", tip):
                return
        except Exception:
            pass
        self._unbinding = True
        self.status_label.config(text="正在解绑，请稍候…", fg=Theme.ORANGE)

        def work():
            r = kami_self_unbind(card)
            try:
                # ★ 2026-10-02 还原：卡密窗口阶段主界面还没进 tick 链，队列没人消费，
                #   必须用 after（它自己的 mainloop 正在跑，这是原本验证过可用的写法）
                self.root.after(0, lambda: done(r))
            except Exception:
                pass

        def done(r):
            self._unbinding = False
            if r.get('success'):
                self.status_label.config(text="解绑成功，可以在别的电脑上使用了", fg=Theme.GOOD)
                _kami_log("自助解绑成功")
                try:
                    messagebox.showinfo("解绑成功",
                                        "已解绑本机。\n\n现在这张卡密可以在别的电脑上登录了。")
                except Exception:
                    pass
            else:
                msg = r.get('message') or '解绑失败'
                self.status_label.config(text="解绑失败：%s" % msg, fg=Theme.WARN)
                try:
                    # ★ 2026-10-17：原文要去掉 |sign=|alg=|rsa= 那段几百字符的签名尾巴，
                    #   否则弹窗看起来像一坨报错（用户反馈："像失败了一样"）。
                    _hint = _kami_short_raw(r.get('raw'))
                    _body = msg if not _hint else "%s\n\n服务器原文：\n%s" % (msg, _hint)
                    messagebox.showwarning("解绑失败", _body)
                except Exception:
                    pass

        import threading as _th
        _th.Thread(target=work, daemon=True).start()

    def _do_verify(self):
        if self.verifying:
            return
        if self.verified and self.remaining_time:
            self._enter_program()
            return
        card = self.card_entry.get().strip()
        if not card:
            self.status_label.config(text="请输入卡密", fg=Theme.WARN)
            return
        if self._last_verify_time:
            elapsed = time.time() - self._last_verify_time
            if elapsed < KamiConfig.VERIFY_COOLDOWN:
                remaining = int(KamiConfig.VERIFY_COOLDOWN - elapsed)
                self.status_label.config(text=f"请 {remaining} 秒后再试", fg=Theme.ORANGE)
                return
        self._last_verify_time = time.time()
        self.verifying = True
        self.status_label.config(text="验证中...", fg=Theme.ACCENT)
        self.root.update()

        def do():
            result = kami_verify_card(card)
            # ★ 验证通过后再查版本（放这个线程里，不卡界面）
            try:
                if result and result.get('success'):
                    _ok, _sv, _why = kami_check_version()
                    if not _ok:
                        result = {'success': False, 'message': '版本过旧，请更新后再使用',
                                  'remaining': None, 'raw': None,
                                  'card': result.get('card'), 'need_update': True,
                                  'detail': _why}
            except Exception as _e:
                _kami_log(f"版本检查流程异常（放行）: {_e}")
            try:
                # 如果窗口仍然存在，才调用 after 执行结果处理；否则丢弃结果
                if self.root.winfo_exists():
                    self.root.after(0, lambda: self._on_result(result))   # ★ 同上：卡密阶段必须用 after
            except Exception:
                # 窗口可能在检查时被销毁，静默忽略，确保子线程安全退出
                pass
        threading.Thread(target=do, daemon=True).start()

    def _on_result(self, result):
        self.verifying = False
        if result.get('need_update'):
            self.status_label.config(text=result.get('message', '版本过旧'), fg=Theme.WARN)
            try:
                messagebox.showwarning(
                    "需要更新",
                    "%s\n\n请获取最新版 Halcyon 后再使用。\n（旧版本已停止服务）"
                    % result.get('detail', result.get('message', '')))
            except Exception:
                pass
            self.root.after(300, lambda: self._on_close())
            return
        if result['success']:
            self.verified = True
            self.verified_card = result['card']
            self.remaining_time = result['remaining']
            self.result = result
            # ★ 2026-10-06（用户反馈：不记住卡密了）：
            #   · 勾了「记住卡密」但**存不上**时，必须说出来（否则用户只会觉得"又不记住"，
            #     却不知道是 APPDATA 不可写/被安全软件拦）；
            #   · 用户明确**没勾**时，顺手清掉本机可能已有的缓存（让这个勾选框说到做到）。
            _cache_note = ""
            if self.remember_var.get():
                if not _kami_save_cache(result['card']):
                    _cache_note = "（卡密没存上，下次要重新输入）"
                    _kami_log("⚠️ 卡密保存失败：" + _cache_note)
            else:
                try:
                    _kami_clear_cache()
                except Exception:
                    pass
            msg = f" {result['message']}"
            if _cache_note:
                msg += "  " + _cache_note
            if result['remaining']:
                msg += f"  |  {result['remaining']}"
                self.time_label.config(text=result['remaining'])
            self.status_label.config(text=msg, fg=Theme.GOOD)
            self.root.after(800, self._enter_program)
        else:
            self.status_label.config(text=f" {result['message']}", fg=Theme.WARN)
            if self.on_fail:
                self.on_fail(result)

    def _enter_program(self):
        _kami_log("验证成功，进入程序")
        if self.remember_var.get() and self.verified_card:
            _kami_save_cache(self.verified_card)
        if self.verified_card:
            def on_hb_fail(reason):
                _kami_log(f"心跳失败，退出程序: {reason}")
                if self.on_heartbeat_fail:
                    try:
                        self.on_heartbeat_fail(reason)
                    except Exception:
                        logger.exception("on_heartbeat_fail 回调异常")
            self.heartbeat_thread = kami_start_heartbeat(
                self.verified_card, on_fail=on_hb_fail, pre_exit=_release_all_keys
            )
        # 先销毁窗口，不再调用 on_success，交给 run() 在 mainloop 结束后处理
        self.root.destroy()

    def _on_close(self):
        # ★ 2026-10-14：退出时还原电源计划（只还原脚本改过的那一项）
        try:
            self._restore_performance()
        except Exception:
            pass
        self.root.destroy()
        sys.exit(0)

    def run(self):
        self.root.mainloop()
        # 在 mainloop 结束后，如果验证成功且存在 on_success 回调，则执行回调
        if self.result and self.result.get('success'):
            if self.on_success:
                self.on_success({
                    'success': True,
                    'card': self.verified_card,
                    'remaining': self.remaining_time,
                    'message': '验证成功'
                })
        return self.result




def start_kami_auth(on_success=None, on_fail=None, on_heartbeat_fail=None):
    if not all((KamiConfig.USER_ID, KamiConfig.SIGN_KEY, KamiConfig._DOMAIN_PRIMARY,
                KamiConfig._PING_PATH, KamiConfig._API_PATH, KamiConfig._CHECK_PHP)):
        print("请先设置 HALCYON_LICENSE_* 授权服务配置。", flush=True)
        return {"success": False}
    app = KamiAuthWindow(on_success, on_fail, on_heartbeat_fail)
    return app.run()


# BASE_DIR：只读资源目录（模板等只读资源）
# - PyInstaller onefile：资源解包到 sys._MEIPASS
# - Nuitka：__file__ 即解包/standalone目录，相对路径可用
# - 源码：脚本所在目录
if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
    BASE_DIR = os.path.abspath(sys._MEIPASS)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# APP_DIR：对外持久化目录（config.json / 日志等用户数据）。
# 保守改法：不依赖任何"是否打包"的检测，直接用 sys.argv[0] 所在目录。
# 源码运行时 sys.argv[0] = .py 路径；打包运行时 = exe 路径。
def _resolve_app_dir():
    # 保守改法：取 sys.argv[0] 的目录，这在源码/任何打包工具下都指向用户可见目录
    candidate = os.path.dirname(os.path.abspath(sys.argv[0]))
    try:
        os.makedirs(candidate, exist_ok=True)
        # 可写性测试：写不进去就不能作为配置目录
        _probe = os.path.join(candidate, ".writable_test")
        with open(_probe, "w") as f:
            f.write("1")
        os.remove(_probe)
        return candidate
    except Exception as _e:
        print(f"[WARN] 目录不可写({candidate}): {_e}，回退到用户目录")
        fallback = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                                "MapleBot")
        try:
            os.makedirs(fallback, exist_ok=True)
            return fallback
        except Exception:
            return BASE_DIR

APP_DIR = _resolve_app_dir()
print(f"[INFO] 资源目录BASE_DIR={BASE_DIR} | 配置目录APP_DIR={APP_DIR}")
def resource_path(*parts):
    """只读资源定位：先找打包解包目录(BASE_DIR)，再找exe所在目录(APP_DIR)，
    无论资源是被 --include-data 打进包，还是手动放在exe旁都能找到。"""
    for base in (BASE_DIR, APP_DIR):
        cand = os.path.join(base, *parts)
        if os.path.exists(cand):
            return cand
    return os.path.join(BASE_DIR, *parts)  # 都没有时返回默认路径（保持原报错行为）

TPL_PATH = resource_path("templates", "player_dot.png")
EXP_TPL_PATH = resource_path("templates", "exp_text.png")
ICON_PATH = resource_path("templates", "icon.ico")   # ← 新增这行


def _is_admin_user():
    """当前进程是不是管理员。"""
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# ============================================================================
# ★ 2026-10-17（用户要求）：虚拟 HID（WinUHid）那一套已**整体删除** ——
#   下拉项、一键安装/卸载按钮、状态标签、相关提示全部移除。
#   下面两个常量只给**退出清理**用：老版本装/卸虚拟 HID 时在 %TEMP% 留下的日志，
#   现在只当作「本程序遗留的临时文件」一起扫掉（文件名要保持原样才对得上）。
# ============================================================================
LEGACY_VHID_INSTALL_LOG = "MapleVision_虚拟HID_install.log"
LEGACY_VHID_UNINSTALL_LOG = "MapleVision_虚拟HID_uninstall.log"


# ============================================================================
# ★ 2026-10-17（用户要求：脚本用完不要在电脑上留残留）
#   打包版是 Nuitka onefile：默认把整包解到 %TEMP%\onefile_*（约 200MB，
#   %TEMP% 一般就在 C 盘）。构建脚本现在用 --onefile-tempdir-spec 把它固定到
#   **本程序独占**的目录：
#       %LOCALAPPDATA%\Halcyon\rt\<PID>
#   并且强制 --onefile-cache-mode=temporary（正常结束由引导程序删掉）。
#   被任务管理器强杀 / 崩溃时仍会留下一个，所以**启动时 + 退出时各扫一次**。
#
#   铁律（只动临时解压目录，别的一概不碰）：
#     · 只删"运行时根目录"下的子目录，以及老版本遗留的 %TEMP%\onefile_*；
#     · 目录必须带本程序特征文件（别的 Nuitka 软件的解压目录一律不碰）；
#     · 正在用的那个（BASE_DIR）绝不删；
#     · 目录名是 PID 且该进程还活着 -> 跳过（过测谎子进程跟主程序共用同一个 exe）；
#     · **不碰**注册表、驱动服务、卡密缓存、配置文件，
#       也**不碰**玩家快照 / 背身截图等任何图片。
# ============================================================================
RT_DIR_NAME = "Halcyon"      # 本程序在用户目录下的独占目录名
RT_SUBDIR = "rt"             # 解压目录的父目录

# 判定"这个目录确实是本程序解出来的"的特征文件（任一存在即可）
_OWN_EXTRACT_SIGNS = (
    os.path.join("vision_assets", "best_640.onnx.dat"),
    os.path.join("vision_assets", "best_640.onnx"),
    os.path.join("lie_pass", "models"),
)


def runtime_temp_dir():
    """本程序固定的解压目录根（与构建脚本 --onefile-tempdir-spec 对应）。"""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or ""
    if not base:
        try:
            import tempfile as _tf
            base = _tf.gettempdir()
        except Exception:
            base = os.path.expanduser("~")
    return os.path.join(base, RT_DIR_NAME, RT_SUBDIR)


def _pid_alive(pid):
    """pid 对应的进程还活着吗？判断不了就返回 True（宁可不删）。"""
    try:
        import ctypes as _ct
        k32 = _ct.windll.kernel32
        k32.OpenProcess.restype = _ct.c_void_p
        k32.OpenProcess.argtypes = [_ct.c_uint32, _ct.c_int, _ct.c_uint32]
        k32.WaitForSingleObject.argtypes = [_ct.c_void_p, _ct.c_uint32]
        k32.CloseHandle.argtypes = [_ct.c_void_p]
        h = k32.OpenProcess(0x00100000, 0, int(pid))     # PROCESS_SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(_ct.c_void_p(h), 0) == 0x102  # WAIT_TIMEOUT
        finally:
            k32.CloseHandle(_ct.c_void_p(h))
    except Exception:
        return True


def _looks_like_our_extract_dir(path):
    for _sign in _OWN_EXTRACT_SIGNS:
        try:
            if os.path.exists(os.path.join(path, _sign)):
                return True
        except Exception:
            pass
    return False


def _extract_dir_size(path):
    total = 0
    try:
        for _r, _d, _files in os.walk(path):
            for _f in _files:
                try:
                    total += os.path.getsize(os.path.join(_r, _f))
                except Exception:
                    pass
    except Exception:
        pass
    return total


def clean_temp_footprint(log=None):
    """删掉本程序**用不着的临时残留**；返回 (删了几个, 释放多少字节)。

    只删这两类（都是"临时产物"，长期使用不需要）：
      · 临时解压目录（新固定根 %LOCALAPPDATA%\\Halcyon\\rt\\<PID> + 老的 %TEMP%\\onefile_*）
      · 本程序自己的临时日志（%TEMP% 下的安装/卸载日志、driver_uninstall_*.txt）

    ★ 明确**不删**：卡密缓存（%APPDATA%\\KamiCache、~\\.cache_kami_v2）、
      配置文件（config.json / vision_config.json / _data）、玩家快照、背身截图 ——
      这些是长期使用要留的东西。
    ★ 正在运行的实例（含过测谎子进程）的解压目录绝不删。
    ★ 收尾清理，保证不抛异常、不拖慢退出。
    """
    _log = log if callable(log) else (lambda _m: None)
    removed = 0
    freed = 0
    try:
        import glob as _glob
    except Exception:
        return 0, 0
    try:
        _me = os.path.abspath(BASE_DIR)
    except Exception:
        _me = ""
    cands = []

    # ---- 1) 新的固定解压根：%LOCALAPPDATA%\Halcyon\rt\<PID> ----
    try:
        _rt = runtime_temp_dir()
        if os.path.isdir(_rt):
            for _n in os.listdir(_rt):
                try:
                    _p = os.path.join(_rt, _n)
                    if not os.path.isdir(_p):
                        continue
                    if _me and os.path.abspath(_p) == _me:
                        continue                        # 正在用的，绝不删
                    if str(_n).isdigit() and _pid_alive(int(_n)):
                        continue                        # 那个实例还在用
                    if _looks_like_our_extract_dir(_p):
                        cands.append(_p)
                except Exception:
                    pass
    except Exception:
        pass

    # ---- 2) 老版本遗留：%TEMP%\onefile_* ----
    try:
        import tempfile as _tf
        _t = _tf.gettempdir()
        for _p in _glob.glob(os.path.join(_t, "onefile_*")):
            try:
                if not os.path.isdir(_p):
                    continue
                if _me and os.path.abspath(_p) == _me:
                    continue
                # 老目录名是随机后缀、认不出 PID：10 分钟内新建的一律不碰，
                # 免得删掉另一个正在启动的实例的解压目录。
                if time.time() - os.path.getmtime(_p) < 600:
                    continue
                if _looks_like_our_extract_dir(_p):
                    cands.append(_p)
            except Exception:
                pass
    except Exception:
        pass

    # ---- 3) 本程序自己的临时日志（安装/卸载驱动时产生；含旧版虚拟 HID 的遗留日志）----
    try:
        import tempfile as _tf
        _t = _tf.gettempdir()
        for _n in (LEGACY_VHID_INSTALL_LOG, LEGACY_VHID_UNINSTALL_LOG):
            _p = os.path.join(_t, _n)
            if os.path.isfile(_p):
                cands.append(_p)
        for _p in _glob.glob(os.path.join(_t, "driver_uninstall_*.txt")):
            if os.path.isfile(_p):
                cands.append(_p)
    except Exception:
        pass

    for _p in cands:
        try:
            _is_dir = os.path.isdir(_p)
            _sz = _extract_dir_size(_p) if _is_dir else os.path.getsize(_p)
            if _is_dir:
                import shutil as _sh
                _sh.rmtree(_p, ignore_errors=True)
            else:
                os.remove(_p)          # ★ 文件必须走 remove：rmtree 对文件会抛异常
            if not os.path.exists(_p):
                removed += 1
                freed += _sz
                _log("🧹 已清理临时残留：%s" % _p)
        except Exception:
            pass
    return removed, freed


def migrate_vision_cfg(path):
    """把老的识别配置迁移到新模型（640）。幂等，只动识别相关键。

    ★ 2026-10-01（用户决定发布新版前要不要删配置）：实测旧版配置
      vision_config.json 的 yolo_performance_profile='medium'、yolo_imgsz=960，
      新版档位表会把 medium 解析成 best_800.onnx（**旧的 960 权重**），
      于是老用户升级后还在用旧模型。这里在启动时自动改过来，用户不用删配置。
    返回 True 表示改过并已写回。
    """
    try:
        if not path or not os.path.exists(path):
            return False
        d = json.load(open(path, encoding="utf-8-sig"))
    except Exception:
        return False
    if not isinstance(d, dict):
        return False
    before = json.dumps(d, ensure_ascii=False, sort_keys=True)
    # 识别相关：统一到新 640 模型 + 与训练一致的输入方式
    # ★ 2026-10-17（用户要求）：档位只剩 default / unlimited；识别每帧都真推理。
    if d.get("yolo_performance_profile") not in ("default", "unlimited"):
        d["yolo_performance_profile"] = "default"
    d["yolo_imgsz"] = 640
    d["yolo_input_mode"] = "fullframe"
    d["yolo_scaleup"] = False
    # 旧配置里的"隔帧识别"不再生效（两个档位 interval 都是 1），统一写 1 免得误导
    d["yolo_interval_override"] = 1
    # 旧配置没有 recog_fps 时补 30（0 = 不限帧，是合法值，不要覆盖掉）
    if "recog_fps" not in d:
        d["recog_fps"] = 30
    d.pop("reconnect_confirm_frames", None)
    # 帧率：保留用户原来的（30/24/20/15 都有效），非法值才回 30
    try:
        _pf = int(d.get("preview_fps") or 0)
    except Exception:
        _pf = 0
    if _pf not in (30, 24, 20, 15):
        d["preview_fps"] = 30
    # 旧的强制分辨率会压过档位表，必须删掉
    d.pop("yolo_force_imgsz", None)
    retired_role_keys = {"snapshot_path", "action_boost", "action_attack_win", "action_jump_win"}
    for key in tuple(d):
        if key in retired_role_keys or key.startswith(("player_back_", "player_pose_", "player_top_")):
            d.pop(key)
    after = json.dumps(d, ensure_ascii=False, sort_keys=True)
    if after == before:
        return False
    try:
        import shutil as _sh          # ★ 局部导入：这个函数在模块级，别依赖上面导没导
        _sh.copy2(path, path + ".bak_migrate")
    except Exception:
        pass
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        print("[INFO] 识别配置已迁移到新 640 模型：%s（旧文件备份为 .bak_migrate）" % path)
        return True
    except Exception:
        return False


# =======================================================================================
# ★★★ 主配置（config.json）迁移表 —— **长期记忆：以后凡是改了 config.json 的默认值，必须在这里加一条**
# =======================================================================================
# 为什么必须有（用户实测反馈过两次）：
#   老用户的 config.json 里存着**旧默认值**，而下面的 `default.update(loaded)` 会让文件里的
#   值盖掉代码里的新默认值 —— 于是"代码改了、老用户那边一点没变"。
#     · player_fall_max_speed 旧值 95（掉落预测慢好几倍）
#     · smart_hold_min/max 旧值 0.5/0.8（确认期太长）
# 规矩（以后改任何 config.json 默认值，照做三步，别忘）：
#   ① 改默认值；
#   ② 在 CFG_VALUE_MIGRATIONS 里加一条（迁移 id 唯一、只增不改）；
#   ③ 迁移只把**仍然等于旧默认值**的键改成新默认值 —— 用户自己调过的值一律不动；
#      迁移 id 记在 config.json 的 _cfg_migrations 里，跑过一次就不再跑，
#      所以用户之后手动改回旧值也不会被反复覆盖。
CFG_VALUE_MIGRATIONS = [
    # (迁移 id, 说明, {键: (旧默认值, 新默认值)})
    ("hold_range_20261005",
     "攻击后确认期 0.5~0.8 秒 -> 0.3~0.5 秒（用户要求）",
     {"smart_hold_min": (0.5, 0.3), "smart_hold_max": (0.8, 0.5)}),
    ("attack_times_default_20261005",
     "识别到怪物攻击次数默认值 1 -> 2（用户要求）",
     {"smart_attack_times": (1, 2)}),
    # ★ 2026-10-17（用户要求）：识别到怪物攻击次数**不再允许 1 次**（只能 2/3/4/5，
    #   不勾选也等于 2）。旧配置里仍然是 1（老默认值）的自动改成 2；
    #   已经自己调成 3/4/5 的一律不动（符合本框架"只迁等于旧默认值"的规矩）。
    ("attack_times_min2_20261017",
     "攻击次数下限 1 -> 2（用户要求：只能 2/3/4/5，不勾选=2）",
     {"smart_attack_times": (1, 2)}),
    ("feet_offset_3_20261006",
     "坐标脚底补偿默认 4px -> 3px（用户实测后调整）",
     {"player_feet_offset_px": (4, 3)}),
    ("atk_burst_gap_024_20261006",
     "攻击间隔空档默认 0.28~0.45 -> 0.24~0.32（用户实测：打得动但太慢，收窄一点）",
     {"atk_burst_gap_min": (0.28, 0.24), "atk_burst_gap_max": (0.45, 0.32)}),
    # ★ 2026-10-11（用户要求）：测谎提醒 —— 检测间隔默认 1 秒 -> 0.5 秒；
    #   声音默认 关 -> 开（检测到「2秒后，测谎小游戏开始」那个介绍弹窗要**马上**响）。
    #   按规矩只迁移"仍然等于旧默认值"的配置：自己把声音关掉的用户不会被强行打开，
    #   自己把间隔调成 2 秒的也不会被动（只有旧默认 1.0/False 才迁）。
    ("lie_050_default_20261012",
     "测谎提醒：检测间隔默认 1 秒 -> 0.5 秒；声音默认 关 -> 开",
     {"lie_interval": (1.0, 0.5), "lie_enable": (False, True)}),
    # ★ 2026-10-12（用户要求）：站桩的攻击方向删掉"左右随机"，默认改成"只打左边"。
    #   只迁移"仍然是旧默认 random"的配置；自己选过只打左/右的用户不受影响。
    # ★ 2026-10-14（用户要求）：检测间隔默认 0.5 秒 -> 0.2 秒（测谎只给 3 秒反应时间）。
    #   按老规矩：只迁移"仍然等于旧默认 0.5"的配置 —— 自己选过 1 秒/2 秒的不受影响。
    ("lie_020_default_20261014",
     "测谎检测间隔默认 0.5 秒 -> 0.2 秒",
     {"lie_interval": (0.5, 0.2)}),
    # ★ 2026-10-14（用户要求）：**预览和识别分开** ——
    #   预览窗口默认 30 -> 20 帧（更省性能）；识别/模型仍走 recog_fps（默认 30，新增键）。
    #   只迁移"仍然是旧默认 30"的配置；自己调过 24/20/15 的不受影响。
    ("preview_20_20261014",
     "预览窗口默认 30 帧 -> 20 帧（模型识别仍 30 帧）",
     {"preview_fps": (30, 20)}),
    # ★ 2026-10-15（用户实测）：间隔太小，第二下落在游戏攻击动画里被吞掉。
    #   只迁移"仍然是旧默认 0.24/0.32"的配置；自己调过的不动。
    ("atk_gap_050_20261015",
     "攻击间隔空档 0.24/0.32 -> 0.5/0.7（太快会被游戏吞掉）",
     {"atk_burst_gap_min": (0.24, 0.5), "atk_burst_gap_max": (0.32, 0.7)}),
    ("stand_dir_no_random_20261012",
     "站桩攻击方向：删掉左右随机，旧默认 random -> 只打左边(left)",
     {"stand_attack_dir": ("random", "left")}),
]


def _migrate_bake_builtin_rope_tops(cfg):
    """★ 2026-10-06：给 builtin_overrides 里缺 rope_tops 的内置地图补上**烘焙好的绳顶**。

    为什么需要：内置地图的绳顶原来是编辑器"自动推导"出来的，用户一编辑保存就写进
    builtin_overrides；而它是**整体覆盖**内置地图（不是深合并）—— 老覆盖里没有 rope_tops
    就会把新烘焙进去的值盖掉，等于白烘焙。这里按内置地图补一次。
    只补**缺的**；用户已经手填过的一律不动。
    """
    try:
        ov = cfg.get("builtin_overrides")
        if not isinstance(ov, dict):
            return []
        done = []
        for name, m in list(ov.items()):
            if not isinstance(m, dict):
                continue
            base = BUILTIN_MAPS.get(name)
            if not isinstance(base, dict):
                continue
            want = base.get("rope_tops")
            if not isinstance(want, list) or not want:
                continue
            cur = m.get("rope_tops")
            if isinstance(cur, list) and len(cur) >= len(want):
                continue
            m["rope_tops"] = list(want)
            done.append(name)
        return done
    except Exception:
        return []


def _migrate_atk_burst_gap(cfg):
    """★ 2026-10-06：给老 config.json 补上"一轮里每一下攻击之间的空档"两个键。

    为什么需要：原来这个空档写死在代码里（0.08~0.20 秒），比每一下的按住时长（0.12~0.20）
    还短 -> 下一声"按下"落在上一声"抬起"之前 -> 键盘状态没变 -> 游戏收不到第二次按键
    （用户实测"设置打几次还是不行"）。改大之后必须让用户能自己按职业/武器调，
    所以提成配置项；顺便触发一次写盘，让它在 config.json 里看得见。
    """
    try:
        if cfg.get("atk_burst_gap_min") is None:
            cfg["atk_burst_gap_min"] = 0.24
        if cfg.get("atk_burst_gap_max") is None:
            cfg["atk_burst_gap_max"] = 0.32
        return ["攻击间隔空档 atk_burst_gap_min/max = %s/%s"
                % (cfg.get("atk_burst_gap_min"), cfg.get("atk_burst_gap_max"))]
    except Exception:
        return []


def _migrate_feet_offset_default(cfg):
    """★ 2026-10-06：给老 config.json 补上新键 player_feet_offset_px。

    兼容性说明（用户问的）：`load_config()` 是 `default.update(loaded)` —— 老配置里没有的键
    **自动取代码里的默认值**，绝不会因为少一个键出错。但那样只存在于内存，用户的
    config.json 里看不到它（文档里说有、文件里找不到）。所以这里补一条迁移：
    顺便**触发一次写盘**（load_config 里 `_mig` 非空就 save_config），把键写进文件。
    迁移 id 只跑一次；用户自己改过的值不会被覆盖。
    """
    try:
        if "player_feet_offset_px" not in cfg or cfg.get("player_feet_offset_px") is None:
            cfg["player_feet_offset_px"] = 3
        return ["坐标脚底补偿 player_feet_offset_px = %s" % cfg.get("player_feet_offset_px")]
    except Exception:
        return []


# 需要写代码的迁移（简单"键: 旧值->新值"的用上面的 CFG_VALUE_MIGRATIONS）
CFG_CUSTOM_MIGRATIONS = (
    ("feet_offset_default_20261006",
     "补上新键 player_feet_offset_px（黄点≈角色中心 vs 地图点位=脚底 的像素补偿）",
     _migrate_feet_offset_default),
    ("atk_burst_gap_20261006",
     "补上 atk_burst_gap_min/max（一轮里每一下攻击的空档，太小游戏会当同一次攻击丢掉）",
     _migrate_atk_burst_gap),
    # ★ 注意：这一条原来的 id 是 rope_tops_baked_20261006 —— 那一版有个 bug：
    #   save_config 默认不写地图字段，于是"id 记上了、数据没落盘"，之后再也不会补。
    #   迁移 id 不能复用（已消费），所以换个新 id 让它重跑一次把数据补上。
    ("rope_tops_baked_20261006_v2",
     "内置地图被编辑过时，补上烘焙好的绳子顶部（否则老覆盖会把新值盖掉）",
     _migrate_bake_builtin_rope_tops),
)


def migrate_main_cfg(cfg):
    """把老 config.json 里**还是旧默认值**的键改成新默认值。返回改过的说明列表。

    ★ 只动"仍然等于旧默认值"的键；用户自己调过的值不碰。
    ★ 迁移 id 记在 cfg["_cfg_migrations"] 里，跑过一次就不再跑。
    """
    try:
        done = cfg.get("_cfg_migrations")
        if not isinstance(done, list):
            done = []
        done = [str(x) for x in done]
    except Exception:
        done = []
    changed = []
    try:
        for mid, _desc, table in CFG_VALUE_MIGRATIONS:
            if mid in done:
                continue
            for k, pair in (table or {}).items():
                try:
                    old, new = pair
                except Exception:
                    continue
                if k not in cfg:
                    continue
                _v = cfg.get(k)
                _same = (_v == old)
                if not _same:
                    try:
                        _same = (float(_v) == float(old))
                    except Exception:
                        _same = False
                if _same:
                    cfg[k] = new
                    changed.append("%s: %s -> %s" % (k, old, new))
            done.append(mid)
        cfg["_cfg_migrations"] = done
    except Exception:
        pass
    # ★ 需要写代码的迁移（同样按 id 只跑一次）
    try:
        for mid, _desc, fn in CFG_CUSTOM_MIGRATIONS:
            if mid in done:
                continue
            try:
                _did = fn(cfg)
            except Exception:
                _did = []
            for _x in (_did or []):
                changed.append("内置地图补绳顶: %s" % _x)
            done.append(mid)
        cfg["_cfg_migrations"] = done
    except Exception:
        pass
    return changed


ATTACK_PATTERN_LABELS = {"normal": "普通攻击", "jump": "跳跃后攻击", "group": "群攻模式"}
JUMP_ATTACK_DEFAULT_DELAY = (0.12, 0.22)


def resolve_jump_attack_delay(low, high):
    def read_seconds(value, default):
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return default
        return max(0.0, min(5.0, seconds)) if math.isfinite(seconds) else default

    return tuple(sorted((read_seconds(low, JUMP_ATTACK_DEFAULT_DELAY[0]),
                         read_seconds(high, JUMP_ATTACK_DEFAULT_DELAY[1]))))


def board_jump_duration_ms(hold_ms, extra_ms, delays_ms, gaps_ms):
    attack_ms = hold_ms + (extra_ms + hold_ms if extra_ms else 0)
    return sum(delays_ms) + len(delays_ms) * attack_ms + sum(gaps_ms)


_RETIRED_CONFIG_KEYS = {
    "player_lock_name",
    "reconnect_on", "reconnect_interval", "server_index", "reconnect_channel",
    "reconnect_blind_clicks", "reconnect_confirm_frames", "relogin_path_on_failure",
    "net_video_host", "net_video_port", "net_reader_fps", "vnc_auto_rediscover", "party_action",
    "dodge_near_monster", "dodge_max_sec",
}


FAST_MOVE_COOLDOWN_DEFAULTS = {"闪现": (1.0, 1.5), "二段跳": (6.0, 6.0)}


def _parse_fast_move_cooldown(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return None
    try:
        low, high = (float(value) for value in values)
    except (TypeError, ValueError, OverflowError):
        return None
    return (low, high) if 0.0 < low <= high < math.inf else None


def resolve_fast_move_cooldowns(saved):
    saved = saved if isinstance(saved, dict) else {}
    return {mode: _parse_fast_move_cooldown(saved.get(mode)) or default
            for mode, default in FAST_MOVE_COOLDOWN_DEFAULTS.items()}


def load_config():
    default = {
        "attack": "a", "attack2": "", "attack2_prob": 50, "jump": "alt",
        "group_attack_key": "",
        "symmetric_group_attack_key": "",
        "group_min_targets_by_map": {},
        "attack_pattern": "normal", "jump_attack_delay_min": JUMP_ATTACK_DEFAULT_DELAY[0],
        "jump_attack_delay_max": JUMP_ATTACK_DEFAULT_DELAY[1],
        "fast_move": False, "move_type": "闪现", "dash_key": "space",
        "fast_move_cooldowns": dict(FAST_MOVE_COOLDOWN_DEFAULTS),
        "kill_threshold": 50,
        "hp_threshold": 30, "mp_threshold": 20,
        "hp_key": "shift", "mp_key": "ctrl",
        "potion_hotkey": DEFAULT_POTION_HOTKEY,
        "buffs": [{"key": "f1", "interval": 180}],
        "map": "蚂蚁洞1（右下角）", "custom_maps": {},
        "win_w": 515, "win_h": 800,
        "vision_enabled": True,
        "smart_monster": True,
        "wait_when_no_mob": False,
        "blind_attack": False,
        "stand_attack_monster": False,   # ★ 2026-10-13：站桩固定不识别，此键只为兼容老配置
        # ★ 2026-10-13（用户要求）：站桩防攻击无效化微动（默认开，每 100 秒动一次）
        "stand_jiggle_on": True,
        "stand_jiggle_sec": 100.0,
        "stand_attack_dir": "left",
        "smart_giveup_sec": 10.0,
        "smart_fake_enable": False,
    "smart_attack_times": 2,
    # ★ 2026-10-14（用户要求）：角色掉血时补放攻击技能 —— **只在智能打怪模式生效**
    #   （盲打本来就自带；站桩不需要。用 self.smart_monster 当闸门天然排除这两者）
    "hp_attack_on": False,        # 默认关
    "hp_attack_times": 1,        # 补按几次（1~5）
    "hp_attack_key": "",         # 留空沿用本轮攻击键
    "rope_cd_on": True,           # 2026-10-08(用户要求找回): 爬绳冷却开关
    "rope_cd_sec": 6.0,           # 刚爬绳/刚下跳成功后多少秒内只选本层点位      # ★ 2026-10-05 用户要求：识别到怪物攻击几次（1~5）；默认 2 次
    # ★ 2026-10-06 用户方案：小地图"黄点"画在角色身上（≈中心），地图上的巡航点/绳顶绳底
    #   是平台（脚底）位置 -> 固定差几个像素。这个值就是那个差值（px，向上补），
    #   0 = 不补。用户实测"中心距底部未必有 4px 那么多"，改成默认 3。
    "player_feet_offset_px": 3,
    # ★ 2026-10-06：一轮"识别到怪物"里每一下攻击之间的空档（秒）。真正排期还要加上
    #   上一下的按住时长(0.20s)。太小(比攻击动画还短)游戏会当同一次攻击丢掉。
    "atk_burst_gap_min": 0.5,   # 2026-10-15 用户实测：太快游戏会吞掉
    "atk_burst_gap_max": 0.7,
    "normal_attack_interval": None,
    "hp_zero_stop_sec": 30.0,     # ★ 血量连续为 0 多少秒才判定死亡（原 5 秒太激进）
    "smart_hold_min": 0.3,        # ★ 攻击后确认期（下限）：站住不动、保持朝向，等模型再看几帧
                                  #   ★ 2026-10-05 用户要求：0.5~0.8 秒 -> 0.3~0.5 秒
    "smart_hold_max": 0.5,        # ★ 确认期（上限）：每次随机取区间内一个值，避免节奏死板
        "job_type": "短手",
        "attack_range": "自动",
        # ★ 2026-10-12：自定义红框。开=用下面的 X/Y 覆盖档位默认值；
        #   X = 红框横向半宽，Y = 红框高度（都是客户端像素）；空字符串 = 用档位默认值。
        "attack_range_custom": False,
        "attack_range_x": "",
        "attack_range_y": "",
        "international_alert_enabled": False,
        "international_alert_threshold": 0.80,
        "international_alert_confirm_frames": 3,
        "international_alert_map_timeout_s": 3.0,
        "international_alert_wav": "",
        "esp32_port": "",
        "esp32_target_res": "",
        "input_backend": "driver",       # ★ 2026-10-17：虚拟 HID 已整体移除，默认本机驱动
    "frame_source": "capture_card",
    "capture_auto_crop": True,
    "capture_visual_crop": False,
        # HID 盒子（客户自备）：插在游戏机上、与脚本机同一局域网。
        # 没有盒子就保持 input_backend=driver，一个网络包都不会发。
        "hidbox_ip": "",
        "hidbox_port": 6234,
        "hidbox_proto": HIDBOX_DEFAULT_PROTO,   # 内部值由输入模块定义（标准协议 / 通用文本协议）
        "hidbox_uuid": "",               # 盒子机器码（盒子上会显示）；通用文本协议一般不用填
        "detector_backend": "yolo",
    }
    cfg_path = os.path.join(APP_DIR, "config.json")
    loaded = None
    if os.path.exists(cfg_path):
        loaded = read_json_safe(cfg_path)
        if loaded is None:
            # 文件存在却读不出来（BOM/被写坏/格式错）—— 绝不能静默用默认配置顶上，
            # 那会让用户的自定义地图被空默认值覆盖。先把原始文件留一份再继续。
            try:
                import shutil as _sh
                _sh.copy2(cfg_path, cfg_path + ".broken")
                print("[WARN] config.json 解析失败，原始文件已备份为 config.json.broken")
            except Exception:
                pass
        elif isinstance(loaded, dict):
            default.update((key, value) for key, value in loaded.items() if key not in _RETIRED_CONFIG_KEYS)
    else:
        # 首次运行：自动创建默认配置文件，确保配置持久化
        try:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(default, f, ensure_ascii=False, indent=2)
            print(f"[INFO] 首次运行，已创建默认配置: {cfg_path}")
        except Exception as e:
            print(f"[WARN] 创建默认配置失败: {e}")
    default["frame_source"] = "capture_card"
    default["fast_move_cooldowns"] = resolve_fast_move_cooldowns(default.get("fast_move_cooldowns"))
    normal_interval = _parse_fast_move_cooldown(default.get("normal_attack_interval"))
    default["normal_attack_interval"] = list(normal_interval) if normal_interval is not None else None
    # ★★ 老配置自动纠正（见 CFG_VALUE_MIGRATIONS 的说明）：
    #   把"还是旧默认值"的键改成新默认值并写回磁盘；用户自己调过的值不动。
    _prev_ids = []
    try:
        if isinstance(loaded, dict):
            _prev_ids = list(loaded.get("_cfg_migrations") or [])
    except Exception:
        _prev_ids = []
    _mig = []
    try:
        _mig = migrate_main_cfg(default)
    except Exception:
        _mig = []
    try:
        _new_ids = list(default.get("_cfg_migrations") or [])
    except Exception:
        _new_ids = []
    if loaded is not None and (_mig or _prev_ids != _new_ids):
        try:
            # ★ 2026-10-06：迁移如果动了**地图字段**（builtin_overrides / custom_maps），
            #   必须 force_map_fields=True —— save_config 默认**不写地图字段**，
            #   否则迁移只改了内存、磁盘没变，而迁移 id 已经记上 => 永远不会再补。
            _force_map = any("补绳顶" in str(_x) for _x in _mig)
            save_config(default, force_map_fields=False)   # 2026-10-08: 主脚本禁止写地图字段（只读）
            for _line in _mig:
                print("[INFO] 已自动更新旧配置 -> " + _line)
        except Exception as _e:
            print(f"[WARN] 旧配置自动更新失败: {_e}")
    return default

def read_json_safe(path):
    """容错读 JSON：**容忍 UTF-8 BOM**。

    为什么必须容忍：PowerShell 的 `Set-Content -Encoding UTF8` 在 Windows PowerShell 5.1 下
    会写入 UTF-8 BOM，而 `json.load(encoding="utf-8")` 遇到 BOM 会直接抛 JSONDecodeError。
    一旦解析失败，本程序会回退成默认配置、随后又拿默认值覆盖原文件 —— 用户的
    `custom_maps`（自己编辑的地图）就会这样被清空。所以这里必须用 utf-8-sig 兜住。
    读不出来返回 None（调用方负责备份原文件，绝不静默覆盖）。
    """
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                return json.load(f)
        except Exception:
            continue
    return None


def save_config(cfg, force_map_fields=False):
    try:
        cfg_path = os.path.join(APP_DIR, "config.json")
        tmp_path = cfg_path + ".tmp"
        # M5: 以磁盘配置为基准，仅更新非地图字段，确保地图工坊的修改不被覆盖
        MAP_FIELDS = {"custom_maps", "builtin_overrides", "editor_win_w", "editor_win_h"}
        disk_cfg = read_json_safe(cfg_path) if os.path.exists(cfg_path) else None
        # 不再生成 .bak（保持目录干净）
        if disk_cfg is None and os.path.exists(cfg_path):
            # 磁盘上有文件但解析不出来：备份原始字节，并且**这次不写地图字段**，
            # 避免把坏文件里可能存在的地图数据彻底冲掉
            try:
                import shutil as _sh
                _sh.copy2(cfg_path, cfg_path + ".broken")
            except Exception:
                pass
            print("[WARN] config.json 无法解析，已备份为 config.json.broken；"
                  "本次保存跳过地图字段，避免覆盖")
            out_cfg = {k: v for k, v in cfg.items() if k not in MAP_FIELDS}
            try:
                out_cfg.update(read_json_safe(cfg_path + ".broke_prev") or {})
            except Exception:
                pass
        elif disk_cfg is not None:
            merged = dict(disk_cfg)
            for k, v in cfg.items():
                if k not in MAP_FIELDS:
                    merged[k] = v
            for k in MAP_FIELDS:
                # ★★ 2026-10-08（用户要求：只有编辑器能改地图数据，主脚本只读）：
                #   这里**再也不从内存写地图字段** —— force_map_fields 一律当 False 处理。
                #   为什么：原来只要它被置 True（迁移/save_custom_maps），就会拿**启动时
                #   读进内存的那份旧地图**覆盖磁盘 -> 用户在编辑器里的修改被"恢复默认"
                #   （用户实测：改了内置地图 沼泽地1，重开脚本又变回默认）。
                #   现在地图字段**只从 disk_cfg 取**：磁盘上没有就补 cfg 的默认值，
                #   磁盘上有就原样保留 -> 主脚本永远写不动编辑器存的地图。
                if k not in merged and k in cfg:
                    merged[k] = cfg[k]  # 仅当磁盘缺失时用内存值补（老配置首次落盘）
            out_cfg = merged
        else:
            out_cfg = cfg
        # ★★★ 2026-10-08（用户反馈"你一修改，我保存的地图数据就丢失"）——**硬保险**：
        #   写盘前拿"即将写入的地图字段"和**磁盘当前**逐条比对，凡是磁盘上有、我们要写的这份
        #   里没有的条目，一律从磁盘补回来。这样无论调用方传进来的 cfg 有多旧、多缺，
        #   都**不可能**把用户已经存在磁盘上的地图弄少。地图数据只增不减。
        try:
            if disk_cfg is not None:
                for _k in ("custom_maps", "builtin_overrides"):
                    _disk_map = disk_cfg.get(_k) or {}
                    _out_map = out_cfg.get(_k) or {}
                    if isinstance(_disk_map, dict):
                        if not isinstance(_out_map, dict):
                            _out_map = {}
                        _lost = [n for n in _disk_map if n not in _out_map]
                        if _lost:
                            for _n in _lost:
                                _out_map[_n] = _disk_map[_n]
                            out_cfg[_k] = _out_map
                            print("[WARN] 保存时从磁盘找回 %d 个地图条目(%s): %s"
                                  % (len(_lost), _k, ", ".join(map(str, _lost))))
        except Exception as _e:
            print("[WARN] 地图字段硬保险异常(已忽略):", _e)
        active = {key: value for key, value in out_cfg.items() if key not in _RETIRED_CONFIG_KEYS}
        active["frame_source"] = "capture_card"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(active, f, indent=4)
        os.replace(tmp_path, cfg_path)
    except Exception as e:
        print(f"[WARN] 保存配置失败: {e}")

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

# ★★★ 2026-10-17（用户要求）：地图数据**独立成一个文件**，固定放在 APP_DIR（exe 同目录）。
#   · 打包后 APP_DIR = sys.argv[0] 的目录 = **exe 所在目录**（不是 Nuitka onefile 的临时解压
#     目录，那个退出就删，绝对不能放地图）；
#   · 源码运行 = 脚本所在目录；
#   · 目录不可写时 _resolve_app_dir 已经回退到 %APPDATA%\MapleBot，不会写失败。
MAP_DATA_NAME = "地图数据.json"
MAP_DATA_PATH = os.path.join(APP_DIR, MAP_DATA_NAME)


def read_map_data():
    """读同目录的「地图数据.json」。读不到/格式不对由调用方兜底。"""
    import json as _json
    with open(MAP_DATA_PATH, "r", encoding="utf-8-sig") as _f:
        _d = _json.load(_f)
    return _d if isinstance(_d, dict) else {}


def write_map_data(data):
    """**原子写**「地图数据.json」：先写 .tmp、fsync、再把旧文件留成 .bak、最后 replace。

    为什么要这么麻烦：地图文件损坏 = 整个巡航/爬绳失效，而崩溃或断电正好可能
    写在半个文件上。replace 是原子的，所以磁盘上要么是旧的完整文件、要么是新的。
    """
    import json as _json
    import shutil as _shutil
    _tmp = MAP_DATA_PATH + ".tmp"
    _bak = MAP_DATA_PATH + ".bak"
    with open(_tmp, "w", encoding="utf-8", newline="\n") as _f:
        _json.dump(data, _f, ensure_ascii=False, indent=2)
        _f.flush()
        try:
            os.fsync(_f.fileno())
        except Exception:
            pass
    if os.path.exists(MAP_DATA_PATH):
        try:
            _shutil.copy2(MAP_DATA_PATH, _bak)
        except Exception:
            pass
    os.replace(_tmp, MAP_DATA_PATH)
    return True


def ensure_map_data_file():
    """同目录没有「地图数据.json」就**创建**它，并把内置地图 + 老配置里的旧地图写进去。

    只在文件**不存在**时创建；已存在一律不动（绝不覆盖用户改过的图）。
    返回 True = 这次新建了文件。
    """
    import copy as _copy
    try:
        if os.path.exists(MAP_DATA_PATH):
            return False
    except Exception:
        return False
    try:
        _data = {"version": 1,
                 "_说明": "本文件由地图工坊维护，只放在程序同目录；不要手工改结构。",
                 "maps": _copy.deepcopy(BUILTIN_MAPS)}
        # ★ 升级兼容：老版本把图存在 config.json 的 custom_maps / builtin_overrides 里，
        #   这里一次性并进来，用户升级后不会发现自己画的图没了。
        try:
            _cfg = load_config()
            for _src in ("custom_maps", "builtin_overrides"):
                for _name, _mcfg in (_cfg.get(_src) or {}).items():
                    if isinstance(_mcfg, dict):
                        _data["maps"][_name] = _mcfg
        except Exception:
            pass
        write_map_data(_data)
        print(f"[INFO] 已创建地图数据文件: {MAP_DATA_PATH}（{len(_data.get('maps') or {})} 张图）")
        return True
    except Exception as _e:
        print(f"[WARN] 创建地图数据文件失败({MAP_DATA_PATH}): {_e}")
        return False


def load_maps():
    """加载地图数据。CW 目录只读取独立文件里的地图，旧目录保留历史兼容。"""
    import copy
    try:
        ensure_map_data_file()
        data = read_map_data()
    except Exception as error:
        print(f"[WARN] 读 {MAP_DATA_NAME} 失败，已退回内置/旧配置地图: {error}")
        data = {}
    maps = {}
    if data.get("catalog") != "cw":
        maps = copy.deepcopy(BUILTIN_MAPS)
        try:
            cfg = load_config()
            for key in ("builtin_overrides", "custom_maps"):
                for name, mcfg in (cfg.get(key) or {}).items():
                    if isinstance(mcfg, dict):
                        maps[name] = mcfg
        except Exception as error:
            print(f"[WARN] 读 config.json 里的旧地图失败（已忽略）: {error}")
    file_maps = data.get("maps")
    if isinstance(file_maps, dict):
        maps.update((name, mcfg) for name, mcfg in file_maps.items() if isinstance(mcfg, dict))
    # 坐标统一成 tuple（下游按 tuple 用）
    for mname, mcfg in maps.items():
        for layer in (mcfg.get("layers") or []):
            layer["waypoints"] = [tuple(wp) for wp in layer.get("waypoints", [])]
            layer["climb_points"] = [tuple(cp) for cp in layer.get("climb_points", [])]
    return maps

def save_custom_maps(maps):
    """FORBIDDEN 2026-10-08（用户要求）：主脚本**不允许**写地图数据。

    地图（custom_maps / builtin_overrides）**只能由地图工坊写**；主脚本只读。
    这里保留函数名以免旧调用点报错，但**什么都不做**，只打一条日志。
    """
    try:
        print("[WARN] save_custom_maps 被调用，但主脚本已禁止写地图数据（只读）；"
              "请用地图工坊改图。")
    except Exception:
        pass
    return 0

def _is_foreground(hwnd):
    try: return win32gui.GetForegroundWindow() == hwnd
    except Exception: return False

def force_foreground(hwnd):
    if not hwnd or _is_foreground(hwnd):
        return True
    try:
        # ★ 2026-10-15（用户要求：删掉所有低级钩子）：不再用 keybd_event 点 Alt。
        #   SetForegroundWindow 有"只有前台进程才能抢焦点"的限制，用 AttachThreadInput
        #   把当前线程接到前台窗口的输入队列上即可绕过 —— 这是纯窗口管理 API，
        #   不是输入注入，不会往系统里发任何按键事件。
        _u = ctypes.windll.user32
        _k = ctypes.windll.kernel32
        _fg = _u.GetForegroundWindow()
        _t1 = _u.GetWindowThreadProcessId(_fg, 0)
        _t2 = _k.GetCurrentThreadId()
        _attached = False
        try:
            if _t1 and _t2 and _t1 != _t2:
                _attached = bool(_u.AttachThreadInput(_t1, _t2, True))
            try:
                _u.ShowWindow(hwnd, win32con.SW_RESTORE)
            except Exception:
                pass
            _u.SetForegroundWindow(hwnd)
            try:
                _u.BringWindowToTop(hwnd)
            except Exception:
                pass
        finally:
            if _attached:
                try:
                    _u.AttachThreadInput(_t1, _t2, False)
                except Exception:
                    pass
        return _is_foreground(hwnd)
    except Exception as e:
        print(f"[WARN] SetForegroundWindow 失败: {e}")
        return False

# ========== 拟人化时序 ==========
class Human:
    """统一的人类随机时序：非均匀抖动/反应延迟/按键时长/组合键错开/换向间隙。
    全部为纯函数、不阻塞；状态机用时间戳消费这些数值。"""
    @staticmethod
    def _cg(mean, sigma, lo, hi):
        return max(lo, min(hi, random.gauss(mean, sigma)))
    @staticmethod
    def jitter(base, ratio=0.15):
        """围绕base做非均匀抖动(截断高斯)，多数接近base、偶尔偏离，比均匀随机更像人。"""
        return max(0.0, base * (1 + Human._cg(0, 0.6, -1, 1) * ratio))
    @staticmethod
    def reaction():       # 人类反应延迟 80~300ms，集中在~160ms
        return Human._cg(0.16, 0.055, 0.08, 0.30)
    @staticmethod
    def tap_hold():        # 一次点按的按下-抬起时长
        # ★ 2026-10-05 用户实测：原来 0.05~0.15 秒太短，游戏有时候识别不到这次点按
        #   （攻击技能按下去马上就抬起，游戏不认）。改成 0.12~0.20 秒，仍是随机抖动。
        return Human._cg(0.16, 0.028, 0.12, 0.20)
    @staticmethod
    def atk_gap():         # 两次攻击技能之间的随机间隔，避免固定频率像脚本
        return random.uniform(0.18, 0.42)
    @staticmethod
    def atk_burst_gap():   # ★ 2026-10-05：一次"识别到怪物"里，每一下攻击技能之间的随机延时
        return random.uniform(0.08, 0.20)
    @staticmethod
    def stagger():         # 组合键(如 上+闪现)错开 20~60ms，避免完美同帧
        return random.uniform(0.02, 0.06)
    @staticmethod
    def switch_gap():      # 左右换向时的短暂空档 20~80ms
        return random.uniform(0.02, 0.08)
    @staticmethod
    def idle_dur():        # 随机发呆时长 2~8s
        return random.uniform(2.0, 8.0)
    @staticmethod
    def next_idle_gap():   # 距下一次发呆 35~90s
        return random.uniform(35.0, 90.0)
    @staticmethod
    def session_len():     # 单次连续挂机 40~90分钟
        return random.uniform(40*60, 90*60)
    @staticmethod
    def rest_dur():        # 随机休息 3~7分钟
        return random.uniform(3*60, 7*60)

# ========== 键盘控制 ==========
# ★ 本机只保留「驱动（Interception）输入指令」：
#   KeyCtrl 不再写文件管道（commands.txt / runtime_cache.dat）、不再拉起任何伪装进程、
#   也不再自己调 SendInput —— 它只做两件事：
#     ① 记录按键状态（get_pressed / last_tap，智能打怪与状态机大量依赖，必须保留）
#     ② 把按键/点击指令转发给 InputManager（本机=驱动，双机=net）
#   驱动不可用时 InputManager 会把所有注入变成空操作并报一条明确日志（不崩、不静默）。
#
# =====================================================================================
# ★★★ 站桩动作闸门（StandGate）—— 站桩模式下**所有移动类输入的唯一咽喉**
# =====================================================================================
# 为什么放在 KeyCtrl 这一层（而不是散在状态机里写 if）：
#   KeyCtrl 是**唯一**的按键出口（见下面 KeyCtrl 的类注释：注入一律交给 InputManager，
#   而 KeyCtrl.hold/release/tap/delay_tap 是调用 InputManager 的唯一路径）。
#   把闸门挂在 KeyCtrl 上 = 只要以后有人加新的移动分支（追怪/后撤/跳/下跳/爬绳/闪现/
#   换点/卡死自救……），无论它写在哪、**只要它想按键就必然经过这里**，无法绕过。
#   状态机里的那些 `if stand_mode: return` 只是"第一道拦截"（省掉无谓计算 + 日志更清楚），
#   真正兜底的是这一层。
#
# 站桩下允许的动作（用户验收标准，一条不多）：
#   ① 点按转身      —— 方向键按住 ≤ STAND_TURN_HOLD_MAX（每次重抽随机）
#   ② 回归点位      —— 只朝站桩点方向走、到了就停（唯一允许的位移）
#   ③ 放技能/攻击 / 加 buff / 吃药 —— 非移动键，放行
# 站桩下必须拒绝的动作：追怪、后撤、跳(jkey)、下跳(down)、爬绳(up)、闪现(dash_key)、
#   二段跳、任何 > STAND_HOLD_MAX_SEC 的长按。
MOVEMENT_KEYS = frozenset(("left", "right", "up", "down"))
DIR_KEYS = frozenset(("left", "right"))
# ★★ 站桩"同方向累积"硬保护（防"一步步朝同侧挪到平台边缘掉下去"）：
#   即使每一次转身都在合法时长内（≤ STAND_TURN_HOLD_MAX），如果**连续多次都朝同一侧**
#   转身，位移依旧会在同一个方向上累积。所以再加一条：在 STAND_TURN_BIAS_WINDOW 秒的
#   滑动窗口内，**同一侧**方向键的累计按住时长不得超过 STAND_TURN_BIAS_LIMIT 秒。
#   数字理由（详见 ZHANZHUANG_FIX_REPORT.md）：
#     · 窗口 1.5s ≈ 一次"攻击 + 转身"的周期量级（技能间隔 0.7~1.1s + 判定/反应），
#       语义 = "不允许在一个攻击周期里把两次转身的按住时长都花在同一侧"；
#     · 上限 0.40s = 一个转身允许的最大时长（STAND_TURN_HOLD_MAX）。
#       正常"左右来回打"时，同一侧每次只累计约 0.20~0.27s，**永远碰不到 0.40s** ->
#       不误伤正常手感；只有"连续朝同一侧"才会被拦住。
STAND_TURN_BIAS_WINDOW = 1.5
STAND_TURN_BIAS_LIMIT = 0.40
# ★【修站桩·缺口 G-3】回正（walk=True）用**独立**的预算，不与转身共用：
#   回正是"朝站桩点方向"的位移，越走越近、且到死区就停手，不可能把人带离站点，
#   所以它不该被"防同侧累积漂移"的转身额度卡住（上一版共用额度 =>
#   每个 1.5s 窗口只放行一步 => 回正速度被压到 4~7px/s，击退后基本回不来）。
#   1.5s 窗口内最多累计 0.60s（40% 占空比，理论 ≈ 50px/s 上限；
#   实际还受 RECENTER_HOLD_MAX 与步间隔约束，仿真实测 ≈ 25px/s）。
STAND_RECENTER_BIAS_LIMIT = 0.60
# 站桩下"一定不能按"的动作键（跳/闪现类）。真正的动作键名由 bot 的键位配置决定，
# 所以这里只是兜底名单；实际判定用 StandGate.refresh_keys() 从 bot 读键位。
STOCK_ACTION_KEYS = frozenset((
    "alt", "space", "ctrl", "shift", "shift_l", "shift_r", "ctrl_l", "ctrl_r",
    "alt_l", "alt_r", "insert", "home", "pageup", "pagedown", "end", "delete",
))


class StandGate:
    """站桩模式的动作闸门（choke point）：方向/移动类输入的唯一强制关卡。

    设计要点：
      · **拒绝**不是"静默忽略"，一定留一条限频日志（便于以后排查"为什么没走/没跳"）；
      · **长按截断**：方向键按下记时间戳，超过 STAND_HOLD_MAX_SEC 强制松开 + 告警；
      · **每个 tick 结束强制抬起所有方向键**（清道夫）—— 这条是"绝无跨帧持续按住"的
        结构性保证，哪怕上面所有状态机都写错了也不会残留按住；
      · 只有 `_stand_hold` 的"回归点位"能带 `walk=True` 请求点按位移，且步长用
        STAND_STEP_TAP_*（比转身短），保证"到了就停"不会一次次冲过点位。
    """

    def __init__(self, bot=None):
        self.bot = bot
        self.enabled = False
        self.blocked = []        # [(t, key, op, reason)] 被拒绝的调用（证据）
        self.warnings = []       # [(t, key, hold_sec, reason)] 长按被截断
        self.releases = []       # [(t, key, hold_sec)] 由闸门强制抬起
        self.turn_holds = []     # [(t, key, sec)] 被认定为"合法转身"的按住
        self.step_taps = []      # [(t, key, sec)] 被认定为"回归点位"的点按
        self.dir_accum = []      # [(t, key, sec)] 同侧累计窗口用的样本
        self.bias_blocks = []    # [(t, key, accum, sec)] 被"同方向累积"硬保护拦下的
        self._down_t = {}        # 方向键 -> 本段按下时刻（用于算按住时长）
        self._dir_item = {}      # 方向键 -> dir_accum 里的样本（抬起时回填实际时长）
        self._walk_keys = set()  # 这次按住是"回正位移"（walk=True）而不是"转身"
        self._precise = {}       # 方向键 -> [定时抬起时刻]（精确松开用）
        self._step_holds = []    # [(t,key,sec)] 回正每次抽到的按住时长（报告用）
        self._planned = {}       # (key, walk) -> 状态机"打算按多久"的一次性登记（见 plan_hold）
        self.turn_samples = []   # [(t,key,sec,near,dx)] 转身样本（含"在位附近?"与 |dx|，报告用）
        self.step_bands = []     # [(t,key,sec,band)] 回正步样本（含档位，报告用）
        self._gate_owned = set() # 由闸门定时强抬的键（避免把它算进"没松开"）
        self._force_due = []     # [(t, key)] 定时强抬
        self._deadline = None    # 当前长按的强抬截止时刻
        self._last_log_t = 0.0
        self._log_fn = None
        self.refresh_keys()

    # ---------- 键位 ----------
    def refresh_keys(self):
        """从 bot 的键位配置刷新"站桩下禁止的位移类动作键"。

        ★ 只收**跳跃/闪现/二段跳**这三个键位，**绝不能把攻击键(`akey`)收进来**——
          站桩下"放技能"是允许的，把攻击键当成"位移键"会直接把技能全拦掉
          （仿真实测：`akey="a"` 被当成动作键，60s 内 29 次攻击全被拒）。
          站桩允许的键（攻击键/buff/药水）走 KeyCtrl 的其它分支，不受这里影响。
        """
        self.action_keys = set(STOCK_ACTION_KEYS)
        b = self.bot
        if b is None:
            return
        # `jkey`   = 跳跃键（爬绳起跳/下跳/二段跳都用它）
        # `dash_key` = 闪现/瞬移键
        # `akey2`  = 第二攻击键（**不是**位移键，不在这里收；用户可能把它当技能）
        for _attr in ("jkey", "dash_key"):
            try:
                v = getattr(b, _attr, None)
                if isinstance(v, str) and v.strip():
                    self.action_keys.add(v.strip().lower())
            except Exception:
                pass
        # ★ 兜底：万一用户的跳键/闪现键和攻击键设成了同一个键，也不能把攻击键当位移键拦掉
        #   （那种配置下"跳"本来就按不出来，但至少不能连技能都放不了）。
        # ★★ 2026-10-08（用户实测：站桩下"使用蓝药"日志在刷、MP 却一直 0%，
        #   而其他模式正常）：**药水键必须放行** —— hp_key/mp_key 默认是 shift/ctrl，
        #   它们常常正好落在 STOCK_ACTION_KEYS 里，于是站桩下点按被当"位移键"拒掉
        #   （闸门 tap 分支只放行方向键/技能/buff）。药水和攻击键一样不是位移。
        for _attr in ("akey", "akey2", "hp_key", "mp_key"):
            try:
                v = getattr(b, _attr, None)
                if isinstance(v, str) and v.strip():
                    self.action_keys.discard(v.strip().lower())
            except Exception:
                pass

    def bind(self, bot):
        self.bot = bot
        self.refresh_keys()

    def reset(self):
        """清空统计与窗口状态（进/出站桩时调用；不影响 enabled/bot 绑定）。"""
        self.blocked = []
        self.warnings = []
        self.releases = []
        self.turn_holds = []
        self.step_taps = []
        self.dir_accum = []
        self.bias_blocks = []
        self._down_t = {}
        self._dir_item = {}
        self._walk_keys = set()
        self._gate_owned = set()
        self._force_due = []
        self._deadline = None
        self._planned = {}
        self.turn_samples = []
        self.step_bands = []

    def set_log(self, fn):
        self._log_fn = fn

    def _log(self, msg, throttle=0.0):
        try:
            now = time.monotonic()
            if throttle and now - self._last_log_t < throttle:
                return
            self._last_log_t = now
            if callable(self._log_fn):
                self._log_fn(msg)
        except Exception:
            pass

    def _is_stand(self):
        try:
            # ★ 2026-10-08：只"人在点位到达范围内"时才启用站桩闸门 ——
            #   出范围时闸门整体放行，巡航才能走/爬绳把人带回点位（用户要求的唯一规则）。
            return bool(self.enabled and getattr(self.bot, "stand_mode", False)
                        and getattr(self.bot, "_stand_in_point", True))
        except Exception:
            return False

    @staticmethod
    def is_move_key(key):
        return str(key).strip().lower() in MOVEMENT_KEYS

    def _precise_release(self, key, at_t, why):
        """★ 精确到期强抬：借 KeyCtrl 自己的"定时抬起"队列（写线程 ~30ms 粒度）。

        为什么必须精确到毫秒而不能只靠 `tick()` 的清道夫：
          主循环 tick = **200ms**（App._schedule_next_tick: `root.after(200, self._tick)`）。
          如果只在每个 tick 结束时松开方向键，那么"按住 60ms 的点按"实际会被拉长到
          **整整一个 tick ≈ 200ms** —— 位移直接翻 2~3 倍，回正会一次次冲过站桩点，
          转身也会变成"每帧走一大步"。这正是"站桩跑出去/掉下去"的物理来源。
          所以：到期时刻写进 KeyCtrl._scheduled（写线程在 ~30ms 内派发 key-up），
          `tick()` 里的清道夫只是**兜底**（万一写线程堵了/被 release_all 清了）。
        """
        try:
            with self.bot.kc._tl:
                self.bot.kc._scheduled = [t for t in self.bot.kc._scheduled if t[1] != key]
                self.bot.kc._scheduled.append((at_t, key, "up"))
            self._precise.setdefault(key, []).append(at_t)
        except Exception:
            pass

    def _cancel_precise(self, key):
        """这个键已经以别的方式抬起了 -> 撤掉还没生效的定时抬起。"""
        try:
            with self.bot.kc._tl:
                self.bot.kc._scheduled = [t for t in self.bot.kc._scheduled if t[1] != key]
        except Exception:
            pass
        self._precise.pop(key, None)

    def _true_hold_sec(self, key, t0, now):
        """这次方向键按住的**真实**时长（用于「同侧累积硬保护」的预算结算）。

        ★★★ 为什么不能直接用 `now - t0`（这是一个真实存在、且直接压慢回正的坑）：
          闸门给方向键排的"精确松开"是写进 `KeyCtrl._scheduled`、由写线程
          `_drain_timed()` 直接 `_cmd_queue.put("key up")` 派发的 —— 那条路径**不会**
          回调 `StandGate.request("release")`（`_drain_timed` 只发命令，不动 `_pressed`
          也不走闸门）。所以闸门的 `_down_t[key]` 会一直残留到**下一个 tick 的清道夫**
          才清掉，于是"实际按住"被记成"到清道夫那一刻" —— 最多多算一个 tick(200ms)。
          实测后果（本修正前）：回正每一步 0.08~0.09s 被记成 ~0.25s，回正的
          `STAND_RECENTER_BIAS_LIMIT`(0.60s/1.5s 窗口) 被 2~3 倍速吃掉，回正被迫
          "每 1.5s 只走 2~3 步"，实测速度被压到 ≈8px/s（用户反馈的"击退 100px 要 13s"）。
          所以：**只要这次按住排过精确松开、且那个时刻已经过去，就按排定时刻结算** ——
          那才是物理上真正的 key-up 时刻。
        """
        try:
            if t0 is None:
                return 0.0
            for _t in (self._precise.get(str(key).strip().lower()) or []):
                if float(_t) >= float(t0) and now >= float(_t):
                    return max(0.0, float(_t) - float(t0))
        except Exception:
            pass
        try:
            return max(0.0, float(now) - float(t0))
        except Exception:
            return 0.0

    def is_forbidden_action(self, key):
        """站桩下这个键算不算"移动/位移类动作键"（跳、闪现、下跳、爬绳）。"""
        k = str(key).strip().lower()
        if k in ("up", "down", "alt", "space"):
            return True                     # 爬绳(上)/下跳(下)/跳(alt)/闪现(space)
        return k in self.action_keys

    # ---------- 核心：按键请求 ----------
    def plan_hold(self, key, sec, walk=False):
        """★【参数改进 R5/R6】状态机在调 `kc.hold()` **之前**登记"这一次打算按多久"。

        为什么必须有这个入口（改前"随机时长落不了地"的根因）：
          · 状态机只在 **200ms 的 tick 边界**检查"到点没到"，所以它自己抽到的
            `STAND_TURN_HOLD_MIN~MAX`(0.20~0.40s) 会被量化成 0.2 / 0.4 两档
            （无回正时恒 0.4s）；
          · 而闸门给转身排的"精确松开"用的是固定 `STAND_TURN_HOLD_MAX`(0.40s) 兜底，
            回正用的又是闸门自己另抽的 `RECENTER_HOLD_MIN~MAX`。
          -> 两份时长彼此不一致，"抽到的值"和"实际按住的时长"根本不是一回事。
        现在：状态机把**它自己抽到/算出的时长**登记进来，闸门用它排 `_precise_release`
        （走写线程的定时队列，~30ms 粒度），"抽到的时长"才真的等于"实际按住时长"。
        一次性：登记后由 `request()` 在受理/拒绝这次 hold 时 pop 掉，绝不跨次复用。
        """
        try:
            self._planned[(str(key).strip().lower(), bool(walk))] = max(0.0, float(sec))
        except Exception:
            pass

    def _take_planned(self, key, walk):
        try:
            return self._planned.pop((str(key).strip().lower(), bool(walk)), None)
        except Exception:
            return None

    def request(self, key, kind, walk=False):
        """kind ∈ {"hold","release","tap","delay_tap"}。返回 True=放行，False=已拒绝/改写。

        walk=True 专给「站桩水平回正 / 回归点位」用（唯一允许的位移例外）：
        它表示"这次方向键是为了回到站桩点"，而不是"转身"，两者在
        「同侧累积硬保护」里的预算不同（转身按最坏时长记，回正按抽到的步长记）。
        """
        k = str(key).strip().lower()
        if kind in ("jump_attack_jump", "jump_attack_key"):
            bot = self.bot
            if not bot or not bot.run or bot.attack_pattern != "jump":
                return False
            if bot.stand_mode and not self._is_stand():
                return False
            if kind == "jump_attack_jump":
                return k == str(bot.jkey).strip().lower() and k not in MOVEMENT_KEYS
            return k not in MOVEMENT_KEYS
        if not self._is_stand():
            return True
        try:
            now = time.monotonic()
        except Exception:
            now = 0.0

        if kind == "release":
            self._walk_keys.discard(k)
            t0 = self._down_t.pop(k, None)
            if t0 is not None:
                # ★ 先按"排定的精确松开时刻"算真实按住时长，再撤定时器（顺序不能反）
                _sec = self._true_hold_sec(k, t0, now)
                self._cancel_precise(k)
                self._settle_dir_hold(self._dir_item.pop(k, None), _sec)
            else:
                self._cancel_precise(k)
                self._dir_item.pop(k, None)
            self._recompute_deadline()
            return True

        if kind == "hold":
            if k in ("up", "down") or k in self.action_keys:
                self.blocked.append((now, k, "hold", "站桩禁止移动/位移类按键"))
                self._log("⛔ 站桩闸门：拒绝按住 [%s]（追怪/后撤/跳/下跳/爬绳/闪现一类），"
                          "站桩只允许点按转身与回归点位" % k, throttle=1.0)
                return False
            if k in DIR_KEYS:
                # ★【R5/R6】先取走状态机登记的一次性"打算按多久"（没有登记就是 None）
                _planned = self._take_planned(k, walk)
                prev = self._down_t.get(k)
                if prev is not None:
                    # 已经在按着了：不重复下发，但要检查是否已经超时
                    if now - prev >= self._hold_max():
                        self.force_release(k, "同一方向键连续按住超过 %.2fs（疑似长按走路）"
                                              % self._hold_max(), now)
                    return False
                # ★ 同方向累积硬保护：窗口内同一侧累计不得超限（防一步步挪到平台边缘）
                #   ★★【修站桩·缺口 G-3】转身与回正**各用一套预算**：
                #      · 转身(walk=False)：want=STAND_TURN_HOLD_MAX，限=STAND_TURN_BIAS_LIMIT(0.40)
                #      · 回正(walk=True) ：want=抽到的回正步长，限=STAND_RECENTER_BIAS_LIMIT(0.60)
                #      （上一版两者共用转身额度，回正被卡到"每 1.5s 只放一步"、
                #        实测只有 4~7px/s，击退后基本回不来。详见 _recenter_bias_limit 注释。）
                _turn_max = self._turn_hold_max()
                _want_bias = self._step_tap() if walk else _turn_max
                _lim_bias = (self._recenter_bias_limit() if walk else self._bias_limit())
                if not self._bias_ok(k, now, _want_bias, walk):
                    _acc = self._accum_of(k, now, walk)
                    self.bias_blocks.append((now, k, _acc, _want_bias))
                    self.blocked.append((now, k, "hold", "同方向累积超限"))
                    self._log("⛔ 站桩闸门：%.1fs 内朝 [%s] 的%s累计按住 %.2fs（再加一次 %.2fs"
                              " 超过上限 %.2fs）—— 拒绝这次动作，防止朝同一侧一步步挪到平台边缘"
                              % (self._bias_window(), k, "回正" if walk else "转身",
                                 _acc, _want_bias, _lim_bias), throttle=1.0)
                    return False
                self._down_t[k] = now
                # ★ walk=True（回正位移）：按"抽到的回正步长"记预算；
                #   walk=False（转身）：按"最长可能按住"记预算 —— 这样"同侧累积"
                #   硬保护判的是最坏情况，不会因为实际按住偏短而放过下一次同侧转身。
                #   ★ 同时把"到期精确松开"排进 KeyCtrl 的定时队列（见 _precise_release）：
                #     · 状态机登记过（plan_hold）-> **就用它登记的时长**（R5：转身随机时长
                #       与 R6：回正远档步长都靠这一条才能真的落地），并夹到
                #       (0, STAND_HOLD_MAX_SEC] —— 这是"任何单次按住 ≤ 0.46s"的结构保证；
                #     · 没登记（别的分支/老调用）-> 兜底：回正抽 RECENTER_HOLD_MIN~MAX，
                #       转身用 STAND_TURN_HOLD_MAX。
                if _planned is not None and float(_planned) > 0.0:
                    _hold_for = min(max(float(_planned), 0.02), self._hold_max())
                elif walk:
                    _hold_for = 0.0
                    try:
                        _hold_for = random.uniform(float(self.bot.RECENTER_HOLD_MIN),
                                                   float(self.bot.RECENTER_HOLD_MAX))
                    except Exception:
                        _hold_for = 0.10
                else:
                    _hold_for = _turn_max
                if walk:
                    self._step_holds.append((now, k, _hold_for))
                    try:
                        self.step_bands.append(
                            (now, k, _hold_for,
                             getattr(self.bot, "_stand_recenter_band", None)))
                    except Exception:
                        pass
                self._dir_item[k] = self._note_dir_hold(
                    k, now, self._step_tap() if walk else _turn_max, walk)
                if walk:
                    self._walk_keys.add(k)
                else:
                    self._walk_keys.discard(k)
                self._precise_release(k, now + _hold_for, "walk" if walk else "turn")
                self._recompute_deadline()
                return True
            return True                      # 与站桩无关的键（技能/buff/药）：放行

        if kind == "tap":
            # ★★ 2026-10-12（用户实测：站桩关掉识别时血药/蓝药被闸门拒掉，只有开识别才喝药）：
            #   药水键**永远放行** —— 按当前绑定**实时**读 bot.hp_key / bot.mp_key，
            #   不依赖 refresh_keys 的调用时机（主程序是在 _start 里才把药水键推给 bot 的，
            #   而闸门在那之前就 refresh 过一轮，shift/ctrl 还留在 action_keys 里 -> 被拒）。
            try:
                _hpk = str(getattr(self.bot, "hp_key", "") or "").strip().lower()
                _mpk = str(getattr(self.bot, "mp_key", "") or "").strip().lower()
                if k and (k == _hpk or k == _mpk):
                    return True
            except Exception:
                pass
            if k in ("up", "down") or k in self.action_keys:
                self.blocked.append((now, k, "tap", "站桩禁止移动/位移类按键"))
                self._log("⛔ 站桩闸门：拒绝点按 [%s]（跳/下跳/爬绳/闪现一类）" % k, throttle=1.0)
                return False
            if k in DIR_KEYS:
                # 转身是 hold+之后 release；这里的 tap 只可能是"回归点位"的挪步
                if walk:
                    _step = self._step_tap()
                    if not self._bias_ok(k, now, _step, True):
                        self.blocked.append((now, k, "tap", "同方向累积超限(回归点位)"))
                        self._log("⛔ 站桩闸门：回归点位朝 [%s] 的累计位移额度已用满，"
                                  "本次挪步跳过（防止一次滑过站桩点）" % k, throttle=1.0)
                        return False
                    self._note_dir_hold(k, now, _step, True)
                    self.step_taps.append((now, k, _step))
                return True
            return True

        if kind == "delay_tap":
            if k in MOVEMENT_KEYS or k in self.action_keys:
                self.blocked.append((now, k, "delay_tap", "站桩禁止定时移动键（可能跨状态残留）"))
                self._log("⛔ 站桩闸门：拒绝定时移动键 [%s]（延迟触发会跨状态残留）" % k,
                          throttle=1.0)
                return False
            return True

        return True

    # ---------- 长按截断 / tick 清道夫 ----------
    def _hold_max(self):
        try:
            return float(getattr(self.bot, "STAND_HOLD_MAX_SEC", 0.46) or 0.46)
        except Exception:
            return 0.46

    def _turn_hold_max(self):
        try:
            return float(getattr(self.bot, "STAND_TURN_HOLD_MAX", 0.40) or 0.40)
        except Exception:
            return 0.40

    def _step_tap(self):
        try:
            lo = float(getattr(self.bot, "STAND_STEP_TAP_MIN", 0.05))
            hi = float(getattr(self.bot, "STAND_STEP_TAP_MAX", 0.14))
            if hi < lo:
                lo, hi = hi, lo
            return random.uniform(lo, hi)
        except Exception:
            return 0.09

    # ---------- 同方向累积硬保护 ----------
    def _bias_window(self):
        try:
            return float(getattr(self.bot, "STAND_TURN_BIAS_WINDOW", STAND_TURN_BIAS_WINDOW)
                         or STAND_TURN_BIAS_WINDOW)
        except Exception:
            return STAND_TURN_BIAS_WINDOW

    def _bias_limit(self):
        try:
            return float(getattr(self.bot, "STAND_TURN_BIAS_LIMIT", STAND_TURN_BIAS_LIMIT)
                         or STAND_TURN_BIAS_LIMIT)
        except Exception:
            return STAND_TURN_BIAS_LIMIT

    def _recenter_bias_limit(self):
        """★【修站桩·缺口 G-3】回正（walk）**单独一套预算**，和转身互不挤占。

        为什么必须分开（这是仿真逼出来的、会直接导致"回正等于没做"的 bug）：
          · 转身的预算语义 = "不允许在一个攻击周期里把两次转身的额度花在同一侧"，
            上限 = 一个转身的最大时长(0.40s)；
          · 回正是**朝站桩点方向**的位移，它自己的位移**不可能把人带离站点**
            （越走越近，且在 |dx| ≤ RECENTER_STOP_PX 就停手），
            所以它不该受"防同侧累积漂移"的约束 —— 那个约束针对的是转身。
          上一版把两者塞进**同一个窗口/同一个上限**里，后果（仿真实测）：
            · 一次回正步长只有 0.025~0.05s，但准入判据用的是转身额度 0.40s，
              于是 `累计(0.03s) + 0.40s > 0.40s` -> **每个 1.5s 窗口只放行一步**；
            · 回正速度被压到 ≈ 4~7px/s，被怪击退 100px 要 15s 以上才回得来 ——
              "唯一能兜住击退的手段"事实上失效；
            · 一次转身(0.40s)之后，同侧的**回正**也会被连带拦 1.5s。
          现在的取值：1.5s 窗口内回正最多累计 0.60s（= 40% 占空比 ≈ 50px/s 上限）。
          这只是"上限"，真正的速度还受 RECENTER_HOLD_MAX(0.05s) 与
          步间隔 RECENTER_GAP_MIN~MAX(0.18~0.32s) 约束（实测 ≈ 25px/s）。
        """
        # ★★ 2026-10-08（用户要求：站桩角色走出点位范围要"马上巡航修正"）：
        #   偏离大（> STAND_RECENTER_URGENT_PX，默认 24px）时**不再受回正额度限制** ——
        #   额度本意是防"小幅来回蹭"，但人已经被打飞/走远还卡额度，就变成回不来了。
        try:
            _dx = abs(float(getattr(self.bot, "_stand_dx_abs", 0.0) or 0.0))
            _urg = float(getattr(self.bot, "STAND_RECENTER_URGENT_PX", 24.0) or 24.0)
            if _dx > _urg:
                return 9e9      # 紧急回正：这一帧不设额度（回正在 |dx|<=停止判据 时自己会停）
        except Exception:
            pass
        try:
            return float(getattr(self.bot, "STAND_RECENTER_BIAS_LIMIT",
                                 STAND_RECENTER_BIAS_LIMIT) or STAND_RECENTER_BIAS_LIMIT)
        except Exception:
            return STAND_RECENTER_BIAS_LIMIT

    def _accum_of(self, key, now, walk=False):
        """某一侧方向键在滑动窗口内的**累计按住时长**（按释放时刻结算）。

        ★ walk=False 只统计"转身"样本，walk=True 只统计"回正"样本 ——
          两套预算互不挤占（见 `_recenter_bias_limit` 的注释）。
        """
        w = self._bias_window()
        self.dir_accum = [x for x in self.dir_accum if now - x[0] <= w]
        return sum(x[2] for x in self.dir_accum
                   if x[1] == key and bool(x[3]) == bool(walk))

    def _bias_ok(self, key, now, want_sec=None, walk=False):
        """再按一次 [key] 会不会让**同一类**动作的同侧累计超过上限。超了就不给按。

        want_sec = 这一次动作**打算**按多久（转身传 STAND_TURN_HOLD_MAX 这一档，
        回归点位/回正传抽到的步长）—— 用"打算"而不是"已发生"来判，否则第一次转身永远
        判得进去，两次转身叠起来才超限，就拦不住"第一次就把额度花掉"的情形。
        walk = True 时用 `_recenter_bias_limit()` 且只和回正样本比。
        """
        try:
            _w = float(want_sec) if want_sec is not None else self._hold_max()
        except Exception:
            _w = self._hold_max()
        if not bool(getattr(self.bot, "STAND_TURN_BIAS_ON", True)):
            return True                      # 仿真对照用：关掉这一层保护
        _lim = self._recenter_bias_limit() if walk else self._bias_limit()
        return (self._accum_of(key, now, walk) + max(0.0, _w)) <= _lim + 1e-9

    def _note_dir_hold(self, key, now, sec=None, walk=False):
        """登记一次"朝某一侧的方向键动作"（转身按住 / 回正按住或点按）。

        返回刚登记的那条样本，供真正抬起时用**实际按住时长**回填（结算更准）。
        样本 = [t, key, sec, walk]（列表，便于回填；第 4 位区分转身/回正预算）。
        """
        try:
            if sec is None:
                sec = self._hold_max()
            item = [now, str(key).strip().lower(), max(0.0, float(sec)), bool(walk)]
            self.dir_accum.append(item)
            return item
        except Exception:
            return None

    def _settle_dir_hold(self, item, actual_sec):
        """方向键真的抬起来了 -> 把这条样本的时长改成实际值（预算结算）。"""
        if item is None:
            return
        try:
            item[2] = max(0.0, float(actual_sec))
            return
        except Exception:
            pass
        try:
            for _i, _x in enumerate(self.dir_accum):
                if _x is item:
                    self.dir_accum[_i] = [item[0], item[1], max(0.0, float(actual_sec)),
                                          item[3]]
                    return
        except Exception:
            pass

    def _recompute_deadline(self):
        if self._down_t:
            self._deadline = min(self._down_t.values()) + self._hold_max()
        else:
            self._deadline = None

    def force_release(self, key, reason, now=None):
        """强制松开一个方向键（走 kc.release 的真实路径，保证物理上也抬起来）。"""
        k = str(key).strip().lower()
        if now is None:
            try:
                now = time.monotonic()
            except Exception:
                now = 0.0
        held = self._down_t.pop(k, None)
        sec = self._true_hold_sec(k, held, now)      # ★ 按排定的精确松开时刻结算
        self._walk_keys.discard(k)
        self._cancel_precise(k)
        self._settle_dir_hold(self._dir_item.pop(k, None), sec)
        self.warnings.append((now, k, sec, reason))
        self.releases.append((now, k, sec))
        self._gate_owned.add(k)
        self._recompute_deadline()
        try:
            self.bot.kc.release(k)           # 真抬起（KeyCtrl.release 走 _send_key）
        except Exception:
            pass
        self._log("⚠️ 站桩闸门：方向键 [%s] 按住 %.0fms 超限，强制抬起（%s）"
                  % (k, sec * 1000.0, reason))
        return True

    def note_turn(self, key, sec, near=None, dx=None):
        """状态机声明"这是一次合法的点按转身"（用于统计/报告，不影响放行）。

        near/dx 只做证据留存（R5：证明"在位附近才随机、偏离时固定 0.20"确实按 |dx| 分流）。
        """
        try:
            self.turn_holds.append((time.monotonic(), str(key).strip().lower(), float(sec)))
            self.turn_samples.append((time.monotonic(), str(key).strip().lower(),
                                      float(sec), near,
                                      (None if dx is None else float(dx))))
        except Exception:
            pass

    def tick(self):
        """每个 tick 调一次：① 超时强抬 ② 清道夫（到期/超时的方向键一律抬起）。
        ★★ 关于"清道夫"的一个重要取舍（必看，否则会误以为它坏了）：
          需求里有两条**互斥**的约束：
            (a) 站桩转身的按住时长必须是 0.20~0.40 秒（用户 2026 指令，为了让游戏认这一次转身）；
            (b) "每个 tick 结束时没有移动键处于按下态"。
          而主循环 tick = **200ms**（`App._schedule_next_tick`）。一次 0.20~0.40s 的按住
          **必然跨过至少一个 tick 边界**，两者不可能同时满足。
          本实现的选择：**保住 (a)**（那是用户明确指定的手感），把 (b) 实现成
            "每个 tick 结束时，任何方向键都**不可能超期**按着"：
              · 到期时刻已到（_precise_release 排的精确松开）-> 抬起；
              · 任一方向键的"本次按住预算"用完（转身 STAND_TURN_HOLD_MAX / 回正 RECENTER_HOLD_MAX）
                -> 抬起 + 告警；
              · 没有登记过预算的野生按住（别的分支偷偷按的）-> **一律抬起**（保守兜底）。
          代价：合法的 0.2~0.4s 转身会跨 1 个 tick 边界（这是 (a) 的必然结果）。
          反过来说：**任何超过 STAND_HOLD_MAX_SEC(0.46s) 的按住在本层不可能存在** ——
          "长按走路"这条路依旧被彻底堵死（这才是"跑出去/掉下去"的物理来源）。
        """
        # ★★ 2026-10-31（代码审查 L1）：这 9 个诊断列表原来**只在退出站桩时 clear**，
        #   一直站桩就一直 append —— 每秒几次到十几次，24 小时能攒几十万条 tuple（几百 MB）。
        #   它们只用于 summary() 报告，留最近 200 条足够；每帧裁一次，O(1) 摊还。
        try:
            for _l in (self.blocked, self.warnings, self.releases, self.turn_holds,
                       self.turn_samples, self.step_bands, self.step_taps,
                       self.bias_blocks, self._step_holds, self.dir_accum):
                _n = len(_l)
                if _n > 200:
                    del _l[:_n - 200]
        except Exception:
            pass
        if not self._is_stand():
            self._down_t.clear()
            self._dir_item.clear()
            self._precise.clear()
            self._deadline = None
            return
        try:
            now = time.monotonic()
        except Exception:
            now = 0.0
        # ① 超时兜底：有键按着的时间超过上限 -> 立刻强抬并告警
        for k, t0 in list(self._down_t.items()):
            if now - t0 >= self._hold_max():
                self.force_release(k, "超过站桩允许的最长按住 %.2fs" % self._hold_max(), now)
        # ② 清道夫：抬起"已到期 / 已超预算 / 没登记预算"的方向键
        try:
            pressed = []
            kc = self.bot.kc
            if hasattr(kc, "get_pressed"):
                pressed = [str(x).lower() for x in (kc.get_pressed() or [])]
            elif hasattr(kc, "_pressed"):
                pressed = [str(x).lower() for x in list(kc._pressed)]
        except Exception:
            pressed = []
        for k in pressed:
            if k not in MOVEMENT_KEYS:
                continue
            t0 = self._down_t.get(k)
            if t0 is None:
                # 野生按住（没有任何分支登记预算）-> 保守：一律抬起
                self._hard_release(k, now, 0.0, "清道夫：未登记预算的野生方向键按住")
                continue
            sec = now - t0
            if sec >= self._hold_max():
                self.force_release(k, "清道夫：按住 %.0fms 超过上限 %.0fms"
                                      % (sec * 1000, self._hold_max() * 1000), now)
                continue
            if self._timer_due(k, now):
                # 精确松开队列里的到期时刻已到（写线程没来得及派发）-> 这里补一次
                self._hard_release(k, now, sec, "清道夫：定时松开到期")
        self._deadline = None

    def _timer_due(self, key, now):
        for _t in self._precise.get(key, []):
            if now >= _t:
                return True
        return False

    def _hard_release(self, key, now, sec, why):
        """真正抬起 + 清状态（回填预算样本）。"""
        t0 = self._down_t.pop(key, None)
        # ★ 预算结算一律用"排定的精确松开时刻"（见 _true_hold_sec 的注释）
        sec = self._true_hold_sec(key, t0, now)
        self._walk_keys.discard(key)
        self._cancel_precise(key)
        self._settle_dir_hold(self._dir_item.pop(key, None), sec)
        self.releases.append((now, key, sec))
        try:
            self.bot.kc.release(key)
        except Exception:
            pass

    # ---------- 统计（给仿真/报告用，运行时不依赖） ----------
    def dir_open(self, key):
        """只查询、不改状态：现在这一侧还允许转身吗？

        ★ 给 `_stand_direction_attack` 用的（**不是**为了绕过闸门）：
          站桩"只打左边/只打右边"是用户设置，但如果一直朝同一侧转身，位移会在同侧累积
          （「同方向累积硬保护」会把后续转身全拦下来）。拦下来之后如果不换个方向，
          人物就彻底不转身、一直朝原来那侧打空气了。
          所以：想要的这一侧额度用完 -> 尝试**反方向**（用户选 left/right 时除外）。
        """
        k = str(key).strip().lower()
        if not self._is_stand():
            return True
        try:
            now = time.monotonic()
        except Exception:
            now = 0.0
        if k not in DIR_KEYS:
            return False
        if k in self._down_t:
            return True                  # 已经按着同一侧，按着就按着
        return self._bias_ok(k, now, self._turn_hold_max())

    def summary(self):
        return {"blocked": len(self.blocked), "warnings": len(self.warnings),
                "forced_releases": len(self.releases), "turn_holds": len(self.turn_holds),
                "step_taps": len(self.step_taps), "bias_blocks": len(self.bias_blocks)}


@dataclass(frozen=True)
class BoardJumpAttack:
    epoch: int
    expires_at: float
    jump: str
    attack: str
    hold_ms: int
    extra_ms: int
    delays_ms: tuple
    gaps_ms: tuple
    followup: tuple | None = None


class KeyCtrl:
    """按键状态记录 + 输入转发：唯一出口是 input_driver.InputManager。

    保留的状态语义（被状态机/智能打怪大量使用，不许改）：
    · hold/release 维护 _pressed 集合 → get_pressed() 返回当前按下的键
    · delay_tap / _drain_timed 提供拟人时序（延迟触发、定时抬起）
    注入一律交给 InputManager（本机 Interception 驱动 / 双机 net）。
    """

    BOARD_JUMP_QUEUE_MAX_AGE = 0.25

    @dataclass(frozen=True)
    class _MovementPress:
        epoch: int
        key: str
        action: str
        hold_revision: int = None
        turn_request_id: int | None = None

    def __init__(self):
        self.hwnd = None
        # ★ 2026-10-12：KeyCtrl 以前**没有日志出口**，但 tap() 在"没拿到窗口句柄"
        #   那条分支里会调 self._log(...) —— 于是那句该打出来的警告直接变成
        #   AttributeError（被外层吞掉 = 用户什么都看不到）。这里补齐。
        self._log_fn = None
        self._last_log_t = 0.0
        self._cmd_queue = queue.Queue()
        self._writer_thread = None
        self._writer_stop = threading.Event()
        self._writer_lifecycle_lock = threading.Lock()
        self._pressed = set()
        self._last_direction_press = (None, 0.0)
        # 新增：专门保护 _pressed 集合的锁，避免多线程并发访问导致 RuntimeError 或按键状态异常
        self._pressed_lock = threading.Lock()
        self._movement_dispatch_lock = threading.Lock()
        self._movement_epoch = 0
        self._movement_hold_revisions = {}
        self._delayed = []      # 延迟触发(tap)，由写线程精细定时
        self._burst = []        # ★ 2026-10-05 攻击轮次"提交"的几下(tap)：release_all 清不掉它
        self._scheduled = []    # 定时抬起(up)，用于拟人点按
        self._human_tap_down = set()  # 拟人tap已发down、正等待定时up的键
        self._tl = threading.Lock()   # 保护 _delayed/_scheduled（UI线程与写线程都会访问）
        self._board_jump_lock = threading.Lock()
        self._board_jump_epoch = 0
        self._board_jump_until = 0.0
        self._board_jump_sent = False
        # 统一输入后端：本机=驱动（Interception），双机=net。
        # ★ 本机没有 SendInput 兜底：驱动不可用时 InputManager 全部空操作并报错，
        #   driver_available 会暴露为 False，界面据此显示"没有任何输入"。
        self._im = InputManager(mode="driver") if InputManager is not None else None
        # ★ 站桩动作闸门：KeyCtrl 是唯一按键出口，闸门就挂在这一层（见 StandGate 类注释）。
        #   这样"以后任何人新增的移动分支"只要走 kc.hold/tap/delay_tap 就必然被拦。
        self._stand_gate = StandGate(None)
        self._start_writer()
        try:
            self._stand_gate.set_log(lambda m: logger.info(m))
        except Exception:
            pass

    def set_hwnd(self, h): self.hwnd = h

    def set_log(self, fn):
        """把界面日志接到 KeyCtrl 上（按键/点击的诊断走这条）。"""
        self._log_fn = fn

    def _log(self, msg, throttle=0.0):
        """带节流的日志出口（★ 2026-10-12 新增，见 __init__ 注释）。"""
        try:
            now = time.monotonic()
            if throttle and (now - float(getattr(self, "_last_log_t", 0.0))) < float(throttle):
                return
            self._last_log_t = now
            fn = getattr(self, "_log_fn", None)
            if callable(fn):
                fn(msg)
            else:
                logger.info(msg)
        except Exception:
            pass

    def _needs_window(self):
        """当前输入后端是否必须"游戏窗口在前台"才能按键。

        ★ 双机模式下脚本机上没有游戏窗口（hwnd 恒为 None）。
          驱动（interception）是把按键直接写进内核输入流，
          网络（net）是把指令发给被控端去注入 —— 这两条都不需要窗口句柄。
          HID 盒子（hidbox）同理：指令发给插在**游戏机**上的盒子，脚本机不需要窗口。
          现在本机只剩驱动一条路，它同样不需要窗口句柄。
          所以不能见到 hwnd 为空就一刀切不按键：那会让双机模式下
          **攻击/跳跃全部失效**（hold/release 没有这个守卫所以走路还正常，
          表现就是"能走但不能打"，很难查）。
        """
        try:
            name = getattr(self._im, "backend_name", "") or ""
        except Exception:
            name = ""
        return name not in ("interception", "net", "hidbox", "hardware", "esp32")

    def set_input_mode(self, mode):
        """将输入方式交给统一输入管理器。"""
        if self._im is not None:
            if mode != self._im.mode:
                self.clear_jump_attack()
                self._last_direction_press = (None, 0.0)
            self._im.set_mode(mode)

    def set_esp32(self, port, target_res):
        if self._im is None or not self._im.set_esp32(port, target_res):
            return False
        self._last_direction_press = (None, 0.0)
        self._esp32_target_res = target_res
        return True

    def _click_via_input(self, hwnd, x, y):
        active_source = Capture._frame_source
        source = getattr(active_source, "inner", active_source)
        kind = getattr(source, "kind", None)
        visual_crop = kind == "capture_card" and getattr(source, "visual_crop", False)
        rect = getattr(source, "_crop_rect", None)
        visual_info = source.info() if visual_crop else None
        if visual_crop:
            capture_issue = getattr(active_source, "capture_issue", None)
            if (rect is None or visual_info.get("signal_status") != "video"
                    or (capture_issue is not None and capture_issue())):
                return False
        if self._im.mode == "esp32" and Capture.using_frame_source():
            target_res = getattr(self, "_esp32_target_res", None)
            if target_res is None:
                return False
            width, height = target_res
            fx = x / (Capture.REF_CLIENT_W - 1)
            fy = y / (Capture.REF_CLIENT_H - 1)
            crop = getattr(source, "crop_frac", None)
            if kind == "vnc" and source.raw_size() == (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H):
                crop = None
            if crop is None and kind == "capture_card":
                raw_size = visual_info.get("raw") if visual_crop else (source.raw_size() if rect else None)
                if raw_size and min(raw_size) >= 8:
                    raw_width, raw_height = raw_size
                    left, top, crop_width, crop_height = rect
                    left = max(0, min(left, raw_width - 8))
                    top = max(0, min(top, raw_height - 8))
                    right = max(left + 8, min(left + crop_width, raw_width))
                    bottom = max(top + 8, min(top + crop_height, raw_height))
                    crop = (left / raw_width, top / raw_height,
                            right / raw_width, bottom / raw_height)
            if visual_crop and (crop is None or source._crop_rect != rect):
                return False
            if crop:
                left, top, right, bottom = crop
                fx = left + fx * (right - left)
                fy = top + fy * (bottom - top)
            x = round(fx * (width - 1))
            y = round(fy * (height - 1))
            hwnd = 0
        return self._im.click(hwnd, x, y)

    def set_input_log(self, fn):
        """把界面日志接到输入管理器上（"驱动不可用"的提示走这条日志）。"""
        self.set_log(fn)          # ★ 2026-10-12：KeyCtrl 自己也留一份（点击诊断要用）
        if self._im is not None:
            self._im.set_log(fn)

    @property
    def input_backend_name(self):
        return self._im.backend_name if self._im is not None else "none"

    @property
    def input_available(self):
        """当前输入通道能不能真的发指令（界面提示用）。"""
        return bool(self._im is not None and self._im.input_available)

    @property
    def driver_available(self):
        return bool(self._im is not None and self._im.driver_available)

    def _start_writer(self):
        with self._writer_lifecycle_lock:
            if self._writer_stop.is_set() or (self._writer_thread and self._writer_thread.is_alive()):
                return
            self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._writer_thread.start()

    def _writer_loop(self):
        buffer = []
        while not self._writer_stop.is_set():
            try:
                # 以~30ms粒度消化"延迟触发/定时抬起"，不依赖UI线程200ms节拍
                self._drain_timed(time.monotonic())
                try:
                    item = self._cmd_queue.get(timeout=0.03)
                    buffer.append(item)
                    # 批量取队列中剩余命令，一次派发（减少后端调用次数）
                    while len(buffer) < 50:
                        try:
                            buffer.append(self._cmd_queue.get_nowait())
                        except queue.Empty:
                            break
                    if len(buffer) >= 50:
                        try:
                            self._dispatch(buffer)
                        except Exception as e:
                            print(f"[ERROR] writer loop flush failed: {e}")
                        buffer = []
                except queue.Empty:
                    if buffer:
                        try:
                            self._dispatch(buffer)
                        except Exception as e:
                            print(f"[ERROR] writer loop flush failed: {e}")
                        buffer = []
            except Exception as e:
                # 兜底：任何意外异常都不能让写线程静默死亡，否则后续按键全部失灵
                print(f"[ERROR] writer loop unexpected: {e}")
                time.sleep(0.02)
                continue
        self._flush_writer_shutdown(buffer)

    def _flush_writer_shutdown(self, remaining):
        while True:
            try:
                remaining.append(self._cmd_queue.get_nowait())
            except queue.Empty:
                break
        self._dispatch(remaining)

    def _dispatch(self, lines):
        """把命令逐条派发给统一输入后端（本机驱动 / 双机网络）。"""
        if self._im is None:
            return
        for line in lines:
            self._dispatch_line(line)

    _ALERT_RELEASE_ALL = object()

    def _dispatch_line(self, line):
        try:
            if line is self._ALERT_RELEASE_ALL:
                self._im.release_all()
                return
            if (self._writer_stop.is_set() or getattr(self, "_alert_inputs_paused", False)) and not (
                    isinstance(line, str) and line.endswith(" up")):
                return
            if isinstance(line, BoardJumpAttack):
                self._dispatch_board_jump_attack(line)
                return
            if isinstance(line, self._MovementPress):
                with self._movement_dispatch_lock:
                    if line.epoch != self._movement_epoch or self._writer_stop.is_set():
                        return
                    if (line.hold_revision is not None
                            and line.hold_revision != self._movement_hold_revisions.get(line.key, 0)):
                        return
                    self._dispatch_key(line.key, line.action, turn_request_id=line.turn_request_id)
                return
            line = str(line).strip()
            if not line:
                return
            parts = line.split()
            if parts[0] == "click":
                if len(parts) >= 3:
                    _ret = None
                    try:
                        _ret = self._click_via_input(self.hwnd, int(parts[1]), int(parts[2]))
                    except Exception as _ce:
                        _ret = "异常:%r" % (_ce,)
                    # ★★ 2026-10-12（用户反馈"只会移动鼠标、发不出点击"）：
                    #   把"谁点的、窗口句柄是什么、走哪个后端、后端返回什么"打出来。
                    #   以前这条链全静默 —— 点了没反应根本没法查。
                    try:
                        _bk = getattr(self._im, "active", None)
                        self._log("[点击] (%s,%s) 窗口=%s 后端=%s 返回=%s"
                                  % (parts[1], parts[2], self.hwnd,
                                     (type(_bk).__name__ if _bk is not None else "None"),
                                     _ret), throttle=2.0)
                    except Exception:
                        pass
                return
            if parts[0] == "moverel":
                if len(parts) >= 3:
                    self._im.mouse_move_rel(int(parts[1]), int(parts[2]))
                return
            if len(parts) >= 2:
                self._dispatch_key(parts[0], parts[1])
        except Exception as e:
            print(f"[WARN] dispatch line failed: {line!r} {e}")

    def _dispatch_key(self, key, action, *, turn_request_id=None):
        if action == "down":
            sent = self._im.key_down(key)
        elif action == "tap":
            sent = self._im.tap(key)
        elif action == "up":
            self._im.key_up(key)
            return
        else:
            return
        if sent and key in ("left", "right"):
            sent_at = time.monotonic()
            self._last_direction_press = (key, sent_at)
            if turn_request_id is not None:
                self._last_turn_ack = (turn_request_id, key, sent_at)

    def last_direction_press(self):
        return self._last_direction_press

    def last_turn_ack(self):
        return getattr(self, "_last_turn_ack", None)

    def _ensure_writer(self):
        if self._writer_thread is None or not self._writer_thread.is_alive():
            self._start_writer()

    def _queue_key(self, key, action, *, hold_revision=None, turn_request_id=None):
        normalized = str(key).strip().lower()
        if action in ("down", "tap") and normalized in MOVEMENT_KEYS:
            self._cmd_queue.put(self._MovementPress(self._movement_epoch, key, action, hold_revision, turn_request_id))
            trace = getattr(self, "_group_direction_trace", None)
            if trace is not None and normalized in ("left", "right"):
                trace.append((normalized, action, time.monotonic()))
        else:
            self._cmd_queue.put(f"{key} {action}")

    def _send_key(self, key, down=True, *, hold_revision=None, turn_request_id=None):
        self._ensure_writer()
        self._queue_key(key, "down" if down else "up", hold_revision=hold_revision, turn_request_id=turn_request_id)

    def hold(self, key, walk=False, *, turn_request_id=None):
        # ★ 站桩闸门：唯一按键出口上的强制关卡（拒绝/改写/记录）。见 StandGate 类注释。
        #   walk=True 表示"这次按住是回正位移"，不是转身（见 StandGate.request 注释）
        if not self._stand_gate.request(key, "hold", walk=walk):
            return
        with self._pressed_lock:
            if key in self._pressed: return
            hold_revision = None
            if str(key).strip().lower() in MOVEMENT_KEYS:
                hold_revision = self._movement_hold_revisions.get(key, 0)
            self._send_key(key, True, hold_revision=hold_revision, turn_request_id=turn_request_id)
            self._pressed.add(key)

    def release(self, key):
        # ★ 抬起永远放行（闸门自己也靠它把按键真的抬起来）
        self._stand_gate.request(key, "release")
        with self._movement_dispatch_lock, self._pressed_lock:
            if key not in self._pressed: return
            if str(key).strip().lower() in MOVEMENT_KEYS:
                # 同键重新按住时，只派发新一轮的按下；抬键仍按队列顺序执行。
                self._movement_hold_revisions[key] = self._movement_hold_revisions.get(key, 0) + 1
            self._send_key(key, False)
            self._pressed.discard(key)

    def tap(self, key, human=True, walk=False):
        """拟人点按：提交按下，返回写线程计划抬键的 monotonic 时刻。
        human=False 时发送原生 tap，没有计划抬键时刻。

        ★ walk=True 只由「站桩回归点位」传：站桩闸门据此把它算作"允许的点按挪步"。
        """
        # ★ 站桩闸门：方向/位移类按键在站桩下要么被拒绝、要么被记成"点按挪步"
        if not self._stand_gate.request(key, "tap", walk=walk):
            return
        # ★ 双机模式下没有 hwnd，但驱动/网络后端照样能按键 —— 不能在这里 return，
        #   否则攻击和跳跃会静默失效（走路用的是 hold/release，不受影响）。
        if not self.hwnd and self._needs_window():
            self._log("⚠️ 按键没发出去：当前输入通道需要游戏窗口在前台，但脚本没拿到窗口句柄 "
                      "（攻击/跳跃这类点按会全部失效，走路不受影响）—— 请重新点【查找窗口】连接游戏",
                      throttle=5.0)
            return
        self._ensure_writer()
        # 不进_pressed（它会自行定时抬起）；先清掉同键残留抬起，避免时序叠加
        with self._tl:
            if not human:
                self._queue_key(key, "tap")
                return
            self._scheduled = [t for t in self._scheduled if t[1] != key]
            self._human_tap_down.add(key)
            release_at = time.monotonic() + Human.tap_hold()
            self._scheduled.append((release_at, key, "up"))
            self._queue_key(key, "down")
            return release_at

    def click(self, x, y):
        self._ensure_writer()
        self._cmd_queue.put(f"click {int(x)} {int(y)}")

    def mouse_move_rel(self, dx, dy):
        """将相对鼠标移动放入输入队列。"""
        self._ensure_writer()
        self._cmd_queue.put(f"moverel {int(dx)} {int(dy)}")

    def release_all(self):
        self._cancel_board_jump_attack()
        # 先作废写线程尚未派发的方向键，再排入抬键。
        with self._movement_dispatch_lock, self._pressed_lock, self._tl:
            self._movement_epoch += 1
            keys_to_release = self._pressed | self._human_tap_down
            self._pressed.clear()
            self._human_tap_down.clear()
            self._scheduled.clear()
            self._delayed.clear()
            for key in keys_to_release:
                self._send_key(key, False)

    def pause_for_local_alert(self):
        self._alert_inputs_paused = True
        self.clear_delayed()
        self.release_all()
        # 让写线程在最后一次已经开始的按键之后释放键鼠。
        self._ensure_writer()
        self._cmd_queue.put(self._ALERT_RELEASE_ALL)

    def delay_tap(self, key, delay_sec):
        # ★ 站桩闸门：定时移动键会跨状态残留（比如进站桩前挂的"二段跳"），站桩下一律拒绝
        if not self._stand_gate.request(key, "delay_tap"):
            return
        with self._tl:
            self._delayed.append((time.monotonic() + delay_sec, key, "tap"))
    def clear_delayed(self):
        """加锁清理延迟触发和定时抬起队列，避免与写线程操作冲突"""
        self._cancel_board_jump_attack()
        with self._tl:
            self._delayed.clear()
            self._scheduled.clear()
            self._burst.clear()      # ★ 停止/复位时，欠的攻击也一起作废

    def commit_taps(self, key, delays):
        """★ 2026-10-05（用户要求"设置打 2 次就必须打够 2 次"）：
        把一轮攻击里剩下的几下排进一个**独立队列**。

        它和 delay_tap 的区别只有一个，但很关键：**release_all() 不会清掉它**。
        用户实测"有时候只打一次就掉头走了" —— 怪一没、人一交接回巡航，
        `_smart_exit() -> kc.release_all()` 会把排好的那几下连同队列一起清掉。
        这里单独放一份，保证这一轮欠的攻击一定打得出去。
        要取消只有 clear_delayed()（停止/复位）或 clear_burst()（爬绳让路）。
        """
        try:
            with self._tl:
                _t0 = time.monotonic()
                for _d in delays:
                    self._burst.append((_t0 + float(_d), key, "tap"))
        except Exception:
            pass

    def clear_burst(self):
        """只清掉"欠的攻击轮次"，不碰别的延迟键（爬绳让路用）。"""
        try:
            with self._tl:
                self._burst.clear()
        except Exception:
            pass

    def queue_jump_attack(self, steps):
        """Queue ordered jump and attack presses cleared by release_all or stop."""
        if not self.hwnd and self._needs_window():
            return False
        self._ensure_writer()
        with self._tl:
            now = time.monotonic()
            self._delayed.extend((now + delay, key, kind) for delay, key, kind in steps)
        return True

    def board_jump_selected(self):
        return self._im is not None and self._im.mode == "esp32"

    def board_jump_active(self):
        return time.monotonic() < self._board_jump_until

    def queue_board_jump_attack(self, jump, attack, hold_ms, extra_ms, delays_ms, gaps_ms, *, followup=None):
        if not self._im.esp32_jump_available():
            self._log("ESP32-S3 跳攻未就绪，请检查串口连接和固件版本。", throttle=3.0)
            return False
        self._ensure_writer()
        with self._board_jump_lock:
            if self.board_jump_active():
                return False
            self._board_jump_epoch += 1
            expires_at = time.monotonic() + self.BOARD_JUMP_QUEUE_MAX_AGE
            command = BoardJumpAttack(self._board_jump_epoch, expires_at, jump, attack, hold_ms, extra_ms,
                                      tuple(delays_ms), tuple(gaps_ms), followup)
            self._board_jump_until = expires_at
            self._board_jump_sent = False
            self._cmd_queue.put(command)
        return True

    def _dispatch_board_jump_attack(self, command):
        with self._board_jump_lock:
            if command.epoch != self._board_jump_epoch or self._board_jump_sent:
                return
            try:
                if not self.board_jump_selected():
                    return
                if (not self._stand_gate.request(command.jump, "jump_attack_jump")
                        or not self._stand_gate.request(command.attack, "jump_attack_key")):
                    return
                if self._writer_stop.is_set() or time.monotonic() >= command.expires_at:
                    return
                if not self._im.jump_attack(command.jump, command.attack, command.hold_ms, command.extra_ms,
                                            command.delays_ms, command.gaps_ms):
                    self._log("ESP32-S3 未接受跳攻指令。", throttle=3.0)
                    return
                now = time.monotonic()
                hold = command.hold_ms
                extra = command.extra_ms
                duration = board_jump_duration_ms(hold, extra, command.delays_ms, command.gaps_ms)
                self._board_jump_sent = True
                self._board_jump_until = now + duration / 1000 + 0.06
                if command.followup:
                    key, delays = command.followup
                    # 以板载序列确认时刻为准，等跳攻抬键后再由主机补按。
                    release_delay = self._board_jump_until - now
                    self.commit_taps(key, (release_delay + delay for delay in delays))
                    self._board_jump_until += delays[-1] + .20
            finally:
                if not self._board_jump_sent:
                    self._board_jump_until = 0.0

    def _cancel_board_jump_attack(self):
        with self._board_jump_lock:
            self._board_jump_epoch += 1
            active = self._board_jump_sent
            self._board_jump_sent = False
            self._board_jump_until = 0.0
            if active and self.board_jump_selected():
                self._im.cancel_jump_attack()

    def clear_jump_attack(self):
        self._cancel_board_jump_attack()
        with self._tl:
            self._delayed[:] = [item for item in self._delayed if not item[2].startswith("jump_attack_")]

    def _drain_timed(self, now):
        """把到期的 延迟tap(_delayed) 与 定时抬起(_scheduled) 入队（写线程~30ms调用）。
        加锁：UI线程tick_flush与写线程可能同时调用，避免重复入队/remove报错。"""
        due_all = []
        with self._tl:
            for bucket in (self._delayed, self._scheduled, self._burst):
                due = [t for t in bucket if now >= t[0]]
                for ts, key, action in due:
                    bucket.remove((ts, key, action))
                    if bucket is self._scheduled:
                        self._human_tap_down.discard(key)
                    if action.startswith("jump_attack_"):
                        if not self._stand_gate.request(key, action):
                            continue
                        if key in self._human_tap_down:
                            bucket.append((now + 0.03, key, action))
                            continue
                        self._human_tap_down.add(key)
                        self._scheduled.append((now + Human.tap_hold(), key, "up"))
                        self._queue_key(key, "down")
                        continue
                    if bucket is self._burst:
                        # ★★ 2026-10-05（用户实测"攻击技能按下的时间太短，游戏有时候识别不到"）：
                        #   攻击轮次里剩下的几下以前走的是原生 tap（按下抬起几毫秒），
                        #   比拟人的 0.12~0.20 秒还短得多，游戏经常不认。
                        #   这里改成和普通点按一样：先按下，再定时抬起。
                        # ★★ 2026-10-06（用户实测"设置打几次还是不行"）——**真凶在这里**：
                        #   提交的间隔是 0.08~0.20 秒，而每一下要按住 0.12~0.20 秒，
                        #   间隔经常比按住还短 -> 这一下"按下"时上一个的"抬起"还没到，
                        #   键盘状态**没有变化**，游戏根本收不到新的一次按键（看着就是只打了一下）。
                        #   这里加一道硬保证：同一个键还按着（或还有待抬起的 up）就顺延 50ms 再说。
                        if key in self._human_tap_down or any(
                                _t[1] == key and _t[2] == "up" for _t in self._scheduled):
                            bucket.append((now + 0.05, key, "tap"))
                            continue
                        self._human_tap_down.add(key)
                        self._scheduled.append((now + Human.tap_hold(), key, "up"))
                        due_all.append((key, "down"))
                        continue
                    due_all.append((key, action))
            for key, action in due_all:
                self._queue_key(key, action)

    def _process_delayed(self):
        self._drain_timed(time.monotonic())

    def tick_flush(self):
        self._process_delayed()

    def get_pressed(self):
        with self._pressed_lock:
            return list(self._pressed)

    def movement_active(self):
        with self._pressed_lock, self._tl:
            return bool(MOVEMENT_KEYS & (self._pressed | self._human_tap_down))

    def stop_writer(self):
        # 退出时由同一个写线程按序派发剩余抬键，包括它已经取出的那一批。
        with self._writer_lifecycle_lock:
            writer = self._writer_thread
            stopping = self._writer_stop.is_set()
            if writer is not None and not writer.is_alive():
                writer = self._writer_thread = None
            self._writer_stop.set()
        if writer is None:
            if not stopping:
                self._flush_writer_shutdown([])
            return
        writer.join(timeout=1.0)
        if writer.is_alive():
            logger.warning("写线程未在1秒内退出，保留引用，等待进程退出")
        else:
            self._writer_thread = None


# ========== 截图 ==========
class Capture:
    # 所有识别区域(小地图/血蓝条/击杀/组队)的偏移都是在“游戏客户区=1366x768”下标定的。
    # 换电脑后若分辨率或Windows显示缩放(DPI)不同，客户区物理尺寸会变，必须按比例换算，
    # 并把截图缩回参考尺寸，保证下游模板匹配与坐标始终处于同一套1366x768坐标系。
    REF_CLIENT_W = 1366
    REF_CLIENT_H = 768
    _sct = None
    _lock = threading.Lock()
    _ref_count = 0

    _sct_created_at = 0
    SCT_MAX_AGE = 14400  # C1修复：每4小时重建mss实例，释放GDI资源防内存泄漏

    # ★ 双机模式：设了帧源之后，所有 client() 都从**帧源**取整帧再裁，
    #   不再碰本机屏幕、也不需要 hwnd。小地图/血蓝/击杀/组队全部因此免改。
    #   帧源本身已经归一化到 1366x768，正好就是下面这些偏移量用的参考坐标系。
    _frame_source = None
    # 双机/采集卡检测线程：一个 tick 内所有小检测器共享同一张最新帧，
    # 避免黄点/血蓝/击杀分别拿到不同时间点的画面。
    _tick_frame = None

    @classmethod
    def set_frame_source(cls, src):
        """切换画面来源。src=None 表示回到本机 mss 抓窗口。"""
        cls._frame_source = src

    @classmethod
    def begin_detection_tick(cls):
        """双机/采集卡模式一次检测周期只取一张最新帧。"""
        cls._tick_frame = None
        if cls._frame_source is None:
            return None
        try:
            source = cls._frame_source
            cls._tick_frame = getattr(source, "grab_action_frame", source.grab)()
        except Exception:
            cls._tick_frame = None
        return cls._tick_frame

    @classmethod
    def end_detection_tick(cls):
        cls._tick_frame = None

    @classmethod
    def frame_source_age(cls):
        src=cls._frame_source
        try:
            fn=getattr(src,"frame_age",None)
            return float(fn()) if fn else None
        except Exception:return None

    @classmethod
    def frame_source_seq(cls):
        src=cls._frame_source
        try:
            fn=getattr(src,"frame_seq",None)
            return int(fn()) if fn else None
        except Exception:return None

    @classmethod
    def using_frame_source(cls):
        return cls._frame_source is not None

    @classmethod
    def ready(cls, hwnd=None):
        """现在能不能取到画面？

        ★ 双机模式的坑：以前各处都写成「没有 hwnd 就不干活」，
          可是脚本机上根本没有游戏窗口（hwnd 恒为 None），
          于是小地图/血蓝/击杀这几个走 Capture 的检测器全部静默失效 ——
          表现为"怪物能识别（那条走 VisionPanel），但小地图和血蓝一直空着"。
          设了帧源就不需要 hwnd，这里统一判断，别再各写各的。
        """
        return cls._frame_source is not None or bool(hwnd)

    def _grab_from_source(self):
        """从帧源取一帧（已归一化到参考尺寸）。检测 tick 期间优先复用同一张帧。"""
        try:
            if Capture._tick_frame is not None:
                return Capture._tick_frame
            src = Capture._frame_source
            return getattr(src, "grab_action_frame", src.grab)() if src is not None else None
        except Exception:
            return None

    def __init__(self):
        with Capture._lock:
            if Capture._sct is None or (time.monotonic() - Capture._sct_created_at) > Capture.SCT_MAX_AGE:
                if Capture._sct is not None:
                    try:
                        Capture._sct.close()
                    except Exception:
                        pass
                    Capture._sct = None  # MINOR-1修复：先置空，防止mss()抛异常后保留已关闭实例
                Capture._sct = MSS()
                Capture._sct_created_at = time.monotonic()
            # m3修复：确保mss实例创建成功后才递增引用计数
            if Capture._sct is not None:
                Capture._ref_count += 1
        self.sct = Capture._sct

    def region(self, d):
        with Capture._lock:
            try:
                # R2修复：使用 Capture._sct 而非 self.sct，防止 mss 重建后陈旧引用导致静默失效
                return cv2.cvtColor(np.array(Capture._sct.grab(d)), cv2.COLOR_BGRA2BGR)
            except Exception:
                return None

    def client_size(self, hwnd):
        """返回客户区左上角屏幕坐标(物理)与客户区宽高(物理)。"""
        if Capture._frame_source is not None:
            try:
                sz = Capture._frame_source.raw_size() or (Capture.REF_CLIENT_W,
                                                          Capture.REF_CLIENT_H)
                return 0, 0, int(sz[0]), int(sz[1])
            except Exception:
                return 0, 0, Capture.REF_CLIENT_W, Capture.REF_CLIENT_H
        with Capture._lock:
            cx, cy = win32gui.ClientToScreen(hwnd, (0, 0))
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
        return cx, cy, cw, ch

    def client_scale(self, hwnd):
        """实际客户区相对参考1366x768的横/纵缩放比；拿不到时按1.0处理。"""
        if Capture._frame_source is not None:
            return 1.0, 1.0      # 帧源已经归一化到参考尺寸了
        try:
            _, _, cw, ch = self.client_size(hwnd)
            if cw and ch and cw >= 100 and ch >= 100:
                return cw / Capture.REF_CLIENT_W, ch / Capture.REF_CLIENT_H
        except Exception:
            pass
        return 1.0, 1.0

    def client(self, hwnd, ox=0, oy=0, w=None, h=None, normalize=True):
        """按客户区实际尺寸缩放偏移去抓图；normalize=True时再缩回参考尺寸，
        使小地图坐标、血蓝条、模板匹配在任何分辨率/DPI下都与开发机一致。

        ★ 双机模式下（设了帧源）改为「取整帧 -> 按参考坐标裁」，
          不需要 hwnd，也不再碰本机屏幕。
        """
        # ---- 双机：从帧源取整帧再裁 ----
        if Capture._frame_source is not None:
            try:
                img = self._grab_from_source()
                if img is None:
                    return None
                H, W = img.shape[:2]
                # 帧源已归一化，所以偏移量直接用（参考坐标系）
                sx = W / float(Capture.REF_CLIENT_W) if Capture.REF_CLIENT_W else 1.0
                sy = H / float(Capture.REF_CLIENT_H) if Capture.REF_CLIENT_H else 1.0
                x1 = max(0, int(round(ox * sx)))
                y1 = max(0, int(round(oy * sy)))
                x2 = W if not w else min(W, x1 + max(1, int(round(w * sx))))
                y2 = H if not h else min(H, y1 + max(1, int(round(h * sy))))
                if x2 <= x1 or y2 <= y1:
                    return None
                crop = img[y1:y2, x1:x2]
                if normalize and w and h:
                    tw, th = int(round(w)), int(round(h))
                    if crop.shape[1] != tw or crop.shape[0] != th:
                        interp = (cv2.INTER_AREA if crop.shape[1] >= tw
                                  else cv2.INTER_LINEAR)
                        crop = cv2.resize(crop, (tw, th), interpolation=interp)
                return crop
            except Exception:
                return None
        # ---- 本机：抓屏幕 ----
        if not hwnd: return None
        try:
            cx, cy, cw, ch = self.client_size(hwnd)
            if cw and ch and cw >= 100 and ch >= 100:
                sx, sy = cw / Capture.REF_CLIENT_W, ch / Capture.REF_CLIENT_H
            else:
                sx, sy = 1.0, 1.0
            pl = cx + ox * sx
            pt = cy + oy * sy
            pw = (w * sx) if w else cw
            ph = (h * sy) if h else ch
            img = self.region({"left": int(round(pl)), "top": int(round(pt)),
                               "width": max(1, int(round(pw))),
                               "height": max(1, int(round(ph)))})
            if img is None:
                return None
            # 缩回标定所用的参考尺寸，下游无需感知实际分辨率
            if normalize and w and h:
                tw, th = int(round(w)), int(round(h))
                if img.shape[1] != tw or img.shape[0] != th:
                    interp = cv2.INTER_AREA if (img.shape[1] >= tw) else cv2.INTER_LINEAR
                    img = cv2.resize(img, (tw, th), interpolation=interp)
            return img
        except Exception:
            return None

    def close(self):
        with Capture._lock:
            # 防御性编程：确保引用计数不会变为负数（尽管当前锁已保证安全）
            Capture._ref_count = max(0, Capture._ref_count - 1)
            if Capture._ref_count <= 0 and Capture._sct is not None:
                try:
                    Capture._sct.close()
                except Exception:
                    pass
                Capture._sct = None

# ========== 黄点追踪 ==========
class YellowDot:
    DEFAULT_MINIMAP = dict(zip(("left", "top", "width", "height"), DEFAULT_MINIMAP_RECT))
    MATCH_THRESHOLD = 0.40
    SEARCH_RADIUS = 70
    STATIC_TIMEOUT = 3.0
    STATIC_DIST = 4.0
    LOCK_LOST_MAX = 8
    COHERENCY_THRESHOLD = 0.5

    def __init__(self):
        self._minimap = dict(self.DEFAULT_MINIMAP)
        self.cap = Capture(); self.hwnd = None
        self.tpl = None
        self.tpl_path = None
        self._pos_lock = threading.Lock()
        self.last_detected_pos = None
        self.locked_pos = None
        self.lock_start_time = 0
        self.lock_lost_count = 0
        self.candidates_history = deque(maxlen=8)
        self.static_start_pos = None
        self.static_timer_start = time.monotonic()
        self.last_blank = False

    def set_minimap_rect(self, left=None, top=None, width=None, height=None):
        """动态设置小地图截图区域偏移和尺寸"""
        if left is not None:
            self._minimap["left"] = left
        if top is not None:
            self._minimap["top"] = top
        if width is not None:
            self._minimap["width"] = width
        if height is not None:
            self._minimap["height"] = height

    def get_minimap_rect(self):
        return dict(self._minimap)

    def _calc_coherency(self, recent):
        if len(recent) < 3:
            return 1.0
        p1, p2, p3 = recent[-3], recent[-2], recent[-1]
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = p3[0] - p2[0], p3[1] - p2[1]
        d1 = math.hypot(dx1, dy1)
        d2 = math.hypot(dx2, dy2)
        if d1 < 2 and d2 < 2:
            return 1.0
        if d1 < 0.1 or d2 < 0.1:
            return 0.5
        dot = dx1 * dx2 + dy1 * dy2
        cos_angle = max(-1.0, min(1.0, dot / (d1 * d2)))
        return (cos_angle + 1) / 2

    def set_hwnd(self, h): self.hwnd = h
    def close(self): self.cap.close()

    def load(self, path):
        try:
            with open(path, "rb") as f:
                data = f.read()
            arr = np.frombuffer(data, np.uint8)
            tpl = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if tpl is None: return False, f"无法读取模板: {path}"
            self.tpl = tpl
            self.tpl_path = path
            return True, f"模板 OK ({tpl.shape[1]}, {tpl.shape[0]})"
        except Exception as e:
            return False, str(e)

    def detect(self, *, observed_only=False):
        # [诊断] 探针：写文件（默认关；config.json 里 "debug_probe": true 才开）。
        #   当初排查"首帧竞态"时加的临时诊断，排查已结束 —— 不能一直写盘。
        if _DEBUG_PROBE:
            try:
                import os as _os
                _pf = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "debug_probe.log")
                def _w(msg):
                    with open(_pf, "a", encoding="utf-8") as _f:
                        _f.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
                if not hasattr(self, "_probe_t") or (time.monotonic() - self._probe_t) > 2.0:
                    self._probe_t = time.monotonic()
                    _w("🔍 detect()被调 ready=%s tpl=%s frame_source=%s hwnd=%s" % (
                        Capture.ready(self.hwnd), self.tpl is not None,
                        Capture._frame_source is not None, self.hwnd))
            except Exception:
                def _w(msg): pass
        else:
            def _w(msg): pass
        if not Capture.ready(self.hwnd) or self.tpl is None:
            return False, None, 0.0, None
        wide = False
        if self._minimap == self.DEFAULT_MINIMAP:
            frame = self.cap.client(self.hwnd, w=Capture.REF_CLIENT_W,
                                    h=self._minimap["top"] + self._minimap["height"])
            if frame is not None:
                left, top, width, height = minimap_rect(frame)
                wide = width > self.DEFAULT_MINIMAP["width"]
                img = frame[top:top + height, left:left + width]
            else:
                img = None
        else:
            img = self.cap.client(self.hwnd, ox=self._minimap["left"],
                                  oy=self._minimap["top"], w=self._minimap["width"],
                                  h=self._minimap["height"])
        if img is None or not img.size:
            _w("🔍 client()返回None（帧没拿到）")
            return False, None, 0.0, None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            _body = gray[gray.shape[0] // 3:, :]
            if _body.size and (float((_body > 16).mean()) < 0.02
                               or float(_body.std()) < 2.0):
                self.last_blank = True
                _w("🔍 空白判定命中（小地图图被当成空白）img=%s body>16=%.3f std=%.2f" % (
                    img.shape, float((_body > 16).mean()), float(_body.std())))
                return False, None, 0.0, img
        except Exception:
            pass
        self.last_blank = False
        h, w = self.tpl.shape
        if gray.shape[0] < h or gray.shape[1] < w:
            return False, None, 0.0, img
        wide_scores = wide_minimap_dot_scores(img, gray, self.tpl) if wide else None
        now = time.monotonic()

        pos = None
        max_val = 0.0
        with self._pos_lock:
            last_pos = self.last_detected_pos
        if last_pos is not None:
            cx0, cy0 = last_pos
            x1 = max(0, int(cx0 - self.SEARCH_RADIUS))
            y1 = max(0, int(cy0 - self.SEARCH_RADIUS))
            x2 = min(gray.shape[1], int(cx0 + self.SEARCH_RADIUS + w))
            y2 = min(gray.shape[0], int(cy0 + self.SEARCH_RADIUS + h))
            if x2 - x1 >= w and y2 - y1 >= h:
                if wide_scores is None:
                    res = cv2.matchTemplate(gray[y1:y2, x1:x2], self.tpl, cv2.TM_CCOEFF_NORMED)
                else:
                    res = wide_scores[y1:y2 - h + 1, x1:x2 - w + 1]
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= self.MATCH_THRESHOLD:
                    pos = (x1 + max_loc[0] + w / 2, y1 + max_loc[1] + h / 2)
        if pos is None:
            res = (wide_scores if wide_scores is not None
                   else cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED))
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            # [临时诊断] 写文件
            if not hasattr(self, "_dbg_t") or (time.monotonic() - self._dbg_t) > 2.0:
                self._dbg_t = time.monotonic()
                _w("🔍 max_val=%.3f 阈值=%.2f img=%s" % (max_val, self.MATCH_THRESHOLD, img.shape))
            if max_val >= self.MATCH_THRESHOLD:
                pos = (max_loc[0] + w / 2, max_loc[1] + h / 2)

        if pos is not None:
            if self.static_start_pos is None:
                self.static_start_pos = pos
                self.static_timer_start = now
            else:
                dx = pos[0] - self.static_start_pos[0]
                dy = pos[1] - self.static_start_pos[1]
                dist = math.hypot(dx, dy)
                if dist < self.STATIC_DIST:
                    if now - self.static_timer_start >= self.STATIC_TIMEOUT:
                        res_full = (wide_scores if wide_scores is not None
                                    else cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED))
                        _, full_val, _, full_loc = cv2.minMaxLoc(res_full)
                        full_pos = (full_loc[0] + w/2, full_loc[1] + h/2)
                        verify_dist = math.hypot(full_pos[0]-pos[0], full_pos[1]-pos[1])
                        if full_val >= self.MATCH_THRESHOLD and verify_dist < 8:
                            self.static_timer_start = now
                        else:
                            self._reset_lock()
                            with self._pos_lock:
                                self.last_detected_pos = None
                            return False, None, max_val, img
                else:
                    self.static_start_pos = pos
                    self.static_timer_start = now
            with self._pos_lock:
                self.last_detected_pos = pos

        with self._pos_lock:
            self.candidates_history.append(pos)
            recent = [p for p in self.candidates_history if p is not None]
            if len(recent) >= 3:
                coherency = self._calc_coherency(recent)
                if coherency > self.COHERENCY_THRESHOLD:
                    new_pos = recent[-1]
                    if self.locked_pos is None:
                        self.locked_pos = new_pos
                        self.lock_start_time = now
                        self.lock_lost_count = 0
                    else:
                        self.locked_pos = new_pos
                        self.lock_lost_count = 0

            if self.locked_pos is not None:
                if pos is None:
                    self.lock_lost_count += 1
                    if self.lock_lost_count >= self.LOCK_LOST_MAX:
                        self._reset_lock()

        if observed_only:
            if pos is None or max_val < .70:
                return False, None, max_val, img
            return True, pos, max_val, img
        if wide and pos is None:
            return False, None, max_val, img
        if self.locked_pos is not None:
            return True, (int(self.locked_pos[0]), int(self.locked_pos[1])), max_val, img
        elif pos is not None:
            return False, (int(pos[0]), int(pos[1])), max_val, img
        else:
            return False, None, max_val, img

    def _reset_lock(self):
        self.locked_pos = None
        self.lock_start_time = 0
        self.lock_lost_count = 0
        self.candidates_history.clear()
        self.static_start_pos = None
        self.static_timer_start = time.monotonic()

class KillDet:
    MATCH_THRESHOLD = 0.4
    DEDUP_INTERVAL = 1.5
    # 问题9修复：经验值弹出区域改用“客户区相对坐标”，所有地图通用，窗口移动也不会错位
    # （数值来自游戏内取点工具：left=1269 top=526 width=92 height=90）
    REGION = {"ox": 1269, "oy": 526, "w": 92, "h": 90}

    def __init__(self):
        self.cap = Capture(); self.hwnd = None
        self.tpl = None
        self.tpl_path = None
        self._last_kill_t = 0
    def set_hwnd(self, h): self.hwnd = h
    def load_template(self, path):
        # 问题6修复：只用模板匹配，不再有颜色兜底，模板缺失就明确返回失败
        try:
            with open(path, "rb") as f:
                data = f.read()
            arr = np.frombuffer(data, np.uint8)
            tpl = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if tpl is not None:
                self.tpl = tpl
                self.tpl_path = path
                return True, f"经验值模板 OK ({tpl.shape[1]}, {tpl.shape[0]})"
        except Exception:
            pass
        self.tpl = None
        return False, "经验值模板加载失败，将无法识别击杀（请检查模板文件）"
    def detect(self):
        # 没有画面来源或没有模板时直接不识别（不再降级颜色检测，避免假击杀）
        # 有帧源（采集卡/推流）时不需要窗口
        if not Capture.ready(self.hwnd) or self.tpl is None:
            return False
        now = time.monotonic()
        if now - self._last_kill_t < self.DEDUP_INTERVAL:
            return False
        # 客户区相对坐标截图，跟随窗口移动
        img = self.cap.client(self.hwnd,
                               ox=self.REGION["ox"], oy=self.REGION["oy"],
                               w=self.REGION["w"], h=self.REGION["h"])
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = self.tpl.shape
        if gray.shape[0] < h or gray.shape[1] < w:
            return False
        res = cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if max_val >= self.MATCH_THRESHOLD:
            self._last_kill_t = now
            return True
        return False
    def close(self):
        self.cap.close()

class HpMpDet:
    HP_REGION = {"ox": 505, "oy": 748, "w": 105, "h": 10}
    MP_REGION = {"ox": 614, "oy": 748, "w": 104, "h": 10}
    _HUD_REGION = {"ox": 500, "oy": 744, "w": 223, "h": 17}

    def __init__(self):
        self.cap = Capture()
        self.hwnd = None
        self.hp_region = dict(self.HP_REGION)
        self.mp_region = dict(self.MP_REGION)

    def set_hwnd(self, h): self.hwnd = h

    def _hud_region(self):
        ax = self.hp_region["ox"] - self.HP_REGION["ox"]
        ay = self.hp_region["oy"] - self.HP_REGION["oy"]
        for observed, reference in ((self.hp_region, self.HP_REGION), (self.mp_region, self.MP_REGION)):
            if (observed["ox"], observed["oy"], observed["w"], observed["h"]) != (
                    reference["ox"] + ax, reference["oy"] + ay, reference["w"], reference["h"]):
                return None
        region = dict(self._HUD_REGION)
        region["ox"] += ax
        region["oy"] += ay
        return region

    @staticmethod
    def _has_cw_bezels(gray):
        for first, last in ((8, 108), (118, 215)):
            top = gray[2, first:last]
            bottom = gray[16, first:last]
            top_edge = (top > 155) & (top - gray[1, first:last] > 35)
            bottom_edge = (bottom > 132) & (bottom - gray[14, first:last] > 25)
            if np.mean(top_edge) < .80 or np.mean(bottom_edge) < .80:
                return False
        left, hp_left, hp_right, gap, mp_left, mp_right, right = np.median(
            gray[4:14, [3, 4, 110, 111, 112, 218, 219]], axis=0)
        return (left <= 125 and hp_left >= 170 and hp_right >= 170 and gap <= 135
                and mp_left >= 170 and mp_right >= 155 and right <= 135)

    @staticmethod
    def _fill_percentage(mask):
        columns = np.flatnonzero(np.count_nonzero(mask, axis=0) >= 4)
        if columns.size == 0:
            return 0
        if columns[0] > 2 or np.any(np.diff(columns) > 3):
            return -1
        return round(100 * (int(columns[-1]) + 1) / mask.shape[1])

    def detect(self):
        region = self._hud_region()
        if region is None or not Capture.ready(self.hwnd):
            return -1, -1
        hud = self.cap.client(self.hwnd, **region)
        return self._read_hud(hud)

    def read_frame(self, frame):
        region = self._hud_region()
        if region is None or frame is None:
            return -1, -1
        x, y, width, height = (region[key] for key in ("ox", "oy", "w", "h"))
        if x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
            return -1, -1
        return self._read_hud(frame[y:y + height, x:x + width])

    def _read_hud(self, hud):
        if hud is None or hud.shape != (self._HUD_REGION["h"], self._HUD_REGION["w"], 3) or hud.dtype != np.uint8:
            return -1, -1
        gray = cv2.cvtColor(hud, cv2.COLOR_BGR2GRAY).astype(np.int16)
        if not self._has_cw_bezels(gray):
            return -1, -1

        hsv = cv2.cvtColor(hud[4:14], cv2.COLOR_BGR2HSV)
        hp = hsv[:, 5:110]
        red = cv2.inRange(hp, (0, 70, 70), (15, 255, 255))
        red |= cv2.inRange(hp, (165, 70, 70), (180, 255, 255))
        blue = cv2.inRange(hsv[:, 114:218], (90, 70, 70), (130, 255, 255))
        health, mana = self._fill_percentage(red), self._fill_percentage(blue)
        return (health, mana) if min(health, mana) >= 0 else (-1, -1)

    def detect_hp(self):
        return self.detect()[0]

    def detect_mp(self):
        return self.detect()[1]

    def close(self):
        self.cap.close()

class DetectionThread(threading.Thread):
    def __init__(self, dot, kill, hpmp, *, observed_only=False):
        super().__init__(daemon=True)
        self.dot = dot
        self.kill = kill
        self.hpmp = hpmp
        self.observed_only = observed_only
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        # 使用单个字典保存所有检测结果，保证一次获取时一致性
        self._result = {
            'dot': (False, None, 0.0, None),
            'kill': False,
            'hp': -1,
            'mp': -1
        }
        self._error_count = 0
        self._dot_sample_at = 0.0
        self._health_observation = None

    def health_observation(self):
        with self._lock:
            return self._health_observation

    def stop(self):
        self._stop_event.set()

    def run(self):
        last_frame = None
        while not self._stop_event.is_set():
            try:
                dot_sample_at = time.monotonic()
                frame = Capture.begin_detection_tick()
                latest_sample = getattr(getattr(Capture, "_frame_source", None), "wait_for_new_sample", None)
                sample = latest_sample(None, timeout=0.) if frame is not None and latest_sample is not None else None
                try:
                    if frame is None and Capture.using_frame_source():
                        dot_res, kill_res, hp_res, mp_res = (False, None, 0.0, None), False, -1, -1
                    else:
                        dot_res = self.dot.detect(observed_only=True) if self.observed_only else self.dot.detect()
                        kill_res = self.kill.detect()
                        hp_res, mp_res = self.hpmp.detect()
                finally:
                    Capture.end_detection_tick()
                self._error_count = 0
                with self._lock:
                    if frame is None or frame is not last_frame:
                        self._dot_sample_at = dot_sample_at
                    self._health_observation = None
                    if (sample is not None and sample.frame is frame and hp_res >= 0
                            and (hp_res > 0 or mp_res > 0)):
                        self._health_observation = sample.epoch, sample.sequence, sample.captured_mono, hp_res
                    self._result = {
                        'dot': dot_res,
                        'kill': kill_res,
                        'hp': hp_res,
                        'mp': mp_res
                    }
                last_frame = frame
                time.sleep(0.1)
            except Exception as e:
                self._error_count += 1
                # M1修复：限制日志输出，避免24小时运行中无限刷屏
                if self._error_count <= 100:
                    print(f"[DetectionThread] 检测异常({self._error_count}): {e}")
                elif self._error_count == 101:
                    print("[DetectionThread] 异常次数过多，后续异常不再打印")
                if self._error_count >= 1000:
                    print("[DetectionThread] 检测持续异常，线程退出")
                    break
                # 自愈：不退出，异常越多等待越久（0.1→0.5→2秒），恢复后自动归零
                sleep_t = min(2.0, 0.1 * self._error_count)
                if self._stop_event.wait(sleep_t):
                    break

    def get_all_results(self, *, with_dot_time=False):
        """一次性获取所有检测结果，保证数据来自同一帧"""
        with self._lock:
            dot_res = self._result['dot']
            # 将 dot 的四个值拆开，和 kill/hp/mp 一起返回7个值
            result = (dot_res[0], dot_res[1], dot_res[2], dot_res[3],
                      self._result['kill'], self._result['hp'], self._result['mp'])
            return (*result, self._dot_sample_at) if with_dot_time else result


@dataclass
class _DirectionWatch:
    direction: str
    pressed_at: float
    sample_at: float
    x: float
    reverse_since: float = 0.0
    reverse_last: float = 0.0
    reverse_pixels: float = 0.0

# ========== 挂机核心 ==========
class AutoBot:
    IDLE, CRUISE, ATTACK, START_DELAY = "idle", "cruise", "attack", "start_delay"
    NAV_HORIZ = "nav_horiz"
    NAV_CLIMBING = "nav_climbing"
    NAV_JUMP_DOWN = "nav_jump_down"
    NAV_JUMP_VERIFY = "nav_jump_verify"
    NAV_STUCK = "nav_stuck"
    NAV_VERT_ALIGN = "nav_vert_align"
    
    LOST_RESET_TIMEOUT = 1.0
    FRAME_STALE_MAX = 1.0
    CERTIFIED_ROLE_MAX_AGE = 1.0
    # ★ 2026-10-13（用户要求）：15 秒没到巡航点就换点 -> 改成 20 秒
    NAV_TIMEOUT = 20.0
    CLIMB_TIMEOUT = 15.0  # M2修复：爬绳状态时间超时保护
    CLIMB_FAIL_MAX = 3
    # ★ 到顶判据的残余容差（px）。2026-09-30 修 A 之后它只用来吸收"进绳点"与"到顶点"
    #   两处黄点偏移的**差值**（主判据比的是上升量，偏移本身已经抵消掉了）。
    #   旧代码里这个常量定义了却从没被用过 —— 退出判据写的是裸的 `y <= tgt[1]`，
    #   于是"黄点比地图点位低 3~4px"的机器上，人到顶了判据永远不成立，
    #   只能每 3 秒被防卡死救一次（用户实测：每次爬绳白等 3 秒以上才交回巡航）。
    CLIMB_SUCCESS_Y_MARGIN = 3
    # ★ 上升量判据的容差（px）：必须 ≥ 黄点相对角色的偏移量级（实测 2~6px），
    #   否则"黄点偏低"的机器上到顶判据又会差几个像素判不出来。
    #   代价是"提前几个像素判顶"——由"到顶后继续按住上键 ~0.3s"补回来
    #   （爬绳 24px/s -> 0.3s 补约 7px > 6px，够）。
    CLIMB_RISE_MARGIN = 6
    # ★ 爬绳到顶判据（2026-09-30 重写，见 _climb_top_reached）：
    #   主判据 = 「相对本次爬绳看到过的**最低点**」上升了 (绳长 - CLIMB_RISE_MARGIN)，
    #     绳长 = 最低点 y - 目标点位 y。黄点偏移含在绳长里、又被容差吸收，
    #     所以"偏低/偏高"两个方向都能判对（旧判据只容忍偏高）。
    #   兜底判据 = 绝对高度 `y <= tgt[1] + 容差`，且两条判据都要求**已爬过绳长一半**
    #     （防止"站在绳底就被判到顶"→ 松开上键掉回平台；仿真场景 5/6 就是这个回归）。
    JUMP_FAIL_MAX = 3
    JUMP_RETRY_INTERVAL = 0.4
    # ★ 下跳手法（用户要求）：先按住「下」JUMP_DOWN_HOLD_SEC 秒 -> 按跳（此刻"下"按着）
    #   -> 继续保持到 JUMP_DOWN_RELEASE_SEC 秒再松开。
    #   游戏只认"按住下 + 跳"这个组合；同帧按下去跳、或不按下就跳 = 普通跳跃，跳不下平台。
    JUMP_DOWN_HOLD_SEC = 0.3
    JUMP_DOWN_RELEASE_SEC = 0.5
    # ★ 下跳的"成功/失败/继续跳"判据（用户 2026-09-26 第二次细化）：
    #   ① 下落判定：黄点 Y 向下超过 JUMP_FALL_DY 像素 = 这一跳生效了、人开始往下掉
    #      -> **立刻暂停动作**（松开下/跳），等落稳再说
    #   ② 到达判定：黄点 Y 与**目标巡航点** Y 相差 < JUMP_ARRIVE_DY 像素 = 到了目标层 -> 成功
    #   ③ 落稳了但没到目标层（目标在更下面）-> 再跳一次
    #      所以"要下两层才能到目标"也能一路跳下去，不会误判成功
    JUMP_FALL_DY = 2
    JUMP_ARRIVE_DY = 3
    JUMP_SETTLE_SEC = 0.25
    CLIMB_VERIFY_TIMEOUT = 0.8
    ARRIVE_X_THRESHOLD = 4
    ARRIVE_Y_THRESHOLD = 3
    # ★★ 2026-10-12（用户要求）：到达判定**向下**的容差单独收紧到 1px（原来和向上共用 3px）。
    #   屏幕坐标 y 越大越靠下：_dy_arr = 黄点y - 巡航点y，>0 = 黄点在巡航点**下方**。
    #   向下放宽容易把"人其实还在上一层、只是黄点偏低"误判成"已到点" -> 所以只给 1px；
    #   向上仍然用 ARRIVE_Y_THRESHOLD + 4（不动），左右也不动。
    ARRIVE_Y_DOWN_PX = 1
    # ★ 2026-10-13（用户要求）：**向上**容差 7px -> 3px（原来 = ARRIVE_Y_THRESHOLD + 4）。
    ARRIVE_Y_UP_PX = 3
    # ★ 2026-10-13（用户明确要求）：站桩的纵向容差**与巡航一致** —— 向上 3px、向下 1px。
    #   （不靠放宽容差来"容忍"纵向偏差；纵向偏差改由下面的"站桩也支持下跳"来解决。）
    # ★★ 爬绳闸门（进绳 + 起跳必须调用同一个 _climb_gate_ok()，绝不允许一边宽一边窄）：
    #   ① |x - 爬绳点x| <  CLIMB_X_TOLERANCE      —— 人站在绳子正下方
    #   ② |y - 爬绳点y| <= CLIMB_STAND_Y_WINDOW   —— 黄点在爬绳点附近（**两侧对称**）
    #   ③ self._layer_of(y) == 所在层              —— 人确实在这一层
    #   为什么 Y 窗口是 ±16（两侧对称）：
    #     · 地图数据约定：爬绳点的 y = 本层平台高度；而黄点画在角色身上，
    #       作者实测站在平台上时黄点 y 会比爬绳点高/低 2~6px -> 窗口必须 ≥ 6；
    #     · 但用户也可能把爬绳点画在"绳子上"而不是平台边缘（对照地图 C 就是
    #       把点画在绳中点，层距 30px -> 偏移 15px）。窗口太小会把这种地图直接拒之门外
    #       （人在绳子下面站着、永远不进爬绳状态），所以取 16 把这种数据也覆盖进来，留 1px 余量；
    #     · "人到底在不在这一层的绳脚下"不是靠这个窗口保证的，而是靠
    #       self._layer_of(y) + 爬绳点取自"当前层"来保证（见 _climb_gate_ok）。
    #       这个窗口只是最后一道"数值明显离谱就别跳"的保险。
    #     · 旧代码这里是 `-2 < (y - climb_y) < 4`（只容忍偏移 -4~+2，而且两边不对称），
    #       偏移 +2px 起就有一半落在窗口外 ->"进得去、跳不起来"（Bug②）。
    CLIMB_X_TOLERANCE = 6
    CLIMB_STAND_Y_WINDOW = 16
    # ★★ 层判定偏置（配合 `layer_bounds` 判层用，详见 _layer_of_by_bounds 的注释）：
    #   含义 = **黄点相对地图点位的垂直偏移，偏低为正**（偏低 = 屏幕上 y 更大）。
    #   0（默认）= 纯按地图数据里的分界线判层，不假设黄点有偏移。
    #   为什么留这个可调值：8px 层距的地图上，分界线正好在两层平台中间（离两边各 4px），
    #   "人在下层、黄点偏低 4px"和"人在上层、黄点偏高 4px"在数值上是**同一个 y**，
    #   光靠 y 分辨不了 —— 这是数据本身的歧义。实机量一次黄点偏移 N（偏低为正）填进来，
    #   两种情形就都不会认错层。
    #   怎么量：实机站在最下面那层的巡航点上，看日志里的"黄点 y"与地图点位 y 差多少。
    LAYER_BOUND_DOT_BIAS_PX = 0        # 偏移机制已彻底停用（用户要求）
    # ★ 防卡死判据：连续 STUCK_WINDOW_SEC 秒，黄点在最近 STUCK_MOVE_WINDOW 秒内的
    #   **活动范围**(max-min) 始终不超过 STUCK_MOVE_PX 像素 -> 判定卡死。
    #   用"活动范围"而不是"相对旧基准的净位移"：来回小幅晃动也算在动
    #   （旧写法在 ±2px 抖动时永远累计不到 3px，角色在动也会每 3 秒触发一次）。
    STUCK_WINDOW_SEC = 3.0
    STUCK_MOVE_WINDOW = 2.0
    STUCK_MOVE_PX = 3
    VERT_ALIGN_TIMEOUT = 8.0   # 纵向对齐：8秒内未对齐判定失败换点（不再按次数）

    # ==================== 行为层拟人化（随机化固定秒数，不改判定语义） ====================
    # 【第一类 · 每次动作重抽】"手法"值：在**事件开始的那一刻**抽一次、存进实例属性，
    #   之后（包括每帧都会跑的比较里）只读存下来的值 —— 同一个按键时长在一次动作内稳定。
    #   ★ 绝不在 `if now - t >= ...` 这种每帧比较里现场抽随机：那等于每帧改变阈值，
    #     判定会抖、会不稳（"到顶退出""阶段切换"可能永远判不出来或反复横跳）。
    #   下面这几个类属性只是"还没抽过时的兜底默认值"（数值取自原来的写死值）。
    _climb_top_hold = 0.55       # 爬绳到顶后继续按住上键多久（每次到顶重抽 0.45~0.65s 覆盖它）
    #   ★ 2026-10-01（用户实测）：0.3s 太短 —— 低概率"离顶一丢丢就停住爬不上"；
    #   改成 0.5~0.7s（Human.jitter(0.6) 抖动后约 0.51~0.69s），把最后一点按住爬完。
    _climb_jkey_hold = 0.2       # 爬绳起跳时跳跃键按住多久（抽于按下跳跃键那一刻）
    _vert_p1 = 0.2               # 纵向对齐 dir 阶段：方向键按住多久再触发闪现/下跳
    _vert_p2 = 0.4               # 纵向对齐 verify 阶段：等多久回到 dir 阶段
    _dir_watch_sec = 1.5         # 换向观察窗：朝目标走却反向移动多久才判"黄点误锁"
    _start_delay_sec = 4.0       # 点开始后延迟多久才启动巡航

    # ==================== 站桩模式的"按住时长"（用户指定的唯一可调口径）====================
    # ★ 站桩下**只有两种**允许的位移来源：
    #     ① 点按转身      —— 每次转身重抽 STAND_TURN_HOLD_MIN ~ STAND_TURN_HOLD_MAX 秒
    #     ② 回归点位      —— 每次挪步重抽 STAND_STEP_TAP_MIN ~ STAND_STEP_TAP_MAX 秒（纯点按）
    #   下面两组常量是**唯一**的口径，`_stand_direction_attack`（站桩+不识别怪物的盲打循环）
    #   与 `_smart_attack_tick`（站桩+识别怪物，为统一手感预留）都从这里读，
    #   绝不再在函数体里写死数字。
    #   ★ 默认值按用户 2026 最新指令：站桩转身按住 0.20~0.40 秒随机（上限从 0.2 提到 0.4）。
    #     （已知代价见 ZHANZHUANG_FIX_REPORT.md「漂移量化」一节：按住期间角色确实在走路。）
    STAND_TURN_HOLD_MIN = 0.16   # ★2026-10-08(用户要求调小：游戏能认的最小档)
    #   ★ 不能再低：游戏需要 ~0.15s 才认这一次转身，且主循环 tick=200ms（见下方长注释）
    STAND_TURN_HOLD_MAX = 0.20   # ★2026-10-08(用户要求调小到"游戏能认的最小档"，原 0.40)：先排除"游戏吞键"（原 0.22）   # 站桩转身：按住上限（秒）★2026-10-08 用户要求"幅度小一点"：0.40->0.22
    # ★★★【参数改进 R5】转身按住时长 = **自适应随机**（用户 2026 拍板："自适应：靠近点位才随机"）：
    #    · |dx| ≤ STAND_TURN_RANDOM_NEAR_PX（人就在点位附近）-> 真的抽 uniform(MIN, MAX)，
    #      并把抽到的值交给闸门做**精确松开**（`StandGate.plan_hold`），让**实际**按住时长
    #      真的落在这个区间（改前实测 110 次转身全是 0.200s，"随机"根本没落地）。
    #    · |dx| > 该阈值（已经被挤到点位外面）-> **固定下限 0.20s**，不再放大位移：
    #      远端每多按 0.1s 就是多走 ~12.5px，而这时回正正在往回收，两者互相拉锯。
    #   阈值取 8 = RECENTER_DEADZONE_PX，语义正好是"回正不需要工作（人在死区内）"vs
    #   "回正正在工作"。取 4(=RECENTER_STOP_PX) 会让死区 4~8px 的正常站位被误判成"偏离"，
    #   随机区间形同虚设；取 >8 则会把"回正已经开始拉人"的那段也当成"在位附近"，
    #   让 0.2~0.4s 的转身位移叠在回正上（实测会拉锯、来回横摆）。
    STAND_TURN_RANDOM_NEAR_PX = 8
    #   ★ 松开余量：key-up 由写线程按 ~30ms 粒度派发（`KeyCtrl._writer_loop` 的
    #     `_drain_timed`），所以"排定 now+H 松开"实际最多晚 ~30ms 才落地。为了保住
    #     "实际 ≤ STAND_TURN_HOLD_MAX(0.40s)"，抽值上界取 MAX-余量(50ms)：
    #     抽 [0.20, 0.35] -> **实际**落 [0.20, 0.40]。
    #     （若直接抽到 0.40，实际会溢出到 ~0.43s —— 这是物理事实，报告里量化了。）
    STAND_TURN_RELEASE_SLACK_SEC = 0.05
    #   回归点位用的"点按"更短：每次只挪一小步，到点判定 X≤2 才收得住
    #   （按住 0.2~0.4 秒一次能滑 25~50px，会反复冲过点位，所以挪步不能沿用转身的时长）
    STAND_STEP_TAP_MIN = 0.05    # 回归点位：单次点按步长下限（秒）
    STAND_STEP_TAP_MAX = 0.14    # 回归点位：单次点按步长上限（秒）
    # ★ 站桩动作闸门：站桩下任何"方向类"按键被按住超过这个时长就强制松开并告警。
    #   阈值 = 允许的最长按住（STAND_TURN_HOLD_MAX）+ 小余量：
    #   余量给的是"闸门在下一个 tick 才跑到"的量化误差（主循环 tick = 200ms），
    #   以及驱动/写线程派发延迟。取 60ms 足够，且**小于**任何"真·长按走路"的量级。
    STAND_HOLD_GRACE_SEC = 0.06
    STAND_HOLD_MAX_SEC = STAND_TURN_HOLD_MAX + STAND_HOLD_GRACE_SEC   # = 0.46s

    # ==================== 站桩模式：水平自动回正（recenter）====================
    # ★ 用户要求（2026 最新）：
    #     "站桩模式一般站在比较短的平台上打，可能会挪下来；加一个偏移了多少就自动回正，
    #      只需要操作左右，不需要巡航。只要不掉下去就不需要用巡航。"
    #   所以站桩下**唯一允许的位移**就是这里的左右键回正，且**只有左右**：
    #     绝不参与 up / down / jump / dash / climb（这些在站桩下被闸门结构性拒绝）。
    #
    #   取值理由（与既有 X 判据协调，避免自相矛盾）：
    #     · `ARRIVE_X_THRESHOLD = 4`：普通巡航"到点"的容差；站桩原来的到位判据是 |dx|≤2。
    #     · 黄点（小地图）本身有 ±2~6px 的量化/偏移误差（见 CLIMB_STAND_Y_WINDOW 注释里作者
    #       实测"黄点相对地图点位偏 2~6px"）——所以死区必须 **大于这个噪声**，否则会
    #       追着噪声来回点按（在点位两侧反复横跳，反而更容易蹭到平台边缘掉下去）。
    #     · 取 RECENTER_DEADZONE_PX = 8：比噪声上限 6 大一档，比"一小步能滑的距离"小。
    #     · RECENTER_STOP_PX = 4 = ARRIVE_X_THRESHOLD：**停止判据复用"到点容差"这个既有口径**，
    #       即"回到普通巡航也会认为到位的位置就停"。于是
    #         触发：|dx| > 8（走出死区）   停止：|dx| ≤ 4（回到到点容差内）
    #       中间 4~8px 是滞环带（只保持现状，不主动动）—— 这就是"防抖"。
    #     · 注意：站桩原来的 `_stand_hold` 到位判据 `|dx| ≤ 2` **比停止判据更严**，
    #       两者不一致会出现"永远到不了"（0.3s 一次点按，每次滑一大步）。所以站桩下
    #       统一改成用 `_stand_at_stand_point()`（|dx| ≤ RECENTER_STOP_PX）判定"在位"，
    #       `_stand_hold`/`_stand_recenter` 共用这一个函数，绝不再各写一套阈值。
    RECENTER_DEADZONE_PX = 8      # |dx| > 8px 才触发自动回正
    RECENTER_STOP_PX = 4          # |dx| ≤ 4px 视为已回正（= ARRIVE_X_THRESHOLD）
    #   回正一步的按住时长：**每次重抽的随机值**（与转身同一风格），量级比转身短得多。
    #   ★★ 取值理由 = "一步必须明显小于死区"（仿真实测逼出来的）：
    #      · 主循环 tick = 200ms，物理上"我这一帧决定停"要到下一个 tick 才生效 ——
    #        所以**一步的位移必须明显小于死区**，否则一定冲过点位、来回横摆。
    #        实测：按住 0.06~0.13s 时一步可达 25px（>死区 8px），位置在 +11/-14 之间
    #        永久横跳（回正等于没做）；把一步压到 ~6px 后能在几步内收敛进死区。
    #      · 位移估算 ≈ 走路速度(≈125px/s) × 按住时长：
    #        0.025~0.050s -> 3.1~6.3px，落在死区 8px 之内、又大于最小步长 2px。
    RECENTER_HOLD_MIN = 0.025
    RECENTER_HOLD_MAX = 0.050
    #   剩余距离小于这个值就**不再走**（一动就过头，站着更稳）
    RECENTER_MIN_STEP_PX = 2.0
    #   站桩转身（0.2~0.4s，位移可达 ~50px）的**允许条件**：只有"人已经在站桩点附近"时
    #   才转身。放宽到 16（= 2×死区）：既不把转身的位移叠在回正上，也不会因为回正停在
    #   死区边缘（±8~9px）就永远不转身 ——
    #   转身本身 = 一次约 50px 的位移，这是"0.2~0.4s 按住"的固有代价（见报告"漂移量化"）。
    RECENTER_TURN_ALLOW_PX = 16
    #   两步之间/到点之后的冷却与最小驻留（防抖）
    RECENTER_GAP_MIN = 0.18
    RECENTER_GAP_MAX = 0.32
    # ★★★【参数改进 R6】回正**两档自适应（远快近慢）**（用户 2026 拍板）：
    #   · 远档（|dx| > RECENTER_FAST_BAND_PX）：步长 0.05~0.08s、间隔 0.04~0.10s
    #     -> 实测 ≈25px/s（0.08s×125px/s / 0.4s —— 0.4s 是 200ms tick 量化后的最小周期）。
    #     改前只有一档（0.025~0.05s + 0.18~0.32s），实测 ≈7.7px/s：被怪击退 100px 要约 13s
    #     才回位，这 13s 人就在点位外面 —— 短平台上一次击退就可能直接掉下去。
    #   · 近档（≤ 该带宽）：**完全沿用**原参数（0.025~0.05s + 0.18~0.32s），小步慢收、不过冲。
    #   · 滞回 RECENTER_FAST_HYST_PX：进远档要 > 20px，退回近档要 < 14px。没有滞回会在
    #     20px 边界上"一步一换档"，步长/间隔抖动 = 位置抖动（用户明确要求防抖）。
    #   ★ 两档的步长都**永远不超过剩余距离的一半**（`_stand_recenter` ④ 的 0.5×|dx|），
    #     停止判据仍是 RECENTER_STOP_PX(4px)，且保留 L5802 的"提前一个 tick 预判松键"
    #     -> 所以两档都不过冲（仿真给出"越过点位的 |dx| 峰值"原始数字）。
    RECENTER_FAST_BAND_PX = 20
    RECENTER_FAST_HYST_PX = 6
    RECENTER_FAST_HOLD_MIN = 0.050
    RECENTER_FAST_HOLD_MAX = 0.080
    RECENTER_FAST_GAP_MIN = 0.040
    RECENTER_FAST_GAP_MAX = 0.100
    RECENTER_MIN_DWELL = 0.35
    #   一步位移的估算用速度（**估算值**，只用于"这一步值不值得走"的判断，不是实测）
    STAND_STEP_SPEED_PX_S = 125.0

    # ==================== 站桩模式：同方向累积硬保护（额外一层）====================
    # ★ 即使每一次转身都在合法时长内（≤ STAND_TURN_HOLD_MAX），**连续朝同一侧**转身
    #   依然会让位移在同一方向累积。所以再加一条滑动窗口预算：
    #     在 STAND_TURN_BIAS_WINDOW 秒内，同一侧方向键的累计按住时长不得超过
    #     STAND_TURN_BIAS_LIMIT 秒。
    #   数字理由：
    #     · 窗口 1.5s ≈ "一次出手 + 一次转身"的周期量级（技能间隔 0.7~1.1s + 判定/反应延迟），
    #       语义 = "不允许在一个攻击周期里把两次转身的额度都花在同一侧"；
    #     · 上限 0.40s = 一个转身允许的最大时长（STAND_TURN_HOLD_MAX）。
    #       正常左右交替时，同一侧在窗口内的累计约 0.20~0.27s，**碰不到 0.40s** ->
    #       不误伤正常手感；只有连续朝同侧才会被拦。
    #   ★ 被拦下时状态机会**自动改用另一侧**（`_stand_direction_attack` 里的换向），
    #     所以"额度用完"不会变成"不转身"，而是变成"换边转身"（左右对称 -> 净漂移≈0）。
    STAND_TURN_BIAS_WINDOW = STAND_TURN_BIAS_WINDOW
    STAND_TURN_BIAS_LIMIT = STAND_TURN_BIAS_LIMIT
    #   开关（只为仿真对比保留；默认 True = 生产行为）
    STAND_TURN_BIAS_ON = True

    # 【第二类 · 一局固定】超时/阈值：只在**每次会话开始**抽一次、整局用同一套。
    #   一局内稳定，绝不放进被反复调用的函数里重抽（那又会变成每帧换阈值）。
    #   表项 = (属性名, 下限保护 or None, 基准值是否取类常量)
    SESSION_JITTER_RATIO = 0.20
    SESSION_JITTER = (
        ("JUMP_DOWN_HOLD_SEC",    0.22, True),   # 太短游戏不认"按住下+跳"
        ("JUMP_DOWN_RELEASE_SEC", 0.40, True),   # "下"松太早，组合键同样不认
        ("JUMP_SETTLE_SEC",       None, True),
        ("JUMP_RETRY_INTERVAL",   None, True),
        ("NAV_TIMEOUT",           None, True),
        ("CLIMB_TIMEOUT",         None, True),
        ("VERT_ALIGN_TIMEOUT",    None, True),
        ("CLIMB_VERIFY_TIMEOUT",  None, True),
        ("SMART_GIVEUP_SEC",      None, False),  # 用户可配，基准取当前实例值（配置值）
        ("SMART_CHASE_MAX_SEC",   None, False),
        ("SMART_KEEP_SEC",        None, False),
    )

    def _humanize_session_timings(self):
        """★ 第二类拟人化：每次「会话开始」抽一次、整局固定（绝不每帧重抽）。

        为什么：这些是"这一局有多少耐心"的超时/阈值，不是每次动作的手法。
        在一个判定窗口里反复换阈值 = 判定语义不稳，所以只在开局抽一次。

        AutoBot.start() 为每次会话重抽一套，会话中途保持一致。

        规则：值 = 基准值 × random.uniform(0.8, 1.2)
          下限保护：JUMP_DOWN_HOLD_SEC ≥ 0.22、JUMP_DOWN_RELEASE_SEC ≥ 0.40，
                    其余超时类 ≥ 基准值 × 0.7（太低会把正常操作也误判成超时）。
        一律写成 self.XXX 实例属性覆盖类常量：类定义不动，其它地方读 self.XXX 自动生效。

        ★ 基准值只认一次，绝不在"上一局抽到的随机值"上再乘一次：
          · 9 个类常量（JUMP_*/NAV_/CLIMB_/VERT_ 超时）基准永远取类属性；
          · 5 个 SMART_* 是用户在界面上可配的实例值，所以记住本次用的基准：
            下次开局如果读到的还是我们自己写进去的值，就沿用最初基准（防复利）；
            如果读到的被外部改过（用户改了配置），就以新值为基准。
        """
        _bases = getattr(self, "_session_base_vals", None)
        if not isinstance(_bases, dict):
            _bases = self._session_base_vals = {}
        _last = getattr(self, "_session_rand_vals", None)
        if not isinstance(_last, dict):
            _last = {}
        _now_rand = {}
        for _name, _floor, _from_cls in self.SESSION_JITTER:
            try:
                _cur = float(getattr(self, _name))
            except Exception:
                continue
            try:
                if _from_cls:
                    # 类常量类：基准固定取类属性（类定义不会被改，天然不会复利）
                    _base = float(getattr(type(self), _name))
                elif _name in _bases and abs(_cur - float(_last.get(_name, _cur))) <= 1e-12:
                    # 读到的还是上一局我们自己写进去的值 -> 沿用最初的外部基准
                    _base = float(_bases[_name])
                else:
                    # 第一次抽，或者用户刚改过这个配置 -> 以当前值为基准
                    _base = _cur
            except Exception:
                _base = _cur
            if _base <= 0:
                continue
            _v = _base * random.uniform(1.0 - self.SESSION_JITTER_RATIO,
                                        1.0 + self.SESSION_JITTER_RATIO)
            if _v < _base * 0.7:
                _v = _base * 0.7
            if _floor is not None and _v < _floor:
                _v = _floor
            _bases[_name] = _base
            _now_rand[_name] = _v
            setattr(self, _name, _v)
        self._session_rand_vals = _now_rand

    def _vert_reset_phase_t(self, now):
        """★ 第一类拟人化：纵向对齐进入一个新的小阶段时，重抽两段按键时长并起表。

        p1 = dir 阶段（方向键先按住多久，再触发闪现/下跳）
        p2 = verify 阶段（再等多久回到 dir 阶段）
        抽好存起来，比较处只读 self._vert_p1 / self._vert_p2（不每帧抽）。
        """
        self._vert_p1 = Human.jitter(0.2)
        self._vert_p2 = Human.jitter(0.4)
        if self._vert_p2 <= self._vert_p1:      # 恒定保证 p2 > p1（两段必须拉开）
            self._vert_p2 = self._vert_p1 + abs(Human.jitter(0.2))
        self._vert_phase_t = now

    def __init__(self, dot, kill, hpmp):
        self.dot, self.kill = dot, kill
        self.hpmp = hpmp
        self.kc = KeyCtrl()
        # ★ 站桩动作闸门：挂在 KeyCtrl（唯一按键出口）上，见 StandGate 的类注释。
        #   这里只绑定 bot 引用 —— 闸门是否生效由 `kc._stand_gate.enabled and bot.stand_mode`
        #   每帧现算（enabled 在 set_stand_mode/set_stand_attack 里同步，见 _refresh_stand_gate）。
        try:
            self.kc._stand_gate.bind(self)
        except Exception:
            pass
        self.run = False
        self.st = self.IDLE
        self.sub_st = None
        self.wps = []; self.wp_i = 0; self.tgt = None
        self.akey = "a"; self.jkey = "alt"; self.thresh = self.ARRIVE_X_THRESHOLD
        self.akey2 = ""; self.akey2_prob = 0.0  # 第二攻击键及其概率
        self._cur_attack_key = "a"  # 当前轮次使用的攻击键
        self.max_dur = 3.0
        self.min_kill = 0.5
        self.kill_samples = deque(maxlen=5)
        self.attack_phase = 0
        self.attack_dir = None
        self._phase_min_dur = 1.0
        self.lost_t = None; self.last = None
        self.on_log = lambda msg: print(msg)

        self.map_cfg = None
        self.layers = []
        self.climb_points = []
        self.layer_bounds = []
        # ★ 下跳"已对齐"判据必须和 _state_jump_down 的到点容差(ARRIVE_X_THRESHOLD)一致：
        #   原来这里写死 5，而 _state_jump_down 用 4 -> |dx| 正好 =5 时"以为没对齐、
        #   对方又觉得没到点"，两边来回推 -> 下跳死循环（Bug①）。统一到同一个常量。
        self.climb_thresh = self.ARRIVE_X_THRESHOLD

        self._nav_t0 = 0
        self._last_y = None
        self._y_unchanged_t = None
        self._climb_fail_count = 0
        self._climb_t0 = 0  # M2修复：爬绳状态进入时间戳
        self._jump_fail_count = 0
        self._jump_retry_t0 = None
        self._jump_start_y = None
        self._jd_phase = 0
        self._jd_phase_t = None
        self._jp_seq = None
        self._jp_keep = ""
        self._jp_done_t = 0.0
        self._jp_dir_cd_t = 0.0
        self._climb_jump_t = 0
        self._climb_success_t = None
        pass   # 到顶偏移已按用户要求删除
        self._climb_last_y = None
        self._started_at = None
        self._last_dash_t = 0
        self._next_dash_time = 0

        self.fast_move = False
        self.move_type = "闪现"
        self.dash_key = "space"
        self.fast_move_cooldowns = dict(FAST_MOVE_COOLDOWN_DEFAULTS)

        self.buffs = []
        self._buff_cast_until = 0
        self.attack_min_low = 0.5
        self.attack_min_high = 2.0
        self.attack_max_dur = 3.0
        self._road_attack = False
        self._road_attack_round = 0
        self._road_attack_cd = 0.0  # 反击冷却时间戳
        self._stuck_last_x = None
        self._stuck_last_y = None
        self._stuck_last_move_t = 0
        self._stuck_phase = "none"
        self._stuck_jump_count = 0
        self._stuck_down_jump_count = 0
        self._stuck_start_x = None
        self._stuck_next_action_t = 0

        self._detection_thread = None
        self._detection_initialized = False
        self._last_thread_restart = 0
        self._thread_crash_times = []
        self._road_attack_switch = False
        self._vert_phase = None
        self._vert_t0 = 0
        self._vert_phase_t = 0.0
        self._vert_dir = None
        self._vert_attempts = 0
        self._vert_use_jump = False
        self._flash_dir = None
        self._flash_attempts = 0
        self._flash_start_y = None
        self._downjump_attempts = 0
        self._stuck_frozen = False  # 防卡死冻结标志（攻击/反击时）
        self._pre_attack_sub_st = None  # 反击前的子状态，打完恢复
        self.flash_edges = set()
        self._jkey_pressed = False
        self._jkey_press_t = 0
        self._climb_cp = None
        self._climb_tgt_layer = 0
        self._climb_cur_layer = 0
        # ★★ 2026-10-08（用户要求）：爬绳冷却——刚爬绳成功 / 刚下跳成功后的 N 秒内，
        #   只在本层随机点位（本层只有一个就在那一个上循环到达），不刚上来又爬回去。
        self.hp_attack_on = False
        self.hp_attack_times = 1
        self.hp_attack_key = ""
        self.rope_cd_on = True
        self.rope_cd_sec = 6.0
        self._rope_cd_until = 0.0
        # ===== 拟人化运行时状态 =====
        self._idle_until = 0.0           # 随机发呆结束时刻
        # ★ 2026-10-13（用户要求）：随机发呆改成设置项，默认开
        self.human_idle_on = True
        self._next_idle_t = 0.0          # 下一次允许发呆的时刻
        self._session_end_t = 0.0        # 本段连续挂机结束时刻（到点随机休息）
        self._rest_until = 0.0           # 随机休息结束时刻
        self._attack_first_tap_t = 0.0   # 进入攻击后第一下出键时刻（人类反应延迟）
        self._next_atk_tap_t = 0.0       # 下一次按攻击技能时刻（随机间隔，非固定频率）
        self._move_dir = None            # 当前水平方向，用于制造换向空档
        self._move_switch_until = 0.0    # 换向空档结束时刻
        self._blind_move_t = None        # 定位丢失后进入盲走的时刻
        self._dir_watch = None
        self._dot_sample_at = 0.0
        self._dot_confidence = 0.0
        self._patrol_bounds_probe = None
        self._patrol_return_side = None
        self._patrol_return_goal = None
        self._patrol_role_recheck_until = None
        self._subway_recovery_terrain = None
        self._subway_recovery_deadline = None
        self._route_recovery_terrain = None
        self._reset_route_recovery()
        self._tgt_repick_after = 0.0
        # ===== 视觉智能打怪（替代脚本的眼睛） =====
        self.vision_enabled = True       # 视觉识别开关
        self.smart_monster = True        # 智能打怪开关（默认开；与盲打模式互斥）
        self.wait_when_no_mob = False
        self.blind_attack = False        # 盲打模式开关（默认关；与智能打怪互斥）
        self.stand_mode = False          # 站桩模式：走到唯一巡航点后就站着打，不再换点
        # 站桩模式的两个子选项：
        # ★★★ 2026-10-13（用户要求）：站桩**固定为不识别怪物**，界面上那个开关已删。
        #   原因：两个分支行为几乎一样、维护成本高（审查报告漏洞 1 也是这个）。
        #   这个属性保留只是为了兼容老代码/老配置，永远是 False。
        self.stand_attack_monster = False
                                          #   开 = 等怪进红框再打（同之前的行为）
                                          #   关 = 不启动模型，按攻击方向一直放技能
        # ★ 2026-10-12：只剩两种（删掉"左右随机"）；默认只打左边。
        self.stand_attack_dir = "left"    # 只打左边 left / 只打右边 right
        self._stand_atk_t = 0.0           # 站桩"一直放技能"的下一次时刻
        self._stand_atk_dir = None        # 兼容老字段（已不用）
        self._stand_dir_tapped = False    # 本次进点位是否已经点按过一次方向键
        # ★★★ 2026-10-13（用户要求）：站桩"微动"防攻击无效化 ——
        #   长时间原地不动，游戏会把攻击判成无效；每隔 stand_jiggle_sec 秒做一次
        #   「左→右→左」（只打左边）/「右→左→右」（只打右边）的**短点按**：
        #   三下净位移≈0（回到原地），而且结束时朝向正好还是攻击方向。
        self.stand_jiggle_on = True
        self.stand_jiggle_sec = 100.0
        self._stand_jiggle_t = 0.0        # 下一次微动的时刻（0 = 还没起表）
        self._stand_jiggle_phase = -1     # -1 没在做；0/1/2 = 正在按第几下
        self._stand_jiggle_next_t = 0.0   # 这一轮里下一次点按的时刻
        self._stand_jiggle_wait_until = 0.0   # "停手等施法动作结束"的截止时刻
        self._stand_atk_hold = None       # 转身时按住的方向（到点松开）
        self._stand_atk_hold_t = 0.0      # 转身按住的到点松开时刻
        # 站桩水平回正（recenter）状态：站桩下唯一允许的位移，只用左右键
        self._stand_recenter_dir = None   # 正在按的回正方向（left/right）；None = 没在按
        self._stand_recenter_start_t = 0.0
        self._stand_recenter_hold = 0.10  # 本次回正抽到的按住时长（调试/报告用）
        self._stand_next_recenter_t = 0.0 # 下一次允许开始回正的时刻（间隔防抖）
        self._stand_centered_t = 0.0      # 最近一次"已回正"的时刻（最小驻留防抖）
        self._stand_layerwarn_t = 0.0     # 掉层告警限频
        self._stand_repick_warn_t = 0.0   # 拒绝换点告警限频
# 2026-10-06 用户要求：删除"爬绳成功 N 秒内不再爬绳"（爬绳冷却）—— 有它反而会
#   把"刚爬完这根绳、马上要爬下一根"的正常路线压掉。
        self.job_type = "短手"           # 职业：短手/中短手/长手/超长手
        self.attack_range_px = 70        # 攻击距离 = 预览红框的横向半宽（客户端像素）
        # ★ 2026-10-12（用户要求）：预览红框的**高度（Y 轴）**也可以自定义。
        #   ATTACK_BOX_H_DEFAULT = 78 是和 vision_panel.attack_box_h 一致的默认值；
        #   attack_box_y_custom 只有"自定义红框 开 + Y 填了数"时才为 True ——
        #   此时才把 Y 当作打怪的纵向判定范围（默认行为一点不变，避免悄悄改战斗手感）。
        self.ATTACK_BOX_H_DEFAULT = 78
        self.attack_box_h = 78
        self.attack_box_y_custom = False
        self._vision = None              # 最近一帧视觉结果（App 每 tick 注入）
        self._smart_active = False       # 智能打怪进行中
        self._smart_target_x = None      # 当前锁定怪物的中心X
        self._smart_missed = 0           # 连续未检测到目标的帧数
        self._normal_next_single_attack_at = 0.0
        self._smart_tap_t = 0.0          # 下次攻击技能时刻
        self._smart_face_dir = None      # 当前面向
        # 职业 -> 攻击距离（= 预览红框的**横向半宽**，客户端像素）
        #   预览窗口里那个红框就是按这个值画的：vision_panel 里
        #   "攻击范围红框：横向 ±attack_range_px"，所以这里必须是**半宽**。
        #   ★ 名字按用户要求改成通俗说法（手长手短），弓箭手和飞侠合并成「超长手」：
        #       短手 70 / 中短手 117 / 长手 162 / 超长手 280
        #     超长手 280 是用户指定的，红框全宽 560。
        self.JOB_RANGES = {"短手": 70, "中短手": 117, "长手": 162, "超长手": 280}
        # 旧名字 -> 新名字（老 config.json 里存的是 战士/法师/弓箭手/飞侠/海盗，
        # 读进来要自动换算，不能让老用户的职业设置失效）
        self.JOB_ALIAS = {
            "战士": "短手", "法师": "中短手", "海盗": "长手",
            "弓箭手": "超长手", "飞侠": "超长手",
            "短手": "短手", "中短手": "中短手", "长手": "长手", "超长手": "超长手",
        }
        # 同层判定：怪物框和玩家"头顶~脚下"竖带沾到就算同一平台，上下各留一点余量
        self.SAME_LAYER_MARGIN = 14
        # 活怪全没了以后，连续这么多帧就彻底退出（期间已经交回巡航在走，不会愣住）
        self.SMART_CLEAR_FRAMES = 3
        # ---- 「久攻不死 = 假目标」：避免一直对着掉落物/金币放技能 ----
        # 在红框里持续打同一个目标超过这么久还没打死 -> 判定为"打不死的假目标"，
        # 停手继续巡航，并把那个位置拉黑一会儿。
        #   这个值按自己的攻击力设：攻击力高就调小（默认 3 秒），
        #   如果发现"真怪也被判假、走过去不打"，就调大。
        self.SMART_GIVEUP_SEC = 3.0
        self.SMART_FAKE_ON = False          # 假怪检测总开关（默认关：模型准了不需要；关掉就完全不判假）
        # ★ 攻击后"确认期"：站住不动、保持朝向，等模型确认怪死没死
        #   （AutoBot 没有 self.cfg，所以和 SMART_GIVEUP_SEC 一样用实例属性）
        #   ★ 2026-10-05 用户要求：确认期 0.5~0.8 秒 -> 0.3~0.5 秒
        self.SMART_HOLD_MIN = 0.3
        self.SMART_HOLD_MAX = 0.5
        # ★ 2026-10-05（用户要求）：识别到怪物攻击几次（1~5，界面上"攻击频率"里设）
        self.SMART_ATTACK_TIMES = 2      # ★ 用户要求：默认 2 次
        self.attack_pattern = "normal"
        self.normal_attack_interval = None
        self.group_attack_key = ""
        self.jump_attack_delay = JUMP_ATTACK_DEFAULT_DELAY
        self._attack_jump_until = 0.0
        self._stand_attack_jump_until = 0.0
        # ★ 2026-10-18：每一下攻击连按两次（更像真人，也不容易被服务器当成"一次"）
        # ★★ 2026-10-06（用户实测"设置打几次还是不行"）：一轮里每一下攻击之间的间隔。
        #   注意：真正排期时还会**另外加上上一下的按住时长**（0.20s），见 _smart_burst_start；
        #   这两个值只是"抬起之后到下一次按下"的空档。比攻击动画还短的空档，游戏会当同一次攻击丢掉。
        #   config.json 里 atk_burst_gap_min / atk_burst_gap_max 可调。
        self.ATK_BURST_GAP_MIN = 0.24
        self.ATK_BURST_GAP_MAX = 0.32
        # ★ 用户要求（实测反馈）：绿框还没消失就回头了。
        #   所以"停手"必须满足两个条件：① 攻击后确认期过了；② 距最后一次**看见同层怪**
        #   已经超过 SMART_CLEAR_SEC。也就是"要等绿框真的消失"才停止打怪、交回巡航。
        #   ★ 用户要求：确认时长改成 0.4~0.7 秒之间的**随机值**（每次看见怪重抽），
        #     免得每次都卡在同一个毫秒数上，节奏更像人。
        self.SMART_CLEAR_MIN = 0.4
        self.SMART_CLEAR_MAX = 0.7
        self._smart_clear_sec = 0.7          # 本场战斗抽到的确认时长
        # ★ 用户要求：正在打的怪走出红框但绿框还在 -> **追上去**，不再站着干等。
        self.SMART_CHASE_FACTOR = 2.2        # 追怪距离上限 = 红框半宽 × 这个倍数
        self.SMART_CHASE_MAX_SEC = 2.5       # 追这么久还没进框就放弃
        self._smart_chase_t = 0.0
        # 站桩模式例外：站桩的定义就是不离开点位，所以只站住等一会儿（这个秒数）
        self.SMART_KEEP_SEC = 1.0
        # 每场战斗"怪清空了/目标消失"的退出提示：属于正常运作，默认不打。
        # 排查问题时想看到每场战斗怎么结束的，把这个改成 True 即可。
        self.SMART_EXIT_LOG = False
        self._smart_prev_inrange = False
        self._directional_world_repeat_used = False
        self._directional_contact = None
        self._normal_turn_attack_until = 0.0
        self._normal_turn_recheck = None
        self._directional_edge_until = 0.0
        # 爬绳起跳"刷新上键"三步状态 / 在爬绳点等怪的时间戳
        # （放在这里保证一定存在：_state_climbing 也可能被"反击结束恢复爬绳"这类路径直接进入）
        self._smart_seen_t = 0.0            # 最后一次看见同层活怪的时刻
        self._smart_miss_frame_ts = 0.0
        self._smart_inrange_t = 0.0         # 最后一次"怪在红框里"的时刻
        self._smart_keep_logged = False      # 本次交战中"绿框还在，站住等"的日志只打一次
        self.SMART_FAKE_TTL = 60.0          # 假目标拉黑多久（短一点，误判也能很快恢复）
        self.SMART_FAKE_RADIUS = 60         # 拉黑半径（像素）
        self._smart_lock = None             # 当前锁定目标 (mcx, mcy, t0, xmin, xmax)
        self._smart_attack_acc = 0.0        # 本次交战在红框内累计攻击时长
        self._smart_acc_t = 0.0             # 上一帧时刻（算累计时长用）
        self._smart_hold_until = 0.0
        self._group_review_started_at = None
        self._smart_role_wait_deadline = None
        self._reset_group_attack_debounce()
        self._last_group_attack_turn = None
        self._smart_symmetric_turn_until = 0.0
        self._last_symmetric_submission_at = None
        self._symmetric_evidence = self._SymmetricEvidence()
        self._smart_burst_until = 0.0
        self._smart_attack_face = None
        self._smart_turn_side = None
        self._smart_turn_request = None
        self._smart_turn_origin = None
        self._smart_released_turn = None
        self._smart_verified_turn = None
        self._smart_turn_trace = None
        self._smart_turn_trace_seq = 0
        self._smart_turn_tries = 0
        self._smart_turn_retry_at = {}
        self._smart_turn_next_press_at = {}
        self._smart_enter_log_t = 0.0       # "怪进入红框"日志限频用
        self._climb_mob_logged = 0.0        # "到爬绳点但有怪"日志限频用
        # ---- 掉血回头找怪：血量掉了但红框里没怪 -> 可能被自己挡住没识别到 ----
        #   · 掉血 + 红框内**有**怪 -> 掉血正常（就是它在打自己），继续打怪，不回头
        self.HP_ATTACK_WINDOW = 2.5
        self._hp_attack_until = 0.0
        # 视觉朝向可信门槛：左右分差太小就当"看不出来"，不硬判
        self.FACE_MIN_MARGIN = 0.08
        self.FACE_MIN_SCORE = 0.20
        self._directional_wait_log_at = {}
        self.SMART_TURN_MAX_TRIES = 3
        self.SMART_TURN_HOLD_MIN = 0.10
        self.SMART_TURN_HOLD_MAX = 0.20
        self.SMART_NORMAL_TURN_HOLD_MIN = 0.07
        self.SMART_NORMAL_TURN_HOLD_MAX = 0.13
        self.SMART_TURN_TIMEOUT = 0.65
        self.SMART_EDGE_MARGIN = 26         # 怪贴到红框竖线这么近 -> 才边走边打（别跟丢）
        self._smart_fake = []               # 假目标黑名单 [(x, y, ts)]
        self.COUNTER_RANGE = 300         # 反击时左右搜索怪物的水平范围（客户端像素）
        # 攻击距离变化时通知界面层（去更新预览窗口的红框）。App 创建后会把这个回调接上。
        self.vision_range_cb = None

    def set_wps(self, cfg=None):
        self.map_cfg = cfg or {}
        self._subway_recovery_terrain = None
        self._subway_recovery_deadline = None
        self._route_recovery_terrain = None
        self._route_recovery_probe = None
        if map_id := self.map_cfg.get("cw_map_id"):
            from cw_route_preview import load_reference_terrain
            try:
                terrain = load_reference_terrain(self.map_cfg)
            except (AttributeError, TypeError, ValueError):
                terrain = None
            if map_id == "010003068":
                self._subway_recovery_terrain = terrain
            else:
                self._route_recovery_terrain = terrain
        self.layers = self.map_cfg.get("layers", [])
        wps = []
        for li in self.layers:
            wps.extend(li.get("waypoints", []))
        self.wps = wps; self.wp_i = 0; self.tgt = None
        self.layer_bounds = self.map_cfg.get("layer_bounds", [])
        self._repair_layer_bounds_for_empty_layers()
        self._recorded_route = self.map_cfg.get("recorded_route") is True and len(self.layers) > 1
        self._recorded_floor = None
        self._recorded_visited = set()
        self._recorded_direction = 1
        self._recorded_drop_near = None
        self._patrol_bounds_probe = None
        self._patrol_return_side = None
        self._patrol_return_goal = None
        self._patrol_role_recheck_until = None
        self.thresh = self.ARRIVE_X_THRESHOLD
        # ★ 下跳"已对齐"判据必须和 _state_jump_down 的到点容差(ARRIVE_X_THRESHOLD)一致：
        #   原来这里写死 5，而 _state_jump_down 用 4 -> |dx| 正好 =5 时"以为没对齐、
        #   对方又觉得没到点"，两边来回推 -> 下跳死循环（Bug①）。统一到同一个常量。
        self.climb_thresh = self.ARRIVE_X_THRESHOLD
        self.flash_edges = set()
        for i, li in enumerate(self.layers):
            if li.get("cp_flash", False):
                self.flash_edges.add(i)
        self._no_layer_warned = False  # M5修复：层级缺失警告只打一次，防止高频调用刷屏

    def _repair_layer_bounds_for_empty_layers(self):
        """★ 2026-10-06（用户要求）：老地图里存的 layer_bounds 可能是按旧规则算的 ——
          某层没有巡航点时错用"邻居层的点 ±5px"，把层边界算偏，于是判层错位。

        这里在加载地图时就地修一遍：只改**长度本来就和层数匹配**（说明这张图在用 bounds）
          且**参与的两层里有一层没有巡航点**的哪几项；算不出来的原样保留。
        只在内存里修，不写回配置（不擅自改用户的地图文件）。
        """
        try:
            _lyrs = self.layers or []
            _b = self.layer_bounds
            if not isinstance(_b, list) or len(_lyrs) < 2:
                return
            if len(_b) != len(_lyrs) - 1:      # 空列表/长度不符 = 这张图故意不用 bounds 判层
                return
            _changed = 0
            for i in range(len(_lyrs) - 1):
                _low_wps = (_lyrs[i].get("waypoints") or [])
                _up_wps = (_lyrs[i + 1].get("waypoints") or [])
                if _low_wps and _up_wps:
                    continue                    # 两层都有点 -> 老算法没问题，不碰
                _up_ref = (max(int(p[1]) for p in _up_wps) if _up_wps
                           else self._layer_platform_y(i + 1))
                _low_ref = (min(int(p[1]) for p in _low_wps) if _low_wps
                            else self._layer_platform_y(i))
                if _up_ref is None or _low_ref is None:
                    continue
                _new = int((_up_ref + _low_ref) / 2)
                if _b[i] != _new:
                    _b[i] = _new
                    _changed += 1
            if _changed:
                try:
                    self.log("🧭 层边界已按绳子位置修正 %d 处（有层没有巡航点）" % _changed)
                except Exception:
                    pass
        except Exception:
            pass

    def _climb_points_flat(self):
        """[(层号, x, y), ...]：按层顺序摊平所有爬绳点（下标和 rope_tops 一一对应）。

        ★ 2026-10-06：给"用绳子反推空层平台位置"用，和 _rope_tops_missing / 到顶判定
          用的是**同一套摊平顺序**，保证配对不错位。
        """
        out = []
        try:
            for li, L in enumerate(self.layers or []):
                for p in (L.get("climb_points") or []):
                    try:
                        out.append((li, int(p[0]), int(p[1])))
                    except Exception:
                        pass
        except Exception:
            pass
        return out

    def _map_rope_tops(self):
        """本图的 rope_tops 列表（可能含 None）。"""
        try:
            rt = (self.map_cfg or {}).get("rope_tops")
            return rt if isinstance(rt, list) else []
        except Exception:
            return []

    def _layer_platform_y(self, idx):
        """第 idx 层的"平台 y"（算层边界 / 判层用）。没有就返回 None。

        ★★ 2026-10-06（用户要求，解决"中间层没有巡航点 -> 层级判断错"）：
          某层**没有巡航点**时，不能拿"邻居层的点 ±5px"瞎猜，要用**绳子**给出的真实平台位置：
            ① 优先：**从下面爬上来的那根绳子的绳顶**（1→2 的顶 = 第 2 层平台）；
            ② 它没有 -> 退一步用**本层爬绳点的底部**（最低那层就是用它自己）；
            ③ 两个都拿不到 -> 返回 None，调用方保持原样（绝不硬编一个值）。
          若"1→2 的绳顶"和"2→3 的绳底"不一致，**以 1→2 的绳顶为准**（用户明确要求）。
        """
        try:
            _lyrs = self.layers or []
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
            # ① 从下面爬上来的那根绳子（第 idx-1 层的爬绳点）的**绳顶**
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
                        return ty                          # ★ 优先它
            # ② 本层爬绳点的**底部**（最低那层就是用它自己）
            _here = [cy for (_li, _cx, cy) in flat if _li == idx]
            if _here:
                return int(round(sum(_here) / float(len(_here))))
            return None
        except Exception:
            return None

    def _layer_of_by_bounds(self, y):
        """★ D：用地图里已经存好的 `layer_bounds` 判层；**不可用时返回 None**（调用方退回旧算法）。

        字段是什么（依据：map_editor.py 的 _save，每次保存地图都会写）：
          `layer_bounds[i]` = **第 i 层与第 i+1 层的分界 y**（≈ 相邻两层平台 y 的中点，
          y 越小越靠上）。长度恒为 len(layers)-1；某一层没有任何巡航点时那一项可能是 None
          （编辑器留的占位，保证下标 == 层号）。内置地图和自定义地图都有这个字段
          （用户 config.json 里的地图 3 = [116, 104]、地图 4 = [116, 108]，
           内置"鳄鱼潭2"是空列表 []）。

        判层规则：层号 = "y 严格高于几条分界线" = count(b for b in bounds if y < b + BIAS)，
          再夹到 [0, len(layers)-1]。（层号 0 在最下面。）

        为什么需要它（旧算法的毛病）：旧的"最近参考点"算法把**本层巡航点 + 本层爬绳点的 y**
          一起当参考点取最近的。黄点相对地图点位有 2~6px 偏移时，8px 层距的地图上会**认错层**：
          用户地图3 的 L1 平台 y=120、L2 平台 y=112、分界线 116 —— 黄点偏高 4px 时
          （人明明在 L1，黄点读到 116）正好和 L2 的参考点等距，旧算法"距离相等取层号大"的
          兜底会把 L1 判成 L2，于是机器人在 L1 上走来走去永远"到不了"L2 的巡航点。
          另外"爬绳点画在层与层之间"的地图（对照地图 C）还会把参考点本身拉偏。
          layer_bounds 是编辑器按相邻两层平台算出来的中位线，不受爬绳点画在哪影响。

        ★ 没有该字段的地图**完全不受影响**：只要 layer_bounds 为空、缺项（None）、
          长度 != len(layers)-1、或不是从下到上递减，本函数就返回 None，_layer_of 逐字节
          走原来的算法（下面 _layer_of 里那段一行没动）。
        """
        try:
            b = getattr(self, "layer_bounds", None)
            if not b or not self.layers:
                return None
            n = len(self.layers)
            if len(b) != n - 1:
                return None
            _bias = float(getattr(self, "LAYER_BOUND_DOT_BIAS_PX", 0) or 0)
            _vals = []
            for _v in b:
                if _v is None:
                    return None
                _vals.append(float(_v) + _bias)
            # 分界线必须从下到上递减（层号越大 y 越小）；数据不符合就退回旧算法
            for _i in range(len(_vals) - 1):
                if not (_vals[_i] > _vals[_i + 1]):
                    return None
            _lay = 0
            for _v in _vals:
                if y < _v:
                    _lay += 1
            if _lay < 0:
                _lay = 0
            if _lay > n - 1:
                _lay = n - 1
            return _lay
        except Exception:
            return None

    def _layer_of(self, y):
        # ★★ D 修复：地图数据里有可用的 layer_bounds 时按它判层（见 _layer_of_by_bounds 注释）；
        #    没有这个字段的地图 -> 返回 None -> 下面与改前**逐字节一致**。
        _lay_b = self._layer_of_by_bounds(y)
        if _lay_b is not None:
            # ★ 2026-10-06：黄点偏移已在读坐标处统一补掉（player_feet_offset_px），
            #   所以这里**不再需要**"刚爬完绳强行改层"那类打补丁的做法。
            return _lay_b
        if not self.layers:
            if not getattr(self, "_no_layer_warned", False):   # 2026-10-08 修：属性可能尚未初始化 -> 之前会抛 AttributeError 让 _cruise 整帧失效（愣住）
                self._no_layer_warned = True
                self.log("⚠️ 地图没有配置层级，现在只有1层巡航点，请确保角色处于正确层数")
            return 0
        best_layer = 0
        best_dist = float('inf')
        
        for i, layer in enumerate(self.layers):
            # 收集该层所有的纵向参考点：本层巡航点 + 本层通往上一层的爬绳点
            y_coords = []
            for wp in layer.get("waypoints", []):
                y_coords.append(wp[1])
            for cp in layer.get("climb_points", []):
                y_coords.append(cp[1])
            
            if not y_coords:
                # ★ 2026-10-06（用户要求）：这层一个点都没有（例如中间层只有绳子）->
                #   用"从下面爬上来的那根绳子的绳顶"当它的平台位置，再判层。
                _py = self._layer_platform_y(i)
                if _py is not None:
                    y_coords.append(_py)
            if not y_coords:
                continue
            
            # 取该层所有点中距离当前y最近的距离作为该层的“距离”
            min_dist_for_layer = min(abs(y - yc) for yc in y_coords)
            
            # 如果距离更近，或者距离完全相等且层号更大（防止永远0层），则更新
            if min_dist_for_layer < best_dist:
                best_dist = min_dist_for_layer
                best_layer = i
            elif min_dist_for_layer == best_dist and i > best_layer:
                best_layer = i
                
        return best_layer

    def _is_layer(self, y, target):
        return self._layer_of(y) == target

    def set_akey(self, k): self.akey = k
    def set_akey2(self, k, prob):
        self.akey2 = k
        self.akey2_prob = max(0.0, min(1.0, prob))

    def set_group_attack_key(self, key, *, symmetric_key=""):
        normalized = key.strip().lower() if isinstance(key, str) else ""
        symmetric = symmetric_key.strip().lower() if isinstance(symmetric_key, str) else ""
        requires_facing = not normalized or normalized != symmetric
        if normalized != self.group_attack_key or requires_facing != getattr(self, "group_attack_requires_facing", True):
            self._reset_group_attack_debounce()
            self._last_group_attack_turn = None
            self._smart_symmetric_turn_until = 0.0
            self._last_symmetric_submission_at = None
            self._symmetric_evidence = self._SymmetricEvidence()
        self.group_attack_key = normalized
        self.group_attack_requires_facing = requires_facing

    def _pick_attack_key(self):
        """每轮攻击开始时随机选择攻击键"""
        if self.akey2 and self.akey2_prob > 0 and random.random() < self.akey2_prob:
            self._cur_attack_key = self.akey2
        else:
            self._cur_attack_key = self.akey
        return self._cur_attack_key
    def set_jkey(self, k): self.jkey = k

    def set_attack_pattern(self, pattern, low, high):
        pattern = pattern if pattern in ("normal", "jump", "group") else "normal"
        delay = resolve_jump_attack_delay(low, high)
        if pattern != self.attack_pattern:
            self.kc.clear_jump_attack()
            self._smart_verified_turn = None
            self._smart_turn_origin = None
            self._normal_turn_recheck = None
            if "group" in (pattern, self.attack_pattern):
                self._reset_group_attack_debounce()
                self._last_group_attack_turn = None
                self._smart_symmetric_turn_until = 0.0
                self._last_symmetric_submission_at = None
                self._symmetric_evidence = self._SymmetricEvidence()
                self.kc.clear_burst()
                self._smart_burst_until = self._smart_tap_t = 0.0
            self._attack_jump_until = 0.0
            self._stand_attack_jump_until = 0.0
        self.attack_pattern = pattern
        self.jump_attack_delay = delay

    def _jump_attack_steps(self, key, count, *, gap_low=0.0, gap_high=0.0, followup=None):
        jump = str(self.jkey or "").strip().lower()
        attack = str(key or "").strip().lower()
        if self.attack_pattern != "jump":
            return None
        on_board = self.kc.board_jump_selected()
        if not jump or not attack or attack == jump or jump in MOVEMENT_KEYS or attack in MOVEMENT_KEYS:
            if on_board:
                self.kc._log("跳攻需要两个不同的有效键位。", throttle=3.0)
                return 0.0
            return None
        if on_board:
            hold = round(Human.tap_hold() * 1000)
            delays = tuple(round(random.uniform(*self.jump_attack_delay) * 1000) for _ in range(count))
            gaps = tuple(min(5000, max(0, round(random.uniform(gap_low, gap_high) * 1000)))
                         for _ in range(count - 1))
            options = {"followup": followup} if followup else {}
            if self.kc.queue_board_jump_attack(jump, attack, hold, 0, delays, gaps, **options):
                return board_jump_duration_ms(hold, 0, delays, gaps) / 1000
            return 0.0
        steps = []
        delay = 0.0
        for index in range(count):
            steps.append((delay, jump, "jump_attack_jump"))
            delay += random.uniform(*self.jump_attack_delay)
            steps.append((delay, attack, "jump_attack_key"))
            if index + 1 < count:
                delay += 0.20 + random.uniform(gap_low, gap_high)
        return delay if self.kc.queue_jump_attack(steps) else None

    def _tap_attack(self, key):
        delay = self._jump_attack_steps(key, 1)
        if delay is None:
            self.kc.tap(key)
        return delay

    def set_attack_duration(self, min_low, min_high, max_d):
        self.attack_min_low = max(0.5, min(20.0, float(min_low)))
        self.attack_min_high = max(0.5, min(20.0, float(min_high)))
        self.attack_max_dur = max(0.5, min(20.0, float(max_d)))
        if self.attack_min_high > self.attack_max_dur:
            self.attack_min_high = self.attack_max_dur

    def _rand_min_dur(self):
        return random.uniform(self.attack_min_low, self.attack_min_high)

    def trigger_road_attack(self):
        now = time.monotonic()
        # ★★ 站桩模式：**反击整条路不可达**（用户验收标准）。
        #   为什么必须在这里拦：反击会把 self.st 切到 ATTACK -> `_atk()` 每帧
        #   `kc.hold(dir_key)` 并 `_pick_next_target()` **换点**（= 站着不动也换点 + 长按走路）。
        #   站桩下"被打"是常态，所以这条不是理论风险。
        # ★ 2026-10-08（用户要求：出范围就交给巡航回去）：只有"人还在点位到达范围内"时
        #   才禁爬绳（站桩不离开点位）；一旦出范围，爬绳/下跳全部放行，让巡航把人带回来。
        if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
            return False
        if now < self._road_attack_cd:
            return False
        # 被打反击（盲打时长/经验值那套）只在盲打模式下生效；智能打怪模式下交给智能打怪处理
        if not self.blind_attack:
            return False
        if self.st != self.CRUISE or getattr(self, "_jp_seq", None):
            return False
        # ★ 2026-10-02（用户反馈"挂绳子上不动"，仿真复现，用户第一怀疑成立）：
        #   凡是**自己按着上/下键**的导航子状态，一律**不触发反击**：
        #     · NAV_CLIMBING   爬绳：全程按住上键
        #     · NAV_VERT_ALIGN 纵向对齐：按住上/下 + 点闪现
        #     · NAV_JUMP_DOWN  下跳：按住下 + 点跳
        #     · NAV_JUMP_VERIFY 下跳验证
        #   旧写法只豁免"目标点同层"，目标点在**另一层**时照样反击 —— 而反击第一步是
        #   self.kc.release_all()，会把爬绳的上键一起松掉，人立刻停在绳子上不动。
        #   仿真实证：触发前 kc.down=['up']；触发后 kc.down=[]、sub_st=None、st=ATTACK。
        #   智能打怪早就有同样的豁免（见 _smart_attack_tick 的让路规则），这里补齐对称。
        if getattr(self, "sub_st", None) in (self.NAV_CLIMBING, self.NAV_VERT_ALIGN,
                                             self.NAV_JUMP_DOWN, self.NAV_JUMP_VERIFY):
            return False
        if not self.tgt or not self.last:
            return False
        x = self.last[0]
        # 保存反击前的子状态，打完恢复
        self._pre_attack_sub_st = self.sub_st
        self.kc.release_all()
        self._road_attack = True
        self._road_attack_round = 0
        self._road_attack_switch = random.random() < 0.50  # 50%概率换边
        # 优先朝视觉检测到的附近怪物反击；没有则按目标方向盲打
        near = self._nearest_monster(max_px=self.COUNTER_RANGE)
        if near is not None:
            _pl = self._vision_player()
            if _pl is not None and getattr(_pl, "bbox", None) is not None:
                _pcx = _pl.bbox[0] + _pl.bbox[2] * 0.5
                _mcx = int(near[1]) + int(near[3]) * 0.5
                self.attack_dir = "right" if _mcx >= _pcx else "left"
            else:
                self.attack_dir = "right" if self.tgt[0] > x else "left"
        else:
            self.attack_dir = "right" if self.tgt[0] > x else "left"
        self.attack_phase = 0
        self._phase_min_dur = self._rand_min_dur()
        self._pick_attack_key()
        self.st = self.ATTACK
        self.at_t0 = time.monotonic()
        self._attack_first_tap_t = time.monotonic() + Human.reaction()  # 人类反应延迟
        self._next_atk_tap_t = 0.0
        self._attack_jump_until = 0.0
        self.kt = None
        self.sub_st = None
        self._stuck_last_x = None
        self._stuck_last_y = None
        # ★ 拟人化（每次反击重抽）：冷却 3~6 秒，不再固定 4 秒
        #   （在"触发反击"这一刻抽一次存下来，之后 if now < self._road_attack_cd 只读它）
        self._road_attack_cd = now + random.uniform(3.0, 6.0)
        state_name = self._pre_attack_sub_st or "巡航"
        self.log(f"💥 血量减少！触发反击 (面向: {self.attack_dir}, 换边: {'是' if self._road_attack_switch else '否'}, 暂停: {state_name}, 技能: {self._cur_attack_key})")
        return True

    def _resume_after_road_attack(self):
        """反击结束后恢复之前的子状态"""
        saved = self._pre_attack_sub_st
        self._pre_attack_sub_st = None
        self._stuck_last_x = None
        self._stuck_last_y = None
        if saved == self.NAV_CLIMBING:
            # 恢复爬绳：重置跳跃计时，重新评估位置
            if self.tgt and self.last:
                _cur_layer = self._layer_of(self.last[1])
                _tgt_layer = self._layer_of(self.tgt[1])
                self._enter_climbing(self.last[0], _tgt_layer, _cur_layer)
            else:
                self.sub_st = self.NAV_CLIMBING
                self._climb_cp = None
                self.log("↩️ 反击结束，恢复爬绳（缺少坐标，直接设置状态）")
        elif saved == self.NAV_VERT_ALIGN:
            # 恢复纵向对齐：完整重新初始化所有相关状态
            if self.tgt and self._vert_dir:
                self._enter_vert_align(self._vert_dir, self.tgt)
            else:
                # 缺少目标或方向，降级为水平导航
                self._enter_nav_horiz()
            self.log("↩️ 反击结束，恢复纵向对齐")
        elif saved == self.NAV_JUMP_DOWN or saved == self.NAV_JUMP_VERIFY:
            # 恢复下跳：重新开始
            self._jd_phase = 0
            self._jd_phase_t = time.monotonic()
            self._jump_start_y = None
            self.sub_st = self.NAV_JUMP_DOWN
            self.log("↩️ 反击结束，恢复下跳")
        elif saved == self.NAV_STUCK:
            self._enter_nav_horiz()
        else:
            self._enter_nav_horiz()

    def set_fast_move(self, enabled, mtype, dash_key, cooldowns=None):
        self.fast_move = enabled
        self.move_type = mtype
        self.dash_key = dash_key
        if cooldowns is not None:
            self.fast_move_cooldowns = resolve_fast_move_cooldowns(cooldowns)

    # ===== 视觉智能打怪接入 =====
    def set_vision(self, v):
        """App 每 tick 注入最新视觉结果（玩家状态 + 怪物框）。"""
        self._vision = v
        self._review_role_position(v)
        if not (self.run and self.smart_monster and self.vision_enabled and self.attack_pattern == "group"):
            self._logged_group_player_status = None
            return
        player = self._vision_player()
        status = self._combat_player_status(player)
        if status == "lost":
            self._group_last_owner_uncertain = time.time()
        previous = getattr(self, "_logged_group_player_status", None)
        used_extension = previous == "estimated" and getattr(self, "_logged_group_extended_estimate", False)
        if status == "estimated":
            used_extension |= bool(getattr(player, "extended_world_estimate", False))
        self._logged_group_extended_estimate = status == "estimated" and used_extension
        if status != previous:
            self._logged_group_player_status = status
            mobs = self._group_mobs_in_box(player.bbox) if status == "confirmed" else None
            count = len(mobs) if mobs is not None else None
            detail = ""
            if status != "confirmed" or previous == "estimated":
                detail = self._role_estimate_log_detail(v or {}, player, previous, status, used_extension)
            self._log_combat_sample(f"人物状态 {previous or '-'}→{status}", player, count, detail=detail)

    def _review_role_position(self, vision):
        if not (self.run and self.vision_enabled and vision):
            self._finish_role_loss(time.monotonic(), None, "capture_unavailable")
            self._combat_review_role = self._combat_review_position = None
            self._combat_review_projection = None
            self._finish_combat_wait(time.monotonic(), "capture_unavailable")
            return
        captured = vision.get("capture_ts", vision.get("frame_ts", 0.))
        if not 0 <= time.time() - captured <= .25:
            return
        timing = vision.get("timing") or {}
        now = time.monotonic()
        stamp = timing.get("captured_mono") or now
        scope = vision.get("map_id"), timing.get("capture_epoch")
        player = vision.get("player")
        status = self._combat_player_status(player)
        source = getattr(player, "prediction_source", "") or "-"
        current = scope, status, source
        previous = getattr(self, "_combat_review_role", None)
        if previous is not None and previous[0] != scope:
            self._finish_role_loss(now, player, "capture_scope_changed")
            self._combat_review_position = None
            previous = None
        self._combat_review_role = current
        if status == "confirmed":
            x, y, width, height = player.bbox
            world = vision.get("minimap_world_sample")
            world = world[1:3] if world is not None and 0 <= stamp - world[0] <= .25 else None
            self._combat_review_position = (stamp, (x + width * .5, y + height), world)
        previous_status = previous[1] if previous is not None else "-"
        diagnostic = vision.get("role_estimate_diagnostic")
        if scope[0] == "010004134" and diagnostic is not None:
            self._review_role_projection(scope, timing, player, status, diagnostic)
        reason = vision.get("role_estimate_result") or getattr(diagnostic, "reason", None) or "-"
        if status == "lost" and previous_status != "lost":
            sequence = getattr(self, "_combat_review_loss_sequence", 0) + 1
            self._combat_review_loss_sequence = sequence
            position = getattr(self, "_combat_review_position", None)
            self._combat_review_loss = sequence, stamp, scope[0], position
            self._log_combat_sample("定位复盘 event=lost_start", player, None,
                                    detail=(f" episode_id={sequence} map={scope[0] or '-'} mode={self.attack_pattern}"
                                            f" capture_mono_s={stamp:.6f} from_status={previous_status}"
                                            f" cause={reason}{self._review_position_text(position, stamp)}"))
        elif previous_status == "lost" and status != "lost":
            self._finish_role_loss(stamp, player, "visual_reacquired" if status == "confirmed" else "estimated")
        if current != previous and (status == "estimated" or previous_status == "estimated"):
            previous_source = previous[2] if previous is not None else "-"
            self._log_combat_sample("定位复盘 event=estimate_transition", player, None,
                                    detail=(f" map={scope[0] or '-'} mode={self.attack_pattern} capture_mono_s={stamp:.6f}"
                                            f" from_status={previous_status} to_status={status}"
                                            f" from_source={previous_source} estimate_source={source} cause={reason}"))

    def _review_role_projection(self, scope, timing, player, status, diagnostic):
        reason = diagnostic.reason
        if diagnostic.world_blocker == "world_projection_drift":
            trigger = "world_projection_drift"
        elif reason in ("world_projection_drift", "minimap_excursion_pending"):
            trigger = reason
        else:
            return
        frame, stamp = timing.get("capture_sequence"), timing.get("captured_mono")
        if frame is None or stamp is None or not diagnostic.stationarity_trace:
            return
        previous = getattr(self, "_combat_review_projection", None)
        if previous is not None and previous[0] == scope:
            _, last_frame, logged_at = previous
            if frame <= last_frame:
                return
        else:
            logged_at = {}
        self._combat_review_projection = scope, frame, logged_at
        # Keep the first actual loss even if its drift was already seen while estimated.
        key = trigger, status
        if stamp - logged_at.get(key, float("-inf")) < .25:
            return
        logged_at[key] = stamp
        payload = dict(diagnostic.stationarity_trace, reason=trigger, estimate_reason=reason,
                       world_blocker=diagnostic.world_blocker, stationary_blocker=diagnostic.stationary_blocker,
                       minimap_delta_px=diagnostic.minimap_delta_px, projection_delta_px=diagnostic.projection_delta_px,
                       lock_age_s=diagnostic.lock_age_s, anchor_age_s=diagnostic.anchor_age_s,
                       limit_s=diagnostic.limit_s)
        try:
            trace = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            trace = json.dumps({"reason": trigger, "trace_error": str(exc)}, ensure_ascii=False)
        self._log_combat_sample("定位投影取证", player, None,
                                detail=(f" map={scope[0]} capture_epoch={scope[1] if scope[1] is not None else '-'}"
                                        f" capture_mono_s={stamp:.6f} trace={trace}"))

    @staticmethod
    def _review_position_text(position, stamp):
        def point(values):
            return ",".join(f"{value:.1f}" for value in values) if values is not None else "-"

        last_at, screen, world = position if position is not None else (None, None, None)
        age = round(max(0., stamp - last_at) * 1000) if last_at is not None else "-"
        return (f" last_confirmed_screen={point(screen)} last_confirmed_world={point(world)}"
                f" last_confirmed_age_ms={age}")

    def _finish_role_loss(self, stamp, player, reason):
        loss = getattr(self, "_combat_review_loss", None)
        if loss is None:
            return
        self._combat_review_loss = None
        sequence, start, map_id, position = loss
        self._log_combat_sample("定位复盘 event=lost_end", player, None,
                                detail=(f" episode_id={sequence} map={map_id or '-'} mode={self.attack_pattern}"
                                        f" start_mono_s={start:.6f} capture_mono_s={stamp:.6f}"
                                        f" duration_ms={round(max(0., stamp - start) * 1000)} end_reason={reason}"
                                        f"{self._review_position_text(position, stamp)}"))

    def _review_health(self, observation):
        if observation is None:
            return
        epoch, frame, stamp, hp = observation
        previous = getattr(self, "_combat_review_health", None)
        if previous is not None and epoch == previous[0] and frame == previous[1]:
            return
        self._combat_review_health = observation
        if previous is None or epoch != previous[0] or not 0 < stamp - previous[2] <= .35 or hp >= previous[3]:
            return
        self._combat_review_last_hp_drop = epoch, stamp
        self._log_combat_sample("战斗复盘 event=hp_drop", self._vision_player(), None,
                                detail=(f" hp_before={previous[3]} hp_after={hp} sample_mono_s={stamp:.6f}"
                                        f" hp_frame={frame} hp_epoch={epoch} knockback=unknown"))

    def _review_combat_wait(self, result):
        event = result.get("event")
        hint, count = getattr(self, "_combat_review_wait_hint", (None, None))
        blockers = {"smart_hold", "smart_wait_role", "smart_turn", "smart_burst", "smart_wait",
                    "buff_cast", "human_idle", "blind_hold", "blind_skip_vertical", "jump_wait_position",
                    "partial_position_loss", "climb_wait_combat", "vision_stale"}
        now = time.monotonic()
        if event not in blockers and not (event == "smart_attack" and hint == "tap_cooldown"):
            self._finish_combat_wait(now, event or "no_wait")
            return
        vision = self._vision or {}
        timing = vision.get("timing") or {}
        stamp = vision.get("capture_ts", vision.get("frame_ts", 0.))
        visible = None
        if ("monsters" in vision and not vision.get("provisional_role_frame")
                and 0 <= time.time() - stamp <= .25):
            visible = sum(not self._is_pred(mob) for mob in vision["monsters"])
        last_drop = getattr(self, "_combat_review_last_hp_drop", None)
        hp_at = (last_drop[1] if last_drop is not None and last_drop[0] == timing.get("capture_epoch")
                 and 0 <= now - last_drop[1] <= 1.25 else None)
        blocker = hint or event
        wait = getattr(self, "_combat_review_wait", None)
        if wait is not None and (blocker != wait["blocker"] or event != wait["event"]):
            self._finish_combat_wait(now, "blocker_changed")
            wait = None
        if wait is None:
            if not (visible or count or hp_at is not None):
                return
            wait = self._combat_review_wait = {
                "blocker": blocker, "event": event, "start": now, "visible": visible,
                "count": count, "hp_at": hp_at, "long": False, "map": vision.get("map_id")}
        if visible is not None:
            wait["visible"] = max(wait["visible"] or 0, visible)
        if count is not None:
            wait["count"] = max(wait["count"] or 0, count)
        if hp_at is not None:
            wait["hp_at"] = hp_at
        if now - wait["start"] >= 1.0 and not wait["long"]:
            wait["long"] = True
            self._emit_combat_wait("wait_long", wait, now, "ongoing")

    def _finish_combat_wait(self, now, reason):
        wait = getattr(self, "_combat_review_wait", None)
        self._combat_review_wait = None
        if wait is not None and now - wait["start"] >= .20:
            self._emit_combat_wait("wait_end", wait, now, reason)

    def _emit_combat_wait(self, event, wait, now, reason):
        hp_age = round((now - wait["hp_at"]) * 1000) if wait["hp_at"] is not None else "-"
        visible = "-" if wait["visible"] is None else wait["visible"]
        self._log_combat_sample(f"战斗复盘 event={event}", self._vision_player(), wait["count"],
                                detail=(f" blocker={wait['blocker']} decision={wait['event']} map={wait['map'] or '-'}"
                                        f" mode={self.attack_pattern} start_mono_s={wait['start']:.6f}"
                                        f" end_mono_s={now:.6f} duration_ms={round((now - wait['start']) * 1000)}"
                                        f" visible_boxes={visible} last_hp_drop_ms={hp_age} end_reason={reason}"))

    def _role_estimate_log_detail(self, vision, player, previous, status, used_extension):
        diagnostic = vision.get("role_estimate_diagnostic")
        result = vision.get("role_estimate_result")
        reason = "visual_reacquired" if status == "confirmed" else (
            result or getattr(diagnostic, "reason", None) or "no_estimate_diagnostic")
        key = "estimate_exit" if previous == "estimated" and status != "estimated" else "estimate_reason"

        def age_ms(field):
            seconds = getattr(diagnostic, field, None)
            return round(seconds * 1000) if seconds is not None and math.isfinite(seconds) else "-"

        minimap_delta = getattr(diagnostic, "minimap_delta_px", None)
        minimap_delta_text = "-" if minimap_delta is None else ",".join(f"{axis:.2f}" for axis in minimap_delta)
        projection_delta = getattr(diagnostic, "projection_delta_px", None)
        projection_delta_text = "-" if projection_delta is None else f"{projection_delta:.1f}"
        packet = self._current_group_observation(vision, time.time())
        group_owner = "-" if packet is None else packet.get("owner_state", "-")
        group_live = "-"
        if group_owner in ("confirmed", "held", "world", "lost_stationary"):
            dying = packet.get("dying_mobs", ())
            group_live = sum(self._group_live_target(mob, dying) for mob in packet.get("live_mobs", ()))
        stationary_blocker = getattr(diagnostic, "stationary_blocker", "")
        jitter_mode = (getattr(diagnostic, "stationarity_trace", None) or {}).get("jitter_mode")
        if vision.get("map_id") == "010004134":
            diagnostic_kind = None
            if group_owner == "world" and group_live == 0:
                diagnostic_kind = "world_empty"
            elif stationary_blocker == "stationarity_unverified":
                diagnostic_kind = stationary_blocker
            if diagnostic_kind is not None:
                self._log_group_diagnostic(diagnostic_kind, vision, player, diagnostic, packet)
        return (f" {key}={reason} estimate_lock_age_ms={age_ms('lock_age_s')} "
                f"estimate_anchor_age_ms={age_ms('anchor_age_s')} estimate_window_ms={age_ms('limit_s')} "
                f"world_550_eligible={int(getattr(player, 'world_prediction_age_s', None) is not None)} "
                f"world_550_used={int(used_extension)} "
                f"stationary_blocker={getattr(diagnostic, 'stationary_blocker', '') or '-'} "
                f"world_blocker={getattr(diagnostic, 'world_blocker', '') or '-'} "
                f"minimap_delta_px={minimap_delta_text} projection_delta_px={projection_delta_text} "
                f"stationary_jitter={int(getattr(diagnostic, 'stationary_jitter', False))} "
                f"jitter_mode={jitter_mode or '-'} "
                f"role_group_owner={group_owner} role_group_live={group_live} "
                f"role_group_held={packet.get('continuity_count', 0) if packet is not None else 0}")

    def _log_group_diagnostic(self, kind, vision, player, diagnostic, packet):
        """Write a compact snapshot for the two problematic Tomb I transitions."""
        now = time.monotonic()
        last = getattr(self, "_group_diagnostic_logged_at", None)
        if last is None:
            self._group_diagnostic_logged_at = last = {}
        if now - last.get(kind, float("-inf")) < .75:
            return

        group = None
        previous_confirmed = None
        if packet is not None:
            group = packet.get("group_diagnostic")
            if group is None:
                group = {"owner_bbox": packet.get("owner_bbox")}
            captured = packet["capture_ts"]
            prior = next((row for row in reversed(vision.get("group_observations") or ())
                          if row.get("scope") == packet.get("scope") and row.get("owner_state") == "confirmed"
                          and 0 < captured - row["capture_ts"] <= .55), None)
            if prior is not None:
                prior_group = prior.get("group_diagnostic") or {}
                previous_confirmed = {
                    "frame": prior.get("capture_sequence"), "owner_bbox": prior.get("owner_bbox"),
                    "attack_bounds": prior_group.get("attack_bounds"),
                    "in_box": [row[1:5] for row in prior.get("live_mobs", ())[:6]],
                    "recoveries": prior_group.get("recoveries"),
                }
        rejected = []
        if kind == "world_empty":
            dying = packet.get("dying_mobs", ())
            for mob in packet.get("live_mobs", ())[:6]:
                predicted = self._is_pred(mob)
                death_overlap = any(self._group_box_matches(mob[1:5], dead[1:5]) for dead in dying)
                rejected.append({"box": mob[1:5], "predicted": predicted, "death_overlap": death_overlap,
                                 "fake_spot_inferred": not predicted and not death_overlap})

        payload = {
            "reason": kind,
            "group_frame": packet.get("capture_sequence") if packet is not None else None,
            "owner_state": packet.get("owner_state") if packet is not None else None,
            "group": group,
            "combat_filtered_boxes": rejected,
            "previous_confirmed": previous_confirmed,
            "stationarity": getattr(diagnostic, "stationarity_trace", None),
        }
        last[kind] = now
        try:
            detail = " trace=" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            detail = f" reason={kind} trace_error={exc}"
        self._log_combat_sample("群攻取证", player, 0 if kind == "world_empty" else None, detail=detail)

    @staticmethod
    def _combat_player_status(player):
        if player is not None and getattr(player, "locked", True):
            if getattr(player, "predicted", False):
                return "estimated"
            if getattr(player, "bbox", None) is not None:
                return "confirmed"
        return "lost"

    def _log_combat_sample(self, event, player, live_count, *, detail=""):
        status = self._combat_player_status(player)
        vision = self._vision or {}
        timing = vision.get("timing") or {}
        seq = timing.get("capture_sequence")
        captured_at = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        age_ms = round((time.time() - captured_at) * 1_000) if captured_at else "-"
        evidence = getattr(player, "prediction_source", "")
        if not evidence:
            evidence = "held" if status == "estimated" and getattr(player, "last_confirmed_bbox", None) else "-"
        count = live_count if live_count is not None else "NA"
        try:
            self.log(f"[打怪诊断] {event} live_count={count} player={status} estimated={int(status == 'estimated')} "
                     f"frame={seq if seq is not None else '-'} age_ms={age_ms} prediction={evidence}{detail}")
        except Exception:
            pass

    def job_range_px(self, job):
        """职业 -> 攻击距离（红框半宽）。旧名字自动换算，认不出给个中间值。"""
        try:
            name = self.JOB_ALIAS.get(str(job), str(job))
            return int(self.JOB_RANGES.get(name, 117))
        except Exception:
            return 117

    def set_vision_options(self, enabled=None, smart=None, blind=None, job=None,
                           stand=None,
                           hold_min=None, hold_max=None, clear_min=None, clear_max=None,
                           attack_range=None, attack_range_y=None,
                           attack_range_y_custom=None, giveup=None, fake_on=None,
                           stand_monster=None, stand_dir=None, attack_times=None,
                           burst_gap_min=None, burst_gap_max=None):
        if enabled is not None:
            self.vision_enabled = bool(enabled)
        if smart is not None:
            self.smart_monster = bool(smart)
        if blind is not None:
            self.blind_attack = bool(blind)
        if job is not None:
            self.job_type = str(job)
            self.attack_range_px = self.job_range_px(self.job_type)
        if attack_range is not None:
            try:
                self.attack_range_px = max(1, int(attack_range))   # ★ 不再擅自抬到 20：用户填多少就是多少
            except Exception:
                pass
        # ★ 2026-10-12：红框高度（Y 轴）与"是否自定义"标志
        if attack_range_y is not None:
            try:
                self.attack_box_h = max(1, int(attack_range_y))
            except Exception:
                pass
        if attack_range_y_custom is not None:
            self.attack_box_y_custom = bool(attack_range_y_custom)
        if hold_min is not None:
            try:
                self.SMART_HOLD_MIN = max(0.0, float(hold_min))
            except Exception:
                pass
        if hold_max is not None:
            try:
                self.SMART_HOLD_MAX = max(0.0, float(hold_max))
            except Exception:
                pass
        # 绿框确认时长（0.6~0.9 随机区间）：用户可以调，默认 0.6/0.9
        if clear_min is not None:
            try:
                self.SMART_CLEAR_MIN = max(0.0, float(clear_min))
            except Exception:
                pass
        if clear_max is not None:
            try:
                self.SMART_CLEAR_MAX = max(0.0, float(clear_max))
            except Exception:
                pass
        if giveup is not None:
            # 打多久还不死就判为"打不死的假目标"（按自己攻击力设）
            try:
                self.SMART_GIVEUP_SEC = float(giveup)
            except Exception:
                pass
        # ★ 2026-10-05（用户要求）：识别到怪物攻击几次（1~5）
        if attack_times is not None:
            try:
                # ★ 2026-10-18：这里以前是 max(2, ...) —— "改成1又变回2"的真凶
                self.SMART_ATTACK_TIMES = max(1, min(5, int(attack_times)))
            except Exception:
                pass
        # ★ 2026-10-06：一轮里每一下攻击之间的空档（可调，见 ATK_BURST_GAP_MIN 的注释）
        if burst_gap_min is not None or burst_gap_max is not None:
            try:
                if burst_gap_min is not None:
                    self.ATK_BURST_GAP_MIN = max(0.0, float(burst_gap_min))
                if burst_gap_max is not None:
                    self.ATK_BURST_GAP_MAX = max(0.0, float(burst_gap_max))
            except Exception:
                pass
        if fake_on is not None:
            on = bool(fake_on)
            if on != self.SMART_FAKE_ON:
                # 关掉时顺手清空黑名单/计时，重新打开立刻可用
                self._smart_fake = []
                self._smart_reset_lock()
            self.SMART_FAKE_ON = on
        # 站桩模式
        if stand is not None:
            self.set_stand_mode(bool(stand))
        if stand_monster is not None or stand_dir is not None:
            self.set_stand_attack(monster=stand_monster, direction=stand_dir)
        self._push_attack_range()

    def set_stand_mode(self, on):
        """站桩模式开关。"""
        self.stand_mode = bool(on)
        # ★ 站桩闸门同步：进站桩就打开守卫、清空窗口；出站桩就整体放行（绝不影响其他模式）
        try:
            self.kc._stand_gate.refresh_keys()
            self.kc._stand_gate.enabled = self.stand_mode
            self.kc._stand_gate.reset()
        except Exception:
            pass
        if self.stand_mode:
            # 进站桩：站住不动，等站桩自己的处置函数（_stand_hold）接管
            # ★★【修站桩·缺口 G-1】半路进站桩的「状态机硬复位」：
            #    用户很可能是在**别的工作模式正跑着**的时候把站桩勾上的。那一刻
            #    `self.st` 可能还是 ATTACK（盲目打怪/被打反击的循环），而
            #    `_update_impl` 对 ATTACK 的分支是**直接调 `_atk()`**：
            #        `_atk()` 每帧 `kc.hold(dir_key)` 按住方向键不放
            #        （持续 phase_dur = 自适应，最长 attack_max_dur 秒），
            #        station 闸门只能把单次按住截断在 STAND_HOLD_MAX_SEC(0.46s)，
            #        可它下一帧又按下去了 —— 净效果是"站桩下左右来回走"，
            #        照样能一步步挪出平台边缘（这正是"站桩会掉下来"的一条路）。
            #    所以这里一次性退出所有"会走路的循环"，并把它们的残留状态清干净。
            #    （`_atk()` 自己也有一道同样的硬闸，两层互不依赖。）
            try:
                self.kc.release_all()
            except Exception:
                pass
            try:
                self.st = self.CRUISE
                self.sub_st = None
                self.attack_phase = 0
                self.attack_dir = None
                self.kt = None
                self._last_y = None
                self._road_attack = False
                self._road_attack_round = 0
                self._pre_attack_sub_st = None
                self._blind_move_t = None
            except Exception:
                pass
            self._stand_atk_t = 0.0
            self._stand_atk_dir = None
            # ★【R6】回正档位复位：每次进站桩都从"近档（小步慢收）"起步，
            #   绝不带着上一次的"远档大步长"开局（那会在点位附近一步冲过头）。
            self._stand_recenter_band = None
        else:
            try:
                self.kc.release("left"); self.kc.release("right")
            except Exception:
                pass

    def set_stand_attack(self, monster=None, direction=None):
        """站桩模式的两个子选项：是否用识别怪物、攻击方向。"""
        if monster is not None:
            # ★ 2026-10-13（用户要求）：站桩只有不识别怪物这一个分支，一律固定 False。
            self.stand_attack_monster = False
            self._stand_atk_t = 0.0
            self._stand_atk_dir = None
        if direction is not None:
            d = str(direction)
            # 允许中文/英文两种写法。
            # ★ 2026-10-12：删掉"左右随机"（用户要求）；老配置里的 "random" 一律按"只打左边"。
            self.stand_attack_dir = {"只打左边": "left", "只打右边": "right",
                                     "左右随机": "left", "random": "left"}.get(d, d)
        # 键位可能刚变（攻击键/跳键/闪现键）-> 闸门重新读一遍
        try:
            self.kc._stand_gate.refresh_keys()
        except Exception:
            pass

    def _model_wanted(self):
        """现在到底要不要跑怪物识别模型。

        ★ 按用户要求：
          · 智能打怪开着                     -> 要
          · 站桩模式（固定不识别怪物）        -> **不要**（所以开站桩会自动关掉识别模型）
          · 其余（盲打）                     -> 不要，模型一点都不启动
        """
        try:
            if getattr(self, "stand_mode", False):
                return False
            if self.smart_monster:
                return True
        except Exception:
            pass
        return False

    def can_start_without_waypoints(self):
        return self.vision_enabled and self._model_wanted() and not self.blind_attack


    def _push_attack_range(self):
        """攻击距离/红框高度变了 -> 通知界面层去更新预览窗口的红框。"""
        cb = getattr(self, "vision_range_cb", None)
        if cb is None:
            return
        try:
            cb(self.attack_range_px, self.attack_box_h)
        except TypeError:
            # 兼容只接受一个参数的老回调
            try:
                cb(self.attack_range_px)
            except Exception:
                pass
        except Exception:
            pass

    def _vision_monsters(self):
        v = self._vision
        if not v:
            return []
        m = v.get("monsters")
        return m if isinstance(m, (list, tuple)) else []

    def _vision_player(self):
        v = self._vision
        if not v:
            return None
        return v.get("player")

    def _same_layer(self, pbox, m):
        """同层判定：怪物的框和玩家「头顶 ~ 脚下」这条竖带沾到，就算站在同一平台。

        比"脚底高度差"更稳：同层的高个怪脚底和玩家齐平但中心高很多，用中心距离会被误杀；
        上下层的怪框根本碰不到这条带子，直接排除。"""
        _, py, _, ph = pbox
        m_top = float(m[2]); m_bot = float(m[2]) + float(m[4])
        a_top = py - self.SAME_LAYER_MARGIN
        a_bot = py + ph + self.SAME_LAYER_MARGIN
        return not (m_bot < a_top or m_top > a_bot)

    def _nearest_monster(self, max_px=None, y_tol=None):
        """返回离玩家最近的**同层**怪物 (score,x,y,w,h)；无则 None。
        max_px 为水平范围；y_tol 保留参数兼容，同层判定统一走 _same_layer。"""
        player = self._vision_player()
        mobs = self._vision_monsters()
        if player is None or getattr(player, "bbox", None) is None or not mobs:
            return None
        pbox = player.bbox
        pcx = pbox[0] + pbox[2] * 0.5
        best = None
        best_d = 1e9
        for m in mobs:
            try:
                x, w = int(m[1]), int(m[3])
            except Exception:
                continue
            dx = (x + w * 0.5) - pcx
            if max_px is not None and abs(dx) > max_px:
                continue
            if not self._same_layer(pbox, m):
                continue
            d = abs(dx)
            if d < best_d:
                best_d = d
                best = m
        return best

    def _smart_exit(self, reason, *, turn_reason="combat_exit"):
        """退出智能打怪：松开所有键，交回巡航。"""
        try:
            self.kc.release_all()
        except Exception:
            pass
        self._smart_active = False
        self._smart_target_x = None
        # ★ 退出战斗：不再占住这一轮（剩下的几下已经提交给写线程，照样会打出去）
        self._smart_burst_until = 0.0
        self._smart_missed = 0
        # 绿框确认用的时间戳一起清掉：下一场战斗从零开始计
        self._smart_seen_t = 0.0
        self._smart_miss_frame_ts = 0.0
        self._smart_inrange_t = 0.0
        self._smart_chase_t = 0.0
        self._smart_keep_logged = False
        # ★ 退出战斗时把防卡死基准清掉，让计时从"打完这一刻"重新开始。
        #   否则打怪期间人没走动，一恢复巡航就会被判成"3 秒没动"而触发防卡死乱跳。
        self._stuck_last_x = None
        self._stuck_last_y = None
        self._stuck_last_move_t = time.monotonic()
        if self.sub_st == self.NAV_STUCK:
            self.sub_st = self.NAV_HORIZ
            self._stuck_phase = "none"
        # 退出后清除朝向和等待状态，下次接战重新确认。
        self._smart_reset_turn(reason=turn_reason)
        self._smart_prev_inrange = False
        self._smart_reset_lock()
        # reason 只用于极少数"值得让用户知道"的退出原因（比如"在红框里打了太久还不死"，
        # 那条本身已经有 🚫 日志了）。"怪清空了/目标消失"属于正常运作 -> 不打印。
        if reason and bool(getattr(self, "SMART_EXIT_LOG", False)):
            next_action = "继续巡航" if self.wps else "等待新目标"
            self.log(f"✅ 智能打怪：{reason}，{next_action}")

    @staticmethod
    def _is_pred(m):
        """轨迹跟踪器补出来的框（被特效/伤害数字短暂挡住时）标着 'pred'。"""
        return len(m) > 5 and str(m[5]) == "pred"

    def _is_fake_spot(self, m):
        """这个位置是不是刚被判过"打不死的假目标"？是的话这次先别打。"""
        if not getattr(self, "SMART_FAKE_ON", True):
            return False
        if not getattr(self, "_smart_fake", None):
            return False
        now = time.monotonic()
        self._smart_fake = [(x, y, t) for x, y, t in self._smart_fake
                            if now - t < self.SMART_FAKE_TTL]
        try:
            cx = int(m[1]) + int(m[3]) * 0.5
            cy = int(m[2]) + int(m[4]) * 0.5
        except Exception:
            return False
        r = self.SMART_FAKE_RADIUS
        for fx, fy, _t in self._smart_fake:
            if abs(cx - fx) <= r and abs(cy - fy) <= r:
                return True
        return False

    def _same_layer_mobs(self, pbox):
        """检测区里所有和玩家同层的怪（按离玩家远近排序，近的在前）。
        已被判定为"假目标"的位置会被跳过。"""
        out = []
        pcx = pbox[0] + pbox[2] * 0.5
        for m in self._vision_monsters():
            try:
                x, w = int(m[1]), int(m[3])
            except Exception:
                continue
            if not self._same_layer(pbox, m):
                continue
            if self._is_fake_spot(m):
                continue
            out.append((abs((x + w * 0.5) - pcx), m))
        out.sort(key=lambda t: t[0])
        return [m for _, m in out]

    def _box_y_ok(self, mob, pbox):
        """设置了自定义 Y 时，以角色中心为准检查目标高度。"""
        if not getattr(self, "attack_box_y_custom", False):
            return True
        try:
            _, top, _, bottom = attack_box_bounds(pbox, self.attack_range_px, self.attack_box_h)
            mcy = float(mob[2]) + float(mob[4]) * 0.5
            return top <= mcy <= bottom
        except Exception:
            return True

    def _monster_in_box(self):
        """红框（攻击范围）内现在有没有同层的活怪？

        用在哪：
          · 爬绳点：人已经站到爬绳点了，但红框里有怪 -> 先打完再爬绳
          · 掉血回头：红框里有怪就说明掉血是正常的，不用回头找
        只认本帧真检出的怪，轨迹补出来的框（pred）不算，免得打空。
        """
        try:
            player = self._vision_player()
            if player is None or getattr(player, "bbox", None) is None:
                return False
            pbox = player.bbox
            if self.attack_pattern == "group":
                return bool(self._group_mobs_in_box(pbox))
            pcx = pbox[0] + pbox[2] * 0.5
            rng = int(self.attack_range_px)
            for m in self._same_layer_mobs(pbox):
                if self._is_pred(m):
                    continue
                try:
                    if abs((int(m[1]) + int(m[3]) * 0.5) - pcx) <= rng and self._box_y_ok(m, pbox):
                        return True
                except Exception:
                    continue
        except Exception:
            pass
        return False

    @staticmethod
    def _group_observation_required(vision):
        return vision.get("group_observation_required", "group_observation" in vision)

    def _current_group_observation(self, vision, wall_now):
        if not self._group_observation_required(vision):
            return None
        packet = vision.get("group_observation")
        captured = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        if packet is None or packet["capture_ts"] != captured or not 0 <= wall_now - captured <= .25:
            return None
        timing = vision.get("timing") or {}
        for key in ("capture_epoch", "capture_sequence"):
            if timing.get(key) is not None and timing[key] != packet.get(key):
                return None
        return packet

    def _group_live_target(self, mob, dying):
        return (not self._is_pred(mob) and not self._is_fake_spot(mob)
                and not any(self._group_box_matches(mob[1:5], dead[1:5]) for dead in dying))

    def _group_mobs_in_box(self, pbox):
        """None 表示没有新鲜观测，空列表表示识别成功但没有合格活怪。"""
        vision = self._vision or {}
        wall_now = time.time()
        dying = ()
        if self._group_observation_required(vision):
            packet = self._current_group_observation(vision, wall_now)
            if packet is None or packet.get("owner_state") != "confirmed":
                return None
            rows = packet.get("live_mobs", ())
            dying = packet.get("dying_mobs", ())
        else:
            captured = vision.get("capture_ts", vision.get("frame_ts", 0.0))
            if not 0 <= wall_now - captured <= .25:
                return None
            rows = self._vision_monsters()
        left, top, right, bottom = attack_box_bounds(pbox, self.attack_range_px, self.attack_box_h)
        inside = []
        for mob in rows:
            try:
                mob_x = float(mob[1]) + float(mob[3]) * .5
                mob_y = float(mob[2]) + float(mob[4]) * .5
            except (IndexError, TypeError, ValueError):
                continue
            if left <= mob_x <= right and top <= mob_y <= bottom and self._group_live_target(mob, dying):
                inside.append(mob)
        return inside

    def _smart_reset_lock(self):
        self._smart_lock = None
        self._directional_contact = None
        self._normal_turn_recheck = None
        self._directional_edge_until = 0.0
        self._group_review_started_at = None
        self._smart_role_wait_deadline = None
        self._reset_group_attack_debounce()
        self._last_group_attack_turn = None
        self._smart_symmetric_turn_until = 0.0
        self._symmetric_evidence = self._SymmetricEvidence()
        self._smart_burst_until = 0.0   # ★ 换目标/清锁：不再占住这一轮
        if self.attack_pattern == "jump" and not self.stand_mode:
            self.kc.clear_jump_attack()
        self._smart_attack_acc = 0.0
        self._smart_seen_t = 0.0
        self._smart_inrange_t = 0.0
        self._smart_chase_t = 0.0
        self._smart_keep_logged = False

    def _smart_real_face(self, player):
        side, _ = self.kc.last_direction_press()
        if side in ("left", "right"):
            return side
        if (player.face in ("left", "right") and player.face_score >= self.FACE_MIN_SCORE
                and player.face_margin >= self.FACE_MIN_MARGIN):
            return player.face
        return None

    @staticmethod
    def _strong_turn_pose(player):
        if (player.face in ("left", "right") and player.face_score >= .45 and player.face_margin >= .12):
            return player.face
        return None

    def _turn_pose_detail(self, player):
        return (f" pose={player.face or '-'} strong_pose={int(self._strong_turn_pose(player) is not None)}"
                f" face_score={player.face_score:.3f} face_margin={player.face_margin:.3f}"
                f" pose_status={getattr(player, 'pose_status', '') or '-'}")

    @dataclass
    class _TurnTrace:
        request_id: int
        side: str
        pattern: str
        submitted_at: float
        ack_at: float | None = None
        frame_logged: bool = False
        release_logged: bool = False
        recheck: bool = False
        pose_recheck_frame_at: float | None = None
        pose_recheck_sequence: int | None = None
        early_opposite_logged: bool = False

    def _log_turn_lifecycle(self, trace, event, stamp, detail=""):
        try:
            self.log(f"[打怪诊断] 转身请求 request_id={trace.request_id} event={event} "
                     f"side={trace.side} pattern={trace.pattern} monotonic_s={stamp:.6f}{detail}")
        except Exception:
            pass

    def _trace_turn_ack(self, now):
        trace = self._smart_turn_trace
        if trace is None or trace.ack_at is not None:
            return
        ack = self.kc.last_turn_ack()
        if ack is None:
            return
        request_id, sent_side, sent_at = ack
        if (request_id, sent_side) == (trace.request_id, trace.side) and trace.submitted_at <= sent_at <= now:
            trace.ack_at = sent_at
            self._log_turn_lifecycle(trace, "ack", sent_at, f" ack_side={sent_side}")

    def _trace_turn_frame(self, sent_at, now, frame_ts, frame_age, player, post_ack, rejection):
        trace = self._smart_turn_trace
        if trace is None or trace.frame_logged or trace.ack_at != sent_at or not post_ack:
            return
        trace.frame_logged = True
        timing = (self._vision or {}).get("timing") or {}
        self._log_turn_lifecycle(
            trace, "first_post_ack_frame", now,
            f" capture_ts={frame_ts:.6f} frame={timing.get('capture_sequence', '-')}"
            f" age_ms={round(frame_age * 1000)} capture_after_ack_ms={round((now - sent_at - frame_age) * 1000)}"
            f"{self._turn_pose_detail(player)} rejection={rejection or '-'}",
        )

    def _trace_turn_release(self, now, reason, completed=None):
        trace = self._smart_turn_trace
        if trace is None or trace.release_logged:
            return
        self._trace_turn_ack(now)
        trace.release_logged = True
        held_to_completion = "-" if completed is None else str(int(completed))
        self._log_turn_lifecycle(
            trace, "release_requested", now, f" reason={reason} hold_completed={held_to_completion}"
        )

    def _finish_turn_trace(self, reason, *, verified=False, detail=""):
        trace = self._smart_turn_trace
        if trace is None:
            return
        self._smart_turn_trace = None
        self._log_turn_lifecycle(
            trace, "verified" if verified else "cancelled", time.monotonic(), f" reason={reason}{detail}"
        )

    def _discard_smart_released_turn(self, reason):
        if self._smart_released_turn is not None:
            self._finish_turn_trace(reason)
        self._smart_released_turn = None

    def _smart_reset_turn(self, side=None, *, reason="turn_reset"):
        if self._smart_turn_request is not None:
            self.kc.release(self._smart_turn_side)
            if self._smart_turn_trace is not None:
                self._trace_turn_release(time.monotonic(), reason)
        trace = self._smart_turn_trace
        if trace is not None:
            detail = ""
            # release() invalidates queued presses before checking their dispatch acknowledgment.
            if reason == "target_direction_changed" and trace.pattern == "normal" and trace.ack_at is None:
                self._smart_turn_next_press_at.pop(trace.side, None)
                detail = " retry_guard_cleared=1"
            self._finish_turn_trace(reason, detail=detail)
        self._smart_turn_request = None
        self._smart_turn_origin = None
        self._smart_released_turn = None
        self._smart_turn_side = side
        self._smart_turn_tries = 0
        self._smart_attack_face = None

    def _pause_smart_turn(self, now, *, reason):
        request = self._smart_turn_request
        if request is not None:
            side = self._smart_turn_side
            requested_at, hold_for = request
            sent_side, sent_at = self.kc.last_direction_press()
            held = MOVEMENT_KEYS.intersection(self.kc.get_pressed())
            self._smart_turn_request = None
            if sent_side == side and requested_at <= sent_at <= now and held == {side}:
                self._smart_released_turn = (sent_at, now, now - sent_at >= hold_for)
            else:
                self._smart_released_turn = None
        self.kc.release("left")
        self.kc.release("right")
        if request is not None and self._smart_turn_trace is not None:
            released = self._smart_released_turn
            self._trace_turn_release(time.monotonic(), reason, released[2] if released else None)
            if released is None:
                self._finish_turn_trace(reason)

    def _released_smart_turn_rejection(self, released, now, direction_press, held):
        acknowledged, released_at, completed = released
        normal = self.attack_pattern == "normal"
        max_age = .60 if normal and completed else .35
        if not 0 <= now - released_at <= max_age:
            return "released_expired"
        if direction_press != (self._smart_turn_side, acknowledged):
            return "direction_ack_changed"
        if normal and not MOVEMENT_KEYS.isdisjoint(held):
            return "movement_active"
        return None

    @dataclass(frozen=True)
    class _TurnPosition:
        map_id: str | None
        role_identity: str | None
        capture_epoch: int | None
        feet: tuple[float, float]
        world: tuple[float, float] | None

    @dataclass(frozen=True)
    class _VerifiedTurn:
        side: str
        ack_at: float
        verified_at: float
        frame_at: float
        map_id: str | None
        feet: tuple[float, float]
        world: tuple[float, float] | None
        proof: str = "unknown"
        role_identity: str | None = None
        capture_epoch: int | None = None

    @staticmethod
    def _turn_world_position(vision, now):
        sample = vision.get("minimap_world_sample")
        if sample is not None and 0 <= now - sample[0] <= .25:
            return sample[1], sample[2]
        return None

    @staticmethod
    def _turn_screen_feet(player):
        x, y, width, height = player.bbox
        return x + width * .5, y + height

    def _turn_position(self, player, now):
        vision = self._vision or {}
        return self._TurnPosition(
            vision.get("map_id"), getattr(player, "role_identity", None),
            (vision.get("timing") or {}).get("capture_epoch"),
            self._turn_screen_feet(player), self._turn_world_position(vision, now))

    def _same_released_turn_position(self, player, now):
        origin = self._smart_turn_origin
        if origin is None:
            return False
        current = self._turn_position(player, now)
        if (current.map_id, current.role_identity, current.capture_epoch) != (
                origin.map_id, origin.role_identity, origin.capture_epoch):
            return False
        if origin.world is not None and current.world is not None:
            before, after = origin.world, current.world
        else:
            before, after = origin.feet, current.feet
        # 水平方向留出短按转身本身带来的一小步，换层和明显位移仍要求重新转身。
        return abs(after[0] - before[0]) <= 32 and abs(after[1] - before[1]) <= 10

    def _confirm_smart_turn(self, side, sent_at, now, frame_ts, player):
        self._smart_turn_tries = 0
        self._smart_attack_face = side
        self._smart_turn_origin = None
        proof = "pose" if self._strong_turn_pose(player) == side else "ack_hold"
        if self.attack_pattern == "normal":
            position = self._turn_position(player, now)
            self._smart_verified_turn = self._VerifiedTurn(
                side, sent_at, now, frame_ts, position.map_id, position.feet, position.world,
                proof, position.role_identity, position.capture_epoch)
        scope = self._vision or {}
        self._combat_review_turn_proof = (side, sent_at, frame_ts, proof, scope.get("map_id"),
                                          (scope.get("timing") or {}).get("capture_epoch"))
        trace = self._smart_turn_trace
        if trace is not None:
            self._finish_turn_trace(
                "facing_confirmed", verified=True,
                detail=(f" capture_ts={frame_ts:.6f} matched_ack={int(trace.ack_at == sent_at)}"
                        f" turn_proof={proof} recheck={int(trace.recheck)}{self._turn_pose_detail(player)}"),
            )
        return True

    def _recent_directional_turn_ready(self, turn, now, frame_ts, frame_age, player, held, pose_confirms):
        if (MOVEMENT_KEYS.intersection(held) or not 0 <= now - turn.verified_at <= .85
                or not 0 <= now - turn.ack_at <= 1.10 or not 0 <= frame_age <= .25
                or frame_ts <= turn.frame_at):
            return False
        world = self._turn_world_position(self._vision or {}, now)
        if turn.world is not None and world is not None:
            return abs(world[0] - turn.world[0]) <= 14 and abs(world[1] - turn.world[1]) <= 8
        feet = self._turn_screen_feet(player)
        return pose_confirms and abs(feet[0] - turn.feet[0]) <= 12 and abs(feet[1] - turn.feet[1]) <= 8

    def _log_directional_wait(self, blocker, now, player, live_count=None, *, detail=""):
        if blocker != "turn_target_retained":
            self._combat_review_wait_hint = blocker, live_count
        if self.attack_pattern != "normal":
            return
        if now < self._directional_wait_log_at.get(blocker, float("-inf")):
            return
        self._directional_wait_log_at[blocker] = now + .75
        self._log_combat_sample("单体出手等待", player, live_count, detail=f" blocker={blocker}{detail}")

    def _normal_turn_attack_locked(self, now, player, live_count):
        remaining = self._normal_turn_attack_until - now
        if self.attack_pattern != "normal" or remaining <= 0.0:
            return False
        self._log_directional_wait("turn_attack_gate", now, player, live_count,
                                   detail=f" remaining_ms={round(remaining * 1000)}")
        return True

    def _post_release_turn_pose(self, trace, released_at, now, frame_ts, frame_age, player, pose):
        first_attempt = self._smart_turn_tries == 1
        if now - released_at >= (.28 if first_attempt else .22):
            return "post_release_pose_unavailable"
        timing = (self._vision or {}).get("timing") or {}
        sequence = timing.get("capture_sequence")
        captured = timing.get("captured_mono")
        if captured is None:
            captured = now - frame_age
        independent = (frame_ts > trace.pose_recheck_frame_at
                       and (trace.pose_recheck_sequence is None
                            or sequence is not None and sequence > trace.pose_recheck_sequence))
        if (independent and 0 <= frame_age <= .25
                and released_at + .02 <= captured <= now and pose is not None):
            matches = pose == trace.side
            # Rendered orientation can still be changing after the first key-up.
            early_opposite = first_attempt and not matches and captured < released_at + .09
            if not early_opposite or not trace.early_opposite_logged:
                event = "post_release_pose_deferred" if early_opposite else "post_release_pose"
                self._log_turn_lifecycle(
                    trace, event, now,
                    f" capture_ts={frame_ts:.6f} frame={sequence if sequence is not None else '-'}"
                    f" capture_after_release_ms={round((captured - released_at) * 1000)}"
                    f"{self._turn_pose_detail(player)}",
                )
            if early_opposite:
                trace.pose_recheck_frame_at = frame_ts
                trace.pose_recheck_sequence = sequence
                trace.early_opposite_logged = True
                return None
            return "pose_matches" if matches else "pose_opposite"
        return None

    def _smart_turn_for_attack(self, side, now, player, live_count=None, *, recheck=False):
        if self._smart_turn_side != side:
            if self._normal_turn_attack_locked(now, player, live_count):
                return False
            self._smart_reset_turn(side, reason="target_direction_changed")
        vision = self._vision or {}
        frame_ts = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        frame_age = time.time() - frame_ts
        sent_side, sent_at = self.kc.last_direction_press()
        self._trace_turn_ack(now)
        opposite = "left" if side == "right" else "right"
        held = self.kc.get_pressed()
        normal = self.attack_pattern == "normal"
        max_frame_age = .25 if normal else .60
        pose = self._strong_turn_pose(player) if 0 <= frame_age <= max_frame_age else None
        pose_disagrees = pose == opposite
        pose_confirms = pose == side
        turn_elapsed = now - sent_at
        fresh_after_press = 0 <= frame_age <= min(max_frame_age, turn_elapsed - .04)
        hold_min, hold_max = (
            (self.SMART_NORMAL_TURN_HOLD_MIN, self.SMART_NORMAL_TURN_HOLD_MAX) if normal
            else (self.SMART_TURN_HOLD_MIN, self.SMART_TURN_HOLD_MAX)
        )
        if normal and (self._combat_player_status(player) != "confirmed" or {"up", "down"}.intersection(held)):
            return False
        verified_turn = self._smart_verified_turn if normal else None
        if normal and pose_disagrees and fresh_after_press and self._smart_attack_face == side:
            self._smart_attack_face = None
        if verified_turn is not None and (
                (sent_side, sent_at) != (verified_turn.side, verified_turn.ack_at)
                or vision.get("map_id") != verified_turn.map_id
                or (pose_disagrees and verified_turn.side == side)):
            verified_turn = self._smart_verified_turn = None
        detail = (f" side={side} ack_side={sent_side or '-'}{self._turn_pose_detail(player)}"
                  f" tries={self._smart_turn_tries}")
        if self._smart_released_turn is not None:
            released = self._smart_released_turn
            _, released_at, completed = released
            ready_frame = fresh_after_press
            trace = self._smart_turn_trace
            post_release_recheck = normal and trace is not None and trace.pose_recheck_frame_at is not None
            if not post_release_recheck and pose_disagrees and (not normal or ready_frame):
                rejection = "pose_opposite"
            elif normal and ready_frame and not self._same_released_turn_position(player, now):
                rejection = "position_or_scope_changed"
            else:
                rejection = self._released_smart_turn_rejection(released, now, (sent_side, sent_at), held)
            if post_release_recheck and rejection is None:
                vote = self._post_release_turn_pose(
                    trace, released_at, now, frame_ts, frame_age, player, pose if ready_frame else None)
                if vote == "pose_matches":
                    self._smart_released_turn = None
                    return self._confirm_smart_turn(side, sent_at, now, frame_ts, player)
                if vote is None:
                    self._log_directional_wait("turn_post_release_pose", now, player, live_count, detail=detail)
                    return False
                rejection = vote
            self._trace_turn_frame(sent_at, now, frame_ts, frame_age, player, ready_frame, rejection)
            if rejection is not None:
                self._discard_smart_released_turn(rejection)
                if rejection == "pose_opposite" or post_release_recheck:
                    self._smart_attack_face = None
                if post_release_recheck and rejection != "pose_opposite":
                    return False
            elif ((completed or pose_confirms) and {"left", "right"}.isdisjoint(held)
                  and ready_frame):
                self._smart_released_turn = None
                return self._confirm_smart_turn(side, sent_at, now, frame_ts, player)
            elif normal and not ready_frame and (completed or (pose_confirms and now - released_at <= .12)):
                self._log_directional_wait("turn_frame_after_ack", now, player, live_count, detail=detail)
                return False
            elif (not completed and pose_confirms and {"left", "right"}.isdisjoint(held)
                  and 0 <= frame_age <= turn_elapsed < 0.04):
                self._log_directional_wait("turn_frame_after_ack", now, player, live_count, detail=detail)
                return False
        if self._smart_turn_request is not None:
            requested_at, hold_for = self._smart_turn_request
            acknowledged = sent_side == side and sent_at >= requested_at
            self._trace_turn_frame(sent_at, now, frame_ts, frame_age, player,
                                   acknowledged and fresh_after_press, "pose_opposite" if pose_disagrees else None)
            # A clear post-ACK pose can finish a normal attack turn after the minimum hold.
            early_confirmed = normal and pose_confirms and turn_elapsed >= hold_min
            hold_complete = turn_elapsed >= hold_for or early_confirmed
            if acknowledged and hold_complete and side in held and opposite not in held and fresh_after_press:
                self.kc.release(side)
                self._smart_turn_request = None
                released_at = time.monotonic()
                self._trace_turn_release(released_at, "hold_complete", True)
                if pose_disagrees:
                    self._smart_attack_face = None
                    trace = self._smart_turn_trace
                    if normal and trace is not None:
                        timing = vision.get("timing") or {}
                        trace.pose_recheck_frame_at = frame_ts
                        trace.pose_recheck_sequence = timing.get("capture_sequence")
                        self._smart_released_turn = (sent_at, released_at, True)
                        self._log_turn_lifecycle(
                            trace, "post_release_pose_wait", released_at,
                            f" capture_ts={frame_ts:.6f}{self._turn_pose_detail(player)}",
                        )
                        self._log_directional_wait("turn_post_release_pose", now, player, live_count, detail=detail)
                    else:
                        self._finish_turn_trace("pose_opposite", detail=self._turn_pose_detail(player))
                        self._log_directional_wait("turn_pose_opposite", now, player, live_count, detail=detail)
                    return False
                return self._confirm_smart_turn(side, sent_at, now, frame_ts, player)
            if now - requested_at < self.SMART_TURN_TIMEOUT:
                if not acknowledged:
                    blocker = "turn_waiting_ack"
                elif not fresh_after_press:
                    blocker = "turn_frame_after_ack"
                else:
                    blocker = "turn_holding" if not hold_complete else "turn_key_state"
                self._log_directional_wait(blocker, now, player, live_count, detail=detail)
                return False
            self._log_directional_wait("turn_timeout", now, player, live_count, detail=detail)
            self.kc.release(side)
            self._smart_turn_request = None
            self._trace_turn_release(time.monotonic(), "turn_timeout")
            self._finish_turn_trace("turn_timeout")
        if (not recheck and self._smart_attack_face == side and sent_side == side
                and opposite not in held and not pose_disagrees):
            if not 0 <= frame_age <= max_frame_age or (normal and verified_turn is not None and not fresh_after_press):
                self._log_directional_wait("turn_stale_frame", now, player, live_count, detail=detail)
                return False
            if normal and verified_turn is not None and verified_turn.proof == "ack_hold" and pose_confirms:
                return self._confirm_smart_turn(side, sent_at, now, frame_ts, player)
            if not normal or verified_turn is not None:
                return True
        if (not recheck and verified_turn is not None and verified_turn.side == side
                and not pose_disagrees and fresh_after_press
                and self._recent_directional_turn_ready(verified_turn, now, frame_ts, frame_age, player,
                                                        held, pose_confirms)):
            self._smart_attack_face = side
            return True
        if (sent_side == side and side in held and opposite not in held and not pose_disagrees
                and turn_elapsed >= hold_min and fresh_after_press):
            return self._confirm_smart_turn(side, sent_at, now, frame_ts, player)
        if self._normal_turn_attack_locked(now, player, live_count):
            return False
        if now < self._smart_turn_retry_at.get(side, 0.0):
            self._log_directional_wait("turn_retry_cooldown", now, player, live_count, detail=detail)
            return None
        if self._smart_turn_tries >= self.SMART_TURN_MAX_TRIES:
            self._smart_turn_retry_at[side] = now + 1.0
            self.log("转身未确认，暂缓出手")
            self._log_directional_wait("turn_retry_exhausted", now, player, live_count, detail=detail)
            return None
        if not 0 <= frame_age <= .60:
            self._log_directional_wait("turn_stale_frame", now, player, live_count, detail=detail)
            return False
        self.kc.release(opposite)
        self.kc.release(side)
        retry_in = self._smart_turn_next_press_at.get(side, 0.0) - time.monotonic()
        if retry_in > 0:
            self._log_directional_wait("turn_repeat_guard", now, player, live_count,
                                       detail=f"{detail} remaining_ms={round(retry_in * 1000)}")
            return False
        self._discard_smart_released_turn("replaced_by_new_request")
        if recheck:
            # If this additional press gets no ACK, the previous same-direction
            # proof may still be used and the recheck is already consumed.
            self._normal_turn_recheck.used = True
            self._log_combat_sample("单体朝向复核", player, live_count,
                                    detail=f" side={side} proof=ack_hold taps={self._normal_turn_recheck.taps}")
        else:
            self._smart_verified_turn = None
        self._smart_turn_origin = self._turn_position(player, now) if normal and frame_age <= .25 else None
        self._smart_turn_trace_seq += 1
        request_id = self._smart_turn_trace_seq
        submitted_at = time.monotonic()
        self.kc.hold(side, turn_request_id=request_id)
        key_registered = side in self.kc.get_pressed()
        if key_registered:
            self._smart_turn_next_press_at[side] = time.monotonic() + .30
        hold_for = random.uniform(hold_min, hold_max)
        self._smart_turn_request = (now, hold_for)
        self._smart_turn_tries += 1
        trace = self._smart_turn_trace = self._TurnTrace(
            request_id, side, self.attack_pattern, submitted_at, recheck=recheck)
        self._log_turn_lifecycle(
            trace, "submitted", submitted_at,
            f" hold_ms={round(hold_for * 1000)} key_registered={int(key_registered)}"
            f" try={self._smart_turn_tries} recheck={int(recheck)}",
        )
        self._log_directional_wait("turn_queued", now, player, live_count,
                                   detail=f"{detail} requested_hold_ms={round(hold_for * 1000)}")
        return False

    def _group_can_attack_in_place(self, side, facing, direction_dx):
        return (abs(direction_dx) < 18
                or (facing == side and self._smart_turn_request is None and self._smart_released_turn is None))

    def _group_fallback_turn(self, side, now, player, direction_dx, *, in_place_only=False):
        vision = self._vision or {}
        captured = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        wall_now = time.time()
        symmetric = bool(self.group_attack_key) and not getattr(self, "group_attack_requires_facing", True)
        if (symmetric and now < self._smart_tap_t) or not 0 <= wall_now - captured <= .25:
            return None
        if self._group_can_attack_in_place(side, self._smart_real_face(player), direction_dx):
            if abs(direction_dx) < 18:
                self._pause_smart_turn(now, reason="group_fallback_in_place")
                self._discard_smart_released_turn("group_fallback_in_place")
            else:
                self._smart_attack_face = side
            return True
        if in_place_only:
            return None

        state = self._symmetric_evidence
        pending = self._smart_turn_request is not None or self._smart_released_turn is not None
        if pending and side != self._smart_turn_side:
            sent_side, sent_at = self.kc.last_direction_press()
            if sent_side == self._smart_turn_side and 0 <= now - sent_at <= .50:
                self._last_group_attack_turn = sent_side, sent_at
            self._pause_smart_turn(now, reason="target_direction_changed")
            self._discard_smart_released_turn("target_direction_changed")
            return None
        if symmetric and (now < state.fallback_turn_blocked_until or not self._group_owner_is_stable(wall_now)):
            self._pause_smart_turn(now, reason="group_fallback_blocked")
            self._discard_smart_released_turn("group_fallback_blocked")
            return None

        turn = getattr(self, "_last_group_attack_turn", None)
        cooling_down = turn is not None and side != turn[0] and now - turn[1] < .50
        if not pending and (now < self._smart_symmetric_turn_until or cooling_down):
            return None

        previous_request = self._smart_turn_request
        ready = self._smart_turn_for_attack(side, now, player)
        if (symmetric and self._smart_turn_request is not None
                and self._smart_turn_request is not previous_request and side in self.kc.get_pressed()):
            state.fallback_turn_submitted = True
        if ready and (turn is None or side != turn[0]):
            self._last_group_attack_turn = side, now
        return ready

    def notify_hp_drop(self):
        if (self.sub_st == self.NAV_CLIMBING or not self.smart_monster
                or self.stand_mode or self.blind_attack):
            return
        now = time.monotonic()
        if self.attack_pattern == "normal" and self._smart_active:
            self._directional_edge_until = now + .75
        if self.hp_attack_on:
            self._hp_attack_until = now + self.HP_ATTACK_WINDOW

    def _smart_release_for_climb(self):
        """爬绳期间把智能打怪让出来。

        ★ 关键：这里**只清智能打怪自己的状态，绝不调 kc.release_all()**。
          爬绳全程按着上键（_state_climbing 每帧 hold("up")），一旦 release_all()
          就等于松手，人立刻从绳子掉下来。
          （存在这样的窗口：怪刚死、_smart_active 还没复位的那 1~3 帧里导航就进了爬绳，
            此时若走 _smart_exit() 就会误松上键 —— 所以这里单独写一份。）
        """
        self._smart_active = False
        self._smart_target_x = None
        self._smart_missed = 0
        self._smart_turn_tries = 0
        # ★ 2026-10-05：爬绳期间不许按攻击键，所以把"欠的攻击轮次"取消掉；
        #   本来该打的那几下没打完，留一条日志方便排查"怎么少打了"。
        try:
            if time.monotonic() < float(getattr(self, "_smart_burst_until", 0.0) or 0.0):
                self.log("⚠️ 一轮攻击被爬绳让路打断（剩下那几下已取消）")
            self.kc.clear_burst()
        except Exception:
            pass
        self._smart_burst_until = 0.0
        self._smart_reset_lock()
        self._smart_reset_turn(reason="climb_started")
        self._smart_verified_turn = None
        self._hp_attack_until = 0.0

    def _chase_dir_ok(self, mcx, pcx):
        """★ 用户要求：和巡航点方向相反的怪不追（绝不为了打怪往回走）。

        只是"不追"，怪在红框里照样打（攻击那条路完全不看这个）。
        没有巡航点、或者算不出方向时返回 True —— 保持老行为，不乱拦。
        """
        try:
            if self.tgt is None or pcx is None or mcx is None:
                return True
            _tdx = float(self.tgt[0]) - float(pcx)      # 巡航点在人的哪一边
            _mdx = float(mcx) - float(pcx)              # 怪在人的哪一边
            if _tdx == 0.0 or _mdx == 0.0:
                return True
            return (_tdx > 0) == (_mdx > 0)
        except Exception:
            return True

    def _smart_near_roi_edge(self, mcx, mw, pcx=None):
        """怪是不是快贴到【红框两边那两条竖线】了（再往外就打不着了）。

        ★ 按用户要求改成只看红框的**竖线**：
            · 红框是以角色为中心、左右各 attack_range_px 的那个框，
              两条竖线就在 pcx ± attack_range_px。
            · 怪的身体碰到任一条竖线（或已经压过去）才追 ——
              也就是"马上要出红框"的那一刻才挪一步，别没事就跟着怪跑。
            · **只比 X 坐标，不碰 Y**：上下层的怪由 _same_layer_mobs 先过滤掉，
              这里再用竖线判定，就绝不会为了上下层的怪往左往右乱走。

        拿不到角色位置时退化成"不追" —— 宁可站着打，也不要莫名其妙把人带走。
        """
        try:
            half = float(self.attack_range_px)
            # 角色中心：优先用传进来的，没有就用视觉里的玩家框
            if pcx is None:
                pl = self._vision_player()
                b = getattr(pl, "bbox", None) if pl is not None else None
                if not b:
                    return False
                pcx = float(b[0]) + float(b[2]) * 0.5
            pcx = float(pcx)
            m0 = float(mcx) - float(mw) * 0.5          # 怪框左边缘
            m1 = float(mcx) + float(mw) * 0.5          # 怪框右边缘
            left_line = pcx - half
            right_line = pcx + half
            m = float(getattr(self, "SMART_EDGE_MARGIN", 0) or 0)
            return (m0 <= left_line + m) or (m1 >= right_line - m)
        except Exception:
            return False

    def _vision_roi(self):
        """预览/识别区（全帧坐标 x1,y1,x2,y2），拿不到返回 None。"""
        v = self._vision
        if not isinstance(v, dict):
            return None
        r = v.get("roi")
        try:
            if r is None or len(r) != 4:
                return None
            return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        except Exception:
            return None

    def _smart_hold_range(self):
        """攻击后确认期的随机区间（下限, 上限）。

        ★ 2026-10-05 用户要求：0.5~0.8 秒 -> 0.3~0.5 秒。
        """
        try:
            lo = float(getattr(self, "SMART_HOLD_MIN", 0.3) or 0.3)
            hi = float(getattr(self, "SMART_HOLD_MAX", 0.5) or 0.5)
        except Exception:
            lo, hi = 0.3, 0.5
        if hi < lo:
            lo, hi = hi, lo
        return lo, hi

    def _smart_burst_count(self):
        """识别到怪物攻击几次（1~5，界面"攻击频率"里设）。"""
        # ★ 注意别用 "值 or 默认值" 这种写法：0 会被 or 判成假值、直接变成默认值。
        try:
            _v = getattr(self, "SMART_ATTACK_TIMES", None)
            if _v is None:
                _v = 2
            return max(1, min(5, int(_v)))
        except Exception:
            return 2

    def _smart_burst_start(self, extra_attacks=0, *, group_key="", single_tap=False):
        """识别到怪物 -> 开一轮攻击：第 1 下立刻打，其余几下**提交**给写线程定时打。

        ★★ 2026-10-05（用户要求 + 实测反馈"设置 2 次并不会每次都打 2 次，
          有时候只打一次就掉头走了"）：只靠 tick 一下一下打是不够的 ——
          中途任何一条路径（怪没了 / 交回巡航 / 玩家被特效盖住短暂丢失 / 爬绳让路）
          都可能让 tick 再也走不到打怪那一段，欠的那几下就没了。
          所以现在两条腿一起：
            ① 剩下的几下用 `kc.commit_taps()` 提交（独立队列，`release_all` 清不掉）；
            ② `_smart_burst_until` 占住这一轮的时间，期间 tick 直接 return，
               既不去确认"怪还在不在"，也不让巡航转身走掉（掉头走的直接原因）。
        """
        attack_key = group_key or self._cur_attack_key
        extra_key = self.hp_attack_key if not single_tap and extra_attacks else ""
        count = 1 if single_tap else self._smart_burst_count()
        if not single_tap and not extra_key:
            count += extra_attacks
        try:
            gap_low = float(self.ATK_BURST_GAP_MIN)
            gap_high = max(gap_low, float(self.ATK_BURST_GAP_MAX))
        except (AttributeError, TypeError, ValueError):
            gap_low, gap_high = .24, .32
        hold = .20  # Human.tap_hold() 的上限
        extra_delays = []
        if extra_key:
            delay = random.uniform(gap_low, gap_high)
            for index in range(extra_attacks):
                if index:
                    delay += hold + random.uniform(gap_low, gap_high)
                extra_delays.append(delay)
        followup = (extra_key, tuple(extra_delays)) if extra_key else None
        tap_started_at = tap_release_at = None
        jump_time = self._jump_attack_steps(attack_key, count, gap_low=gap_low, gap_high=gap_high,
                                            followup=followup)
        if jump_time is not None:
            on_board = self.kc.board_jump_selected()
            if on_board and jump_time == 0 and extra_key:
                extra_key = ""
                count = 0
            release_delay = jump_time + (0.0 if on_board else hold)
            if extra_key:
                if on_board:
                    release_delay += .06
                else:
                    self.kc.commit_taps(extra_key, (release_delay + delay for delay in extra_delays))
                release_delay += extra_delays[-1] + hold
        else:
            delay = 0.0
            attack_delays = []
            for _ in range(1, count):
                delay += hold + random.uniform(gap_low, gap_high)
                attack_delays.append(delay)
            try:
                tap_started_at = time.monotonic()
                tap_release_at = self.kc.tap(attack_key)
            except Exception:
                pass
            if attack_delays:
                self.kc.commit_taps(attack_key, attack_delays)
            release_delay = delay + hold
            if extra_key:
                self.kc.commit_taps(extra_key, (release_delay + delay for delay in extra_delays))
                release_delay += extra_delays[-1] + hold
        now = time.monotonic()
        normal_interval = self.normal_attack_interval
        if (tap_release_at is not None and self.attack_pattern == "normal" and count == 1
                and not (group_key or extra_attacks) and (not single_tap or normal_interval is not None)):
            self._smart_burst_tap_end = max(now, tap_release_at)
            if normal_interval is None:
                self._smart_burst_until = self._smart_burst_tap_end + random.uniform(gap_low, gap_high) * .30
            else:
                # 设置的是两次提交之间的时间，已包含本次按键时长。
                target_at = tap_started_at + random.uniform(*normal_interval)
                self._smart_burst_until = max(self._smart_burst_tap_end, target_at)
                self._normal_next_single_attack_at = self._smart_burst_until
        else:
            self._smart_burst_tap_end = now + release_delay
            self._smart_burst_until = self._smart_burst_tap_end + random.uniform(gap_low, gap_high)
        if self.attack_pattern == "normal" and tap_release_at is not None:
            # Keep the actual tap hold even if target changes free the regular
            # burst slot. Only the short beginning of a user interval is a turn guard.
            turn_until = tap_release_at
            if count == 1 and not extra_attacks:
                turn_until = max(turn_until, min(self._smart_burst_until, tap_started_at + .35))
            self._normal_turn_attack_until = max(self._normal_turn_attack_until, turn_until)
        self._smart_tap_t = self._smart_burst_until
        self._smart_burst_first_tap_at = tap_started_at if tap_release_at is not None else None
        return count

    def _reset_group_attack_debounce(self):
        self._group_used_key_last_round = False
        self._group_count_frame = None
        self._group_pair_capture_ts = None
        self._group_single_count = 0

    @dataclass
    class _SymmetricEvidence:
        scope: object = None
        sequence: int | None = None
        stamp: float = 0.0
        owner_state: str = ""
        owner_at: float = 0.0
        live: tuple = ()
        targets: tuple = ()
        matched: tuple = ()
        last_live_at: float = 0.0
        empty: int = 0
        single_since: float = 0.0
        singles: int = 0
        armed: bool = False
        awaiting_fallback: bool = False
        bridge_used: bool = False
        lost_fallback_used: bool = False
        last_supported_s_at: float | None = None
        last_attack_was_bridge: bool = False
        fallback_turn_submitted: bool = False
        fallback_turn_blocked_until: float = 0.0
        empty_grace_used: bool = False
        consumed_at: float = 0.0

    @staticmethod
    def _group_box_matches(box, other):
        x, y, w, h = box
        ox, oy, ow, oh = other
        return (abs(x + w / 2 - ox - ow / 2) <= max(w, ow) / 2
                and abs(y + h / 2 - oy - oh / 2) <= max(h, oh) / 2)

    def _group_owner_is_stable(self, wall_now):
        return wall_now - getattr(self, "_group_last_owner_uncertain", float("-inf")) >= .40

    def _group_single_fallback_ready(self, wall_now, *, after_single_bridge=False):
        state = self._symmetric_evidence
        return (state.owner_state == "confirmed" and 0 <= wall_now - state.stamp <= .25
                and self._group_owner_is_stable(wall_now)
                and (after_single_bridge or (state.singles >= 3 and state.stamp - state.single_since >= .40)))

    def _stationary_symmetric_combat(self):
        return self._stationary_symmetric_combat_blocker() is None

    def _stationary_symmetric_combat_blocker(self):
        if not self.run:
            return "stopped"
        if not self._smart_active:
            return "combat_inactive"
        if not self.vision_enabled:
            return "vision_disabled"
        if self.stand_mode:
            return "stand_mode"
        if self.attack_pattern != "group" or not self.group_attack_key:
            return "symmetric_group_disabled"
        if self.group_attack_requires_facing:
            return "facing_required"
        if self.sub_st in (self.NAV_CLIMBING, self.NAV_VERT_ALIGN, self.NAV_JUMP_DOWN, self.NAV_JUMP_VERIFY):
            return "vertical_navigation"
        if self._smart_turn_request is not None:
            return "turn_pending"
        if self.kc.board_jump_active():
            return "board_jump_active"
        if MOVEMENT_KEYS.intersection(self.kc.get_pressed()):
            return "movement_input"
        return None

    def _stationary_directional_combat(self) -> float | None:
        """返回当前接战的位置宽限截止时刻，出手仍由同帧怪框证据决定。"""
        contact = self._directional_contact
        if contact is None or contact.stationary_until is None:
            return None
        vision = self._vision or {}
        if (not self.run or not self.vision_enabled or not self.smart_monster or not self._smart_active
                or self.attack_pattern != "normal" or self.stand_mode or self.blind_attack
                or self.st != self.CRUISE or self.sub_st not in (None, self.NAV_HORIZ) or self._jp_seq
                or self._smart_turn_request is not None or self._smart_released_turn is not None
                or self.kc.board_jump_active() or self.kc.movement_active()
                or contact.map_id != vision.get("map_id")
                or contact.capture_epoch != (vision.get("timing") or {}).get("capture_epoch")
                or self._smart_attack_face != contact.ack[0] or self.kc.last_direction_press() != contact.ack):
            contact.stationary_until = None
            return None
        now = time.monotonic()
        if now < contact.stationary_until and 0 < contact.ack[1] <= now - .12:
            return contact.stationary_until
        return None

    def _symmetric_group_min_targets(self, vision):
        overrides = (getattr(self, "cfg", None) or {}).get("group_min_targets_by_map", {})
        if isinstance(overrides, dict) and overrides.get(vision.get("map_id")) == 1:
            return 1
        return 2

    def _within_symmetric_empty_grace(self, stamp, wall_now):
        last_cast = self._last_symmetric_submission_at
        # 空检要发生在 S 之后，决策时也必须仍处于施法白光的短暂窗口内。
        return last_cast is not None and 0 <= wall_now - stamp <= time.monotonic() - last_cast <= .18

    def _world_group_continues(self, state, packet, wall_now, min_targets):
        reference = packet.get("continuity_ts")
        return (packet.get("owner_state") == "world" and state.armed and state.targets
                and packet.get("dying_supported", False) and not packet.get("dying_mobs")
                and packet.get("continuity_count", 0) >= max(2, min_targets)
                and reference is not None and reference < packet["capture_ts"]
                and 0 <= wall_now - reference <= .18)

    def _record_symmetric_keyframe(self, state, packet, wall_now, min_targets):
        seq, stamp = packet.get("capture_sequence"), packet["capture_ts"]
        if (packet["scope"] != state.scope or not 0 <= wall_now - stamp <= .25 or stamp <= state.stamp
                or seq is not None and state.sequence is not None and seq <= state.sequence):
            return
        owner_state = packet.get("owner_state")
        role_status = packet.get("player_status")
        if role_status is None:
            role_status = {"confirmed": "confirmed", "held": "estimated", "world": "estimated"}.get(
                owner_state, "lost")
        if owner_state == "confirmed":
            state.owner_at = stamp
            state.lost_fallback_used = False
        if role_status == "lost":
            self._group_last_owner_uncertain = max(getattr(self, "_group_last_owner_uncertain", float("-inf")), stamp)
        dying = packet.get("dying_mobs", ())
        live = tuple(mob for mob in packet.get("live_mobs", ()) if self._group_live_target(mob, dying))
        if owner_state == "confirmed" and not live:
            state.last_attack_was_bridge = False
        if ((owner_state in ("confirmed", "world", "lost_stationary") and not live)
                or (role_status == "lost" and dying)):
            state.last_supported_s_at = None
        # 死亡证据可立即撤销 S 续放，但 A 的单怪确认独立计时。
        if owner_state == "confirmed" and len(live) == 1:
            if not state.singles or stamp - state.stamp > .25:
                state.single_since, state.singles = stamp, 0
            state.singles += 1
        elif not (role_status == "estimated" and owner_state in ("held", "world")
                  and len(live) == 1 and stamp - state.stamp <= .25):
            state.singles = 0
        state.sequence, state.stamp, state.owner_state, state.live = seq, stamp, owner_state, live
        previous = tuple(row[1:5] for row in (*state.targets, *state.matched))
        if dying:
            state.armed, state.targets, state.matched = False, (), ()
        if owner_state in ("confirmed", "world") and len(live) >= min_targets:
            state.targets = state.matched = live
            state.last_live_at = stamp
            state.empty = 0
            if (self._smart_active and state.awaiting_fallback and state.last_attack_was_bridge
                    and state.bridge_used and seq is not None and stamp > state.consumed_at
                    and owner_state == role_status == "confirmed" and len(live) >= max(2, min_targets)
                    and packet.get("owner_bbox") is not None and packet.get("dying_supported", False)
                    and not dying):
                captured_mono = packet.get("captured_mono")
                bridge_at = self._last_symmetric_submission_at
                if (captured_mono is not None and bridge_at is not None and bridge_at < captured_mono
                        and 0 <= time.monotonic() - captured_mono <= .25):
                    owner = packet["owner_bbox"]
                    left, top, right, bottom = attack_box_bounds(owner, self.attack_range_px, self.attack_box_h)
                    confirmed = []
                    for mob in live:
                        _, x, y, width, height = mob[:5]
                        if (left <= x + width * .5 <= right and top <= y + height * .5 <= bottom
                                and self._same_layer(owner, mob)
                                and not any(self._group_box_matches(mob[1:5], old[1:5]) for old in confirmed)):
                            confirmed.append(mob)
                    if len(confirmed) >= max(2, min_targets):
                        # 恢复群攻续放，单怪过渡额度仍已消耗。
                        state.targets = state.matched = tuple(confirmed)
                        state.armed = True
        elif state.armed and role_status != "lost" and owner_state != "missing":
            state.matched = tuple(mob for mob in live if any(self._group_box_matches(mob[1:5], old) for old in previous))
            if state.matched:
                state.last_live_at, state.empty = stamp, 0
            else:
                state.empty += 1
                if ((live or state.empty >= 2 or state.empty_grace_used or not packet.get("dying_supported", False)
                         or not self._within_symmetric_empty_grace(stamp, wall_now))
                        and (live or not self._world_group_continues(state, packet, wall_now, min_targets))):
                    state.armed, state.targets = False, ()

    def _observe_symmetric_targets(self, player, vision, wall_now, min_targets, *, patrol_packet=None):
        if vision.get("provisional_role_frame"):
            return None
        history = vision.get("group_observations") or ()
        if patrol_packet is not None:
            packet, history = patrol_packet, ()
        elif self._group_observation_required(vision):
            packet = self._current_group_observation(vision, wall_now)
            if packet is None:
                return None
        else:
            status = self._combat_player_status(player)
            timing = vision.get("timing") or {}
            packet = {"scope": timing.get("capture_epoch"), "capture_sequence": timing.get("capture_sequence"),
                      "capture_ts": vision.get("capture_ts", vision.get("frame_ts", 0.0)),
                      "owner_state": {"confirmed": "confirmed", "estimated": "held", "lost": "missing"}[status],
                      "player_status": status,
                      "live_mobs": (self._group_mobs_in_box(player.bbox) or ()) if status == "confirmed"
                      else vision.get("group_hold_mobs", ())}

        scope, seq, stamp = packet["scope"], packet.get("capture_sequence"), packet["capture_ts"]
        state = self._symmetric_evidence
        if scope != state.scope:
            state = self._symmetric_evidence = self._SymmetricEvidence(
                scope=scope, awaiting_fallback=state.awaiting_fallback,
                bridge_used=state.bridge_used, empty_grace_used=state.empty_grace_used,
                fallback_turn_blocked_until=state.fallback_turn_blocked_until)
        if not 0 <= wall_now - stamp <= .25:
            return None
        if stamp < state.stamp or (seq is not None and state.sequence is not None and seq < state.sequence):
            return None
        for keyframe in history:
            self._record_symmetric_keyframe(state, keyframe, wall_now, min_targets)
        self._record_symmetric_keyframe(state, packet, wall_now, min_targets)
        if state.stamp == stamp and state.sequence == seq:
            return packet
        return None

    def _stationary_symmetric_repeat_ready(self, packet, wall_now):
        state = self._symmetric_evidence
        last_cast = state.last_supported_s_at
        owner_age = packet.get("owner_age_s")
        captured_mono = packet.get("captured_mono")
        frame_age = wall_now - packet["capture_ts"]
        return (packet.get("owner_bbox") is not None and packet.get("dying_supported", False)
                and not packet.get("dying_mobs") and not state.lost_fallback_used and last_cast is not None
                and captured_mono is not None and captured_mono > last_cast
                and 0 <= time.monotonic() - last_cast <= LOST_STATIONARY_S_MAX_AGE
                and 0 <= frame_age <= .25 and owner_age is not None
                and 0 < owner_age <= owner_age + frame_age <= LOST_STATIONARY_S_MAX_AGE
                and self._stationary_symmetric_combat()
                and self.kc.last_direction_press()[1] <= last_cast)

    def _lost_symmetric_ready(self, packet, wall_now):
        return (packet.get("owner_state") == "lost_stationary" and packet.get("player_status") == "lost"
                and self._stationary_symmetric_repeat_ready(packet, wall_now))

    def _certified_symmetric_ready(self, player, packet, wall_now):
        vision = self._vision or {}
        timing = vision.get("timing") or {}
        captured_mono = packet.get("captured_mono")
        now = time.monotonic()
        return (getattr(player, "certified_stationary_world", False)
                and packet.get("certified_stationary_world", False)
                and packet.get("owner_state") == getattr(player, "prediction_source", "") == "world"
                and packet.get("player_status") == self._combat_player_status(player) == "estimated"
                and not vision.get("provisional_role_frame")
                and packet.get("map_id") and packet["map_id"] == vision.get("map_id")
                and packet.get("capture_epoch") is not None and packet["capture_epoch"] == timing.get("capture_epoch")
                and packet.get("capture_sequence") is not None
                and packet["capture_sequence"] == timing.get("capture_sequence")
                and captured_mono is not None and captured_mono == timing.get("captured_mono")
                and 0 <= now - captured_mono <= .25 and packet.get("owner_age_s") is not None
                and 0 < packet["owner_age_s"] <= packet["owner_age_s"] + (now - captured_mono) <= self.CERTIFIED_ROLE_MAX_AGE
                and self._symmetric_evidence.armed
                and self._stationary_symmetric_repeat_ready(packet, wall_now))

    def _symmetric_continuation(self, player, packet, wall_now, min_targets):
        if packet is None:
            return None
        state = self._symmetric_evidence
        status = self._combat_player_status(player)
        fresh_vote = state.stamp != state.consumed_at
        if status != "confirmed" and state.lost_fallback_used:
            return None
        if status == "lost":
            if not fresh_vote or not self._lost_symmetric_ready(packet, wall_now):
                return None
            live = tuple(mob for mob in state.live if self._same_layer(packet["owner_bbox"], mob))
            if len(live) >= max(2, min_targets):
                return live, len(live), True, "lost_world"
            if (len(live) == 1 and not state.bridge_used and state.armed
                    and any(self._group_box_matches(live[0][1:5], target[1:5]) for target in state.targets)):
                return live, 1, True, "single_bridge"
            return None
        owner_age = packet.get("owner_age_s")
        if status == "estimated":
            if getattr(player, "certified_stationary_world", False) or packet.get("certified_stationary_world", False):
                if not fresh_vote or not self._certified_symmetric_ready(player, packet, wall_now):
                    return None
                owner = packet["owner_bbox"]
                left, top, right, bottom = attack_box_bounds(owner, self.attack_range_px, self.attack_box_h)
                live = tuple(mob for mob in state.live if self._same_layer(owner, mob)
                             and left <= mob[1] + mob[3] * .5 <= right
                             and top <= mob[2] + mob[4] * .5 <= bottom)
                if len(live) >= max(2, min_targets):
                    return live, len(live), True, "certified_world_estimate"
                return None
            if not self._stationary_symmetric_combat():
                return None
            if state.owner_state == "world":
                limit = getattr(player, "world_prediction_limit_s", STATIONARY_WORLD_ESTIMATE_MAX_AGE)
                if not (getattr(player, "prediction_source", "") == "world"
                        and getattr(player, "world_prediction_age_s", None) is not None
                        and getattr(player, "predicted_feet", None) is not None and owner_age is not None
                        and 0 <= owner_age + wall_now - state.stamp <= limit):
                    return None
                if len(state.live) >= min_targets:
                    return state.live, len(state.live), fresh_vote, "world_estimate"
        # 已确认的人物有活怪时，统一交给普通出手或受限的单怪过渡分支。
        if not state.armed or not state.targets or (status == "confirmed" and state.live):
            return None
        if status != "confirmed":
            owner_max_age = .38
            anchored = (getattr(player, "prediction_source", "") in ("world", "flow", "held")
                        and getattr(player, "predicted_feet", None) is not None)
            held_with_live = (packet.get("owner_state") == "held" and packet.get("owner_bbox") is not None
                              and owner_age is not None and 0 <= owner_age + wall_now - state.stamp <= owner_max_age
                              and state.matched)
            if not (state.owner_at and 0 <= wall_now - state.owner_at <= owner_max_age and (anchored or held_with_live)):
                return None
        if not 0 <= wall_now - state.last_live_at <= .30:
            state.armed = False
            return None
        if not state.matched:
            # A reference can retain an already tracked group, but cannot authorize a cast.
            if not state.live and self._world_group_continues(state, packet, wall_now, min_targets):
                return None
            if (state.empty == 1 and not state.empty_grace_used and not packet.get("dying_mobs")
                    and self._within_symmetric_empty_grace(state.stamp, wall_now)):
                return state.targets, 0, fresh_vote, "empty_flash"
            state.armed, state.targets = False, ()
            return None
        if len(state.matched) == 1 and min_targets > 1:
            if state.bridge_used:
                return None
            return state.matched, 1, fresh_vote, "single_bridge"
        return state.matched, len(state.matched), fresh_vote, ""

    def _observe_group_attack_count(self, count, vision, stamp, age):
        """短暂少一只怪时，在新鲜的多怪证据有效期内延续上一轮群攻键。"""
        pair_max_age, single_limit = 0.25, 2
        if not self.group_attack_key or not count or not 0 <= age <= pair_max_age:
            self._reset_group_attack_debounce()
            return False

        timing = vision.get("timing") or {}
        epoch = timing.get("capture_epoch")
        sequence = timing.get("capture_sequence")
        previous = self._group_count_frame
        if previous is not None and epoch != previous[0]:
            self._reset_group_attack_debounce()
            previous = None
        if previous is not None:
            _, previous_sequence, previous_stamp = previous
            has_sequence = sequence is not None and previous_sequence is not None
            if stamp < previous_stamp or (has_sequence and sequence < previous_sequence):
                self._reset_group_attack_debounce()
                return False
            new_frame = stamp > previous_stamp and (not has_sequence or sequence > previous_sequence)
        else:
            new_frame = True
        if new_frame:
            self._group_count_frame = epoch, sequence, stamp
            if count >= 2:
                self._group_pair_capture_ts = stamp
                self._group_single_count = 0
            elif self._group_pair_capture_ts is not None:
                self._group_single_count = min(single_limit + 1, self._group_single_count + 1)
        return (count == 1 and self._group_used_key_last_round
                and 0 < self._group_single_count <= single_limit
                and self._group_pair_capture_ts is not None
                and 0 <= stamp + age - self._group_pair_capture_ts <= pair_max_age)

    def _submit_smart_attack(self, now, target, player, group_key, live_count, *, symmetric=False, sticky=False,
                             evidence="", packet=None, lost_fallback=False, directional_followup=False):
        extra = 0
        certified_fallback = evidence == "certified_world_estimate"
        single_tap = lost_fallback or certified_fallback or directional_followup
        if not directional_followup:
            if not single_tap and self.hp_attack_on and 0 < self._hp_attack_until and now <= self._hp_attack_until:
                extra = max(1, min(5, int(self.hp_attack_times)))
            self._hp_attack_until = 0.0
        attack_key = group_key or self._cur_attack_key
        submitted = self._smart_burst_start(extra, group_key=group_key, single_tap=single_tap)
        self._group_used_key_last_round = bool(group_key)
        state = self._symmetric_evidence
        if lost_fallback or certified_fallback:
            state.lost_fallback_used = True
        elif not symmetric:
            state.last_supported_s_at = None
        elif live_count and packet is not None and packet.get("captured_mono") is not None:
            state.last_supported_s_at = now
        if symmetric and state.fallback_turn_submitted:
            # 转身之后先提交了群攻，短时间内避免再次为普通攻击发方向键。
            state.fallback_turn_blocked_until = now + .90
        state.fallback_turn_submitted = False
        state.awaiting_fallback = symmetric
        if not symmetric or (not sticky and live_count >= 2):
            state.bridge_used = False
        state.last_attack_was_bridge = evidence == "single_bridge"
        if state.last_attack_was_bridge:
            state.bridge_used = True
        if evidence == "empty_flash":
            state.empty_grace_used = True
        elif not symmetric or live_count > 0:
            state.empty_grace_used = False
        if evidence in ("single_bridge", "empty_flash"):
            state.targets = state.matched = ()
        state.armed = symmetric and bool(state.targets)
        x, y, width, height = target[1:5]
        target_x, target_y = x + width * .5, y + height * .5
        self._monster_attack = now, target_x
        if (self.attack_pattern == "normal" and submitted and not directional_followup
                and self._combat_player_status(player) == "confirmed"):
            vision = self._vision or {}
            ack = self.kc.last_direction_press()
            capture = vision.get("capture_ts", vision.get("frame_ts", 0.0))
            if (0 <= time.time() - capture <= .25
                    and self._smart_attack_face in ("left", "right") and ack[0] == self._smart_attack_face):
                first_tap = self._smart_burst_first_tap_at
                self._directional_contact = self._DirectionalContact(
                    now, ack, tuple(target[1:5]), vision.get("map_id"),
                    (vision.get("timing") or {}).get("capture_epoch"),
                    stationary_until=first_tap + self.CERTIFIED_ROLE_MAX_AGE if first_tap is not None else None)
        if (self.attack_pattern == "normal" and submitted == 1 and not extra and not directional_followup
                and self._smart_burst_first_tap_at is not None):
            self._record_normal_turn_attempt(now, target, player, live_count)
        if extra and submitted:
            extra_key = self.hp_attack_key or attack_key
            self._log_combat_sample(f"掉血补按键 {extra} 次 key={extra_key.upper()}", player, live_count)
        try:
            lo, hi = self._smart_hold_range()
            base = max(now, float(getattr(self, "_smart_burst_tap_end", 0.0) or 0.0))
            self._smart_hold_until = base + random.uniform(lo, hi)
        except Exception:
            self._smart_hold_until = now + random.uniform(.3, .5)
        if symmetric:
            self._last_symmetric_submission_at = now
            # Give a short perception gap time to settle before allowing movement.
            self._smart_symmetric_turn_until = max(self._smart_burst_until, self._smart_hold_until) + .18
        mode = "symmetric" if symmetric else "directional"
        detail = f" evidence={evidence}" if evidence else ""
        death_count = death_overlap = "NA"
        if packet is not None:
            if packet.get("dying_supported", "dying_mobs" in packet):
                dying = packet.get("dying_mobs", ())
                death_count = len(dying)
                death_overlap = int(any(self._group_box_matches(target[1:5], dead[1:5]) for dead in dying))
            keyframe = packet.get("capture_sequence")
            evidence_age = round((time.time() - packet["capture_ts"]) * 1_000)
            detail += f" evidence_frame={keyframe if keyframe is not None else '-'} evidence_age_ms={evidence_age}"
            if lost_fallback:
                proof_age = round(packet["owner_age_s"] * 1000) + evidence_age
                detail += f" lost_fallback=1 lost_proof_age_ms={proof_age}"
            if packet.get("certified_stationary_world"):
                proof_age = round(packet["owner_age_s"] * 1000) + evidence_age
                detail += f" certified_stationary_world=1 certified_proof_age_ms={proof_age}"
                if evidence == "directional_certified_world":
                    detail += f" certified_attempt={self._directional_contact.estimated_attempts}"
            if evidence == "world_estimate":
                trace = packet.get("group_diagnostic") or {}
                recovery = trace.get("recoveries", {}).get("group_preview", {})
                boxes = recovery.get("boxes", ())
                recovered_live = sum(mob[1:5] in boxes for mob in self._symmetric_evidence.live)
                rematch = trace.get("recoveries", {}).get("confirmed_rematch", {}).get("boxes", ())
                rematched_live = sum(mob[1:5] in rematch for mob in self._symmetric_evidence.live)
                detail += f" world_recovered={recovered_live} world_rematched={rematched_live}"
            if evidence == "world_estimate" or lost_fallback:
                diagnostic = (self._vision or {}).get("role_estimate_diagnostic")
                if getattr(diagnostic, "stationary_jitter", False):
                    detail += " stationary_jitter=1"
        if self.attack_pattern == "normal" and not symmetric:
            detail += f" round_gate_ms={round((self._smart_burst_until - now) * 1000)}"
        vision = self._vision or {}
        scope = vision.get("map_id"), (vision.get("timing") or {}).get("capture_epoch")
        ack_side, ack_at = self.kc.last_direction_press()
        turn = getattr(self, "_combat_review_turn_proof", None)
        proof, proof_age = "unknown", "-"
        if symmetric:
            proof = "not_required"
        elif turn is not None and turn[:2] == (self._smart_attack_face, ack_at) and ack_side == turn[0] and turn[4:] == scope:
            proof, proof_age = turn[3], round((time.time() - turn[2]) * 1000)
        center = getattr(player, "nameplate_center_x", None)
        box = getattr(player, "bbox", None)
        if center is None and box is not None:
            center = box[0] + box[2] * .5
        target_dx = "-" if center is None else f"{target_x - center:.1f}"
        detail += (f" attack_face={self._smart_attack_face or '-'} visual_face={getattr(player, 'face', None) or '-'}"
                   f" pose_status={getattr(player, 'pose_status', '') or '-'}"
                   f" face_score={getattr(player, 'face_score', 0.):.3f} face_margin={getattr(player, 'face_margin', 0.):.3f}"
                   f" ack_side={ack_side or '-'} turn_proof={proof} turn_proof_age_ms={proof_age} target_dx={target_dx}")
        self._log_combat_sample(f"提交攻击 {submitted} 次 key={attack_key.upper()} mode={mode} "
                                f"group_sticky={int(sticky)}{detail} death_count={death_count} "
                                f"death_overlap={death_overlap} target_xy={target_x:.1f},{target_y:.1f}", player, live_count)

    def _submit_symmetric_repeat(self, now, target, player, live_count, packet, evidence=""):
        wall_now = time.time()
        if not 0 <= wall_now - packet["capture_ts"] <= .25:
            return False
        if evidence == "empty_flash" and not self._within_symmetric_empty_grace(packet["capture_ts"], wall_now):
            return False
        lost_fallback = packet.get("owner_state") == "lost_stationary"
        if lost_fallback and not self._lost_symmetric_ready(packet, wall_now):
            return False
        if evidence == "certified_world_estimate" and not self._certified_symmetric_ready(player, packet, wall_now):
            return False
        self._symmetric_evidence.consumed_at = self._symmetric_evidence.stamp
        self._submit_smart_attack(now, target, player, self.group_attack_key, live_count, symmetric=True,
                                  sticky=True, evidence=evidence, packet=packet, lost_fallback=lost_fallback)
        return True

    @dataclass
    class _DirectionalContact:
        submitted_at: float
        ack: tuple
        target: tuple
        map_id: str | None
        capture_epoch: int | None
        edge_used: bool = False
        stationary_until: float | None = None
        estimated_attempts: int = 0
        certified_receipt: tuple[int, float, tuple, tuple] | None = None

    @dataclass
    class _NormalTurnRecheck:
        position: "AutoBot._TurnPosition"
        side: str
        target: tuple
        last_tap: float
        sequence: int
        taps: int = 1
        used: bool = False

    def _normal_recheck_sample(self, now, target, player, side, live_count):
        turn = self._smart_verified_turn
        if (self.attack_pattern != "normal" or not self._smart_active or live_count != 1
                or side not in ("left", "right") or turn is None or turn.proof != "ack_hold"
                or turn.side != side or self._smart_attack_face != side or self._smart_turn_side != side
                or self.kc.last_direction_press() != (side, turn.ack_at)
                or self._combat_player_status(player) != "confirmed" or self._strong_turn_pose(player) is not None
                or MOVEMENT_KEYS.intersection(self.kc.get_pressed())):
            return None
        vision = self._vision or {}
        packet = self._current_directional_observation(vision, now, time.time())
        if (packet is None or packet["position_source"] != "confirmed"
                or packet["owner_bbox"] != player.bbox or packet["capture_sequence"] is None):
            return None
        position = self._turn_position(player, now)
        if (position.map_id is None or position.role_identity is None or position.capture_epoch is None
                or (position.map_id, position.role_identity, position.capture_epoch)
                != (turn.map_id, turn.role_identity, turn.capture_epoch)):
            return None
        owner = packet["owner_bbox"]
        center = getattr(player, "nameplate_center_x", None)
        if center is None:
            center = owner[0] + owner[2] * .5
        sign = 1 if side == "right" else -1
        current = []
        for mob in packet["live_mobs"]:
            dx = (mob[1] + mob[3] * .5 - center) * sign
            if (8 <= dx <= self.attack_range_px and self._same_layer(owner, mob)
                    and self._box_y_ok(mob, owner) and self._group_live_target(mob, packet["dying_mobs"])):
                current.append(mob)
        if len(current) != 1 or tuple(current[0][1:5]) != tuple(target[1:5]):
            return None
        return position, packet

    @staticmethod
    def _normal_recheck_scope(position, side):
        return position.map_id, position.role_identity, position.capture_epoch, side

    def _same_normal_recheck(self, state, position, target):
        previous = state.position
        if previous.world is not None and position.world is not None:
            before, after = previous.world, position.world
        else:
            before, after = previous.feet, position.feet
        return (abs(after[0] - before[0]) <= 14 and abs(after[1] - before[1]) <= 8
                and self._group_box_matches(state.target, target[1:5]))

    def _record_normal_turn_attempt(self, now, target, player, live_count):
        state = self._normal_turn_recheck
        side = self._smart_attack_face
        sample = self._normal_recheck_sample(now, target, player, side, live_count)
        if sample is None:
            if state is not None and not state.used:
                self._normal_turn_recheck = None
            return
        position, packet = sample
        sequence = packet["capture_sequence"]
        tap_at = self._smart_burst_first_tap_at
        same_scope = (state is not None and self._normal_recheck_scope(state.position, state.side)
                      == self._normal_recheck_scope(position, side))
        if same_scope and state.used:
            return
        if (not same_scope or not self._same_normal_recheck(state, position, target)
                or now - state.last_tap > .90):
            self._normal_turn_recheck = self._NormalTurnRecheck(position, side, tuple(target[1:5]), tap_at, sequence)
        elif sequence > state.sequence and packet["captured_mono"] > state.last_tap and tap_at > state.last_tap:
            state.sequence = sequence
            state.last_tap = tap_at
            state.taps = min(4, state.taps + 1)

    def _normal_turn_recheck_ready(self, now, target, player, side, live_count):
        state = self._normal_turn_recheck
        if (state is None or state.used or state.taps < 4 or state.side != side
                or not 0 < now - state.last_tap <= .90
                or now < max(self._normal_turn_attack_until, self._smart_attack_ready_at(),
                             self._smart_turn_retry_at.get(side, 0.), self._smart_turn_next_press_at.get(side, 0.))
                or self._smart_turn_request is not None or self._smart_released_turn is not None):
            return False
        sample = self._normal_recheck_sample(now, target, player, side, live_count)
        if sample is None:
            return False
        position, packet = sample
        return (self._normal_recheck_scope(state.position, state.side) == self._normal_recheck_scope(position, side)
                and packet["capture_sequence"] > state.sequence and packet["captured_mono"] > state.last_tap
                and self._same_normal_recheck(state, position, target))

    def _smart_attack_ready_at(self):
        if self.attack_pattern == "normal" and self.normal_attack_interval is not None:
            return max(self._smart_tap_t, self._normal_next_single_attack_at)
        return self._smart_tap_t

    def _recent_directional_contact(self, now, vision, *, max_age=.90):
        contact = self._directional_contact
        if (self.attack_pattern != "normal" or not self._smart_active or now < self._smart_attack_ready_at()
                or self.st != self.CRUISE or self._jp_seq
                or contact is None or not 0 <= now - contact.submitted_at <= max_age
                or contact.map_id != vision.get("map_id")
                or contact.capture_epoch != (vision.get("timing") or {}).get("capture_epoch")
                or self._smart_turn_request is not None or self._smart_released_turn is not None
                or MOVEMENT_KEYS.intersection(self.kc.get_pressed())
                or self._smart_attack_face != contact.ack[0] or self.kc.last_direction_press() != contact.ack):
            return None
        return contact

    def _current_directional_observation(self, vision, now, wall_now):
        packet = vision.get("directional_observation")
        if packet is None or not packet["dying_supported"] or vision.get("provisional_role_frame"):
            return None
        timing = vision.get("timing") or {}
        stamp = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        captured = packet["captured_mono"]
        age = now - captured
        fresh_limit = owner_limit = .25
        if packet.get("certified_stationary_world"):
            fresh_limit, owner_limit = .20, packet.get("owner_limit_s")
            if owner_limit is None or not 0 < owner_limit <= self.CERTIFIED_ROLE_MAX_AGE:
                return None
        if (stamp != packet["capture_ts"] or vision.get("map_id") != packet["map_id"]
                or timing.get("capture_epoch") != packet["capture_epoch"]
                or timing.get("capture_sequence") != packet["capture_sequence"]
                or timing.get("captured_mono") != captured
                or not 0 <= wall_now - stamp <= fresh_limit or not 0 <= age <= fresh_limit
                or not 0 <= packet["owner_age_s"] + age <= owner_limit):
            return None
        return packet

    def _try_directional_world_repeat(self, now, wall_now, player, vision):
        """已面向目标时，短时遮挡允许一次补刀，有独立站定证据时最多两次。"""
        position = getattr(player, "prediction_source", "")
        if (not self._smart_prev_inrange or self._combat_player_status(player) != "estimated"
                or position not in ("world", "held")):
            return False
        certified = bool(getattr(player, "certified_stationary_world", False))
        contact = self._recent_directional_contact(now, vision, max_age=self.CERTIFIED_ROLE_MAX_AGE if certified else .90)
        packet = self._current_directional_observation(vision, now, wall_now)
        if (contact is None or packet is None or packet["position_source"] != position
                or certified != bool(packet.get("certified_stationary_world", False))
                or not 0 < packet["owner_age_s"] or packet["captured_mono"] <= contact.submitted_at
                or not 0 < contact.ack[1] <= packet["captured_mono"] - .12):
            return False
        owner = packet["owner_bbox"]
        sequence = packet.get("capture_sequence")
        previous = contact.certified_receipt
        if certified and (position != "world" or sequence is None or not contact.map_id or contact.capture_epoch is None
                          or not self._projected_box_matches_feet(owner, getattr(player, "predicted_feet", None))
                          or self._stationary_directional_combat() is None
                          or self._strong_turn_pose(player) not in (None, contact.ack[0])):
            return False
        if contact.estimated_attempts:
            if not certified or contact.estimated_attempts >= 2 or previous is None:
                return False
            previous_sequence, accepted_at, previous_owner, _ = previous
            if (sequence <= previous_sequence or packet["captured_mono"] <= accepted_at
                    or now < self._normal_turn_attack_until or not self._group_box_matches(owner, previous_owner)
                    or abs((owner[1] + owner[3]) - (previous_owner[1] + previous_owner[3])) > 8):
                return False
        elif self._directional_world_repeat_used:
            return False
        center = owner[0] + owner[2] * .5
        sign = 1 if contact.ack[0] == "right" else -1
        eligible = []
        for mob in packet["live_mobs"]:
            dx = (mob[1] + mob[3] * .5 - center) * sign
            if (12 <= dx <= self.attack_range_px and self._same_layer(owner, mob)
                    and self._box_y_ok(mob, owner) and self._group_live_target(mob, packet["dying_mobs"])
                    and (not certified or self._group_box_matches(contact.target, mob[1:5]))
                    and (previous is None or self._group_box_matches(previous[3], mob[1:5]))):
                eligible.append((dx, mob))
        if not eligible or (certified and len(eligible) != 1):
            return False
        target = min(eligible, key=lambda row: row[0])[1]
        self._directional_world_repeat_used = True
        contact.estimated_attempts += 1
        evidence = "directional_certified_world" if certified else f"directional_{position}_estimate"
        self._submit_smart_attack(now, target, player, "", len(eligible), evidence=evidence,
                                  packet=packet, directional_followup=True)
        if not certified:
            return True
        accepted_at = self._smart_burst_first_tap_at
        if accepted_at is None:
            return False
        contact.certified_receipt = sequence, accepted_at, tuple(owner), tuple(target[1:5])
        return True

    def _try_directional_edge(self, now, wall_now, player, vision, attack_range):
        """受击或重锁后，原目标的近侧边缘仍在攻击范围时补一次。"""
        if now > self._directional_edge_until:
            return False
        contact = self._recent_directional_contact(now, vision)
        if contact is None or contact.edge_used:
            return False
        side = contact.ack[0]
        if (player.face in ("left", "right") and player.face != side
                and player.face_score >= .45 and player.face_margin >= .12):
            return False
        packet = self._current_directional_observation(vision, now, wall_now)
        if (packet is None or packet["position_source"] != "confirmed" or packet["owner_bbox"] != player.bbox
                or packet["captured_mono"] <= contact.submitted_at):
            return False
        owner = packet["owner_bbox"]
        center = owner[0] + owner[2] * .5
        sign = 1 if side == "right" else -1
        for mob in packet["live_mobs"]:
            dx = (mob[1] + mob[3] * .5 - center) * sign
            if (attack_range < dx <= attack_range + 18 and dx - mob[3] * .5 <= attack_range
                    and self._group_box_matches(contact.target, mob[1:5]) and self._same_layer(owner, mob)
                    and self._box_y_ok(mob, owner) and self._group_live_target(mob, packet["dying_mobs"])):
                contact.edge_used = True
                self._submit_smart_attack(now, mob, player, "", 1, evidence="directional_edge",
                                          packet=packet, directional_followup=True)
                return True
        return False

    def _smart_directional_range(self):
        return self.attack_range_px * (1.15 if self._smart_active else 1.0)

    def _smart_clear_hold_until(self):
        last_seen = self._smart_seen_t
        clear_seconds = self._smart_clear_sec or .7
        hold_until = self._smart_hold_until if max(self._smart_hold_range()) > 0 else 0.
        return max(hold_until, last_seen + clear_seconds if last_seen > 0 else 0.)

    def _smart_attack_tick(self, *, patrol_observation=None):
        """智能打怪：同层看见怪就追上去打（像真人一样）。

        规则：
          · 只认"本帧真检出"的活怪（轨迹补出来的框不喂技能，否则会空打）
          · **优先打角色当前朝向那一侧的怪**；这一侧清空了，再转身去追身后的
          · 怪在红框外 -> 朝它走过去；进了红框 -> 站住放技能
          · 怪在身后（朝向不对）-> 轻点方向键转身，不按住（按住会走过头）
          · 视野内没有活怪 -> 交回巡航，无航点时原地等待
          · 红框里打了太久还不死 -> 判为打不死的假目标，放弃并拉黑（可开关）
        """
        # ★★★ 站桩模式：智能打怪的**追怪/后撤/贴边挪步**一律不跑（用户验收标准）。
        #   为什么做成"整个函数直接返回"而不是继续靠下面零散的 `if not stand_mode`：
        #     · 站桩下"怪进红框就放技能"由 `_stand_hold` -> `_stand_direction_attack` 负责，
        #       站桩并不需要智能打怪这一层；
        #     · 零散判断有一处写反就是"为了追怪走出平台"，而实测症状恰恰是"会掉下来"。
        #   所以这里做成硬闸：站桩下 `_smart_attack_tick` 是**死代码**，
        #   追怪和贴边挪步由此分流。
        #   （KeyCtrl 层的 StandGate 仍是最后的兜底，两条防线互不依赖。）
        if getattr(self, "stand_mode", False):
            self._smart_role_wait_deadline = None
            if getattr(self, "_smart_active", False):
                self._smart_exit(None)
            return None
        # ★ 要不要跑模型：智能打怪开着，或者「站桩 + 站桩里勾了识别怪物」。
        #   注意不能再写死 self.smart_monster —— 站桩模式下这个开关是关的。
        if not (self._model_wanted() and self.vision_enabled):
            self._smart_role_wait_deadline = None
            if getattr(self, "_smart_active", False):
                self._smart_exit(None)
            return None
        # ★★ 让路规则（一次说清，避免"两套按键编排打架"）：
        #   凡是**自己有一套纵向按键编排**的导航子状态，智能打怪一律不接管：
        #     · NAV_CLIMBING   爬绳：全程按住上键，被抢走=松手=掉下绳子
        #     · NAV_VERT_ALIGN 纵向对齐（闪现）：按住上/下 + 点闪现键
        #     · NAV_JUMP_DOWN  下跳：按住下键 + 点跳键
        #     · NAV_JUMP_VERIFY 下跳验证：结算"到底掉下去没有"
        #   如果这些状态被智能打怪打断，它们按住的上/下键不会被松开，
        #   而智能打怪只管左右键 —— 结果就是"按着下键在原地打怪"（会掉进传送口/下坠）。
        #   所以：这些状态一律让路，等它们结束回到水平巡航再判断打不打怪。
        if getattr(self, "sub_st", None) in (self.NAV_CLIMBING, self.NAV_VERT_ALIGN,
                                             self.NAV_JUMP_DOWN, self.NAV_JUMP_VERIFY):
            self._smart_release_for_climb()      # 只清智能打怪自己的状态 + 它按着的方向键
            return None
        if self._patrol_return_goal is not None and patrol_observation is None:
            # A latched return or recovery cannot start a fight without a verified adjacent handoff.
            return None
        # ★★ 2026-10-05（用户要求）：一轮"识别到怪物"必须**打够设定的次数**才去确认。
        #   这一轮还没打完 -> 直接 return：
        #     · 不跑下面"玩家短暂丢失就退出"（技能特效盖住玩家那几帧正是丢锁高发期，
        #       一退就等于"只打一次就掉头走"）；
        #     · 也不跑"怪没了/交回巡航"，巡航就不会转身走掉。
        #   剩下的几下已经提交给写线程（kc.commit_taps），一定会打出去。
        now = time.monotonic()
        burst_active = now < self._smart_burst_until or self.kc.board_jump_active()
        player = self._vision_player()
        vision = self._vision or {}
        wall_now = time.time()
        role_confirmed = self._combat_player_status(player) == "confirmed"
        role_wait_deadline = self._smart_role_wait_deadline
        if role_wait_deadline is not None and role_confirmed:
            role_stamp = vision.get("capture_ts", vision.get("frame_ts", 0.0))
            role_confirmed = 0 <= wall_now - role_stamp <= .25
            if role_confirmed:
                if self.attack_pattern == "normal" and self._smart_active:
                    self._directional_edge_until = max(self._directional_edge_until, now + .55)
                if self._subway_recovery_deadline == role_wait_deadline:
                    self._log_combat_sample("地铁遮挡脱困后重新确认人物", player, None)
                    self._subway_recovery_deadline = None
                self._smart_role_wait_deadline = role_wait_deadline = None
        if role_confirmed:
            if (self._route_recovery_attempts or self._route_recovery_probe is not None
                    or self._route_recovery_log_after):
                role_stamp = vision.get("capture_ts", vision.get("frame_ts", 0.0))
                if 0 <= wall_now - role_stamp <= .25:
                    if self._route_recovery_attempts:
                        self._log_combat_sample("遮挡脱困后重新确认人物", player, None)
                    self._reset_route_recovery()
            self._directional_world_repeat_used = False
        if not role_confirmed and role_wait_deadline is None and self._smart_active:
            self._smart_role_wait_deadline = role_wait_deadline = now + 2.0
        role_wait_expired = role_wait_deadline is not None and now >= role_wait_deadline
        group_mode = self.attack_pattern == "group"
        symmetric_enabled = (group_mode and bool(self.group_attack_key)
                             and not getattr(self, "group_attack_requires_facing", True))
        group_min_targets = self._symmetric_group_min_targets(vision) if symmetric_enabled else 2
        group_packet = None
        adjacent_return = patrol_observation is not None and self._patrol_return_goal is not None
        if symmetric_enabled and not role_wait_expired:
            patrol_packet = patrol_observation[0] if adjacent_return else None
            group_packet = self._observe_symmetric_targets(
                player, vision, wall_now, group_min_targets, patrol_packet=patrol_packet)
            continuation = (None if adjacent_return else
                            self._symmetric_continuation(player, group_packet, wall_now, group_min_targets))
            if continuation is not None and not burst_active:
                targets, live_count, fresh_vote, evidence = continuation
                self._pause_smart_turn(now, reason="symmetric_continuation")
                self._discard_smart_released_turn("symmetric_continuation")
                if (fresh_vote and now >= self._smart_tap_t
                        and self._submit_symmetric_repeat(now, targets[0], player, live_count, group_packet, evidence)):
                    return {"event": "smart_attack"}
                blocker = ("symmetric_fresh_vote" if not fresh_vote else "symmetric_cast_cooldown"
                           if now < self._smart_tap_t else "symmetric_submit_rejected")
                self._combat_review_wait_hint = blocker, live_count
                return {"event": "smart_hold"}
        if not role_confirmed:
            if self.attack_pattern == "group":
                self._reset_group_attack_debounce()
            if role_wait_expired:
                if self._smart_active:
                    self.kc.clear_burst()
                    self._smart_exit(None, turn_reason="role_timeout")
                    # 保留超时状态，让巡航只在位置和地形都可用时处理遮挡脱困。
                    self._smart_role_wait_deadline = role_wait_deadline
                    self._log_combat_sample("人物确认超时，原地等待", player, None)
                self.kc.release("left")
                self.kc.release("right")
                self._combat_review_wait_hint = "role_timeout", None
                return {"event": "smart_wait_role"}
            if burst_active:
                self._pause_smart_turn(now, reason="role_unconfirmed_during_burst")
                self._discard_smart_released_turn("role_unconfirmed_during_burst")
                self._combat_review_wait_hint = "role_unconfirmed_during_burst", None
                return {"event": "smart_burst"}
            if role_wait_deadline is None:
                self._discard_smart_released_turn("role_unconfirmed_without_wait")
                return None
            released = self._smart_released_turn
            if released is not None:
                rejection = self._released_smart_turn_rejection(
                    released, now, self.kc.last_direction_press(), self.kc.get_pressed())
                if rejection is not None:
                    self._discard_smart_released_turn(rejection)
            if self._patrol_return_goal is None and self._try_directional_world_repeat(now, wall_now, player, vision):
                return {"event": "smart_attack"}
            self._pause_smart_turn(now, reason="role_unconfirmed")
            self._combat_review_wait_hint = "role_unconfirmed", None
            if self.attack_pattern == "normal":
                diagnostic = vision.get("role_estimate_diagnostic")
                released = self._smart_released_turn
                turn_state = "-" if released is None else ("completed" if released[2] else "incomplete")
                lock_age = getattr(diagnostic, "lock_age_s", None)
                limit = getattr(diagnostic, "limit_s", None)
                self._log_directional_wait(
                    "role_unconfirmed", now, player,
                    detail=(f" estimate_reason={getattr(diagnostic, 'reason', '') or '-'}"
                            f" world_blocker={getattr(diagnostic, 'world_blocker', '') or '-'}"
                            f" stationary_blocker={getattr(diagnostic, 'stationary_blocker', '') or '-'}"
                            f" directional_observation={int(vision.get('directional_observation') is not None)}"
                            f" released_turn={turn_state}"
                            f" estimate_lock_age_ms={round(lock_age * 1000) if lock_age is not None else '-'}"
                            f" estimate_window_ms={round(limit * 1000) if limit is not None else '-'}"))
            return {"event": "smart_hold"}
        pbox = player.bbox
        pcx = pbox[0] + pbox[2] * 0.5
        nameplate_center = getattr(player, "nameplate_center_x", None)
        direction_center = pcx if nameplate_center is None else nameplate_center
        facing = self._smart_real_face(player)

        same = self._same_layer_mobs(pbox)
        alive = [m for m in same if not self._is_pred(m)]
        def _cx(mob):
            return float(mob[1]) + float(mob[3]) * 0.5

        evidence_packet = None
        attack_range = self._smart_directional_range()
        if patrol_observation is not None:
            evidence_packet, eligible = patrol_observation
        elif group_mode:
            evidence_packet = group_packet if symmetric_enabled else self._current_group_observation(vision, wall_now)
            eligible = self._group_mobs_in_box(pbox)
            if eligible is None or (self._group_observation_required(vision) and evidence_packet is None):
                if self._smart_active or burst_active:
                    self._pause_smart_turn(now, reason="group_observation_unavailable")
                    self._combat_review_wait_hint = "group_observation_unavailable", None
                    return {"event": "smart_hold"}
                return None
            if evidence_packet is not None:
                dying = evidence_packet.get("dying_mobs", ())
                alive = [mob for mob in alive if self._group_live_target(mob, dying)]
        else:
            eligible = [mob for mob in alive if abs(_cx(mob) - pcx) <= attack_range and self._box_y_ok(mob, pbox)]
        stamp = vision.get("capture_ts", vision.get("frame_ts", 0.0))
        age = wall_now - stamp
        group_debounced = group_mode and not symmetric_enabled and self._observe_group_attack_count(
            len(eligible), vision, stamp, age)
        review_pending = (group_mode and self.group_attack_key and len(eligible) == 1 and group_min_targets > 1
                          and vision.get("group_review_pending") and 0 <= age <= .25)
        if not review_pending:
            self._group_review_started_at = None
        if eligible:
            if 0 <= age <= 0.6:
                self._smart_seen_t = max(self._smart_seen_t, now - age)
            if not self._smart_active:
                self._smart_clear_sec = random.uniform(self.SMART_CLEAR_MIN, self.SMART_CLEAR_MAX)

        if burst_active:
            if self.attack_pattern in ("jump", "group"):
                return {"event": "smart_burst"}
            sides = {"right" if _cx(mob) > direction_center else "left"
                     for mob in eligible if abs(_cx(mob) - direction_center) >= 8.0}
            if not sides or self._smart_attack_face in sides:
                self._log_directional_wait("round_cooldown", now, player, len(eligible),
                                           detail=f" remaining_ms={max(0, round((self._smart_burst_until - now) * 1000))}")
                return {"event": "smart_burst"}
            if self._normal_turn_attack_locked(now, player, len(eligible)):
                return {"event": "smart_burst"}
            self.kc.clear_burst()
            self.kc.clear_jump_attack()
            self._smart_burst_until = self._smart_tap_t = 0.0

        if (not eligible and not adjacent_return and self.attack_pattern == "normal"
                and self._try_directional_edge(now, wall_now, player, vision, attack_range)):
            return {"event": "smart_attack"}
        if not eligible and (not alive or self._smart_active):
            if self._smart_active:
                blocker = "target_stale_frame" if not 0 <= age <= .25 else "target_outside_box"
                self._log_directional_wait(blocker, now, player, 0, detail=f" nearby_count={len(alive)}")
            if self._smart_active and not 0 <= age <= .25:
                self._pause_smart_turn(now, reason="target_stale_frame")
                self._combat_review_wait_hint = "target_stale_frame", 0
                return {"event": "smart_hold"}
            if now < self._smart_symmetric_turn_until:
                self._pause_smart_turn(now, reason="symmetric_cast_hold")
                self._combat_review_wait_hint = "symmetric_cast_hold", 0
                self._smart_missed = 0
                self._smart_miss_frame_ts = max(self._smart_miss_frame_ts, stamp)
                return {"event": "smart_hold"}
            if self._smart_turn_request is not None:
                side = self._smart_turn_side
                requested_at, hold_for = self._smart_turn_request
                sent_side, sent_at = self.kc.last_direction_press()
                held = {"left", "right"}.intersection(self.kc.get_pressed())
                if (sent_side == side and sent_at >= requested_at
                        and now - sent_at >= hold_for and held == {side}):
                    self.kc.release(side)
                    self._smart_turn_request = None
                    self._smart_released_turn = (sent_at, now, True)
                    self._trace_turn_release(time.monotonic(), "target_outside_box", True)
                elif 0 <= now - self._smart_seen_t <= 0.22:
                    self._trace_turn_ack(now)
                    return {"event": "smart_turn"}
                else:
                    self._smart_reset_turn(reason="target_outside_box")
            if not self._smart_active:
                return None
            # ★ 攻击后的确认期：刚刚打过、模型这帧没框住很正常（攻击动画/特效遮挡）。
            #   这段时间【站住不动、保持朝向】，绝不交回巡航 —— 否则巡航会转身走向航点，
            #   下一帧模型又框住就再转回来，表现出来就是"打一下就回头"来回翻。
            #
            # ★★ 用户实测反馈"绿框还没消失就回头了"：
            #   原来只要确认期一过 + 连续 3 帧没框住就交回巡航，可模型经常有 3~5 帧
            #   因为伤害数字/特效/技能光效漏掉那只怪（绿框还在画面上没消失），
            #   于是人就回头了。现在再加一条硬条件：**距最后一次看见同层怪
            #   必须超过 SMART_CLEAR_SEC**。两条都满足才算"怪真的没了"。
            if now < self._smart_clear_hold_until():
                self.kc.release("left")
                self.kc.release("right")
                self._smart_missed = 0          # 确认期内不计"清空"
                self._smart_miss_frame_ts = max(self._smart_miss_frame_ts, stamp)
                # （这里以前会打一条"站住等它（不回头）"的日志 —— 属于正常运作，
                #   每场战斗都会来一遍，用户不需要看，已去掉）
                return {"event": "smart_hold"}   # ★ 返回非 None = 不让巡航接管
            # 确认期过了 + 绿框确实消失了一段时间 -> 才交回巡航/换目标
            if stamp > self._smart_miss_frame_ts:
                self._smart_miss_frame_ts = stamp
                self._smart_missed += 1
            if self._smart_missed < self.SMART_CLEAR_FRAMES:
                self.kc.release("left")
                self.kc.release("right")
                return {"event": "smart_hold"}
            reason = "目标离开攻击范围" if alive else ("视野内同层怪物已清空" if same else "目标消失")
            self._smart_exit(reason)
            return None

        self._smart_missed = 0

        pw0 = float(pbox[2]); ph0 = float(pbox[3])
        pcx_f = float(pcx)
        pcy_f = float(pbox[1]) + ph0 * 0.5

        def _edge_dist(m):
            """玩家框到怪物框的**精确**边缘距离（两个方向都算，重叠时为 0）。

            · x 方向：|怪中心x - 玩中心x| - (玩宽+怪宽)/2
            · y 方向：|怪中心y - 玩中心y| - (玩高+怪高)/2
            · 再取两方向的欧氏距离（也就是"两个矩形之间最近的那条线有多长"）
            同层怪的框在纵向几乎总是重叠的，所以这个值基本等于"水平还差多少才够得着"，
            正好就是攻击范围看的东西 —— 比"中心距离"准（大个子怪中心远但边缘已经贴脸了）。
            """
            try:
                mx = float(m[1]); mw = float(m[3]); my = float(m[2]); mh = float(m[4])
                gx = abs((mx + mw * 0.5) - pcx_f) - (pw0 + mw) * 0.5
                gy = abs((my + mh * 0.5) - pcy_f) - (ph0 + mh) * 0.5
                return math.hypot(max(0.0, gx), max(0.0, gy))
            except Exception:
                return 1e9

        group_key = (self.group_attack_key
                     if group_mode and (len(eligible) >= group_min_targets or group_debounced) else "")
        symmetric_group = bool(group_key) and not getattr(self, "group_attack_requires_facing", True)
        target_pool = eligible or alive
        if group_mode and not group_key and facing in ("left", "right"):
            sign = 1 if facing == "right" else -1
            same_side = [mob for mob in eligible if (_cx(mob) - direction_center) * sign >= 0]
            if same_side:
                target_pool = same_side
        def _target_rank(mob):
            return _edge_dist(mob), abs(_cx(mob) - pcx)

        target = min(target_pool, key=_target_rank)
        pending_normal_turn = (self.attack_pattern == "normal"
                               and (self._smart_turn_request is not None or self._smart_released_turn is not None))
        turn_side = self._smart_turn_side
        if pending_normal_turn and turn_side in ("left", "right") and 0 <= age <= .25:
            sign = 1 if turn_side == "right" else -1
            if (_cx(target) - direction_center) * sign < 0:
                retained = min((mob for mob in eligible if (_cx(mob) - direction_center) * sign >= 0),
                               key=_target_rank, default=None)
                if retained is not None:
                    target = retained
                    self._log_directional_wait("turn_target_retained", now, player, len(eligible),
                                               detail=f" side={turn_side}{self._turn_pose_detail(player)}")

        # 怪物元组兼容：图色模板后端会给 (score,x,y,w,h,name) 六元组，v11/YOLO 给五元组
        x = int(target[1]); w = int(target[3])
        mcx = x + w * 0.5
        mcy = int(target[2]) + int(target[4]) * 0.5
        dx = mcx - pcx
        direction_dx = mcx - direction_center
        want = "right" if direction_dx >= 0 else "left"
        if abs(direction_dx) < 8.0:
            if self.attack_pattern == "normal":
                pose = self._strong_turn_pose(player) if 0 <= age <= .25 else None
                sticky_side = (turn_side if pending_normal_turn else pose or self._smart_attack_face or facing)
                # A near-center target may span either side; a narrow target entirely behind does not.
                if ((sticky_side == "left" and x <= direction_center)
                        or (sticky_side == "right" and x + w >= direction_center)):
                    want = sticky_side
            else:
                want = self._smart_turn_side or self._smart_attack_face or facing or want

        group_evidence = self._symmetric_evidence
        single_fallback = (symmetric_enabled and len(eligible) == 1 and not group_key
                           and group_evidence.awaiting_fallback)
        # 过渡 S 后仅凭新的单怪关键帧放行原地 A，转身仍需单怪稳定确认。
        fast_in_place = (single_fallback and group_packet is not None
                         and group_evidence.last_attack_was_bridge and len(group_evidence.live) == 1
                         and group_evidence.stamp > group_evidence.consumed_at
                         and self._group_can_attack_in_place(want, facing, direction_dx))
        if single_fallback and (group_packet is None or not self._group_single_fallback_ready(
                wall_now, after_single_bridge=fast_in_place)):
            self._pause_smart_turn(now, reason="group_fallback_waiting")
            self._discard_smart_released_turn("group_fallback_waiting")
            if (not group_evidence.bridge_used and group_packet is not None
                    and group_evidence.owner_state == "confirmed" and 0 <= age <= .25
                    and group_evidence.stamp != group_evidence.consumed_at and now >= self._smart_tap_t
                    and len(group_evidence.live) == 1
                    and self._group_box_matches(group_evidence.live[0][1:5], eligible[0][1:5])
                    and self._submit_symmetric_repeat(now, eligible[0], player, 1, group_packet, "single_bridge")):
                return {"event": "smart_attack"}
            self._combat_review_wait_hint = "group_fallback_waiting", len(eligible)
            return {"event": "smart_hold"}

        # ★ 换目标（或刚从框外进来）时把攻击间隔清零 -> 第一下**立刻**打，不等上一只的间隔
        _new_t = (self._smart_target_x is None
                  or abs(_cx(target) - float(self._smart_target_x)) > 12)
        if (not symmetric_enabled or group_key) and (_new_t or not getattr(self, "_smart_prev_inrange", False)):
            self._smart_tap_t = 0.0
        self._smart_prev_inrange = True

        if not symmetric_group:
            self._smart_face_dir = want
        self._smart_target_x = mcx
        # 进红框才算接战。已经在打的时候把判定放宽 15% 才退出 ——
        # 否则怪在红框边界上来回抖会让人物反复"接战/放手"，走位一顿一顿的。
        in_range = bool(eligible)
        if in_range:
            self._smart_inrange_t = now       # 怪确实在红框里（后面"追上去"要用）
            self._smart_chase_t = 0.0         # 回到框里 -> 追击计时归零

        # ---- 久攻不死 = 假目标（掉落物/金币打不死）--------------------------------
        lk = self._smart_lock
        if lk is None or abs(mcx - lk[0]) > 200 or abs(mcy - lk[1]) > 200:
            self._smart_lock = [mcx, mcy, now, mcx, mcx]
            self._smart_attack_acc = 0.0
            lk = self._smart_lock
        else:
            lk[3] = min(lk[3], mcx)
            lk[4] = max(lk[4], mcx)
        if in_range and (symmetric_group or self._smart_attack_face == want):
            # 只在"真的在打它"的时候累计（走出去追的那段不算）
            # _smart_acc_t 初值 0 时不能算 dt，否则第一帧会把"系统运行时长"也算进去
            dt = (now - self._smart_acc_t) if self._smart_acc_t > 0 else 0.0
            self._smart_attack_acc += max(0.0, min(dt, 0.5))
        self._smart_acc_t = now
        if getattr(self, "SMART_FAKE_ON", True) and in_range and \
                self.SMART_GIVEUP_SEC > 0 and \
                self._smart_attack_acc >= self.SMART_GIVEUP_SEC:
            span = lk[4] - lk[3]
            self._smart_fake.append((mcx, mcy, now))
            self._smart_fake = self._smart_fake[-12:]
            self.log("🚫 在红框里打了 %.1f 秒还没打死（水平位移 %.0fpx），判定为打不死的假目标，"
                     "放弃并拉黑 %.0f 秒" % (self._smart_attack_acc, span, self.SMART_FAKE_TTL))
            self._smart_reset_lock()
            self._smart_exit(None)
            return None
        # ------------------------------------------------------------------------

        if in_range:
            # ★ 只有"怪真的进了红框"才算接战。红框外的怪一律不理，
            #   所以激活/日志都放在这里 —— 否则红框外的怪每帧都会触发一次
            #   "发现怪物"日志（20 条/秒），把日志刷爆。
            if not self._smart_active:
                self._smart_active = True
                self._smart_hold_until = 0.0
                self._pick_attack_key()
                # 日志限频：怪反复进出红框时不刷屏（最多 3 秒一条）
                if now >= getattr(self, "_smart_enter_log_t", 0.0):
                    self._smart_enter_log_t = now + 3.0
                    self.log("👁️ 智能打怪：怪进入红框 ×%d（目标在 %s），准备攻击（本轮按 %d 次）"
                             % (len(eligible), want, self._smart_burst_count()))
            if review_pending and not group_debounced and now >= self._smart_tap_t:
                if self._group_review_started_at is None:
                    self._group_review_started_at = now
                if now - self._group_review_started_at < .18:
                    self._pause_smart_turn(now, reason="group_review_pending")
                    self._combat_review_wait_hint = "group_review_pending", len(eligible)
                    return {"event": "smart_hold"}

            if symmetric_group:
                self._smart_turn_request = None
                self._smart_released_turn = None
                self._smart_turn_tries = 0
                ready = True if 0 <= age <= .25 else None
            elif group_mode and not group_key:
                ready = self._group_fallback_turn(want, now, player, direction_dx, in_place_only=fast_in_place)
            elif self._normal_turn_recheck_ready(now, target, player, want, len(eligible)):
                ready = self._smart_turn_for_attack(want, now, player, len(eligible), recheck=True)
            else:
                ready = self._smart_turn_for_attack(want, now, player, len(eligible))
            if ready is None:
                self._smart_turn_tries = 0
            elif not ready:
                return {"event": "smart_turn"}
            self.kc.release("left")
            self.kc.release("right")
            if symmetric_group and self._smart_turn_trace is not None:
                self._trace_turn_release(time.monotonic(), "symmetric_attack")
                self._finish_turn_trace("symmetric_attack")
            if ready is None:
                return {"event": "smart_hold"}
            attack_ready_at = self._smart_attack_ready_at()
            if now >= attack_ready_at:
                if group_mode:
                    evidence_stamp = evidence_packet["capture_ts"] if evidence_packet is not None else stamp
                    if not 0 <= time.time() - evidence_stamp <= .25:
                        self._combat_review_wait_hint = "group_evidence_stale", len(eligible)
                        return {"event": "smart_hold"}
                self._submit_smart_attack(now, target, player, group_key, len(eligible),
                                          symmetric=symmetric_group, sticky=group_debounced, packet=evidence_packet)
            else:
                self._log_directional_wait("tap_cooldown", now, player, len(eligible),
                                           detail=f" remaining_ms={round((attack_ready_at - now) * 1000)}")
        else:
            # ★ 红框外的怪【分两种】：
            #   ① 上下层的怪永远不会走进红框 -> 完全不理，交回巡航（老行为，不变）
            #   ② ★ 用户要求：**正在打**的怪走出红框、绿框还在 -> 追上去，不再站着干等。
            #      放弃条件：跑太远（超过红框半宽 × SMART_CHASE_FACTOR）、
            #                追太久（SMART_CHASE_MAX_SEC）还没进框、
            #                或者绿框消失（由上面的 not alive 分支接管）。
            #   站桩模式例外：站桩就是不离开点位，所以只站住等 SMART_KEEP_SEC。
            # 出了红框 -> 记下来；下次再进框时"第一下立刻打"，不等上一只的间隔
            self._smart_prev_inrange = False
            if getattr(self, "_smart_active", False):
                _was_in = float(getattr(self, "_smart_inrange_t", 0.0) or 0.0)
                if getattr(self, "stand_mode", False):
                    _keep = float(getattr(self, "SMART_KEEP_SEC", 1.0) or 0.0)
                    if _keep > 0 and _was_in > 0 and (now - _was_in) <= _keep:
                        self.kc.release("left"); self.kc.release("right")
                        return {"event": "smart_keep_mob"}
                    self._smart_exit(None)
                    return None
                _chase_max = float(self.attack_range_px) * \
                    float(getattr(self, "SMART_CHASE_FACTOR", 2.2) or 2.2)
                # 2026-10-08(用户要求): **追怪机制整个删掉** —— 怪物碰到红框才打，没碰到就不打。
                #   原来这里会"朝怪走（按住方向键最多 SMART_CHASE_MAX_SEC=2.5 秒）"，
                #   是用户反馈"智能打怪左右移动幅度大"的主因；贴红框竖线的挪步也一并删了。
                #   现在：怪出了红框 -> 直接 _smart_exit 收工，角色一步都不挪。
                self._smart_exit(None)
            return None
        return {"event": "smart_attack"}

    def _smart_without_route(self):
        if self.st != self.CRUISE or self.sub_st is not None or self._jp_seq:
            self._smart_exit(None)
            self.kc.clear_delayed()
            self._jp_seq = None
            self._jp_keep = ""
            self.st, self.sub_st = self.CRUISE, None
        if self.can_start_without_waypoints():
            return self._smart_attack_tick() or {"event": "smart_wait"}
        if self._smart_active or self._smart_burst_until:
            self._smart_exit(None)
            self.kc.clear_delayed()
        return {"event": "smart_wait"}

    def log(self, msg):
        # （本方法被下面同名定义覆盖，属历史遗留；真正的入口在文件更下方）
        try:
            logger.info(msg)
        except Exception:
            pass

    def start_detection_thread(self):
        now = time.monotonic()
        # 崩溃计数：60秒内崩溃3次才进入5秒冷却
        self._thread_crash_times = [t for t in self._thread_crash_times if now - t < 60]
        if len(self._thread_crash_times) >= 3 and now - self._last_thread_restart < 5.0:
            return
        self._last_thread_restart = now

        if self._detection_thread is not None:
            if self._detection_thread.is_alive():
                self._detection_thread.stop()
                self._detection_thread.join(timeout=2.0)
                if self._detection_thread.is_alive():
                    self.log("⚠️ 旧检测线程未停止，本次跳过重启")
                    return
            else:
                self._thread_crash_times.append(now)
            self._detection_thread = None
        self._detection_thread = DetectionThread(self.dot, self.kill, self.hpmp)
        self._detection_thread.start()
        self._detection_initialized = True
        self.log("🔄 检测线程已启动")

    def stop_detection_thread(self):
        if self._detection_thread is not None:
            self._detection_thread.stop()
            # 仅短暂等待：该线程为daemon且run=False后不再影响按键，不能在UI线程长join(否则点停止像卡住)
            self._detection_thread.join(timeout=0.3)
            # M3修复：检查旧线程是否已停止，若仍在运行则记录错误并拒绝创建新线程
            # R3修复：无论是否存活都清空引用，避免后续重启进入死锁循环
            if self._detection_thread.is_alive():
                # ★ 修复(评审MAJOR-2)：不能置 None！
                #   置 None 后 start_detection_thread 开头的 "is not None" 防护就失效了，
                #   下次会直接新建线程，而旧线程还在跑 -> 两个检测线程同时 detect。
                #   保留引用，让 start 那段"旧线程没停就跳过重启"的逻辑生效。
                self.log("⚠️ 旧检测线程无法停止，保留引用并拒绝重启（避免双线程）")
                return
            self._detection_thread = None

    def start(self):
        if not self.wps and not self.can_start_without_waypoints():
            self.log("❌ 未设置航点，无法启动")
            return False  # 问题3修复：明确返回失败
        # （原来这里会先清空那个隐藏文件命令管道；管道与伪装进程已彻底删除，
        #   启动不需要任何准备动作 —— 输入全部由 KeyCtrl 转发给 input_driver：
        #   本机 Interception 驱动 / 双机网络。）
        self.run = True; self.st = self.START_DELAY; self.sub_st = None
        self._patrol_bounds_probe = self._patrol_return_side = self._patrol_return_goal = None
        self._patrol_role_recheck_until = None
        self._logged_group_player_status = None
        self._group_last_owner_uncertain = float("-inf")
        self._last_symmetric_submission_at = None
        self._symmetric_evidence = self._SymmetricEvidence()
        self.wp_i = 0
        self.kill_samples.clear(); self.max_dur = self.attack_max_dur
        self._climb_fail_count = 0; self._jump_fail_count = 0; self._climb_jump_t = 0; self._climb_success_t = None; self._climb_t0 = 0

        self._road_attack = False; self._road_attack_round = 0; self._road_attack_cd = 0.0; self._pre_attack_sub_st = None; self._cur_attack_key = self.akey
        self._road_attack_switch = False
        self._stuck_last_x = None; self._stuck_phase = "none"
        self._stuck_jump_count = 0; self._stuck_down_jump_count = 0
        self._vert_phase = None; self._flash_start_y = None; self._downjump_attempts = 0
        self._flash_attempts = 0
        self._started_at = time.monotonic()
        # ★ 拟人化（第二类·一局固定）：每次会话开始抽一套超时/阈值，整局用同一套。
        self._humanize_session_timings()
        # ★ 拟人化（第一类·每次动作重抽）：点开始后 3~7 秒才启动巡航（原来固定 4 秒）
        self._start_delay_sec = random.uniform(3.0, 7.0)
        self._start_delay_t0 = time.monotonic()
        self._nav_t0 = 0; self._last_y = None; self._y_unchanged_t = None
        # C3修复：启动时全面重置所有运行时状态，防止上次异常终止的残留
        self._jkey_pressed = False; self._jkey_press_t = 0; self._climb_cp = None
        self._climb_tgt_layer = None; self._climb_cur_layer = None; self._climb_last_y = None
        self._jd_phase = 0; self._jd_phase_t = None
        self._jump_start_y = None; self._jump_retry_t0 = None
        self._jp_seq = None
        self._jp_keep = ""
        self._jp_done_t = 0.0
        self._jp_dir_cd_t = 0.0
        self._buff_cast_until = 0
        # 拟人化状态重置
        _n = time.monotonic()
        self._idle_until = 0.0
        self._next_idle_t = _n + Human.next_idle_gap()
        self._rest_until = 0.0
        self._session_end_t = _n + Human.session_len()
        self._attack_first_tap_t = 0.0
        self._next_atk_tap_t = 0.0
        self._attack_jump_until = 0.0
        self._stand_attack_jump_until = 0.0
        self._move_dir = None
        self._move_switch_until = 0.0
        self._blind_move_t = None
        self._dir_watch = None
        self._tgt_repick_after = 0.0
        self._smart_active = False; self._smart_target_x = None; self._smart_missed = 0; self._smart_tap_t = 0.0; self._smart_face_dir = None
        self._smart_role_wait_deadline = None
        self._reset_group_attack_debounce()
        self._smart_reset_turn(reason="session_reset")
        self._smart_verified_turn = None
        self._normal_turn_attack_until = 0.0
        self._normal_turn_recheck = None
        self._normal_next_single_attack_at = 0.0
        self._smart_turn_retry_at.clear()
        self._smart_turn_next_press_at.clear()
        self._directional_wait_log_at.clear()
        self._reset_route_recovery()
        self._hp_attack_until = 0.0
        self._last_dash_t = 0; self._next_dash_time = 0
        self.kt = None; self.attack_phase = 0; self.attack_dir = None
        self._phase_min_dur = 1.0
        self.last = None; self.lost_t = None; self.tgt = None
        # ★ 站桩模式：开局就**固定站桩点**（不进巡航、不随机换点），并清空闸门窗口
        self._stand_atk_hold = None; self._stand_atk_hold_t = 0.0
        self._stand_tap_t = 0.0
        self._stand_recenter_dir = None; self._stand_recenter_start_t = 0.0
        self._stand_recenter_hold = 0.10
        self._stand_next_recenter_t = 0.0; self._stand_centered_t = 0.0
        self._stand_layerwarn_t = 0.0; self._stand_repick_warn_t = 0.0
        try:
            self.kc._stand_gate.refresh_keys()
            self.kc._stand_gate.enabled = bool(self.stand_mode)
            self.kc._stand_gate.reset()
        except Exception:
            pass
        if getattr(self, "stand_mode", False):
            self._pick_stand_target()
        # 修复：使用加锁方法替代直接访问 _delayed，防止与写线程冲突
        self.kc.clear_delayed()
        _now = time.monotonic()
        for _b in self.buffs:
            _b["next_time"] = _now + 3.0
        self.log("▶ 挂机开始")
        self.log(f"   航点: {self.wps}" if self.wps else "   智能打怪：无巡航点，原地等待目标")
        if self.kc.hwnd:
            force_foreground(self.kc.hwnd)
            self.log("   🔄 已强制游戏窗口切到前台")
        self.start_detection_thread()
        return True  # 问题3修复：启动成功

    def stop(self):
        now = time.monotonic()
        self._finish_role_loss(now, self._vision_player(), "stopped")
        self._finish_combat_wait(now, "stopped")
        self._combat_review_role = self._combat_review_position = None
        self._combat_review_projection = None
        self._combat_review_health = self._combat_review_last_hp_drop = self._combat_review_turn_proof = None
        self.run = False; self.st = self.IDLE; self.sub_st = None
        self._smart_active = False; self._smart_target_x = None
        self._smart_role_wait_deadline = None
        self._reset_group_attack_debounce()
        self._jp_seq = None
        self._jp_keep = ""
        self._attack_jump_until = 0.0
        self._stand_attack_jump_until = 0.0
        self._smart_reset_turn(reason="stopped")
        self._smart_verified_turn = None
        self._reset_route_recovery()
        self._hp_attack_until = 0.0
        try:
            self.kc.release_all()
        except Exception:
            pass
        try:
            self.stop_detection_thread()
        except Exception:
            pass
        try:
            self.log("⏹ 停止")
        except Exception:
            print("[WARN] stop log failed")

    def _pick_stand_target(self, only_layer=None):
        """★ 站桩模式：定一次站桩点 —— **绝不随机换点**，定完就永久固定。

        与 `_pick_next_target` 的区别（这是"站桩不启动巡航"的关键）：
          · `_pick_next_target`：随机候选、排除上一层、爬绳冷却过滤、到不了就换点……
            那整套是**巡航**的逻辑，站桩一律不用；
          · 本函数：只在**必须有一个站桩点**时挑一次，规则固定且确定：
              ① 优先挑"离角色现在这一层最近"的层里的点（尽量不用跨层，能站住就行）；
              ② 同层里挑"离角色水平距离最近"的那个点（少走一点，就少一点走出边缘的机会）；
              ③ 完全没有坐标信息时退化为"用户配置里的第一个点"（确定性，不随机）。
        调用时机：`start()`（开跑时）与 `_pick_next_target` 在站桩下被拒时的兜底。
        """
        try:
            if not self.wps:
                return
            if self.tgt is not None:
                return                    # 已经有站桩点了：不重选（站桩点固定）
            pts = list(self.wps)
            # ③ 没有可信坐标 -> 确定性取第一个点
            if not self.last:
                self.tgt = pts[0]
                try:
                    self.wp_i = self.wps.index(pts[0])
                except ValueError:
                    self.wp_i = 0
                self.log("🧍 站桩模式：已固定站桩点 %s（无坐标信息，取配置里的第一个点）" % (self.tgt,))
                return
            x, y = float(self.last[0]), float(self.last[1])
            cur_layer = self._layer_of(y)
            # ① 离当前层最近的那一层里的点
            best_layer = min((self._layer_of(wp[1]) for wp in pts),
                             key=lambda L: abs(L - cur_layer))
            cands = [wp for wp in pts if self._layer_of(wp[1]) == best_layer] or pts
            # ② 同层里水平最近的那个
            self.tgt = min(cands, key=lambda wp: abs(float(wp[0]) - x))
            try:
                self.wp_i = self.wps.index(self.tgt)
            except ValueError:
                self.wp_i = 0
            self.log("🧍 站桩模式：已固定站桩点 %s（L%d，离角色水平 %.0fpx）"
                     % (self.tgt, best_layer + 1, abs(float(self.tgt[0]) - x)))
        except Exception as e:
            try:
                self.log("⚠️ 站桩点选取异常：%r" % (e,))
            except Exception:
                pass

    def _mark_recorded_arrival(self, x, y, target, *, horizontal=False):
        if not getattr(self, "_recorded_route", False):
            return
        floor = self._layer_of(target[1])
        if self._layer_of(y) != floor:
            return
        if horizontal:
            if abs(x - target[0]) > self.ARRIVE_X_THRESHOLD:
                return
        elif not self._arrive_box_ok(x, y, target):
            return
        if self._recorded_floor != floor:
            self._recorded_floor = floor
            self._recorded_visited.clear()
        self._recorded_visited.add(tuple(target))

    def _recorded_target(self, candidates, by_layer, current):
        local = [pair for pair in candidates if self._layer_of(pair[1][1]) == current]
        other = [pair for pair in candidates if self._layer_of(pair[1][1]) != current]
        visited = self._recorded_visited if self._recorded_floor == current else set()
        remaining = [pair for pair in local if tuple(pair[1]) not in visited]
        completed = current in by_layer and all(tuple(point) in visited for _, point in by_layer[current])
        if completed and other:
            forward = [pair for pair in other
                       if (self._layer_of(pair[1][1]) - current) * self._recorded_direction > 0]
            if not forward:
                self._recorded_direction *= -1
                forward = other
            next_layer = min((self._layer_of(pair[1][1]) for pair in forward),
                             key=lambda layer: abs(layer - current))
            points = [pair for pair in forward if self._layer_of(pair[1][1]) == next_layer]
        else:
            points = remaining or local or candidates
        if (self.map_cfg or {}).get("ordered_waypoints") is True:
            return min(points, key=lambda pair: pair[0] * self._recorded_direction)
        x = self.last[0] if self.last else points[0][1][0]
        return min(points, key=lambda pair: (abs(pair[1][0] - x), pair[0]))

    def _pick_next_target(self, only_layer=None):
        if not self.wps: return
        # ★★ 站桩模式：**绝不换点**（用户要求：站桩不启动巡航）。
        #   换点 = 换一个可能在上层/更远的站桩点 -> 接下来就是一路走过去（走出平台边缘）。
        #   站桩点在人进站桩/点开始时定好一次，之后永久固定（`_pick_stand_target`）。
        #   注意这里是**入口级结构性拦截**，不是在调用点加 if：所有
        #   `_pick_next_target()` 的调用方（巡航超时/看门狗/防卡死/下跳失败/攻击结算/
        #   反击…）在站桩下要么不可达，要么打到这里被挡住。
        if getattr(self, "stand_mode", False):
            if self.tgt is not None:
                _now_p = time.monotonic()
                if _now_p - getattr(self, "_stand_repick_warn_t", 0.0) > 10.0:
                    self._stand_repick_warn_t = _now_p
                    self.log("⛔ 站桩闸门：拒绝换巡航点（站桩模式下站桩点固定，不启动巡航）")
                return
            # 还没有站桩点（刚进站桩）-> 只做一次"定站桩点"，不走巡航那套随机候选逻辑
            self._pick_stand_target()
            return
        # ★ 换了新目标 = 新的一次计划：清掉"防卡死打断爬绳、下次重进要续爬计时"的标记，
        #   免得旧标记让下一次爬绳沿用上一次的 _climb_t0（可能一进去就判超时）。
        self._climb_resume_pending = False
        wps_by_layer = {}
        for i, wp in enumerate(self.wps):
            ly = self._layer_of(wp[1])
            wps_by_layer.setdefault(ly, []).append((i, wp))
        all_layers = sorted(wps_by_layer.keys())
        if not all_layers:
            return
        # 2026-10-08(用户要求): 层号发生变化(爬上来/跳下去/掉下去) -> 起爬绳冷却
        try:
            _ly_now = self._layer_of(self.last[1]) if self.last else None
            _ly_prev = getattr(self, "_cd_last_layer", None)
            if (_ly_now is not None and _ly_prev is not None and _ly_now != _ly_prev
                    and getattr(self, "rope_cd_on", False)):
                self._rope_cd_until = time.monotonic() + float(getattr(self, "rope_cd_sec", 6.0) or 6.0)
            if _ly_now is not None:
                self._cd_last_layer = _ly_now
        except Exception:
            pass
        prev_tgt = self.tgt
        if only_layer is not None:
            candidates = wps_by_layer.get(only_layer, [])
            if not candidates:
                candidates = list(enumerate(self.wps))
        else:
            cur_layer = 0
            if self.last:
                cur_layer = self._layer_of(self.last[1])
            cur_layer = max(min(cur_layer, max(all_layers)), min(all_layers))
            # ★★ 2026-10-06（用户要求）：随机点位时在**所有巡航点**里随机，
            #   不再限制"只挑本层和上下相邻一层"。
            #   为什么必须放开（用户实测场景）：某张图只有 L1 一个点、L3 一个点，
            #   L2 **完全没有巡航点**（只有 1→2、2→3 两根绳子）。旧逻辑从 L1 出发，
            #   候选层 = {L1}(L2 没点，L3 又不在 ±1 内) -> 候选只有 L1 那一个点，
            #   于是**永远选不到 L3**，人就在 L1 来回走，三层的点白设。
            #   放开后 random.choice 覆盖所有层；下面几道保险照旧生效：
            #     爬绳冷却 / "从本层到不了的层"过滤 / 不选上一个目标 / 不马上折返来时的层。
            candidates = []
            for _ly in all_layers:
                candidates.extend(wps_by_layer[_ly])
            if not candidates:
                nearest = min(all_layers, key=lambda l: abs(l - cur_layer))
                candidates = wps_by_layer[nearest]

        # ★★ 2026-10-08（用户要求：爬绳冷却 + 下跳也生效）：
        #   刚爬绳成功 / 刚下跳成功后的 N 秒内，**只随机本层的点位** ——
        #   哪怕本层只有一个点，也就在那一个点上不断循环到达；
        #   本层一个点都没有时：**保持当前目标不动**（同样不换层）。
        try:
            _cd_left = float(getattr(self, "_rope_cd_until", 0.0) or 0.0) - time.monotonic()
            if getattr(self, "rope_cd_on", False) and _cd_left > 0:
                _cur_cd = self._layer_of(self.last[1]) if self.last else None
                if _cur_cd is not None:
                    _same_cd = list(wps_by_layer.get(_cur_cd) or [])
                    if _same_cd:
                        candidates = _same_cd
                    elif self.tgt is not None:
                        return
        except Exception:
            pass

        # ★★ C 修复：排除"从人现在所在的层**根本到不了**的层"的候选点。
        #    为什么要排（现象）：地图中间层没有爬绳点时，选到顶层目标 -> 人走到本层爬绳点
        #    发现没有绳子 -> _cruise 打 "⚠️ 第N层无爬绳点且不支持闪现，切换巡航点" 当帧重选，
        #    顶层永远到不了、这条警告还一直刷（用户地图实测 6 次 / 120 秒，不卡死但白跑）。
        #    依据：_reachable_layers_from()（本层有没有爬绳点 / 支不支持闪现，见该方法注释）。
        #    边界：
        #      · 只有"人现在在哪一层"可信（self.last 有值）时才过滤，否则一行都不改；
        #      · 过滤后一个候选都不剩（含"只有 1 个候选且不可达"）-> **退化回原候选**，
        #        只打一条节流警告（绝不把人卡在原地）；
        #      · 过滤后仍有候选 -> 静默生效（不再刷警告）。
        try:
            _cur_for_reach = self._layer_of(self.last[1]) if self.last else None
            if _cur_for_reach is not None and candidates:
                _reach = self._reachable_layers_from(_cur_for_reach)
                if _reach:
                    _keep3 = [(i, wp) for i, wp in candidates
                              if self._layer_of(wp[1]) in _reach]
                    if _keep3:
                        candidates = _keep3
                    else:
                        _now_u = time.monotonic()
                        if _now_u - getattr(self, "_unreach_warn_t", 0.0) > 10.0:
                            self._unreach_warn_t = _now_u
                            self.log("⚠️ 当前第%d层的候选点位都在到不了的层（本层缺爬绳点/"
                                     "不支持闪现），先按原计划前往" % (int(_cur_for_reach) + 1))
        except Exception:
            pass

        if prev_tgt and len(candidates) > 1 and (self.map_cfg or {}).get("ordered_waypoints") is not True:
            filtered = [(i, wp) for i, wp in candidates if wp != prev_tgt]
            if filtered:
                candidates = filtered
        # ★★ 不要"刚上来就立刻又下去"（用户实测：到了 2 层，目标却立刻变成 1 层，
        #    于是马上掉头下跳；每层只有 1 个点位时会在层与层之间来回跳，看着就是
        #    "巡航点变来变去"）。
        #    做法：把"上一个目标是从哪一层来的"记下来，选新点时若还有别的层的候选，
        #    就把那一层排除掉 —— 相当于"继续往上/继续往下"，不再原地掉头。
        #    例（3 层各 1 点）：1层 -> 2层 -> 3层 -> 2层 -> 1层 -> ... 一条顺路线。
        # ★★ B 修复：这条排除只在 `_from` **不是人当前所在的层**时才做。
        #    本意是"不要马上又跑回刚才来的那一层"；但 `_from` 记的是**上一次选点时人在哪一层**，
        #    人现在还站在那一层上时（_from == 当前层），这条过滤就变成"**不许选本层的点**"，
        #    把人从本层往外逼 -> 多航点地图上表现为"刚上一层又原路下来"。
        #    仿真探针实测（改前）：宽层距地图 9 次掉头，24 次向下换点里 10 次由它造成；
        #    "中间层缺爬绳点"的地图 14/14 全部由它造成。
        #    所以：`_from == 当前层` 时**不做**这个排除（本层候选照常参与随机选择）；
        #    `_from != 当前层`（人已经换层了）以及拿不到可信坐标时，语义与改前完全一致。
        _from = getattr(self, "_tgt_from_layer", None)
        _cur_now = None
        try:
            if self.last:
                _cur_now = self._layer_of(self.last[1])
        except Exception:
            _cur_now = None
        recorded = getattr(self, "_recorded_route", False)
        if not recorded and _from is not None and len(candidates) > 1 and _from != _cur_now:
            _keep2 = [(i, wp) for i, wp in candidates if self._layer_of(wp[1]) != _from]
            if _keep2:
                candidates = _keep2
        if recorded:
            current = _cur_now if _cur_now is not None else self._recorded_floor
            current = min(all_layers) if current is None else current
            new_i, self.tgt = self._recorded_target(candidates, wps_by_layer, current)
        else:
            new_i, self.tgt = random.choice(candidates)
        self.wp_i = new_i
        # 记下"这次是从哪一层出发的"：下一个目标不该又跑回这一层
        # ★ Bug③ 修复：self.last 为空（反向看门狗刚丢弃可疑坐标）时**保留**上一次记住的层。
        #   原写法 `... if self.last else None` 会把它清成 None，于是"刚爬上一层、目标却
        #   立刻选回下一层"的防掉头保护（上面 _from 那一段）整段失效 —— 180 秒里
        #   7~14 次"刚上 2 层就选 1 层目标又跳下去"。
        try:
            if self.last:
                self._tgt_from_layer = self._layer_of(self.last[1])
        except Exception:
            pass
        tgt_layer = self._layer_of(self.tgt[1])
        # 只有"真的换了目标"才打日志：地图只有1个点时，到达后会立刻重选到同一个点，
        # 原来会每秒刷十几条
        if getattr(self, "_last_tgt_logged", None) != self.tgt:
            self._last_tgt_logged = self.tgt
        self.log(f"🎯 新目标航点 [{self.wp_i}] (L{tgt_layer}): {self.tgt}")

    def _get_layer_climb_points(self, current_layer):
        if not self.layers or current_layer < 0 or current_layer >= len(self.layers):
            return []
        return self.layers[current_layer].get("climb_points", [])

    def _can_climb_up_from(self, layer_idx):
        """从第 layer_idx 层**往上走一层**可不可行（只看地图已有数据，不发明新条件）。

        判据（和 _cruise 向上分支用的是同一份数据）：
          · 本层有爬绳点（self.layers[i]["climb_points"] 非空）-> 能爬绳上去
            （_cruise 就是调 _pick_active_climb_point(x, tgt, cur)，它读的正是这一项）；
          · 或本层开了闪现跨层（i ∈ flash_edges）且当前移动方式是"闪现" -> 能闪上去
            （_cruise 向上分支的第一条判断就是 `cur_layer in self.flash_edges and
              self.fast_move and self.move_type == "闪现"`）。
        两个都不满足时 _cruise 会打 "⚠️ 第N层无爬绳点且不支持闪现，切换巡航点" 并当帧重选。
        """
        try:
            if not self.layers or layer_idx < 0 or layer_idx >= len(self.layers):
                return False
            if self.layers[layer_idx].get("climb_points") or []:
                return True
            if layer_idx in (getattr(self, "flash_edges", None) or set()) \
                    and getattr(self, "fast_move", False) \
                    and str(getattr(self, "move_type", "")) == "闪现":
                return True
            return False
        except Exception:
            return False

    def _reachable_layers_from(self, cur_layer):
        """从 cur_layer 出发、只用**层间移动**能到达的层号集合（含自身）。

        · 向上 i -> i+1：需要 _can_climb_up_from(i)；
        · 向下 i -> i-1：**永远可以** —— 下跳不需要任何地图数据（代码里下跳也没有任何
          "这一层下面没平台"这类判断），所以不设门槛。
        异常/数据不全时返回 None：调用方必须退化成原逻辑（算不出来就什么都别过滤，
        绝不因为判断不出来把人卡在原地）。
        """
        try:
            if not self.layers:
                return None
            n = len(self.layers)
            if cur_layer is None or not (0 <= int(cur_layer) < n):
                return None
            cur = int(cur_layer)
            seen = {cur}
            stack = [cur]
            while stack:
                i = stack.pop()
                if i + 1 < n and (i + 1) not in seen and self._can_climb_up_from(i):
                    seen.add(i + 1); stack.append(i + 1)
                if i - 1 >= 0 and (i - 1) not in seen:
                    seen.add(i - 1); stack.append(i - 1)
            return seen
        except Exception:
            return None

    def _pick_active_climb_point(self, x, target_layer, cur_layer=None):
        # 如果没传cur_layer，按逻辑应该是上一层，这里统一用cur_layer
        if cur_layer is None:
            current_layer = target_layer - 1
        else:
            current_layer = cur_layer
        
        # 防御：层数越界直接返回空
        if current_layer < 0 or current_layer >= len(self.layers):
            return None
            
        pts = self._get_layer_climb_points(current_layer)
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0]
        # 水平距离最近
        pts_sorted = sorted(pts, key=lambda p: abs(p[0] - x))
        return pts_sorted[0]

    def update(self):
        """★ 每 tick 的唯一入口：**站桩闸门在这里收尾**（每个分支、包括提前返回都会经过）。

        为什么改成"包一层"而不是在图里每个 return 前插一句：
          `_update_impl` 里有 4 个提前返回（未运行 / 画面过期 / buff / 启动延迟），
          原来只在末尾收尾的话，站桩下走到这些分支就绕过了闸门。
          现在收尾只写一次，**结构上不可能漏**（以后再加提前返回也自动被覆盖）。
        """
        last_cast = self._last_symmetric_submission_at
        trace_directions = last_cast is not None and self.run and 0 <= time.monotonic() - last_cast <= 2.0
        directions = [] if trace_directions else None
        if trace_directions:
            self.kc._group_direction_trace = directions
        try:
            self._combat_review_wait_hint = None, None
            result = self._update_impl()
            if self.run and self.vision_enabled:
                self._review_combat_wait(result)
            if directions:
                player = self._vision_player()
                mobs = (self._group_mobs_in_box(player.bbox)
                        if self._combat_player_status(player) == "confirmed" else None)
                count = len(mobs) if mobs is not None else None
                reason = result.get("event") or self.sub_st or self.st
                for key, action, submitted_at in directions:
                    since_cast = round((submitted_at - last_cast) * 1_000)
                    self._log_combat_sample(f"提交方向键 key={key} action={action} reason={reason} "
                                            f"after_s_ms={since_cast}", player, count)
            return result
        finally:
            if trace_directions:
                self.kc._group_direction_trace = None
            try:
                self._stand_gate_ref().tick()
                self.kc.tick_flush()      # 把闸门的强制抬起立刻派发出去
            except Exception:
                pass

    def _update_impl(self):
        dot_ok, dot_pos, dot_conf, dot_img = (False, None, 0.0, None)
        kill_detected = False
        hp_result = -1
        mp_result = -1
        if self._detection_thread is not None and self._detection_thread.is_alive():
            (dot_ok, dot_pos, dot_conf, dot_img,
             kill_detected, hp_result, mp_result, self._dot_sample_at) = self._detection_thread.get_all_results(with_dot_time=True)
            observe_health = getattr(self._detection_thread, "health_observation", None)
            if self.run and observe_health is not None:
                self._review_health(observe_health())
        else:
            # 线程未运行时只做最轻量的黄点检测，击杀/血蓝等线程恢复
            try:
                self._dot_sample_at = time.monotonic()
                dot_ok, dot_pos, dot_conf, dot_img = self.dot.detect()
            except Exception:
                dot_ok, dot_pos, dot_conf, dot_img = False, None, 0.0, None
            kill_detected = False
            hp_result = -1
            mp_result = -1

        self._dot_confidence = dot_conf if dot_ok else 0.0
        res = {"state": self.st, "sub_state": self.sub_st,
               "position": self.last, "target": self.tgt,
               "found": dot_ok, "confidence": dot_conf, "minimap_img": dot_img,
               "attack_elapsed": 0.0, "kill_times": list(self.kill_samples),
               "adaptive_duration": self.max_dur, "event": None, "keys": [],
               "hp": hp_result, "mp": mp_result}
        if not self.run: return res
        # 双机安全门：流冻结/断线时不沿用上一坐标继续盲走。
        try:
            _age=self.dot.cap.frame_source_age()
            if _age is not None and _age>float(getattr(self,"FRAME_STALE_MAX",1.0)):
                # ★★ 2026-10-31（代码审查 B2）：这里原来**只松左右键**，爬绳的 up、
                #   攻击、蓄力这些按住键不会松 —— 双机断流 1 秒以上时，角色可能一直
                #   向上爬 / 一直挥，等画面回来位置已经漂了。断流就该"手全撒开"。
                try:
                    self.kc.release_all()
                except Exception:
                    self.kc.release("left"); self.kc.release("right")
                self.lost_t=time.monotonic(); self._blind_move_t=None
                if not getattr(self,"_stale_logged",False):
                    self._stale_logged=True; self.log("⚠️ 双机画面已过期 %.1fs，暂停移动，等待最新画面" % _age)
                res["event"]="vision_stale"; self.kc.tick_flush(); return res
            if getattr(self,"_stale_logged",False): self.log("✅ 双机画面恢复，新鲜帧已重新到达")
            self._stale_logged=False
        except Exception: pass

        if dot_ok and dot_pos:
            self.last, self.lost_t = dot_pos, None
            self._blind_move_t = None
        elif self.lost_t is None:
            self.lost_t = time.monotonic()
            self._blind_move_t = time.monotonic()  # 开始盲走的时刻

        self._check_buffs()
        if time.monotonic() < self._buff_cast_until:
            # 加Buff期间状态机主动停手，这段时间绝不能计入防卡死“3秒未移动”，
            # 否则Buff结束第一帧会因计时跨度过期而立刻误跳防卡死（表现为周期性愣住后乱跳）
            self._stuck_last_x = None
            self._stuck_last_y = None
            self.kc.tick_flush()  # 仍要flush，让错峰的Buff按键按时发出
            res["event"] = "buff_cast"
            return res
        # ===== [已停用·预留休息点机制] 拟人作息：连续挂机到点则随机休息几分钟 =====
        # 后续增加“休息点”机制时，取消下面这段注释并改为“到达休息点才休息”即可复用
        # _now = time.monotonic()
        # if self._session_end_t and _now >= self._session_end_t and self._rest_until <= _now:
        #     self._rest_until = _now + Human.rest_dur()
        #     self._session_end_t = self._rest_until + Human.session_len()
        #     self.kc.release_all()
        #     self.log(f"☕ 拟人休息{self._rest_until-_now:.0f}秒，模拟短暂离开")
        # if _now < self._rest_until:
        #     self._stuck_last_x = None; self._stuck_last_y = None  # 休息不计入防卡死
        #     self.kc.release("left"); self.kc.release("right")
        #     self.kc.tick_flush()
        #     res["event"] = "human_rest"
        #     return res
        # ===== [预留段结束] =====
        try:
            if self.wps and self._jump_point_step():
                res["event"] = "jump_point"
                return res
        except Exception as exc:
            print("[WARN] 跳跃点异常:", exc)
        # 站桩离开点位时先恢复巡航，纵向动作仍由原状态推进。
        try:
            if (self.wps and getattr(self, "stand_mode", False)
                    and not getattr(self, "_stand_in_point", True)):
                # ★ 同上：纵向动作（爬绳/纵向对齐/下跳）进行中一律不干预，
                #   否则会把正在进行的爬绳打断（用户实测"爬绳以后马上不动"）。
                _busy2 = (getattr(self, "sub_st", None)
                          in (getattr(self, "NAV_CLIMBING", "climbing"),
                              getattr(self, "NAV_VERT_ALIGN", "vert_align"),
                              getattr(self, "NAV_JUMP_DOWN", "jump_down")))
                if not _busy2:
                    if self.st != self.CRUISE:
                        self.st = self.CRUISE
                    if getattr(self, "sub_st", None) != self.NAV_HORIZ:
                        self._enter_nav_horiz()
        except Exception:
            pass
        if self.st == self.START_DELAY:
            # ★ 拟人化（第一类·每次开始重抽）：延迟时长在 start() 记 _start_delay_t0 时抽好，
            #   这里只读存下来的值比较，绝不每帧抽（否则延迟结束时刻会一直抖动）
            if time.monotonic() - self._start_delay_t0 >= self._start_delay_sec:
                if self.wps:
                    _min_layer = min(self._layer_of(wp[1]) for wp in self.wps)
                    self._pick_next_target(only_layer=_min_layer)
                    self.st = self.CRUISE
                    self._enter_nav_horiz()
                    self.log("🚀 启动延迟结束，开始巡航")
                else:
                    self.st = self.CRUISE
                    self.log("🚀 启动延迟结束，开始智能打怪")
            # 启动延迟阶段角色本就不动，同样冻结防卡死基准
            self._stuck_last_x = None
            self._stuck_last_y = None
            self.kc.tick_flush()
            return res
        if not self.wps:
            res.update(self._smart_without_route())
        elif self.st == self.CRUISE:
            # ★★ 2026-10-06（用户方案，替换掉我之前那一堆阈值打补丁）：
            #   小地图"黄点"画在角色身上（≈中心），而地图里的巡航点/爬绳点/绳顶绳底
            #   都是**平台（脚底）**位置 —— 两个坐标系差固定几个像素。
            #   结果：到点判据、判层分界、爬绳到顶判据统统被这个偏移骗（用户地图 3 实测
            #   偏低 4px -> 爬到顶了还判"没到"，在绳顶原地起跳直到兜底）。
            #   正确做法：在**读坐标的唯一入口**把偏移补掉，后面所有比较就都在同一套
            #   "脚底坐标"里做了。值来自 config.json 的 player_feet_offset_px（默认 4，0=不补）。
            # ★★★ 2026-10-08（用户要求）：**删掉脚底补偿** —— 编辑器取的值多少就认多少，
            #   主程序不再对黄点坐标做任何加减。原来这里按 player_feet_offset_px 减了几像素，
            #   导致爬绳窗口/到点判据全都对不上（实测"比绳底高 3px、进不了 ±2 窗口"）。
            #   那个配置键保留仅为兼容老配置，**已不再使用**。
            res.update(self._cruise(dot_ok, dot_pos))
        elif self.st == self.ATTACK:
            res.update(self._atk(kill_detected))

        self.kc.tick_flush()
        # ★ 站桩动作闸门的收尾在 update() 包装层里统一做（见 update() 的注释），
        #   这里只保持原样刷新一次按键快照。
        res["keys"] = self.kc.get_pressed()
        return res

    def _stand_direction_attack(self, r):
        """站桩 + 不识别怪物：站着不动，朝界面设定的方向**一直放技能**（间隔随机）。

        ★★★ 2026-10-12 用户要求重做（老实现有真问题，已用探针复现）：
          老实现每帧拿 face 比对朝向，不对就按住方向键 0.2~0.4 秒"转身"——
          关掉识别时 face 不可靠（站着不动时它退回"上次朝向/正按着的键"），
          于是**每帧都在按方向键**：人越走越偏、小平台上直接掉下去；
          而且转身那条分支在放技能之前就 return 了 -> 表现就是"站着不打怪"。

        现在的规则（用户原话）：
          · 方向只认界面选的「只打左边 / 只打右边」（已删掉"左右随机"选项）；
          · **进入点位那一下点按一次方向键**确认朝向，之后**绝不再碰任何方向键**；
          · 只要人在点位里就一直打怪（技能间隔随机 0.7~1.1 秒）；
          · 药水照常（StandGate 已放行实时读到的 hp_key/mp_key）；
          · 出了点位由 _cruise 把 _stand_in_point 置 False 并复位 _stand_dir_tapped，
            下次再进来才会再点按一次朝向。
        """
        now = time.monotonic()
        # 方向只认「只打左边 / 只打右边」
        _dir = str(getattr(self, "stand_attack_dir", "left") or "left").strip().lower()
        d = "right" if _dir == "right" else "left"

        # ① 进点位那一下：点按一次对应方向键（每次进点位只点一次，绝不反复按）
        if not getattr(self, "_stand_dir_tapped", False):
            self._stand_dir_tapped = True
            try:
                self.kc.tap(d)
                self._stand_atk_t = now + random.uniform(0.25, 0.45)
                self._stand_tap_logged_t = now
                self.log("🧍 站桩（不识别）：已到点，点按一次【%s】确认朝向，之后站着一直打"
                         % ("右" if d == "right" else "左"))
            except Exception as _e:
                self.log("⚠️ 站桩点按朝向失败：%r" % (_e,))
            r["event"] = "stand_tap_dir"
            return r

        # ② ★★★ 2026-10-13（用户要求）：**防攻击无效化的微动** ——
        #   长时间站着不动，游戏会判攻击无效；这里每隔 stand_jiggle_sec 秒
        #   做一次「左→右→左 / 右→左→右」的短点按（净位移≈0、回原地、朝向不变）。
        if self._stand_jiggle_tick(now, d, r):
            return r

        # ③ 人在点位里：一直放技能（随机间隔），**平时不碰方向键**（只有微动那三下）
        if now >= getattr(self, "_stand_atk_t", 0.0):
            try:
                self._pick_attack_key()
            except Exception:
                pass
            delay = None
            try:
                delay = self._tap_attack(self._cur_attack_key or "ctrl")
                if delay is not None:
                    self._stand_attack_jump_until = now + max(0.65, delay + 0.20)
            except Exception:
                pass
            self._stand_atk_t = now + (delay or 0.0) + random.uniform(0.7, 1.1)
            r["event"] = "stand_attack"
        else:
            r["event"] = "stand_keep_attacking"
        return r
    # ★ 2026-10-13（用户实测）：微动前"停手等施法动画"的时长（秒）。
    #   技能施法动画一般 0.6~1.0 秒，这里取 0.85~1.15，保证动作彻底放完再按方向键。
    STAND_JIGGLE_PREWAIT_MIN = 0.85
    STAND_JIGGLE_PREWAIT_MAX = 1.15

    def _stand_jiggle_tick(self, now, d, r):
        """站桩微动（防游戏判定攻击无效化）。返回 True = 这一帧正在微动。

        ★★★ 2026-10-17（用户要求）：微动流程改成**中间插 2 次攻击技能**。
          攻击方向=左：右 -> 等 0.5 秒 -> 技能 x2（间隔 0.5~0.7 秒）-> 左（复位朝向）
          攻击方向=右：左 -> 同上 -> 右
          意义（用户原话）：多一次"向反方向释放技能"，然后再复位朝向，
          这样长时间站桩既不会判攻击无效、朝向也始终回到攻击方向。
          ★ 技能**必须用键位设置里的攻击键**（cfg["attack"] -> _cur_attack_key），
            绝不写死某个键。
          触发间隔由界面「防无效化 每 [N] 秒动一次」控制（默认 100 秒）。
        """
        try:
            if not bool(getattr(self, "stand_jiggle_on", True)):
                return False
            _sec = float(getattr(self, "stand_jiggle_sec", 100.0) or 0.0)
            if _sec <= 0:
                return False
        except Exception:
            return False
        try:
            _ph = int(getattr(self, "_stand_jiggle_phase", -1))
            # ★ 注意：必须是 == -1（只表示"没在做"）；写成 < 0 会把 -2（准备等待）
            #   也吞进来，于是每帧都重置等待时长 -> 永远进不了点按（实测抓到）。
            if _ph == -1:
                _t = float(getattr(self, "_stand_jiggle_t", 0.0) or 0.0)
                if _t <= 0.0:
                    self._stand_jiggle_t = now + _sec      # 进点位后先起表
                    return False
                if now < _t:
                    return False
                # ★★★ 2026-10-13（用户实测）：**必须先停下攻击**，等这一下施法动作放完，
                #   否则会一直保持施法动作、方向键按了人也不动（施法动画锁住移动）。
                self._stand_jiggle_phase = -2     # -2 = 准备等待（停手，不放技能也不按方向）
                self._stand_jiggle_wait_until = now + random.uniform(
                    self.STAND_JIGGLE_PREWAIT_MIN, self.STAND_JIGGLE_PREWAIT_MAX)
                self._stand_jiggle_next_t = float(self._stand_jiggle_wait_until)
                self._stand_atk_t = self._stand_jiggle_wait_until + 0.05   # 期间绝不放技能
                r["event"] = "stand_jiggle_wait"
                return True
            if _ph == -2:
                if now < float(getattr(self, "_stand_jiggle_wait_until", 0.0) or 0.0):
                    return True              # 还在等施法动作结束
                _ph = 0
                self._stand_jiggle_phase = 0
                self._stand_jiggle_next_t = now
            if now < float(getattr(self, "_stand_jiggle_next_t", 0.0) or 0.0):
                return True                                # 还没到下一个点按时刻
            # ★★★ 2026-10-17（用户要求）：反方向 -> 等 0.5s -> 技能 x2 -> 复位朝向
            #   技能走键位设置里的攻击键（_cur_attack_key），不写死。
            _other = "right" if d == "left" else "left"
            if _ph == 0:
                # 第一次进入：把这一轮的步骤表算好。
                # ★ 随机延时**只算一次**并存在 self 上 —— 每帧重算会让间隔抖动、
                #   甚至永远等不到"下一个点按时刻"。
                # 每项 = (执行前要等多久, 类型, 参数)
                self._stand_jiggle_seq = [
                    (0.0, "dir", _other),
                    (0.5, "atk", None),
                    (random.uniform(0.5, 0.7), "atk", None),
                    # 技能施法动画会锁住移动（实测 0.6~1.0 秒），最后那下"复位朝向"
                    # 必须等动画放完再按，否则按了人不转向（沿用既有实测值）。
                    (random.uniform(self.STAND_JIGGLE_PREWAIT_MIN,
                                    self.STAND_JIGGLE_PREWAIT_MAX), "dir", d),
                ]
                self._stand_jiggle_next_t = now
            _seq = getattr(self, "_stand_jiggle_seq", None) or []
            if _ph < len(_seq):
                if now < float(getattr(self, "_stand_jiggle_next_t", 0.0) or 0.0):
                    return True                       # 还没到这一步的时刻
                _kind = _seq[_ph][1]
                _arg = _seq[_ph][2]
                if _kind == "atk":
                    try:
                        self._pick_attack_key()        # 读键位设置里的攻击键
                    except Exception:
                        pass
                    try:
                        self.kc.tap(self._cur_attack_key or "ctrl")
                    except Exception:
                        pass
                    _ev = "stand_jiggle_atk_%d" % (_ph + 1)
                else:
                    try:
                        self.kc.tap(_arg)
                    except Exception:
                        pass
                    _ev = "stand_jiggle_dir_%d" % (_ph + 1)
                self._stand_jiggle_phase = _ph + 1
                _nd = _seq[_ph + 1][0] if (_ph + 1) < len(_seq) else 0.0
                self._stand_jiggle_next_t = now + float(_nd or 0.0)
                r["event"] = _ev
                if _ph == 0:
                    self.log("🤏 站桩防无效化微动：%s -> 等 0.5 秒 -> 技能 2 次 -> %s"
                             "（每 %.0f 秒一次）"
                             % ("右" if _other == "right" else "左",
                                "左" if str(d) == "left" else "右", _sec))
                return True
            # 三下做完：人回到原地、朝向还是攻击方向 -> 稍等再放技能
            self._stand_jiggle_phase = -1
            self._stand_jiggle_seq = None          # 这一轮做完，清掉步骤表
            self._stand_jiggle_t = now + _sec
            # ★ 三下走完，多停一会儿让位移落定（人回到原地）再恢复施法
            self._stand_atk_t = now + random.uniform(0.45, 0.75)
            r["event"] = "stand_jiggle_done"
            return True
        except Exception as _e:
            self._stand_jiggle_phase = -1
            try:
                self.log("⚠️ 站桩微动异常：%r（已跳过这一轮）" % (_e,))
            except Exception:
                pass
            return False

    def set_stand_jiggle(self, on=None, sec=None):
        """界面用：设置站桩微动（开关 + 间隔秒数），改完重新起表。"""
        try:
            if on is not None:
                self.stand_jiggle_on = bool(on)
            if sec is not None:
                self.stand_jiggle_sec = max(5.0, min(3600.0, float(sec)))
            self._stand_jiggle_phase = -1
            self._stand_jiggle_t = time.monotonic() + float(self.stand_jiggle_sec or 100.0)
        except Exception:
            pass

    # =================================================================================
    # ★★ 站桩模式：唯一允许位移 = 水平自动回正（只用左右键）—— 共用的小工具
    # =================================================================================
    def _stand_gate_ref(self):
        """取站桩闸门（KeyCtrl 上没有就补一个 —— 只有"绕过 AutoBot.__init__ 构造"的
        测试/仿真代码会遇到这种情况；正常运行一定走 __init__ 里那一句 bind）。"""
        g = getattr(self.kc, "_stand_gate", None)
        if g is None:
            g = StandGate(self)
            try:
                self.kc._stand_gate = g
            except Exception:
                pass
        else:
            g.bind(self)
        return g

    def _stand_at_stand_point(self, dx):
        """站在站桩点的"水平到点"判据：|dx| ≤ RECENTER_STOP_PX。

        ★ 站桩下**只有这一个**水平到点口径（`_stand_hold` 与 `_stand_recenter` 共用），
          绝不再各写一套（旧的 |dx|≤2 与 RECENTER_STOP_PX=4 并存会出现
          "闸门以为到了、_stand_hold 以为没到"的自相矛盾）。
        """
        try:
            return abs(float(dx)) <= float(self.RECENTER_STOP_PX)
        except Exception:
            return False

    def _stand_turn_in_flight(self):
        """★【参数改进 R5】"已经按下、还没到自己抽到的松开时刻"的那一次转身是否在进行。

        为什么需要它：R5 要求"抽到的 0.20~0.40s 真的落地成实际按住时长"。改前有**两条**
        机制会在下一帧就把转身掐断（这正是探针实测"110 次全是 0.200s"的原因）：
          · `_stand_direction_attack` 开头"离点位 > RECENTER_TURN_ALLOW_PX 就不转身"的分支
            会顺手调 `_stand_release_turn_keys()`（转身 0.2s 就能走 ~25px，下一帧必然 >16px）；
          · 回正一旦起一步，就会 `release(另一侧)` 把转身键一起松掉。
        现在这两处都先问一句"转身是不是还没到期"：没到期就让这一次点按走完。
        窗口本身 ≤ `STAND_HOLD_MAX_SEC`(0.46s)，所以"回正为转身让位"最多 0.46s ——
        这是"让 R5 真的落地"的必要代价（报告里量化了）。
        """
        try:
            if not getattr(self, "_stand_atk_hold", None):
                return False
            return time.monotonic() < float(getattr(self, "_stand_atk_hold_t", 0.0) or 0.0)
        except Exception:
            return False

    def _stand_release_turn_keys(self, force=False):
        """放下"转身"那一摊状态：松开转身按着的方向键 + 清掉待松开标记。

        ★★ 绝不能碰"回正在按着的那一侧"（这是仿真实测出来的坑）：
          回正是"hold(方向) + 之后由定时器松开"；如果这里无脑把 left/right 都松掉，
          就会把回正自己刚按下的键立刻抬起来 —— 表现是"回正永远不走"，
          而转身反而在推人（实测：60s 内侧移 1214px、回正 0 位移）。
          所以这里只松"不是回正方向"的那一侧。

        ★ force=False（默认）：**正在进行的转身先让它走完自己抽到的时长**（R5，见
          `_stand_turn_in_flight`）。force=True 只给"必须立刻停手"的场景：
          掉层（不做任何水平动作）/ 没有可信坐标 / 没有目标点。
        """
        try:
            h = getattr(self, "_stand_atk_hold", None)
            _rc = getattr(self, "_stand_recenter_dir", None)
            if h:
                if (not force) and self._stand_turn_in_flight():
                    return
                if h != _rc:
                    self.kc.release(h)
                self._stand_atk_hold = None
                self._stand_atk_hold_t = 0.0
            if _rc:
                self.kc.release("right" if _rc == "left" else "left")
            else:
                self.kc.release("left"); self.kc.release("right")
        except Exception:
            pass

    def _stand_centered(self, dx):
        """已回到死区 -> 记"到位时刻"，供最小驻留（RECENTER_MIN_DWELL）防抖。"""
        if self._stand_at_stand_point(dx):
            if not getattr(self, "_stand_centered_t", 0.0):
                self._stand_centered_t = time.monotonic()
            return True
        self._stand_centered_t = 0.0
        return False

    @staticmethod
    def _stand_ev(r, name):
        r["event"] = name
        return r

    def _recenter_step_px(self):
        """一步回正的**预计位移**（px）—— 只用于"这一步值不值得走"的判断。

        估算口径（写清楚，避免以后有人以为是实测）：位移 ≈ 走路速度 × 按住时长。
        走路速度取 STAND_STEP_SPEED_PX_S（默认 125px/s，**估算值**）。
        """
        try:
            v = float(getattr(self, "STAND_STEP_SPEED_PX_S", 125.0) or 125.0)
            hi = float(getattr(self, "RECENTER_HOLD_MAX", 0.05) or 0.05)
            return max(1.0, v * hi)
        except Exception:
            return 6.0

    # ---------------------------------------------------------------------------------
    # ★★★【参数改进 R6】回正"两档自适应（远快近慢）"—— 档位判定 + 步间隔
    # ---------------------------------------------------------------------------------
    def _recenter_band(self, dx_abs):
        """"远档"/"近档"判定（**带滞回**）。返回 "fast" / "slow"。

        用户 2026 拍板："两档自适应：远快近慢"。为什么必须分档：
          改前只有一档（按住 0.025~0.05s + 间隔 0.18~0.32s），仿真实测 ≈7.7px/s ——
          被怪击退 100px 要约 **13s** 才回到死区，而击退是脚本**唯一管不住**的位移来源，
          这 13s 人就在点位外面（短平台上一次大击退就可能直接掉下去）。
        滞回（RECENTER_FAST_HYST_PX）：
          · |dx| > RECENTER_FAST_BAND_PX(20)   -> 进"远档"
          · |dx| < 20 - 6 = 14                 -> 退回"近档"
          没有滞回，位置在 20px 边界上时会在"一步 10px / 一步 6px"之间反复换档，
          步长与间隔一起抖（用户明确要求"避免在档位边界抖动"）。
        """
        try:
            _fast = float(getattr(self, "RECENTER_FAST_BAND_PX", 20.0) or 20.0)
            _hyst = float(getattr(self, "RECENTER_FAST_HYST_PX", 6.0) or 0.0)
            _cur = getattr(self, "_stand_recenter_band", None)
            if _cur == "fast":
                if abs(float(dx_abs)) < _fast - _hyst:
                    self._stand_recenter_band = "slow"
                    return "slow"
                return "fast"
            if abs(float(dx_abs)) > _fast:
                self._stand_recenter_band = "fast"
                return "fast"
            return "slow"
        except Exception:
            return "slow"

    def _recenter_gap_sec(self):
        """一次回正动作结束后的步间隔（现场抽）：**远档更密**、近档沿用原值 0.18~0.32s。"""
        try:
            if getattr(self, "_stand_recenter_band", None) == "fast":
                lo = float(getattr(self, "RECENTER_FAST_GAP_MIN", 0.040) or 0.0)
                hi = float(getattr(self, "RECENTER_FAST_GAP_MAX", 0.100) or 0.0)
            else:
                lo = float(getattr(self, "RECENTER_GAP_MIN", 0.18) or 0.0)
                hi = float(getattr(self, "RECENTER_GAP_MAX", 0.32) or 0.0)
            if hi < lo:
                lo, hi = hi, lo
            return random.uniform(lo, hi)
        except Exception:
            return 0.25

    def _stand_recenter(self, x, tgt, r):
        """★ 站桩水平自动回正（唯一允许的位移，**只用左右键**）。

        状态机（一行一句，避免"松一下按一下"打架）：
          · 空闲：|dx| ≤ RECENTER_DEADZONE_PX，或者距上次动作太近（最小驻留/间隔）-> 什么都不按
          · 去程：朝站桩点方向 hold(左/右) 并保持
          · 结算（三个条件任一成立就立刻松开）：见下面 ①/②/③

        ★ 返回值语义（很容易写错，所以写清楚）：
            返回 (r, holding) —— holding 表示"**这一帧正按着左右键在回正**"，
            **不是**"已经回正/在死区里"。死区里 holding=False，调用方应当继续去
            放技能/转身（否则会变成"站着发呆不打怪"）。
            用户要求"回正优先于转身"= 只在 holding=True 期间不转身。

        ★★ 为什么"结算"要多两个条件（这是仿真实测出来的两个坑，别删）：
          主循环 tick = 200ms，而回正按住只有 60~130ms —— **一次回正多半只跑了半个 tick**，
          位置要到下一个 tick 才更新。于是：
            坑①（来回横跳）：只看 |dx| ≤ STOP 才停 -> 一步从 +11px 冲过去，下一帧变成
                 -14px，于是反向再冲 —— 角色在点位两侧来回横跳，永远回不到死区
                 （用户明确要求"防抖，避免在点位两侧来回横跳"）。
                 修法：**只在"朝站桩点方向"时继续按**；只要 dx 反号（冲过头了）立刻停。
            坑②（越位）：按住时间固定不管距离 -> 距离远时一次冲过头。
                 修法：按住时长随 |dx| 缩短（近了就用更短的按住），并且 |dx| ≤ STOP 先停。
        """
        now = time.monotonic()
        dx = float(tgt[0]) - float(x)
        holding = getattr(self, "_stand_recenter_dir", None)
        _stop = float(getattr(self, "RECENTER_STOP_PX", 4) or 4)
        _dead = float(getattr(self, "RECENTER_DEADZONE_PX", 8) or 8)
        # ★【R6】人已经在死区里 -> 档位立刻复位成"近档"，**无论下面走哪个分支**
        #   （含 ①"到点"那条提前返回）：远档的步长(≈10px)比死区(8px)大，绝不能带着
        #   远档停在点位附近 —— 否则下一次被推出去就会一步冲过点位。
        if abs(dx) <= _dead:
            self._stand_recenter_band = "slow"

        # ★★ 提前一个 tick 预判（否则一定冲过头，仿真实测 ±25px 来回横跳）：
        #    主循环 tick = 200ms，而"我这一帧决定停"要到**下一个 tick 的物理步**才生效
        #    （中间还有 ~200ms 在走）。所以停的判据必须用"再走一个 tick 会在哪"，
        #    而不是"现在在哪"：predicted_dx = dx - (dx 的每 tick 变化量)。
        _pred = dx
        try:
            _prev_dx = getattr(self, "_stand_dx_prev", None)
            _v = (dx - _prev_dx) if _prev_dx is not None else 0.0
            self._stand_dx_v = _v                                        # 每 tick 的 dx 变化
            # ★★【修站桩·缺口 G-4】预判必须**往前**推一个 tick：_pred = dx + _v。
            #    上一版写的是 `_pred = dx - _v`，而 `_v = dx - prev_dx`，
            #    代入就是 `_pred = prev_dx` —— 那不是"下一个 tick 会在哪"，
            #    而是"上一个 tick 在哪"（方向正好反了）。后果：角色朝站桩点走过来时
            #    |_pred| 比 |dx| 还大，`abs(_pred) <= STOP` 永远晚一步成立 ->
            #    松键晚一拍，多冲 6~25px（正好是"在点位两侧来回横摆"的成因之一）。
            #    这就是同一个注释里写的"predicted_dx = 再走一个 tick 会在哪"的落地。
            _pred = dx + _v
            if abs(_pred) > abs(dx) + 2.0 * _dead:
                _pred = dx                                               # 速度离谱就退回原值
        except Exception:
            _pred = dx
            self._stand_dx_v = 0.0
        self._stand_pred_dx = _pred
        self._stand_dx = dx
        self._stand_dx_prev = dx

        # ① 到点（含预判）-> 立刻松开（正常收敛出口）
        if abs(_pred) <= _stop or abs(dx) <= _stop:
            if holding:
                self.kc.release(holding)
                self._stand_recenter_dir = None
                self._stand_recenter_start_t = 0.0
                self._stand_centered_t = now
                # ★【R6】步间隔按档位抽（远档更密 0.04~0.10s / 近档沿用 0.18~0.32s）
                self._stand_next_recenter_t = now + self._recenter_gap_sec()
            else:
                self._stand_centered_t = now
            return self._stand_ev(r, "stand_centered"), False

        # ② 在按着的时候结算
        if holding:
            _want = ("left" if dx < 0 else "right")
            # ②a 已经冲过头（dx 反号）-> 立刻停（防"两侧来回横跳"）
            if holding != _want:
                self.kc.release(holding)
                self._stand_recenter_dir = None
                self._stand_recenter_start_t = 0.0
                self._stand_centered_t = now
                # ★【R6】步间隔按档位抽（远档更密 0.04~0.10s / 近档沿用 0.18~0.32s）
                self._stand_next_recenter_t = now + self._recenter_gap_sec()
                return self._stand_ev(r, "stand_recenter_overshoot_stop"), False
            # ②b 按住时长到点 -> 松开（不越位）
            if now - float(getattr(self, "_stand_recenter_start_t", 0.0)) >= \
                    float(getattr(self, "_stand_recenter_hold", 0.10) or 0.10):
                self.kc.release(holding)
                self._stand_recenter_dir = None
                self._stand_recenter_start_t = 0.0
                # ★【R6】步间隔按档位抽（远档更密 0.04~0.10s / 近档沿用 0.18~0.32s）
                self._stand_next_recenter_t = now + self._recenter_gap_sec()
                return self._stand_ev(r, "stand_recenter_hold_done"), False
            return self._stand_ev(r, "stand_recentering"), True

        # ③ 空闲：先看死区与防抖，再决定要不要开始一次回正
        if abs(dx) <= _dead:
            self._stand_centered_t = now
            return self._stand_ev(r, "stand_in_deadzone"), False
        # ★【R6】先定档（带滞回）：档位决定"要不要驻留 / 步长多大 / 间隔多密"
        _band = self._recenter_band(abs(dx))
        if _band == "slow":
            _dwell = float(self.RECENTER_MIN_DWELL)
            _ct = float(getattr(self, "_stand_centered_t", 0.0) or 0.0)
            if _ct and (now - _ct) < _dwell:
                return self._stand_ev(r, "stand_recenter_dwell"), False
        # ★ 远档**不做** RECENTER_MIN_DWELL 的"刚离开死区先等 0.35s"：
        #   那条驻留是给"在点位附近被噪声推来推去"防抖用的；|dx| > 20px 只可能是
        #   转身位移或**被怪击退**，这两种都必须尽快收回来（用户要的就是"远快"）。
        if now < float(getattr(self, "_stand_next_recenter_t", 0.0) or 0.0):
            return self._stand_ev(r, "stand_recenter_gap"), False
        # ★【R5 配套】正在进行的转身还没到自己抽到的松开时刻 -> 回正在这一帧让位，
        #   等这一下（≤ STAND_HOLD_MAX_SEC）走完。没有这一条，回正一起来就会
        #   `release(另一侧)` 把转身掐在 0.2s —— 抽到的 0.20~0.40s 永远落不了地。
        if self._stand_turn_in_flight():
            return self._stand_ev(r, "stand_recenter_wait_turn"), False

        # ④ 起一次回正：**只有 left / right**（up/down/jump/dash/climb 在站桩下被闸门拒绝）
        #    方向用 raw dx 决定（"人在左就往右推"），绝不用预判值改符号 ——
        #    用预判值判符号会让方向反过来（越走越远）。
        d = "right" if dx > 0 else "left"
        # ★ 按住时长随**剩余距离**缩短，这样"一步的位移 ≈ 剩余距离"，落地即到位；
        #   抽值失败要有兜底，绝不能让异常把回正吃掉。
        try:
            if _band == "fast":
                # ★【R6】远档：步长 0.05~0.08s（≈6.3~10px）—— 仍然只走**剩余距离的一半**，
                #   所以再快也不可能冲过点位。
                _lo = float(getattr(self, "RECENTER_FAST_HOLD_MIN", 0.050))
                _hi = float(getattr(self, "RECENTER_FAST_HOLD_MAX", 0.080))
            else:
                _lo = float(getattr(self, "RECENTER_HOLD_MIN", 0.025))
                _hi = float(getattr(self, "RECENTER_HOLD_MAX", 0.050))
            if _hi < _lo:
                _lo, _hi = _hi, _lo
            _v = float(getattr(self, "STAND_STEP_SPEED_PX_S", 125.0) or 125.0)
            _min_step = float(getattr(self, "RECENTER_MIN_STEP_PX", 2.0) or 2.0)
            # ★★ 一步的位移 = **剩余距离的一半**（收敛且不越位）：
            #    只走一半 -> 误差每步指数衰减（9→4.5→2.2→…），且**永远不冲过点位**。
            #    按住时长 = 位移 ÷ 速度，然后夹到 [本档的 MIN, MAX]。
            #    位移 = 速度 × 时长，两者是同一个口径，保证"打算走多远"和"实际走多远"一致。
            #    （仿真实测的教训：不按距离算而按固定时长算，要么一步冲过点位来回横摆，
            #      要么一次只走 1~2px 永远收敛不了。）
            _need = 0.5 * abs(dx)
            _hold = _need / max(1.0, _v)
            if _hold < _lo:
                if _need < _min_step:
                    # 剩下的距离太短，一动就过头 -> 站着不动
                    self._stand_centered_t = now
                    return self._stand_ev(r, "stand_recenter_close_enough"), False
                _hold = _lo                      # 保底按住（至少走 lo×v px）
            if _hold > _hi:
                _hold = _hi
            self._stand_recenter_hold = _hold
            if _band == "fast":
                # ★【R6】远档必须把步长交给闸门做精确松开：闸门默认按 RECENTER_HOLD
                #   (0.025~0.05s) 自己抽一个当精确松开时刻，那会把远档的步长吃回近档
                #   （远档就白设了）。近档**不登记**：保持"闸门内随机小步"这个已验证口径。
                try:
                    self.kc._stand_gate.plan_hold(d, _hold, walk=True)
                except Exception:
                    pass
        except Exception:
            self._stand_recenter_hold = 0.04
        self.kc.hold(d, walk=True)
        self.kc.release("right" if d == "left" else "left")
        self._stand_recenter_dir = d
        self._stand_recenter_start_t = now
        # ★ 记录本帧 dx 供下一帧算"每 tick 的 dx 变化"（预判用）
        return self._stand_ev(r, "stand_recenter_start"), True

    # =================================================================================
    # ★★★ 2026-10-08 跳跃点（用户新功能，**相对独立**，不改动原有任何判据）
    #
    #   地图数据：map["jump_points"] = [{"kind": "left"|"still"|"right", "x": .., "y": ..}, ...]
    #   到达判定：|dx| <= 2 且 |dy| <= 2（比巡航点的 ±4/±3 更严，用户要求）
    #   动作（执行完就交回巡航，不看成功与否）：
    #     · 右跳跃点：按住右 0.15~0.25s -> 点按跳跃键（按住 0.2~0.3s）
    #     · 左跳跃点：按住左 0.15~0.25s -> 点按跳跃键（按住 0.2~0.3s）
    #     · 原地跳跃：先松开所有键 0.15~0.25s -> 再点按一次跳跃键（0.2~0.3s）
    # =================================================================================
    JP_ARRIVE_PX = 3.0            # 到达判定：左右/上下都是 3 像素（2026-10-08 用户要求放宽 1px，提前准备）
    JP_RETRIGGER_SEC = 1.2        # 离开后至少隔这么久才会再次触发同一个跳跃点
    JP_DIR_CD_SEC = 5.0           # ★ 左右跳跃点的冷却：跳完 5 秒内不再执行（原地跳跃不受限）

    def _jp_isolate(self):
        """跳跃点动作期间把一切可能插手的按键来源清干净（用户实测：对面有怪时被智能打怪干扰）。

        做三件事（顺序不能反）：
          ① 让智能打怪整个退出 —— 它的 tick 虽然被我们的提前 return 挡住，但它的
             **内部定时器/延迟按键**可能还在，退出后彻底不介入；
          ② 清空写线程的延迟按键队列（智能打怪排进去的"延迟点按"会在我们起跳后才发出来，
             变成左右同按 -> 人原地不动 -> 掉坑）；
          ③ release_all 松开所有已按下的键。
        """
        try:
            if getattr(self, "_smart_active", False):
                self._smart_exit(None)
        except Exception:
            pass
        try:
            self.kc.clear_delayed()
        except Exception:
            pass
        try:
            self.kc.release_all()
        except Exception:
            pass

    def _jp_jkey(self):
        """跳跃点动作要按的跳跃键 —— 永远取主程序下发的 self.jkey（键位设置里的那个），
        取不到才退回 alt；绝不写死默认键。"""
        try:
            _k = (getattr(self, "jkey", "") or "").strip()
        except Exception:
            _k = ""
        return _k or "alt"

    def _map_jump_points(self):
        """当前地图的跳跃点列表（没有就是空列表）。"""
        try:
            _m = (getattr(self, "maps", None) or {}).get(getattr(self, "current_map", ""))
            if isinstance(_m, dict):
                _jp = _m.get("jump_points")
                if isinstance(_jp, (list, tuple)):
                    return [p for p in _jp if isinstance(p, dict)]
        except Exception:
            pass
        return []

    def _jump_point_near_rope_end(self, p, tol_x=5.0):
        """跳跃点是不是压在「绳子底部/顶部」的到达判定范围内。

        ★★★ 2026-10-10（用户要求）：
          压在绳端的跳跃点 —— 爬绳期间**不触发**，等爬完绳切回巡航时再触发；
          压在**绳子中间**的跳跃点 —— 爬绳期间**允许**触发。
        判据与导航保持一致：
          · 绳子底部 = map["climb"] 里的爬绳点；
          · 绳子顶部 = map["rope_tops"] 里同序号那个点；
          · 横向容差 5px（和 _climb_gate_ok 一样），纵向用跳跃点自己的到达容差
            JP_ARRIVE_PX（绳顶再宽 2px，因为到顶判定本身有 ARRIVE_Y_THRESHOLD 余量）。
        取不到数据就返回 False（= 就当它在绳中间，照旧允许触发，不会把功能卡死）。
        """
        try:
            if not isinstance(p, dict):
                return False
            _m = (getattr(self, "maps", None) or {}).get(getattr(self, "current_map", ""))
            if not isinstance(_m, dict):
                return False
            _cps = _m.get("climb") or []
            _tops = _m.get("rope_tops") or []
            _px = float(p.get("x"))
            _py = float(p.get("y"))
            _jp = float(getattr(self, "JP_ARRIVE_PX", 3.0) or 3.0)
            # ★ 容差要克制：一根绳子常常只有 15px 长，绳顶给 6px 会把"绳子中间"也吞进去
            #  （实测 y=103 距绳顶 6px 被判成绳端，把用户要的"绳中间能触发"弄丢了）。
            #  两端统一 5px：15px 的绳子中间还剩 5px 余量，够准。
            _tol_y_bottom = min(max(_jp, 3.0), 5.0)
            _tol_y_top = _tol_y_bottom
            for _i, _cp in enumerate(_cps):
                try:
                    _cx, _cy = float(_cp[0]), float(_cp[1])
                except Exception:
                    continue
                if abs(_px - _cx) <= tol_x and abs(_py - _cy) <= _tol_y_bottom:
                    return True                       # 压在绳底
                if _i < len(_tops) and _tops[_i]:
                    try:
                        _tx, _ty = float(_tops[_i][0]), float(_tops[_i][1])
                    except Exception:
                        continue
                    if abs(_px - _tx) <= tol_x and abs(_py - _ty) <= _tol_y_top:
                        return True                   # 压在绳顶
        except Exception:
            return False
        return False

    def _match_jump_point(self, x, y):
        """黄点是否落在某个跳跃点上（±2px）。返回该点字典或 None。"""
        try:
            if x is None or y is None:
                return None
            _tol = float(getattr(self, "JP_ARRIVE_PX", 2.0) or 2.0)
            for _p in self._map_jump_points():
                try:
                    _px = float(_p.get("x")); _py = float(_p.get("y"))
                except Exception:
                    continue
                if abs(float(x) - _px) <= _tol and abs(float(y) - _py) <= _tol:
                    return _p
        except Exception:
            pass
        return None

    def _try_start_jump_point(self, position):
        now = time.monotonic()
        if (getattr(self, "_jp_seq", None)
                or now - getattr(self, "_jp_done_t", 0.0) < self.JP_RETRIGGER_SEC
                or now < max(self._smart_burst_until, self._attack_jump_until,
                             self._stand_attack_jump_until)
                or self.kc.board_jump_active()
                or self.sub_st in (self.NAV_VERT_ALIGN, self.NAV_JUMP_DOWN, self.NAV_JUMP_VERIFY)):
            return False
        point = self._match_jump_point(*position)
        if point is None:
            return False
        if self.sub_st == self.NAV_CLIMBING and self._jump_point_near_rope_end(point):
            return False
        direction = str(point.get("kind", "")).strip().lower()
        if (direction in ("left", "l", "左", "right", "r", "右")
                and now < getattr(self, "_jp_dir_cd_t", 0.0)):
            return False
        self._start_jump_point(point)
        return self._jump_point_step()

    def _start_jump_point(self, p):
        """按类型排好动作序列（每步 (动作, 键, 时长)；时长当场随机）。"""
        _kind = str((p or {}).get("kind", "")).strip().lower()
        _jk = self._jp_jkey()
        _hold = random.uniform(0.2, 0.3)
        # ★★ 2026-10-08（用户实测："右按太久了，角色悬空的时候才按的跳跃，直接掉下坑"）：
        #   原来的"按住右 0.15~0.25s -> 松右 -> 再跳"是**站定再跳**，方向按太久人已经走出坑边，
        #   等跳的时候脚已经悬空。现在改成**跑跳**（也和游戏里的操作一致）：
        #     ① 先 release_all 清干净（智能打怪可能还按着左键/攻击键，左右同按会原地不动）；
        #     ② 方向键只按**很短**的一下（只为把朝向/速度带起来，_lead）；
        #     ③ **方向键一直按着**去按住跳跃键（跑跳）；跳跃按住 0.2~0.3s；
        #     ④ 整个动作结束后才松开方向键。
        # ★★★ 2026-10-08（用户实测第二版："到了跳跃点角色停下来一会，然后继续往右走掉下去了"）：
        #   两个原因叠加 ——
        #     ① delay_tap 的第二个参数是**延迟多久才按**（不是按住多久），我把 0.2~0.3 当按住时长
        #        传进去 -> 跳跃键被推迟 0.2~0.3s，而这一步又同时结束 -> 这一跳常常根本没发出去；
        #     ② 状态机一个 tick（200ms）走一步 -> "松手/方向/跳"三步 = 0.6s，看着就是"愣一下"。
        #   现在**合成一步**：同一帧里 松干净 -> 按方向 -> 立刻按住跳跃，按住 _hold 秒后一起松。
        #   一帧按下跳跃 = 最快，不会再出现"先愣一下再走"。
        _keep = ""
        # ★★★ 2026-10-08（用户实测："左右跳跳得不够远"）：
        #   2D 游戏的正确跳法是**带速度起跳** —— 方向键按下去之后**稍微推后一丢丢**再按跳，
        #   让角色先把跑速提起来，这样跳得最远；方向和跳同帧按 = 没有助跑 = 跳得很近。
        #   所以拆两步：① 只按方向（助跑 _lead）；② 保持方向按着再按跳（_hold）。
        _lead = random.uniform(0.06, 0.12)
        if _kind in ("right", "r", "右"):
            _seq = [("dir_only", "right", _lead), ("jump_keep", "right", _hold)]
            _keep = "right"
        elif _kind in ("left", "l", "左"):
            _seq = [("dir_only", "left", _lead), ("jump_keep", "left", _hold)]
            _keep = "left"
        else:
            # ★★★ 2026-10-08（用户实测："原地跳跃并不是真的原地，还是会斜着跳"）：
            #   原因是"松手"和"按跳"在同一帧 —— 游戏里角色的移动惯性还在，于是斜着跳出去。
            #   改成两步：先松干净**停一下**（确保人真的站定），再按跳跃。
            #   用户原话："释放所有按键，稍等一下，确保角色停下，再按跳跃，慢一点也没事"。
            _pause = random.uniform(0.25, 0.4)
            _seq = [("pause", "", _pause), ("jump_still", "", _hold)]
        self._jp_keep = _keep
        self._jp_seq = [[a, k, d, None] for (a, k, d) in _seq]
        self._jp_kind = _kind or "still"
        self._jp_pt = (int(p.get("x", 0)), int(p.get("y", 0)))
        try:
            self.log("🦘 跳跃点(%s)：开始执行（%s）"
                     % ("右" if _kind in ("right", "r", "右") else
                        ("左" if _kind in ("left", "l", "左") else "原地"),
                        "助跑 %.2fs + 按住方向键跳 %.2fs" % (_lead, _hold)
                        if _kind in ("right", "r", "右", "left", "l", "左")
                        else "停稳 %.2fs + 原地跳 %.2fs" % (_pause, _hold)))
        except Exception:
            pass

    def _jump_point_step(self):
        """推进跳跃点动作；返回 True = 本帧仍在执行（巡航让路）。"""
        _seq = getattr(self, "_jp_seq", None)
        if not _seq:
            return False
        now = time.monotonic()
        act, key, dur, t0 = _seq[0]
        if t0 is None:
            if act == "none":
                self.kc.release_all()           # 先松干净（清掉智能打怪的左右/攻击残留）
            elif act == "hold":
                self.kc.hold(key)               # 左/右跳：按住方向键
            elif act == "holdk":
                self.kc.hold(key)               # 起手方向键（整段动作期间一直按着，不松）
            elif act == "dir_only":
                # 助跑步：清干净 -> 只按方向（让角色跑起来），本步不按跳
                self._jp_isolate()
                self.kc.hold(key)
            elif act == "jump_keep":
                # 起跳步：方向键**已经按着**（上一步按的），这里只按跳跃 —— 绝不能 isolate
                # （isolate 会把刚按下的方向键松掉，那就又变成原地起跳了）
                self.kc.hold(self._jp_jkey())
            elif act == "jump_dir":
                # ★★★ 2026-10-08（用户实测："对面平台有怪时会被智能打怪干扰，跳不过去"）：
                #   光 release_all 不够 —— 智能打怪可能已经往写线程队列里**排了按键**
                #   （延迟点按），它们会在我们起跳后才发出来，变成"左右同按"-> 人不动 -> 掉坑。
                #   所以：① 清空延迟队列；② 让智能打怪整个退出（它的定时器/状态不再介入）；
                #   ③ 再松干净、按方向、**立刻按住跳跃**。
                self._jp_isolate()
                self.kc.hold(key)
                self.kc.hold(self._jp_jkey())   # 跳跃键：立刻按下，不排队、不延迟
            elif act == "pause":
                # 原地跳跃的"停顿步"：清干净、松所有键，然后**什么也不按**，等这一步走完
                self._jp_isolate()
            elif act == "jump_still":
                self._jp_isolate()
                self.kc.hold(self._jp_jkey())
            elif act == "tap":
                # ★★★ 2026-10-08（用户实测："日志有提示到了跳跃点，但角色并没有跳起来"）：
                #   原来是 kc.hold(跳跃键) —— 而 **StandGate 会拒绝 hold 跳跃键**
                #   （闸门规则：hold 命中 up/down/action_keys 一律拒绝，跳跃键正在其中），
                #   于是站桩状态下跳跃键被静默吃掉（日志里只有一行"拒绝按住 [space]"）。
                #   改成 delay_tap：① 它就是**主脚本爬绳起跳用的同一套**（写线程定时队列）；
                #   ② 闸门只拦 hold、不拦 delay_tap；③ 按住时长由这里指定（0.2~0.3s），
                #   松手由写线程精确执行，不用我们自己在下一帧 release。
                self.kc.delay_tap(key, dur)
            _seq[0][3] = now
            return True
        if now - t0 >= dur:
            if act in ("hold", "tap"):
                # holdk 不在这里松：它是"跑跳"期间要一直按着的方向键
                try:
                    self.kc.release(key)
                except Exception:
                    pass
            elif act == "dir_only":
                # 助跑步结束**不要松方向键**（下一步还要用它起跳），什么都别做
                pass
            elif act in ("jump_keep", "jump_dir", "jump_still"):
                # 跳跃动作结束：跳跃键和方向键一起松
                try:
                    self.kc.release(self._jp_jkey())
                except Exception:
                    pass
                if key and act != "jump_keep":
                    try:
                        self.kc.release(key)
                    except Exception:
                        pass
            _seq.pop(0)
            if not _seq:
                # 整个动作结束：松开跑跳期间按着的方向键，并把站桩/巡航状态交回去
                _k = getattr(self, "_jp_keep", "")
                if _k:
                    try:
                        self.kc.release(_k)
                    except Exception:
                        pass
                self._jp_keep = ""
                # ★★★ 2026-10-08（用户要求）：**左右跳跃点记 5 秒冷却**（原地跳跃不记）。
                #   冷却在"动作结束"这一刻开始算，5 秒内即便黄点又落在左右跳跃点上也不执行。
                if str(getattr(self, "_jp_kind", "")).strip().lower() in (
                        "left", "l", "左", "right", "r", "右"):
                    self._jp_dir_cd_t = now + float(
                        getattr(self, "JP_DIR_CD_SEC", 5.0) or 5.0)
                self._jp_seq = None
                self._jp_done_t = now
            return True
        return True

    def _stand_hold(self, x, y, tgt):
        """站桩模式：到位之后唯一允许的动作就是【水平回正】、【点按转身】和【放技能】。

        规则（按用户要求 2026 最新 + 原始验收标准）：
          · 站桩 + 识别怪物：红框里有怪由 `_stand_direction_attack` 处理；这里只管不离位
          · 站桩 + 不识别怪物：朝设定方向一直放技能（间隔随机 0.7~1.1 秒）
          · 水平偏移 -> **只用左右键自动回正**（`_stand_recenter`），进死区立即松开
          · 回正优先于转身：回正期间不做转身
          · 纵向偏差（掉到别的层）-> **一律不管**：不爬绳、不跳、不下跳、不闪现，
            只留一条明确日志（用户明确要求的取舍，见报告"纵向一律不管"一节）
        """
        r = {"event": "stand_hold"}
        # ① 纵向：站桩现在**支持下跳**（用户 2026-10-13 要求）
        _sdy2 = float(tgt[1]) - float(y)      # >0 = 黄点在点位**上方**（数值小 = 更高）
        _up_tol = float(getattr(self, "ARRIVE_Y_UP_PX", 3))
        _dn_tol = float(getattr(self, "ARRIVE_Y_DOWN_PX", 1))
        if _sdy2 > _up_tol:
            # ★★★ 2026-10-13（用户实测："愣住的时候，角色确实在点位正上方"）：
            #   站桩点在下层平台、人还在上层正上方时，站桩以前**没有任何纵向手段**能下去
            #   （注释原话：不爬绳、不跳、不下跳、不闪现），于是愣在正上方不动、不出手。
            #   现在：**交回下跳状态机**（它会先水平对齐，再"按住下 0.3 秒 -> 按跳"），
            #   落到点位层后 _cruise 自然又进站桩分支继续放技能。
            #   （_update_impl 里"站桩离开点位强制回水平导航"那条对纵向动作有豁免，
            #     所以下跳过程中不会被踢掉。）
            _now_dj = time.monotonic()
            if _now_dj - float(getattr(self, "_stand_dj_log_t", 0.0) or 0.0) > 3.0:
                self._stand_dj_log_t = _now_dj
                self.log("🪂 站桩：黄点在点位上方 %.0fpx（点位 y=%.0f，当前 y=%.0f）→ 下跳到点位"
                         % (_sdy2, float(tgt[1]), float(y)))
            try:
                self._stand_release_turn_keys(force=True)
            except Exception:
                pass
            try:
                self.kc.release_all()
            except Exception:
                pass
            try:
                self._enter_jump_down()
                r["event"] = "stand_jump_down"
            except Exception as _e:
                self.log("⚠️ 站桩下跳进入失败：%r" % (_e,))
                r["event"] = "stand_jump_down_fail"
            return r
        if (-_sdy2) > _dn_tol:
            # ★ force=True：掉层时"不做任何水平动作"，连正在按着的那一次转身也立刻松开
            #   （x 已经没意义了；R5 的"走完抽到的时长"只适用于同一层的正常站位）
            self._stand_release_turn_keys(force=True)
            _now_d = time.monotonic()
            if _now_d - getattr(self, "_stand_layerwarn_t", 0.0) > 15.0:
                self._stand_layerwarn_t = _now_d
                self.log("⚠️ 已离开点位（当前 y=%.0f，站桩点 y=%.0f）：交回巡航自动返回"
                         % (y, tgt[1]))
            # ★★★ 2026-10-08（用户要求：**不要复杂机制**）：
            #   唯一规则 = "黄点在不在巡航点到达范围内"。不在 -> 本函数根本不会被调用
            #   （_cruise 会走正常巡航：走/爬绳/下跳都能用），所以这里只需停手返回。
            r["event"] = "stand_wrong_layer"
            return r
        # ② 水平：回正优先（唯一允许的位移，只用左右键）
        try:
            self._stand_dx_abs = abs(float(tgt[0]) - float(x))   # ★ 给闸门判"要不要紧急回正"
        except Exception:
            self._stand_dx_abs = 0.0
        r, holding = self._stand_recenter(x, tgt, r)
        if holding:
            # 回正期间不转身（用户要求：回正优先于转身）
            self._stand_release_turn_keys()
            return r
        # ③ 已回正/在死区内 -> 站定后按方向放技能（盲打循环自己带点按转身）
        #   ★★【修站桩·缺口 G-2】站桩有**两个**子模式，两个都必须能出手：
        #     · 勾了「识别怪物」-> 只有怪真的进了红框才原地转身 + 放技能
        #       （`_stand_smart_attack`，替代被硬闸挡住的 `_smart_attack_tick`）
        #     · 没勾「识别怪物」-> 朝设定方向一直放技能（`_stand_direction_attack`）
        #   上一版只处理了"没勾"那一支：`_smart_attack_tick` 在站桩下被整条硬闸挡住，
        #   而这里又没有勾识别怪物时不调用任何攻击函数 —— 结果
        #   「站桩 + 识别怪物」变成**站着不动也不打怪**（功能死掉）。见报告「缺口 G-2」。
        # ★★★ 2026-10-13（用户要求）：站桩只剩这一个分支 —— 按方向一直打。
        #   站桩+识别怪物那条分支连同 _stand_smart_attack 一起删掉了。
        return self._stand_direction_attack(r)

    def _climb_base_y(self, cp, layer):
        rope_y = float(cp[1])
        if not getattr(self, "_recorded_route", False) or layer is None or not 0 <= layer < len(self.layers):
            return rope_y
        if self._layer_of_by_bounds(rope_y) != layer + 1:
            return rope_y
        waypoints = self.layers[layer].get("waypoints") or ()
        nearest = min(waypoints, key=lambda point: abs(point[0] - cp[0]), default=None)
        if nearest is not None and abs(nearest[0] - cp[0]) <= 48:
            platform_y = float(nearest[1])
            if 3 <= platform_y - rope_y <= 7 and self._layer_of_by_bounds(platform_y) == layer:
                return platform_y
        return rope_y

    def _climb_gate_ok(self, x, y, cp, cur_layer):
        try:
            return (abs(float(x) - float(cp[0])) <= 5.0
                    and -2.0 <= (float(y) - self._climb_base_y(cp, cur_layer)) <= 3.0)
        except Exception:
            return False

    def _climb_ready(self, ok, p):
        """到达绳底且目标在上层时，返回爬绳点、目标层和当前层。"""
        try:
            if getattr(self, "sub_st", None) == self.NAV_CLIMBING:
                return None                      # 已经在爬绳了，走原来的爬绳状态机
            # ★★★ 2026-10-08（用户要求：出范围就交给整套巡航）：只有"黄点还在点位范围内"
            #    才禁止爬绳；一旦出了范围（掉层/走远/被打飞），爬绳/下跳全部放行 —— 否则
            #    掉层后永远回不去（用户实测：站在绳子底下被"⛔ 站桩闸门：拒绝进入爬绳状态"拦住）。
            if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
                return None
            if not ok or not p or not self.tgt:
                return None
            x, y = p
            tgt_layer = self._layer_of(self.tgt[1])
            cur_layer = self._layer_of(y)
            if tgt_layer <= cur_layer:
                return None                      # 目标不在上层
            # 这一层支持闪现 -> 走闪现，不爬绳（和下面的分支保持一致）
            if cur_layer in self.flash_edges and self.fast_move and self.move_type == "闪现":
                return None
            cp = self._pick_active_climb_point(x, tgt_layer, cur_layer)
            if not cp:
                return None
            # ★ 进入爬绳的条件：**和起跳用同一个闸门**（_climb_gate_ok）。
            #   以前这里只判 "x 对齐 + 同一层"（而且 `self._layer_of(y) == cur_layer`
            #   里 cur_layer 就是上一行自己算的，后半句恒真），起跳那边却又额外卡
            #   `-2 < (y - climb_y) < 4` —— 一个宽一个窄，黄点偏移 ≥2px 就
            #   "进得去、跳不起来"（用户实测："偶尔能爬上三层、大部分时候上不去"）。
            #   现在两边共用同一个判据：x 对齐 + 黄点在爬绳点 ±CLIMB_STAND_Y_WINDOW 内
            #   + 人就在这一层。进得去就一定跳得起来。
            if self._climb_gate_ok(x, y, cp, cur_layer):
                return (cp, tgt_layer, cur_layer)
            return None
        except Exception:
            return None

    def _nav_pause_freeze(self):
        """让「巡航点15秒超时」停表：把 _nav_t0 跟着往前推。

        ★ 用户要求：**智能打怪和爬绳**期间都停表 —— 15 秒的语义是
          "真的在走路却 15 秒没到"，打怪/爬绳花掉的时间不该算进去。
        """
        _now_f = time.monotonic()
        _pt = float(getattr(self, "_nav_pause_t", 0.0) or 0.0)
        if _pt > 0 and float(getattr(self, "_nav_t0", 0.0) or 0.0) > 0:
            self._nav_t0 += max(0.0, min(_now_f - _pt, 1.0))   # 夹 1 秒，防异常跳变
        self._nav_pause_t = _now_f
        self._dir_watch = None

    def _arrive_box_ok(self, x, y, tgt):
        """到点判定（用户 2026-10-12 口径）：左右在容差内、纵向在 [向上容差, 向下容差] 内。

        · 左右：普通巡航 |dx| <= ARRIVE_X_THRESHOLD(4)；站桩更严，用 2；
        · 向上：ARRIVE_Y_THRESHOLD + 4 = 7px（老口径，不动 —— 黄点常比巡航点高一截）；
        · 向下：**ARRIVE_Y_DOWN_PX = 1px**（原来也是 3px；用户要求"向下 3 个像素改成 1 个"，
          因为向下放宽最容易把"人还在上一层、只是黄点偏低"误判成已到点）；
        · 屏幕坐标 y 越大越靠下，所以 dy = 黄点y - 巡航点y > 0 = 在点的下方。
        抽成独立函数是为了**能单测**（见 _frame_diag\test_arrive_down.py）。
        """
        try:
            _arr_x = 2 if getattr(self, "stand_mode", False) else self.ARRIVE_X_THRESHOLD
            # ★ 2026-10-13（用户要求）：向上容差 7px -> 3px
            _arr_y_up = float(getattr(self, "ARRIVE_Y_UP_PX", 3))
            _dy = float(y) - float(tgt[1])
            return (abs(float(tgt[0]) - float(x)) <= _arr_x
                    and (-_arr_y_up) <= _dy
                    <= float(getattr(self, "ARRIVE_Y_DOWN_PX", 1)))
        except Exception:
            return False

    def _subway_lost_role_recovery(self, position):
        """失锁超过宽限后，只在已验证的同层平台上轻按一次方向。"""
        terrain = self._subway_recovery_terrain
        deadline = self._smart_role_wait_deadline
        if (terrain is None or deadline is None or self._subway_recovery_deadline == deadline
                or self.stand_mode or self.sub_st != self.NAV_HORIZ or not self.tgt
                or self._dot_confidence < .70):
            return False

        now = time.monotonic()
        if not 0 <= now - self._dot_sample_at <= .25 or now < deadline:
            return False
        vision = self._vision or {}
        sample = vision.get("minimap_world_sample")
        if vision.get("map_id") != "010003068" or sample is None:
            return False
        captured_mono, world_x, dot_world_y = sample
        if not 0 <= now - captured_mono <= .25:
            return False
        player = self._vision_player()
        if self._combat_player_status(player) != "lost":
            return False

        from cw_platform_route import safe_foothold_directions
        safe = safe_foothold_directions(terrain, world_x, dot_world_y)
        if not safe:
            return False
        x, y = position
        target_x, target_y = self.tgt
        direction = safe[0]
        if self._layer_of(y) == self._layer_of(target_y) and abs(target_x - x) > self.ARRIVE_X_THRESHOLD:
            toward_target = "right" if target_x > x else "left"
            if toward_target in safe:
                direction = toward_target

        self.kc.tap(direction)
        self._subway_recovery_deadline = deadline
        self._log_combat_sample("地铁遮挡脱困，同层轻移一次", player, None,
                                detail=f"side={direction} dot=({x},{y}) world=({world_x:.0f},{dot_world_y:.0f})")
        return True

    @staticmethod
    def _route_recovery_runway(terrain, world_x, dot_world_y, sign, world_per_pixel):
        from cw_route_preview import _horizontal_span_contains

        pad = world_per_pixel * .5
        near_left, near_right = world_x - pad, world_x + pad
        left = near_left - (64 if sign < 0 else 0)
        right = near_right + (64 if sign > 0 else 0)
        try:
            segments = terrain["segments"]
            heights = set()
            for segment in segments:
                x1, x2, y1, y2 = (segment[key] for key in ("x1", "x2", "y1", "y2"))
                if not all(math.isfinite(value) for value in (x1, x2, y1, y2)):
                    return False
                if x1 >= x2 or x1 > near_right or x2 < near_left:
                    continue
                probe_x = min(x2, max(x1, world_x))
                floor_y = y1 + (y2 - y1) * (probe_x - x1) / (x2 - x1)
                if -pad <= floor_y - dot_world_y <= 9 * world_per_pixel:
                    heights.add(floor_y)
            if not heights:
                return False

            # The dot alone cannot distinguish overlapping floors. Each plausible
            # floor must have a continuous flat path in the selected direction.
            for floor_y in heights:
                if not _horizontal_span_contains(segments, floor_y, left, right):
                    return False
                if any(portal["type"] and left - 48 <= portal["x"] <= right + 48
                       and abs(portal["y"] - floor_y) <= 32 for portal in terrain["portals"]):
                    return False
                if any(left - 24 <= rope["x"] <= right + 24
                       and min(rope["y1"], rope["y2"]) - 24 <= floor_y <= max(rope["y1"], rope["y2"]) + 24
                       for rope in terrain["ladder_ropes"]):
                    return False
            return True
        except (KeyError, OverflowError, TypeError, ValueError):
            return False

    def _reset_route_recovery(self):
        self._route_recovery_probe = None
        self._route_recovery_attempts = 0
        self._route_recovery_next_at = 0.0
        self._route_recovery_log_after = 0.0

    def _log_route_recovery_wait(self, now, player, reason):
        self._combat_review_wait_hint = f"route_recovery_{reason}", None
        if now >= self._route_recovery_log_after:
            self._route_recovery_log_after = now + 1.5
            self._log_combat_sample("遮挡脱困等待", player, None, detail=f" blocker={reason}")

    def _route_lost_role_recovery(self, position):
        """只在已验证的当前平台上轻移，整段失锁最多两次。"""
        terrain = self._route_recovery_terrain
        deadline = self._smart_role_wait_deadline
        now = time.monotonic()
        previous, self._route_recovery_probe = self._route_recovery_probe, None
        if (deadline is None or now < deadline or self._route_recovery_attempts >= 2
                or now < self._route_recovery_next_at or self._smart_active
                or self.stand_mode or self.sub_st != self.NAV_HORIZ or not self.tgt or self._jp_seq
                or now < max(self._buff_cast_until, self._smart_burst_until,
                             self._attack_jump_until, self._stand_attack_jump_until)
                or self.kc.get_pressed() or self.kc.board_jump_active()):
            return False
        vision = self._vision or {}
        player = self._vision_player()
        map_id = vision.get("map_id")
        timing = vision.get("timing") or {}
        sample = vision.get("minimap_world_sample")
        route_map_id = (self.map_cfg or {}).get("cw_map_id")
        if "010003068" in (map_id, route_map_id) or self._combat_player_status(player) != "lost":
            return False
        if not map_id or map_id != route_map_id:
            self._log_route_recovery_wait(now, player, "unverified_map")
            return False
        if (terrain is None or terrain.get("map_id") != map_id
                or terrain.get("source_pack", {}).get("matches_installed") is not True):
            self._log_route_recovery_wait(now, player, "unverified_terrain")
            return False
        if not .70 <= self._dot_confidence <= 1.0 or not 0 <= now - self._dot_sample_at <= .25:
            self._log_route_recovery_wait(now, player, "unreliable_minimap_dot")
            return False
        if sample is None:
            self._log_route_recovery_wait(now, player, "missing_minimap_world")
            return False
        try:
            stamp, world_x, dot_world_y = sample
            if (not all(math.isfinite(value) for value in sample) or not 0 <= now - stamp <= .25
                    or abs(self._dot_sample_at - stamp) > .16
                    or timing.get("captured_mono") != stamp or timing.get("capture_epoch") is None):
                self._log_route_recovery_wait(now, player, "stale_or_mismatched_world_sample")
                return False
            if self._route_recovery_attempts and stamp < self._route_recovery_next_at:
                return False
            x, y = position
            target_x, target_y = self.tgt
            mag = terrain["minimap"]["mag"]
            if (not all(math.isfinite(value) for value in (x, y, target_x, target_y, mag))
                    or not 0 <= mag <= 6):
                return False
            world_per_pixel = 2 ** mag
            current_layer = self._layer_of(y)
            preferred_side = ((1 if target_x > x else -1) if abs(target_x - x) > self.ARRIVE_X_THRESHOLD
                              else (-1 if self._move_dir == "left" else 1))
            jump_margin = self.JP_ARRIVE_PX
            for sign in (preferred_side, -preferred_side):
                if any(abs(point["y"] - y) <= jump_margin
                       and -jump_margin <= (point["x"] - x) * sign <= 64 / world_per_pixel + jump_margin
                       for point in (self.map_cfg or {}).get("jump_points", ())):
                    continue
                if self._route_recovery_runway(terrain, world_x, dot_world_y, sign, world_per_pixel):
                    break
            else:
                self._log_route_recovery_wait(now, player, "no_safe_runway")
                return False
        except (KeyError, OverflowError, TypeError, ValueError):
            return False

        scope = (deadline, map_id, timing["capture_epoch"], current_layer, sign)
        self._route_recovery_probe = (scope, stamp, world_x, dot_world_y)
        if previous is None or previous[0] != scope:
            return False
        _, last_stamp, last_x, last_y = previous
        if not 0 <= stamp - last_stamp <= .25 or max(abs(world_x - last_x), abs(dot_world_y - last_y)) > world_per_pixel * .5:
            return False
        if stamp - last_stamp < .07:
            self._route_recovery_probe = previous
            return False

        direction = "right" if sign > 0 else "left"
        self.kc.tap(direction)
        self._route_recovery_attempts += 1
        self._route_recovery_next_at = now + .90
        self._route_recovery_probe = None
        self._log_combat_sample("遮挡脱困，本层轻移", player, None,
                                detail=(f" trial={self._route_recovery_attempts}/2 side={direction}"
                                        f" layer={current_layer} target_layer={self._layer_of(target_y)}"
                                        f" dot=({x},{y}) world=({world_x:.0f},{dot_world_y:.0f})"))
        return True

    def _patrol_lane_bounds(self, y):
        if not self.tgt or not self.layers:
            return None
        layer = self._layer_of(y)
        if layer != self._layer_of(self.tgt[1]):
            return None
        points = [(x, py) for x, py in self.layers[layer].get("waypoints", ())
                  if math.isfinite(x) and math.isfinite(py) and self._layer_of(py) == layer]
        if len(points) < 2:
            return None
        xs, ys = zip(*points)
        left, right = min(xs), max(xs)
        if left >= right or not min(ys) - 3 <= y <= max(ys) + 2:
            return None
        return layer, left, right

    @staticmethod
    def _projected_box_matches_feet(box, feet):
        return (feet is not None and abs(box[0] + box[2] * .5 - feet[0]) <= .5
                and abs(box[1] + box[3] - feet[1]) <= .5)

    def _patrol_attack_evidence(self, now, player, status, *, include_empty=False, adjacent_only=False):
        """Verify live targets for combat handoff or a brief stop-only observation."""
        vision = self._vision or {}
        if (not self.vision_enabled or not self._model_wanted() or status == "lost"
                or (adjacent_only and status != "confirmed")):
            return None
        provisional = vision.get("provisional_role_frame", False)
        wall_now = time.time()
        group = self.attack_pattern == "group"
        directional = vision.get("directional_observation")
        required = self._group_observation_required(vision) if group else directional is not None
        stop_packet = vision.get("patrol_stop_observation")
        stop_only = stop_packet is not None and status == "estimated" and not self._smart_active
        if stop_only:
            packet = stop_packet
        else:
            packet = (self._current_group_observation(vision, wall_now) if group
                      else self._current_directional_observation(vision, now, wall_now) if directional else None)
        if provisional:
            reason = getattr(vision.get("role_estimate_diagnostic"), "reason", None)
            if not stop_only or reason not in ("moving_world_observation", "world_settling_hold"):
                return None
        if packet is not None or required:
            if packet is None or not packet.get("dying_supported") or packet.get("live_mobs") is None:
                return None
            timing = vision.get("timing") or {}
            captured = packet.get("captured_mono")
            stamp = vision.get("capture_ts", vision.get("frame_ts", 0.))
            if (packet.get("capture_ts") != stamp or not 0 <= wall_now - stamp <= .25
                    or not packet.get("map_id") or packet["map_id"] != vision.get("map_id")
                    or packet.get("capture_epoch") is None or packet["capture_epoch"] != timing.get("capture_epoch")
                    or packet.get("capture_sequence") is None
                    or packet["capture_sequence"] != timing.get("capture_sequence")
                    or captured is None or captured != timing.get("captured_mono") or not 0 <= now - captured <= .25):
                return None
            owner = packet.get("owner_bbox")
            if owner is None:
                return None
            position = packet.get("position_source" if stop_only or not group else "owner_state")
            if status == "confirmed":
                if position != "confirmed" or tuple(owner) != tuple(player.bbox):
                    return None
            else:
                owner_age = packet.get("owner_age_s")
                certified = self._smart_active and packet.get("certified_stationary_world")
                limit = self.CERTIFIED_ROLE_MAX_AGE if certified else .25
                allowed = ("world", "held", "flow") if stop_only else ("world", "held")
                feet = getattr(player, "predicted_feet", None)
                if (position not in allowed or position != getattr(player, "prediction_source", "")
                        or feet is None or owner_age is None or not 0 <= owner_age + (now - captured) <= limit):
                    return None
                if stop_only:
                    visual_age = packet.get("visual_lock_age_s")
                    visual_limit = 2.5 if position == "world" else .35
                    if (owner_age != 0.0 or visual_age is None or not 0 < visual_age + (now - captured) <= visual_limit
                            or getattr(player, "patrol_stop_feet", None) != feet
                            or not self._projected_box_matches_feet(owner, feet)):
                        return None
                elif owner_age <= 0.0:
                    return None
            candidates, dying = packet["live_mobs"], packet.get("dying_mobs", ())
        else:
            stamp = vision.get("capture_ts", vision.get("frame_ts", 0.0))
            if (adjacent_only or status != "confirmed" or not vision.get("regular_monsters_current")
                    or not 0 <= wall_now - stamp <= .25):
                return None
            owner, candidates, dying = player.bbox, self._vision_monsters(), ()
            packet = None
        reach = self.attack_range_px if group else self._smart_directional_range()
        left, top, right, bottom = attack_box_bounds(owner, reach, self.attack_box_h)
        live = tuple(mob for mob in candidates if len(mob) >= 5 and mob[3] > 0 and mob[4] > 0
                     and left <= mob[1] + mob[3] * .5 <= right and self._same_layer(owner, mob)
                     and (top <= mob[2] + mob[4] * .5 <= bottom if group else self._box_y_ok(mob, owner))
                     and self._group_live_target(mob, dying)
                     and (not adjacent_only or self._patrol_boxes_adjacent(owner, mob)))
        if adjacent_only:
            packet = {**packet, "live_mobs": live, "live_count": len(live)}
        return (packet, live) if live or include_empty else None

    @staticmethod
    def _patrol_boxes_adjacent(owner, mob):
        ox, oy, ow, oh = owner
        _, x, y, width, height = mob[:5]
        gap_x = max(x - (ox + ow), ox - (x + width))
        gap_y = max(y - (oy + oh), oy - (y + height))
        return gap_x <= 16 and gap_y <= 6

    def _patrol_can_handoff(self, now):
        return (self.st == self.CRUISE and self.sub_st == self.NAV_HORIZ and not self.stand_mode
                and not self._jp_seq and not self.kc.board_jump_active()
                and now >= max(self._attack_jump_until, self._stand_attack_jump_until)
                and not {"up", "down"}.intersection(self.kc.get_pressed()))

    def _hold_patrol_for_role_confirmation(self, now):
        if self._smart_turn_request is not None or self._smart_released_turn is not None:
            return False
        if self._patrol_role_recheck_until is None:
            self._patrol_role_recheck_until = now + .18
        if now >= self._patrol_role_recheck_until:
            return False
        self.kc.release("left")
        self.kc.release("right")
        return True

    def _patrol_turn_hold_until(self, now):
        if self._smart_turn_request is None:
            return 0.
        requested, hold = self._smart_turn_request
        side, sent = self.kc.last_direction_press()
        if side == self._smart_turn_side and requested <= sent <= now:
            return min(sent + hold, requested + self.SMART_TURN_TIMEOUT)
        return requested + min(.22, self.SMART_TURN_TIMEOUT)

    def _patrol_position_vote(self, scope, stamp, x, y):
        probe = self._patrol_bounds_probe
        confirmed, previous_x = False, None
        if probe is not None and probe[0] == scope:
            _, before, previous_x, previous_y, established = probe
            if stamp == before:
                confirmed = established
                previous_x = None
            elif 0 < stamp - before <= .25:
                confirmed = abs(x - previous_x) <= 10 and abs(y - previous_y) <= 1
        self._patrol_bounds_probe = (scope, stamp, x, y, confirmed)
        return confirmed, previous_x

    def _pause_patrol_return(self, now):
        if self._patrol_return_side is not None:
            self.kc.release(self._patrol_return_side)
            self._patrol_return_side = None
        if self._patrol_return_goal is not None:
            self._nav_pause_freeze()
            if self._smart_turn_request is not None and now >= self._patrol_turn_hold_until(now):
                self._pause_smart_turn(now, reason="route_bounds_wait_position")

    def _patrol_bounds_return(self, ok, point, *, cleared_combat_frame=False):
        now = time.monotonic()
        goal = self._patrol_return_goal
        if not self._patrol_can_handoff(now):
            # Vertical navigation and committed jumps already own the keys.
            self._patrol_bounds_probe = self._patrol_return_side = None
            self._patrol_role_recheck_until = None
            if self.st != self.CRUISE or self.stand_mode:
                self._patrol_return_goal = None
            return None
        if (now < max(self._route_recovery_next_at, self._buff_cast_until)
                or (goal is None and now < self._directional_edge_until)):
            self._patrol_bounds_probe = None
            self._pause_patrol_return(now)
            return {"event": "route_bounds_wait_attack"} if goal is not None else None
        stamp = self._dot_sample_at
        if (not ok or not point or any(v is None or not math.isfinite(v) for v in point)
                or not .70 <= self._dot_confidence <= 1. or not 0 <= now - stamp <= .25):
            self._patrol_bounds_probe = None
            self._pause_patrol_return(now)
            return {"event": "route_bounds_wait_position"} if goal is not None else None

        x, y = point
        bounds = self._patrol_lane_bounds(y)
        if goal is not None and bounds != goal[0]:
            # A single quantized y sample should not abandon the current return.
            changed, _ = self._patrol_position_vote(("outside_lane", self._layer_of(y), bounds), stamp, x, y)
            self._pause_patrol_return(now)
            if not changed:
                return {"event": "route_bounds_wait_position"}
            self._patrol_bounds_probe = self._patrol_return_goal = None
            return None
        if bounds is None:
            self._patrol_bounds_probe = None
            return None

        _, left, right = bounds
        if goal is None:
            dx = left - x if x < left else right - x if x > right else 0.
            if abs(dx) <= 2.:
                self._patrol_bounds_probe = None
                return None
            entry = "right" if dx > 0 else "left"
            margin = min(3., (right - left) * .5)
            destination = left + margin if entry == "right" else right - margin
        else:
            _, entry, destination = goal

        dx = destination - x
        minimum, maximum = (destination, right) if entry == "right" else (left, destination)
        arrived = goal is not None and minimum <= x <= maximum
        probe = self._patrol_bounds_probe
        if (goal is not None and not arrived and left <= x <= right and probe is not None
                and probe[0] == (bounds, entry, "arrived") and abs(dx) <= min(1., (right - left) * .5)):
            # A second inside reading can corroborate the first crossing through one pixel of quantization.
            arrived = True
        passed_opposite_edge = goal is not None and (x > right if entry == "right" else x < left)
        sample_region = "arrived" if arrived else "overshot" if passed_opposite_edge else "inward"
        confirmed, previous_x = self._patrol_position_vote((bounds, entry, sample_region), stamp, x, y)
        if arrived:
            self._pause_patrol_return(now)
            if confirmed and previous_x is not None:
                self._patrol_bounds_probe = self._patrol_return_goal = None
                return None
            return {"event": "route_bounds_wait_position"}
        if not confirmed:
            self._pause_patrol_return(now)
            return {"event": "route_bounds_wait_position"} if goal is not None else None

        player = self._vision_player()
        status = self._combat_player_status(player)
        observation = (None if cleared_combat_frame else
                       self._patrol_attack_evidence(now, player, status, include_empty=True,
                                                    adjacent_only=goal is not None))
        if observation is not None and observation[1]:
            if status == "confirmed":
                self._patrol_role_recheck_until = None
            if status == "confirmed" or self._smart_active:
                self._patrol_return_side = None
                if self._smart_turn_request is None:
                    self.kc.release("left")
                    self.kc.release("right")
                return {"event": "route_bounds_combat", "observation": observation}
            if self._hold_patrol_for_role_confirmation(now):
                return {"event": "route_bounds_wait_combat"}

        turn_hold_until = self._patrol_turn_hold_until(now)
        attack_hold_until = max(getattr(self, "_smart_burst_tap_end", 0.),
                                self._normal_turn_attack_until, self._smart_burst_until)
        if now < max(turn_hold_until, attack_hold_until):
            self._patrol_return_side = None
            if self._smart_turn_request is None:
                self.kc.release("left")
                self.kc.release("right")
            elif now >= turn_hold_until:
                self._pause_smart_turn(now, reason="route_bounds_wait_attack")
            return {"event": "route_bounds_wait_attack"}
        if self._smart_active:
            self._patrol_return_side = None
            if status == "confirmed" and observation is not None:
                # Let the combat loop count distinct clear frames after its normal hold.
                return {"event": "route_bounds_combat", "observation": observation}
            clear_until = max(self._smart_clear_hold_until(), self._smart_symmetric_turn_until)
            if now < clear_until + .25:
                self._pause_smart_turn(now, reason="route_bounds_wait_clear")
                return {"event": "route_bounds_wait_clear"}
        if (self._smart_active or self._smart_role_wait_deadline is not None
                or self._smart_turn_request is not None or self._smart_released_turn is not None):
            self._smart_exit(None, turn_reason="route_bounds_return")
        self._nav_pause_t = 0.
        if goal is not None and self._patrol_return_side is None:
            self._stuck_last_x = self._stuck_last_y = None
            self._stuck_last_move_t = now
        if self._check_stuck(x, y, now):
            self._patrol_bounds_probe = self._patrol_return_side = None
            return {"event": "enter_stuck"}
        side = "right" if dx > 0 else "left"
        self._patrol_return_goal = (bounds, entry, destination)
        self._patrol_return_side = side if self._human_hold_dir(side, now) else None
        return {"event": "route_bounds_return"}

    def _wait_for_patrol_target(self, point, now, player, status):
        if (not self._patrol_can_handoff(now) or self.blind_attack or not self.vision_enabled
                or not self._model_wanted() or not self.tgt or status != "confirmed"
                or self._smart_active or self._smart_turn_request is not None
                or self._smart_released_turn is not None or self._patrol_return_goal is not None
                or now < max(self._buff_cast_until, self._route_recovery_next_at, self._directional_edge_until,
                             self._smart_burst_until, getattr(self, "_smart_burst_tap_end", 0.),
                             self._normal_turn_attack_until)):
            return False
        x, y = point
        if (x is None or y is None or not math.isfinite(x) or not math.isfinite(y)
                or self._layer_of(y) != self._layer_of(self.tgt[1])
                or not .70 <= self._dot_confidence <= 1. or not 0 <= now - self._dot_sample_at <= .25):
            return False
        bounds = self._patrol_lane_bounds(y)
        if self._patrol_bounds_probe is not None or (bounds is not None and not bounds[1] <= x <= bounds[2]):
            return False
        vision = self._vision or {}
        wall_now = time.time()
        stamp = vision.get("capture_ts", vision.get("frame_ts", 0.))
        captured = (vision.get("timing") or {}).get("captured_mono")
        if (vision.get("provisional_role_frame") or not 0 <= wall_now - stamp <= .25
                or (captured is not None and not 0 <= now - captured <= .25)):
            return False

        pbox = player.bbox
        regular_current = (vision.get("regular_monsters_current")
                           and isinstance(vision.get("monsters"), (tuple, list)))
        if self.attack_pattern == "group":
            if self._group_observation_required(vision):
                packet = self._current_group_observation(vision, wall_now)
                if (packet is None or not isinstance(packet.get("live_mobs"), (tuple, list))
                        or captured is None or packet.get("captured_mono") != captured
                        or packet.get("owner_state") != "confirmed" or packet.get("owner_bbox") != tuple(pbox)):
                    return False
            elif not regular_current:
                return False
            return self._group_mobs_in_box(pbox) == []

        if vision.get("directional_observation") is not None:
            packet = self._current_directional_observation(vision, now, wall_now)
            if (packet is None or not isinstance(packet.get("live_mobs"), (tuple, list))
                    or packet.get("position_source") != "confirmed" or packet.get("owner_bbox") != tuple(pbox)):
                return False
            mobs, dying = packet["live_mobs"], packet.get("dying_mobs", ())
        elif regular_current:
            mobs, dying = self._vision_monsters(), ()
        else:
            return False
        left, _, right, _ = attack_box_bounds(pbox, self.attack_range_px, self.attack_box_h)
        return not any(len(mob) >= 5 and mob[3] > 0 and mob[4] > 0 and left <= mob[1] + mob[3] * .5 <= right
                       and self._same_layer(pbox, mob) and self._box_y_ok(mob, pbox)
                       and self._group_live_target(mob, dying) for mob in mobs)

    def _cruise(self, ok, p):
        r = {"event":"cruising"}
        if self.stand_mode and self._stand_attack_jump_until > time.monotonic():
            x_limit = self.ARRIVE_X_THRESHOLD * 2.0 - 1.0
            if (ok and p and self.tgt and abs(p[0] - self.tgt[0]) <= x_limit
                    and p[1] - self.tgt[1] <= self.ARRIVE_Y_DOWN_PX):
                return {"event": "stand_jump_attack"}
            self._stand_attack_jump_until = 0.0
            self.kc.clear_jump_attack()
        # ★★★ 2026-10-08（用户要求的唯一规则）：每帧先算"黄点还在不在巡航点到达范围内"。
        #   在范围内 -> 下面走站桩分流；出范围 -> 整段跳过，完整走正常巡航
        #   （水平走 / 爬绳 / 下跳 / 防卡死都可用），由巡航把人带回点位。就这一条。
        try:
            if getattr(self, "stand_mode", False) and self.tgt and p:
                # ★★★ 2026-10-08（用户要求）：站桩的"在点位范围内"**左右各收窄 1px**。
                #   口径 = ARRIVE_X_THRESHOLD * 2 - 1（阈值 2 时 = 3px；无论阈值取多少，
                #   都比原来**少 1 像素**）。小平台上原来要偏出 2*阈值 才交给巡航，往往已经
                #   贴边 —— 收窄 1px，稍微偏一点就交给巡航把人拉回点位中心，不容易掉下去。
                #   纵向仍然是 ±3px（用户只要求收窄左右）。
                _arr_x = float(getattr(self, "ARRIVE_X_THRESHOLD", 2) or 2) * 2.0 - 1.0
                # ★ 站桩"在位"判定：纵向与巡航同一口径 —— 向上 3px、向下 1px（用户要求）。
                #   纵向偏差不再靠放宽容差，而是靠"站桩支持上/下跳"去补齐。
                _sdy = float(self.tgt[1]) - float(p[1])
                self._stand_in_point = (
                    abs(float(self.tgt[0]) - float(p[0])) <= _arr_x
                    and (-float(getattr(self, "ARRIVE_Y_UP_PX", 3)) <= _sdy
                         <= float(getattr(self, "ARRIVE_Y_DOWN_PX", 1))))
                # ★★★ 2026-10-13（用户实测："下跳到巡航点之后还是不会打怪，只会愣着，
                #   也没有先挪动一下方向；被怪撞一下就又会打怪"）：
                #   下跳函数最后会把 sub_st 切到 **NAV_JUMP_VERIFY（下跳验证）**，而站桩分支
                #   只在 sub_st 正常时才执行 —— 状态卡在"验证态"时，站桩**既不点按朝向也不放技能**；
                #   被怪撞一下 y 变了，验证态自己结束，站桩才恢复。就是上面描述的现象。
                #   修法：只要**黄点在点位容差内**（人已经站在点位上了），就把残留的
                #   纵向子状态（下跳/下跳验证）清干净，回到水平导航，让站桩正常接管；
                #   顺便复位"点按过一次朝向"，这样落地后会**先点按一次方向**再放技能。
                if self._stand_in_point and self.sub_st in (self.NAV_JUMP_DOWN,
                                                            self.NAV_JUMP_VERIFY):
                    self.sub_st = self.NAV_HORIZ
                    try:
                        self._jd_reset()
                    except Exception:
                        pass
                    self._stand_dir_tapped = False      # 让站桩重新点按一次朝向
                    self._stand_jd_on = False
                    self._stand_jd_tapped = False
                    try:
                        self.kc.release("down")
                    except Exception:
                        pass
                    self.log("🪂 站桩：已落到点位（下跳验证结束）→ 交回站桩，先点按朝向再放技能")

                # ★★★ 2026-10-13（用户要求：站桩也要支持下跳；用户实测"只有日志不会跳"）
                #   上一版用 _enter_jump_down() 切 sub_st=NAV_JUMP_DOWN —— 但站桩在
                #   "离开点位"时每帧都会被强制拉回水平导航，那个子状态**立刻被清掉**，
                #   于是只剩日志、人不动。
                #   现在照用户的话办：**把巡航那套下跳手法原样搬进来** ——
                #   不切 sub_st，直接逐帧推进 _state_jump_down()（它自己会：
                #   先水平对齐 -> 按住下 JUMP_DOWN_HOLD_SEC -> 按跳 -> 保持到
                #   JUMP_DOWN_RELEASE_SEC 松开 -> 进下跳验证等落地）。
                #   落地后黄点自然回到点位容差内，又进站桩分支继续放技能。
                _above = (not self._stand_in_point) and \
                    _sdy > float(getattr(self, "ARRIVE_Y_UP_PX", 3))
                if _above:
                    try:
                        _same_layer = (self._layer_of(float(p[1]))
                                       == self._layer_of(float(self.tgt[1])))
                    except Exception:
                        _same_layer = True
                    _near_x = abs(float(self.tgt[0]) - float(p[0])) <= max(10.0, _arr_x)
                else:
                    _same_layer = _near_x = False
                if _above and _same_layer and _near_x:
                    if not getattr(self, "_stand_jd_on", False):
                        self._stand_jd_on = True
                        self._stand_jd_t0 = time.monotonic()
                        self._stand_jd_tapped = False
                        try:
                            self._enter_jump_down(from_stand=True)   # 只用来初始化 jd_* 状态
                        except Exception:
                            pass
                        self.log("🪂 站桩：黄点在点位上方 %.0fpx（点位 y=%.0f 当前 y=%.0f）"
                                 "→ 用巡航那套下跳手法下去（按住下%.1fs -> 按跳 -> 保持%.1fs）"
                                 % (_sdy, float(self.tgt[1]), float(p[1]),
                                    float(getattr(self, "JUMP_DOWN_HOLD_SEC", 0.3)),
                                    float(getattr(self, "JUMP_DOWN_RELEASE_SEC", 0.5))))
                    # 超时保护：N 秒还没落到点位层就放弃这次下跳，交回巡航（它有自己的兜底）
                    if (time.monotonic() - float(getattr(self, "_stand_jd_t0", 0.0))
                            > float(getattr(self, "STAND_JUMP_DOWN_MAX", 4.0))):
                        self._stand_jd_on = False
                        try:
                            self.kc.release("down")
                        except Exception:
                            pass
                        self.log("⚠️ 站桩下跳 %.1f 秒没落到点位（当前 y=%.0f，点位 y=%.0f）"
                                 "→ 放弃，交回巡航处理"
                                 % (float(getattr(self, "STAND_JUMP_DOWN_MAX", 4.0)),
                                    float(p[1]), float(self.tgt[1])))
                        r["event"] = "stand_jump_down_timeout"
                        return r
                    # ★★★ 2026-10-13（实测抓到的 bug）：巡航里 _state_jump_down 只会被
                    #   调用**一次**（按跳后子状态切到"下跳验证"，就不再进来了）；
                    #   站桩是**逐帧**调用它，于是每帧都重新按跳（实测 60 帧按了 57 次）。
                    #   所以这里自己记一个"已经按过跳"的标记：按过就只等落地，不再按。
                    if not getattr(self, "_stand_jd_tapped", False):
                        try:
                            self._state_jump_down(float(p[0]), float(p[1]), self.tgt)
                            if getattr(self, "_jd_tap_t", None):
                                self._stand_jd_tapped = True     # 已经跳出去了
                        except Exception as _e:
                            self._stand_jd_on = False
                            self.log("⚠️ 站桩下跳推进异常：%r" % (_e,))
                            r["event"] = "stand_jump_down_fail"
                            return r
                        r["event"] = "stand_jump_down"
                    else:
                        # 已经按过跳：松开"下"键，安静等黄点落下来（y 变大）
                        try:
                            self.kc.release("down")
                        except Exception:
                            pass
                        r["event"] = "stand_jump_down_wait"
                    return r
                if getattr(self, "_stand_jd_on", False):
                    # 已经回到点位容差内 / 或落到下面去了 -> 结束这次站桩下跳
                    self._stand_jd_on = False
                    self._stand_jd_tapped = False
                    try:
                        self.kc.release("down")
                    except Exception:
                        pass

                # ★ 2026-10-12：出了点位 -> 复位"点按过一次朝向"，下次进来再点按一次
                #   （在位期间绝不重复按方向键，人就不会被自己的转身带出平台）
                if not self._stand_in_point:
                    self._stand_dir_tapped = False
            elif getattr(self, "stand_mode", False):
                self._stand_in_point = False
                self._stand_dir_tapped = False     # ★ 2026-10-12：拿不到坐标也算"不在点位"
            else:
                self._stand_in_point = True
        except Exception:
            self._stand_in_point = True
        # ★★★ 站桩模式：**巡航整条路彻底不走**（用户要求：站桩不启动巡航）。
        #   这里在 `_cruise` 的**入口第一行**就分流到 `_stand_hold`（站桩唯一的处置函数），
        #   也就是说：`_tgt_repick_after` 换点、`_climb_ready` 爬绳、`_smart_attack_tick`
        #   智能打怪（追怪）、`_nav_pause_freeze` 停表、`_check_stuck` 防卡死、
        #   `NAV_*` 全部子状态（水平导航/爬绳/下跳/下跳验证/纵向对齐/防卡死自救）、
        #   反向看门狗、盲走、下跳对齐……**在站桩下都是不可达代码**。
        #   为什么做成"入口分流"而不是在下游加 if：下游任何一处写漏就是一个"走出平台边缘"。
        #   （`_pick_next_target` / `_enter_climbing` / `_enter_vert_align` /
        #     `_enter_jump_down` / `trigger_road_attack` / `_smart_attack_tick` /
        #     `_climb_gate_ok` / `_check_stuck` / `_state_stuck` 各自也都有独立的
        #     stand 拦截，属于第二层防线；KeyCtrl 的 StandGate 是第三层。）
        # ★★★ 2026-10-08（用户要求的唯一规则）：**只有黄点还在巡航点到达范围内**才走站桩分流；
        #   一旦出了范围（横向跑开 / 掉到别的层 / 被打飞），这里**整段跳过** ——
        #   后面的正常巡航（水平走 / 爬绳 / 下跳 / 防卡死）全部可用，由巡航自己把人带回点位。
        #   回到范围内时，这个 if 自然又成立，立刻恢复站桩（不需要任何"收网/完成"判断）。
        # ★★★ 2026-10-08（用户实测："站桩出了巡航点不会马上回去，而是会愣住"）：
        #   根因：出了点位后只是"不再走站桩分支"，但**状态机没人推回巡航导航** ——
        #   如果 sub_st 还停在站桩期间留下的非导航状态（纵向对齐/爬绳收尾/智能打怪接管…），
        #   结果就是：站桩不跑、巡航导航也不跑 -> 人愣在原地不动。
        #   这里强制回到水平导航（站桩点就是 self.tgt，导航会把黄点带回点位）。
        if (getattr(self, "stand_mode", False)
                and not getattr(self, "_stand_in_point", True)):
            try:
                # ★★★ 2026-10-08（用户实测："站桩爬绳以后马上就不动了"—— 是我上一版防愣住太粗暴）：
                #   纵向动作（爬绳/纵向对齐/下跳）进行中**绝不许干预** —— 否则每帧强制切回
                #   水平导航，等于把正在爬的绳子当场打断，人就停在原地了。
                #   只在这些动作**没在跑**的时候才拉回水平导航（那才是"愣住"的场景）。
                _jp_busy = (getattr(self, "sub_st", None)
                            in (getattr(self, "NAV_CLIMBING", "climbing"),
                                getattr(self, "NAV_VERT_ALIGN", "vert_align"),
                                getattr(self, "NAV_JUMP_DOWN", "jump_down")))
                if not _jp_busy and getattr(self, "sub_st", None) != self.NAV_HORIZ:
                    self._enter_nav_horiz()
            except Exception:
                pass
        if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
            _g = self._stand_gate_ref()
            _g.refresh_keys()
            _g.enabled = True
            if not ok or not p:
                # ★ 没有可信坐标：先把**回正自己按着的那一侧**松掉，再清状态。
                #   （`_stand_release_turn_keys()` 只会松"不是回正方向"的那一侧，
                #     所以必须在清 `_stand_recenter_dir` 之前显式松回正键，
                #     否则那一侧的方向键会残留到闸门的定时松开才抬起来。）
                _rc = getattr(self, "_stand_recenter_dir", None)
                if _rc:
                    try:
                        self.kc.release(_rc)
                    except Exception:
                        pass
                self._stand_recenter_dir = None          # 没有可信坐标 -> 绝不盲走
                # ★ force=True：没有可信坐标 -> 连正在按着的那一次转身也立刻松开（绝不盲走）
                self._stand_release_turn_keys(force=True)
                return {"event": "stand_no_position"}
            _t = self.tgt
            if not _t:
                self._stand_release_turn_keys(force=True)   # 同上：没有目标点 -> 立刻停手
                return {"event": "stand_no_target"}
            return self._stand_hold(p[0], p[1], _t)
        # ★ Bug③：反向看门狗上一帧丢弃了可疑坐标 -> 那一帧不换点，这里等坐标重新锁定
        #   之后再换（换点必须基于可信坐标，否则算出来的"上一目标层"是错的）。
        #   坐标一直没回来就按住不动继续等，绝不拿旧坐标盲走。
        if self._tgt_repick_after:
            if not ok or not p or self._dot_sample_at <= self._tgt_repick_after:
                self.last = None
                self.kc.release("left"); self.kc.release("right")
                r["event"] = "wait_relock"
                return r
            self._tgt_repick_after = 0.0
            self._pick_next_target()
            self._enter_nav_horiz()
            r["event"] = "repick_after_relock"
            return r
        if self._recorded_drop_active() and self.tgt:
            if ok and p and p[0] is not None and p[1] is not None:
                x, y = p
                if self.sub_st == self.NAV_JUMP_DOWN:
                    start_y = self._jump_start_y
                    fall_started = y - start_y > self.JUMP_FALL_DY
                    near_landing = (abs(y - self.tgt[1]) <= 2
                                    and self._layer_of(y) == self._layer_of(self.tgt[1]))
                    if not fall_started and not near_landing:
                        if self._check_stuck(x, y, time.monotonic()):
                            return {"event": "enter_stuck"}
                        return self._state_jump_down(x, y, self.tgt)
                    self.kc.release_all()
                    self._jd_down_t = None
                    self._enter_jump_verify()
                    self._jump_start_y = start_y
                return self._state_jump_verify(x, y, self.tgt)
            self.kc.release_all()
            self._jd_down_t = None
            self._recorded_drop_near = None
            if self.lost_t and time.monotonic() - self.lost_t > self.LOST_RESET_TIMEOUT:
                self._enter_nav_horiz()
            return {"event": "jump_wait_position"}

        now = time.monotonic()
        player = self._vision_player()
        status = self._combat_player_status(player)
        if self._patrol_role_recheck_until is not None and status == "confirmed":
            vision = self._vision or {}
            captured = vision.get("capture_ts", vision.get("frame_ts", 0.))
            if not vision.get("provisional_role_frame") and 0 <= time.time() - captured <= .25:
                self._patrol_role_recheck_until = None
        patrol_return = self._patrol_bounds_return(ok, p)
        patrol_observation = None
        if patrol_return is not None:
            if patrol_return["event"] != "route_bounds_combat":
                return patrol_return
            patrol_observation = patrol_return["observation"]
        elif (status == "estimated" and not self._smart_active and self.tgt and self._patrol_can_handoff(now)
              and now >= max(self._route_recovery_next_at, self._buff_cast_until, self._directional_edge_until,
                             getattr(self, "_smart_burst_tap_end", 0.), self._normal_turn_attack_until)
              and (self._patrol_role_recheck_until is None or now < self._patrol_role_recheck_until)
              and self._patrol_attack_evidence(now, player, status)
              and self._hold_patrol_for_role_confirmation(now)):
            return {"event": "patrol_wait_combat"}

        # 智能打怪覆盖层：优先接管（面向怪物+攻击），未接管则继续导航
        #   ★★ 爬绳状态是**硬闸**（用户要求）：人一旦进入爬绳状态，
        #      除了防卡死，其它任何状态都不许插手 —— 连 _smart_attack_tick() 都不调用。
        #      为什么必须在这里拦：_smart_attack_tick 内部虽然也有一条
        #      "sub_st == NAV_CLIMBING 就让路"的规则，但只要中途有任何路径把 sub_st
        #      改回 NAV_HORIZ（爬绳超时/跳失败换点/防卡死脱困都会），或者进入爬绳状态
        #      的那一帧顺序稍有偏差，怪一进红框就会把它抢走：上键被松开 -> 人从绳子上掉下来。
        #      所以这里不看它内部规则，直接不让它跑。
        if self.sub_st != self.NAV_CLIMBING:
            smart = (self._smart_attack_tick(patrol_observation=patrol_observation)
                     if patrol_observation is not None else self._smart_attack_tick())
            if smart is not None:
                # ★ 用户要求：一进智能打怪就"停表"（和爬绳共用同一套停表逻辑）
                self._nav_pause_freeze()
                # ★★ 防卡死也要"停表"：智能打怪期间人本来就站着打怪，
                #   不把基准清零的话，打完怪恢复巡航的第一帧就是
                #   "now - 上次移动 >= 3 秒" -> 立刻误判卡死 -> 乱跳乱换点。
                #   （_check_stuck 里也有 _smart_active 冻结分支，但接管时 _cruise
                #     已经 return 了、走不到那里，所以必须在这里清。）
                self._stuck_last_x = None
                self._stuck_last_y = None
                self._stuck_last_move_t = time.monotonic()
                self._stuck_phase = "none"
                self._stuck_jump_count = 0
                self._stuck_down_jump_count = 0
                # 已经在防卡死自救里的话也一并拉出来，别打怪打到一半还在跳
                was_horizontal = self.sub_st == self.NAV_HORIZ
                if self.sub_st == self.NAV_STUCK:
                    self.sub_st = self.NAV_HORIZ
                if smart["event"] == "smart_wait_role" and ok and p:
                    if (self._subway_lost_role_recovery(p)
                            or was_horizontal and self._route_lost_role_recovery(p)):
                        return {"event": "smart_recover_role"}
                if smart["event"] != "smart_wait_role" or not (ok and p and was_horizontal):
                    self._route_recovery_probe = None
                    if (smart["event"] == "smart_wait_role" and self._route_recovery_attempts < 2
                            and (self.map_cfg or {}).get("cw_map_id") != "010003068"):
                        blocker = "minimap_position_unavailable" if not (ok and p) else "non_horizontal_nav"
                        self._log_route_recovery_wait(time.monotonic(), self._vision_player(), blocker)
                return smart
            if patrol_observation is not None and not patrol_observation[1]:
                patrol_return = self._patrol_bounds_return(ok, p, cleared_combat_frame=True)
                if patrol_return is not None and patrol_return["event"] != "route_bounds_combat":
                    return patrol_return
        else:
            # ★ 爬绳状态：不跑智能打怪，但必须把它自己的状态清干净。
            #   为什么非清不可：_smart_active 留在 True 的话，_check_stuck 里那条
            #   "打怪期间冻结防卡死"的分支会被误触发 —— 结果爬绳里卡死也不触发防卡死，
            #   而防卡死恰恰是用户指定"爬绳里唯一允许触发"的东西。
            #   _smart_release_for_climb() 只清智能打怪自己的状态 + 松开它按着的方向键，
            #   绝不动上键（爬绳全程要按着上）。
            try:
                self._smart_release_for_climb()
            except Exception:
                pass
        # 水平巡航先给智能打怪接管，起跳后由更新循环推进到动作结束。
        if ok and p and self._try_start_jump_point(p):
            return {"event": "jump_point"}
        climb = self._climb_ready(ok, p)
        if climb is not None:
            _, target_layer, current_layer = climb
            self.kc.release("left")
            self.kc.release("right")
            if not self._enter_climbing(p[0], target_layer, current_layer):
                return r
            self._nav_pause_freeze()
            return self._state_climbing(p[0], p[1], self.tgt)
        now = time.monotonic()
        if getattr(self, "wait_when_no_mob", False) and ok and p and self._wait_for_patrol_target(p, now, player, status):
            self.kc.release("left")
            self.kc.release("right")
            self._nav_pause_freeze()
            self._stuck_last_x = self._stuck_last_y = None
            self._stuck_last_move_t = now
            return {"event": "wait_no_mob"}
        self._nav_pause_t = 0.0     # 没在打怪 -> 下一次打怪重新开始计停表
        if self.sub_st is None:
            self._enter_nav_horiz()
        if not ok or not p:
            # 没有可信坐标的空窗期无法判断是否真的卡死，冻结防卡死基准，
            # 避免“丢失几秒→重新锁定的第一帧被误判3秒未动而乱跳”
            self._stuck_last_x = None
            self._stuck_last_y = None
            self._dir_watch = None
            if self.lost_t and (time.monotonic() - self.lost_t > self.LOST_RESET_TIMEOUT):
                self.kc.release_all(); r["event"] = "lost_reset"
                self.log("⚠️ 定位丢失>1s，重置导航状态")
                self._enter_nav_horiz()
                self.lost_t = None
                return r
            # 纵向对齐/爬绳有自己的按键编排，丢帧时不得注入左右键，
            # 否则会按住一个纵向对齐永不释放的横向键（导致横向漂移/Alt跳异常）
            if self.sub_st in (self.NAV_VERT_ALIGN, self.NAV_CLIMBING):
                self.kc.release("left"); self.kc.release("right")
                r["event"] = "blind_skip_vertical"
                return r
            # 定位不可信时绝不能拿“冻结的旧坐标”一直朝一个方向走（旧坐标不变→dx符号不变
            # →会永远单向冲过头，表现为“一直往左/右走”）。只给0.8秒短缓冲沿最后方向走，
            # 超过就原地停住等重新锁定；也不再按系统时间左右乱摆。
            if (self.last and self.tgt
                    and self._recorded_drop_column(*self.last, self.tgt) is not None):
                self.kc.release("left"); self.kc.release("right")
                r["event"] = "jump_wait_position"
                return r
            _bt = self._blind_move_t
            _grace = (_bt is not None) and (time.monotonic() - _bt < 0.8)
            if _grace and self.last and self.tgt:
                dx = self.tgt[0] - self.last[0]
                if abs(dx) > 5:
                    self._do_horiz_nav(dx, allow_dash=False)
                else:
                    self.kc.release("left"); self.kc.release("right")
                r["event"] = "moving_blind_grace"
            else:
                self.kc.release("left"); self.kc.release("right")
                r["event"] = "blind_hold"
            return r

        x, y = p
        if x is None or y is None:
            r["event"] = "partial_position_loss"
            return r
        tgt = self.tgt
        if not tgt:
            self._pick_next_target(); return r

        tgt_layer = self._layer_of(tgt[1])
        cur_layer = self._layer_of(y)

        # 拟人随机发呆：仅在同层水平导航途中触发；爬绳/纵向对齐/防卡死/攻击都不受影响
        if self.sub_st == self.NAV_HORIZ:
            _inow = time.monotonic()
            if _inow < self._idle_until:
                self._stuck_last_x = None; self._stuck_last_y = None  # 发呆不计入防卡死
                self.kc.release("left"); self.kc.release("right")
                r["event"] = "human_idle"
                return r
            if getattr(self, "human_idle_on", True) and self._next_idle_t \
                    and _inow >= self._next_idle_t:
                self._idle_until = _inow + Human.idle_dur()
                self._next_idle_t = self._idle_until + Human.next_idle_gap()
                self.kc.release("left"); self.kc.release("right")
                self.log(f"🤔 随机发呆{self._idle_until-_inow:.1f}秒")
                r["event"] = "human_idle"
                return r

        # 全局到达检测：左右 ≤4（站桩 ≤2）、向上 ≤7、**向下 ≤1** —— 判据见 _arrive_box_ok()
        # ★★ 2026-10-06（用户问的"巡航点有没有加向上 4px 的到达补偿"）：加了。
        #   读坐标时已经按 player_feet_offset_px 把"黄点≈角色中心"补成"脚底"，
        #   所以黄点**可能比巡航点高一截**（补过头的那几像素 / 本来偏移更小的情况）。
        #   原来只有 ±ARRIVE_Y_THRESHOLD(3px) 的对称容差 -> 偏高 4px 就永远"到不了点"。
        #   现在做成**不对称**：向上多给 offset 像素，向下保持原样（向下放宽会误判到上一层）。
        # ★ 2026-10-08（用户要求删掉脚底补偿）：到点容差恢复**对称** ±ARRIVE_Y_THRESHOLD。
        # ★★★ 2026-10-08【回滚事故修复】：到点判定的"向上放宽"被我随脚底补偿一起删掉了 ->
        #   黄点比巡航点高几像素时**永远判不到达**（用户实测：到点不判定、不换点、原地不动）。
        #   这里恢复向上放宽，但用**固定 4px**，不再读取已废弃的 player_feet_offset_px
        #   （保持"编辑器取多少就认多少"的口径：坐标不加减，只在判到达时给一点容差）。

        # ★★★ 2026-10-08【本次修复的重点】：**去掉 tgt_layer == cur_layer 这个硬条件**。
        #   用户实测：小地图上黄点已经站在巡航点上了，却永远判不到达、原地不动。
        #   原因：这条判层是**多余的**（下面的 Y 窗口 -向上容差 ~ +向下容差 已经保证高度正确，
        #   层与层之间至少相差 8px，不可能串层），却是**脆弱的** —— 判层依赖 layer_bounds，
        #   读数/边界差 1px 就直接 False（尤其在地图工坊改过点位之后）。
        #   现在只看：水平在容差内 且 Y 在 (-向上容差 ~ +向下容差) 内。
        # ★ 2026-10-12：判据抽成 _arrive_box_ok()（向下容差单独收紧到 1px，可单测）。
        if self.sub_st != self.NAV_CLIMBING and self._arrive_box_ok(x, y, tgt):
            if self.sub_st != self.NAV_HORIZ or self.st != self.ATTACK:
                self.kc.release_all()
                self._stuck_last_x = None
                # ★ 2026-10-08：和主分流一致 —— 只在"点位范围内"才走站桩
                if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
                    # ★ 站桩模式：到了就站住，不再换点。
                    #   红框里有怪由智能打怪/盲打处理；偏离航点则点按方向键挪回去。
                    return self._stand_hold(x, y, tgt)
                self._mark_recorded_arrival(x, y, tgt)
                if not self.blind_attack:
                    # 盲打关闭：到达巡航点不打怪，直接换下一个点继续巡航（由智能打怪接管）
                    self._pick_next_target()
                    self._enter_nav_horiz()
                    _now_a = time.monotonic()
                    if _now_a - getattr(self, "_arrived_log_t", 0.0) > 3.0:
                        self._arrived_log_t = _now_a
                        self.log(f"✅ 到达航点 {tgt}（盲打关闭，继续巡航）")
                    r["event"] = "arrived_skip_attack"
                    return r
                dx = tgt[0] - x
                self.attack_dir = "right" if dx > 0 else "left"
                self.attack_phase = 0
                self._phase_min_dur = self._rand_min_dur()
                self.st = self.ATTACK; self.at_t0 = time.monotonic()
                self._attack_first_tap_t = time.monotonic() + Human.reaction()
                self._next_atk_tap_t = 0.0
                self._attack_jump_until = 0.0
                self.kt = None
                self.sub_st = None
                self._pick_attack_key()
                _now_a = time.monotonic()
                if _now_a - getattr(self, "_arrived_log_t", 0.0) > 3.0:
                    self._arrived_log_t = _now_a
                    self.log(f"✅ 到达航点 {tgt}，开始攻击 (面向: {self.attack_dir}, 技能: {self._cur_attack_key})")
                r["event"] = "arrived_attack"
                return r

        # 防卡死状态优先处理
        if self.sub_st == self.NAV_STUCK:
            return self._state_stuck(x, y, tgt)

        # 统一防卡死检测（水平/爬绳/纵向对齐/下跳都允许触发，触发后交回智能巡航）
        if self.sub_st in (self.NAV_HORIZ, self.NAV_CLIMBING, self.NAV_VERT_ALIGN, self.NAV_JUMP_DOWN):
            if self._check_stuck(x, y, time.monotonic()):
                return {"event": "enter_stuck"}

        # 爬绳状态优先处理：防止跳跃瞬间误判层级导致进入闪现逻辑
        if self.sub_st == self.NAV_CLIMBING:
            return self._state_climbing(x, y, tgt)

        # 层间移动逻辑（注意：必须独立于防卡死检测，不能用elif！）
        if tgt_layer > cur_layer:
            # 向上移动
            if self.sub_st == self.NAV_VERT_ALIGN:
                return self._state_vert_align(x, y, tgt)
            if self.sub_st == self.NAV_CLIMBING:
                return self._state_climbing(x, y, tgt)
            # 是否支持闪现？
            if cur_layer in self.flash_edges and self.fast_move and self.move_type == "闪现":
                if self.sub_st != self.NAV_VERT_ALIGN:
                    self._enter_vert_align("up", tgt)
                return self._state_vert_align(x, y, tgt)
            else:
                # 需要爬绳，先水平对齐爬绳点
                cp = self._pick_active_climb_point(x, tgt_layer, cur_layer)
                if not cp:
                    if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
                        # ★ 站桩点在上方、本层又没爬绳点 -> 提示用户，站着别乱动
                        self.kc.release("left"); self.kc.release("right")
                        if not getattr(self, "_stand_norope_logged", 0) or \
                                time.monotonic() - self._stand_norope_logged > 15:
                            self._stand_norope_logged = time.monotonic()
                            self.log("⚠️ 站桩点在第%d层上方，但本层没有爬绳点，无法自动上去 —— "
                                     "请手动走到巡航点，或在地图工坊里给这一层加一个爬绳点"
                                     % tgt_layer)
                        r["event"] = "stand_no_rope"
                        return r
                    self.log(f"⚠️ 第{cur_layer}层无爬绳点且不支持闪现，切换巡航点")
                    self._pick_next_target()
                    self._enter_nav_horiz()
                    return r
                # 水平靠近爬绳点（up由爬绳状态自己控制）
                if x < cp[0]:
                    self.kc.hold("right"); self.kc.release("left")
                elif x > cp[0]:
                    self.kc.hold("left"); self.kc.release("right")
                else:
                    self.kc.release("left"); self.kc.release("right")
                # ★ 进入爬绳：和起跳共用同一个闸门 _climb_gate_ok（详见该方法注释）
                if self._climb_gate_ok(x, y, cp, cur_layer):
                    if self.sub_st != self.NAV_CLIMBING:
                        if not self._enter_climbing(x, tgt_layer, cur_layer):
                            return r
                    return self._state_climbing(x, y, tgt)
                # ★ 站在爬绳点 x 上、起跳闸门却过不了 -> 必须让用户看见原因
                #   （以前这里完全静默，用户只能看到"人在绳子旁边站着不动、日志空白"）。
                #   常见原因：地图里这一层的爬绳点 y 被点在了"层与层之间"，
                #   而不是本层平台高度 -> 黄点永远进不了 ±CLIMB_STAND_Y_WINDOW 窗口。
                r["event"] = "climb_align"
                return r

        elif tgt_layer < cur_layer:
            # 向下移动
            if self.sub_st == self.NAV_VERT_ALIGN:
                return self._state_vert_align(x, y, tgt)
            if self.sub_st == self.NAV_JUMP_VERIFY:
                return self._state_jump_verify(x, y, tgt)
            # 是否支持闪现？
            if (cur_layer - 1) in self.flash_edges and self.fast_move and self.move_type == "闪现":
                if self.sub_st != self.NAV_VERT_ALIGN:
                    self._enter_vert_align("down", tgt)
                return self._state_vert_align(x, y, tgt)
            else:
                # 需要下跳，水平对齐后下跳
                # ★ 判据必须和 _state_jump_down 里的 `abs(dx) > ARRIVE_X_THRESHOLD` 一模一样：
                #   原来这里用 self.climb_thresh(5)，而 _state_jump_down 用 4 ->
                #   |dx| = 5 这一条缝里"这边说没对齐、那边说没到点"，人就在缝里来回蹭，
                #   而且每蹭出容差一次 `_jd_down_t` 就被作废一次 -> "按住下"永远攒不满
                #   0.3 秒 -> 跳键永远按不下去（Bug①，120 秒静默死循环）。
                drop_x, tolerance = self._drop_alignment(x, y, tgt)
                recorded_drop = self._recorded_drop_column(x, y, tgt) is not None
                if abs(drop_x - x) > tolerance:
                    self._do_horiz_nav(drop_x - x, tolerance=tolerance, allow_dash=not recorded_drop)
                    # _do_horiz_nav 会松开「下」-> 这一轮的"按住下"计时作废，重新起表
                    self._jd_down_t = None
                    r["event"] = "jump_align"
                    return r
                # 进入下跳
                if self.sub_st != self.NAV_JUMP_DOWN:
                    self._enter_jump_down(previous_y=y if recorded_drop else None)
                return self._state_jump_down(x, y, tgt)

        # 同层，水平导航
        if self.sub_st == self.NAV_HORIZ:
            return self._state_nav_horiz(x, y, tgt)
        self._enter_nav_horiz()
        return self._state_nav_horiz(x, y, tgt)

    def _enter_nav_horiz(self):
        self.kc.release_all()  # 确保进入水平导航前无残留按键
        self._dir_watch = None
        self._jump_start_y = None
        self.sub_st = self.NAV_HORIZ; self._nav_t0 = time.monotonic()
        self._last_y = None; self._y_unchanged_t = None
        self._stuck_last_x = None
        self._stuck_phase = "none"
        self._stuck_jump_count = 0
        self._stuck_down_jump_count = 0
        # M4修复：重置跳下失败计数，防止超时后残留值影响下次判定
        self._jump_fail_count = 0
        # M3修复：状态切换时清空延迟按键，防止过时按键在不正确时机执行
        self.kc.clear_delayed()
        self._move_dir = None; self._move_switch_until = 0.0  # 重置拟人换向记忆

    def _enter_vert_align(self, direction, tgt):
        # ★ 2026-10-08：只在"点位范围内"才拒绝（出范围要走整套巡航，含闪现/下跳）
        if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
            self.kc.release("left"); self.kc.release("right")
            self.log("⛔ 站桩闸门：拒绝进入纵向对齐(闪现/下跳)状态")
            return
        self.kc.release_all()  # 先释放所有按键，避免爬绳等残留
        self.sub_st = self.NAV_VERT_ALIGN
        self._vert_t0 = time.monotonic()
        self._vert_dir = direction                 # up / down
        self._vert_attempts = 0                    # 累计尝试次数
        self._flash_start_y = None                 # 用于检测位置是否变化
        self._vert_use_jump = (direction == "down" and not (self.fast_move and self.move_type == "闪现"))
        self._vert_phase = "dir"
        self._vert_reset_phase_t(time.monotonic())   # ★ 拟人化：进入时抽好两段按键时长
        self._downjump_attempts = 0
        self._flash_attempts = 0
        self.kc.clear_delayed()
        self.log(f"⚡ 纵向对齐开始({direction}): 目标 y={tgt[1]}")

    def _vert_release_move_keys(self):
        for _k in ("up", "down", "left", "right"):
            self.kc.release(_k)

    def _vert_fail_switch(self):
        # 8秒未对齐Y：退出纵向对齐，换巡航点，控制权交回智能巡航
        self._vert_release_move_keys()
        self.sub_st = self.NAV_HORIZ
        self._pick_next_target()
        self._enter_nav_horiz()
    def _enter_climbing(self, x, tgt_layer, cur_layer):
        # ★★★ 2026-10-08（用户实测：绳顶被设成跳跃点时，爬到差不多上去就会触发跳跃，冲突）：
        #   ① 触发侧已加"爬绳/纵向动作期间不触发"；这里补②：万一跳跃动作正在执行时进了爬绳，
        #     立刻把动作取消并松键，绝不让半截跳跃动作挂在爬绳过程中。
        if getattr(self, "_jp_seq", None):
            _k = getattr(self, "_jp_keep", "")
            self._jp_seq = None
            self._jp_keep = ""
            for _key in ("left", "right"):
                try:
                    self.kc.release(_key)
                except Exception:
                    pass
            try:
                self.kc.release(self._jp_jkey())
            except Exception:
                pass
        # ★ 2026-10-08：只在"点位范围内"才拒绝进入爬绳（出范围必须能爬回去）
        if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
            self.kc.release("left"); self.kc.release("right")
            self.log("⛔ 站桩闸门：拒绝进入爬绳状态")
            return False
        # ★ 用户要求：进爬绳状态前，把上一次的按键和状态交干净（否则紧接着爬绳时按键会打架）
        #   ① 先清智能打怪自己的状态，并松开它可能还按着的方向键
        #      （_smart_release_for_climb 只松左右，绝不动上键）
        #   ② release_all 清掉所有按键 + 点按残留 + 延迟触发（二段跳那种）
        #   ③ 清拟人换向状态，免得下一帧以为"还按着某个方向"
        #   ④ 防卡死基准清零：刚进爬绳绝不能继承一个马上到期的卡死计时
        try:
            self._smart_release_for_climb()
        except Exception:
            pass
        self.kc.release_all()  # 先释放所有按键，之后爬绳逻辑重新按上/左右
        try:
            self._move_dir = None
            self._move_switch_until = 0.0
            self._dir_watch = None
        except Exception:
            pass
        self._stuck_last_x = None
        self._stuck_last_y = None
        self._stuck_last_move_t = time.monotonic()
        self._stuck_phase = "none"
        self._stuck_jump_count = 0
        self._stuck_down_jump_count = 0
        self.sub_st = self.NAV_CLIMBING
        self._climb_jump_t = 0
        self._climb_success_t = None
        self._climb_ever_up = False   # ★ 2026-10-13：新一次爬绳，复位"已抓上绳子"标记
        self._climb_fail_count = 0
        pass   # 到顶偏移已按用户要求删除
        # 新增：跳跃键按住状态控制
        self._jkey_pressed = False
        self._jkey_press_t = 0
        # ★ 爬绳计时 _climb_t0 只在"从巡航**新**进入一次爬绳"时重置。
        #   为什么：防卡死每 3 秒把爬绳打断一次（脱困 -> 重进爬绳），如果每次重进都把
        #   计时清零，CLIMB_TIMEOUT（15 秒）就永远攒不满 —— 兜底被架空，只剩无限 3 秒循环
        #   （Bug②，25 个仿真场景里爬绳超时触发 0 次）。
        #   所以防卡死脱困后重进同一根绳子时保留原计时：只有绳子/目标层变了
        #   或者不是"脱困续爬"，才算新的一次爬绳。
        _prev_cp = getattr(self, "_climb_cp", None)
        _prev_tgt = getattr(self, "_climb_tgt_layer", None)
        _resume = bool(getattr(self, "_climb_resume_pending", False))
        self._climb_resume_pending = False
        # 锁定爬绳点和当前层，防止跳跃瞬间y变化导致误判
        self._climb_tgt_layer = tgt_layer
        self._climb_cur_layer = cur_layer
        self._climb_cp = self._pick_active_climb_point(x, tgt_layer, cur_layer)
        if self._climb_cp is None:
            self.log(f"⚠️ 第{cur_layer}层没有爬绳点，无法到达{tgt_layer}层，切换巡航点")
            self.kc.release_all()
            self._pick_next_target()
            self._enter_nav_horiz()
            return False
        _same_attempt = (_resume and _prev_cp is not None and _prev_tgt == tgt_layer
                         and tuple(_prev_cp) == tuple(self._climb_cp))
        if not _same_attempt:
            self._climb_t0 = time.monotonic()  # M2修复：记录爬绳进入时间
        # ★ 可观测性：以前"进入爬绳/成功爬绳"一条日志都不打，用户从界面根本看不出
        #   到底上没上去（排查报告第 4 节的可观测性缺口）。层号按人看的习惯用 1 起。
        climb_y = self._climb_base_y(self._climb_cp, cur_layer)
        note = f"，绳底 Y={self._climb_cp[1]}→{climb_y:.0f}" if climb_y != self._climb_cp[1] else ""
        if _same_attempt:
            note += "，续爬计时不清零"
        self.log("🧗 进入爬绳(L%d→L%d x=%.0f%s)" % (cur_layer + 1, tgt_layer + 1, x, note))
        return True

    def _enter_jump_down(self, from_stand=False, *, previous_y=None):
        # ★ 2026-10-08：只在"点位范围内"才拒绝进入下跳（出范围必须能下去/回来）
        # ★★★ 2026-10-13（用户要求：站桩支持下跳）：**站桩自己**要下跳时
        #   （人愣在点位正上方、站桩点在下层）传 from_stand=True 放行；
        #   其它调用方（巡航/智能打怪）照旧被这条拦截挡住，防线不变。
        if (not from_stand) and getattr(self, "stand_mode", False) \
                and getattr(self, "_stand_in_point", True):
            self.kc.release("left"); self.kc.release("right")
            self.log("⛔ 站桩闸门：拒绝进入下跳状态")
            return
        self.kc.release_all()  # 确保进入下跳前无残留按键
        self.kc.clear_delayed()  # MINOR-1修复：清空延迟按键队列，防止过时按键在不正确时机执行
        self.sub_st = self.NAV_JUMP_DOWN
        self._jump_start_y = previous_y
        self._nav_t0 = time.monotonic()
        self._jump_retry_t0 = time.monotonic()
        self._jd_phase = 0          # 0=先按住下, 到点按跳
        self._jd_phase_t = time.monotonic()
        # ★ 从"真正开始按住下"那一刻才计时（见 _state_jump_down 的说明）
        self._jd_down_t = None
        self._jd_tap_t = None
        # ★ 下落/落稳判定（多次下跳用）
        self._jd_falling = False
        self._jd_fall_y = None
        self._jd_settle_t = None

    def _enter_jump_verify(self):
        self.sub_st = self.NAV_JUMP_VERIFY
        self._nav_t0 = time.monotonic()
        self._jump_retry_t0 = time.monotonic()
        self._jump_start_y = None
        self._recorded_drop_near = None

    def _recorded_drop_active(self):
        return (getattr(self, "_recorded_route", False) and not self.stand_mode
                and (self.sub_st == self.NAV_JUMP_VERIFY
                     or self.sub_st == self.NAV_JUMP_DOWN and self._jump_start_y is not None))

    def _recorded_drop_column(self, x, y, target):
        if not getattr(self, "_recorded_route", False) or self.stand_mode:
            return None
        floor = self._layer_of(y)
        if self._layer_of(target[1]) != floor - 1:
            return None
        points = self.layers[floor].get("drop_xs")
        if not isinstance(points, list):
            return None
        return min((point for point in points if type(point) is int and 0 <= point < MAX_MINIMAP_WIDTH),
                   default=None, key=lambda point: abs(point - x))

    def _drop_alignment(self, x, y, target):
        column = self._recorded_drop_column(x, y, target)
        return (target[0], self.ARRIVE_X_THRESHOLD) if column is None else (column, 2)

    def _check_stuck(self, x, y, now):
        # ★ 站桩模式：人本来就该站着不动，防卡死会误判 -> 直接失效。
        #   把基准刷新掉，这样关掉站桩后不会拿着旧基准立刻判卡死。
        if getattr(self, "stand_mode", False):
            self._stuck_last_x = x
            self._stuck_last_y = y
            self._stuck_last_move_t = now
            self._stuck_hist = []
            self._stuck_phase = "none"
            self._stuck_jump_count = 0
            self._stuck_down_jump_count = 0
            return False
        # 智能打怪期间会「站住打怪」，人物本来就不动 —— 这段时间不计入防卡死，
        # 否则一进战斗就会误判卡死、乱跳乱换点。
        if getattr(self, "_smart_active", False):
            self._stuck_last_x = x
            self._stuck_last_y = y
            self._stuck_last_move_t = now
            self._stuck_hist = []
            self._stuck_phase = "none"
            return False
        # 基准被清掉（换点/进爬绳/打怪接管/丢帧）-> 重新开始观察
        _prev = None
        if self._stuck_last_x is None or self._stuck_last_y is None:
            self._stuck_hist = []
            self._stuck_last_move_t = now
        else:
            _prev = (self._stuck_last_x, self._stuck_last_y)
        self._stuck_last_x = x
        self._stuck_last_y = y

        # ★★ 判断"有没有动"：看**最近 STUCK_MOVE_WINDOW 秒里黄点的活动范围**，
        #    而不是"相对某个旧基准的净位移"。
        #    为什么改：旧写法只在"一次跳变 >3px"时才挪基准，
        #    于是黄点在 ±2px 里来回晃（走路抖动/贴墙走/坐标量化）永远累计不到 3px，
        #    角色明明在动也会每 3 秒触发一次防卡死（用户实测反馈）。
        #    用"活动范围(max-min)"就对了：来回晃也算动，只有真的钉在原地才算没动。
        try:
            hist = self._stuck_hist
        except AttributeError:
            hist = self._stuck_hist = []
        # 窗口里还没有样本，但离上次记录的位置差很多 -> 也算在动
        #   （单次大跳变，比如两次调用之间隔了几帧；保守一点，宁可判"在动"）
        if not hist and _prev is not None and \
                (abs(x - _prev[0]) > self.STUCK_MOVE_PX or abs(y - _prev[1]) > self.STUCK_MOVE_PX):
            self._stuck_last_move_t = now
            hist.append((now, x, y))
            return False
        hist.append((now, x, y))
        while len(hist) > 1 and now - hist[0][0] > self.STUCK_MOVE_WINDOW:
            hist.pop(0)
        _xs = [s[1] for s in hist]
        _ys = [s[2] for s in hist]
        span = max(max(_xs) - min(_xs), max(_ys) - min(_ys))

        if span > self.STUCK_MOVE_PX:
            # 在动：刷新计时，窗口只留最新一帧（下次重新观察）
            self._stuck_last_move_t = now
            hist[:] = [(now, x, y)]
            return False

        # 连续 STUCK_WINDOW_SEC 秒都没有活动 -> 判定卡死
        if now - self._stuck_last_move_t >= self.STUCK_WINDOW_SEC:
            # ★★★ 2026-10-13（用户澄清 + 实测修正）：
            #   防卡死是**一个独立状态 NAV_STUCK**（跳 2 下 -> 控制权交回巡航），
            #   触发条件就是"黄点不动"。**爬绳状态也要能触发它** ——
            #   所以这里**不做任何特例**，爬绳和水平/纵向对齐/下跳走**同一条路**：
            #   直接落到下面统一的防卡死分支（打日志 -> sub_st = NAV_STUCK）。
            #   上一版把爬绳卡住当成"到顶"（或只重试起跳）都是错的：
            #     · 假到顶会让主程序提前退出爬绳 + 给预览窗发"到顶"信号 ->
            #       背身整段锁不上、爬完正脸也回不来（用户实测）。
            #     · 只重试起跳则根本解决不了"某些地图卡住角色"的问题。
            self.log("⚠️ 防卡死：黄点连续 %.0f 秒活动范围只有 %.0f 像素（>%d 像素才算在动），启动防卡死状态"
                     % (self.STUCK_WINDOW_SEC, span, self.STUCK_MOVE_PX))
            # ★★★ 2026-10-10（用户实测）：**完全不动**最常见的原因是"游戏不认当前输入方式" ——
            #   换成「本机 · 驱动输入」→ 立刻正常。这里只在第一次触发时提示一次，不刷屏。
            if not getattr(self, "_stuck_input_hint_done", False):
                self._stuck_input_hint_done = True
                try:
                    _md = str(getattr(getattr(getattr(self, "kc", None), "_im", None), "mode", "") or "").lower()
                except Exception:
                    _md = ""
                if _md in ("hidbox", "hardware"):
                    self.log("💡 现在用的是「%s」—— 若角色完全不动，多半是**游戏不认这种输入**，"
                             "改成「本机 · 驱动输入」即可" % _md)
            # ★★★ 2026-10-13（用户澄清 + 实测修正）：**这里原来有一段爬绳特例，
            #   直接 return False —— 于是爬绳状态永远走不到下面的 sub_st = NAV_STUCK，
            #   也就是"爬绳时防卡死完全不触发"**（用户要的正是让它触发）。
            #   历史背景：2026-10-03 那版防卡死一旦触发就"当成到顶"，进绳 2 秒就把爬绳
            #   强行结束、层状态乱掉，所以当时用这段特例把它挡掉；
            #   现在"当成到顶"那套早就删了（爬绳只由到顶判据成功 + 15 秒超时兜底），
            #   统一防卡死状态 NAV_STUCK（跳 2 下 -> 控制权交回巡航）正是解决
            #   "某些地图把角色卡住"的手段，所以**爬绳必须和别的子状态走同一条路**。
            #   爬绳被打断这件事由下面的 _climb_resume_pending 处理（下一次重进同一根绳子
            #   继续累计 CLIMB_TIMEOUT，不会被反复清零）。
            # ★★ Bug② 修复的关键一处：如果这次卡死是**在爬绳过程中**发生的，
            #   那这次爬绳只是被打断、不是失败 —— 标记"续爬"，下一次重进同一根绳子时
            #   _enter_climbing 会保留 _climb_t0 继续累计。
            #   否则会这样：防卡死每 3.15 秒触发一次 -> 下一帧 _climb_ready 又成立 ->
            #   _enter_climbing 把 _climb_t0 清零 -> CLIMB_TIMEOUT（15 秒）永远攒不满，
            #   兜底被彻底架空（仿真里 25 个场景"爬绳超时"触发 = 0 次）。
            #   注意：只有"卡死时人已经在爬绳状态"才算打断爬绳；走路走不动而卡死
            #   （sub_st == NAV_HORIZ）不算，那次进爬绳要重新起表。
            self._climb_resume_pending = (self.sub_st == self.NAV_CLIMBING)
            self.kc.release_all()
            self.sub_st = self.NAV_STUCK
            self._stuck_phase = "jump"
            self._stuck_jump_count = 0
            self._stuck_down_jump_count = 0
            self._stuck_next_action_t = now
            self._stuck_start_x = x
            self._stuck_hist = []
            return True
        return False

    def _state_nav_horiz(self, x, y, tgt):
        r = {"event":"nav_horiz"}
        if x is None or y is None:
            return r
        now = time.monotonic()
        if now - self._nav_t0 > self.NAV_TIMEOUT:
            # ★★★ 2026-10-08（用户实测："站桩出了巡航点并不会马上回去，要等15秒换巡航点才回去"）：
            #   站桩下目标**永远是站桩点、不可能换**（_pick_next_target 会拒绝换点），
            #   所以这条超时分支在这里只剩坏处：它先 kc.release_all() —— 如果人正挂在绳子上
            #   往上爬，这一下就把上键松掉、爬绳当场中断（日志里"爬绳13秒未成功"就是这么来的），
            #   然后要重来一遍。现在站桩下超时只把计时器清零、**什么都不做**，
            #   让人安心把这一趟走/爬完。
            if getattr(self, "stand_mode", False) and self.tgt is not None:
                self._nav_t0 = now            # 只重置计时，不松键、不换点、不重进导航
                return r
            self.log("⏱️ 巡航超时15秒未到达，换目标")
            self.kc.release_all()
            self._pick_next_target()
            self._enter_nav_horiz()
            return r

        dx = tgt[0] - x

        # 同层x对齐即到达（y偏差在同层不影响攻击，避免爬绳后按住上下卡住）
        if abs(dx) <= self.ARRIVE_X_THRESHOLD:
            self.kc.release_all()
            self._stuck_last_x = None
            self._stuck_phase = "none"
            self._stuck_jump_count = 0
            self._stuck_down_jump_count = 0
            self._mark_recorded_arrival(x, y, tgt, horizontal=True)
            if not self.blind_attack:
                # 盲打关闭：到达巡航点不打怪，换下一个点继续巡航
                self._pick_next_target()
                self._enter_nav_horiz()
                _now_a = time.monotonic()
                if _now_a - getattr(self, "_arrived_log_t", 0.0) > 3.0:
                    self._arrived_log_t = _now_a
                    self.log(f"✅ 到达航点 {tgt}（盲打关闭）")
                return r
            self.attack_dir = "right" if tgt[0] > x else "left"
            self.attack_phase = 0
            self._phase_min_dur = self._rand_min_dur()
            self.st = self.ATTACK; self.at_t0 = time.monotonic()
            self._attack_first_tap_t = time.monotonic() + Human.reaction()
            self._next_atk_tap_t = 0.0
            self._attack_jump_until = 0.0
            self.kt = None
            self.sub_st = None
            self._pick_attack_key()
            _now_a = time.monotonic()
            if _now_a - getattr(self, "_arrived_log_t", 0.0) > 3.0:
                self._arrived_log_t = _now_a
                self.log(f"✅ 到达航点 {tgt}，开始攻击 (面向: {self.attack_dir}, 技能: {self._cur_attack_key})")
            return r

        side = "right" if dx > 0 else "left"
        self._do_horiz_nav(dx)
        if self._nav_moving_backwards(x, side):
            self.last = None
            self._tgt_repick_after = self._dot_sample_at
            self._enter_nav_horiz()
            self.log("⚠️ 巡航持续反向移动，等新坐标后重选航点")
        return r

    def _nav_moving_backwards(self, x, side):
        opposite = "left" if side == "right" else "right"
        pressed = self.kc.get_pressed()
        sent, sent_at = self.kc.last_direction_press()
        sample_at = self._dot_sample_at
        if sent != side or side not in pressed or opposite in pressed or sample_at <= sent_at:
            self._dir_watch = None
            return False
        watch = self._dir_watch
        if watch is None or watch.direction != side or watch.pressed_at != sent_at:
            self._dir_watch = _DirectionWatch(side, sent_at, sample_at, x)
            return False
        if sample_at <= watch.sample_at:
            return False
        displacement = x - watch.x
        if side == "left":
            displacement = -displacement
        watch.x = x
        watch.sample_at = sample_at
        if displacement >= 1.0 or sample_at - watch.reverse_last > 0.55:
            watch.reverse_since = watch.reverse_last = watch.reverse_pixels = 0.0
        if displacement > -1.0:
            return False
        if watch.reverse_since == 0.0:
            watch.reverse_since = sample_at
        watch.reverse_last = sample_at
        watch.reverse_pixels -= displacement
        return watch.reverse_pixels >= 6.0 and sample_at - watch.reverse_since >= self._dir_watch_sec

    def _state_stuck(self, x, y, tgt):
        # 站桩模式下不做任何卡死自救（跳/换点），站着就行
        if getattr(self, "stand_mode", False):
            self.kc.release_all()
            self.sub_st = self.NAV_HORIZ
            self._stuck_phase = "none"
            self._stuck_last_x = x
            self._stuck_last_y = y
            self._stuck_last_move_t = time.monotonic()
            self._stuck_jump_count = 0
            self._stuck_down_jump_count = 0
            return {"event": "stand_no_stuck"}
        r = {"event":"stuck"}
        now = time.monotonic()
        # ★ 脱困判据：横向移动**超过 3 像素**才算脱困
        #   （试过改成"≥1px 就算"，太灵敏：被地形卡住时会被推 1px 就误判脱困，
        #     结果一格一格慢慢挪；用户拍板改回 >3）
        STUCK_MOVE_THRESHOLD = 3
        STUCK_JUMP_MAX = 2
        STUCK_ACTION_INTERVAL = 0.6

        # ★ 每次动作之前都先按住"朝巡航点"的方向键：
        #   这样跳是**朝巡航点跳**，不是原地跳。原地跳永远出不来，
        #   而且 3 秒后又会被判成"还是没动"，来回空转。
        dx = tgt[0] - x
        if dx > 0:
            self.kc.hold("right"); self.kc.release("left")
        else:
            self.kc.hold("left"); self.kc.release("right")

        # ★ 脱困判据：横向移动超过 3 像素就算脱困，立刻交回巡航
        if abs(x - self._stuck_start_x) > STUCK_MOVE_THRESHOLD:
            self.log(f"✅ 防卡死脱困，横向移动 {abs(x - self._stuck_start_x):.0f}px，交回智能巡航")
            self.kc.release("down")
            self._stuck_phase = "none"
            self._stuck_last_x = x
            self._stuck_last_y = y
            self._stuck_last_move_t = now
            # 防卡死结束后，无论之前什么状态，一律交回给智能巡航水平移动
            self._enter_nav_horiz()
            # ★ 说明：这里**不**再设"_climb_resume_pending" —— 是否需要"续爬计时"
            #   已经在 _check_stuck 判定卡死的那一刻定好了（那里才知道卡死发生前
            #   人是不是正在爬绳）。在这里无条件设会误伤"走路走不动而卡死"的情况。
            r["event"] = "stuck_escaped"
            return r

        if now < self._stuck_next_action_t:
            return r

        # 朝巡航点跳，最多两次；两次都没让 X 变化才算真的出不来。
        # （★ 原来的"下跳"阶段去掉了：按住下键+跳是原地蹦一下，
        #   看着就是"原地跳"，用户明确要求不要。）
        if self._stuck_jump_count < STUCK_JUMP_MAX:
            self.kc.tap(self.jkey)
            self._stuck_jump_count += 1
            self._stuck_next_action_t = now + STUCK_ACTION_INTERVAL
            self.log("🦘 防卡死：朝巡航点向%s跳跃 #%d"
                     % ("右" if dx > 0 else "左", self._stuck_jump_count))
        else:
            self.log("❌ 防卡死：朝巡航点跳了 2 次 X 仍无变化，更换巡航点")
            self.kc.release_all()
            self._stuck_phase = "none"
            self._pick_next_target()
            self._enter_nav_horiz()
            r["event"] = "stuck_failed"
        return r

    def _state_vert_align(self, x, y, tgt):
        """纵向对齐（只对齐Y，完全不碰左右键）：
        进入后一直执行跨层动作（点按上/下0.2秒 + 当帧闪现/下跳 → 0.4秒判成 → 循环）；
        只要 |y-目标y| < 3 即判定跨层成功，控制权交回智能巡航，由同层水平导航去对齐X；
        8秒内始终未对齐Y，或横向偏差过大，或层数严重偏移，或连续尝试无进展，都判定失败换巡航点。"""

        r = {"event": "vert_align"}
        now = time.monotonic()

        # 防止异常残留：确保当前周期没有按住多余的方向键
        current_dir = "up" if self._vert_dir == "up" else "down"
        for k in ("up", "down"):
            if k != current_dir:
                self.kc.release(k)

        # 异常恢复后 _vert_phase 可能被置空，直接进入动作阶段
        if self._vert_phase not in ("dir", "verify"):
            self._vert_phase = "dir"
            self._vert_reset_phase_t(now)   # ★ 拟人化：重抽两段按键时长

        dir_key = "up" if self._vert_dir == "up" else "down"
        action_key = self.jkey if self._vert_use_jump else self.dash_key
        action_name = "下跳" if self._vert_use_jump else "闪现"

        # 1. 总时长超时（8秒）
        if now - self._vert_t0 >= self.VERT_ALIGN_TIMEOUT:
            self.log(f"⚠️ 纵向对齐{self.VERT_ALIGN_TIMEOUT:.0f}秒未对齐Y，切换巡航点")
            self._vert_fail_switch()
            return r

        # 2. 成功判定：Y差<3
        if abs(tgt[1] - y) < 3:
            self._vert_release_move_keys()
            self.sub_st = self.NAV_HORIZ
            self._enter_nav_horiz()
            return r

        # 3. 横向偏差过大（>15像素）则退出，避免在空中乱闪
        if abs(tgt[0] - x) > 15:
            self.log(f"⚠️ 纵向对齐中横向偏移过大({abs(tgt[0]-x):.0f}px)，退出对齐")
            self._vert_fail_switch()
            return r

        # 4. 层数严重偏移检测（防止被怪撞飞或掉下平台）
        cur_layer = self._layer_of(y)
        tgt_layer = self._layer_of(tgt[1])
        if self._vert_dir == "up" and cur_layer < tgt_layer - 1:
            self.log(f"⚠️ 纵向对齐中当前层(L{cur_layer})低于目标层(L{tgt_layer})过多，退出")
            self._vert_fail_switch()
            return r
        if self._vert_dir == "down" and cur_layer > tgt_layer + 1:
            self.log(f"⚠️ 纵向对齐中当前层(L{cur_layer})高于目标层(L{tgt_layer})过多，退出")
            self._vert_fail_switch()
            return r

        # 5. 连续尝试无进展检测（尝试3次后检查Y是否变化，并防止无效晃动）
        if self._vert_attempts >= 3:
            if self._flash_start_y is None:
                self._flash_start_y = y
            elif abs(y - self._flash_start_y) < 3:
                self.log("⚠️ 纵向对齐多次尝试但位置无变化，切换目标")
                self._vert_fail_switch()
                return r
            else:
                # 有进展，但检查累计移动是否过大（>=15像素），若过大则视为无效挣扎
                if abs(y - self._flash_start_y) > 15:
                    self.log("⚠️ 纵向对齐累计移动过大但未成功，切换目标")
                    self._vert_fail_switch()
                    return r
                self._vert_attempts = 0
                self._flash_start_y = y

        # 6. 动作阶段（dir → verify 循环）
        #   ★ 拟人化（第一类）：两段时长在进入本阶段时已抽好（self._vert_p1 / _vert_p2），
        #     这里只读存下来的值比较 —— 保证一次按键的时长稳定，不每帧抖。
        if self._vert_phase == "dir":
            self.kc.hold(dir_key)
            if now - self._vert_phase_t >= self._vert_p1:
                # 组合键拟人错开：方向键先按住，闪现/跳延后20~60ms再触发，不完美同帧
                self.kc.delay_tap(action_key, Human.stagger())
                self._vert_attempts += 1
                self._vert_phase = "verify"
                # 方向键在verify阶段再松开，保证错开期间仍按住
                self._vert_reset_phase_t(now)
        elif self._vert_phase == "verify":
            self.kc.release(dir_key)
            if now - self._vert_phase_t >= self._vert_p2:
                self._vert_phase = "dir"
                self._vert_reset_phase_t(now)

        return r

    # ==================== 爬绳到顶判据（2026-09-30 修 A） ====================
    # ★ 2026-10-06（用户要求）：原来这里还有一整套"上升量"到顶判据（CLIMB_RISE_MARGIN /
    #   CLIMB_SUCCESS_Y_MARGIN / _climb_top_tol / _climb_top_reached + _climb_base_y 基线）。
    #   已**全部删除**：黄点偏移改在**读坐标处统一补偿**（config.json 的 player_feet_offset_px），
    #   到顶判据回到最朴素的绝对坐标 `y <= 绳顶y`。
    #   历史教训（写下来免得再犯）：那套判据后来成了死代码（调用被删）、基线又被人为清空，
    #   于是"人已经站上平台、程序还判没到顶" -> 在绳顶原地起跳到 6 次失败 -> 死循环
    #   （仿真 F4 复现；F8 证明"补偿 + 绝对判据"就够了）。多一套判据 = 多一处会烂的地方。

    def _state_climbing(self, x, y, tgt):
        """爬绳模式：实时对齐X，XY满足时起跳（跳键按0.2秒），起跳前瞬间刷新上键并重新按住，全程锁定上键直至抓住或超时。"""
        r = {"event": "climbing"}
        now = time.monotonic()

        # ★ 2026-10-08：只在"点位范围内"才强制退出爬绳 —— 出范围时爬绳是**回点位的手段**，
        #   这里一刀切会把刚起跳的爬绳立刻踹下来（用户实测"跳上去又被中断"）。
        if getattr(self, "stand_mode", False) and getattr(self, "_stand_in_point", True):
            self.kc.release_all()
            self.sub_st = self.NAV_HORIZ
            self.log("⛔ 站桩闸门：爬绳状态在站桩下被强制退出")
            return {"event": "stand_no_climb"}

        # 确保子状态正确
        if self.sub_st != self.NAV_CLIMBING:
            self.sub_st = self.NAV_CLIMBING
            self._climb_jump_t = 0
            self._climb_fail_count = 0
            self._climb_last_y = None     # ★ 本次爬绳重新开始：清掉上次的 y（防误判"已经在上"）
            self._climb_ever_up = False   # ★ 2026-10-13：新一次爬绳，复位"已抓上绳子"标记
            self._climb_success_t = None
            # ★ 修 A：这条路径是"有人直接把 sub_st 设成爬绳"（没有经过 _enter_climbing），
            #   拿不到可靠的进绳 y。
            # ★★ 2026-10-06：**不能在这里清基线**！清掉之后，若人已经爬到绳顶（这条路径
            #   常见于"到顶后被其它分支踢出爬绳、又立刻回到爬绳状态"），基线与当前 y 相同
            #   -> 上升量恒为 0 -> 到顶判据永远不成立 -> 在绳顶原地起跳到 6 次失败
            #   （用户实测"爬完绳子一直左右左右走"；仿真 F4 就是这么复现的）。
            #   保留旧基线：它是"本次爬绳看到过的最低点"，换绳子时 _enter_climbing 会重设。

            pass   # 到顶偏移已按用户要求删除
            self._jkey_pressed = False
            self._jkey_press_t = 0
            self._climb_t0 = now  # M2修复：记录爬绳进入时间

        # 使用锁定的爬绳点
        cp = self._climb_cp
        if cp is None:
            self.log("❌ 爬绳点丢失，切换巡航点")
            self.kc.release_all()
            self._pick_next_target()
            self._enter_nav_horiz()
            return r
        climb_x = cp[0]
        climb_layer = self._climb_cur_layer
        climb_y = self._climb_base_y(cp, climb_layer)

        # ★★ 2026-10-06（用户实测"野猪的领土右边绳子第一下没跳上去，之后只在绳子底下
        #   左右走、不再按跳跃"）：以前这里**攒够 6 次跳跃就放弃**、回去左右走。
        #   问题是"第一下失败"在真实游戏里很常见（起跳时机、惯性、延迟都会影响），
        #   放弃之后就只剩左右走，要等下一次重新进入爬绳状态才会再跳 ——
        #   用户看到的就是"再也不按跳跃"。
        #   现在改成：**只要还在闸门范围内就继续跳**，不再按次数放弃；
        #   防死循环交给下面的 15 秒总超时（CLIMB_TIMEOUT）兜底。
        if False and self._climb_fail_count >= 6:   # 保留旧分支做参考，永不触发
            self.log("❌ 爬绳跳跃6次未成功，切换巡航点")
            self.kc.release_all()
            self._pick_next_target()
            self._enter_nav_horiz()
            return r

        # M2修复：15秒时间超时保护，超时后交回智能巡航
        if now - self._climb_t0 >= self.CLIMB_TIMEOUT:
            self.log(f"❌ 爬绳{self.CLIMB_TIMEOUT:.0f}秒未成功，交回智能巡航")
            self.kc.release_all()
            self._pick_next_target()
            self._enter_nav_horiz()
            return r

        # 2026-10-03 (user plan, replaces the old arrival judge):
        #   The rope top equals the y of the waypoint we are climbing TO -- that waypoint
        #   IS the point on the upper layer, so no map lookup is needed at all.
        #   (The previous version depended on self._climb_tgt_layer, which is None while
        #    climbing -> the judge never ran -> 15s timeout. That is why it failed.)
        #   Arrival: y <= top_y + 1 px AND |x - x when the climb started| <= 3 px.
        _reached = False
        _top_y = -10 ** 9
        try:
            _top_y = -10 ** 9
            # (a) 编辑器用「绳子底部/绳子顶部」记录过绳顶时优先用它：
            #     目标航点附近找同一层那个爬绳点，取与它配对的 rope_tops 里的 y。
            try:
                _cp = getattr(self, "_climb_cp", None)
                _m2 = (getattr(self, "maps", None) or {}).get(getattr(self, "current_map", ""))
                if _cp is not None and isinstance(_m2, dict):
                    _rt = _m2.get("rope_tops") or []
                    _cps = []
                    for _L in (_m2.get("layers") or []):
                        for _p in (_L.get("climb_points") or []):
                            _cps.append((int(_p[0]), int(_p[1])))
                    if _rt and _cps:
                        _i = min(range(len(_cps)),
                                 key=lambda _k: (_cps[_k][0] - int(_cp[0])) ** 2
                                 + (_cps[_k][1] - int(_cp[1])) ** 2)
                        if _i < len(_rt):
                            _ty = _rt[_i]
                            if isinstance(_ty, (list, tuple)) and len(_ty) >= 2:
                                _top_y = int(_ty[1])
                            else:
                                _top_y = int(_ty)
            except Exception:
                _top_y = -10 ** 9
            # ★★ 2026-10-06（新发现）：rope_tops 拿不到时，退一步用"**上一层平台的 y**"，
            #   而不是直接用目标航点 y —— 目标可能在更上面一层（站在一层、目标在三层时，
            #   目标 y=97 会让"绳长"算成 20+px，到顶判据必然失败，人就被卡在绳上）。
            if _top_y <= -10 ** 8:
                try:
                    _up_py = self._layer_platform_y(
                        int(getattr(self, "_climb_cur_layer", 0)) + 1)
                    if _up_py is not None:
                        _top_y = int(_up_py)
                except Exception:
                    pass
            # (b) 还是拿不到就用"本次要去的那个航点的 y"
            if _top_y <= -10 ** 8:
                try:
                    _top_y = int(tgt[1])
                except Exception:
                    _top_y = -10 ** 9
            if _top_y <= -10 ** 8:
                _tlyr = getattr(self, "_climb_tgt_layer", None)
                _mp = (getattr(self, "maps", None) or {}).get(getattr(self, "current_map", ""))
                if _tlyr is not None and isinstance(_mp, dict):
                    _lyrs = _mp.get("layers") or []
                    if 0 <= int(_tlyr) < len(_lyrs):
                        _wys = []
                        for _pp in (_lyrs[int(_tlyr)].get("waypoints") or []):
                            try:
                                _wys.append(int(_pp[1]))
                            except Exception:
                                pass
                        if _wys:
                            _top_y = int(round(sum(_wys) / float(len(_wys))))
            if _top_y > -10 ** 8:
                if getattr(self, "_climb_x0", None) is None:
                    self._climb_x0 = int(x)
                # 2026-10-03 (user rule, final): judge ONLY by y.
                #   Climb succeeds when the dot y is equal to or higher than the rope top y.
                #   No x test at all -- the rope top x is taken from the rope bottom anyway,
                #   so x carries no information (it only caused false negatives: dx was 16).
            # ★ 2026-10-08（用户原话）：到顶 = "绳顶 Y 向下 1 个像素点或更高"。
            _reached = (float(y) <= float(_top_y) + 1.0)
            # ★ 2026-10-06（用户要求）：到顶判据**只用绝对坐标** —— "黄点≈角色中心 vs 地图点位
            #   =脚底"的偏移，已经在读坐标的唯一入口统一补掉了（config.json 的
            #   player_feet_offset_px，默认 4px），所以这里不再需要"上升量"那套相对判据。
        except Exception:
            _reached = False
        try:
            pass   # 到顶偏移已按用户要求删除
        except Exception:
            pass   # 到顶偏移已按用户要求删除
        # ★ 2026-10-01：`_reached` 是"到顶判据"；`self._climb_success_t` 是**防卡死帮我们
        #   判定的到顶**（见 _check_stuck：爬绳状态里卡住时按用户方案当成到顶）。
        #   两者共用同一套收尾逻辑：按住上键把最后一点爬完 -> 松手 -> 退出爬绳模式。
        sample_at = getattr(self, "_dot_sample_at", 0.0) or now
        _reached = _reached and 0 <= now - sample_at <= .35
        if (not _reached and self._climb_fail_count >= 2 and not self._jkey_pressed
                and self.smart_monster and self.vision_enabled
                and .25 <= now - self._climb_jump_t and 0 <= now - sample_at <= .35
                and -1.0 <= float(y) - float(climb_y) <= 3.0
                and self._climb_last_y is not None and float(y) >= float(self._climb_last_y) - .5):
            player = self._vision_player()
            layer = self._layer_of(y)
            snapshot = self._vision or {}
            vision_at = snapshot.get("capture_ts", snapshot.get("frame_ts", 0.0))
            if (player is not None and player.locked and not player.predicted
                    and 0 <= time.time() - vision_at <= .35
                    and any(self._layer_of(point[1]) == layer for point in self.wps)
                    and self._monster_in_box()):
                if not (getattr(self, "_recorded_route", False) and tgt
                        and self._layer_of(tgt[1]) > layer):
                    self.kc.release_all()
                    self._pick_next_target(only_layer=layer)
                self._enter_nav_horiz()
                self.log("爬绳未挂稳，先处理当前层怪物")
                return {"event": "climb_wait_combat"}
        if not _reached and (float(y) > float(_top_y) + 2.0 or now - sample_at > .35):
            self._climb_success_t = None
        if _reached:
            if not self._climb_success_t:
                self._climb_success_t = now
                self._climb_top_sample_at = sample_at
                # ★ 拟人化（第一类·每次到顶重抽）：到顶后继续按住上键的时长，在"到顶那一刻"
                #   抽好存起来，下面每帧只跟存下来的值比较 —— 不每帧抽，退出时刻才稳定。
                #   ★ 2026-10-01（用户方案）：0.3s 太短，低概率会"离顶一丢丢就停住"，
                #   把这段按住的时间加长，就能把最后几个像素爬完再退出爬绳模式。
                #   ★ 2026-10-06（用户实测：加了脚底补偿后到顶判定会提前几像素触发，
                #   角色"停在接近绳顶的地方"）：0.4s 补不满那几像素 -> 调到 **0.6~0.8 秒**
                #   （截断高斯，中心 0.7）。按爬绳 24px/s 算能补 14~19px，足够覆盖补偿量。
                self._climb_top_hold = Human._cg(0.375, 0.03, 0.30, 0.45)   # ★ 2026-10-13 用户要求：0.30~0.45 秒

            # ★ 用户要求：判定成功后**不立刻松开上键**，继续按住一会儿（拟人化后是随机值），
            #   然后再松上键、释放所有按键、正式退出爬绳状态，交回控制权。
            if now - self._climb_success_t >= self._climb_top_hold and sample_at > self._climb_top_sample_at:
                self.kc.release("up")
                self.kc.release_all()
                # ★ 可观测性：成功爬到顶也补一条日志（层号取目标点所在层，耗时=本次爬绳
                #   从"进入爬绳"到"交回巡航"的秒数；续爬时含被防卡死打断的那段时间）
                try:
                    self.log("✅ 爬到 L%d（耗时 %.1fs）"
                             % (self._layer_of(float(tgt[1])) + 1,
                                now - getattr(self, "_climb_t0", now)))
                except Exception:
                    pass
                self._climb_success_t = None
                self._climb_fail_count = 0
                # ★ 2026-10-08：爬绳成功 -> 起冷却
                try:
                    if getattr(self, "rope_cd_on", False):
                        self._rope_cd_until = now + float(getattr(self, "rope_cd_sec", 6.0) or 6.0)
                except Exception:
                    pass
                self._enter_nav_horiz()
                return r
        # === 全程按住上键 ===
        self.kc.hold("up")

        # ★★ 2026-10-07（用户要求）：**抓绳成功的那一瞬间立刻松开左右键**；
        #   上键不松（上键照旧延时松，由下面的跳跃时长/到顶逻辑负责）。
        #   判据用黄点 y 开始变小（人往上走 = 已经抓住绳子在爬）——
        #   抓绳没有独立回调，能**立刻**反映"抓到了"的只有这个信号；
        #   到顶判据仍然是绝对坐标（用户此前明确要求，未改）。
        try:
            _ly = getattr(self, "_climb_last_y", None)
            if _ly is not None and float(y) < float(_ly) - 0.5:
                # ★ 2026-10-13：记下"已经抓上绳子"（黄点在上升）。**只**用于防卡死里
                #   决定"要不要重试起跳" —— 已在绳上就绝不重跳（会把人跳下绳子）。
                self._climb_ever_up = True
                self.kc.release("left")
                self.kc.release("right")
            self._climb_last_y = float(y)
        except Exception:
            pass

        # 如果没有在跳跃中，允许实时左右对齐X
        if not self._jkey_pressed:
            # ★ 到顶确认窗（抽到的 _climb_top_hold 秒）里**不要再按左右键**：
            #   按住左右会在平台边缘继续往前走（用户反馈过"到顶冲过头"），
            #   反正马上要 exit + release_all()，这段时间没必要再挪。
            if _reached or self._climb_success_t or (self._climb_ever_up and float(y) <= float(climb_y) - 1.0):
                self.kc.release("left"); self.kc.release("right")
                return r
            if x < climb_x:
                self.kc.hold("right"); self.kc.release("left")
            elif x > climb_x:
                self.kc.hold("left"); self.kc.release("right")
            else:
                self.kc.release("left"); self.kc.release("right")

            # 起跳判据 = 进绳判据（同一个 _climb_gate_ok，绝不再单写一套阈值）：
            #   x 对齐 + 黄点在爬绳点 ±CLIMB_STAND_Y_WINDOW 内 + 人就在进入时锁定的那一层。
            #   （旧写法 `-2 < (y - climb_y) < 4` 与进绳闸门不一致 -> Bug②）
            # ★★★ 2026-10-08（用户实测真 bug："明明抓住了绳子，有时还是会跳下绳子"）：
            #   下面这个分支**每 0.5 秒就会再按一次跳**。如果"抓绳成功"没被及时判出来
            #   （黄点其实已经在往上走 = 人已经挂在绳子上），这一下就是在绳子上按跳
            #   -> 直接跳下绳子。
            #   这里加最直接的兜底：**只要黄点正在往上走，就绝不按跳**。
            #   （用当前帧的 y 与上一帧比，保证判定基于最新位置。）
            # ★★★ 2026-10-09（用户方案·第三版）：**黄点比爬绳点高出 1 个像素就不起跳**。
            #   理由：人一旦抓住绳子，黄点就会开始高于绳底；只要高出 1px 就说明已经在绳上，
            #   这一下再按跳 = 跳下绳子。低于/等于绳底（含读数误差）时才允许起跳。
            # ★★★ 2026-10-13（用户实测真因：抓住绳子后偶尔还会起跳 -> 跳下绳子）：
            #   坐标口径其实是**一致的** —— player_feet_offset_px 从 2026-10-08 起就是 0
            #   （不做脚底补偿），所以这里的 y 就是地图工坊里那个黄点坐标。
            #   错的是**边界**：用户口径是"黄点高于绳底 1 个像素点就不起跳"，
            #   而人挂在绳上时读数正好是 y == cp[1] - 1 -> 原来的严格小于号
            #   （y < cp[1] - 1）在这一刻判成 False -> 又允许起跳 -> 跳下绳子。
            #   读数再有 ±1px 抖动就更容易踩到。改成 **<=**：等于"高 1px"也算在绳上。
            first_jump_margin = int(climb_y != cp[1] and not self._climb_ever_up and not self._climb_fail_count)
            above_rope = float(y) <= climb_y - 1.0 - first_jump_margin
            if not above_rope and self._climb_gate_ok(x, y, cp, climb_layer):
                if now - self._climb_jump_t > 0.5:
                    # === 核心修改：起跳前一瞬间刷新上键，再重新按住 ===
                    # 1. 先瞬间松开上键，再瞬间按住（刷新判定）
                    self.kc.release("up")
                    self.kc.hold("up")
                    
                    # 2. 紧接着按下跳跃键（同时保持上键按住）
                    self.kc.hold(self.jkey)
                    self._jkey_pressed = True
                    self._jkey_press_t = now
                    # ★ 拟人化（第一类·每次起跳重抽）：跳跃键按住时长 ≈0.2s
                    #   （抖动后 0.17~0.23s）。在"按下跳跃键那一刻"抽好，松开时只读它。
                    self._climb_jkey_hold = Human.jitter(0.2)

                    # 3. ★★ 2026-10-07（用户要求）：起跳瞬间**一个左右键都不要动** ——
                    #    保持当前按压状态（走路的惯性就还在），抓绳成功那一瞬间才松
                    #    （见上面"抓绳成功"那段）。老代码在这里 release(left)/release(right)，
                    #    等于原地跳，抓不住。
        else:
            # 正在跳跃中（抽到的时长内）
            # ★★ 2026-10-07（用户要求）：跳跃期间**也不动左右键**（原来在这里 release 掉），
            #    带着速度跳才抓得住；抓绳成功那一瞬间才立刻松（见上面"抓绳成功"那段）。
            self.kc.hold("up")
            
            # 抽到的时长到了，松开跳跃键，记录一次跳跃次数
            if now - self._jkey_press_t >= self._climb_jkey_hold:
                self.kc.release(self.jkey)
                self._jkey_pressed = False
                self._climb_jump_t = now
                self._climb_fail_count += 1

        # 保护：如果状态已退出，松开所有键
        if self.sub_st != self.NAV_CLIMBING:
            self.kc.release_all()  # M11修复：完整释放所有按键，而非仅释放跳跃键
            self._jkey_pressed = False

        return r


    def _state_jump_down(self, x, y, tgt):
        r = {"event":"jump_down"}
        now = time.monotonic()
        drop_x, tolerance = self._drop_alignment(x, y, tgt)
        dx = drop_x - x
        if abs(dx) > tolerance:
            # 还没对齐：先横向走（_do_horiz_nav 会松开"下"）
            self._do_horiz_nav(dx, tolerance=tolerance,
                               allow_dash=self._recorded_drop_column(x, y, tgt) is None)
            self._jd_down_t = None      # ★ 没一直按着下 -> 计时作废，对齐完重新按 0.3 秒
            r["event"] = "jump_align"
            return r
        # ★★ Bug① 修复：一进容差就**先松开左右键**再按住下。
        #   为什么必须松：上一帧对齐时按住的那根方向键如果留着，人会继续往前走，
        #   0.2 秒就冲出容差带 -> `_jd_down_t` 被作废 -> "按住下 0.3 秒"永远攒不满 ->
        #   跳键永远按不下去，而且人一直在动、防卡死也判不出来（120 秒无任何日志）。
        #   松开后人在容差带里站住，下面的计时才能连续累计（计时只在"真正开始按住下"
        #   那一刻起一次表，被按住的帧里绝不重置）。
        self.kc.release("left"); self.kc.release("right")
        # ★★ 下跳标准手法（用户要求）：先按住「下」JUMP_DOWN_HOLD_SEC 秒，
        #    到点再按跳 —— 按跳的那一瞬间「下」必须是按着的，
        #    然后再保持到 JUMP_DOWN_RELEASE_SEC 秒才松开「下」。
        #    为什么要"从真正按住下开始计时"：以前 _jd_phase_t 是在 _enter_jump_down()
        #    里就开始算的，而对齐期间 _do_horiz_nav 会把"下"松开 ——
        #    于是对齐一结束就立刻按跳，"下"只按了一帧甚至同帧，
        #    游戏不认这个组合（= 普通跳跃），表现就是"下跳按了但跳不下去"。
        self.kc.hold("down")
        if self._jd_down_t is None:
            self._jd_down_t = now
            return r
        if now - self._jd_down_t < self.JUMP_DOWN_HOLD_SEC:
            return r                    # 还没按够，先别按跳（这一帧"下"已经按着了）
        self.kc.tap(self.jkey)          # 按跳：这一帧"下"仍然按着
        self._jd_tap_t = now
        self.log("🎮 跳下平台：先按住下 %.1f 秒 -> 按跳 -> 保持到 %.1f 秒松开"
                 % (self.JUMP_DOWN_HOLD_SEC, self.JUMP_DOWN_RELEASE_SEC))
        self._enter_jump_verify()
        # ★ 记下"起跳前的高度"当基准：成功判据要拿它比"Y 向下超过 2px"。
        #   必须写在 _enter_jump_verify() **之后** —— 那个方法会把 _jump_start_y
        #   清成 None（给重试用的），写在前面会被擦掉，于是验证阶段第一帧重新记基准；
        #   而那一帧人可能已经开始下落，基准=下落后的高度，dy 永远 0，永远判不出成功。
        self._jump_start_y = y
        return r

    def _state_jump_verify(self, x, y, tgt):
        r = {"event": "jump_verify"}
        now = time.monotonic()

        if self._jump_start_y is None:
            self._jump_start_y = y

        # ★「下」要保持到 JUMP_DOWN_RELEASE_SEC（= 按跳之后再按 0.2 秒）才松开
        _tap_t = getattr(self, "_jd_tap_t", None)
        if _tap_t is not None:
            if now - _tap_t >= (self.JUMP_DOWN_RELEASE_SEC - self.JUMP_DOWN_HOLD_SEC):
                self.kc.release("down")
                self._jd_tap_t = None
            else:
                self.kc.hold("down")

        # ---- ① 到达判定：黄点 Y 与**目标巡航点** Y 相差 < 3 像素 = 到目标层了 ----
        #   这是唯一的"成功"判据（用户要求）。跨多层时：落在一层中间不算成功，
        #   等落稳后再跳一次，直到 Y 对上目标巡航点。
        # ★ 2026-10-06：下跳落地判据同样向上放宽 offset 像素（理由同巡航到点）
        _jd_dy = float(y) - float(tgt[1])
        # ★ 2026-10-08（同上）：下跳落地判据也恢复对称。
        # ★ 同上（回滚事故的一部分）：恢复向上放宽 4px，否则落地也判不到
        _jd_up2 = float(self.JUMP_ARRIVE_DY) + 4.0
        recorded = self._recorded_drop_active()
        on_target_floor = recorded and self._layer_of(y) == self._layer_of(tgt[1])
        if recorded:
            near_floor = on_target_floor and abs(_jd_dy) <= 2
            if near_floor:
                first = self._recorded_drop_near
                if first is None or abs(y - first[1]) > 1:
                    first = self._recorded_drop_near = (self._dot_sample_at, y)
                if self._dot_sample_at - first[0] < .1:
                    return r
            else:
                self._recorded_drop_near = None
        else:
            near_floor = (-_jd_up2) < _jd_dy < float(self.JUMP_ARRIVE_DY)
        if near_floor:
            self._jump_fail_count = 0
            self._jd_reset()
            self.kc.release_all()                  # 马上停：下/左右/跳全部松开
            self.log("✅ 下跳成功：黄点 Y 与目标巡航点相差 %.0f 像素，停止按键交回巡航"
                     % abs(y - float(tgt[1])))
            self._enter_nav_horiz()
            return r

        # ---- ② 下落判定：黄点 Y 向下超过 2 像素 = 这一跳生效了、人在往下掉 ----
        #   **立刻暂停动作**（松开下/跳，不再连按），等落稳再决定要不要继续跳。
        dy = y - self._jump_start_y
        if dy > self.JUMP_FALL_DY:
            if not getattr(self, "_jd_falling", False):
                self._jd_falling = True
                self._jd_fall_y = y
                self._jd_settle_t = now
                self.log("⬇️ 下跳：检测到下落 %.0f 像素，暂停按键等落地" % dy)
            self.kc.release("down")
            self._jd_tap_t = None
            # 还在往下掉 -> 刷新"落稳"计时
            if self._jd_fall_y is None or y > self._jd_fall_y:
                self._jd_fall_y = y
                self._jd_settle_t = now
            if self._jd_settle_t is None:
                self._jd_settle_t = now
            settle = self.JUMP_SETTLE_SEC * (2 if on_target_floor else 1)
            settled_at = self._dot_sample_at if recorded else now
            if settled_at - self._jd_settle_t >= settle:
                if on_target_floor and _jd_dy >= -self.JUMP_ARRIVE_DY:
                    self._jd_reset()
                    self.log("✅ 已下到第 %d 层，开始向巡航点移动" % (self._layer_of(y) + 1))
                    self._enter_nav_horiz()
                    return r
                # 落地了但还没到目标层 -> 继续跳（重进下跳：会先 X 对齐再按住下 0.3 秒）
                self.log("↘️ 已落地但还没到目标层（Y=%.0f 目标=%.0f），继续下一次下跳"
                         % (y, float(tgt[1])))
                self._jump_fail_count = 0          # 这一跳有效果，不算失败
                self._enter_jump_down(previous_y=y if recorded else None)
            return r

        # ---- ③ 这一跳没生效（黄点没往下掉）：重试，连续失败 3 次就换巡航点 ----
        retry_interval = max(1.0, self.JUMP_RETRY_INTERVAL) if recorded else self.JUMP_RETRY_INTERVAL
        if self._jump_retry_t0 and now - self._jump_retry_t0 > retry_interval:
            self._jump_fail_count += 1
            if self._jump_fail_count >= self.JUMP_FAIL_MAX:
                self.log("❌ 跳下连续失败3次，重新选目标")
                self._jump_fail_count = 0
                self.kc.release_all()
                self._pick_next_target()
                self._enter_nav_horiz()
                return r
            self._enter_jump_down(previous_y=self._jump_start_y if recorded else None)
            return r
            # ★ 2026-10-13（审查报告漏洞 2）：这里原有 4 行"跳下验证超时"死代码
            #   （前面已 return，永远走不到），已删除。超时兜底由 ③ 段
            #   "连续失败 JUMP_FAIL_MAX 次 -> 重新选目标" 负责。
        # 下跳验证期间也实时水平对齐
        dx = tgt[0] - x
        if not recorded and abs(dx) > 2:
            if dx > 0:
                self.kc.hold("right"); self.kc.release("left")
            else:
                self.kc.hold("left"); self.kc.release("right")
        return r

    def _jd_reset(self):
        """清掉下跳的临时状态（下落/落稳/按跳计时）。"""
        self._jd_down_t = None
        self._jd_tap_t = None
        self._jd_falling = False
        self._jd_fall_y = None
        self._jd_settle_t = None

    def _do_horiz_nav(self, dx, *, tolerance=None, allow_dash=True):
        now = time.monotonic()
        self.kc.release("down")

        dead_zone = max(1, int(self.ARRIVE_X_THRESHOLD if tolerance is None else tolerance))
        if abs(dx) <= dead_zone:
            self.kc.release("left")
            self.kc.release("right")
            self._move_dir = None
            return

        moving = self._human_hold_dir("right" if dx > 0 else "left", now)
        mode = self.move_type
        # 巡航差值是小地图像素。接近航点时用步行完成最后一段。
        dash_distance = {"闪现": 10, "二段跳": 15}.get(mode)
        if (not moving or not allow_dash or not self.fast_move
                or dash_distance is None or abs(dx) <= dash_distance
                or now < self._next_dash_time or self._dot_sample_at <= self._last_dash_t):
            return

        low, high = self.fast_move_cooldowns[mode]
        cooldown = low if low == high else random.uniform(low, high)
        self._last_dash_t = now
        if mode == "闪现":
            self.kc.tap(self.dash_key)
        else:
            second_delay = Human.jitter(0.3, 0.15)
            self.kc.tap(self.jkey)
            self.kc.delay_tap(self.jkey, second_delay)
            # 等第二跳发完并松键，再开始下一组。
            cooldown = max(cooldown, second_delay + .20)
        self._next_dash_time = now + cooldown

    def _human_hold_dir(self, desired, now):
        """拟人换向：方向反转时先回中20~80ms再按新方向，避免机器式瞬间换向。
        返回True表示当前帧已在按住目标方向（空档期返回False，期间不闪现/二段跳）。"""
        if self._move_dir is not None and self._move_dir != desired:
            self.kc.release("left"); self.kc.release("right")
            self._move_switch_until = now + Human.switch_gap()
        self._move_dir = desired
        if now < self._move_switch_until:
            self.kc.release("left"); self.kc.release("right")
            return False
        opp = "left" if desired == "right" else "right"
        self.kc.hold(desired); self.kc.release(opp)
        return True

    def set_buffs(self, buffs):
        self.buffs = []
        for b in buffs:
            self.buffs.append({
                "key": b.get("key", "f1"),
                "interval": max(10, int(b.get("interval", 180))),
                "next_time": 0
            })

    def _check_buffs(self):
        if not self.buffs or not self.run:
            return
        now = time.monotonic()
        if (now < max(self._buff_cast_until, self._smart_burst_until)
                or self.kc.board_jump_active() or self._jp_seq
                or self.sub_st in (self.NAV_CLIMBING, self.NAV_VERT_ALIGN,
                                   self.NAV_JUMP_DOWN, self.NAV_JUMP_VERIFY)):
            return
        # ★ 2026-10-31（代码审查 R4）：Buff 键留空时 tap("") 会静默失败（每次都加不上、
        #   也没有任何提示）。这里直接跳过空键，并且只在第一次提醒用户去填。
        try:
            _empty = [b for b in self.buffs if not str(b.get("key", "") or "").strip()]
            if _empty:
                if not getattr(self, "_buff_empty_warned", False):
                    self._buff_empty_warned = True
                    self.log("⚠️ 有 %d 个 Buff 没填按键，已跳过（在「Buff设置」里补上）" % len(_empty))
                self.buffs = [b for b in self.buffs if str(b.get("key", "") or "").strip()]
        except Exception:
            pass
        due = [b for b in self.buffs if b["next_time"] != 0 and now >= b["next_time"]]
        if not due:
            return
        # 每个到期Buff各停留1秒、每隔1秒按下一个（间隔太短游戏会加不上，按用户要求保留）
        self.kc.release_all()
        keys = []
        for i, b in enumerate(due):
            if i == 0:
                self.kc.tap(b["key"])                    # 第一个立即按
            else:
                self.kc.delay_tap(b["key"], 1.0 * i)     # 之后每隔1秒按一个，保证逐个加上
            keys.append(b["key"])
            b["next_time"] = now + b["interval"] * random.uniform(0.9, 1.1)
        # 每多一个Buff多停留1秒；暂停窗内update()会冻结防卡死基准，不会误触发原地乱跳
        window = 1.0 * len(due)
        self._buff_cast_until = now + window
        self.log(f"✨ 加Buff: {' '.join(keys)}（每个停留1秒，共暂停{window:.0f}秒）")

    def _atk(self, kill_detected=False):
        # ★★【修站桩·缺口 G-1】站桩下"盲目打怪/被打反击"这条循环**结构性不可达**
        #    （用户验收标准：站桩下所有会走路的循环都必须不可达）。
        #    为什么必须在这里拦：`_atk()` 是本程序里**唯一**会"长时间按住方向键
        #    走路"的地方 —— 它每帧 `kc.hold(dir_key)`（L7082 起），持续
        #    `phase_dur`（自适应，上限 attack_max_dur）秒；而且它还会
        #    `_pick_next_target()` 换点、`_resume_after_road_attack()` 复位导航子状态。
        #    站桩闸门（StandGate）能截断单次按住，但拦不住"每帧重新按住"这个循环，
        #    所以必须在**循环入口**整条短路。
        #    正常路径由 `set_stand_mode(True)` 复位 `self.st` 挡住，这里是第二道防线：
        #    万一以后有新代码在站桩下把 `self.st` 设成 ATTACK，也走不进这个循环。
        if getattr(self, "stand_mode", False):
            try:
                self.kc.release_all()
            except Exception:
                pass
            self.st = self.CRUISE
            self.sub_st = None
            self.attack_phase = 0
            self.attack_dir = None
            self.kt = None
            self._last_y = None
            self._road_attack = False
            self._road_attack_round = 0
            self._pre_attack_sub_st = None
            return {"event": "stand_no_attack_loop"}
        el = time.monotonic() - self.at_t0
        r = {"event":"attacking", "attack_elapsed":str(round(el, 1)), "phase":self.attack_phase}

        if self.attack_phase == 1:
            dir_key = "left" if self.attack_dir == "right" else "right"
        else:
            dir_key = self.attack_dir

        if dir_key == "left":
            self.kc.hold("left")
            self.kc.release("right")
        else:
            self.kc.hold("right")
            self.kc.release("left")

        # 第一下受人类反应延迟控制；之后按随机区间间隔出技能，不用固定频率
        _now_tap = time.monotonic()
        if _now_tap >= self._attack_first_tap_t and _now_tap >= self._next_atk_tap_t:
            delay = self._tap_attack(self._cur_attack_key)
            self._attack_jump_until = _now_tap + delay + 0.20 if delay is not None else 0.0
            self._next_atk_tap_t = _now_tap + (delay or 0.0) + Human.atk_gap()

        phase_dur = self.max_dur
        if self.kill_samples:
            avg = sum(self.kill_samples) / len(self.kill_samples)
            # M1修复：自适应攻击时长不能低于min_kill的1.5倍，避免杀不死怪导致卡死
            phase_dur = min(self.max_dur, max(avg, self.min_kill * 1.5))

        if self.kt is None and kill_detected:
            self.kt = el
            kill_time = el
            self.kill_samples.append(kill_time)
            if len(self.kill_samples) >= 5:
                self.max_dur = min(self.attack_max_dur, max(self.min_kill, sum(self.kill_samples) / len(self.kill_samples)))
            r.update({"event":"kill_detected", "kill_time":str(round(el, 2))})
            self.log(f"🎯 击杀! {el:.2f}s | 平均: {self.max_dur:.1f}s (样本: {len(self.kill_samples)})")
            # 击杀后50%概率直接结束本次打怪，不换边、不进入后续任何操作
            if random.random() < 0.50:
                self.kc.release_all()
                if self._road_attack:
                    self._road_attack = False; self._road_attack_round = 0
                    self.st = self.CRUISE; self.attack_phase = 0; self.attack_dir = None
                    self._last_y = None
                    self._resume_after_road_attack()
                    r["event"] = "road_attack_kill_end"
                else:
                    self.st = self.CRUISE; self.sub_st = None
                    self.attack_phase = 0; self.attack_dir = None
                    self._stuck_last_x = None
                    self._pick_next_target()
                    r["event"] = "attack_kill_early_end"
                self.log("🎯 击杀触发50%提前结束本次打怪")
                return r

        if el < self._phase_min_dur:
            return r

        kill_ok = self.kt is not None
        timeout_ok = el >= phase_dur and time.monotonic() >= self._attack_jump_until

        if not kill_ok and not timeout_ok:
            return r

        if self._road_attack:
            if self._road_attack_round == 0:
                # 第一轮结束，决定是否换边
                if self._road_attack_switch:
                    self._road_attack_round = 1
                    self.attack_phase = 0
                    self.kt = None
                    self.at_t0 = time.monotonic()
                    self._phase_min_dur = self._rand_min_dur()
                    # 换边：反转方向
                    self.attack_dir = "left" if self.attack_dir == "right" else "right"
                    self.log(f"🔄 反击换边打一次 (面向: {self.attack_dir})")
                    r["event"] = "road_attack_switch"
                    return r
                else:
                    # 不换边，直接结束，恢复之前的状态
                    self.kc.release_all()
                    self._road_attack = False
                    self._road_attack_round = 0
                    self.st = self.CRUISE
                    self.attack_phase = 0
                    self.attack_dir = None
                    self._last_y = None
                    self._resume_after_road_attack()
                    r["event"] = "road_attack_finished"
                    return r
            else:
                # 换边的第二轮结束，恢复之前的状态
                self.kc.release_all()
                self._road_attack = False
                self._road_attack_round = 0
                self.st = self.CRUISE
                self.attack_phase = 0
                self.attack_dir = None
                self._last_y = None
                self._resume_after_road_attack()
                r["event"] = "road_attack_finished"
                return r

        if self.attack_phase == 0:
            if random.random() < 0.20:
                self.kc.release_all()
                self.st = self.CRUISE
                self.sub_st = None
                self.attack_phase = 0
                self.attack_dir = None
                self._stuck_last_x = None
                self._pick_next_target()
                r["event"] = "attack_single_round"
                self.log(f"🔄 单轮结束 → 新目标 (最大时长: {self.max_dur:.1f}s)")
                return r
            else:
                self.attack_phase = 1
                self.kt = None
                self.at_t0 = time.monotonic()
                self._phase_min_dur = self._rand_min_dur()
                opp = "left" if self.attack_dir == "right" else "right"
                self.log(f"🔄 换边攻击: {self.attack_dir}→{opp}")
                r["event"] = "attack_flip"
                return r
        else:
            self.kc.release_all()
            self.st = self.CRUISE
            self.sub_st = None
            self.attack_phase = 0
            self.attack_dir = None
            self._stuck_last_x = None
            self._pick_next_target()
            r["event"] = "attack_finished"
            self.log(f"🔄 攻击结束 → 新目标 (最大时长: {self.max_dur:.1f}s)")
            return r

class AnimatedTabBar(tk.Frame):
    TAB_LABELS = ["坐标", "操作", "键位", "连接", "日志"]

    def __init__(self, master, on_tab_change=None, *, labels=None, compact=False, **kwargs):
        super().__init__(master, bg=Theme.BG, **kwargs)
        self._on_tab_change = on_tab_change
        self._current = 0
        self._buttons = []
        self._build(self.TAB_LABELS if labels is None else labels, compact)

    def _build(self, labels, compact):
        btn_container = tk.Frame(self, bg=Theme.PANEL, padx=4, pady=2 if compact else 4)
        btn_container.pack(fill="x", pady=(0, 4) if compact else (3, 5))
        for index, label in enumerate(labels):
            btn_container.columnconfigure(index, weight=1, uniform="tabs")
            btn = tk.Button(btn_container, text=label, font=("Microsoft YaHei UI", 9 if compact else 10, "bold"),
                            relief="flat", bd=0, padx=6, pady=2 if compact else 5, cursor="hand2",
                            highlightthickness=1, highlightbackground=Theme.PANEL,
                            highlightcolor=Theme.ACCENT, takefocus=True,
                            activebackground=Theme.SURFACE, activeforeground=Theme.TEXT,
                            command=lambda index=index: self._on_click(index))
            btn.grid(row=0, column=index, sticky="ew", padx=2)
            btn.bind("<Return>", lambda event, index=index: self._select_from_keyboard(index))
            btn.bind("<Left>", lambda event, index=index: self._select_from_keyboard(index - 1))
            btn.bind("<Right>", lambda event, index=index: self._select_from_keyboard(index + 1))
            self._buttons.append(btn)
        self._paint_selection()

    def _select_from_keyboard(self, index):
        index %= len(self._buttons)
        self._buttons[index].focus_set()
        self._on_click(index)
        return "break"

    def _paint_selection(self):
        for index, button in enumerate(self._buttons):
            selected = index == self._current
            button.config(bg=Theme.ACCENT_BG if selected else Theme.PANEL,
                          fg=Theme.ACCENT if selected else Theme.TEXT2)

    def _on_click(self, idx):
        if idx == self._current:
            return
        self._current = idx
        self._paint_selection()
        if self._on_tab_change:
            self._on_tab_change(idx)

# ========== GUI ==========
class App:
    PAD = 6
    MIN_WIDTH = 680
    MIN_HEIGHT = 740
    SETTINGS_HEIGHT = 395

    def __init__(self, root):
        self.root = root
        # ★ 把 Tkinter 吞掉的回调异常暴露出来。
        #   Tkinter 默认把按钮/事件回调里抛的异常打到 **stderr** 就算了 ——
        #   而我们是用 pythonw / 打包成 exe 跑的，根本没有 stderr，
        #   于是"点了按钮什么都没发生"，用户完全不知道为什么。
        #   这里改成：写进界面日志 + 弹一次提示，任何按钮出错都不再是哑的。
        try:
            root.report_callback_exception = self._report_callback_exception
        except Exception:
            pass
        self.root.title("Halcyon")      # 软件名
        self._vision_health_bad = ""      # 上一次报过的识别模型错误（避免刷屏）

        # --- 新增：设置主程序窗口图标 ---
        try:
            self.root.iconbitmap(ICON_PATH)  # 如果使用 PNG，替换为：self.root.iconphoto(True, tk.PhotoImage(file=ICON_PATH))
        except Exception:
            pass  # 找不到图标时不报错
        # --- 新增结束 ---

        self.root.configure(bg=Theme.BG)
        self.cfg = load_config()
        # 诊断探针开关（默认关；config.json 里 "debug_probe": true 打开）
        try:
            global _DEBUG_PROBE
            _DEBUG_PROBE = bool(self.cfg.get("debug_probe", False))
        except Exception:
            pass
        try:
            width = max(self.MIN_WIDTH, int(float(self.cfg.get("win_w", self.MIN_WIDTH))))
            height = max(self.MIN_HEIGHT, int(float(self.cfg.get("win_h", 770))))
        except (ValueError, TypeError, OverflowError):
            width, height = self.MIN_WIDTH, 770
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(self.MIN_WIDTH, self.MIN_HEIGHT)
        self.root.resizable(True, True)

        apply_dark_theme(self.root)
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        # 识别置信度滑块（ttk clam：槽和滑块都能单独设色，tk.Scale 在深色底上几乎看不见）
        try:
            style.configure("Cyber.Horizontal.TScale",
                            background=Theme.ACCENT,
                            troughcolor=Theme.INSET,
                            bordercolor=Theme.BORDER,
                            lightcolor=Theme.ACCENT,
                            darkcolor=Theme.ACCENT_BG,
                            gripcount=0,
                            sliderlength=22,
                            sliderthickness=18,
                            relief="flat")
            style.map("Cyber.Horizontal.TScale",
                      background=[("active", "#00FFFF"), ("pressed", "#00B8D4")])
        except Exception:
            pass

        self.hwnd = None
        self.vision_panel = None
        self._frame_source = None      # 画面来源（采集卡/推流）；None=本机抓窗口
        self._capture_probe_busy = False
        self._capture_closing = False
        self._capture_error = ""
        self._game_view = None
        # ★ 后台线程 → 主线程 的回调队列。
        #   详见 _ui_post()：跨线程直接 root.after() 只在主线程处于
        #   mainloop 中才被转发，否则会静默失败，界面就永远停在中间状态。
        self._ui_queue = queue.Queue()
        # ★ 2026-10-02：UI 回送队列必须**从 App 一建好就有人消费**。
        #   以前只在主界面 _tick 链里 drain —— 卡密窗口/启动早期排进来的回调
        #   永远不执行（用户实测：一直「验证中…」、一直「正在解绑…」）。
        #   这里起一个**独立**的 100ms 循环，不依赖任何其它定时器。
        try:
            self.root.after(100, self._drain_ui_loop)
        except Exception:
            pass
        self.dot = YellowDot()
        self.kill = KillDet()
        self.hpmp = HpMpDet()
        self.bot = AutoBot(self.dot, self.kill, self.hpmp)
        self.bot.wait_when_no_mob = bool(self.cfg.get("wait_when_no_mob", False))
        self.bot.set_group_attack_key(self.cfg.get("group_attack_key"),
                                      symmetric_key=self.cfg.get("symmetric_group_attack_key"))
        self.bot.set_attack_pattern(self.cfg.get("attack_pattern"),
                                    self.cfg.get("jump_attack_delay_min"),
                                    self.cfg.get("jump_attack_delay_max"))
        normal_interval = self.cfg["normal_attack_interval"]
        self.bot.normal_attack_interval = tuple(normal_interval) if normal_interval is not None else None
        # ★ 2026-10-03（审查 P3-2，复核确认为真）：AutoBot 自己没有 cfg 属性，
        #   而 _climb_top_tol 里读 self.cfg -> AttributeError 被 except 吞掉 ->
        #   配置项 climb_top_tol_px **配了也没用**。这里把 App 的 cfg 交给它。
        try:
            self.bot.cfg = self.cfg
        except Exception:
            pass
        # ★★★ 2026-10-05（用户实测"设置了识别到怪物打 2 次，没什么变化"的真正根因）：
        #   这些打怪参数以前**只在"用户动过界面控件"时才推给 bot**（挂在控件 trace 上）。
        #   重启脚本后 bot 是新建的，里面全是 __init__ 的默认值（攻击次数=1），
        #   而界面下拉框/配置里显示的是用户设的值 —— 于是"界面显示 2、实际按 1 打"。
        #   这里在启动时统一推一次，config.json 里的值这才真正生效。
        try:
            self.bot.set_vision_options(
                attack_times=self.cfg.get("smart_attack_times", 2),
                hold_min=self.cfg.get("smart_hold_min", 0.3),
                hold_max=self.cfg.get("smart_hold_max", 0.5),
                clear_min=self.cfg.get("smart_clear_min", 0.4),
                clear_max=self.cfg.get("smart_clear_max", 0.7))
            # ★ 2026-10-06（用户方案）：黄点≈角色中心、地图点=脚底 -> 读坐标时补掉这个偏移
            try:
                self.bot.player_feet_offset_px = 0.0   # 2026-10-08 用户要求：不再做脚底补偿（保留属性仅为兼容）
            except Exception:
                self.bot.player_feet_offset_px = 0.0
            # ★ 2026-10-06：一轮里每一下攻击的空档（可调）
            try:
                self.bot.ATK_BURST_GAP_MIN = float(self.cfg.get("atk_burst_gap_min", 0.24) or 0.24)
                self.bot.ATK_BURST_GAP_MAX = float(self.cfg.get("atk_burst_gap_max", 0.32) or 0.32)
            except Exception:
                pass
            print("[INFO] 打怪参数已按 config.json 生效：识别到怪物攻击 %d 次，确认期 %.2f~%.2f 秒"
                  "；坐标脚底补偿 %.1fpx"
                  % (self.bot.SMART_ATTACK_TIMES, self.bot.SMART_HOLD_MIN,
                     self.bot.SMART_HOLD_MAX,
                     float(getattr(self.bot, "player_feet_offset_px", 0.0) or 0.0)))
        except Exception as _e:
            print("[WARN] 启动时下发打怪参数失败: %r" % (_e,))
        # ★ 把 AutoBot 的日志接到界面日志上。
        #   以前全项目**没有任何地方接这根线** —— AutoBot.log 只写 logger（控制台），
        #   界面上一条都看不到，表现得就是"日志只输出血量减少，其他都不输出"。
        #   （vision_panel / lie_alert 早就接了 log=self.log，只有 bot 漏了。）
        try:
            self.bot.log = self.log
        except Exception:
            pass
        # 攻击距离一变就把预览窗口的红框同步过去（回调方式，避免 bot 反向依赖 App）
        try:
            self.bot.vision_range_cb = self._push_attack_range
        except Exception:
            pass
        self._last_hp_potion = 0
        self._last_mp_potion = 0
        self._mp_zero_since = None  # 蓝量归零开始时间
        self._zero_alerted = False  # 防止重复弹窗
        self._mp_alerted = False    # 问题2修复：空蓝停止只弹一次
        self._hp_zero_start = None    # 新增：记录血量开始为0的时间
        self._last_hp = None
        self._was_running = False
        self._tick_started = False  # 问题1修复：tick循环只允许一条，防止重复点查找窗口产生并行tick
        # ★ 2026-10-01（连接提速）：界面建好后立刻在后台预热视觉识别（显卡查询/选卡/会话加载），
        #   这样用户点「查找窗口」时这些一次性开销已经付过了，连接只要几百毫秒。
        # ★ 2026-10-01：老用户配置自动迁移到新 640 模型（不用删配置，也不会继续用旧模型）
        try:
            migrate_vision_cfg(os.path.join(APP_DIR, "_data", "vision_config.json"))
        except Exception:
            pass
        # ★ 2026-10-01（用户反馈"启动非常卡"）：**默认不做启动预热** ——
        #   预热要起 PowerShell 查显卡、建 DirectML 会话、加载 38MB 模型，
        #   刚启动就和界面/游戏抢资源，用户会觉得脚本卡住。改成默认关闭；
        #   真要预热（比如客户机磁盘特别慢）可以设 vision_prewarm=true 打开。
        try:
            _pw = bool(self.cfg.get("vision_prewarm", False))
            if not _pw:
                # 也认视觉配置里的同名开关（两处都能设，默认都是关）
                try:
                    import json as _j
                    _vc = _j.load(open(os.path.join(APP_DIR, "_data", "vision_config.json"),
                                       encoding="utf-8-sig"))
                    _pw = bool(_vc.get("vision_prewarm", False))
                except Exception:
                    _pw = False
            if _pw:
                self._start_prewarm()
        except Exception:
            pass
        self._tick_error_count = 0
        self._last_cfg_mtime = 0
        self._last_save_time = time.monotonic()
        # 修复：初始化小地图图片对象，防止首次连接时 _disp_mm 报错
        self._mm_photo = None
        # 右上角小地图实时预览开关：纯内存态，默认关闭，且【不写入/读取 config】，
        # 每次启动都必须手动点开才会有预览（用户明确要求）。
        self._mm_preview_on = False
        self._cur_tab = self.COORD_TAB
        # 兼容旧引用（_save_cfg/_update_mm 历史上读过该变量）；固定为关，不再绑定控件、不持久化。
        self.mm_show_var = tk.StringVar(value="关")
        self.bot.on_log = self.log
        # 输入层的报错（例如"Interception 驱动不可用，脚本不会有任何输入"）也走界面日志
        try:
            self.bot.kc.set_input_log(self.log)
        except Exception:
            pass
        # 启动时应用已保存的输入方式，连接状态由输入模块写入日志。
        try:
            _ib = str(self.cfg.get("input_backend", "driver") or "driver").strip().lower()
            _rev_ib = {"本机 · 驱动输入": "driver",
                       "硬件级输入": "hardware", "ESP32-S3 键鼠板": "esp32"}
            _ib = _rev_ib.get(str(self.cfg.get("input_backend", "")), _ib)
            if _ib in ("auto", "virtualhid", "winuhid", "sendinput"):
                _ib = "driver"        # 老配置里的这些值一律归一到本机驱动
            if _ib in ("driver", "net", "hidbox", "hardware", "vnc", "esp32"):
                # ★ 2026-10-25：vnc 也要在这里下发（以前漏了 —— 上次选 VNC 的话，
                #   重启后输入模块一直是 driver，键鼠根本不走 VNC）
                self.bot.kc.set_input_mode(_ib)
                if _ib == "esp32":
                    self._apply_esp32_cfg()
                print("[INFO] 输入方式已按 config.json 生效：%s（当前可用=%s）"
                      % (_ib, bool(getattr(self.bot.kc, "input_available", False))))
        except Exception as _e:
            print("[WARN] 启动时下发输入方式失败: %r" % (_e,))

        top = tk.Frame(self.root, bg=Theme.PANEL)
        top.pack(fill="x")
        toolbar = tk.Frame(top, bg=Theme.PANEL)
        toolbar.pack(fill="x", padx=14, pady=(10, 8))
        tk.Label(toolbar, text="Halcyon", bg=Theme.PANEL, fg=Theme.TEXT,
                 font=("Segoe UI Semibold", 17)).pack(side="left")
        self.lbl_status = tk.Label(toolbar, text="未连接", bg=Theme.PANEL, fg=Theme.WARN,
                                   font=("Microsoft YaHei UI", 9), padx=4)
        self.lbl_status.pack(side="left", padx=(10, 0))
        ModernButton(toolbar, text="连接采集卡", command=self._connect_capture_card,
                     bg_color=Theme.ACCENT, fg_color=Theme.INSET, parent_bg=Theme.PANEL,
                     padx=12, pady=6).pack(side="right")
        self.btn_game_view = ModernButton(
            toolbar, text="显示画面", command=self._toggle_game_view, parent_bg=Theme.PANEL,
            bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=10, pady=6)
        self.btn_game_view.pack(side="right", padx=8)
        self._international_banner = tk.Label(
            top, bg=Theme.ACCENT_BG, fg=Theme.WARN, font=("Microsoft YaHei UI", 9, "bold"),
            padx=8, pady=5, anchor="w", justify="left", wraplength=485)
        nav = tk.Frame(top, bg=Theme.PANEL)
        nav.pack(fill="x", padx=14, pady=(0, 2))
        tk.Label(nav, text="当前地图", bg=Theme.PANEL, fg=Theme.TEXT2,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(0, 8))
        maps = load_maps()
        current_map = self.cfg.get("map", "蚂蚁洞1（右下角）")
        if current_map not in maps:
            current_map = next(iter(maps), "")
        self.cfg["map"] = current_map
        self._cw_map_catalog = any(m.get("cw_map_id") for m in maps.values())
        self._map_title_catalog = maps
        self._map_title_source = None
        self._map_title_lock = None
        self._map_title_choice = None
        self._map_title_choice_time = 0.0
        self._map_title_preview = None
        self._map_title_manual = False
        self._map_title_generation = 0
        self._map_title_next_scan = 0.0
        self._map_title_busy = False
        self._map_title_reader = None
        self._map_title_result = queue.SimpleQueue()
        self.map_var = tk.StringVar(value=current_map)
        self.cmb_map = CyberDropdown(nav, variable=self.map_var, values=list(maps), width=17)
        self.cmb_map.pack(side="left", fill="x", expand=True)
        self.cmb_map.cmb.bind("<<ComboboxSelected>>", self._choose_main_map)
        if self._cw_map_catalog:
            map_status = tk.Frame(top, bg=Theme.PANEL)
            map_status.pack(fill="x", padx=14, pady=(2, 8))
            self._map_title_confirm = ModernButton(
                nav, text="确认锁图", command=self._confirm_main_map,
                bg_color=Theme.ACCENT_BG, fg_color=Theme.TEXT, parent_bg=Theme.PANEL, padx=10, pady=4)
            self._map_title_confirm.pack(side="right", padx=(8, 0))
            self._map_title_status = tk.Label(
                map_status, text="收到画面后自动识别地图", bg=Theme.PANEL, fg=Theme.TEXT2,
                font=("Microsoft YaHei UI", 9), anchor="w", justify="left", wraplength=430)
            self._map_title_status.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self._map_title_status.bind("<Configure>", self._resize_map_title_status)
            self._map_title_confirm.set_enabled(False)

        self._main_split = tk.PanedWindow(self.root, orient=tk.VERTICAL, bg=Theme.BORDER,
                                         bd=0, sashwidth=7, sashrelief="flat")
        self._main_split.bind("<Configure>", self._layout_preview, add="+")
        self._preview_orientation = None
        self._preview_host = tk.Frame(self._main_split, bg=Theme.INSET)
        self._work_area = tk.Frame(self._main_split, bg=Theme.BG)
        self._main_split.add(self._work_area, minsize=self.SETTINGS_HEIGHT, stretch="always")
        self.tab_bar = AnimatedTabBar(self._work_area, on_tab_change=self._show_tab)
        self.tab_bar.pack(fill="x", padx=self.PAD)
        self.content = tk.Frame(self._work_area, bg=Theme.BG)
        self.content.pack(fill="both", expand=True, padx=self.PAD, pady=(0, self.PAD))

        # --- Tab 1: 键位与移动 ---
        self.tab1 = tk.Frame(self.content, bg=Theme.BG)
        kf = tk.LabelFrame(self.tab1, text="  键位设置  ", bg=Theme.BG,
                           fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                           bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        kf.pack(fill="x", expand=False, padx=4, pady=4)
        kr = tk.Frame(kf, bg=Theme.BG); kr.pack(fill="x", padx=8, pady=(8, 2))
        kr.grid_columnconfigure(0, minsize=90)
        kr.grid_columnconfigure(2, minsize=90)
        tk.Label(kr, text="攻击键:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e")
        self.akey = tk.StringVar(value=self.cfg.get("attack", "a"))
        KeyBindingButton(kr, self.akey, on_change=self._save_key_settings).grid(row=0, column=1, padx=(6, 4))

        # + 号按钮：添加攻击键Ⅱ（圆润角）
        self._btn_add_atk2 = ModernButton(kr, text="＋", command=self._add_attack_key,
                                          bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                                          font=("Microsoft YaHei", 12, "bold"),
                                          radius=8, padx=10, pady=2, parent_bg=Theme.BG)
        self._btn_add_atk2.grid(row=0, column=2, padx=(2, 20))

        tk.Label(kr, text="跳跃键:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=3, sticky="e")
        self.jkey = tk.StringVar(value=self.cfg.get("jump", "alt"))
        KeyBindingButton(kr, self.jkey, on_change=self._save_key_settings).grid(row=0, column=4, padx=6)

        tk.Label(kr, text="群攻键:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=1, column=0, sticky="e", pady=(4, 0))
        self.group_attack_key_var = tk.StringVar(value=self.bot.group_attack_key)
        KeyBindingButton(kr, self.group_attack_key_var, on_change=self._save_key_settings).grid(
            row=1, column=1, padx=(6, 4), pady=(4, 0))
        clear_group = ModernButton(kr, text="清除", command=self._clear_group_attack_key,
                                   bg_color=Theme.SURFACE, fg_color=Theme.TEXT2, radius=8,
                                   padx=8, pady=3, parent_bg=Theme.BG)
        clear_group.grid(row=1, column=2, padx=(2, 20), pady=(4, 0), sticky="w")
        clear_group.set_enabled(bool(self.group_attack_key_var.get()))
        self.group_attack_key_var.trace_add(
            "write", lambda *_: clear_group.set_enabled(bool(self.group_attack_key_var.get())))

        # 攻击键Ⅱ行（初始隐藏）—— 与上方kr使用相同列配置对齐
        self._atk2_frame = tk.Frame(kf, bg=Theme.BG)
        self.akey2 = tk.StringVar(value=self.cfg.get("attack2", "s") or "s")
        self.atk2_prob_var = tk.StringVar(value="50%")
        self._prob_values = [f"{i}%" for i in range(10, 91, 10)]
        self._atk2_frame.grid_columnconfigure(0, minsize=90)
        self._atk2_frame.grid_columnconfigure(2, minsize=90)

        tk.Label(self._atk2_frame, text="攻击键Ⅱ:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e")
        self._atk2_key_button = KeyBindingButton(self._atk2_frame, self.akey2, on_change=self._save_key_settings)
        self._atk2_key_button.grid(row=0, column=1, padx=(6, 4))

        # X 号按钮：删除攻击键Ⅱ（圆润角，与+号统一大小）
        self._btn_del_atk2 = ModernButton(self._atk2_frame, text="✕", command=self._remove_attack_key,
                                          bg_color=Theme.SURFACE, fg_color=Theme.WARN,
                                          font=("Microsoft YaHei", 12, "bold"),
                                          radius=8, padx=10, pady=2, parent_bg=Theme.BG)
        self._btn_del_atk2.grid(row=0, column=2, padx=(2, 20), sticky="w")

        # 技能概率：两个下拉框竖排，右对齐跳跃键位置
        prob_wrap = tk.Frame(self._atk2_frame, bg=Theme.BG)
        prob_wrap.grid(row=0, column=3, columnspan=2, sticky="w", padx=6)

        # 用grid确保两个下拉框水平对齐
        prob_wrap.grid_columnconfigure(0, minsize=62)
        prob_wrap.grid_columnconfigure(1, minsize=50)

        # 攻击键概率（可调，上面）
        _a2p = self.cfg.get("attack2_prob", 50)
        self.atk1_prob_var = tk.StringVar(value=f"{100 - _a2p}%")
        self._cmb_prob1 = CyberDropdown(prob_wrap, variable=self.atk1_prob_var,
                                        values=self._prob_values, width=5)
        self._cmb_prob1.grid(row=0, column=0, pady=(0, 2), sticky="w")
        tk.Label(prob_wrap, text="攻击键", bg=Theme.BG, fg=Theme.WARN,
                 font=("Microsoft YaHei", 8)).grid(row=0, column=1, padx=(4, 0), pady=(0, 2), sticky="w")
        self._cmb_prob1.cmb.bind("<<ComboboxSelected>>", self._on_prob_change)

        # 攻击键Ⅱ概率（自动计算，灰色不可选，下面）
        self.atk2_prob_var = tk.StringVar(value=f"{_a2p}%")
        self._cmb_prob2 = CyberDropdown(prob_wrap, variable=self.atk2_prob_var,
                                        values=self._prob_values, width=5, state="disabled")
        self._cmb_prob2.grid(row=1, column=0, sticky="w")
        tk.Label(prob_wrap, text="攻击键Ⅱ", bg=Theme.BG, fg=Theme.WARN,
                 font=("Microsoft YaHei", 8)).grid(row=1, column=1, padx=(4, 0), sticky="w")

        # 攻击键Ⅱ下方说明小字
        self._atk2_hint = tk.Label(self._atk2_frame, text="右边可以设置2个技能的释放概率",
                                   bg=Theme.BG, fg=Theme.WARN,
                                   font=("Microsoft YaHei", 7))
        self._atk2_hint.grid(row=1, column=0, columnspan=3, sticky="w", padx=(0, 0), pady=(2, 0))

        # 红色提示
        self._atk_note = tk.Label(kf, text="在这台 Windows 按键，或右键输入键名。Esc 取消。",
                                  bg=Theme.BG, fg=Theme.TEXT2,
                                  font=("Microsoft YaHei", 8))
        self._atk_note.pack(anchor="w", padx=10, pady=(0, 6))

        # 如果配置中有attack2，显示攻击键Ⅱ
        self._atk2_visible = False
        if self.cfg.get("attack2"):
            self._toggle_atk2(True)
            self._on_prob_change()

        self.kill_thresh_var = tk.StringVar(value=str(self.cfg.get("kill_threshold", 50)))

        # --- Buff 设置 ---
        bufff = tk.LabelFrame(self.tab1, text="  Buff设置  ", bg=Theme.BG,
                              fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                              bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        bufff.pack(fill="x", padx=4, pady=4)
        buff_toolbar = tk.Frame(bufff, bg=Theme.BG)
        buff_toolbar.pack(fill="x", padx=8, pady=(6, 2))
        ModernButton(buff_toolbar, text="添加 Buff", command=lambda: self._add_buff_row(""),
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=9, pady=3).pack(side="left")
        self._buff_next = ModernButton(buff_toolbar, text="下一页", command=lambda: self._show_buff_page(self._buff_page + 1),
                                       bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=8, pady=3)
        self._buff_next.pack(side="right")
        self._buff_page_label = tk.Label(buff_toolbar, bg=Theme.BG, fg=Theme.TEXT2, width=8)
        self._buff_page_label.pack(side="right")
        self._buff_prev = ModernButton(buff_toolbar, text="上一页", command=lambda: self._show_buff_page(self._buff_page - 1),
                                       bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=8, pady=3)
        self._buff_prev.pack(side="right")
        self._buff_page = 0
        self.buff_container = tk.Frame(bufff, bg=Theme.BG)
        self.buff_container.pack(fill="x", padx=8, pady=6)
        self.buff_rows = []
        _buffs_cfg = self.cfg.get("buffs", [{"key": "f1", "interval": 180}])
        if not _buffs_cfg:
            _buffs_cfg = [{"key": "f1", "interval": 180}]
        for _b in _buffs_cfg:
            self._add_buff_row(_b.get("key", "f1"), _b.get("interval", 180), show=False)
        self._show_buff_page(0)

        self.tab3 = tk.Frame(self.content, bg=Theme.BG)
        self.tab4 = tk.Frame(self.content, bg=Theme.BG)

        try:
            from input_driver.input_manager import BACKEND_LABELS, label_of
        except Exception:
            BACKEND_LABELS = {}
            try:
                def label_of(k):
                    return str(k)
            except Exception:
                pass

        laf = tk.LabelFrame(self.tab3, text="  测谎相关  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        # ★★★ 2026-10-14（用户要求重排）：
        #   第一行：自动过测谎（开/关） + 检测间隔（并到同一行）
        #   第二行：测谎时播放声音（开/关） + 试听
        #   状态行：只反映「自动过测谎」的开关，**不再和播放声音相关**
        self._build_international_alert(laf)
        _lr0 = tk.Frame(laf, bg=Theme.BG); _lr0.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(_lr0, text="自动过测谎", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.lie_pass_var = tk.StringVar(
            value=("开" if self.cfg.get("lie_pass_enable", True) else "关"))
        CyberDropdown(_lr0, variable=self.lie_pass_var, values=["开", "关"],
                      width=6).pack(side="left", padx=(6, 16))
        tk.Label(_lr0, text="检测间隔:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        # ★★★ 2026-10-14（用户要求：测谎只给 3 秒，检测要最快）：默认 **0.2 秒**；删掉 2 秒档
        _li_v = float(self.cfg.get("lie_interval", 0.2) or 0.2)
        self.lie_interval_var = tk.StringVar(
            value=("1秒" if _li_v >= 0.75 else ("0.5秒" if _li_v >= 0.35 else "0.2秒")))
        CyberDropdown(_lr0, variable=self.lie_interval_var,
                      values=["0.2秒", "0.5秒", "1秒"],
                      width=6).pack(side="left", padx=(6, 0))

        _lr = tk.Frame(laf, bg=Theme.BG); _lr.pack(fill="x", padx=8, pady=(4, 2))
        tk.Label(_lr, text="测谎时警报", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        # ★ 2026-10-11：默认"开"（用户要求：检测到介绍弹窗就马上响铃声）。
        #   老配置里写死的 false 由迁移 lie_050_default_20261012 改成 true。
        self.lie_enable_var = tk.StringVar(value="开" if self.cfg.get("lie_enable", True) else "关")
        CyberDropdown(_lr, variable=self.lie_enable_var, values=["开", "关"],
                      width=6).pack(side="left", padx=(6, 10))
        # ★ 2026-10-12（用户要求：远程排查"开了声音提醒也没声音"）：
        #   加一个「试听」按钮 —— 点了立刻播一次（走三层兜底），
        #   成功用什么方式播的、失败什么原因，都写在日志里，客户截个图就能定位。
        try:
            self.lie_test_btn = ModernButton(
                _lr, text="试听", command=self._lie_test_sound,
                bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                font=("Microsoft YaHei", 9, "bold"), padx=10, pady=4)
            self.lie_test_btn.pack(side="left", padx=(0, 14))
        except Exception:
            pass

        # ★ 2026-10-18（用户要求）：测谎记录 —— 每次触发/结局都写进 测谎记录.txt
        _lr1b = tk.Frame(laf, bg=Theme.BG); _lr1b.pack(fill="x", padx=8, pady=(2, 2))
        try:
            ModernButton(_lr1b, text="测谎记录", command=self._open_lie_log,
                         bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                         font=("Microsoft YaHei", 9), padx=10, pady=4).pack(side="left")
        except Exception:
            pass
        self.lie_rec_count = tk.Label(_lr1b, text="今天 0 次", bg=Theme.BG, fg=Theme.TEXT2,
                                      font=("Microsoft YaHei", 9, "bold"))
        self.lie_rec_count.pack(side="left", padx=(8, 10))
        self.lie_rec_latest = tk.Label(_lr1b, text="最新：还没有记录", bg=Theme.BG,
                                       fg=Theme.TEXT2, font=("Microsoft YaHei", 8),
                                       anchor="w", justify="left", wraplength=300)
        self.lie_rec_latest.pack(side="left", fill="x", expand=True)
        try:
            self._lie_log_refresh()
        except Exception:
            pass

        # 状态行：只反映「自动过测谎」的开关（不再和播放声音相关），后面再跟运行状态
        _lr2 = tk.Frame(laf, bg=Theme.BG); _lr2.pack(fill="x", padx=8, pady=(2, 2))
        self.lie_status_lbl = tk.Label(_lr2, text="", bg=Theme.BG, fg=Theme.TEXT2,
                                       font=("Microsoft YaHei", 9, "bold"), anchor="w",
                                       justify="left", wraplength=430)
        self.lie_status_lbl.pack(fill="x")
        self._lie_state_apply()          # 初始化：开=绿「已开启，等待测谎」/ 关=红「已关闭」
        tk.Label(laf, text="预告弹窗出现时响铃。自动过测谎为实验功能。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8),
                 anchor="w", justify="left", wraplength=515).pack(fill="x", padx=8, pady=(0, 6))
        try:
            self.lie_pass_var.trace_add("write", self._on_lie_option_change)
            self.lie_enable_var.trace_add("write", self._on_lie_option_change)
            self.lie_interval_var.trace_add("write", self._on_lie_option_change)
        except Exception:
            pass

        # 连接页仍共用这里的输入设置变量。
        ibf = tk.LabelFrame(self.content, text="  输入方式  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        # 窄窗口下不能一行塞太多，否则按钮和提示会被截断 ——
        # 这里拆成多行，每行只放一件事，长提示用 wraplength 自动换行。
        irow = tk.Frame(ibf, bg=Theme.BG); irow.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(irow, text="输入方式:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        # ★ 输入方式四项 ——
        #     本机 · 驱动输入 / 双机 · 网络 / HID 盒子（需自备）
        #     / 硬件级输入（盒子插在本机 USB）
        #   本机「系统按键（SendInput）」已彻底删除；虚拟 HID 那一套已整体移除。
        #   老配置里的 auto/sendinput/virtualhid 由 label_of() 归一，统一落到本机驱动。
        # ★ 2026-10-21：加「VNC（远程桌面）」；老的 net/sendinput/虚拟HID 一律归一到 driver/hardware
        _ilabels = [BACKEND_LABELS[k] for k in ("driver", "hardware", "esp32", "hidbox", "vnc")
                    if k in BACKEND_LABELS]
        _ib0 = str(self.cfg.get("input_backend", "driver") or "driver").strip().lower()
        if _ib0 in ("net", "双机 · 网络", "sendinput", "winapi", "virtualhid"):
            _ib0 = "hardware"
        if str(self.cfg.get("input_backend", "")).strip() == "ESP32-S3 键鼠板":
            _ib0 = "esp32"
        if _ib0 not in ("driver", "hidbox", "hardware", "hid_box", "hid-box", "msdk", "vnc", "esp32"):
            _ib0 = "driver"
        self.input_backend_var = tk.StringVar(value=label_of(_ib0))
        CyberDropdown(irow, variable=self.input_backend_var,
                      values=_ilabels, width=24,
                      command=self._on_input_backend_pick).pack(side="left", padx=(6, 0))
        # 状态单独一行，窄窗口也放得下
        _irow2 = tk.Frame(ibf, bg=Theme.BG); _irow2.pack(fill="x", padx=8, pady=(0, 2))
        self.input_status_label = tk.Label(_irow2, text="当前: --", bg=Theme.BG, fg=Theme.TEXT2,
                                           font=("Microsoft YaHei", 9, "bold"),
                                           anchor="w", justify="left", wraplength=430)
        self.input_status_label.pack(fill="x")
        # ★ 驱动不可用时的醒目提示：必须在界面上直接说清"现在不会发出任何输入"
        #   （用户踩过的坑：驱动没装时脚本照跑，人物一动不动，界面上没有任何线索）
        self.input_warn_label = tk.Label(_irow2, text="", bg=Theme.BG, fg=Theme.WARN,
                                         font=("Microsoft YaHei", 9, "bold"),
                                         anchor="w", justify="left", wraplength=430)
        self.input_warn_label.pack(fill="x")
        # --- HID 盒子（客户自备）：选「HID 盒子（需自备）」时出现/可用 ---
        #   ★ 界面文案规则：只说「HID 盒子」「已连接 / 未连接」，不出现任何英文驱动/设备名。
        self.hidbox_box = tk.Frame(ibf, bg=Theme.BG)
        self.hidbox_ip_var = tk.StringVar(value=str(self.cfg.get("hidbox_ip", "") or ""))
        try:
            _hb_port0 = int(self.cfg.get("hidbox_port", 6234) or 6234)
        except Exception:
            _hb_port0 = 6234
        self.hidbox_port_var = tk.StringVar(value=str(_hb_port0))
        self.hidbox_uuid_var = tk.StringVar(value=str(self.cfg.get("hidbox_uuid", "") or ""))
        self.hidbox_proto_var = tk.StringVar(
            value=HIDBOX_PROTO_LABELS.get(hidbox_proto_of(self.cfg.get("hidbox_proto", "")),
                                          HIDBOX_PROTO_TEXTS[0]))
        _hrow = tk.Frame(self.hidbox_box, bg=Theme.BG)
        _hrow.pack(fill="x", padx=8, pady=(4, 2))
        tk.Label(_hrow, text="盒子 IP:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.hidbox_ip_entry = tk.Entry(_hrow, textvariable=self.hidbox_ip_var, width=13,
                                        bg="#151525", fg=Theme.TEXT, insertbackground=Theme.TEXT,
                                        relief="flat", font=("Consolas", 10))
        self.hidbox_ip_entry.pack(side="left", padx=(4, 8))
        tk.Label(_hrow, text="端口:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.hidbox_port_entry = tk.Entry(_hrow, textvariable=self.hidbox_port_var, width=6,
                                          bg="#151525", fg=Theme.TEXT, insertbackground=Theme.TEXT,
                                          relief="flat", font=("Consolas", 10))
        self.hidbox_port_entry.pack(side="left", padx=(4, 8))
        tk.Label(_hrow, text="机器码:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.hidbox_uuid_entry = tk.Entry(_hrow, textvariable=self.hidbox_uuid_var, width=9,
                                          bg="#151525", fg=Theme.TEXT, insertbackground=Theme.TEXT,
                                          relief="flat", font=("Consolas", 10))
        self.hidbox_uuid_entry.pack(side="left", padx=(4, 0))
        _hrow2 = tk.Frame(self.hidbox_box, bg=Theme.BG)
        _hrow2.pack(fill="x", padx=8, pady=(0, 2))
        tk.Label(_hrow2, text="协议:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.hidbox_proto_cmb = CyberDropdown(_hrow2, variable=self.hidbox_proto_var,
                                              values=HIDBOX_PROTO_TEXTS, width=17,
                                              command=self._on_hidbox_proto_pick)
        self.hidbox_proto_cmb.pack(side="left", padx=(4, 8))
        self.hidbox_test_btn = ModernButton(_hrow2, text="测试连接", command=self._hidbox_test)
        self.hidbox_test_btn.pack(side="left")
        _hrow3 = tk.Frame(self.hidbox_box, bg=Theme.BG)
        _hrow3.pack(fill="x", padx=8, pady=(0, 2))
        tk.Label(_hrow3, text="状态:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.hidbox_status_label = tk.Label(_hrow3, text="未配置", bg=Theme.BG, fg=Theme.TEXT2,
                                            font=("Microsoft YaHei", 9, "bold"), anchor="w",
                                            justify="left", wraplength=380)
        self.hidbox_status_label.pack(side="left", padx=(6, 0))
        tk.Label(self.hidbox_box,
                 text="HID 盒子需自备（插在游戏机上、与脚本机同一局域网），"
                      "配置 IP/端口后点「测试连接」。没有盒子请选「本机 · 驱动输入」。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=430).pack(fill="x", padx=8, pady=(0, 4))
        # 改配置立即生效：焦点离开 / 回车就把界面上的值落到配置并下发给输入层
        for _hw in (self.hidbox_ip_entry, self.hidbox_port_entry, self.hidbox_uuid_entry):
            _hw.bind("<FocusOut>", lambda _e: self._hidbox_apply_cfg())
            _hw.bind("<Return>", lambda _e: self._hidbox_apply_cfg())
        # --- 双机：被控端配对码 + 自动发现 ---
        drow = tk.Frame(ibf, bg=Theme.BG); drow.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(drow, text="被控端配对码:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.net_code_var = tk.StringVar(value=str(self.cfg.get("net_code", "")))
        tk.Entry(drow, textvariable=self.net_code_var, width=12, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat",
                 font=("Consolas", 10)).pack(side="left", padx=(6, 8))
        ModernButton(drow, text="自动发现并连接", command=self._net_pair).pack(side="left")
        # 提示只用逗号和句号
        tk.Label(ibf, text="被控端跑起来以后点上面的按钮，会自动在局域网里找到它。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=430).pack(fill="x", padx=8, pady=(2, 2))
        # HID 盒子：按当前选择显示/隐藏配置区；启动时按 config.json 回填
        # （只有真的选了盒子才会去连盒子，没选就一个网络包都不发）
        try:
            self._refresh_hidbox_ui()
            self._refresh_hidbox_state()
            if self._input_backend_value() in ("hidbox", "auto"):
                self._hidbox_apply_cfg(switch=True, probe=False)
        except Exception:
            pass
        movf = tk.LabelFrame(self.tab4, text="  快速移动  ", bg=Theme.BG,
                             fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                             bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        mr1 = tk.Frame(movf, bg=Theme.BG); mr1.pack(fill="x", padx=8, pady=(8, 4))
        mr1.grid_columnconfigure(0, minsize=90)
        tk.Label(mr1, text="快速移动:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e")
        self.fast_move_var = tk.StringVar(value="开" if self.cfg.get("fast_move", False) else "关")
        self.fast_move_cmb = CyberDropdown(mr1, variable=self.fast_move_var, values=["关", "开"], width=8)
        self.fast_move_cmb.grid(row=0, column=1, padx=6)
        mr2 = tk.Frame(movf, bg=Theme.BG); mr2.pack(fill="x", padx=8, pady=(4, 8))
        mr2.grid_columnconfigure(0, minsize=90)
        mr2.grid_columnconfigure(2, minsize=90)
        tk.Label(mr2, text="移动方式:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e")
        self.move_type_var = tk.StringVar(value=self.cfg.get("move_type", "闪现"))
        self.move_type_cmb = CyberDropdown(mr2, variable=self.move_type_var, values=["闪现", "二段跳"], width=8)
        self.move_type_cmb.grid(row=0, column=1, padx=(6, 20))
        tk.Label(mr2, text="闪现键:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=2, sticky="e")
        self.dash_key = tk.StringVar(value=self.cfg.get("dash_key", "space"))
        self.dash_key_button = KeyBindingButton(mr2, self.dash_key, on_change=self._save_key_settings)
        self.dash_key_button.grid(row=0, column=3, padx=6)

        cooldowns = resolve_fast_move_cooldowns(self.cfg.get("fast_move_cooldowns"))
        self._fast_move_cooldown_fields = {}
        for mode, bounds in cooldowns.items():
            row = tk.Frame(movf, bg=Theme.BG)
            row.pack(fill="x", padx=8, pady=(0, 6))
            row.grid_columnconfigure(0, minsize=90)
            tk.Label(row, text=f"{mode}冷却", bg=Theme.BG, fg=Theme.TEXT,
                     font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e")
            low, high = (tk.StringVar(value=str(value)) for value in bounds)
            for column, variable, label in ((1, low, "到"), (3, high, "秒")):
                entry = tk.Entry(row, textvariable=variable, width=7, justify="center",
                                 bg=Theme.INSET, fg=Theme.TEXT, insertbackground=Theme.TEXT,
                                 relief="flat", highlightthickness=1, highlightbackground=Theme.BORDER,
                                 highlightcolor=Theme.ACCENT, font=("Consolas", 10))
                entry.grid(row=0, column=column, padx=(6, 3), ipady=3)
                for event in ("<Return>", "<KP_Enter>", "<FocusOut>"):
                    entry.bind(event, lambda _event, current=mode: self._apply_fast_move_cooldown(current))
                tk.Label(row, text=label, bg=Theme.BG, fg=Theme.TEXT2,
                         font=("Microsoft YaHei", 9)).grid(row=0, column=column + 1, sticky="w")
            error = tk.Label(row, bg=Theme.BG, fg=Theme.WARN, font=("Microsoft YaHei", 9))
            self._fast_move_cooldown_fields[mode] = (low, high, error)

        def _on_fast_move_change(*args):
            enabled = self.fast_move_var.get() == "开"
            self.move_type_cmb.cmb.config(state="readonly" if enabled else "disabled")
            self.dash_key_button.set_enabled(self.move_type_var.get() == "闪现")

        self.fast_move_var.trace_add("write", _on_fast_move_change)
        self.move_type_var.trace_add("write", _on_fast_move_change)
        _on_fast_move_change()

        # 视觉识别
        vf = tk.LabelFrame(self.tab4, text="  智能视觉识别  ", bg=Theme.BG, fg=Theme.TEXT,
                           font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                           highlightbackground=Theme.BORDER, highlightthickness=1)
        vf.pack(fill="x", padx=4, pady=1)
        vr0=tk.Frame(vf,bg=Theme.BG);vr0.pack(fill="x",padx=8,pady=(6,3))
        tk.Label(vr0, text="视觉识别:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).pack(side="left")
        self.vision_enabled_var = tk.StringVar(value="开" if self.cfg.get("vision_enabled", True) else "关")
        CyberDropdown(vr0, variable=self.vision_enabled_var, values=["开", "关"], width=6).pack(side="left", padx=(6, 18))
        # 识别模型固定为 YOLO（已去掉下拉框/模板切换）
        self.vision_engine_var = tk.StringVar(value="YOLO")
        self.vision_model_label = tk.Label(vr0, text="怪物识别  YOLO", bg=Theme.BG,
                                           fg=Theme.GOOD,
                                           font=("Microsoft YaHei", 10, "bold"))
        self.vision_model_label.pack(side="left")
        role_row = tk.Frame(vf, bg=Theme.BG)
        role_row.pack(fill="x", padx=8, pady=(0, 4))
        tk.Label(role_row, text="人物定位  独立 CV + 小地图黄点", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        ModernButton(role_row, text="手动标定", command=self._open_maple_calibration,
                     bg_color=Theme.ACCENT, fg_color=Theme.BG, padx=10, pady=4).pack(side="left", padx=8)
        ModernButton(role_row, text="重新锁定", command=self._relock_maple_role,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=10, pady=4).pack(side="left")
        vr1=tk.Frame(vf,bg=Theme.BG);vr1.pack(fill="x",padx=8,pady=(0,3))
        # ★ 2026-10-14（用户要求）：按钮改成「预览窗口：开/关」下拉框，选项即时生效
        # ★ 2026-10-14（用户要求）：和上一行「视觉识别:」对齐 —— 标签不加 padx、
        #   下拉框宽度也用 6，这样两行的文字左边和下拉框左边都在同一条竖线上。
        tk.Label(vr1, text="预览窗口:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.vision_win_var = tk.StringVar(value="关")
        self._cmb_vision_win = CyberDropdown(vr1, variable=self.vision_win_var,
                                               values=["开", "关"], width=6,
                                               command=self._on_vision_win_change)
        self._cmb_vision_win.pack(side="left", padx=(6, 0))
        # ★★★ 2026-10-13（用户要求）：
        #   · _vision_user_on = 「视觉识别」这个**总开关**的用户意图。关掉之后，
        #     任何打怪模式都不许再把模型偷偷拉起来（以前的偷跑 bug 见 _sync_vision_for_modes）；
        #   · _sw_sync = 两个开关（视觉识别 / 站桩的怪物识别）互相同步时的**防递归**标记。
        self._vision_user_on = (self.vision_enabled_var.get() == "开")
        self._sw_sync = False
        # 职业/攻击距离/视觉开关一改就立刻生效（不用保存、不用重开预览窗口）
        try:
            self.vision_enabled_var.trace_add("write", self._on_vision_enabled_change)
        except Exception:
            pass
        self._sync_vision_model_label()

        # 识别置信度（YOLO 阈值）：拖动即时预览，松手写入 vision_config.json 并热重载
        vr1b=tk.Frame(vf,bg=Theme.BG);vr1b.pack(fill="x",padx=8,pady=(2,0))
        tk.Label(vr1b, text="识别置信度:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.vision_conf_var = tk.DoubleVar(value=self._read_yolo_conf())
        self.vision_conf_scale = ttk.Scale(
            vr1b, variable=self.vision_conf_var, from_=0.05, to=0.95,
            orient="horizontal", length=200, takefocus=0,
            style="Cyber.Horizontal.TScale", command=self._on_vision_conf_move)
        self.vision_conf_scale.pack(side="left", padx=(6, 8))
        self.vision_conf_lbl = tk.Label(vr1b, text="%.2f" % self.vision_conf_var.get(),
                                        bg=Theme.BG, fg=Theme.ACCENT, width=5,
                                        font=("Consolas", 11, "bold"))
        self.vision_conf_lbl.pack(side="left")
        tk.Label(vr1b, text="推荐 0.85", bg=Theme.BG, fg=Theme.GOOD,
                 font=("Microsoft YaHei", 9, "bold")).pack(side="left", padx=(10, 0))
        self.vision_conf_scale.bind("<ButtonRelease-1>", self._apply_vision_conf)
        tk.Label(vf, text="阈值越低越灵敏，越高越容易漏掉远处的怪。松手即生效。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=515).pack(fill="x", padx=8, pady=(2, 2))

        vr2=tk.Frame(vf,bg=Theme.BG);vr2.pack(fill="x",padx=8,pady=(0,6))
        self.vision_status_label=tk.Label(vr2,text="未连接游戏窗口",bg=Theme.BG,fg=Theme.TEXT2,font=("Consolas",8,"bold"));self.vision_status_label.pack(side="left",padx=2)
        self.vision_rate_label = tk.Label(vr2, text="", bg=Theme.BG, fg=Theme.TEXT2,
                                          font=("Microsoft YaHei UI", 9))
        self.vision_rate_label.pack(side="right", padx=2)
        self._vision_rate_sample = None

        # 每 2 秒检查一次识别模型是否真的加载成功（失败要吼出来，别让人以为"这局没怪"）
        try:
            self.root.after(2000, self._vision_health_tick)
        except Exception:
            pass

        # 打怪模式（四个控件统一大小、两列对齐）
        mf = tk.LabelFrame(self.tab4, text="  打怪模式  ", bg=Theme.BG, fg=Theme.TEXT,
                           font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                           highlightbackground=Theme.BORDER, highlightthickness=1)
        mf.pack(fill="x", padx=4, pady=1)
        mg = tk.Frame(mf, bg=Theme.BG); mg.pack(fill="x", padx=8, pady=(8, 2))
        mg.grid_columnconfigure(0, minsize=78)      # 标签列
        mg.grid_columnconfigure(1, minsize=112)     # 控件列
        mg.grid_columnconfigure(2, minsize=78)
        mg.grid_columnconfigure(3, minsize=112)

        tk.Label(mg, text="智能打怪:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="e", pady=3)
        self.smart_monster_var = tk.StringVar(value="开" if self.cfg.get("smart_monster", True) else "关")
        CyberDropdown(mg, variable=self.smart_monster_var, values=["开", "关"], width=6).grid(row=0, column=1, sticky="w", padx=(6, 16), pady=3)

        tk.Label(mg, text="盲打模式:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).grid(row=0, column=2, sticky="e", pady=3)
        self.blind_attack_var = tk.StringVar(value="开" if self.cfg.get("blind_attack", False) else "关")
        CyberDropdown(mg, variable=self.blind_attack_var, values=["开", "关"], width=5).grid(row=0, column=3, sticky="w", padx=(6, 0), pady=3)
        # 智能打怪 / 盲打模式 互斥：开一个自动关另一个（谁被打开谁生效）
        try:
            self.smart_monster_var.trace_add("write", lambda *a: self._on_monster_mode_change("smart"))
            self.blind_attack_var.trace_add("write", lambda *a: self._on_monster_mode_change("blind"))
        except Exception:
            pass

        # 站桩模式已挪到独立的「站桩模式」方框里（见下面），这里不再占一行

        # ★★ 2026-10-12（用户要求）：
        #   ① 原来的「选择职业」改叫「攻击距离」——它选的就是红框横向半宽的档位；
        #   ② 原来的「攻击距离」输入框改成「自定义红框 开/关 + X、Y 两个小输入框」；
        #      X=红框横向半宽、Y=红框高度（客户端像素），留空就用档位默认值。
        tk.Label(mg, text="攻击距离:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).grid(row=1, column=0, sticky="e", pady=3)
        # 职业名字按用户要求改成通俗说法；老 config 里的旧名字自动换算
        _job0 = str(self.cfg.get("job_type", "短手"))
        try:
            _job0 = self.bot.JOB_ALIAS.get(_job0, _job0)
        except Exception:
            pass
        if _job0 not in ("短手", "中短手", "长手", "超长手"):
            _job0 = "短手"
        self.job_type_var = tk.StringVar(value=_job0)
        CyberDropdown(mg, variable=self.job_type_var, values=["短手", "中短手", "长手", "超长手"], width=6).grid(row=1, column=1, sticky="w", padx=(6, 8), pady=3)

        # 自定义红框：X / Y 两个小输入框（留空 = 用左边档位默认值）
        _ax0 = str(self.cfg.get("attack_range_x", "") or "").strip()
        _ay0 = str(self.cfg.get("attack_range_y", "") or "").strip()
        _ac0 = bool(self.cfg.get("attack_range_custom", False))
        # 老版本兼容：以前"自定义攻击距离"存在 attack_range（数字），读进来当 X 用
        if not _ax0:
            _old_ar = str(self.cfg.get("attack_range", "自动") or "自动").strip()
            if _old_ar not in ("", "自动"):
                try:
                    _legacy_x = self._parse_box_num(_old_ar)
                    if _legacy_x:
                        _ax0 = str(_legacy_x)
                        _ac0 = True
                except Exception:
                    pass
        self.attack_custom_var = tk.StringVar(value=("开" if _ac0 else "关"))
        self.attack_x_var = tk.StringVar(value=_ax0)
        self.attack_y_var = tk.StringVar(value=_ay0)
        # ★ 自定义红框这一组（复选框 + X/Y）放进**一个子框**、横跨第 2~5 列：
        #   这张表格的列宽是和第 0/2 行共享的，单个控件摆进独立列会被列宽顶开、
        #   最右边的 Y 输入框直接挤出界面（实测 509px > 可用 491px，会被切掉）。
        _boxf = tk.Frame(mg, bg=Theme.BG)
        _boxf.grid(row=1, column=2, columnspan=4, sticky="w", padx=(6, 0), pady=3)
        tk.Checkbutton(_boxf, text="自定义红框", variable=self.attack_custom_var,
                       onvalue="开", offvalue="关", bg=Theme.BG, fg=Theme.TEXT,
                       activebackground=Theme.BG, activeforeground=Theme.ACCENT,
                       selectcolor="#151525", font=("Microsoft YaHei", 9),
                       bd=0, highlightthickness=0).pack(side="left")
        _xy_font = ("Microsoft YaHei", 9)
        # 允许留空或输入任意长度的十进制数字，输入后实时更新红框。
        def _digits_only(new):
            return new == "" or (new.isascii() and new.isdigit())
        _vcmd = (_boxf.register(_digits_only), "%P")
        tk.Label(_boxf, text="X:", bg=Theme.BG, fg=Theme.TEXT2, font=_xy_font).pack(
            side="left", padx=(8, 2))
        self.attack_x_entry = tk.Entry(_boxf, textvariable=self.attack_x_var, width=5,
                                       bg="#151525", fg=Theme.TEXT, insertbackground=Theme.ACCENT,
                                       font=_xy_font, validate="key", validatecommand=_vcmd)
        self.attack_x_entry.pack(side="left")
        tk.Label(_boxf, text="Y:", bg=Theme.BG, fg=Theme.TEXT2, font=_xy_font).pack(
            side="left", padx=(8, 2))
        self.attack_y_entry = tk.Entry(_boxf, textvariable=self.attack_y_var, width=5,
                                       bg="#151525", fg=Theme.TEXT, insertbackground=Theme.ACCENT,
                                       font=_xy_font, validate="key", validatecommand=_vcmd)
        self.attack_y_entry.pack(side="left")

        # 打多久还不死就判为"打不死的假目标"（掉落物/金币）。按自己攻击力设。
        tk.Label(mg, text="判假时限:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).grid(row=2, column=0, sticky="e", pady=3)
        self.giveup_var = tk.StringVar(value=str(self.cfg.get("smart_giveup_sec", 10.0)))
        gf = tk.Frame(mg, bg=Theme.BG)
        gf.grid(row=2, column=1, sticky="w", padx=(6, 16), pady=3)
        tk.Entry(gf, textvariable=self.giveup_var, width=5, bg="#151525", fg=Theme.TEXT, insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Label(gf, text="秒", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(side="left", padx=(3, 0))

        tk.Label(mg, text="假怪检测:", bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10)).grid(row=2, column=2, sticky="e", pady=3)
        self.fake_detect_var = tk.StringVar(value="开" if self.cfg.get("smart_fake_enable", False) else "关")
        CyberDropdown(mg, variable=self.fake_detect_var, values=["开", "关"], width=5).grid(row=2, column=3, sticky="w", padx=(6, 0), pady=3)
        self.wait_when_no_mob_var = tk.BooleanVar(value=bool(self.cfg.get("wait_when_no_mob", False)))
        tk.Checkbutton(mg, text="攻击范围无怪原地等待", variable=self.wait_when_no_mob_var,
                       command=self._on_wait_when_no_mob_change, bg=Theme.BG, fg=Theme.TEXT,
                       activebackground=Theme.BG, activeforeground=Theme.ACCENT,
                       selectcolor="#151525", font=("Microsoft YaHei", 9), bd=0, highlightthickness=0).grid(
                           row=3, column=0, columnspan=4, sticky="w", pady=3)
        try:
            self.giveup_var.trace_add("write", self._on_vision_option_change)
            self.fake_detect_var.trace_add("write", self._on_vision_option_change)
        except Exception:
            pass

        tk.Label(mf, text="红框以人物为中心。X 为半宽，Y 为总高度，留空使用默认值。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=535).pack(fill="x", padx=8, pady=(0, 4))
        # 职业/攻击距离一改就立刻刷新预览窗口的红框（不用保存、不用重开预览窗口）
        try:
            self.job_type_var.trace_add("write", self._on_vision_option_change)
            self.attack_custom_var.trace_add("write", self._on_vision_option_change)
            self.attack_x_var.trace_add("write", self._on_vision_option_change)
            self.attack_y_var.trace_add("write", self._on_vision_option_change)
            self._on_vision_option_change()
        except Exception:
            pass

        # --- 攻击频率（用户要求：独立大方框，放在智能打怪下面）---
        rcf = tk.LabelFrame(self.tab4, text="  打怪相关  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        rcf.pack(fill="x", padx=4, pady=1)
        _rc1 = tk.Frame(rcf, bg=Theme.BG); _rc1.pack(fill="x", padx=2, pady=(4, 1))
        self.rope_cd_on_var = tk.BooleanVar(value=bool(self.cfg.get("rope_cd_on", True)))
        self.rope_cd_sec_var = tk.StringVar(value=str(self.cfg.get("rope_cd_sec", 6.0)))
        tk.Checkbutton(_rc1, text="爬绳/下跳成功后", variable=self.rope_cd_on_var,
                       command=self._apply_rope_cd, bg=Theme.BG, fg=Theme.TEXT,
                       selectcolor=Theme.SURFACE, activebackground=Theme.BG,
                       font=("Microsoft YaHei", 9)).pack(side="left")
        _e_rc1 = tk.Entry(_rc1, textvariable=self.rope_cd_sec_var, width=4, bg="#1a1a2e",
                          fg="#FFD700", font=("Consolas", 10), insertbackground=Theme.ACCENT,
                          relief="flat", justify="center")
        _e_rc1.pack(side="left", padx=(4, 2))
        # ★ 2026-10-13（用户实测"设置不是立即生效"）：秒数框回车/失焦就立即应用
        for _ev in ("<Return>", "<KP_Enter>", "<FocusOut>"):
            try:
                _e_rc1.bind(_ev, lambda _e: self._apply_rope_cd())
            except Exception:
                pass
        tk.Label(_rc1, text="秒内只在当前层选点（哪怕只有一个点）", bg=Theme.BG,
                 fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).pack(side="left")

        # --- 随机发呆（★ 2026-10-13 用户要求：改成勾选，默认勾上；取消勾选就不生效）---
        _rc3 = tk.Frame(rcf, bg=Theme.BG); _rc3.pack(fill="x", padx=2, pady=(0, 8))
        self.human_idle_var = tk.BooleanVar(value=bool(self.cfg.get("human_idle_on", True)))
        tk.Checkbutton(_rc3, text="随机发呆（防止服务器检测行为层问题）",
                       variable=self.human_idle_var, command=self._apply_human_idle,
                       bg=Theme.BG, fg=Theme.TEXT, selectcolor=Theme.SURFACE,
                       activebackground=Theme.BG,
                       font=("Microsoft YaHei", 9)).pack(side="left")
        try:
            self.bot.human_idle_on = bool(self.cfg.get("human_idle_on", True))
            self.bot.set_stand_jiggle(on=bool(self.cfg.get("stand_jiggle_on", True)),
                                      sec=float(self.cfg.get("stand_jiggle_sec", 100.0) or 100.0))
            self.bot.hp_attack_on = bool(self.cfg.get("hp_attack_on", False))
            self.bot.hp_attack_times = int(self.cfg.get("hp_attack_times", 1) or 1)
            self.bot.hp_attack_key = str(self.cfg.get("hp_attack_key") or "").strip().lower()
        except Exception:
            pass
        try:
            # 启动即把配置里的值推给机器人（默认 on/6.0）
            self.bot.rope_cd_on = bool(self.cfg.get("rope_cd_on", True))
            self.bot.rope_cd_sec = float(self.cfg.get("rope_cd_sec", 6.0) or 6.0)
        except Exception:
            pass

        # ★★★ 2026-10-14（用户要求）：攻击次数做成「勾选 + 1~5 数字」，并放进「打怪相关」框 ——
        #   不勾选=1；超过 5 自动变 5；改动立即生效（推给机器人）。
        _atf = tk.Frame(rcf, bg=Theme.BG); _atf.pack(fill="x", padx=2, pady=(4, 2))
        # ★ 2026-10-17（用户要求）：**默认勾选、默认 2 次**。
        #   · 配置里没有这个键（全新安装）-> 勾选框=勾上、数字=2；
        #   · 配置里已有值 -> 尊重用户：>1 就勾上，=1 就不勾（不勾=1 是既有语义）。
        _at_missing = "smart_attack_times" not in self.cfg
        _at0 = max(1, min(5, int(self.cfg.get("smart_attack_times", 2) or 2)))
        # ★ 2026-10-17（用户要求）：**默认勾选**；不勾选也按 2 次算（1 次已取消）
        self.attack_times_on_var = tk.BooleanVar(value=True)
        self.attack_times_var = tk.StringVar(value=str(_at0))
        tk.Checkbutton(_atf, text="识别到怪物攻击多次:", variable=self.attack_times_on_var,
                       command=self._on_attack_times_change, bg=Theme.BG, fg=Theme.TEXT,
                       selectcolor=Theme.SURFACE, activebackground=Theme.BG,
                       font=("Microsoft YaHei", 9)).pack(side="left")
        tk.Entry(_atf, textvariable=self.attack_times_var, width=3, justify="center",
                 bg=Theme.SURFACE, fg=Theme.TEXT, insertbackground=Theme.TEXT, bd=1,
                 relief="solid").pack(side="left", padx=(6, 2))
        tk.Label(_atf, text="次（只能 2~5，不勾选=2）", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_times_var.trace_add("write", self._on_attack_times_change)
        self.attack_times_on_var.trace_add("write", self._on_attack_times_change)
        attack_pattern_row = tk.Frame(rcf, bg=Theme.BG)
        attack_pattern_row.pack(fill="x", padx=2, pady=(3, 2))
        tk.Label(attack_pattern_row, text="攻击方式", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_pattern_var = tk.StringVar(
            value=ATTACK_PATTERN_LABELS.get(str(self.cfg.get("attack_pattern")), "普通攻击")
        )
        CyberDropdown(attack_pattern_row, variable=self.attack_pattern_var,
                      values=list(ATTACK_PATTERN_LABELS.values()), width=10).pack(side="left", padx=6)

        jump_delay_row = tk.Frame(rcf, bg=Theme.BG)
        jump_delay_row.pack(fill="x", padx=2, pady=(0, 3))
        low, high = self.bot.jump_attack_delay
        self.jump_attack_low_var = tk.StringVar(value=str(low))
        self.jump_attack_high_var = tk.StringVar(value=str(high))
        tk.Label(jump_delay_row, text="跳跃到攻击间隔", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        for variable, separator in ((self.jump_attack_low_var, "至"), (self.jump_attack_high_var, "秒")):
            entry = tk.Entry(jump_delay_row, textvariable=variable, width=5, justify="center",
                             bg=Theme.SURFACE, fg=Theme.TEXT, insertbackground=Theme.TEXT)
            entry.pack(side="left", padx=(6, 3))
            entry.bind("<FocusOut>", self._on_attack_pattern_change)
            entry.bind("<Return>", self._on_attack_pattern_change)
            tk.Label(jump_delay_row, text=separator, bg=Theme.BG, fg=Theme.TEXT2,
                     font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_pattern_var.trace_add("write", self._on_attack_pattern_change)

        normal_interval_row = tk.Frame(rcf, bg=Theme.BG)
        normal_interval_row.pack(fill="x", padx=2, pady=(0, 3))
        low, high = self.bot.normal_attack_interval or ("", "")
        self.normal_attack_interval_low_var = tk.StringVar(value=str(low))
        self.normal_attack_interval_high_var = tk.StringVar(value=str(high))
        tk.Label(normal_interval_row, text="单次出手间隔", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        for variable, separator in ((self.normal_attack_interval_low_var, "至"),
                                    (self.normal_attack_interval_high_var, "秒")):
            entry = tk.Entry(normal_interval_row, textvariable=variable, width=5, justify="center",
                             bg=Theme.SURFACE, fg=Theme.TEXT, insertbackground=Theme.TEXT)
            entry.pack(side="left", padx=(6, 3))
            entry.bind("<FocusOut>", self._apply_normal_attack_interval)
            entry.bind("<Return>", self._apply_normal_attack_interval)
            tk.Label(normal_interval_row, text=separator, bg=Theme.BG, fg=Theme.TEXT2,
                     font=("Microsoft YaHei", 9)).pack(side="left")
        self.normal_attack_interval_notice = tk.Label(normal_interval_row, text="留空自动 · 仅普通单次",
                                                      bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9))
        self.normal_attack_interval_notice.pack(side="left", padx=(7, 0))

        # 掉血后，在下一轮智能攻击中按指定键。
        _haf = tk.Frame(rcf, bg=Theme.BG); _haf.pack(fill="x", padx=2, pady=(0, 4))
        self.hp_attack_on_var = tk.BooleanVar(value=bool(self.cfg.get("hp_attack_on", False)))
        self.hp_attack_times_var = tk.StringVar(value=str(max(1, min(5, int(self.cfg.get("hp_attack_times", 1) or 1)))))
        self.hp_attack_key_var = tk.StringVar(value=self.bot.hp_attack_key)
        tk.Checkbutton(_haf, text="掉血时补按键（仅智能打怪）", variable=self.hp_attack_on_var,
        command=self._on_hp_attack_change, bg=Theme.BG, fg=Theme.TEXT,
        selectcolor=Theme.SURFACE, activebackground=Theme.BG,
        font=("Microsoft YaHei", 9)).pack(side="left")
        KeyBindingButton(_haf, self.hp_attack_key_var, on_change=self._save_key_settings).pack(
            side="left", padx=(4, 2))
        tk.Button(_haf, text="恢复跟随攻击键", command=self._clear_hp_attack_key, bg=Theme.SURFACE,
                  fg=Theme.TEXT2, activebackground=Theme.ACCENT_BG, activeforeground=Theme.TEXT,
                  relief="flat", font=("Microsoft YaHei", 9)).pack(side="left", padx=2)
        tk.Entry(_haf, textvariable=self.hp_attack_times_var, width=3, justify="center",
        bg=Theme.SURFACE, fg=Theme.TEXT, insertbackground=Theme.TEXT, bd=1,
        relief="solid").pack(side="left", padx=(6, 2))
        tk.Label(_haf, text="次（1~5）", bg=Theme.BG, fg=Theme.TEXT2,
        font=("Microsoft YaHei", 9)).pack(side="left")
        self.hp_attack_times_var.trace_add("write", self._on_hp_attack_change)
        self.hp_attack_on_var.trace_add("write", self._on_hp_attack_change)

        # --- 站桩模式（独立方框；和智能打怪/盲打三选一，互斥）---
        stf = tk.LabelFrame(self.tab4, text="  站桩模式  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        stf.pack(fill="x", padx=4, pady=1)
        # ★ 用 grid 排版：标签列等宽、下拉列等宽，三行上下对齐（用户要求"美观一点"）
        stg = tk.Frame(stf, bg=Theme.BG); stg.pack(fill="x", padx=2, pady=(8, 2))
        # ★ 2026-10-17（用户反馈：右边文字显示不全）：两列都收窄，下拉框和右侧说明整体左移
        stg.grid_columnconfigure(0, minsize=64)     # 标签列
        stg.grid_columnconfigure(1, minsize=88)     # 下拉列
        _STW = 10                                   # 三个下拉框统一宽度

        tk.Label(stg, text="站桩模式:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=0, column=0, sticky="w", pady=3)
        self.stand_mode_var = tk.StringVar(value="开" if self.cfg.get("stand_mode", False) else "关")
        CyberDropdown(stg, variable=self.stand_mode_var, values=["开", "关"],
                      width=_STW).grid(row=0, column=1, sticky="w", padx=(2, 10), pady=3)
        tk.Label(stg, text="到唯一航点后站着打，不换点", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 8), anchor="w", justify="left").grid(
                 row=0, column=2, sticky="w", pady=3)

        # ★★★ 2026-10-13（用户要求）：删掉「怪物识别」这个开关 ——
        #   站桩现在固定不识别怪物，只按攻击方向一直打（识别模型会自动关掉）。
        self.stand_monster_var = tk.StringVar(value="关")   # 只作兼容占位，界面不再显示

        # --- ★ 2026-10-13（用户要求）：站桩防无效化微动（每 N 秒 左→右→左 / 右→左→右）---
        tk.Label(stg, text="防无效化:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=1, column=0, sticky="w", pady=3)
        _sjf = tk.Frame(stg, bg=Theme.BG)
        _sjf.grid(row=1, column=1, columnspan=2, sticky="w", padx=(2, 10), pady=3)
        self.stand_jiggle_var = tk.BooleanVar(value=bool(self.cfg.get("stand_jiggle_on", True)))
        self.stand_jiggle_sec_var = tk.StringVar(value=str(self.cfg.get("stand_jiggle_sec", 100.0)))
        tk.Checkbutton(_sjf, text="每", variable=self.stand_jiggle_var,
                       command=self._apply_stand_jiggle, bg=Theme.BG, fg=Theme.TEXT,
                       selectcolor=Theme.SURFACE, activebackground=Theme.BG,
                       font=("Microsoft YaHei", 9)).pack(side="left")
        _e_sj = tk.Entry(_sjf, textvariable=self.stand_jiggle_sec_var, width=5, bg="#1a1a2e",
                         fg="#FFD700", font=("Consolas", 10), insertbackground=Theme.ACCENT,
                         relief="flat", justify="center")
        _e_sj.pack(side="left", padx=(4, 2))
        # ★★★ 2026-10-13（用户实测"设置成 10 秒没见动"）：秒数框**回车或失去焦点**
        #   就立即生效（以前只有点勾选框才应用，改完数字人不去点勾选框 = 白改）。
        for _ev in ("<Return>", "<KP_Enter>", "<FocusOut>"):
            try:
                _e_sj.bind(_ev, lambda _e: self._apply_stand_jiggle())
            except Exception:
                pass
        tk.Label(_sjf, text="秒微动一次，净位移≈0，防攻击无效化",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8)).pack(side="left")
        tk.Label(stg, text="攻击方向:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).grid(row=2, column=0, sticky="w", pady=3)
        # ★ 2026-10-12（用户要求）：只保留「只打左边 / 只打右边」，**删掉"左右随机"**。
        #   老配置里的 "random" 一律显示成"只打左边"（配合下面的迁移）。
        _sd = {"left": "只打左边", "right": "只打右边", "random": "只打左边"}
        self.stand_dir_var = tk.StringVar(
            value=_sd.get(str(self.cfg.get("stand_attack_dir", "left")), "只打左边"))
        self.stand_dir_cmb = CyberDropdown(stg, variable=self.stand_dir_var,
                                           values=["只打左边", "只打右边"],
                                           width=_STW)
        self.stand_dir_cmb.grid(row=2, column=1, sticky="w", padx=(2, 10), pady=3)
        self.stand_dir_hint = tk.Label(stg, text="识别怪物关掉以后才能选",
                                       bg=Theme.BG, fg=Theme.TEXT2,
                                       font=("Microsoft YaHei", 8),
                                       anchor="w", justify="left")
        self.stand_dir_hint.grid(row=2, column=2, sticky="w", pady=3)

        # 文案只使用文字，逗号，句号（用户长期要求）。
        # 2026-10-03 更新：站桩现在到位后不再移动，旧文案说会自动挪回去，与实测不符。
        tk.Label(stf, text="想带怪物识别打怪：改用智能打怪，上层只设一个点位，下层只设绳子。",
                 bg=Theme.BG, fg="#FF6B6B", font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=470).pack(fill="x", padx=2, pady=(4, 6))
        try:
            self.stand_mode_var.trace_add("write", self._on_stand_mode_change)
            # ★ 2026-10-13：stand_monster_var 只作兼容占位，界面已无此开关，不再挂 trace
            self.stand_dir_var.trace_add("write", self._on_stand_option_change)
        except Exception:
            pass
        self._sync_stand_dir_state()

        # --- 盲打模式攻击时长 ---
        durf = tk.LabelFrame(self.tab4, text="  盲打模式攻击时长  ", bg=Theme.BG,
                             fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                             bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        durf.pack(fill="x", padx=4, pady=1)
        dur_row = tk.Frame(durf, bg=Theme.BG); dur_row.pack(fill="x", padx=8, pady=(3, 0))
        tk.Label(dur_row, text="最短:", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_min_low_var = tk.StringVar(value=str(self.cfg.get("attack_min_low", 0.5)))
        tk.Entry(dur_row, textvariable=self.attack_min_low_var, width=4, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 10)).pack(side="left", padx=(4, 2))
        tk.Label(dur_row, text="~", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_min_high_var = tk.StringVar(value=str(self.cfg.get("attack_min_high", 2.0)))
        tk.Entry(dur_row, textvariable=self.attack_min_high_var, width=4, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 10)).pack(side="left", padx=(2, 2))
        tk.Label(dur_row, text="秒", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left", padx=(0, 12))
        tk.Label(dur_row, text="最长:", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        self.attack_max_var = tk.StringVar(value=str(self.cfg.get("attack_max_dur", 3.0)))
        tk.Entry(dur_row, textvariable=self.attack_max_var, width=4, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 10)).pack(side="left", padx=(4, 2))
        tk.Label(dur_row, text="秒", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        tk.Label(durf, text="调整它可以决定盲打多久；最短在区间内随机，仅盲打模式生效。",
                 bg=Theme.BG, fg="#FF6B6B", font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=480).pack(fill="x", padx=8, pady=(0, 4))
        movf.pack(fill="x", padx=4, pady=4)

        hpmpf = tk.LabelFrame(self.tab4, text="  血蓝监控  ", bg=Theme.BG,
                              fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                              bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        hpmpf.pack(fill="x", padx=4, pady=(4, 2))
        potion_row = tk.Frame(hpmpf, bg=Theme.BG)
        potion_row.pack(fill="x", padx=8, pady=(6, 0))
        self._auto_potion_on = False
        self._potion_key_down = None
        self._auto_potion_btn = ModernButton(
            potion_row, text="自动补药：关", command=self._toggle_auto_potion,
            bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=10, pady=4)
        self._auto_potion_btn.pack(side="left")
        tk.Label(potion_row, text="开关快捷键", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(14, 6))
        potion_hotkey = self.cfg.get("potion_hotkey", DEFAULT_POTION_HOTKEY)
        self.potion_hotkey_var = tk.StringVar(
            value=potion_hotkey if potion_hotkey in POTION_HOTKEYS else DEFAULT_POTION_HOTKEY)
        KeyBindingButton(potion_row, self.potion_hotkey_var, width=14, shortcut=True,
                         on_change=self._save_key_settings).pack(side="left")
        tk.Label(potion_row, text="右键输入。按 Delete 可关闭。", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei UI", 8)).pack(side="left", padx=(8, 0))
        self.root.bind("<Control-KeyPress>", self._on_potion_shortcut, add="+")
        self.root.bind("<KeyRelease>", self._release_potion_shortcut, add="+")
        self.root.bind("<FocusOut>", self._release_potion_shortcut, add="+")
        bar_row = tk.Frame(hpmpf, bg=Theme.BG); bar_row.pack(fill="x", padx=8, pady=(6, 4))
        tk.Label(bar_row, text="HP", bg=Theme.BG, fg=Theme.WARN,
                 font=("Consolas", 10, "bold")).pack(side="left")
        self.hp_canvas = tk.Canvas(bar_row, width=140, height=14, bg="#0a0a1a",
                                   highlightthickness=1, highlightbackground="#333")
        self.hp_canvas.pack(side="left", padx=(6, 4))
        self.hp_pct = tk.Label(bar_row, text="--%", bg=Theme.BG, fg=Theme.TEXT, font=("Consolas", 9))
        self.hp_pct.pack(side="left", padx=(0, 16))
        tk.Label(bar_row, text="MP", bg=Theme.BG, fg="#2979FF",
                 font=("Consolas", 10, "bold")).pack(side="left")
        self.mp_canvas = tk.Canvas(bar_row, width=140, height=14, bg="#0a0a1a",
                                   highlightthickness=1, highlightbackground="#333")
        self.mp_canvas.pack(side="left", padx=(6, 4))
        self.mp_pct = tk.Label(bar_row, text="--%", bg=Theme.BG, fg=Theme.TEXT, font=("Consolas", 9))
        self.mp_pct.pack(side="left")
        set_row = tk.Frame(hpmpf, bg=Theme.BG); set_row.pack(fill="x", padx=8, pady=(2, 6))
        _pct_vals = ["10","20","30","40","50","60","70","80","90"]
        _ddw = 7
        left_col = tk.Frame(set_row, bg=Theme.BG); left_col.pack(side="left", fill="x", expand=True)
        left_col.grid_columnconfigure(0, minsize=58)
        tk.Label(left_col, text="血量低于", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=0, column=0, sticky="e", pady=1)
        self.hp_thresh_var = tk.StringVar(value=str(self.cfg.get("hp_threshold", 30)))
        CyberDropdown(left_col, variable=self.hp_thresh_var, values=_pct_vals, width=_ddw).grid(row=0, column=1, padx=(4, 2), pady=1, sticky="w")
        tk.Label(left_col, text="%", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=0, column=2, sticky="w", pady=1)
        tk.Label(left_col, text="血药键", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=1, column=0, sticky="e", pady=1)
        self.hp_key_var = tk.StringVar(value=self.cfg.get("hp_key", "shift"))
        KeyBindingButton(left_col, self.hp_key_var, width=_ddw, on_change=self._save_key_settings).grid(row=1, column=1, padx=(4, 0), pady=1, sticky="w")
        right_col = tk.Frame(set_row, bg=Theme.BG); right_col.pack(side="left", fill="x", expand=True)
        right_col.grid_columnconfigure(0, minsize=58)
        tk.Label(right_col, text="蓝量低于", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=0, column=0, sticky="e", pady=1)
        self.mp_thresh_var = tk.StringVar(value=str(self.cfg.get("mp_threshold", 20)))
        CyberDropdown(right_col, variable=self.mp_thresh_var, values=_pct_vals, width=_ddw).grid(row=0, column=1, padx=(4, 2), pady=1, sticky="w")
        tk.Label(right_col, text="%", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=0, column=2, sticky="w", pady=1)
        tk.Label(right_col, text="蓝药键", bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 9)).grid(row=1, column=0, sticky="e", pady=1)
        self.mp_key_var = tk.StringVar(value=self.cfg.get("mp_key", "ctrl"))
        KeyBindingButton(right_col, self.mp_key_var, width=_ddw, on_change=self._save_key_settings).grid(row=1, column=1, padx=(4, 0), pady=1, sticky="w")

        logf = tk.LabelFrame(self.tab3, text="  运行日志  ", bg=Theme.BG,
                             fg=Theme.TEXT, font=("Microsoft YaHei UI", 10, "bold"),
                             bd=0, highlightbackground=Theme.BORDER, highlightthickness=1)
        logf.pack(fill="x", padx=4, pady=(2, 4))
        laf.pack(fill="x", padx=4, pady=4)
        log_toolbar = tk.Frame(logf, bg=Theme.BG)
        log_toolbar.pack(fill="x", padx=6, pady=(3, 2))
        for text, distance in (("较早", -1), ("较新", 1), ("最新", 0)):
            ModernButton(log_toolbar, text=text, command=lambda direction=distance: self._show_log_page(direction),
                         bg_color=Theme.SURFACE, fg_color=Theme.TEXT,
                         font=("Microsoft YaHei UI", 9), padx=9, pady=3).pack(side="left", padx=(0, 4))
        self._log_following = True
        self.txt_log = tk.Text(logf, bg="#0a0a1a", fg=Theme.TEXT,
                               insertbackground=Theme.ACCENT,
                               font=("Consolas", 9), state="disabled", height=9)
        self.txt_log.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        self.txt_log.bind("<MouseWheel>", self._scroll_log_wheel)
        self.txt_log.bind("<Prior>", lambda _event: self._show_log_page(-1))
        self.txt_log.bind("<Next>", lambda _event: self._show_log_page(1))

        self._build_coordinates_page()
        capture, keyboard, status = self._build_dm_tab()
        self._pages = (self._coordinate_page, self.tab4, self.tab1, self.tab_dm, self.tab3)
        self._section_bars = {
            self.tab4: self._build_tab_sections(self.tab4, (
                ("识别", vf), ("打怪模式", mf), ("攻击设置", rcf),
                ("站桩", stf), ("盲打", durf), ("血蓝监控", hpmpf), ("快速移动", movf))),
            self.tab1: self._build_tab_sections(self.tab1, (("键位设置", kf), ("增益技能", bufff))),
            self.tab_dm: self._build_tab_sections(self.tab_dm, (
                ("采集卡", capture), ("键鼠", keyboard), ("状态", status))),
            self.tab3: self._build_tab_sections(self.tab3, (
                ("运行日志", logf), ("测谎相关", laf)), expand=logf),
        }

        # 测谎提醒的状态刷新（只在主线程跑）
        try:
            self.root.after(800, self._lie_status_tick)
        except Exception:
            pass
        # 子线程日志队列的消费（只在主线程跑）
        try:
            self._log_queue = []
            self.root.after(300, self._drain_log_queue)
        except Exception:
            pass

        ctrl = tk.Frame(self.root, bg=Theme.PANEL, highlightbackground=Theme.BORDER, highlightthickness=1)
        ctrl.pack(side="bottom", fill="x", padx=0, pady=(4, 0), ipady=4)
        self._main_split.pack(fill="both", expand=True, padx=10, pady=(7, 0))

        r1 = tk.Frame(ctrl, bg=Theme.PANEL)
        r1.pack(fill="x", padx=12, pady=(4, 2))
        r1.columnconfigure(2, weight=1)
        self.btn_start = ModernButton(r1, text="开始", command=self._start,
                                      bg_color=Theme.ACCENT, fg_color=Theme.INSET, parent_bg=Theme.PANEL,
                                      font=("Microsoft YaHei", 10, "bold"),
                                      padx=18, pady=6)
        self.btn_start.grid(row=0, column=0)
        self.btn_stop = ModernButton(r1, text="停止", command=self._stop,
                                     bg_color=Theme.SURFACE, fg_color=Theme.WARN, parent_bg=Theme.PANEL,
                                     font=("Microsoft YaHei", 10, "bold"),
                                     padx=14, pady=6)
        self.btn_stop.grid(row=0, column=1, padx=(6, 0))
        self.btn_stop.configure(state="disabled")

        # ★ 数据来源指示：一眼看出「输入」和「画面」现在实际走的是哪条路。
        #   之前完全看不出来——界面选什么、实际连没连上、画面是推流还是本机抓窗口，
        #   全都没有反馈（用户反馈"连了以后没什么不同，怎么确认"）。
        #   按用户要求放到「停止」按钮右边那块空位，并且**上下两行**显示
        #   （用换行实现，位置够，还省下一整行高度）。
        self.lbl_src = tk.Label(r1, text="输入: --\n画面: --", bg=Theme.PANEL,
                                fg=Theme.TEXT2, font=("Microsoft YaHei UI", 8),
                                anchor="w", justify="left", wraplength=218)
        self.lbl_src.grid(row=0, column=2, sticky="ew", padx=(12, 4))
        try:
            self._update_src_label()
        except Exception:
            pass

        r2 = tk.Frame(ctrl, bg=Theme.PANEL)
        r2.pack(fill="x", padx=12, pady=(0, 2))
        self.lbl_pos = tk.Label(r2, text="坐标: --", bg=Theme.PANEL, fg=Theme.TEXT2, font=("Consolas", 9))
        self.lbl_pos.pack(side="left", padx=(0, 10))
        self.lbl_conf = tk.Label(r2, text="可信度: --", bg=Theme.PANEL, fg=Theme.TEXT2, font=("Consolas", 9))
        self.lbl_conf.pack(side="left", padx=(0, 10))
        self.lbl_lock = tk.Label(r2, text="小地图: --", bg=Theme.PANEL, fg=Theme.TEXT2, font=("Consolas", 9))
        self.lbl_lock.pack(side="left", padx=(0, 10))
        # 运行时长：点开始后从零计时，停止后冻结并永久保留显示
        self._run_accum = 0.0       # 本次运行已累计秒数
        self._run_seg_start = None  # 当前连续运行段起点（monotonic）
        self.lbl_runtime = tk.Label(r1, text="运行时长: 00:00:00", bg=Theme.PANEL,
                                    fg=Theme.ACCENT, font=("Consolas", 9, "bold"))
        self.lbl_runtime.grid(row=0, column=3, sticky="e")

        self._show_tab(self.COORD_TAB)
        if os.path.exists(TPL_PATH):
            ok, m = self.dot.load(TPL_PATH); self.log(f"{'✅' if ok else '❌'} {m}")

        # 启动时把界面上的视觉/打怪开关同步给 bot（否则 bot 用的是类里的默认值，
        # 会出现"界面显示智能打怪=开，实际脚本没在智能打怪"这种对不上的情况）
        try:
            self.bot.set_vision_options(
                enabled=(self.vision_enabled_var.get() == "开"),
                smart=(self.smart_monster_var.get() == "开"),
                blind=(self.blind_attack_var.get() == "开"),
                job=self.job_type_var.get(),
                attack_range=self._resolve_attack_range(),
                attack_range_y=self._resolve_attack_box_y()[0],
                attack_range_y_custom=self._resolve_attack_box_y()[1],
                giveup=self._resolve_giveup(),
                fake_on=(self.fake_detect_var.get() == "开"))
        except Exception as e:
            print(f"[WARN] 启动同步视觉开关失败: {e}")

        # ★★★ 2026-10-11（用户实测：双机模式配对成功后点「开始」，画面出来了、
        #   角色却一步不动、被控端日志「强制释放 0 个按键」——真正根因）：
        #   主心跳 tick 以前**只在「连接游戏窗口」那条路里启动**（见 _connect_heavy）。
        #   双机模式（局域网推流/采集卡）脚本机上根本没有游戏窗口，用户也不会去点
        #   「查找窗口」—— 于是 _tick 永远不跑：
        #     · bot.update() 不被调用 -> 状态机停在 start_delay、一个按键都不发；
        #     · 左上角连接状态、输入状态、运行时长也都不刷新；
        #     · 但 bot.start() 已经把检测线程起起来了（坐标照常显示），
        #       预览窗也自动弹出来 —— 看起来像在运行，实际一步没动。
        #   用户手动切一次「本机窗口」时 _find() 连上了窗口，_connect_heavy 才把
        #   心跳启动，所以他"切回本机窗口、再切推流，点开始就会动"。
        #   现在把心跳独立出来：程序一建好就跑，不管有没有游戏窗口。
        try:
            self.root.after(200, self._ensure_tick_loop)
            self.root.after(350, self._connect_capture_card)
        except Exception:
            pass
        if self._cw_map_catalog:
            self.root.after(350, self._main_map_title_tick)

    # ★ 同类日志冷却：同一类日志最多 LOG_COOLDOWN_SEC 秒打印一条。
    #   只决定"打不打印"，**完全不碰游戏逻辑** —— 加血/加蓝频率、打怪节奏一律不变。
    LOG_COOLDOWN_SEC = 3.0
    # ★★ 2026-10-11：含「异常/失败/错误」的关键日志以前**完全不限流**，
    #   于是"每帧一条抓屏失败"能把日志刷爆（用户实测挂机几小时后 BitBlt 刷屏）。
    #   现在关键日志也有 1 秒硬下限（第一次一定看得见，之后同类最多每秒一条）。
    KEY_LOG_CD = 1.0

    @staticmethod
    def _log_type_key(msg):
        """把一条日志归成"同一类"：数字全部换成 #，文字保留。

        这样「血量减少: 52% → 48%」和「血量减少: 48% → 47%」归为同一类，
        「血量减少」和「蓝量 19% < 20%」是两类，各自独立计时、互不影响。
        """
        out = []
        prev_digit = False
        for ch in str(msg):
            d = ch.isdigit()
            if d:
                if not prev_digit:
                    out.append("#")
            else:
                out.append(ch)
            prev_digit = d
        return "".join(out)

    def _log_allowed(self, msg):
        """这条日志现在能不能打？返回 (能不能打, 期间被省略的同类条数)。

        ★★ 2026-10-11（用户实测：挂机几小时后 "BitBlt 抓屏失败" 一秒几十条刷屏）：
          以前"含异常/失败/错误"的日志**完全不参与冷却**（本意是别把真错误吞掉）——
          结果：只要有一条按帧打印的错误日志，日志就被刷爆，还藏住了真正的状态。
          现在改成：关键信息**第一次一定看得见**，但同一条最多每 KEY_LOG_CD 秒一条，
          多出来的照样累计成"同类已省略 N 条"。致命错误不会被吞，刷屏被止住。
        """
        try:
            s = str(msg)
            if s.startswith("[打怪诊断] "):
                return True, 0
            # 报错/警告/死亡这类关键信息优先显示（用 1 秒硬下限，而不是完全不限流）
            _cd = self.LOG_COOLDOWN_SEC
            for k in ("❌", "⚠️", "☠️", "异常", "失败", "错误"):
                if k in s:
                    _cd = min(_cd, float(getattr(self, "KEY_LOG_CD", 1.0)))
                    break
            key = self._log_type_key(s)
            now = time.monotonic()
            d = getattr(self, "_log_cd", None)
            if d is None:
                self._log_cd = d = {}
            rec = d.get(key)
            if rec is None:
                if len(d) > 500:              # 防止字典无限膨胀
                    for k in [k for k, v in d.items() if now - v[0] > 120.0]:
                        d.pop(k, None)
                d[key] = [now, 0]
                return True, 0
            if now - rec[0] < _cd:
                rec[1] += 1                   # 冷却中：只记账，不打印
                return False, 0
            n = rec[1]
            rec[0] = now
            rec[1] = 0
            return True, n
        except Exception:
            return True, 0

    def _drain_log_queue(self):
        """主线程定时把子线程攒下的日志写进界面（Tk 只能在主线程操作）。

        ★ 这个方法以前**根本没定义** —— 只写了 root.after(300, self._drain_log_queue)，
          AttributeError 被外面的 except 吞掉，定时器从来没排上，子线程的日志只能靠
          主线程 log() 顺手带出去（每次最多 40 条），表现出来就像"有些日志不输出"。
          现在补上，并且**先重排下一次再干活**，保证单次异常不会把定时器彻底打断。
        """
        try:
            try:
                self.root.after(300, self._drain_log_queue)
            except Exception:
                pass
            q = getattr(self, "_log_queue", None)
            if not q:
                return
            batch = q[:60]
            del q[:60]
            for m in batch:
                try:
                    self._log_ui(m)
                except Exception:
                    pass
        except Exception:
            pass

    def _show_log_page(self, direction):
        if direction:
            self.txt_log.yview_scroll(direction, "pages")
            self._log_following = self.txt_log.yview()[1] >= 1.0
        else:
            self._log_following = True
            self.txt_log.see("end")
        return "break"

    def _scroll_log_wheel(self, event):
        if event.delta:
            step = max(1, abs(event.delta) // 40)
            self.txt_log.yview_scroll(-step if event.delta > 0 else step, "units")
            self._log_following = self.txt_log.yview()[1] >= 1.0
        return "break"

    @staticmethod
    def _format_log_entry(entry):
        timestamp_ms, msg = entry
        seconds, millis = divmod(timestamp_ms, 1_000)
        clock = time.strftime("%H:%M:%S", time.localtime(seconds))
        return f"[{clock}.{millis:03d}] {msg}"

    def _log_ui(self, entry):
        """真正写界面 —— 只能由主线程调用（Tk 非线程安全）"""
        line = self._format_log_entry(entry) + "\n"
        self.txt_log.config(state="normal")
        self.txt_log.insert("end", line)
        # m2修复：逐行删除而非获取全文，避免O(n)截断
        MAX_LOG = 90
        total_lines = int(self.txt_log.index('end-1c').split('.')[0])
        if total_lines > MAX_LOG:
            self.txt_log.delete("1.0", f"{total_lines - MAX_LOG + 1}.0")
        if self._log_following:
            self.txt_log.see("end")
        self.txt_log.config(state="disabled")


    def log(self, msg):
        """日志入口（线程安全 + 同类 3 秒冷却）。

        修复(评审MAJOR-3)：Tk 不是线程安全的 —— 视觉worker/检测线程经 log 回调
        直接 insert 文本框，是"随机崩溃/卡死"的经典来源（Tcl 解释器竞态）。
        现在：主线程直接写界面；子线程只入队，由主线程 _drain_log_queue 消费。

        ★ 同类冷却只决定"打不打印"，不改任何游戏逻辑（加血/加蓝/打怪完全不受影响）。
        """
        if msg.startswith(("[打怪诊断] 定位投影取证 ", "[打怪诊断] 群攻取证 ")):
            # Detailed captures are already rate-limited. Keep them off the Tk log view.
            logger.info(msg)
            return
        timestamp_ms = time.time_ns() // 1_000_000
        allowed, skipped = self._log_allowed(msg)
        if allowed and skipped:
            msg = "%s（同类已省略 %d 条）" % (msg, skipped)
        entry = timestamp_ms, msg
        if threading.current_thread() is not threading.main_thread():
            if allowed:
                try:
                    q = getattr(self, "_log_queue", None)
                    if q is None:
                        self._log_queue = q = []
                    q.append(entry)
                    if len(q) > 500:
                        del q[:200]
                except Exception:
                    pass
        else:
            if allowed:
                try:
                    self._log_ui(entry)
                except Exception:
                    pass
            # 无论本条是否被冷却，都把子线程攒下的日志带出去（保证不丢）
            try:
                q = getattr(self, "_log_queue", None)
                if q:
                    batch = q[:40]
                    del q[:40]
                    for m in batch:
                        self._log_ui(m)
            except Exception:
                pass
        if not allowed:
            return
        try:
            print(self._format_log_entry(entry))
        except Exception:
            pass
        try:
            logger.info(msg)
        except Exception:
            pass

    TAB_LABELS = AnimatedTabBar.TAB_LABELS
    COORD_TAB = TAB_LABELS.index("坐标")
    LOG_TAB = TAB_LABELS.index("日志")

    def _build_tab_sections(self, page, sections, *, expand=None):
        def select(index):
            for _, card in sections:
                card.pack_forget()
            selected = sections[index][1]
            selected.pack(fill="both" if selected is expand else "x",
                          expand=selected is expand, padx=4, pady=(2, 4))

        bar = AnimatedTabBar(page, on_tab_change=select,
                             labels=[label for label, _ in sections], compact=True)
        bar.pack(fill="x", padx=4)
        select(0)
        return bar

    def _show_tab(self, idx):
        self._cur_tab = idx
        for i, page in enumerate(self._pages):
            if i == idx:
                page.place(x=0, y=0, relwidth=1.0, relheight=1.0)
            else:
                page.place_forget()

    # ==================== 「连接」页（双机）====================
    def _dm_frame_source_key(self):
        return "capture_card"

    def _build_dm_tab(self):
        """搭「连接」页：① 画面 ② 输入 ③ 状态。所有行的显隐由 _refresh_dm_page 统一管。"""
        self.tab_dm = tk.Frame(self.content, bg=Theme.BG)
        # ---------------- ① 画面 ----------------
        sf1 = tk.LabelFrame(self.tab_dm, text="  HDMI 采集卡  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        sf1.pack(fill="x", padx=4, pady=(4, 4))
        # --- 采集卡行 ---
        self._cap_row = tk.Frame(sf1, bg=Theme.BG)
        self._cap_row.pack(fill="x")
        _crow = tk.Frame(self._cap_row, bg=Theme.BG); _crow.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(_crow, text="采集卡序号:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        if getattr(self, "capture_index_var", None) is None:
            self.capture_index_var = tk.StringVar(value=str(self.cfg.get("capture_index", 0)))
        tk.Entry(_crow, textvariable=self.capture_index_var, width=3, bg="#151525",
                 fg=Theme.TEXT, insertbackground=Theme.TEXT, relief="flat",
                 font=("Consolas", 10)).pack(side="left", padx=(4, 8))
        ModernButton(_crow, text="连接采集卡", command=self._connect_capture_card).pack(side="left", padx=(0, 6))
        ModernButton(_crow, text="检测采集卡", command=self._detect_capture_card).pack(side="left")
        # ★ 2026-10-26：不用再自己猜序号 —— 列出所有「后端+序号」，点一下就用
        ModernButton(_crow, text="选择采集卡设备", command=self._pick_capture_device_ui,
                     bg_color=Theme.SURFACE, fg_color=Theme.GOOD).pack(side="left", padx=(6, 0))
        _crow2 = tk.Frame(self._cap_row, bg=Theme.BG); _crow2.pack(fill="x", padx=8, pady=(0, 4))
        ModernButton(_crow2, text="框选游戏画面",
                     command=lambda: self._pick_capture_crop("capture_crop", "采集卡"),
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT).pack(side="left", padx=(0, 8))
        ModernButton(_crow2, text="清除框选",
                     command=lambda: self._clear_capture_crop(None, "capture_crop", "采集卡"),
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT2).pack(side="left", padx=(0, 8))
        self.capture_visual_crop_var = tk.BooleanVar(value=bool(self.cfg.get("capture_visual_crop")))
        tk.Checkbutton(_crow2, text="自动框选游戏画面", variable=self.capture_visual_crop_var,
                       command=self._toggle_capture_visual_crop, bg=Theme.BG, fg=Theme.TEXT,
                       activebackground=Theme.BG, activeforeground=Theme.TEXT,
                       selectcolor=Theme.SURFACE, font=("Microsoft YaHei", 9)).pack(side="left")
        # --- 显示游戏画面 ---
        self._sf1_vrow = tk.Frame(sf1, bg=Theme.BG)
        self._sf1_vrow.pack(fill="x", padx=8, pady=(2, 2))
        self._gv_click_on = bool(self.cfg.get("game_view_click", False))
        self.btn_gv_click = ModernButton(
            self._sf1_vrow, text="点击转发：开" if self._gv_click_on else "点击转发：关",
            command=self._toggle_gv_click, bg_color=Theme.SURFACE,
            fg_color=Theme.ACCENT if self._gv_click_on else Theme.TEXT2,
            font=("Microsoft YaHei", 9), padx=12, pady=5)
        self.btn_gv_click.pack(side="left")
        tk.Label(sf1, text="开启后，点击采集画面会在游戏机的同一位置点击。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=430).pack(fill="x", padx=8)
        self.dm_src_status = tk.Label(sf1, text="画面：--", bg=Theme.BG, fg=Theme.TEXT2,
                                      font=("Microsoft YaHei", 9), anchor="w",
                                      justify="left", wraplength=430)
        self.dm_src_status.pack(fill="x", padx=8, pady=(2, 6))

        # ---------------- ② 输入 ----------------
        sf2 = tk.LabelFrame(self.tab_dm, text="  输入  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        sf2.pack(fill="x", padx=4, pady=(0, 4))
        _irow = tk.Frame(sf2, bg=Theme.BG); _irow.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(_irow, text="输入方式:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        try:
            from input_driver.input_manager import BACKEND_LABELS as _BL
            _ilabels = [_BL[k] for k in ("driver", "hardware", "esp32", "hidbox", "vnc") if k in _BL]
        except Exception:
            _ilabels = ["本机 · 驱动输入", "键鼠盒子", "ESP32-S3 键鼠板",
                       "HID 盒子（需自备）", "VNC（远程桌面）"]
        if getattr(self, "input_backend_var", None) is None:
            self.input_backend_var = tk.StringVar(value=_ilabels[0])
        CyberDropdown(_irow, variable=self.input_backend_var, values=_ilabels, width=24,
                      command=self._on_input_backend_pick).pack(side="left", padx=(6, 0))
        _dm_irow2 = tk.Frame(sf2, bg=Theme.BG); _dm_irow2.pack(fill="x", padx=8, pady=(0, 2))
        self._dm_input_status = tk.Label(_dm_irow2, text="当前: --", bg=Theme.BG, fg=Theme.TEXT2,
                                         font=("Microsoft YaHei", 9, "bold"), anchor="w",
                                         justify="left", wraplength=430)
        self._dm_input_status.pack(fill="x")
        self._dm_input_warn = tk.Label(_dm_irow2, text="", bg=Theme.BG, fg=Theme.WARN,
                                       font=("Microsoft YaHei", 9, "bold"), anchor="w",
                                       justify="left", wraplength=430)
        self._dm_input_warn.pack(fill="x")
        if getattr(self, "vnc_host_var", None) is None:
            self.vnc_host_var = tk.StringVar(value=str(self.cfg.get("vnc_host", "") or ""))
        if getattr(self, "vnc_port_var", None) is None:
            self.vnc_port_var = tk.StringVar(value=str(self.cfg.get("vnc_port", 5900) or 5900))
        if getattr(self, "vnc_password_var", None) is None:
            self.vnc_password_var = tk.StringVar(value=str(self.cfg.get("vnc_password", "") or ""))
        self._vnc_row = tk.Frame(sf2, bg=Theme.BG)
        _vr0 = tk.Frame(self._vnc_row, bg=Theme.BG); _vr0.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(_vr0, text="VNC IP:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_vr0, textvariable=self.vnc_host_var, width=15, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 8))
        tk.Label(_vr0, text="端口:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_vr0, textvariable=self.vnc_port_var, width=6, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 8))
        tk.Label(_vr0, text="密码:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_vr0, textvariable=self.vnc_password_var, width=10, show="*", bg="#151525",
                 fg=Theme.TEXT, insertbackground=Theme.TEXT, relief="flat",
                 font=("Consolas", 10), highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 8))
        ModernButton(_vr0, text="连接键鼠", command=self._apply_vnc_input).pack(side="left")
        self.net_host_var = tk.StringVar(value=str(self.cfg.get("net_host", "") or ""))
        self.net_port_var = tk.StringVar(value=str(self.cfg.get("net_port", 47653) or 47653))
        # 盒子区
        self._box_row = tk.Frame(sf2, bg=Theme.BG)
        _brow = tk.Frame(self._box_row, bg=Theme.BG); _brow.pack(fill="x", padx=8, pady=(2, 2))
        self._box_role_row = _brow
        tk.Label(_brow, text="盒子类型:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        _br0 = str(self.cfg.get("box_role", "local") or "local").strip().lower()
        self.box_role_var = tk.StringVar(
            value="双头（游戏机零安装）" if _br0 == "remote" else "单头（游戏机跑中继）")
        CyberDropdown(_brow, variable=self.box_role_var,
                      values=["单头（游戏机跑中继）", "双头（游戏机零安装）"],
                      width=20, command=self._on_box_role_pick).pack(side="left", padx=(6, 6))
        _brow2 = tk.Frame(self._box_row, bg=Theme.BG); _brow2.pack(fill="x", padx=8, pady=(0, 2))
        self._box_res_row = _brow2
        tk.Label(_brow2, text="游戏机分辨率:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.box_res_var = tk.StringVar(value=str(self.cfg.get("box_target_res", "1366x768") or "1366x768"))
        tk.Entry(_brow2, textvariable=self.box_res_var, width=10, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(6, 6))
        tk.Label(_brow2, text="双头必填，单头不用管", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 8)).pack(side="left")
        _brow3 = tk.Frame(self._box_row, bg=Theme.BG); _brow3.pack(fill="x", padx=8, pady=(0, 2))
        self._box_vidpid_row = _brow3
        tk.Label(_brow3, text="盒子 VID/PID:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.box_vidpid_var = tk.StringVar(value=str(self.cfg.get("box_vidpid", "046D:C228") or "046D:C228"))
        tk.Entry(_brow3, textvariable=self.box_vidpid_var, width=11, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(6, 6))
        tk.Label(_brow3, text="填错了也能自动找", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 8)).pack(side="left", padx=(0, 6))
        ModernButton(_brow3, text="盒子自检", command=self._box_selftest,
                     bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
                     font=("Microsoft YaHei", 9), padx=10, pady=4).pack(side="left")
        self._box_hint_row = tk.Frame(self._box_row, bg=Theme.BG)
        self._box_hint_row.pack(fill="x", padx=8, pady=(0, 4))
        self.box_hint = tk.Label(self._box_hint_row, text="", bg=Theme.BG, fg=Theme.TEXT2,
                                 font=("Microsoft YaHei", 8), anchor="w", justify="left",
                                 wraplength=430)
        self.box_hint.pack(fill="x")
        # HID 盒子（网络版）：选它时才显示，和功能页共用同一组变量
        self._esp32_row = tk.Frame(sf2, bg=Theme.BG)
        esp32_fields = tk.Frame(self._esp32_row, bg=Theme.BG)
        esp32_fields.pack(fill="x", padx=8, pady=(2, 2))
        self.esp32_port_var = tk.StringVar(value=str(self.cfg.get("esp32_port") or ""))
        self.esp32_res_var = tk.StringVar(value=self._esp32_saved_resolution())
        for label, value, width in (("串口", self.esp32_port_var, 8),
                                    ("目标分辨率", self.esp32_res_var, 11)):
            tk.Label(esp32_fields, text=label, bg=Theme.BG, fg=Theme.TEXT,
                     font=("Microsoft YaHei", 10)).pack(side="left")
            entry = tk.Entry(esp32_fields, textvariable=value, width=width, bg="#151525",
                             fg=Theme.TEXT, insertbackground=Theme.TEXT, relief="flat",
                             font=("Consolas", 10), highlightthickness=1,
                             highlightbackground="#33415c", highlightcolor=Theme.ACCENT)
            entry.pack(side="left", padx=(4, 8))
            entry.bind("<Return>", lambda _event: self._test_esp32_connection())
        self.btn_esp32_test = ModernButton(
            esp32_fields, text="保存并测试", command=self._test_esp32_connection,
            bg_color=Theme.SURFACE, fg_color=Theme.ACCENT,
            font=("Microsoft YaHei", 9), padx=10, pady=4)
        self.btn_esp32_test.pack(side="left")
        self.esp32_error_label = tk.Label(
            self._esp32_row, text="", bg=Theme.BG, fg=Theme.WARN,
            font=("Microsoft YaHei", 9), anchor="w", justify="left", wraplength=430)
        tk.Label(self._esp32_row,
                 text="串口端接主控电脑，原生 USB 端接目标电脑。目标分辨率填显示器分辨率。",
                 bg=Theme.BG, fg=Theme.TEXT2, font=("Microsoft YaHei", 8), anchor="w",
                 justify="left", wraplength=430).pack(fill="x", padx=8, pady=(0, 4))

        self._dm_hid_row = tk.Frame(sf2, bg=Theme.BG)
        _hd1 = tk.Frame(self._dm_hid_row, bg=Theme.BG); _hd1.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(_hd1, text="盒子 IP:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_hd1, textvariable=self.hidbox_ip_var, width=13, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 8))
        tk.Label(_hd1, text="端口:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_hd1, textvariable=self.hidbox_port_var, width=6, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 8))
        _hd2 = tk.Frame(self._dm_hid_row, bg=Theme.BG); _hd2.pack(fill="x", padx=8, pady=(0, 4))
        tk.Label(_hd2, text="协议:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        CyberDropdown(_hd2, variable=self.hidbox_proto_var,
                      values=list(HIDBOX_PROTO_LABELS.values()) or HIDBOX_PROTO_TEXTS,
                      width=20).pack(side="left", padx=(4, 8))
        ModernButton(_hd2, text="测试连接", command=self._hidbox_test).pack(side="left", padx=(0, 6))
        tk.Label(_hd2, text="盒子插在游戏机上、走网络；填好点测试", bg=Theme.BG,
                 fg=Theme.TEXT2, font=("Microsoft YaHei", 8)).pack(side="left")

        # 单头的中继 IP 行
        self._net_row = tk.Frame(self._box_row, bg=Theme.BG)
        _nrow = tk.Frame(self._net_row, bg=Theme.BG); _nrow.pack(fill="x", padx=8, pady=(2, 2))
        tk.Label(_nrow, text="游戏机 IP:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_nrow, textvariable=self.net_host_var, width=13, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 6))
        tk.Label(_nrow, text="端口:", bg=Theme.BG, fg=Theme.TEXT,
                 font=("Microsoft YaHei", 10)).pack(side="left")
        tk.Entry(_nrow, textvariable=self.net_port_var, width=6, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.TEXT, relief="flat", font=("Consolas", 10),
                 highlightthickness=1, highlightbackground="#33415c",
                 highlightcolor=Theme.ACCENT).pack(side="left", padx=(4, 6))
        ModernButton(_nrow, text="连接", command=self._net_direct_connect).pack(side="left")
        # ---------------- ③ 状态 ----------------
        sf3 = tk.LabelFrame(self.tab_dm, text="  状态  ", bg=Theme.BG, fg=Theme.TEXT,
                            font=("Microsoft YaHei UI", 10, "bold"), bd=0,
                            highlightbackground=Theme.BORDER, highlightthickness=1)
        sf3.pack(fill="x", padx=4, pady=(0, 4))
        self.dm_summary = tk.Label(sf3, text="画面：--  ｜  输入：--", bg=Theme.BG, fg=Theme.TEXT2,
                                   font=("Microsoft YaHei", 9), anchor="w", justify="left",
                                   wraplength=430)
        self.dm_summary.pack(fill="x", padx=8, pady=(4, 6))
        self._refresh_dm_page()
        return sf1, sf2, sf3

    def _refresh_dm_page(self):
        """连接页所有行的显隐都在这一个函数里决定。"""
        try:
            src = self._dm_frame_source_key()
        except Exception:
            src = "window"
        try:
            _local = (src == "window")
        except Exception:
            _local = True
        try:
            _role = str(self.cfg.get("box_role", "local") or "local").strip().lower()
        except Exception:
            _role = "local"
        try:
            _mode = self._input_backend_value()
        except Exception:
            _mode = "driver"

        def _show(w, on, **kw):
            try:
                if on:
                    if not w.winfo_manager():
                        w.pack(**kw)
                else:
                    w.pack_forget()
            except Exception:
                pass

        _show(self._vnc_row, _mode == "vnc", fill="x")
        # 盒子行：只有「键鼠盒子」模式才显示
        _show(getattr(self, "_box_row", None), _mode in ("hardware", "auto"), fill="x")
        # HID 盒子（网络版）：选它才显示 IP/端口/协议
        _show(getattr(self, "_dm_hid_row", None), _mode == "hidbox", fill="x")
        _show(getattr(self, "_esp32_row", None), _mode == "esp32", fill="x")
        # 盒子类型行：单机时收起（盒子必须插本机，没有单/双头之分）
        try:
            if _local:
                self._box_role_row.pack_forget()
            elif not self._box_role_row.winfo_manager():
                _anchor = (self._box_res_row if self._box_res_row.winfo_manager()
                           else self._box_vidpid_row)
                self._box_role_row.pack(fill="x", padx=8, pady=(2, 2), before=_anchor)
        except Exception:
            pass
        # 输入区的中继 IP 行：双机 + 单头 + 非推流
        _single = (_mode in ("hardware", "auto") and not _local
                   and _role != "remote")
        try:
            if _single:
                if not self._net_row.winfo_manager():
                    self._net_row.pack(fill="x", after=self._box_role_row)
            else:
                self._net_row.pack_forget()
        except Exception:
            pass
        # 分辨率行只有双头用
        try:
            if _role == "remote" and not _local:
                if not self._box_res_row.winfo_manager():
                    self._box_res_row.pack(fill="x", padx=8, pady=(0, 2),
                                           before=self._box_vidpid_row)
            else:
                self._box_res_row.pack_forget()
        except Exception:
            pass
        try:
            self._refresh_box_hint()
        except Exception:
            pass
        # 「显示游戏画面」：单机模式置灰；双机可点（没连上时点了给提示）
        try:
            _btn = getattr(self, "btn_game_view", None)
            if _btn is not None:
                _btn.set_enabled(not _local)
        except Exception:
            pass
        try:
            self._refresh_dm_status()
        except Exception:
            pass

    def _refresh_dm_status(self):
        state, text = self._capture_status()
        notes = {
            "hdcp": "采集卡收到保护提示，请先确认 HDMI 能显示普通桌面。",
            "no_signal": "采集卡已连接，等待来源设备的 HDMI 输出。",
            "awaiting": "采集设备已识别，等待 HDMI 视频帧。",
        }
        self.dm_src_status.config(text=notes.get(state, text),
                                  fg=Theme.GOOD if state == "video" else Theme.TEXT2)
        manager = getattr(self.bot.kc, "_im", None)
        input_name = manager.friendly_name() if manager is not None else "--"
        self.dm_summary.config(text=f"画面  HDMI 采集卡  ｜  输入  {input_name}")

    def _refresh_box_hint(self):
        """按"单机 / 双机单头 / 双头"给一句说明。"""
        try:
            _local_play = (self._dm_frame_source_key() == "window")
        except Exception:
            _local_play = True
        try:
            remote = ("双头" in str(self.box_role_var.get()))
        except Exception:
            remote = False
        try:
            if _local_play:
                self.box_hint.config(text="单机：盒子插本机 USB 就行，不用填 IP、也不用开中继。",
                                     fg=Theme.GOOD)
            elif remote:
                self.box_hint.config(
                    text="双头：主控端插脚本机、被控端插游戏机。游戏机什么都不用装，上面的 IP 也不用填。",
                    fg=Theme.GOOD)
            else:
                self.box_hint.config(
                    text="单头：盒子插游戏机，游戏机上要跑「盒子中继」；上面填游戏机 IP，点「连接」。",
                    fg=Theme.TEXT2)
        except Exception:
            pass

    # ---------- 连接页的手柄 ----------
    def _apply_box_cfg(self):
        """把「盒子类型 / VID-PID / 分辨率」落到 InputManager（参数没变就什么都不做）。"""
        try:
            res = str(self.box_res_var.get() or "1366x768").strip()
        except Exception:
            res = "1366x768"
        try:
            vidpid = str(self.box_vidpid_var.get() or "").strip()
        except Exception:
            vidpid = ""
        try:
            _mode = self._input_backend_value()
        except Exception:
            _mode = "driver"
        if _mode not in ("hardware", "auto"):
            return
        _role = str(self.cfg.get("box_role", "local") or "local").strip().lower()
        try:
            _local_play = (self._dm_frame_source_key() == "window")
        except Exception:
            _local_play = True
        _sig = (res, vidpid, _role, _local_play)
        if _sig == getattr(self, "_box_cfg_sig", None):
            return
        self._box_cfg_sig = _sig
        try:
            self.cfg["box_target_res"] = res
            self.cfg["box_vidpid"] = vidpid
            self.cfg["box_role"] = _role
            save_config(self.cfg)
        except Exception:
            pass
        try:
            im = getattr(getattr(self.bot, "kc", None), "_im", None)
            if im is None:
                return
            if _local_play or _role == "remote":
                try:
                    im.set_box_remote(False)
                except Exception:
                    pass
                if hasattr(im, "set_hardware"):
                    im.set_hardware(remote=bool(_role == "remote" and not _local_play),
                                    target_res=res, vidpid=vidpid or None)
            else:
                host = ""
                try:
                    host = (self.net_host_var.get() or "").strip()
                except Exception:
                    host = str(self.cfg.get("net_host", "") or "").strip()
                try:
                    port = int(float(self.net_port_var.get() or 47653))
                except Exception:
                    port = 47653
                try:
                    code = (self.net_code_var.get() or "").strip()
                except Exception:
                    code = str(self.cfg.get("net_code", "") or "")
                if hasattr(im, "set_box_remote"):
                    im.set_box_remote(True, host=host or None, port=port, code=code)
        except Exception as e:
            try:
                self.log("⚠️ 应用盒子设置失败：%r" % (e,))
            except Exception:
                pass

    def _on_box_role_pick(self, _label=None):
        """单头 / 双头切换：写配置 -> 刷新提示 -> 重新应用盒子。"""
        try:
            remote = ("双头" in str(self.box_role_var.get()))
        except Exception:
            remote = False
        try:
            self.cfg["box_role"] = "remote" if remote else "local"
            save_config(self.cfg)
        except Exception:
            pass
        self._box_cfg_sig = None
        self.log("盒子类型：%s" % ("双头（主控端插脚本机、被控端插游戏机）" if remote
                                  else "单头（游戏机跑中继）"))
        self._refresh_box_hint()
        self._refresh_dm_page()
        self._apply_box_cfg()

    def _box_selftest(self):
        """「盒子自检」：后台探一次盒子，结果写日志。"""
        def _work():
            msg = ""
            try:
                from input_driver.msdk_backend import MsdkBackend, MSDK_IMPORT_OK
            except Exception:
                try:
                    from msdk_backend import MsdkBackend, MSDK_IMPORT_OK
                except Exception as e:
                    self._ui_post(lambda: self.log("❌ 盒子自检不可用：%r" % (e,)))
                    return
            try:
                try:
                    _res = str(self.box_res_var.get() or "1366x768")
                except Exception:
                    _res = "1366x768"
                try:
                    _vp = str(self.box_vidpid_var.get() or "").strip() or None
                except Exception:
                    _vp = None
                b = MsdkBackend(dll_dir=None, log=None, target_res=_res, remote=True, vidpid=_vp)
                msg = "盒子自检：%s" % (getattr(b, "status_text", lambda: "?")())
                try:
                    b.close(release=False)
                except Exception:
                    pass
            except Exception as e:
                msg = "❌ 盒子自检失败：%r" % (e,)
            self._ui_post(lambda: self.log(msg))
        try:
            import threading
            threading.Thread(target=_work, daemon=True, name="box-selftest").start()
        except Exception as e:
            self.log("⚠️ 盒子自检启动失败：%r" % (e,))

    def _net_direct_connect(self):
        """「连接」/「连接推流」：连中继（键鼠），推流时同时连画面。"""
        host = ""
        try:
            host = (self.net_host_var.get() or "").strip()
        except Exception:
            host = ""
        if not host:
            try:
                self.log("⚠️ 先填游戏机 IP（中继窗口里写着）。")
                messagebox.showwarning("还没填 IP", "请先填游戏机的 IP（中继窗口里写着）。")
            except Exception:
                pass
            return
        try:
            port = int(float(self.net_port_var.get() or 47653))
        except Exception:
            port = 47653
        try:
            code = (self.net_code_var.get() or "").strip()
        except Exception:
            code = str(self.cfg.get("net_code", "") or "")
        try:
            self.cfg["net_host"] = host
            self.cfg["net_port"] = port
            self.cfg["net_code"] = code
            save_config(self.cfg)
        except Exception:
            pass
        net = None
        try:
            im = getattr(getattr(self.bot, "kc", None), "_im", None)
            if im is not None:
                net = im.set_net(host=host, port=port, code=code, log=self.log, keep_mode=True)
                try:
                    im.set_box_remote(True, host=host, port=port, code=code)
                except Exception:
                    pass
        except Exception as e:
            self.log("⚠️ 连接中继失败：%r" % (e,))
        self._box_cfg_sig = None
        # 双头盒子 -> 中继只推画面（INPUT 0）；单头 -> 转发键鼠（INPUT 1）
        try:
            _role = str(self.cfg.get("box_role", "local")).strip().lower()
            _want = "0" if _role == "remote" else "1"
            if net is not None:
                net._put("INPUT " + _want)
                self.log("📨 已通知中继：键鼠转发 %s"
                         % ("关闭（双头盒子，指令直达）" if _want == "0" else "打开（单头盒子）"))
        except Exception:
            pass
        self._refresh_dm_status()

    # ---------- 显示游戏画面 ----------
    def _toggle_gv_click(self):
        self._gv_click_on = not bool(getattr(self, "_gv_click_on", False))
        if self._game_view is not None:
            self._game_view.click_enabled = self._gv_click_on
        try:
            self.cfg["game_view_click"] = bool(self._gv_click_on)
            save_config(self.cfg)
        except Exception:
            pass
        try:
            self.btn_gv_click.set_text("点击转发：开" if self._gv_click_on else "点击转发：关")
            self.btn_gv_click.base = Theme.SURFACE
            self.btn_gv_click.fg = Theme.ACCENT if self._gv_click_on else Theme.TEXT2
        except Exception:
            pass
        self.log("🖱️ 点击转发：%s" % ("开" if self._gv_click_on else "关"))

    def _game_view_frame(self):
        source = self._frame_source
        state, _ = self._capture_status(source)
        if state == "crop_searching":
            return getattr(getattr(source, "inner", source), "_last_raw", None)
        if not self._capture_has_frame(source):
            return None
        if state in ("hdcp", "no_signal", "blank"):
            raw = getattr(getattr(source, "inner", source), "_last_raw", None)
            return raw if raw is not None else source.grab()
        return source.grab() if state == "video" else None

    def _game_view_detection_frame(self):
        panel = self.vision_panel
        if (panel is not None
                and getattr(panel, "merge_to_game_view", False)
                and self.cfg.get("game_view_annotate", True)
                and not getattr(self, "_lie_pass_on", False)
                and self._capture_status()[0] == "video"):
            return panel.latest_detection_frame()
        return None

    def _game_view_player_status(self):
        panel = self.vision_panel
        state = panel.latest().get("player") if panel is not None else None
        if state is None:
            return ""
        status = state.nameplate_status
        if state.yellow_status == "黄点联动":
            return f"{status}  ·  黄点联动" if status else "黄点联动"
        return status

    def _game_view_nameplate_crop(self):
        panel = self.vision_panel
        return panel.latest_nameplate_crop() if panel is not None else None

    def _toggle_game_view(self):
        if self._game_view is not None:
            self._game_view.destroy()
            self._game_view = None
            self._main_split.forget(self._preview_host)
            if self.vision_panel is not None:
                self.vision_panel.merge_to_game_view = False
                if getattr(self, "_gv_preview_was_visible", False):
                    self.vision_panel.show()
            self._gv_preview_was_visible = False
            self.btn_game_view.set_text("显示画面")
            return
        try:
            from vision_module.game_view import GameViewWindow
            fps = self._fps_profile()[3]
            if self.cfg.get("game_view_fps_explicit", False):
                fps = self.cfg.get("game_view_fps", fps)
            fps = max(10.0, min(60.0, float(fps or 60)))
            view = GameViewWindow(
                self._preview_host, self._game_view_frame, fps=fps, embedded=True,
                on_click=self._gv_on_click, log=self.log, click_enabled=self._gv_click_on,
                get_detection_frame=self._game_view_detection_frame, get_player_status=self._game_view_player_status,
                get_nameplate_crop=self._game_view_nameplate_crop)
        except Exception as error:
            self.log(f"打开采集画面失败：{error}")
            return
        self._game_view = view
        self._main_split.add(self._preview_host, before=self._work_area, stretch="always")
        self._layout_preview(reset=True)
        if self.vision_panel is not None:
            self.vision_panel.merge_to_game_view = True
            self._gv_preview_was_visible = self.vision_panel.visible
            if self._gv_preview_was_visible:
                self.vision_panel.hide()
        self.btn_game_view.set_text("隐藏画面")

    def _layout_preview(self, _event=None, *, reset=False):
        if self._game_view is None:
            return
        split = self._main_split
        width, height = split.winfo_width(), split.winfo_height()
        if width <= 1 or height <= 1:
            return
        orientation = tk.HORIZONTAL if width >= 1060 else tk.VERTICAL
        same_orientation = self._preview_orientation == orientation
        if same_orientation and not reset:
            return
        self._preview_orientation = orientation
        split.configure(orient=orientation)
        if orientation == tk.HORIZONTAL:
            split.paneconfigure(self._work_area, minsize=660)
            split.paneconfigure(self._preview_host, minsize=300)
        else:
            split.paneconfigure(self._work_area, minsize=self.SETTINGS_HEIGHT)
            split.paneconfigure(self._preview_host, minsize=68)
        split.after_idle(lambda: self._position_preview(orientation))

    def _position_preview(self, orientation):
        if self._game_view is None or self._preview_orientation != orientation:
            return
        split = self._main_split
        if orientation == tk.HORIZONTAL:
            width = split.winfo_width()
            split.sash_place(0, min(round(width * 0.48), width - 668), 0)
        else:
            height = split.winfo_height()
            target = min(round(height * 0.42), height - self.SETTINGS_HEIGHT - 8)
            split.sash_place(0, 0, max(68, target))

    def _gv_on_click(self, x, y):
        """转发窗口点击到选定的键鼠输入。"""
        if not self._source_ready(self._frame_source)[0]:
            return
        try:
            self._im_click(int(x), int(y))
        except Exception as e:
            try:
                self.log("⚠️ 点击转发失败：%r" % (e,))
            except Exception:
                pass

    def _im_click(self, x, y):
        try:
            hwnd = int(self.hwnd or 0)
        except Exception:
            hwnd = 0
        try:
            return bool(self.bot.kc._click_via_input(hwnd, int(x), int(y)))
        except Exception:
            return False

    def _fps_profile(self):
        """当前档位对应的帧率规格：(prof, 单机预览, 单机识别, 双机窗口, 双机识别)。"""
        try:
            prof = str(self.cfg.get("yolo_performance_profile", "default") or "default").lower()
        except Exception:
            prof = "default"
        if prof not in ("default", "unlimited"):
            prof = "default"
        if prof == "unlimited":
            return prof, 30, 0, 60, 0
        # ★★★ 2026-10-31（用户对照别人的脚本："采集卡 55 帧、好丝滑"）：
        #   双机「画面窗口 + 读帧线程」原来固定 30 帧 —— 采集卡本身能出 60，
        #   被我们自己的读帧线程卡在 30，看着就"顿"。
        #   现在双机默认 **60**（只影响取帧/显示，识别仍然 30，CPU 增量约 10~20%）。
        #   机器吃不消的话，把 config.json 的 capture_reader_fps 设 30 就退回旧行为。
        return prof, 20, 30, 60, 30

    def _open_game_view_when_ready(self, timeout=10.0):
        source = self._frame_source
        if source is None:
            return
        deadline = time.monotonic() + timeout

        def check():
            if self._capture_closing or source is not self._frame_source or self._game_view is not None:
                return
            if self._game_view_frame() is not None:
                self._toggle_game_view()
            elif time.monotonic() < deadline:
                self.root.after(200, check)

        check()

    # ---------- VNC ----------







    def _apply_vnc_input(self):
        """把 VNC 那行的 IP/端口/密码交给输入模块（键鼠走 VNC 的 RFB 指令通道）。"""
        try:
            host = str(self.vnc_host_var.get() or "").strip()
        except Exception:
            host = ""
        try:
            port = int(str(self.vnc_port_var.get() or "5900").strip() or 5900)
        except Exception:
            port = 5900
        try:
            pwd = str(self.vnc_password_var.get() or "")
        except Exception:
            pwd = ""
        if not host:
            self.log("⚠️ VNC 输入：还没填 VNC IP")
            return None
        self.cfg.update(vnc_host=host, vnc_port=port, vnc_password=pwd)
        save_config(self.cfg)
        im = getattr(getattr(self.bot, "kc", None), "_im", None)
        if im is None:
            return None

        def _vlog(m):
            try:
                self._ui_post(lambda: self.log(m))
            except Exception:
                pass
        try:
            be = im.set_vnc_input(host, port, pwd, frame_size=(1366, 768), log=_vlog,
                                  crop_frac=self.cfg.get("vnc_crop") or None)
        except Exception as e:
            self.log("❌ VNC 输入连接失败：%r" % (e,))
            return None
        try:
            self._update_src_label()
        except Exception:
            pass
        return be


    def _vnc_input_at_start(self):
        """启动补连：上次输入方式是 VNC 时，自动连一次。

        ★ 2026-10-25（实测发现）：这个方法以前**根本没被调用过** ——
          用户选了「VNC（远程桌面）」，关掉程序再打开，下拉框还显示 VNC，
          但输入模块实际还停在 driver（状态行显示"本机 · 驱动输入"），
          结果就是"看着是 VNC，键鼠一个都不发"。
          现在由 _ensure_tick_loop 在启动 1.5 秒后调一次，并且**同时**下发：
          ① set_input_mode("vnc")（让键鼠真的走 VNC）② 连上 VNC 指令通道。
        """
        try:
            if str(self._input_backend_value()) != "vnc":
                return
            host = str(self.cfg.get("vnc_host", "") or "").strip()
            if not host:
                return
            self.log("🖱️ 输入方式是 VNC：启动自动连接 %s…" % host)
            try:
                self.bot.kc.set_input_mode("vnc")
            except Exception:
                pass
            self._apply_vnc_input()
            try:
                self._refresh_input_status_line()
            except Exception:
                pass
        except Exception:
            pass

    def _capture_crop_settings(self):
        from vision_module.frame_source import parse_crop_frac
        visual_crop = bool(self.cfg.get("capture_visual_crop"))
        crop_frac = None if visual_crop else parse_crop_frac(self.cfg.get("capture_crop"))
        return {"visual_crop": visual_crop, "crop_frac": crop_frac,
                "crop_to_window": bool(self.cfg.get("capture_auto_crop", True)) and not (visual_crop or crop_frac)}

    def _apply_capture_crop(self):
        source = self._frame_source
        if source is None:
            return
        card = getattr(source, "inner", source)
        settings = self._capture_crop_settings()
        setter = getattr(card, "set_crop_mode", None)
        if setter is not None:
            setter(**settings)
        else:
            card.crop_frac = settings["crop_frac"]
            card.crop_to_window = settings["crop_to_window"]

    def _set_capture_visual_crop(self, enabled):
        self.cfg["capture_visual_crop"] = enabled
        variable = getattr(self, "capture_visual_crop_var", None)
        if variable is not None:
            variable.set(enabled)

    def _toggle_capture_visual_crop(self):
        enabled = bool(self.capture_visual_crop_var.get())
        self._set_capture_visual_crop(enabled)
        self._apply_capture_crop()
        save_config(self.cfg)
        if enabled:
            self.log("已开启自动框选游戏画面，正在通过采集画面定位窗口。")
        else:
            self.log("已关闭自动框选游戏画面。")
        self._update_conn_status()

    # ---------- 框选游戏画面 ----------
    def _pick_capture_crop(self, key="capture_crop", label="采集卡"):
        """在整屏画面上拖一个框，存成 0~1 的比例，之后只裁这块。"""
        src = getattr(self, "_frame_source", None)
        inner = getattr(src, "inner", src)
        raw = None
        for _o in (inner, src):
            _rf = getattr(_o, "raw_frame", None) if _o is not None else None
            if callable(_rf):
                try:
                    raw = _rf()
                except Exception:
                    raw = None
                if raw is not None:
                    break
        if raw is None:
            raw = getattr(inner, "_last_raw", None) if inner is not None else None
        if raw is None and src is not None:
            try:
                raw = src.grab()
            except Exception:
                raw = None
        if raw is None:
            try:
                messagebox.showwarning("还没有画面", "请先连上%s画面，再框选。" % label)
            except Exception:
                pass
            return
        try:
            import cv2
            from PIL import Image, ImageTk
        except Exception as e:
            self.log("⚠️ 框选不可用：%r" % (e,))
            return
        h0, w0 = raw.shape[:2]
        sc = min(1.0, 960.0 / max(1, w0), 540.0 / max(1, h0))
        dw, dh = max(1, int(w0 * sc)), max(1, int(h0 * sc))
        img = cv2.resize(raw, (dw, dh), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        top = tk.Toplevel(self.root)
        top.title("框选游戏画面（%s）" % label)
        top.configure(bg=Theme.BG)
        cv = tk.Canvas(top, width=dw, height=dh, bg="#000000", highlightthickness=0)
        cv.pack(padx=8, pady=8)
        photo = ImageTk.PhotoImage(Image.fromarray(img))
        cv.create_image(0, 0, anchor="nw", image=photo)
        cv.image = photo
        st = {"x0": 0, "y0": 0, "rect": None}

        def _down(e):
            st["x0"], st["y0"] = e.x, e.y
            if st["rect"] is not None:
                cv.delete(st["rect"])
            st["rect"] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline="#FFD700", width=2)

        def _move(e):
            if st["rect"] is not None:
                cv.coords(st["rect"], st["x0"], st["y0"], e.x, e.y)

        def _up(e):
            x0, y0 = min(st["x0"], e.x), min(st["y0"], e.y)
            x1, y1 = max(st["x0"], e.x), max(st["y0"], e.y)
            if (x1 - x0) < 40 * sc or (y1 - y0) < 30 * sc:
                try:
                    messagebox.showwarning("框太小", "框再画大一点（至少盖住游戏窗口）。")
                except Exception:
                    pass
                return
            fx0, fy0 = x0 / float(dw), y0 / float(dh)
            fx1, fy1 = x1 / float(dw), y1 / float(dh)
            self.cfg[key] = [round(fx0, 4), round(fy0, 4), round(fx1, 4), round(fy1, 4)]
            if key == "capture_crop":
                self._set_capture_visual_crop(False)
            try:
                save_config(self.cfg)
            except Exception:
                pass
            self.log("✂️ 已保存%s框选：%s（之后只显示这块）" % (label, self.cfg[key]))
            try:
                top.destroy()
            except Exception:
                pass
            try:
                self._apply_capture_crop()
            except Exception as e:
                self.log("⚠️ 应用框选失败：%r" % (e,))
            self._refresh_dm_page()

        cv.bind("<ButtonPress-1>", _down)
        cv.bind("<B1-Motion>", _move)
        cv.bind("<ButtonRelease-1>", _up)

    def _clear_capture_crop(self, top, key="capture_crop", label="采集卡"):
        try:
            self.cfg[key] = None
            if key == "capture_crop":
                self._set_capture_visual_crop(False)
            save_config(self.cfg)
            self.log("✂️ 已清除%s框选" % label)
        except Exception:
            pass
        try:
            self._apply_capture_crop()
        except Exception:
            pass
        try:
            self._refresh_dm_page()
        except Exception:
            pass

    def _build_coordinates_page(self):
        from map_editor import MapEditor

        self._coordinate_page = tk.Frame(self.content, bg=Theme.BG)
        toolbar = tk.Frame(self._coordinate_page, bg=Theme.BG)
        toolbar.pack(fill="x", padx=10, pady=(4, 3))
        ModernButton(toolbar, text="管理地图", command=self._map_catalog_menu,
                     bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=10, pady=4).pack(side="left")
        self.btn_mm_preview = ModernButton(
            toolbar, text="开启小地图预览", command=self._toggle_mm_preview,
            bg_color=Theme.SURFACE, fg_color=Theme.TEXT, padx=10, pady=4)
        self.btn_mm_preview.pack(side="left", padx=6)
        self._mm_preview_panel = tk.Frame(self._coordinate_page, bg=Theme.INSET)
        self.mm_lbl = tk.Label(self._mm_preview_panel, bg=Theme.INSET, fg=Theme.TEXT2,
                               font=("Microsoft YaHei UI", 9))
        self.mm_lbl.pack(fill="both", expand=True, padx=4, pady=4)
        self._map_workshop_host = tk.Frame(self._coordinate_page, bg=Theme.BG)
        self._map_workshop_host.pack(fill="both", expand=True)
        self._map_workshop = MapEditor(
            self._map_workshop_host, frame_provider=self._read_main_map_frame,
            map_lock_provider=self._workshop_locked_map, on_save=self._reload_workshop_map,
            record_toolbar=toolbar, patrol_running=lambda: self.bot.run)

    def _workshop_locked_map(self):
        if not self._cw_map_catalog:
            return self.cfg.get("map")
        if self._map_title_source != self._main_map_source_key():
            return None
        return self._map_title_lock

    def _reload_workshop_map(self, map_key):
        self._refresh_map_list()
        if map_key == self._workshop_locked_map():
            if self.bot.run:
                self._stop()
            self._on_map(_silent=True)

    def _map_catalog_menu(self):
        if self._cw_map_catalog and self._map_title_lock:
            messagebox.showinfo("管理地图", "请先在顶部解锁地图。", parent=self.root)
            return
        menu = tk.Menu(self.root, tearoff=False)
        for action, label in (("new", "新建地图"), ("rename", "重命名地图"), ("delete", "删除地图")):
            menu.add_command(label=label, command=lambda action=action: self._manage_workshop_catalog(action))
        if not self._cw_map_catalog:
            menu.add_command(label="恢复内置地图",
                             command=lambda: self._manage_workshop_catalog("restore_defaults"))
        try:
            menu.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())
        finally:
            menu.grab_release()

    def _manage_workshop_catalog(self, action):
        if self._cw_map_catalog and self._map_title_lock:
            return
        selected = self.map_var.get()
        changed, key = self._map_workshop.manage_catalog(action, selected)
        if not changed:
            return
        maps = self._refresh_map_list()
        if self._cw_map_catalog:
            self._reset_main_map_lock("请选择并确认地图")
        elif action == "restore_defaults":
            key = selected
        if key in maps:
            self.map_var.set(key)
            self._choose_main_map()
        else:
            self.map_var.set(next(iter(maps), ""))
            if not self._cw_map_catalog:
                self._on_map(_silent=True)

    def _main_map_source_key(self):
        return self._frame_source

    def _read_main_map_frame(self, *, native=False):
        source = self._frame_source
        if not self._source_ready(source)[0]:
            return None
        if native:
            get_native = getattr(getattr(source, "inner", source), "latest_unscaled_game_frame", None)
            frame = get_native() if get_native is not None else None
            if frame is not None:
                return frame
        return source.grab()

    def _set_main_map_status(self, message, color=Theme.TEXT2):
        self._map_title_status.config(text=message, fg=color)

    def _resize_map_title_status(self, event):
        width = max(180, event.width)
        if int(self._map_title_status.cget("wraplength")) != width:
            self._map_title_status.configure(wraplength=width)

    def _choose_main_map(self, event=None):
        if not self._cw_map_catalog:
            return self._on_map(event)
        if self._map_title_lock:
            self.map_var.set(self._map_title_lock)
            return
        self._map_title_choice = self.map_var.get()
        self._map_title_manual = True
        self._map_title_confirm.set_enabled(self._map_title_choice in self._map_title_catalog)
        self._set_main_map_status(f"手动选择 {self._map_title_choice}，请确认")

    def _reset_main_map_lock(self, message):
        self._map_title_lock = None
        self._map_title_preview = None
        self._prepared_cw_route = None
        if self.vision_panel is not None:
            self.vision_panel.set_overlap_map(None)
            self.vision_panel.set_preview_overlap_map(None)
        self._map_title_choice = None
        self._map_title_manual = False
        self._map_title_generation += 1
        self._map_title_next_scan = 0.0
        self.map_var.set(self.cfg.get("map", ""))
        self.cmb_map.enable(True)
        self._map_title_confirm.set_text("确认锁图")
        self._map_title_confirm.set_enabled(False)
        self._set_main_map_status(message)

    def _confirm_main_map(self):
        if self._map_title_source != self._main_map_source_key():
            self._sync_main_map_source()
            return
        if self._map_title_lock:
            if self.bot.run:
                self._stop()
            self._reset_main_map_lock("已解锁，正在重新识别地图")
            return
        choice = self._map_title_choice
        if choice not in self._map_title_catalog:
            return
        if not self._map_title_manual and time.monotonic() - self._map_title_choice_time > 6.0:
            self._reset_main_map_lock("识别结果已过期，正在重新识别地图")
            return
        self.map_var.set(choice)
        if not self._on_map(_confirmed=True):
            return
        self._map_title_lock = choice
        self._map_title_generation += 1
        self.cmb_map.enable(False)
        self._map_title_confirm.set_text("解锁地图")
        self._set_main_map_status(f"已锁定 {choice}", Theme.GOOD)

    def _sync_main_map_source(self):
        source = self._main_map_source_key()
        if source != self._map_title_source:
            if self._map_title_lock and self.bot.run:
                self._stop()
            self._map_title_source = source
            self._reset_main_map_lock("正在识别游戏左上角地图名" if source else "连接画面后自动识别地图")
        return source

    def _main_map_title_tick(self):
        try:
            source = self._sync_main_map_source()
            if not self._map_title_result.empty():
                generation, context, captured_at, match, error = self._map_title_result.get_nowait()
                self._map_title_busy = False
                current_epoch = getattr(getattr(source, "inner", source), "stream_epoch", None)
                if (not self._map_title_lock and generation == self._map_title_generation
                        and context == (source, current_epoch)):
                    self._apply_main_map_title(match, error, captured_at)
            if self._map_title_lock:
                return
            now = time.monotonic()
            if source and not self._map_title_busy and now >= self._map_title_next_scan:
                self._map_title_next_scan = now + 2.5
                stream = getattr(source, "inner", source)
                epoch = getattr(stream, "stream_epoch", None)
                frame = self._read_main_map_frame(native=True)
                if frame is not None and epoch == getattr(stream, "stream_epoch", None):
                    guidance = self.vision_panel.latest_minimap_frame(source) if self.vision_panel else None
                    self._map_title_busy = True
                    threading.Thread(target=self._scan_main_map_title,
                                     args=(self._map_title_generation, (source, epoch), now, frame,
                                           self._map_title_catalog, guidance),
                                     daemon=True).start()
                elif not self._map_title_manual:
                    self._map_title_choice = None
                    self._map_title_confirm.set_enabled(False)
                    state, message = self._capture_status()
                    if state in ("hdcp", "no_signal", "blank"):
                        self._set_main_map_status(message, Theme.ORANGE)
                    else:
                        self._set_main_map_status("请连接采集卡并露出游戏左上角")
        finally:
            self.root.after(350, self._main_map_title_tick)

    def _scan_main_map_title(self, generation, context, captured_at, frame, catalog, guidance=None):
        match = error = None
        try:
            if self._map_title_lock or generation != self._map_title_generation:
                return
            from map_title_match import MapTitleReader
            if self._map_title_reader is None:
                self._map_title_reader = MapTitleReader()
            if guidance is not None:
                guided_frame, minimap_box = guidance
                match = self._map_title_reader.match(guided_frame, catalog, minimap_box=minimap_box)
            if match is None or match.reason not in ("exact", "minimap_confirmed") or match.score < .85:
                match = self._map_title_reader.match(frame, catalog)
        except Exception as exc:
            error = exc
        finally:
            self._map_title_result.put((generation, context, captured_at, match, error))

    def _apply_main_map_title(self, match, error, captured_at):
        if self._map_title_lock:
            return
        if error is not None:
            self._map_title_next_scan = time.monotonic() + 12.0
            if not self._map_title_manual:
                self._map_title_choice = None
                self._map_title_confirm.set_enabled(False)
                self._set_main_map_status("地图名称识别不可用，请手动选择地图")
            self.log(f"地图名称识别暂不可用：{error}")
            return
        key = match.map_key if match is not None else None
        if key and match.reason in ("exact", "minimap_confirmed") and match.score >= .85:
            source = self._frame_source
            epoch = getattr(getattr(source, "inner", source), "stream_epoch", None)
            self._map_title_preview = (match.map_id, source, epoch, captured_at)
            if self.vision_panel is not None:
                self.vision_panel.set_preview_overlap_map(self._map_title_preview)
        if self._map_title_manual:
            return
        self._map_title_choice = key
        self._map_title_confirm.set_enabled(bool(key))
        if key:
            self._map_title_choice_time = captured_at
            self.map_var.set(key)
            self._set_main_map_status(f"已识别 {key}，请确认", Theme.ACCENT)
        elif match and match.reason == "ambiguous":
            self._set_main_map_status("识别到同名或相近地图，请在下拉框手动选择")
        else:
            self._set_main_map_status("未识别到地图名，请露出左上角或手动选择")

    def _refresh_map_list(self):
        maps = load_maps()
        self._map_title_catalog = maps
        current = self.map_var.get()
        self.cmb_map.set_values(list(maps.keys()))
        if self._cw_map_catalog and self._map_title_lock and self._map_title_lock not in maps:
            if self.bot.run:
                self._stop()
            self._reset_main_map_lock("已锁定的地图已移除，请重新选择并确认")
        if current not in maps:
            self.map_var.set(next(iter(maps), ""))
        return maps

    def _start_map_watch(self):
        """地图工坊保存后刷新地图下拉框。"""
        def _check():
            alive = True
            try:
                if not self.root.winfo_exists():
                    alive = False  # 窗口已销毁，不再排程
                else:
                    cfg_path = os.path.join(APP_DIR, "config.json")
                    mtime = tuple(os.path.getmtime(path) if os.path.exists(path) else 0
                                  for path in (cfg_path, MAP_DATA_PATH))
                    if mtime != self._last_cfg_mtime:
                        self._last_cfg_mtime = mtime
                        self._refresh_map_list()
            except Exception:
                pass  # 单次刷新失败不能中断轮询，否则编辑器后续保存主程序再也收不到
            # 关键修复：无论本次成功或失败都要继续排程（原先放在else里，一次异常即永久停摆）
            if alive:
                try:
                    self.root.after(2000, _check)
                except Exception:
                    pass
        self._ui_post(_check)

    # ---------- 识别模型健康检查 ----------
    def _vision_health_tick(self):
        """每 2 秒看一眼 YOLO 到底加载成功没有。

        失败时必须显眼地报出来 —— 否则现象是"一个怪物框都没有"，很容易被当成
        "这局没怪"或"阈值太高"，白折腾半天。
        """
        try:
            if (not self._capture_closing and not self._vision_health_bad
                    and not getattr(self, "_lie_paused", False)
                    and not getattr(self, "_lie_pass_on", False)
                    and self._vision_switch_on()
                    and (self.vision_panel is None or not self.vision_panel.running)
                    and self._source_ready(self._frame_source)[0]):
                self._ensure_vision_panel(auto_start=True, quiet=True)
            vp = self.vision_panel
            if vp is not None:
                y = getattr(vp, "yolo", None)
                err = ""
                if y is None:
                    err = "YOLO 模块未创建（视觉模块初始化失败）"
                else:
                    le = str(getattr(y, "load_error", "") or "")
                    if le:
                        err = le
                    elif getattr(y, "loaded", False) and not getattr(y, "available", False):
                        err = "模型加载失败"
                if err:
                    if err != self._vision_health_bad:
                        self._vision_health_bad = err
                        self.log(f"❌ 怪物识别不可用：{err}")
                        self.log("   → 关掉脚本重开一次；还是不行就把这行错误发我")
                    try:
                        self.vision_status_label.config(text="⚠ 识别模型加载失败，怪物识别已停用",
                                                        fg=Theme.WARN)
                    except Exception:
                        pass
                elif self._vision_health_bad:
                    self._vision_health_bad = ""
                    try:
                        self.vision_status_label.config(text="视觉模块已就绪", fg=Theme.GOOD)
                    except Exception:
                        pass
                    self.log("✅ 识别模型已恢复正常")
            self._sync_vision_model_label()
            self._sync_vision_rate()
        except Exception:
            pass
        try:
            self.root.after(2000, self._vision_health_tick)
        except Exception:
            pass

    # ★ 2026-09-30 删掉了 `_refresh_minimap_preview()`：它是老版本的实现，全文件
    #   **没有任何地方调用**（真正在跑的小地图预览是 _toggle_mm_preview + _disp_mm），
    #   而它读的 self.mm_left_var / mm_top_var / mm_width_var / mm_height_var /
    #   mm_preview_lbl 这五个属性**从来没有被创建过** —— 一旦有人接上这个入口就是
    #   五个 AttributeError。死代码 + 必崩逻辑，直接删掉最安全。

    def _release_frame_source_for_capture(self, settle=0.8):
        """放开当前画面来源（尤其采集卡），让"探测 / 重新连接"能独占设备。

        ★ 2026-11-04 修复（用户反馈：采集卡**第二次**连接就提示占用、设备列表还变空）：
          采集卡在 Windows 上是**独占**的。上一次连接建的 CaptureCardSource 还开着，
          而「连接采集卡」和「选择采集卡设备」都是先跑一个**子进程**去打开设备枚举，
          于是那次探测根本打不开 -> 界面显示"打不开设备或已被占用"、
          设备列表直接空掉（列表本身就是靠打开设备枚举出来的）。
          所以：点连接 / 点选择设备之前，必须先把我们自己持有的那路关掉。
        """
        closed = False
        try:
            old = getattr(self, "_frame_source", None)
            if old is not None:
                try:
                    closed = old.close() is not False
                except Exception:
                    pass
        finally:
            try:
                Capture.set_frame_source(None)
            except Exception:
                pass
            self._frame_source = None
            self._frame_source_key = None
        if closed and settle:
            # Windows 释放摄像头/采集卡的内核句柄有一小段延迟，
            # 立刻重新 open 经常就是"打不开"（这是实测过的坑）。
            time.sleep(float(settle))
        return closed

    def _capture_mode_settings(self):
        """视频格式和分辨率请求与独立探测进程共用。"""
        return {"fourcc": str(self.cfg.get("capture_fourcc") or "MJPG").strip().upper(),
                "width": int(self.cfg.get("capture_width", 1920) or 1920),
                "height": int(self.cfg.get("capture_height", 1080) or 1080),
                "fps": int(self.cfg.get("capture_fps", 60) or 60)}

    def _connect_capture_card(self, open_preview=True):
        if self._capture_probe_busy or self._capture_closing:
            return
        key = self._configured_frame_source_key()
        index, backend, _mode = key
        existing = self._frame_source
        if existing is not None and self._frame_source_key == key and (
                self._capture_has_frame(existing) or getattr(existing, "opened", False)):
            if open_preview:
                self._open_game_view_when_ready()
            return

        settings = self._capture_connection_settings(index, backend)
        self._capture_probe_busy = True
        self._capture_error = ""
        self._update_conn_status()

        def finish(source, issue=""):
            self._capture_probe_busy = False
            self._capture_error = issue
            if self._capture_closing:
                if source is not None:
                    source.close()
                return
            if source is not None:
                self._on_capture_card_ok(source, key, open_preview)
            else:
                self.log(issue)
                self._update_conn_status()

        def work():
            source = None
            issue = ""
            try:
                self._release_frame_source_for_capture()
                result = self._cap_probe_child(index, backend=backend)
                if not result or result.get("crashed"):
                    issue = "采集卡探测超时或失败，请重插 USB 后重试"
                elif not (result.get("opened") or result.get("opened_dev")):
                    issue = "无法打开采集卡，请检查设备序号和占用"
                elif not self._capture_closing:
                    source = self._build_frame_source(settings)
                    if source is None:
                        issue = "无法启动采集卡"
                if self._capture_closing:
                    if source is not None:
                        source.close()
                elif not self._ui_post(lambda: finish(source, issue)) and source is not None:
                    source.close()
            except Exception as error:
                if source is not None:
                    source.close()
                self._ui_post(lambda message=str(error): finish(None, "采集卡连接失败：" + message))

        try:
            threading.Thread(target=work, daemon=True, name="capture-connect").start()
        except Exception as error:
            finish(None, f"无法启动采集卡连接：{error}")

    def _on_capture_card_ok(self, source, key, open_preview):
        from vision_module.frame_source import _backend_name_of

        self._frame_source = source
        Capture.set_frame_source(source)
        inner = getattr(source, "inner", source)
        index = int(getattr(inner, "index", key[0]))
        backend = _backend_name_of(getattr(inner, "backend", 0))
        self.cfg["frame_source"] = "capture_card"
        self.cfg["capture_index"] = index
        if backend not in ("ANY", "?"):
            self.cfg["capture_backend"] = backend
        self.capture_index_var.set(str(index))
        self._frame_source_key = self._configured_frame_source_key()
        save_config(self.cfg)
        self._apply_capture_crop()
        panel = self.vision_panel
        if panel is not None:
            from vision_module.vision_panel import GameCapture
            old_capture = panel.cap
            panel.frame_source = source
            panel.cap = GameCapture(None, source=source)
            old_capture.close()
        self._cap_kind_logged = False
        self.log(f"采集卡已打开，{backend} #{index}")
        self._update_conn_status()
        if open_preview:
            self._open_game_view_when_ready()

    def _cap_probe_child(self, idx=0, timeout=35.0, list_all=False, max_index=4, backend=None):
        """在**独立进程**里探测采集卡（枚举 + 开一次 + 读两帧），返回 dict 或 None。

        ★ 2026-10-20（用户实测：点「检测采集卡」脚本直接闪退）：
          采集卡驱动在个别机器上会在枚举/打开时**驱动层崩掉**（访问违例/堆破坏），
          Python 的 try/except 拦不住，整个进程一起没。探测丢到子进程里跑，
          它崩了主程序也活着，还能明确告诉用户"驱动层崩了"。
        """
        import subprocess
        try:
            import json as _json
        except Exception:
            _json = None
        _self = ""
        try:
            _c = globals().get("__compiled__")
            if _c is not None:
                _self = str(getattr(_c, "original_argv0", "") or "")
        except Exception:
            _self = ""
        if (not _self) or (not os.path.exists(_self)):
            _self = sys.executable
        args = [_self]
        try:
            if not self._is_frozen_app():
                args.append(os.path.abspath(__file__))
        except Exception:
            pass
        if list_all:
            # 枚举模式：两个后端全扫，慢（采集卡可能要 10 秒才打开），给足时间
            args += ["--cap-probe", "--list", "--max-index", str(int(max_index))]
            timeout = max(float(timeout), 180.0)
        else:
            args += ["--cap-probe", "--index", str(int(idx))]
            if backend:
                args += ["--backend", str(backend)]
                timeout = max(float(timeout), 120.0)
            for name, value in self._capture_mode_settings().items():
                args += ["--" + name, str(value)]
        kw = {}
        try:
            kw["creationflags"] = 0x08000000      # CREATE_NO_WINDOW
        except Exception:
            pass
        try:
            p = subprocess.run(args, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=float(timeout), **kw)
        except Exception as e:
            return {"ok": False, "crashed": True, "error": "probe-run %r" % (e,)}
        out = p.stdout or ""
        i = out.find("CAPPROBE ")
        if i < 0:
            return {"ok": False, "crashed": True,
                    "error": "no-output rc=%s err=%s" % (p.returncode, (p.stderr or "")[:120])}
        try:
            d = _json.loads(out[i + len("CAPPROBE "):].splitlines()[0]) if _json else None
        except Exception as e:
            return {"ok": False, "crashed": True, "error": "bad-json %r" % (e,)}
        if not isinstance(d, dict):
            return {"ok": False, "crashed": True, "error": "bad-payload"}
        d["crashed"] = False
        return d

    def _capture_device_rows(self, devs):
        """把 probe 结果排成给人看的几行（带推荐）。"""
        rows = []
        for d in devs:
            try:
                w, h = int(d.get("width") or 0), int(d.get("height") or 0)
                ar = (float(w) / float(h)) if h else 0
                tag = ""
                if d.get("no_frame"):
                    tag = "（设备已打开，暂未收到视频帧）"
                elif d.get("diff") is not None and float(d["diff"]) < 0.8:
                    tag = "（已收到帧，画面变化小）"
                elif float(d.get("diff") or 0) > 1.5:
                    tag = "（画面有变化）"
                rows.append("%-6s #%-2d  %dx%d %-4s @%.0f%s"
                            % (str(d.get("backend_name")), int(d.get("index") or 0),
                               w, h, str(d.get("fourcc") or "")[:4],
                               float(d.get("fps") or 0), tag))
            except Exception:
                continue
        return rows

    def _detect_capture_card(self):
        """枚举采集卡/摄像头（**子进程 + 两个后端**），并告诉用户该选哪一个。"""
        if self._capture_probe_busy:
            return
        source = self._frame_source
        if source is not None and (getattr(source, "opened", False) or self._capture_has_frame(source)):
            _state, status = self._capture_status(source)
            info = source.info()
            messagebox.showinfo("采集卡状态", f"{status}\n{info.get('name', 'HDMI 采集卡')}", parent=self.root)
            return
        self._capture_probe_busy = True
        self.log("🔍 正在检测采集设备（DirectShow + Media Foundation，"
                 "最多要 1 分钟；采集卡打开慢是正常的）…")

        def _work():
            d = self._cap_probe_child(list_all=True, max_index=4)
            lines = []
            rec = None
            if (not d) or d.get("crashed"):
                err = (d or {}).get("error", "")
                lines += ["❌ 检测失败：采集卡驱动层崩了 / 超时（已隔离，主程序没事）。",
                          ("   （%s）" % str(err)[:120]) if err else "",
                          "",
                          "· 换一个 USB 口（优先主板后置口，别用前置面板/USB HUB）",
                          "· 关掉 OBS / 相机 / 采集卡自带软件（同一时间只能一个程序打开设备）",
                          "· 还不行就换个设备，或重装采集卡驱动"]
            else:
                devs = d.get("devices_all") or []
                if not devs:
                    lines += ["没找到任何能打开的视频设备。", "",
                              "· 采集卡 USB 插好了吗（设备管理器 → 摄像头 里应该有它）",
                              "· 是不是被 OBS / 相机 / 采集卡自带软件占着（同时只能一个程序打开）",
                              "· Windows 设置 → 隐私 → 相机：要允许「桌面应用」访问相机"]
                else:
                    try:
                        from frame_source import pick_capture_device
                    except Exception:
                        from vision_module.frame_source import pick_capture_device
                    rec = pick_capture_device(devs)
                    lines.append("后端    序号  分辨率      格式   帧率")
                    lines += self._capture_device_rows(devs)
                    lines += ["",
                              "※ DirectShow 和 Media Foundation 是**两套不同的序号**；",
                              "   采集卡经常只在其中一个里（本机实测就是这样）。",
                              "   请按设备后端与序号选择，并在预览确认 HDMI 内容。",
                              "",
                              "★ 建议用：「选择采集卡设备」按钮，列表里点一下就能试和保存，",
                              "   不用记序号、也不怕插拔后序号变化。"]
                    if rec:
                        lines += ["", "推荐：%s #%d（%dx%d）"
                                  % (rec.get("backend_name"), int(rec.get("index") or 0),
                                     int(rec.get("width") or 0), int(rec.get("height") or 0))]
            txt = "\n".join([x for x in lines if x is not None])

            def _show():
                self._capture_probe_busy = False
                try:
                    self.log("🔍 采集设备检测:\n" + txt)
                except Exception:
                    pass
                try:
                    messagebox.showinfo("采集设备检测", txt)
                except Exception:
                    pass
            self._ui_post(_show)

        threading.Thread(target=_work, daemon=True, name="cap-detect").start()

    def _windows_camera_hint(self):
        """列出 **Windows 自己**认得的摄像头/采集卡（名称 + 状态），给"列表为空"时诊断用。

        ★ 2026-11-04（用户反馈：插着键鼠盒子时采集卡列表是空的，拔掉就好）：
          列表是靠"打开设备"枚举出来的，打不开就一个都不显示 —— 用户没法分辨
          "系统里根本没有设备" 和 "设备在、但被占用/供电不足/驱动异常"。
          这里用 PnP 查询（不打开设备、不抢占用）拿到 Windows 视角的清单。
        """
        try:
            import subprocess
            ps = (
                "Get-PnpDevice -Class Camera,Image -ErrorAction SilentlyContinue | "
                "Where-Object { $_.InstanceId -notlike 'SWD*' } | "
                "ForEach-Object { $_.Status + '|' + $_.Class + '|' + $_.FriendlyName }"
            )
            r = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                capture_output=True, text=True, timeout=15,
                creationflags=0x08000000,
            )
            lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
            return lines[:8]
        except Exception:
            return []

    def _pick_capture_device_ui(self):
        """「选择采集卡设备」：列出所有（后端, 序号），点一下就连上并记住。"""
        if self._capture_probe_busy:
            return
        # ★ 2026-11-04：枚举靠"逐个打开设备"，而我们自己那路还开着的话就打不开
        #   -> 列表空。所以探测前先放开（放在后台线程里做，避免卡界面），
        #   窗口关掉时（没选设备）再自动恢复。
        self.log("🔍 正在列出采集设备（DirectShow + MSMF，最多 1 分钟）…")
        win = tk.Toplevel(self.root)
        win.title("选择采集卡设备")
        win.configure(bg=Theme.BG)
        tk.Label(win, text="列表按「后端 + 序号」显示视频设备。\n"
                           "选择一项后按「用这个」，打开预览确认 HDMI 内容。",
                 bg=Theme.BG, fg=Theme.TEXT, font=("Microsoft YaHei", 10),
                 justify="left").pack(fill="x", padx=12, pady=(10, 4))
        lb = tk.Listbox(win, height=8, width=64, bg="#151525", fg=Theme.TEXT,
                        selectbackground=Theme.ACCENT, relief="flat",
                        font=("Consolas", 10))
        lb.pack(padx=12, pady=4, fill="both", expand=True)
        lb.insert("end", "正在检测…（采集卡打开慢，最多 1 分钟）")
        state = {"devs": [], "connected": False, "had_src": self._frame_source is not None}
        row = tk.Frame(win, bg=Theme.BG)
        row.pack(fill="x", padx=12, pady=(4, 10))

        def _use():
            sel = lb.curselection()
            devs = state["devs"]
            if not sel or not devs or sel[0] >= len(devs):
                return
            d = devs[sel[0]]
            try:
                self.capture_index_var.set(str(int(d.get("index") or 0)))
            except Exception:
                pass
            self.cfg["capture_index"] = int(d.get("index") or 0)
            self.cfg["capture_backend"] = str(d.get("backend_name") or "")
            try:
                save_config(self.cfg)
            except Exception:
                pass
            self.log("🎯 采集卡已选定：%s #%d（%dx%d %s）"
                     % (d.get("backend_name"), int(d.get("index") or 0),
                        int(d.get("width") or 0), int(d.get("height") or 0),
                        d.get("fourcc") or "?"))
            if d.get("no_frame"):
                self.log("⚠️ 这台设备刚才**读不到帧**（%s）——会再试一次；"
                         "还不行就检查 HDMI 信号、USB 口，或拔掉键鼠盒子/别的摄像头。"
                         % (d.get("reason") or "无信号/被占用"))
            state["connected"] = True
            try:
                win.destroy()
            except Exception:
                pass
            self._connect_capture_card()

        def _rescan():
            if self._capture_probe_busy:
                return
            self._capture_probe_busy = True
            state["devs"] = []
            lb.delete(0, "end")
            lb.insert("end", "正在重新检测…")

            def _work2():
                # ★ 2026-11-04：枚举前先放开我们自己占着的设备，否则一个都打不开
                try:
                    self._release_frame_source_for_capture()
                except Exception:
                    pass
                dd = self._cap_probe_child(list_all=True, max_index=4)
                devs = (dd or {}).get("devices_all") or []

                def _fill():
                    self._capture_probe_busy = False
                    if not win.winfo_exists():
                        if state["had_src"] and not self._capture_closing:
                            self._connect_capture_card(open_preview=False)
                        return
                    lb.delete(0, "end")
                    state["devs"] = devs
                    if not devs:
                        lb.insert("end", "没找到能打开的设备")
                        lb.insert("end", "· 换个 USB 口（优先主板后置 USB 3.0 蓝口）")
                        lb.insert("end", "· 关掉 OBS / 相机 / 采集卡自带软件")
                        lb.insert("end", "· 拔掉键鼠盒子再试（它会抢 USB 带宽、也可能多出一个视频节点）")
                        # ★ Windows 自己看到的设备（不打开设备，不会抢占用）
                        _hint = self._windows_camera_hint()
                        if _hint:
                            lb.insert("end", "—— Windows 自己看到这些设备：——")
                            for _ln in _hint:
                                _p = _ln.split("|")
                                while len(_p) < 3:
                                    _p.append("")
                                lb.insert("end", "  · %s（%s / %s）"
                                          % (_p[2] or "?", _p[1] or "?", _p[0] or "?"))
                            lb.insert("end", "  设备在、但上面一个都打不开 —— 基本就是被占用 / "
                                             "USB 供电或带宽不够 / 驱动异常。")
                        else:
                            lb.insert("end", "—— Windows 也没看到任何摄像头/采集卡 ——")
                        return
                    for r in self._capture_device_rows(devs):
                        lb.insert("end", r)
                    lb.selection_set(0)
                self._ui_post(_fill)
            threading.Thread(target=_work2, daemon=True, name="cap-pick").start()

        def _on_win_close(_e=None):
            # 只处理窗口本身的销毁（子控件也会冒泡上来）
            try:
                if _e is not None and getattr(_e, "widget", None) is not win:
                    return
            except Exception:
                pass
            # 没点「用这个」就关掉 -> 把原来的画面来源恢复回去，别让预览变黑
            if not self._capture_probe_busy and not state["connected"] and state["had_src"]:
                self._connect_capture_card(open_preview=False)
        try:
            win.bind("<Destroy>", _on_win_close)
        except Exception:
            pass

        ModernButton(row, text="用这个", command=_use, bg_color=Theme.GOOD,
                     fg_color="#FFFFFF").pack(side="left")
        ModernButton(row, text="重新检测", command=_rescan, bg_color=Theme.SURFACE,
                     fg_color=Theme.ACCENT).pack(side="left", padx=(8, 0))
        ModernButton(row, text="取消", command=win.destroy, bg_color=Theme.SURFACE,
                     fg_color=Theme.TEXT2).pack(side="left", padx=(8, 0))
        _rescan()

    # ---------------- 输入方式 / 双机配对 ----------------
    def _input_backend_value(self):
        """界面上选的是中文名，存配置要转回内部值（driver / net / hidbox）。"""
        try:
            from input_driver.input_manager import mode_of
            return mode_of(self.input_backend_var.get())
        except Exception:
            return str(self.input_backend_var.get())

    # ---------------- HID 盒子（客户自备） ----------------
    def _esp32_saved_resolution(self):
        return str(self.cfg.get("esp32_target_res") or self.cfg.get("box_target_res") or "1366x768")

    @staticmethod
    def _esp32_parameters(port, resolution):
        port = str(port or "").strip().upper()
        if port and not (port.startswith("COM") and port[3:].isascii()
                         and port[3:].isdecimal() and int(port[3:]) > 0):
            raise ValueError("串口请填设备管理器显示的 COM 号。")
        try:
            width, height = str(resolution).strip().lower().replace("×", "x").split("x")
            target_res = (int(width), int(height))
            if min(target_res) < 2:
                raise ValueError
        except ValueError:
            raise ValueError("目标分辨率请填宽x高，例如 1920x1080。") from None
        return port, target_res

    def _apply_esp32_cfg(self):
        try:
            port, target_res = self._esp32_parameters(self.cfg.get("esp32_port"),
                                                      self._esp32_saved_resolution())
            configured = self.bot.kc.set_esp32(port, target_res)
            if port and not configured:
                raise ValueError("无法配置 ESP32-S3 输入，请检查串口与目标分辨率。")
        except ValueError as error:
            self.log(str(error))

    def _test_esp32_connection(self):
        if getattr(self, "_esp32_probe_pending", False):
            self._esp32_test_queued = True
            self.btn_esp32_test.set_enabled(False)
            return
        try:
            port, target_res = self._esp32_parameters(self.esp32_port_var.get(),
                                                      self.esp32_res_var.get())
            if not port:
                raise ValueError("请填 ESP32-S3 串口端对应的 COM 号。")
            if not self.bot.kc.set_esp32(port, target_res):
                raise ValueError("无法配置 ESP32-S3 输入，请检查串口与目标分辨率。")
        except ValueError as error:
            self.esp32_error_label.config(text=str(error))
            self.esp32_error_label.pack(fill="x", padx=8, pady=(0, 4))
            self.btn_esp32_test.set_enabled(True)
            return
        self.esp32_error_label.pack_forget()
        self.cfg["esp32_port"] = port
        self.cfg["esp32_target_res"] = "%dx%d" % target_res
        save_config(self.cfg)
        self.esp32_port_var.set(port)
        self.esp32_res_var.set(self.cfg["esp32_target_res"])
        self._probe_esp32(manual=True)

    def _probe_esp32(self, manual=False):
        im = getattr(self.bot.kc, "_im", None)
        if im is None or im.mode != "esp32" or not self.cfg.get("esp32_port"):
            return
        if getattr(self, "_esp32_probe_pending", False):
            return
        now = time.monotonic()
        if not manual and now - getattr(self, "_esp32_probe_started", 0.0) < 1.0:
            return
        self._esp32_probe_pending = True
        self._esp32_probe_started = now
        self._esp32_testing = manual
        if manual:
            self.btn_esp32_test.set_enabled(False)
            self._update_src_label()

        def work():
            detail = ""
            try:
                if manual:
                    _ready, detail = im.esp32_test()
                else:
                    im.recheck_esp32(min_interval=2.0)
            except Exception as error:
                detail = "ESP32-S3 连接检查失败：%s" % error

            def done():
                self._esp32_probe_pending = False
                self._esp32_testing = False
                self.btn_esp32_test.set_enabled(True)
                if manual and detail:
                    self.log(str(detail))
                if im.mode == "esp32":
                    self._update_src_label()
                if getattr(self, "_esp32_test_queued", False):
                    self._esp32_test_queued = False
                    if im.mode == "esp32":
                        self._test_esp32_connection()

            self._ui_post(done)

        threading.Thread(target=work, daemon=True).start()

    def _esp32_input_status(self, im):
        if getattr(self, "_esp32_testing", False):
            return False, "正在测试 ESP32-S3 串口与原生 USB…"
        return bool(im.input_available), str(im.esp32_status())

    def _hidbox_read_ui(self):
        """读界面上的盒子配置（纯读，不落盘、不下发）。"""
        ip = ""
        port = 6234
        uuid = ""
        proto = HIDBOX_DEFAULT_PROTO
        try:
            ip = str(self.hidbox_ip_var.get() or "").strip()
        except Exception:
            pass
        try:
            port = int(float(str(self.hidbox_port_var.get() or "6234").strip() or 6234))
        except Exception:
            port = 6234
        try:
            uuid = str(self.hidbox_uuid_var.get() or "").strip()
        except Exception:
            pass
        try:
            from input_driver.hidbox_backend import proto_of as _p
            proto = _p(self.hidbox_proto_var.get())
        except Exception:
            proto = hidbox_proto_of(self.hidbox_proto_var.get())
        if not proto:
            proto = HIDBOX_DEFAULT_PROTO
        if port < 1 or port > 65535:
            port = 6234
        return {"ip": ip, "port": port, "proto": proto, "uuid": uuid}

    def _hidbox_apply_cfg(self, switch=False, probe=False):
        """把界面上的盒子配置落到 config.json 并下发给输入层（改完立刻生效）。

        probe=False：不在界面线程里等网络回包（探测交给后台状态轮询/「测试连接」按钮），
        所以改完配置界面不会卡。
        """
        hc = self._hidbox_read_ui()
        try:
            self.cfg["hidbox_ip"] = hc["ip"]
            self.cfg["hidbox_port"] = int(hc["port"])
            self.cfg["hidbox_proto"] = hc["proto"]
            self.cfg["hidbox_uuid"] = hc["uuid"]
            save_config(self.cfg)
        except Exception:
            pass
        im = getattr(self.bot.kc, "_im", None)
        if im is not None and hasattr(im, "hidbox_configure"):
            try:
                im.hidbox_configure(ip=hc["ip"], port=hc["port"], proto=hc["proto"],
                                    uuid=hc["uuid"], probe=bool(probe))
            except Exception:
                pass
        if switch and im is not None:
            try:
                im.set_mode("hidbox")
            except Exception:
                pass
        try:
            self._refresh_hidbox_state()
        except Exception:
            pass
        return hc

    def _on_hidbox_proto_pick(self, label):
        """协议下拉：选完立刻生效。"""
        try:
            self._hidbox_apply_cfg()
            self.log("🔌 HID 盒子协议已切换为：%s" % label)
        except Exception as e:
            try:
                self.log("⚠️ 切换盒子协议失败：%r" % e)
            except Exception:
                pass

    def _refresh_hidbox_ui(self):
        """按当前「输入方式」显示/隐藏盒子配置区（选中它时出现/可用）。"""
        box = getattr(self, "hidbox_box", None)
        if box is None:
            return
        on = False
        try:
            on = (self._input_backend_value() == "hidbox")
        except Exception:
            on = False
        try:
            if on:
                if not box.winfo_manager():
                    box.pack(fill="x", padx=8, pady=(2, 2))
            else:
                box.pack_forget()
            st = "normal" if on else "disabled"
            for w in (getattr(self, "hidbox_ip_entry", None),
                      getattr(self, "hidbox_port_entry", None),
                      getattr(self, "hidbox_uuid_entry", None),
                      getattr(self, "hidbox_test_btn", None)):
                if w is None:
                    continue
                try:
                    w.config(state=st)
                except Exception:
                    pass
            try:
                self.hidbox_proto_cmb.cmb.config(state=("readonly" if on else "disabled"))
            except Exception:
                pass
        except Exception:
            pass

    def _refresh_hidbox_state(self):
        """刷新盒子状态行：未配置 / 已连接 / 未连接：<原因>。"""
        lbl = getattr(self, "hidbox_status_label", None)
        if lbl is None:
            return
        im = getattr(self.bot.kc, "_im", None)
        if im is None or not hasattr(im, "hidbox_status"):
            lbl.config(text="模块未加载", fg=Theme.WARN)
            return
        try:
            st = str(im.hidbox_status())
        except Exception:
            st = "未连接"
        if st == "已连接":
            fg = Theme.GOOD
        elif st.startswith("未连接"):
            fg = Theme.WARN
        else:
            fg = Theme.TEXT2
        try:
            lbl.config(text=st, fg=fg)
        except Exception:
            pass

    def _hidbox_test(self):
        """「测试连接」：后台线程探一次盒子，结果回到界面（不卡界面、绝不抛异常）。"""
        try:
            self._hidbox_apply_cfg()
        except Exception:
            pass
        im = getattr(self.bot.kc, "_im", None)
        if im is None or not hasattr(im, "hidbox_test"):
            try:
                messagebox.showerror("提示", "输入模块没准备好")
            except Exception:
                pass
            return
        try:
            self.hidbox_status_label.config(text="正在测试…", fg=Theme.TEXT2)
        except Exception:
            pass
        self.log("🔌 正在测试 HID 盒子连接…")

        def _work():
            try:
                ok, detail = im.hidbox_test()
            except Exception as e:
                ok, detail = False, "测试失败（%s）" % type(e).__name__

            def _done():
                try:
                    self.hidbox_status_label.config(
                        text=str(detail), fg=(Theme.GOOD if ok else Theme.WARN))
                    self.log(("✅ HID 盒子已连接（%s）" % detail) if ok
                             else ("❌ " + str(detail)))
                    self._refresh_input_warn()
                    self._update_src_label()
                except Exception:
                    pass
            try:
                self._ui_post(_done)
            except Exception:
                pass
        threading.Thread(target=_work, daemon=True).start()

    def _report_callback_exception(self, exc, val, tb):
        """Tkinter 回调里未捕获的异常统一报到界面上。

        默认实现只 print 到 stderr；pythonw / 打包版没有 stderr，
        表现就是"点了按钮毫无反应"，用户没有任何线索。
        这里改成写日志 + 弹一次提示（3 秒内只弹一次，避免刷屏）。
        """
        import traceback
        try:
            text = "".join(traceback.format_exception(exc, val, tb))
        except Exception:
            text = repr(val)
        try:
            logger.error("界面回调异常:\n%s", text)
        except Exception:
            pass
        try:
            self.log("❌ 界面操作出错（已捕获，否则会静默什么都不发生）: %s: %s"
                     % (getattr(exc, "__name__", exc), val))
            for ln in text.strip().splitlines()[-6:]:
                self.log("   " + ln)
        except Exception:
            pass
        try:
            now = time.monotonic()
            if now - getattr(self, "_last_cb_err_t", 0.0) > 3.0:
                self._last_cb_err_t = now
                messagebox.showerror(
                    "操作出错",
                    "%s: %s\n\n详细信息已写入「日志」页。" % (getattr(exc, "__name__", exc), val))
        except Exception:
            pass

    def _ui_post(self, fn):
        """把回调安全地送回主线程执行（后台线程调它）。

        ★ 为什么不能直接 self.root.after(0, fn)：
          tkinter 的控件只能在创建它的线程（主线程）里碰。跨线程调 after()
          只有在**主线程正跑着 mainloop()** 时才被内部转发；如果主线程只是
          在 while + update() 里转，后台线程这么调会抛
          RuntimeError("main thread is not in main loop")，
          被 except 一吞，回调就永远不执行 —— 界面于是卡在"正在配对…"这类
          中间状态上，看起来像死机。
          这里改成：先试 after() 快速通道，失败就丢进队列，
          由主线程每个 tick 调 _drain_ui_queue() 兜底执行。两条路都不丢。
        """
        # ★ 2026-10-02：**永远走队列**（主线程直接执行）。
        #   旧实现先试"直接 after"作为快速通道 —— 而它几乎从不抛异常，
        #   于是兜底队列形同虚设：每个后台线程都在**直接调 Tcl**。
        #   Tcl 不是线程安全的，这种调用是**概率性硬崩**（try/except 拦不住，
        #   机器越忙/GC 越频繁越容易踩）—— 也是"挂机几分钟就崩、但不是所有人
        #   都崩"最合理的解释之一。现在子线程一律入队，由主线程每 300ms 的
        #   _drain_ui_queue() 执行（见 _tick 里的调用）。
        import threading as _th
        if _th.current_thread() is _th.main_thread():
            try:
                fn()
            except Exception:
                logger.exception("_ui_post 主线程直接执行失败")
                return False
            return True
        try:
            self._ui_queue.put(fn)
        except Exception:
            logger.exception("_ui_post 入队失败")
            return False
        return True

    def _drain_ui_loop(self):
        """独立消费 UI 队列，并向预览提供检测线程的小地图画面。"""
        try:
            _th = getattr(self.bot, "_detection_thread", None)
            if _th is not None and self.vision_panel is not None:
                _r = _th.get_all_results()
                self.vision_panel.update_minimap_hint(
                    _r[1] if _r[0] else None, _r[2] if _r[0] else 0.0, _r[3])
        except Exception:
            pass
        try:
            self._drain_ui_queue()
        except Exception:
            pass
        try:
            self.root.after(100, self._drain_ui_loop)
        except Exception:
            pass

    def _drain_ui_queue(self):
        """主线程 tick 里执行后台线程排进来的回调。"""
        q = getattr(self, "_ui_queue", None)
        if q is None:
            return
        for _ in range(32):            # 一次最多处理 32 个，避免 tick 被拖住
            try:
                fn = q.get_nowait()
            except Exception:
                return
            try:
                fn()
            except Exception:
                logger.exception("UI 回调执行失败")

    # 「当前: …」那一行里的模式名 —— 必须与下拉框里当前选中的输入方式一致。
    #     用户实测看到的就是这个串台。这里把各模式的中文名集中一份，只此一处用。
    _INPUT_STATUS_NAMES = {
        "driver":     "本机 · 驱动输入",
        "hidbox":     "HID 盒子",
        "hardware":   "硬件级输入",
        "net":        "双机 · 网络",
    }

    def _input_status_mode(self):
        """当前选中的输入方式（内部值）。

        以界面上选的为准（下拉框 -> InputManager 模式），取不到再退回后端实际模式，
        最后兜底 driver。
        """
        ok_modes = ("driver", "hidbox", "hardware", "net", "vnc", "esp32")
        mode = ""
        try:
            mode = str(self._input_backend_value())
        except Exception:
            mode = ""
        if mode not in ok_modes:
            try:
                mode = str(getattr(getattr(self.bot.kc, "_im", None), "mode", "") or "")
            except Exception:
                mode = ""
        if mode not in ok_modes:
            mode = "driver"
        return mode

    @staticmethod
    def _status_reason(text, *prefixes):
        """状态行文案 -> 只取「原因」那一段（去掉前半句里已经写过的前缀）。"""
        t = str(text or "").strip()
        for p in prefixes:
            if t.startswith(p):
                t = t[len(p):].strip()
                break
        return t

    def _prewarm_vision(self):
        """后台预热视觉识别：显卡列表 + DirectML 选卡 + ONNX 会话。

        ★ 2026-10-01（用户要求：点「查找窗口」后 1 秒内连上）：
          连接窗口的 2 秒里，绝大部分是"第一次才付"的一次性开销 —— 查显卡要起
          PowerShell（0.37 秒）、DirectML 要逐张卡建会话实测、ONNX 会话首次加载。
          这些全都在启动时用后台线程先做掉，用户点连接时它们已经是热的，
          连接本身只剩建面板（几百毫秒）。用完**立刻释放会话**，不吃着显存不放。
          失败无所谓，绝不影响任何功能。
        """
        try:
            from vision_module.yolo_detector import list_gpus, YoloDetector
        except Exception:
            return
        try:
            list_gpus()                       # 预热显卡列表缓存（省掉连接时的 0.37 秒）
        except Exception:
            pass
        try:
            import numpy as _np
            import json as _json
            _vp = os.path.join(APP_DIR, "_data", "vision_config.json")
            try:
                _cfg = _json.load(open(_vp, encoding="utf-8-sig"))
            except Exception:
                _cfg = {}
            _mp = os.path.join(APP_DIR, "vision_module", "vision_assets", "best_640.onnx")
            det = YoloDetector(_mp, log=lambda m: None, config=_cfg)
            # ★ 安全护栏：如果用户已经连上窗口（面板已在跑），就别再占一份显存，
            #   直接把预热会话丢掉 —— 4GB 卡上两份会话可能吃紧。
            if getattr(self, "vision_panel", None) is not None:
                print("[INFO] 用户已连接，跳过预热剩余步骤")
                try:
                    det.close()
                except Exception:
                    pass
                return
            det.detect(_np.zeros((801, 1368, 3), _np.uint8))   # 触发选卡 + 会话加载
            try:
                det.close()
            except Exception:
                pass
            del det
            import gc as _gc
            _gc.collect()
            print("[INFO] 视觉识别预热完成（连接窗口会更快）")
        except Exception as e:
            print("[INFO] 视觉识别预热跳过：%s" % str(e)[:80])

    def _start_prewarm(self):
        """排一次后台预热（界面建好后调用）。"""
        if getattr(self, "_prewarm_started", False):
            return
        self._prewarm_started = True
        try:
            self.root.after(200, lambda: self._prewarm_vision())
        except Exception:
            import threading as _th
            _th.Thread(target=self._prewarm_vision, daemon=True).start()

    def _refresh_input_status_line(self):
        """刷新「当前: …」这一行 —— **完全跟随当前选中的输入方式（input_backend）**。

        ★ 这一行原来只在保存配置那条路上写一次（而且用的是 friendly_name()），
          下拉切换后从来没人刷新它，于是报的一直是别的模式的状态。
          现在每种模式都在这里按**当前选中的那个**出文案，0.5 秒轮询 + 选完立即
          刷新两条路都调它，不会再串台。
        ★ 全程**只读**：只读各后端现成的状态属性
          （driver_available / hardware_status() / hidbox_status() / net 连接状态），
          绝不探测、绝不创建任何设备。
        ★ 2026-10-17（用户要求）：虚拟 HID（WinUHid）那一套已整体删除。
        """
        lbl = getattr(self, "input_status_label", None)
        if lbl is None:
            return
        try:
            # 配对过程中的临时提示（"正在配对…"）优先；配对结束由 _on_pair_click 清掉，
            # 之后这一行就回到"当前选中的输入方式"。
            tip = getattr(self, "_input_status_tip", None)
            if tip:
                lbl.config(text=tip[0], fg=tip[1])
                return
            mode = self._input_status_mode()
            im = getattr(self.bot.kc, "_im", None)
            if im is None:
                lbl.config(text="当前，输入模块未加载，没有输入", fg=Theme.WARN)
                return
            if mode == "net":
                ok = False
                try:
                    ok = bool(im.net is not None and im.net.connected())
                except Exception:
                    ok = False
                if ok:
                    lbl.config(text="当前，双机已连接", fg=Theme.GOOD)
                else:
                    lbl.config(text="当前，双机未连接", fg=Theme.WARN)
                return
            if mode == "vnc":
                _ok = False
                try:
                    _ok = bool(getattr(im, "vnc", None) is not None
                               and getattr(im.vnc, "available", False))
                except Exception:
                    _ok = False
                if _ok:
                    lbl.config(text="当前，VNC 输入已连接（不需要盒子/驱动）", fg=Theme.GOOD)
                else:
                    lbl.config(text="当前，VNC 输入未连接：点「连接 VNC」后会自动连上", fg=Theme.WARN)
                return
            if mode == "esp32":
                ready, status = self._esp32_input_status(im)
                lbl.config(text="当前，" + status, fg=Theme.GOOD if ready else Theme.WARN)
                return
            if mode == "hardware":
                # ★ 2026-10-17：硬件级输入（盒子插在本机 USB）
                st = ""
                try:
                    st = str(im.hardware_status())
                except Exception:
                    st = "未连接"
                _drv = False
                try:
                    _drv = bool(im.driver_available)
                except Exception:
                    _drv = False
                if st.startswith("已连接"):
                    lbl.config(text="当前，硬件级输入已连接", fg=Theme.GOOD)
                elif _drv:
                    lbl.config(text="当前，未检测到盒子，可改用驱动输入", fg=Theme.ORANGE)
                else:
                    lbl.config(text="当前，未检测到盒子", fg=Theme.WARN)
                return
            if mode == "hidbox":
                st = ""
                try:
                    st = str(im.hidbox_status())
                except Exception:
                    st = "未连接"
                if st == "已连接":
                    lbl.config(text="当前，HID盒子已连接", fg=Theme.GOOD)
                else:
                    lbl.config(text="当前，HID盒子未连接", fg=Theme.WARN)
                return
            # 本机 · 驱动输入
            _drv = False
            try:
                _drv = bool(im.driver_available)
            except Exception:
                _drv = False
            if _drv:
                lbl.config(text="当前，驱动可用", fg=Theme.GOOD)
            else:
                lbl.config(text="当前，驱动不可用，请装驱动或改用硬件级输入", fg=Theme.WARN)
        except Exception:
            pass


    def _refresh_input_warn(self):
        """把"当前有没有输入能力"画到界面上（驱动没装必须一眼看见）。

        ★ 用户踩过的坑：驱动没装时脚本照跑不误，只是人物一动不动，
          界面上没有任何提示，很难查。这里在「输入方式」卡片里直接写明原因。
        ★ 这里只读状态、只画界面（不探测、不注入），可以随便调；
          真正"重新探测驱动还在不在"由 0.5 秒连接轮询里的 recheck_driver() 负责。
        ★ 2026-10-17（用户要求）：虚拟 HID 那一套已整体删除。
        """
        lbl = getattr(self, "input_warn_label", None)
        if lbl is None:
            return
        try:
            im = getattr(self.bot.kc, "_im", None)
            if im is None:
                lbl.config(text="❌ 输入模块未加载：脚本不会有任何输入", fg=Theme.WARN)
                return
            if im.mode == "net":
                if im.net is None:
                    lbl.config(text="⚠️ 双机未配对：现在不会发出任何输入", fg=Theme.WARN)
                elif not im.net.connected():
                    lbl.config(text="⚠️ 双机未连接：输入会排队等被控端", fg=Theme.ORANGE)
                else:
                    lbl.config(text="")
                return
            if im.mode == "esp32":
                ready, _status = self._esp32_input_status(im)
                lbl.config(text="" if ready else "等待 ESP32-S3 键鼠板就绪。", fg=Theme.WARN)
                return
            if im.mode == "hardware":
                # 硬件级输入：只走盒子，没插盒子就是"没有任何输入"（绝不偷偷回落驱动）
                st = ""
                try:
                    st = str(im.hardware_status())
                except Exception:
                    st = "未连接"
                if st.startswith("已连接"):
                    lbl.config(text="")
                else:
                    # ★ 2026-10-21：双机时盒子在游戏机那边，提示要跟着场景走
                    try:
                        _dual2 = (self._dm_frame_source_key() != "window")
                    except Exception:
                        _dual2 = False
                    try:
                        _remote2 = ("双头" in str(self.box_role_var.get()))
                    except Exception:
                        _remote2 = False
                    if not _dual2:
                        _tip = "请把盒子插到本机 USB（插上后会自动重连）。"
                    elif _remote2:
                        _tip = ("双头：主控端盒子要插在「脚本机」USB 上（现在没认到）；"
                                "被控端盒子插游戏机。")
                    else:
                        _tip = ("单头：盒子插在「游戏机」上，游戏机要开着「盒子中继」，"
                                "上面填游戏机 IP 后点「连接」。")
                    lbl.config(text=("❌ 键鼠盒子未连接：脚本不会有任何输入。%s %s"
                                     % (_tip, st.replace("未连接：", ""))), fg=Theme.WARN)
                return
            if im.mode == "vnc":
                _ok = False
                try:
                    _ok = bool(getattr(im, "vnc", None) is not None
                               and getattr(im.vnc, "available", False))
                except Exception:
                    _ok = False
                if _ok:
                    lbl.config(text="")
                else:
                    lbl.config(text="⚠️ VNC 输入还没连上：先点「连接 VNC」（画面通了键鼠也就通了）",
                               fg=Theme.ORANGE)
                return
            if im.mode == "hidbox":
                # 盒子模式：只走盒子，连不上就是"没有任何输入"（绝不偷偷回落驱动）
                st = ""
                try:
                    st = str(im.hidbox_status())
                except Exception:
                    st = "未连接"
                if st == "已连接":
                    lbl.config(text="")
                elif st == "未配置":
                    lbl.config(text="❌ HID 盒子未配置：脚本不会有任何输入，"
                                    "请填盒子 IP/端口后点「测试连接」", fg=Theme.WARN)
                else:
                    lbl.config(text="❌ HID 盒子未连接：脚本不会有任何输入（%s）"
                                    % st.replace("未连接：", ""), fg=Theme.WARN)
                return
            if im.mode == "auto":
                # 优先级模式：有盒子用盒子，没盒子用本机驱动
                if im.hidbox_available or im.driver_available:
                    lbl.config(text="")
                else:
                    lbl.config(text="盒子和驱动都不可用：选一个装/插上", fg=Theme.WARN)
                return
            if not im.driver_available:
                lbl.config(text="❌ 本机驱动未安装：脚本不会有任何输入。"
                                "装驱动，或插上硬件盒子后选「硬件级输入」", fg=Theme.WARN)
            else:
                lbl.config(text="")
        except Exception:
            pass


    def _update_src_label(self):
        """刷新底部「输入 / 画面」来源指示 —— 一眼看出实际走的是哪条路。"""
        self._refresh_input_warn()
        # 「当前: …」那一行跟当前选中的输入方式走（这个函数在多条路上都会被调到：
        #   建界面、切换输入方式、切换画面来源……）
        self._refresh_input_status_line()
        lbl = getattr(self, "lbl_src", None)
        if lbl is None:
            return
        # 输入（★ 2026-10-01 用户要求：只用文字、逗号、句号；并且要短，不然显示不全）
        i_ok = False
        try:
            im = getattr(self.bot.kc, "_im", None)
            if im is not None and im.mode == "net":
                if im.net is None:
                    itxt = "输入，双机未配置"
                elif im.net.connected():
                    itxt = "输入，双机已连接"
                    i_ok = True
                else:
                    itxt = "输入，双机未连接"
            elif im is not None and im.mode == "esp32":
                i_ok, status = self._esp32_input_status(im)
                itxt = "输入，" + status
            elif im is not None and im.mode == "hardware":
                # ★ 2026-10-17：硬件级输入（盒子插在本机 USB）
                # ★★ 2026-10-17（用户反馈：过测谎时这一行会从绿变红）：
                #   盒子是**独占**打开的 —— 过测谎期间主程序会把句柄主动让给
                #   跟随子进程（见 _lie_pass_spawn），这时读到的"未连接"是
                #   **正常交接**，不是故障。原来按故障报红，看着像坏了。
                if getattr(self, "_box_lent_out", False):
                    itxt = "输入，硬件级输入临时交给过测谎使用"
                    i_ok = True
                else:
                    try:
                        _hw = bool(im.hardware_available)
                    except Exception:
                        _hw = False
                    itxt = "输入，硬件级输入已连接" if _hw else "输入，硬件级输入未连接，没有输入"
                    i_ok = _hw
            elif im is not None and im.mode == "vnc":
                _ok = False
                try:
                    _ok = bool(getattr(im, "vnc", None) is not None
                               and getattr(im.vnc, "available", False))
                except Exception:
                    _ok = False
                itxt = "输入，VNC 已连接" if _ok else "输入，VNC 未连接"
                i_ok = _ok
            elif im is not None and im.mode == "hidbox":
                try:
                    _hb = bool(im.hidbox_available)
                except Exception:
                    _hb = False
                itxt = "输入，HID盒子已连接" if _hb else "输入，HID盒子未连接，没有输入"
                i_ok = _hb
            elif im is not None and im.mode == "auto":
                try:
                    _hb = bool(im.hidbox_available)
                except Exception:
                    _hb = False
                if _hb:
                    itxt = "输入，HID盒子已连接"
                    i_ok = True
                elif im.driver_available:
                    itxt = "输入，本机驱动"
                    i_ok = True
                else:
                    itxt = "输入，本机驱动不可用"
            elif im is not None:
                # 本机 · 驱动输入
                _drv = False
                try:
                    _drv = bool(im.driver_available)
                except Exception:
                    _drv = False
                if _drv:
                    itxt = "输入，驱动可用"
                    i_ok = True
                else:
                    itxt = "输入，驱动不可用，装驱动或改用硬件级输入"
            else:
                itxt = "输入，--"
        except Exception:
            itxt = "输入，--"
        state, picture = self._capture_status()
        ftxt = f"画面，{picture}"
        if state == "video":
            fps = self._frame_source.fps()
            if fps >= 1:
                ftxt += f" · {fps:.0f} 帧"
        color = Theme.GOOD if i_ok else Theme.WARN
        input_text = itxt
        if not i_ok and self._input_backend_value() == "esp32":
            input_text = "键鼠  ·  ESP32-S3 未就绪"
        try:
            lbl.config(text="%s\n%s" % (input_text, ftxt), fg=color)
        except Exception:
            pass
        # 连接页上的同一组信息也刷一遍
        try:
            if getattr(self, "dm_src_status", None) is not None:
                self._refresh_dm_status()
            if getattr(self, "_dm_input_status", None) is not None:
                self._dm_input_status.config(text="当前：" + itxt.replace("输入，", ""),
                                             fg=color)
            if getattr(self, "_dm_input_warn", None) is not None:
                _wl = getattr(self, "input_warn_label", None)
                self._dm_input_warn.config(text=(_wl.cget("text") if _wl is not None else ""))
        except Exception:
            pass

    # ================= 过测谎（komari_ld）：检测到测谎 -> 关YOLO/暂停/跟随/成功重启 =================
    def _lie_pass_preheat(self):
        """程序启动时**后台预热**过测谎定位器。

        ★ komari_ld 说明：TargetLocator() 要 1~3 秒（建 ONNX 会话 + DirectML），
          必须开机就建好；等弹窗才建就会"游戏开始了鼠标两秒后才动"。
        """
        if getattr(self, "_lie_pass_started", False):
            return
        self._lie_pass_started = True

        def _work():
            try:
                # ★ 一定要在**测谎弹窗出现之前**建好（弹窗只给 3 秒反应时间）
                _t_build0 = time.time()
                import sys as _s
                _lp = os.path.join(BASE_DIR, "lie_pass")
                if _lp not in _s.path:
                    _s.path.insert(0, _lp)
                from komari_ld.locator import TargetLocator
                # ★★★ 2026-10-14（用户要求：测谎零容错、必须最快）：
                #   **用 GPU**（DirectML）跑定位器 —— CPU 慢 4.6 倍（42ms/帧 = 24fps），
                #   而测谎只给 3 秒反应时间，帧率不够会大幅降低成功率。
                #   两个模型并存的问题按用户方案解决：**测谎一命中就先断掉怪物识别模型**，
                #   再让定位器开始推理（见 _lie_pass_begin：先 _lie_set_vision(False) 再起跟随）。
                #   若某台机器上 GPU 版不稳定，可在 config.json 设 lie_pass_use_gpu=false 退回 CPU。
                _use_gpu = bool(self.cfg.get("lie_pass_use_gpu", True))
                # ★★★ 2026-10-14（exe 实测 bug 修复）：**必须显式给模型路径** ——
                #   冻结版里 komari_ld 被编译进 exe，它自己算出来的 models/ 路径是错的，
                #   真实数据在解压目录的 lie_pass\models\（而且是加密的 .onnx.dat，
                #   由 shapes.py 自动识别同名的 .dat）。
                _mp = os.path.join(BASE_DIR, "lie_pass", "models", "best_rot.onnx")
                loc = TargetLocator(model_path=_mp, use_gpu=_use_gpu)
                try:
                    loc.warmup(3)
                except Exception:
                    pass
                # ★★★ 2026-10-14（用户实测反馈）：**这里不绑窗口** ——
                #   预热是在"点开始挂机"时做的，那时游戏/模拟器往往还没连上，
                #   绑了只会打一条"没找到窗口"的误导提示（用户看到的正是这条）。
                #   窗口改到**测谎真正发生的那一刻**再绑（见 _lie_pass_begin），
                #   并且**优先用主程序自己的抓屏**（和怪物识别模型同一套取帧）。
                self._lie_cap = None
                self._lie_loc = loc
                self.log("✅ [过测谎] 定位器已预热完成（komari_ld / best_rot.onnx，GPU=%s，耗时 %.1fs）"
                         % (_use_gpu, time.time() - _t_build0))
            except Exception as e:
                self._lie_loc = None
                self.log("⚠️ [过测谎] 定位器预热失败：%r（该功能将不可用）" % (e,))

        try:
            threading.Thread(target=_work, daemon=True, name="liepass-preheat").start()
        except Exception:
            pass

    # ---------- 测谎记录 ----------
    def _lie_log_path(self):
        return os.path.join(APP_DIR, "测谎记录.txt")

    def _lie_log_write(self, kind, detail=""):
        """追加一条测谎记录（触发 / 结果），并刷新界面上的"今天 N 次"。"""
        try:
            p = self._lie_log_path()
            new = not os.path.exists(p)
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            line = "[%s] %s%s\n" % (ts, kind, ("（%s）" % detail) if detail else "")
            with open(p, "a", encoding="utf-8") as f:
                if new:
                    f.write("==== 测谎记录（脚本自动生成，可以随手删）====\n")
                f.write(line)
                f.flush()
        except Exception as e:
            try:
                self.log("⚠️ 写测谎记录失败：%r" % (e,))
            except Exception:
                pass
        try:
            self._lie_log_refresh()
        except Exception:
            pass

    def _lie_log_stats(self):
        p = self._lie_log_path()
        today = time.strftime("%Y-%m-%d")
        cnt, last = 0, ""
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("===="):
                        continue
                    last = line
                    if line.startswith("[" + today) and "触发测谎" in line:
                        cnt += 1
        except Exception:
            pass
        return cnt, last

    def _lie_log_refresh(self):
        cnt, last = self._lie_log_stats()
        try:
            self.lie_rec_count.config(text="今天 %d 次" % cnt,
                                      fg=(Theme.WARN if cnt else Theme.TEXT2))
        except Exception:
            pass
        try:
            self.lie_rec_latest.config(text=("最新：" + last[:80]) if last else "最新：还没有记录")
        except Exception:
            pass

    def _open_lie_log(self):
        p = self._lie_log_path()
        if not os.path.exists(p):
            try:
                with open(p, "w", encoding="utf-8") as f:
                    f.write("==== 测谎记录（脚本自动生成，可以随手删）====\n（还没有触发过测谎）\n")
            except Exception:
                pass
        try:
            os.startfile(p)
        except Exception:
            try:
                import subprocess
                subprocess.Popen(["notepad.exe", p])
            except Exception:
                pass
        self.log("📄 已打开测谎记录：%s" % p)

    def _lie_pass_tick(self):
        """主线程每 tick 调一次：发现新的一次测谎命中就启动过测谎流程；在跑时查成功/超时。"""
        # 第一次 tick 时后台预热过测谎定位器（ONNX+DirectML 约 1~3 秒，别等弹窗才建）
        if not getattr(self, "_lie_pass_started", False):
            try:
                self._lie_pass_preheat()
            except Exception:
                pass
            # ★ 2026-10-14：开始挂机时检查客户区尺寸（只提醒，最多 3 条）
            try:
                self._check_client_resolution()
            except Exception:
                pass
        try:
            la = getattr(self, "_lie", None)
            if la is not None and la != "err":
                hits = int(getattr(la, "hits", 0) or 0)
                if hits != int(getattr(self, "_lie_hits_seen", 0) or 0):
                    self._lie_hits_seen = hits
                    # ★ 2026-10-18：每次新命中都记一条（测谎记录.txt）
                    try:
                        self._lie_log_write("触发测谎", "第 %d 次" % int(hits))
                        self._lie_rec_result_written = False
                    except Exception:
                        pass
                    if not getattr(self, "_lie_pass_on", False):
                        self._lie_pass_begin()
        except Exception:
            pass
        if getattr(self, "_lie_pass_on", False):
            self._lie_pass_check()
        # 跟随线程结束后的统计（线程里不打日志，这里打）
        _st = getattr(self, "_lie_worker_stat", None)
        if _st is not None and not getattr(self, "_lie_pass_on", False):
            self._lie_worker_stat = None
            try:
                self.log("🖱️ [过测谎] 跟随结束：共 %d 帧、定位成功 %d 帧" % (_st[0], _st[1]))
            except Exception:
                pass

    def _lie_pass_begin(self):
        """检测到测谎：关 YOLO 识别 -> 暂停脚本 -> reset -> 起跟随线程。"""
        if getattr(self, "_lie_pass_on", False) or getattr(self, "_lie_perm_stop", False):
            return
        # ★★★ 2026-10-14（用户要求）：自动过测谎选了"关" -> 检测到测谎**不调用**过测谎程序，
        #   （声音提醒照旧；如果客户自己有外部测谎程序，脚本就不插手、配合它）
        if not self._lie_pass_on_ui():
            self.log("ℹ️ [过测谎] 自动过测谎是「关」——本次不调用过测谎程序（留给外部程序）")
            try:
                self._lie_log_write("结果：未处理", "自动过测谎=关（留给外部程序）")
                self._lie_rec_result_written = True
            except Exception:
                pass
            return
        # ★★★ 2026-10-14（exe 实测 bug 修复）：**不再因为"主程序里没定位器"就放弃** ——
        #   真正跟目标的是**独立过测谎进程**（它自己加载模型）。主程序这里的 loc 只用于
        #   老的在进程内跟踪（已废弃），拿不到也不该拦路（之前就是这里让 exe 里一动不动）。
        loc = getattr(self, "_lie_loc", None)
        if loc is None:
            self.log("ℹ️ [过测谎] 主程序内定位器不可用（不影响）——交给独立进程跟踪")
        try:
            self._lie_state_apply("检测到测谎弹窗…", Theme.WARN, ttl=3.0)
        except Exception:
            pass
        self._lie_pass_on = True
        self._lie_manual_mode = False
        self._lie_last_result = ""
        # ★ 2026-10-19（用户要求）：双机时子进程按窗口标题抓屏 —— 先把「游戏窗口」开出来
        try:
            if self._dm_frame_source_key() != "window":
                _gv = getattr(self, "_game_view", None)
                _need = (_gv is None) or (not bool(getattr(_gv, "visible", True)))
                if _need:
                    self.log("🖥️ [过测谎] 双机模式：先打开「游戏窗口」（标题=%s）给子进程抓屏"
                             % (str(self.cfg.get("game_window_title", "") or "冒险岛怀旧服"),))
                    if _gv is not None:
                        try:
                            self._toggle_game_view()
                        except Exception:
                            pass
                    self._toggle_game_view()
                    time.sleep(0.35)
                else:
                    try:
                        _gv.show()
                    except Exception:
                        pass
        except Exception:
            pass
        self._lie_pass_t0 = time.monotonic()
        self._lie_pass_success = False
        self._lie_pass_fail_reason = ""
        try:
            self._lie_succ_seen0 = float(getattr(self._lie_alert_ref(), "_last_succ_score", 0.0) or 0.0)
        except Exception:
            self._lie_succ_seen0 = 0.0
        # ① 关掉怪物识别（预览窗的 YOLO 也一起关）
        try:
            self._lie_vision_prev = (bool(getattr(self, "_vision_user_on", True)),
                                     str(self.vision_enabled_var.get()))
            self._lie_set_vision(False)
            self.log("🔇 [过测谎] 已关闭怪物识别（YOLO）")
        except Exception as e:
            self.log("⚠️ [过测谎] 关闭识别失败：%r" % (e,))
        # ② 暂停脚本（只停 bot；测谎检测必须继续跑，成功弹窗还要靠它识别）
        try:
            self.bot.stop()
        except Exception:
            pass
        try:
            self.bot.kc.release_all()
        except Exception:
            pass
        # ②b 窗口**这时候**才绑（预热时游戏可能还没连上）
        try:
            self._lie_bind_capture()
        except Exception as _e:
            self.log("⚠️ [过测谎] 绑窗口异常：%r" % (_e,))
        # ③ 必须在倒计时开始之前 reset（否则会锁错图形 —— 用户反馈的"锁不到正中间"）
        try:
            if loc is not None:
                loc.reset()
        except Exception:
            pass
        self.log("⏸️ [过测谎] 脚本已暂停，启动独立过测谎进程（最多 20 秒）")
        # ★★★ 2026-10-14（用户拍板）：过测谎交给**它自己的进程**跑 ——
        #   项目自己的抓屏在独立进程里抓到的弹窗几何 (300,86)765x596 与模型完全吻合；
        #   在主程序进程里 DPI 感知被抢先设置 -> 抓到 (406,144)554x485 -> 模型乱跟。
        #   主程序只负责：启动它、盯它、成功就杀、20 秒没成功就永久停。
        try:
            self._lie_pass_spawn()
        except Exception as _e:
            self.log("❌ [过测谎] 启动独立进程失败：%r" % (_e,))
            self._lie_pass_end("独立进程启不来", False)

    def _is_frozen_app(self):
        """**可靠的"打包版"判定**（★ 2026-10-14 血泪教训）。

        之前用 sys.frozen 判断 —— 但 **Nuitka 根本不设置 sys.frozen**（已在
        Nuitka 源码里确认：sys.frozen 出现 0 次、__compiled__ 出现 18 次），
        所以打包版里恒为 False，代码走了"源码分支"，去磁盘找 lie_runner.py
        报"找不到 runner"（用户实测两次都是这个）。

        三个判据任一成立即认为是打包版，**最可靠的第三条**是：
        数据目录里根本没有 lie_runner.py 这个文件（代码被编译进 exe 了）。
        """
        try:
            if "__compiled__" in globals():
                return True
        except Exception:
            pass
        try:
            if getattr(sys, "frozen", False):
                return True
        except Exception:
            pass
        try:
            _p = os.path.join(BASE_DIR, "lie_pass", "lie_runner.py")
            return not os.path.exists(_p)
        except Exception:
            return False

    def _lie_pass_spawn(self):
        """启动独立过测谎子进程（同一个 exe / 源码都用 --lie-runner 进入）。"""
        import subprocess
        runner = os.path.join(BASE_DIR, "lie_pass", "lie_runner.py")
        # ★★★ 2026-10-14（用户实测 FileNotFoundError）：**不能用 sys.executable** ——
        #   Nuitka onefile 下它不指向真实的 exe，Popen 会报"系统找不到指定的文件"。
        #   Nuitka 的可靠字段是 __compiled__.original_argv0（其次是 sys.argv[0]）。
        _self = ""
        try:
            _c = globals().get("__compiled__")
            if _c is not None:
                _self = str(getattr(_c, "original_argv0", "") or "")
        except Exception:
            _self = ""
        # ★★★ 2026-10-14（源码实测 OSError 8 / WinError 193 的回归修复）：
        #   **绝对不能用 sys.argv[0] 当可执行文件** —— 源码运行时它是 ceshi_latest.py
        #   这个"脚本文件"，Popen 拿它执行会报"不是有效的 Win32 应用程序"(193)。
        #   源码运行的正确可执行文件就是 sys.executable（python.exe）。
        if (not _self) or (not os.path.exists(_self)):
            _self = sys.executable
        args = [_self]
        _frozen = self._is_frozen_app()
        if _frozen:
            # ★★★ 2026-10-14（用户 exe 实测 bug）：**冻结版绝不能检查/传递脚本路径** ——
            #   lie_runner.py 是被**编译进 exe** 的，磁盘上根本没有这个文件 ✗；
            #   之前这里 raise，用户看到的就是"启动独立进程失败：找不到 runner"。
            #   冻结版直接 [exe, "--lie-runner", ...]，由 exe 内部入口接管。
            pass
        else:
            if not os.path.exists(runner):
                raise RuntimeError("找不到 runner：%s" % runner)
            args.append(runner)          # 源码运行：python runner.py
        # ★ 2026-10-14（用户要求）：跟随移动按主程序当前的输入方式走
        try:
            _mode = str(getattr(getattr(getattr(self, "bot", None), "kc", None),
                                "_im", None).mode or "")
        except Exception:
            _mode = ""
        # ★★★ 2026-10-14（本机实测数据）：
        #   跟随移动方式可配：lie_pass_move_mode = "hid"（驱动/HID，平均误差 49.8px）
        #                                       "soft"（软件，平均误差 11.0px，准 4.5 倍）
        #   默认 hid（用户要求优先走驱动/HID，降低被检测风险）；觉得跟不准就在
        #   config.json 里改成 "soft"。
        # ★★★ 2026-10-14（用户要求）：跟随移动**按脚本自己的输入方式**走 ——
        #   用户用驱动挂机就用驱动，用硬件盒子挂机就用盒子（脚本本来就知道自己用哪个）。
        #   lie_pass_move_mode: "auto"（默认，跟随脚本）| "soft"（强制软件移动）
        # ★ 2026-10-15（用户要求：所有低级钩子全部删除，只保留 HID 和驱动）：
        #   跟随移动只有硬件一条路 —— lie_pass_move_mode=soft（软件移动）已失效，
        #   一律走脚本当前选中的输入通道（取不到就用 auto，由 InputManager 自动选）。
        if not _mode:
            _mode = "auto"
        _extra = ["--input-mode", _mode]
        # ★ 2026-10-17（用户问"崩溃后会不会留东西"）：把主程序 PID 告诉子进程，
        #   主程序崩了/被强杀时它能自己发现并退出 —— 否则会变成孤儿继续抓鼠标、
        #   还一直占着硬件盒子句柄，要跑满 --seconds 才停。
        try:
            _extra += ["--parent-pid", str(os.getpid())]
        except Exception:
            pass
        # GPU 优先（帧率门槛 18fps；CPU 只是备选）
        _gpu = bool(self.cfg.get("lie_pass_use_gpu", True))
        _extra += ["--use-gpu", "1" if _gpu else "0"]
        # ★★★ 2026-10-14（用户要求：加防逆向，挡爱好者即可）：
        #   启动令牌 —— 只有本程序算得出，别人直接跑 --lie-runner 会被拒。
        _runner_key = os.environ.get("HALCYON_LIE_RUNNER_KEY", "").encode("utf-8")
        try:
            if not _runner_key:
                raise ValueError("Missing optional runner key")
            import hmac as _hmac, hashlib as _hl
            _ts = int(time.time())
            _tok = _hmac.new(_runner_key, str(_ts).encode(),
                             _hl.sha256).hexdigest()
            _extra += ["--ts", str(_ts), "--token", _tok]
        except Exception:
            _ts = None
        # ★★★ 2026-10-17 防护加固：过测谎是**独立进程**，它自己也要解
        #   lie_pass\models\best_rot.onnx.dat。如果模型改成了"服务器密钥加密"
        #   （即开了 MAPLE_MODEL_KEY_ENFORCE），必须把密钥交给它，否则过测谎会坏。
        #   用父子共享口令 + 时间戳包一层，避免密钥明文出现在命令行里。
        #   ★ 只有**开了强制模式**才传：没开强制时模型还是内置密钥加密的，
        #     传了反而会让 runner 强制要服务器密钥。
        try:
            if _ts is not None:
                _mc_lr = _import_model_crypt()
                if _mc_lr.enforce_server_key() and _mc_lr.has_license_key():
                    _mktok = _mc_lr.wrap_key_for_child(
                        None, _runner_key, _ts)
                    if _mktok:
                        _extra += ["--mk", _mktok]
        except Exception:
            pass
        # ★★★ 2026-10-14：**显式把模型路径传给 runner**（冻结版里模型是数据文件，
        #   komari_ld 被编译进 exe，靠自己算路径不可靠；.dat 由 shapes.py 自动识别）
        try:
            _mp = os.path.join(BASE_DIR, "lie_pass", "models", "best_rot.onnx")
            _extra += ["--model", _mp]
        except Exception:
            pass
        # ★ 2026-10-18：90 秒判定 + 给子进程 95 秒；并把盒子角色/VNC 参数带过去
        try:
            _role2 = str(self.cfg.get("box_role", "local")).strip().lower()
            _extra += ["--box-role", "dual" if _role2 == "remote" else "single"]
            _extra += ["--box-res", str(self.cfg.get("box_target_res", "1366x768") or "1366x768")]
        except Exception:
            pass
        try:
            if str(self._input_backend_value()) == "vnc":
                _vh = ""
                try:
                    _vh = str(self.vnc_host_var.get() or "").strip()
                except Exception:
                    _vh = str(self.cfg.get("vnc_host", "") or "").strip()
                if _vh:
                    _extra += ["--vnc-host", _vh]
                    _extra += ["--vnc-port", str(int(self.cfg.get("vnc_port", 5900) or 5900))]
                    _extra += ["--vnc-pass", str(self.cfg.get("vnc_password", "") or "")]
        except Exception:
            pass
        argv = (args + ["--lie-runner", "--seconds", "95",
                        "--window", "冒险岛怀旧服"] + _extra)
        kw = {}
        try:
            kw["creationflags"] = 0x08000000      # CREATE_NO_WINDOW
        except Exception:
            pass
        _cwd = os.path.join(BASE_DIR, "lie_pass")
        if not os.path.isdir(_cwd):
            _cwd = None          # ★ 目录不存在就别传 cwd，否则 Popen 会 FileNotFoundError
        # ★★★ 2026-10-17 真机实测（硬件盒子）：盒子是**独占打开**的 —— 父进程
        #   持有时，子进程再 M_Open 只会拿到 INVALID_HANDLE_VALUE（实测），
        #   于是跟随进程一个指令都发不出去。所以用盒子时先把主程序的句柄
        #   **交出去**，runner 退出后（_lie_pass_kill）再拿回来。
        #   过测谎期间主程序本来就不该发输入，交出去没有副作用。
        try:
            if self._lie_pass_uses_box(_mode):
                _imc = getattr(getattr(self, "bot", None), "kc", None)
                _imc = getattr(_imc, "_im", None)
                _hwc = getattr(_imc, "hardware", None) if _imc is not None else None
                if _hwc is not None and getattr(_hwc, "available", False):
                    _hwc.close()
                    # ★ 标记"盒子借出去了"：状态行据此显示"临时交给过测谎"而不是报红
                    self._box_lent_out = True
                    self.log("🎮 [过测谎] 已把硬件级输入的盒子让给跟随进程")
        except Exception:
            pass
        try:
            self._lie_proc = subprocess.Popen(
                argv, cwd=_cwd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        except Exception:
            # 进程没起来 -> 盒子立刻拿回来，别让主程序一直空手
            self._lie_pass_take_box_back()
            raise
        self._lie_proc_stat = ""
        self._lie_proc_stat_shown = ""
        try:
            import queue as _q
            self._lie_proc_q = _q.Queue()
        except Exception:
            self._lie_proc_q = None
        if self._lie_proc_q is not None:
            try:
                threading.Thread(target=self._lie_pass_reader, args=(self._lie_proc,),
                                 daemon=True, name="liepass-reader").start()
            except Exception:
                pass
        self.log("🚀 [过测谎] 已启动独立进程（pid=%s，%s分支）"
                 % (getattr(self._lie_proc, "pid", "?"),
                    "打包版(直连 exe 入口)" if _frozen else "源码版(python + 脚本)"))

    def _lie_pass_uses_box(self, mode):
        """过测谎子进程会不会用硬件盒子？（决定要不要把盒子句柄让出去）"""
        try:
            m = str(mode or "").strip().lower()
            if m == "hardware":
                return True
            if m == "auto":
                _c = getattr(getattr(self, "bot", None), "kc", None)
                _c = getattr(_c, "_im", None)
                _b = getattr(_c, "active", None) if _c is not None else None
                return str(getattr(_b, "name", "")) == "hardware"
        except Exception:
            pass
        return False

    def _lie_pass_take_box_back(self):
        """跟随进程结束后，把硬件盒子句柄拿回主程序。

        ★ 2026-10-17：盒子是独占打开的（实测子进程 M_Open 会拿到
          INVALID_HANDLE_VALUE），所以 _lie_pass_spawn 前会主动 close()；
          这里无条件补一次重开（重复调用是安全的：状态一致就直接返回）。
        """
        # ★ 无论下面成功与否，先清掉"借出"标记（状态行立刻恢复正常显示）
        self._box_lent_out = False
        try:
            _imk = getattr(getattr(self, "bot", None), "kc", None)
            _imk = getattr(_imk, "_im", None)
            if _imk is not None and str(getattr(_imk, "mode", "")) == "hardware":
                if hasattr(_imk, "hardware_recheck"):
                    _imk.hardware_recheck(min_interval=0)
        except Exception:
            pass

    def _lie_pass_kill(self):
        """结束独立进程（成功 / 失败 / 用户停止都要调）。"""
        p = getattr(self, "_lie_proc", None)
        self._lie_proc = None
        if p is not None:
            try:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=2.0)
                    except Exception:
                        p.kill()
            except Exception:
                pass
        # 不管上面走到哪一步，都要把盒子拿回来（进程可能是启动失败/已经被杀）
        self._lie_pass_take_box_back()

    def _lie_pass_reader(self, proc):
        """后台线程：把子进程输出逐行塞进队列（**不能**在主 tick 里阻塞读）。"""
        try:
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                self._lie_proc_q.put(line.strip())
        except Exception:
            pass
        try:
            self._lie_proc_q.put(None)
        except Exception:
            pass

    def _lie_pass_drain(self):
        """在主 tick 里调：从队列取子进程输出（非阻塞），STAT 转日志。"""
        q = getattr(self, "_lie_proc_q", None)
        if q is None:
            return
        for _ in range(20):
            try:
                line = q.get_nowait()
            except Exception:
                break
            if line is None:
                continue
            if not line:
                continue
            if line.startswith("CAPKIND"):
                _k = line[8:].strip().lower()
                self.log("🧭 [过测谎] 采集方式 = %s"
                         % ("DXGI 加速" if _k == "dxgi" else "普通抓屏 mss（DXGI 不可用）"))
            elif line.startswith("LIE_RUNNER_START"):
                self._lie_runner_seen = True          # 内部标记，不打扰用户
            elif line.startswith("RESULT"):
                # ★ 2026-10-14（用户要求）：只给用户看"结果"
                self._lie_last_result = line
                self.log("🧭 [过测谎] %s" % line)
            else:
                st = line
                if st != getattr(self, "_lie_proc_stat_shown", ""):
                    self._lie_proc_stat_shown = st
                    self.log("🧭 [过测谎] %s" % st)

    def _lie_pass_on_ui(self):
        """「自动过测谎」开关是否为开。"""
        try:
            return str(self.lie_pass_var.get()) == "开"
        except Exception:
            try:
                return bool(self.cfg.get("lie_pass_enable", True))
            except Exception:
                return True

    def _lie_state(self, base=None):
        """状态文案：**只跟「自动过测谎」的设置相关**。

        ★★★ 2026-10-14（用户要求）：不再和播放声音、也不和测谎模块的运行状态
          （待机中/已响铃 N 次/监测中）挂钩 —— 那些全部去掉。
        """
        return "已开启，等待测谎" if self._lie_pass_on_ui() else "已关闭"

    def _lie_state_apply(self, base=None, color=None, ttl=6.0):
        """刷新状态栏（唯一入口）。

        · 不带参数：显示"临时状态（未过期）"，没有临时状态就显示开关状态
          —— 开 = 绿色「已开启，等待测谎」 / 关 = 红色「已关闭」
        · 带 base：登记一个临时状态（如「⏸ 测谎中…」「已恢复挂机」），
          **过了 ttl 秒自动回到"等待测谎/已关闭"** —— 用户要求：已恢复挂机之后
          要能自己换回"等待测谎"。
        """
        try:
            on = self._lie_pass_on_ui()
            if base:
                self._lie_status_tmp = (str(base), time.monotonic() + float(ttl or 6.0),
                                        color or Theme.WARN)
            tmp = getattr(self, "_lie_status_tmp", None)
            if self.cfg.get("international_alert_enabled"):
                txt, fg = "当前使用本地报警，弹窗由你手动处理", Theme.TEXT2
            elif tmp and time.monotonic() < float(tmp[1]):
                txt, fg = tmp[0], tmp[2]
            else:
                self._lie_status_tmp = None
                txt = "已开启，等待测谎" if on else "已关闭"
                fg = Theme.GOOD if on else "#FF5252"
            self.lie_status_lbl.config(text=("状态: " + txt), fg=fg)
        except Exception:
            pass

    def _lie_alert_ref(self):
        try:
            return None if self._lie == "err" else self._lie
        except Exception:
            return None

    def _lie_prep_frame(self, img):
        """把一帧**标定**成模型期望的几何：弹窗缩放到 BORDER=(300,85,765,597)。

        ★★★ 2026-10-14（本机实测根因，已用真帧验证）：
          模型内部按固定几何找跟随区（BORDER 300,85,765,597 / CONTENT 307,117,750,500），
          而这台模拟器上弹窗实际在 **(406,144) 554x485** —— 位置和大小都对不上，
          于是模型在错误区域里找目标 -> 输出乱坐标 -> 鼠标"到处乱走"
          （locate_full 实测：ok=False conf=0.0 roi=[0,0]）。
          做法：只把**弹窗那块**等比缩放到模型期望的位置/大小，其余涂黑；
          _lie_map 记下 (sx, sy, bx, by)，移动鼠标前用它把坐标反算回真实客户区。
        """
        try:
            import numpy as _np, cv2 as _cv
            if img is None:
                return None
            h, w = img.shape[:2]
            if (w, h) != (1366, 768):
                img = _cv.resize(img, (1366, 768), interpolation=_cv.INTER_AREA)
            if getattr(self, "_lie_map", None):
                return self._lie_apply_map(img)      # 已标定过：直接套用（省检测开销）
            try:
                hsv = _cv.cvtColor(img, _cv.COLOR_BGR2HSV)
                m = ((hsv[..., 2] > 200) & (hsv[..., 1] < 40)).astype(_np.uint8)
                m = _cv.morphologyEx(m, _cv.MORPH_CLOSE, _np.ones((15, 15), _np.uint8),
                                     iterations=2)
                n, _lab, st, _c = _cv.connectedComponentsWithStats(m, 8)
                cand = [tuple(int(t) for t in st[i]) for i in range(1, n) if st[i][4] > 40000]
                if cand:
                    bx, by, bw, bh, _a = max(cand, key=lambda t: t[4])
                    if 200 <= bw <= 1200 and 150 <= bh <= 1100:
                        self._lie_map = (765.0 / float(bw), 597.0 / float(bh), bx, by)
                        self._lie_cal_info = ("弹窗实际 %dx%d@(%d,%d) -> 标定到 (300,85) 765x597"
                                              % (bw, bh, bx, by))
                        return self._lie_apply_map(img)
            except Exception:
                pass
            return img
        except Exception:
            return img

    def _lie_apply_map(self, img):
        """按已算好的 _lie_map 把弹窗区域缩放贴到模型期望位置（其余涂黑）。"""
        try:
            import numpy as _np, cv2 as _cv
            sx, sy, bx, by = self._lie_map
            bw = int(round(765.0 / sx)); bh = int(round(597.0 / sy))
            region = img[by:by + bh, bx:bx + bw]
            if region.size == 0:
                return img
            warped = _cv.resize(region, (765, 597), interpolation=_cv.INTER_CUBIC)
            canvas = _np.zeros((768, 1366, 3), _np.uint8)
            canvas[85:85 + 597, 300:300 + 765] = warped
            return canvas
        except Exception:
            return img

    def _lie_bind_capture(self):
        """测谎发生时再绑窗口抓屏（预热时不绑）。返回是否绑上。"""
        try:
            from komari_ld.capture import ScreenCapturer, find_window_ex
            _w = find_window_ex("冒险岛怀旧服", 0)
            if _w:
                # ★★★ 2026-10-14（本机实测决定性证据）：
                #   项目自己的抓屏抓到的弹窗是 (300,86) 765x596 —— 和模型期望的
                #   BORDER (300,85,765,597) 完全吻合；而主程序抓帧抓到的是
                #   (406,144) 554x485 —— 几何对不上，所以模型一直在错误区域找目标。
                #   结论：**过测谎必须用项目自己的抓屏**（topmost + raise_window +
                #   resize_client 这套是它校准过的），不能用主程序的帧。
                self._lie_cap = ScreenCapturer(_w[0], topmost=True)
                try:
                    self._lie_cap.raise_window()
                except Exception:
                    pass
                try:
                    from komari_ld.geometry import CANVAS_WH as _CW
                    if self._lie_cap.client_wh() != _CW:
                        self._lie_cap.resize_client(*_CW)
                        time.sleep(0.3)
                except Exception:
                    pass
                try:
                    _dx, _dy = self._lie_cap.window_client_delta()
                    self._lie_loc.set_window_client_delta(_dx, _dy)
                except Exception:
                    pass
                self.log("✅ [过测谎] 已绑定项目抓屏（hwnd=%s，客户区=%s，原点=%s）"
                         % (_w[0], getattr(self._lie_cap, "client_wh", lambda: "?")(),
                            getattr(self._lie_cap, "client_origin", lambda: "?")()))
                return True
        except Exception as e:
            self.log("⚠️ [过测谎] 绑定窗口抓屏失败：%r（改用主程序抓屏）" % (e,))
        self._lie_cap = None
        self.log("ℹ️ [过测谎] 用主程序抓屏给模型（和怪物识别同一套取帧）")
        return False

    def _lie_move_to_client(self, cx, cy):
        """客户区坐标 -> 屏幕坐标，再用**主程序自己的输入后端**移动鼠标。

        ★ 坐标是"标定后空间"里的，先按 _lie_map 反变换回真实客户区坐标。
        """
        try:
            _mp = getattr(self, "_lie_map", None)
            if _mp:
                _sx, _sy, _bx, _by = _mp
                cx = _bx + (float(cx) - 300.0) / _sx
                cy = _by + (float(cy) - 85.0) / _sy
        except Exception:
            pass
        try:
            import win32gui, win32api
            hwnd = int(getattr(self, "hwnd", 0) or 0)
            ox, oy, cw, ch = 0, 0, 1366, 768
            if hwnd and win32gui.IsWindow(hwnd):
                ox, oy = win32gui.ClientToScreen(hwnd, (0, 0))
                cw, ch = win32gui.GetClientRect(hwnd)[2], win32gui.GetClientRect(hwnd)[3]
            sx = int(ox + float(cx) * (float(cw) / 1366.0))
            sy = int(oy + float(cy) * (float(ch) / 768.0))
            px, py = win32api.GetCursorPos()
            dx, dy = sx - int(px), sy - int(py)
            # ★★★ 2026-10-14（安全兜底）：单次位移过大（>300px）说明坐标不可信，
            #   宁可不移，也不要把指针甩到屏幕角落（实测过一次，指针撞四角）。
            if abs(dx) > 300 or abs(dy) > 300:
                self._lie_big_delta = int(getattr(self, "_lie_big_delta", 0)) + 1
                return
            if dx or dy:
                self.bot.kc.mouse_move_rel(int(dx), int(dy))
        except Exception:
            pass

    def _lie_pass_worker(self):
        """跟随线程：**最高帧率**跑 locate -> 移鼠标（用户要求：测谎零容错）。

        ★ 2026-10-14（用户要求）：
          · **不 sleep**：整个循环只有抓帧 + 推理 + 移鼠标，能跑多快跑多快
            （GPU 推理约 9ms/帧 -> 理论 100fps）；
          · 帧已是 1366x768 就不缩放（省一次 resize）；
          · 不在线程里打日志（Tk 只能主线程）；统计记在属性上，由主 tick 打印；
          · 整段包 try/except，异常只结束跟随，不炸进程。
        """
        loc = getattr(self, "_lie_loc", None)
        cap = getattr(self, "_lie_cap", None)
        n_all = n_ok = 0
        _t0 = time.monotonic()
        _t_last = _t0
        try:
            while getattr(self, "_lie_pass_on", False):
                if time.monotonic() - float(getattr(self, "_lie_pass_t0", 0.0)) > 22.0:
                    break      # ★ 2026-10-14：测谎全程约 20 秒，超了就没意义
                img = None
                try:
                    if cap is not None:
                        img = cap.grab_client()
                except Exception:
                    img = None
                if img is None:
                    # ★★★ 2026-10-14（本机实测）：**绝不能退回主程序的帧** ——
                    #   两者渲染几何不同（项目帧弹窗 (300,86)765x596 ✓ 与模型吻合；
                    #   主程序帧 (406,144)554x485 ✗），用主程序的帧模型就会乱跟。
                    #   抓不到就尝试重新绑一次窗口，仍然不行就跳过这帧。
                    try:
                        if not getattr(self, "_lie_cap_retried", False):
                            self._lie_cap_retried = True
                            self._lie_bind_capture()
                            cap = getattr(self, "_lie_cap", None)
                    except Exception:
                        pass
                    if img is None:
                        continue
                if img is None:
                    continue
                img = self._lie_prep_frame(img)    # ★ 只留弹窗区域（其余涂黑）
                p = None
                try:
                    p = loc.locate(img, space="client")
                except Exception:
                    p = None
                n_all += 1
                if p:
                    _x, _y = int(p[0]), int(p[1])
                    # ★★★ 2026-10-14（安全校验，本机实测"鼠标到处乱走"后加的）：
                    #   只接受**客户区范围内**的坐标；模型偶尔会给出离谱值，
                    #   直接移鼠标就会把指针甩到屏幕四角。
                    if 0 <= _x <= 1366 and 0 <= _y <= 768:
                        n_ok += 1
                        try:
                            self._lie_move_to_client(_x, _y)
                        except Exception:
                            pass
                    else:
                        self._lie_bad_pos = int(getattr(self, "_lie_bad_pos", 0)) + 1
                # 每 0.5 秒把 fps 记下来（供主 tick 打印），但**不 sleep**
                _now = time.monotonic()
                if _now - _t_last >= 0.5:
                    self._lie_fps = n_all / max(0.001, _now - _t0)
                    _t_last = _now
        except Exception as _e:
            self._lie_worker_err = repr(_e)
        finally:
            _dt = max(0.001, time.monotonic() - _t0)
            self._lie_worker_stat = (n_all, n_ok, n_all / _dt)

    def _lie_pass_check(self):
        """在跑过测谎时：读子进程输出 / 查成功弹窗 / 20 秒超时。"""
        self._lie_pass_drain()
        p = getattr(self, "_lie_proc", None)
        # 子进程自己结束了（超时/失败）-> 按失败处理
        if p is not None:
            try:
                rc = p.poll()
            except Exception:
                rc = None
            if rc is not None:
                _last = str(getattr(self, "_lie_last_result", "") or "")
                self._lie_pass_kill()
                if "USER_MANUAL" in _last:
                    # ★★★ 2026-10-14（用户要求）：检测到真人动鼠标 -> **让位**，
                    #   让用户自己手动过测谎：不算失败、不永久停止脚本，
                    #   继续等成功弹窗（成功照旧恢复并重启；60 秒还没成功才按失败处理）。
                    self.log("🖐️ [过测谎] 检测到真人操作鼠标——自动过测谎已让位，"
                             "请你手动完成这次测谎（脚本继续盯着成功弹窗）")
                    self._lie_pass_t0 = time.monotonic() - 0.0
                    self._lie_manual_deadline = time.monotonic() + 90.0
                    self._lie_manual_mode = True
                    return
                self._lie_pass_end("过测谎进程退出（code=%s）" % rc, False)
                return
        la = self._lie_alert_ref()
        # 成功：成功弹窗识别分变化（脚本原本就会去点它的确认按钮）
        try:
            cur = float(getattr(la, "_last_succ_score", 0.0) or 0.0)
            if cur >= 0.80 and cur != float(getattr(self, "_lie_succ_seen0", 0.0)):
                self._lie_pass_end("检测到测谎成功弹窗", True)
                return
        except Exception:
            pass
        # 失败：从识别到测谎算起 20 秒还没有成功弹窗
        try:
            if getattr(self, "_lie_manual_mode", False):
                if time.monotonic() > float(getattr(self, "_lie_manual_deadline", 0.0)):
                    self._lie_pass_end("让位后 90 秒内没有出现测谎成功弹窗", False)
            elif time.monotonic() - float(getattr(self, "_lie_pass_t0", 0.0)) > 90.0:
                self._lie_pass_end("90 秒内没有出现测谎成功弹窗", False)
        except Exception:
            pass

    def _lie_pass_end(self, why, ok):
        """收尾：关跟随 -> 还原识别开关 -> 成功就重启脚本 / 失败就永久停止。"""
        if not getattr(self, "_lie_pass_on", False):
            return
        self._lie_pass_on = False
        # ★ 2026-10-18：失败后状态不再卡在"测谎中"（用户反馈）
        self._lie_paused = False
        try:
            self._lie_log_write("结果：%s" % ("成功" if ok else "失败"), why)
            self._lie_rec_result_written = True
        except Exception:
            pass
        try:
            self._lie_state_apply(("✅ 测谎成功（已恢复挂机）" if ok
                                   else "❌ 测谎失败（已停止，点「开始」可继续）"),
                                  (Theme.GOOD if ok else Theme.WARN), ttl=8.0)
        except Exception:
            pass
        try:
            self._lie_pass_kill()        # ★ 无论如何都要把独立进程收掉
        except Exception:
            pass
        # 子进程把游戏窗口设成 TOPMOST，退出后取消
        try:
            _h = int(getattr(self, "game_view_hwnd", 0) or 0)
            if _h:
                import ctypes as _ct
                _ct.windll.user32.SetWindowPos(_ct.c_void_p(_h), _ct.c_void_p(-2),
                                               0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
        except Exception:
            pass
        if ok:
            self.log("✅ [过测谎] 成功（%s）—— 重新开始挂机" % why)
            try:
                _prev_on, _prev_s = getattr(self, "_lie_vision_prev", (True, "开"))
                if _prev_on:
                    self._lie_set_vision(True)
                    self.log("🔊 [过测谎] 已恢复怪物识别（YOLO）")
            except Exception:
                pass
            try:
                self._start(_silent=True)
                self.log("▶️ [过测谎] 脚本已重新启动")
            except Exception as e:
                self.log("⚠️ [过测谎] 重新启动失败：%r" % (e,))
        else:
            self._lie_perm_stop = True
            self.log("❌ [过测谎] 失败（%s）—— **永久停止脚本运行**（需要人工重新点开始）" % why)
            try:
                self._stop()
            except Exception:
                pass
            try:
                self.log("🛑 [过测谎] 已永久停止：本次会话不会再自动启动（防反复失败）")
            except Exception:
                pass

    def _boost_performance(self):
        """★ 2026-10-14（用户要求）：用脚本时**自动拉满性能**，不用用户手动设。

        做四件事（全部 try 包住，拿不到权限就静默跳过，绝不影响主流程）：
          ① 本进程优先级 -> 高于正常（不设"高"，免得抢游戏）
          ② 电源计划 -> 高性能（记下原来的，退出时还原）
          ③ PCIe 链接状态电源管理 -> 关闭（显卡供电/链路不省电）
          ④ NVIDIA 持久模式（有 nvidia-smi 才开；需要管理员，失败就跳过）
        日志只打一条，避免打扰用户。

        注：NVIDIA 驱动里的"电源管理模式=最高性能"属于驱动级设置（NVAPI/注册表），
        脚本不硬改（改坏了用户其他程序也跟着变）—— 这里用"电源计划 + PCIe 不省电"
        达到同样效果，并在日志里提示用户可手动设。
        """
        msgs = []
        # ① 进程优先级
        try:
            import ctypes
            ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
            k32 = ctypes.windll.kernel32
            # ★ 必须声明类型：GetCurrentProcess 返回 64 位伪句柄，
            #   不声明的话 ctypes 默认按 32 位 int 截断 -> SetPriorityClass 失败（本机实测返回 0）
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            k32.SetPriorityClass.restype = ctypes.c_int
            if k32.SetPriorityClass(k32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS):
                msgs.append("进程优先级=高于正常")
        except Exception:
            pass
        # ②③ 电源计划 + PCIe
        # ★★★ 2026-10-14（用户实测反馈：**屏幕亮度被调亮了** ✗）：
        #   原因就是这里 —— 执行 powercfg /setactive 会**连显示亮度一起按计划重新应用**
        #   （"自适应亮度/亮度值"那几项），而且**每次启动都会执行**。
        #   现在改成：**默认完全不动电源计划**（零副作用）；只有用户在 config.json 里
        #   显式打开 boost_power_plan=true 才动，而且会**先记下亮度、切完写回去**保住亮度。
        try:
            _do_plan = bool(self.cfg.get("boost_power_plan", False))
        except Exception:
            _do_plan = False
        if not _do_plan:
            pass    # 默认不动：绝不碰用户的亮度/电源设置
        else:
            try:
                import subprocess as _sp
                _NO_WIN = 0x08000000
                _HP = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"      # 高性能方案 GUID

                def _q(_args):
                    _r = _sp.run(["powercfg"] + _args, capture_output=True, timeout=6,
                                 creationflags=_NO_WIN)
                    return (_r.stdout or b"").decode("gbk", errors="replace")

                _txt = _q(["/getactivescheme"])
                import re as _re
                _m = _re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27})", _txt)
                self._powercfg_orig = _m.group(1) if _m else None
                # ★ 先读出当前"显示亮度"，切完写回去 —— 免得又把用户屏幕调亮
                _br = None
                try:
                    _bt = _q(["/q", "SCHEME_CURRENT", "SUB_VIDEO", "VIDEOBRIGHTNESS"])
                    _bm = _re.search(r"(?:当前交流电源设置索引|Current AC Power Setting Index)\s*:\s*(0x[0-9a-fA-F]+)",
                                     _bt)
                    if _bm:
                        _br = _bm.group(1)
                except Exception:
                    _br = None
                if _HP not in _txt.lower():
                    _sp.run(["powercfg", "/setactive", _HP], capture_output=True,
                            timeout=6, creationflags=_NO_WIN)
                    msgs.append("电源计划=高性能")
                    try:
                        _sp.run(["powercfg", "/setacvalueindex", "SCHEME_CURRENT",
                                 "SUB_PCIEXPRESS", "ASPM", "0"], capture_output=True,
                                timeout=6, creationflags=_NO_WIN)
                        if _br:
                            _sp.run(["powercfg", "/setacvalueindex", "SCHEME_CURRENT",
                                     "SUB_VIDEO", "VIDEOBRIGHTNESS", _br],
                                    capture_output=True, timeout=6, creationflags=_NO_WIN)
                            msgs.append("亮度已保住")
                        _sp.run(["powercfg", "/setactive", "SCHEME_CURRENT"], capture_output=True,
                                timeout=6, creationflags=_NO_WIN)
                        msgs.append("PCIe省电=关")
                    except Exception:
                        pass
                else:
                    msgs.append("电源计划=已高性能")
            except Exception:
                pass
        # ④ NVIDIA 持久模式
        try:
            import shutil as _sh, subprocess as _sp2
            if _sh.which("nvidia-smi"):
                _sp2.run(["nvidia-smi", "-pm", "1"], capture_output=True, timeout=6,
                         creationflags=0x08000000)
                msgs.append("N卡持久模式=开")
        except Exception:
            pass
        try:
            self.log("⚡ 已拉满性能：" + ("、".join(msgs) if msgs
                     else "本机无需调整（若仍卡，可手动把显卡电源模式设为「最高性能」）"))
        except Exception:
            pass

    def _restore_performance(self):
        """退出时把电源计划还原回用户原来的（只还原脚本改过的那一项）。"""
        try:
            import subprocess as _sp
            _orig = getattr(self, "_powercfg_orig", None)
            if _orig:
                _sp.run(["powercfg", "/setactive", _orig], capture_output=True, timeout=6,
                        creationflags=0x08000000)
        except Exception:
            pass

    # ================= 定时清内存（★ 2026-10-14 用户要求）=================
    # 成熟做法（已查证）：
    #   · 只清"工作集(working set)"；**绝不清"待机列表/文件缓存"**。
    #   · ★★★ 2026-10-15（用户要求：只清脚本自己，绝对不碰游戏）：
    #     本功能**只清理脚本进程自己**（Python 垃圾回收 + 自身工作集裁剪）。
    #     原来那段"游戏进程占用 >=1200MB 就裁它工作集"的代码已**整块删除** ——
    #     外部程序跨进程 OpenProcess + EmptyWorkingSet 游戏是反作弊敏感行为。
    #   · 其他进程（含游戏）一律不碰，并在代码层面用 pid 校验兜住。
    def _proc_ws_mb(self, pid):
        """读某进程的工作集大小（MB）。失败返回 -1。

        ★ 2026-10-15（用户要求：绝对不碰游戏）：只允许读**脚本自己**的进程；
          别的 pid 一律直接拒绝，从代码层面堵死"碰游戏进程"的可能。
        """
        try:
            import ctypes
            import os as _os
            from ctypes import wintypes
            if int(pid) != int(_os.getpid()):
                return -1.0

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            k32 = ctypes.windll.kernel32
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            _h = k32.OpenProcess(0x0400 | 0x0100, False, int(pid))     # QUERY_INFORMATION|SET_QUOTA
            if not _h:
                return -1.0
            _pmc = _PMC(); _pmc.cb = ctypes.sizeof(_PMC)
            _ok = psapi.GetProcessMemoryInfo(_h, ctypes.byref(_pmc), _pmc.cb)
            _mb = (_pmc.WorkingSetSize / 1048576.0) if _ok else -1.0
            k32.CloseHandle(_h)
            return _mb
        except Exception:
            return -1.0

    def _empty_ws(self, pid):
        """裁剪某进程的工作集。返回 (是否成功, 裁剪前MB)。

        ★ 2026-10-15（用户要求：绝对不碰游戏）：只允许裁**脚本自己**的进程；
          别的 pid 一律直接拒绝，从代码层面堵死"碰游戏进程"的可能。
        """
        try:
            import ctypes
            import os as _os
            from ctypes import wintypes
            if int(pid) != int(_os.getpid()):
                return False, -1.0
            k32 = ctypes.windll.kernel32
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            _before = self._proc_ws_mb(pid)
            _h = k32.OpenProcess(0x0400 | 0x0100, False, int(pid))
            if not _h:
                return False, _before
            _ok = bool(psapi.EmptyWorkingSet(_h))
            k32.CloseHandle(_h)
            return _ok, _before
        except Exception:
            return False, -1.0

    def _mem_clean_once(self):
        """执行一次内存清理（每 10 分钟一次）。日志只打一条。"""
        parts = []
        # ① 脚本自己的 Python 垃圾
        try:
            import gc
            gc.collect()
        except Exception:
            pass
        # ② 脚本自己的工作集
        try:
            import os as _os
            _ok, _b = self._empty_ws(_os.getpid())
            if _ok and _b > 0:
                _a = self._proc_ws_mb(_os.getpid())
                if _a > 0 and _a < _b:
                    parts.append("脚本 -%.0fMB" % (_b - _a))
        except Exception:
            pass
        # ③ 游戏进程：**绝对不碰**（整块已删除）。
        #   ★★★ 2026-10-15（用户要求：只清脚本自己的缓存，绝对不碰游戏）：
        #     原代码会对游戏进程做 OpenProcess(QUERY_INFORMATION|SET_QUOTA) +
        #     EmptyWorkingSet —— 外部程序跨进程操作游戏，反作弊会关注；
        #     而且清完游戏要缺页重载、反而更卡。
        #     现在这里只清脚本自己（①②）；配合 _proc_ws_mb / _empty_ws 里的
        #     "pid 必须是本进程"校验，全脚本没有任何一条路能碰到游戏进程。
        try:
            if parts:
                self.log("🧹 定时清内存：" + "、".join(parts))
            elif getattr(self, "_mem_clean_verbose", False):
                self.log("🧹 定时清内存：本次无需清理")
        except Exception:
            pass

    def _mem_clean_tick(self):
        """主 tick 调：到点（默认 10 分钟）执行一次。"""
        try:
            _mins = float(self.cfg.get("mem_clean_min", 10) or 0)
            if _mins <= 0:
                return                      # 0 = 关闭
            _now = time.monotonic()
            if getattr(self, "_mem_clean_t", None) is None:
                self._mem_clean_t = _now    # 启动后先等一个周期，别一开机就清
                return
            if _now - self._mem_clean_t >= _mins * 60.0:
                # ★★★ 2026-10-14（用户要求）：**测谎期间绝不执行** ——
                #   清内存会让游戏瞬间卡一下，而测谎是零容错的（帧率/反应一掉就可能失败）。
                #   注意：跳过时**不更新时间戳**，所以测谎一结束的下一个 tick 就会补上，
                #   不会白白错过一轮。
                if (getattr(self, "_lie_pass_on", False)
                        or getattr(self, "_lie_manual_mode", False)):
                    return
                self._mem_clean_t = _now
                self._mem_clean_once()
        except Exception:
            pass

    def _clean_stale_temp(self):
        """启动时扫一遍：清掉**本程序遗留**的临时解压目录 / 临时日志。

        ★ 2026-10-14（用户反馈"C盘越来越小"）：打包版是 Nuitka onefile，每次启动
          都要把约 200MB 解到临时目录。正常退出会自动删；但被任务管理器强杀/崩溃
          时会留下 ✗ -> 越积越多。
        ★ 2026-10-17（用户要求：不要在电脑上留残留）：实现搬到模块级
          clean_temp_footprint()，启动和**退出**共用同一套（退出也要扫一次）。
          卡密缓存 / 配置 / 玩家快照 / 背身截图一律不碰（长期使用要留的东西）。
        """
        try:
            _n, _freed = clean_temp_footprint()
            if _n:
                self.log("🧹 已清理本程序遗留的临时残留：%d 项、约 %.0f MB（磁盘空间已还回）"
                         % (_n, _freed / 1048576.0))
        except Exception:
            pass

    def _cap_data_dirs(self):
        """按体积清理历史运行数据，保留角色标定。"""
        try:
            _cap = int(self.cfg.get("data_cap_mb", 300) or 0)
            if _cap <= 0:
                return
            _base = globals().get("BASE_DIR") or os.path.dirname(os.path.abspath(__file__))
            _data = os.path.join(_base, "_data")
            _files = []
            for _root, _dirs, _names in os.walk(_data):
                if _root == _data:
                    _dirs[:] = [name for name in _dirs
                                if name.casefold() not in {"maple_xfeat_templates", "standalone_role_templates"}]
                for _name in _names:
                    _path = os.path.join(_root, _name)
                    try:
                        _files.append((os.path.getmtime(_path), os.path.getsize(_path), _path))
                    except OSError:
                        continue
            _total = sum(item[1] for item in _files)
            _limit = _cap * 1048576
            _removed = 0
            _freed = 0
            for _, _size, _path in sorted(_files):
                if _total <= _limit:
                    break
                try:
                    os.remove(_path)
                except OSError:
                    continue
                _total -= _size
                _removed += 1
                _freed += _size
            if _removed:
                self.log("🧹 已清理脚本历史数据：%d 个文件、约 %.1f MB"
                         % (_removed, _freed / 1048576.0))
        except Exception:
            pass

    def _check_client_resolution(self):
        """检查客户区尺寸（★ 2026-10-14 用户要求：只提醒、**不自动改**，最多 3 条）。

        为什么用"实际抓到的那一帧"判断（保证准确）：
          · mss 抓的是**物理像素**，所以这一帧的宽高**正好等于模型真正看到的画面尺寸**；
          · 比 GetClientRect 更可靠 —— 后者在"进程 DPI 感知"不同时会被 Windows 虚拟化，
            在 125% 缩放机器上会误报（比如把 1366x768 报成 1093x614）。
        双机（远程画面源）模式不检查：那时画面不是本机窗口，检查没有意义。
        """
        try:
            if getattr(self, "_frame_source", None) is not None:
                return
            try:
                _f = self.dot.cap.client(self.hwnd, normalize=False)
            except Exception:
                _f = None
            if _f is None:
                return
            _h, _w = _f.shape[:2]
            # ★ 先判尺寸、再判"是否已提醒满 3 条" —— 否则一旦满 3 条就直接 return，
            #   以后恢复正确也不会重置，修好后再出问题就不再提醒了（本机实测踩到）。
            if (int(_w), int(_h)) == (1366, 768):
                self._res_warn_shown = 0          # 恢复正确了就重置，便于下次再提醒
                return
            if int(getattr(self, "_res_warn_shown", 0)) >= 3:
                return
            self._res_warn_shown = int(getattr(self, "_res_warn_shown", 0)) + 1
            self.log("⚠️ 脚本只支持系统分辨率1920X1080分辨率下，"
                     "游戏内窗口选择1366X768分辨率运行！（当前检测到 %dx%d）" % (_w, _h))
        except Exception:
            pass

    def _net_pair(self):
        """自动发现被控端并配对（后台线程跑，别卡住界面）。"""
        try:
            from input_driver.input_manager import label_of
        except Exception:
            label_of = lambda m: m          # noqa: E731
        code = (self.net_code_var.get() or "").strip()
        if not code:
            messagebox.showwarning("提示", "请先填被控端的配对码。\n\n"
                                           "被控端跑起来的窗口/日志里会显示一串 8 位码，"
                                           "形如 K7M2PQ4X。")
            return
        im = getattr(self.bot.kc, "_im", None)
        if im is None:
            messagebox.showerror("错误", "输入模块没准备好")
            return
        self.log("🔗 正在广播查找被控端…")
        # 配对过程的临时提示：置个标记，让 0.5 秒轮询的 _refresh_input_status_line()
        # 先显示它；配对一结束（_done 里清掉）这行就回到"当前选中的输入方式"。
        self._input_status_tip = ("正在配对…", Theme.TEXT2)
        self.input_status_label.config(text="正在配对…", fg=Theme.TEXT2)

        pair_msgs = []      # 收集配对过程的每一句，失败时直接告诉用户真实原因

        def _pair_log(s):
            pair_msgs.append(str(s))
            self.log("   " + s)

        def _work():
            try:
                r = im.net_auto_pair(code, log=_pair_log)
            except Exception as e:
                r = None
                self.log("❌ 配对异常: %r" % e)

            def _done():
                self._input_status_tip = None       # 配对结束：让状态行回到当前输入方式
                if r:
                    self.input_backend_var.set(label_of("net"))
                    self.cfg["net_code"] = code
                    self.cfg["input_backend"] = "net"
                    self.cfg["net_host"] = r["ip"]
                    self.cfg["net_port"] = int(r["port"])
                    try:
                        save_config(self.cfg)
                    except Exception:
                        pass
                    # ★ 之前这里漏了更新状态标签 —— 配对明明成功了，
                    #   界面还一直停在"正在配对…"，看着像卡死。
                    try:
                        self.input_status_label.config(
                            text="已配对 %s:%d" % (r["ip"], r["port"]), fg=Theme.GOOD)
                    except Exception:
                        pass
                    try:
                        self._update_src_label()
                    except Exception:
                        pass
                    try:
                        self._update_conn_status()
                    except Exception:
                        pass
                    self.log("✅ 已配对到 %s:%d（%s），输入方式已切到「双机 · 网络控制」"
                             % (r["ip"], r["port"], r["name"]))
                else:
                    self.input_status_label.config(text="配对失败", fg=Theme.WARN)
                    # 把被控端/探针给出的真实原因放到最前面 ——
                    # 尤其是"被控端临时封禁了本机"这种，用户光看通用清单
                    # 会一直去改配对码，永远找不到原因。
                    _why = ""
                    for _m in reversed(pair_msgs):
                        if "封禁" in _m or "配对码不对" in _m or "连不上" in _m:
                            _why = _m.strip()
                            break
                    _head = ("真实原因：%s\n\n" % _why) if _why else ""
                    messagebox.showwarning(
                        "配对失败",
                        _head +
                        "没找到能配上的被控端。逐条检查：\n\n"
                        "1. 被控端程序在【游戏机】上跑起来了吗\n"
                        "2. 两台机器在同一个局域网吗\n"
                        "3. 配对码有没有抄错（要完全一致）\n"
                        "4. 游戏机防火墙有没有拦 UDP 47660 / TCP 47653\n\n"
                        "注意：配对码连续错 5 次，被控端会把本机临时封禁 5 分钟，\n"
                        "这期间即使配对码改对了也连不上，等一会儿再试即可。\n\n"
                        "应急：在被控端窗口里能看到它的 IP，"
                        "把 IP 填到 config.json 的 net_host 也能连。")
            try:
                self._ui_post(_done)
            except Exception:
                pass

        threading.Thread(target=_work, daemon=True).start()



    # ------------------------------------------------------------------
    # ------------------------------------------------------------------



    def _rope_tops_missing(self, cfg):
        """★ 2026-10-06（用户要求）：找出"只设了绳子底部、没设绳子顶部"的爬绳点。

        背景：绳顶没设时，主程序会退化成"拿本次目标航点的 y 当绳顶"（再退一步是
          目标层巡航点 y 均值）；两条都拿不到时到顶判据永远不成立 -> 白爬到 15 秒超时。
        返回 [(第几层, x, y), ...]（层号从 1 开始，和编辑器界面一致）。
        """
        try:
            if not isinstance(cfg, dict):
                return []
            rt = cfg.get("rope_tops")
            rt = rt if isinstance(rt, list) else []
            out = []
            idx = 0
            for li, L in enumerate(cfg.get("layers") or []):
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

    def _warn_missing_rope_tops(self, cfg, name, _silent=False):
        """没设绳顶就提醒去地图工坊补（同一张图只弹一次，不刷屏）。返回缺失数量。"""
        miss = self._rope_tops_missing(cfg)
        if not miss:
            self._rope_top_warned = None
            return 0
        _desc = "、".join("第%d层(%d,%d)" % t for t in miss[:4])
        if len(miss) > 4:
            _desc += " 等共 %d 处" % len(miss)
        msg = ("当前地图「%s」有 %d 处只设了绳子底部、没设绳子顶部：\n  %s\n\n"
               "没设绳顶也能爬（会拿目标航点的 y 当绳顶），但可能提前收手、或者爬满 15 秒超时。\n"
               "请打开「地图工坊」，给这些爬绳点补上「绳子顶部」。"
               % (name, len(miss), _desc))
        self.log("⚠️ [地图] %s 里有 %d 处爬绳点没设绳子顶部（%s），建议打开地图工坊补上"
                 % (name, len(miss), _desc))
        _key = (str(name), len(miss))
        if not _silent and getattr(self, "_rope_top_warned", None) != _key:
            self._rope_top_warned = _key
            try:
                self._ui_post(lambda: messagebox.showwarning("绳子顶部未设置", msg))
            except Exception:
                pass
        return len(miss)

    def _prepare_cw_world_route(self, cfg):
        from cw_route_preview import draft_world_route, load_reference_terrain
        from map_title_match import register_cw_minimap

        source = self._frame_source
        epoch = getattr(getattr(source, "inner", source), "stream_epoch", None)
        map_id = cfg.get("cw_map_id")
        locked_map = self._map_title_catalog.get(self._workshop_locked_map(), {})
        map_confirmed = bool(map_id and locked_map.get("cw_map_id") == map_id)
        if not map_confirmed:
            title = self._map_title_preview
            if (title is None or title[:3] != (map_id, source, epoch)
                    or not 0 <= time.monotonic() - title[3] <= 6.0):
                return None
        terrain = load_reference_terrain(cfg)
        frame = self._read_main_map_frame()
        if terrain is None or frame is None:
            return None
        if frame.shape[1::-1] != (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H):
            frame = cv2.resize(frame, (Capture.REF_CLIENT_W, Capture.REF_CLIENT_H), interpolation=cv2.INTER_AREA)
        left, top, width, height = minimap_rect(frame)
        region = {"left": left, "top": top, "width": width, "height": height}
        alternate_assets = ()
        if not map_confirmed:
            alternate_assets = (entry.get("cw_minimap_path") for entry in self._map_title_catalog.values()
                                if entry.get("cw_area") == cfg.get("cw_area") and entry.get("cw_map_id") != map_id)
        registration = register_cw_minimap(frame, cfg.get("cw_minimap_path"), alternate_assets=alternate_assets)
        if registration is None:
            return None
        observed = self._map_workshop.dot.detect_frame(frame, observed_only=True)
        anchor = observed[:3] if observed else None
        route = draft_world_route(terrain, cfg["cw_world_route"], registration, region, anchor)
        return {**cfg, **route} if route else None

    @staticmethod
    def _needs_cw_world_projection(cfg):
        return bool(cfg.get("cw_map_id") != "010003068" and cfg.get("cw_world_route")
                    and not any(layer.get("waypoints") for layer in cfg.get("layers", ())))

    def _on_map(self, e=None, _silent=False, _confirmed=False):
        """加载选中地图。
        _silent=True: 自动恢复路径使用，校验失败时不弹窗（仅记录日志）"""
        if self._cw_map_catalog and not (_confirmed or self._workshop_locked_map()):
            return False
        maps = self._refresh_map_list()
        m = self.map_var.get() if _confirmed or not self._cw_map_catalog else self._workshop_locked_map()
        if m not in maps:
            return False
        cfg = maps.get(m, {})
        calibration = None
        if self._needs_cw_world_projection(cfg):
            source = self._frame_source
            epoch = getattr(getattr(source, "inner", source), "stream_epoch", None)
            context = (m, source, epoch, cfg)
            previous = getattr(self, "_prepared_cw_route", None)
            if previous is not None and previous[0] == context:
                prepared = previous[1]
            else:
                prepared = self._prepare_cw_world_route(cfg)
            if prepared is not None:
                calibration = (context, prepared)
                maps[m] = cfg = prepared
                self._map_workshop.show_prepared_route(m, prepared)
                if previous is None or previous[0] != context:
                    self.log("已按当前小地图校准并载入地铁路线。")
        layers = cfg.get("layers", [])
        use_navigation = (any(layer.get("waypoints") for layer in layers)
                          or not self.bot.can_start_without_waypoints())
        has_flash = use_navigation and any(layer.get("cp_flash", False) for layer in layers)
        if has_flash:
            fast_on = self.fast_move_var.get() == "开"
            is_flash = self.move_type_var.get() == "闪现"
            if not (fast_on and is_flash):
                if not _silent:
                    messagebox.showwarning("无法加载",
                        "加载的地图包含闪现跨层点位，但当前闪现没有开启。\n"
                        "请在「操作」页底部开启快速移动并选择「闪现」后再加载此地图。")
                self.log("⚠️ 地图包含闪现跨层，但闪现未开启，加载取消")
                return False
        # M5修复：闪现校验通过后再保存配置，防止校验失败时脏写地图配置
        self.cfg["map"] = m
        save_config(self.cfg)
        self._prepared_cw_route = calibration
        self.bot.set_wps(cfg)
        if self.vision_panel is not None:
            self.vision_panel.set_overlap_map(cfg.get("cw_map_id"))
        # ★★★ 2026-10-08（用户实测：站桩/巡航爬绳到顶判据用的是"上层点位 Y"，不是绳顶）：
        #   爬绳代码里读的是 self.maps[self.current_map]["rope_tops"]，但**全程序从来没人写过
        #   这两个属性**（只有那两处读）-> 绳顶分支永远拿不到数据 -> 一路退化成
        #   "上一层平台 Y / 目标航点 Y"。这里在每次加载地图时把它们推给机器人 ——
        #   站桩自救、智能打怪、盲打三种走法共用同一段爬绳代码，一起修好。
        try:
            self.bot.current_map = m
            self.bot.maps = maps
        except Exception:
            pass
        # 问题9修复：经验值识别区域为固定客户区相对坐标，与地图无关，不再读取地图的绝对kill_region
        self.log(f"🗺️ 已加载地图: {m}")
        if cfg.get("cw_map_id") and not self.bot.wps and not self.bot.can_start_without_waypoints():
            if self.bot.run:
                self._stop()
            if cfg.get("cw_world_route"):
                self.log("地铁路线待校准，请露出完整小地图并等人物在巡航平台站稳。")
            else:
                self.log("这张 CW 地图尚未设置巡航点，请在地图工坊连接游戏窗口取点并保存。")
        # ★ 2026-10-06（用户要求）：这张图只设了绳子底部、没设绳子顶部 -> 提醒去编辑器补
        if use_navigation:
            self._warn_missing_rope_tops(cfg, m, _silent=_silent)
        self._update_mm()
        return True

    def _push_attack_range(self, px=None, box_h=None):
        """把攻击距离 + 红框高度推给预览窗口（由 bot 的回调触发）。"""
        vp = getattr(self, "vision_panel", None)
        if vp is None:
            return
        try:
            if px is None:
                px = getattr(self.bot, "attack_range_px", 70)
            if box_h is None:
                box_h = getattr(self.bot, "attack_box_h", None)
            vp.set_attack_range(px, box_h)
        except Exception:
            pass

    def _resolve_attack_times(self):
        """识别到怪物攻击几次（1~5）。"""
        try:
            v = int(str(self.attack_times_var.get()).strip())
        except Exception:
            try:
                v = int(self.cfg.get("smart_attack_times", 2) or 2)
            except Exception:
                v = 2
        # ★ 2026-10-18：允许 1 次（用户要求 1~5）
        return max(1, min(5, v))

    def _on_wait_when_no_mob_change(self):
        enabled = bool(self.wait_when_no_mob_var.get())
        self.bot.wait_when_no_mob = enabled
        self.cfg["wait_when_no_mob"] = enabled
        save_config(self.cfg)

    def _on_vision_option_change(self, *_a):
        """职业/攻击距离/判假时限/攻击次数一改就立刻生效（不用保存、不用重开预览窗口）。"""
        try:
            job = self.job_type_var.get()
        except Exception:
            return
        try:
            rng = self._resolve_attack_range()
        except Exception:
            rng = None
        try:
            gv = self._resolve_giveup()
        except Exception:
            gv = None
        try:
            _box_y, _box_y_custom = self._resolve_attack_box_y()
            self.bot.set_vision_options(job=job, attack_range=rng, giveup=gv,
                                        attack_range_y=_box_y,
                                        attack_range_y_custom=_box_y_custom,
                                        attack_times=self._resolve_attack_times(),
                                        fake_on=(self.fake_detect_var.get() == "开"),
                                        hold_min=self.cfg.get("smart_hold_min", 0.3),
                                        hold_max=self.cfg.get("smart_hold_max", 0.5),
                                        clear_min=self.cfg.get("smart_clear_min", 0.4),
                                        clear_max=self.cfg.get("smart_clear_max", 0.7))
        except Exception:
            pass

    def _resolve_giveup(self):
        """判假时限：非法值返回 None（不改动），否则夹在 1~60 秒。"""
        try:
            v = float(str(self.giveup_var.get()).strip())
        except Exception:
            return None
        if v <= 0:
            return None
        return max(1.0, min(60.0, v))

    def _on_vision_enabled_change(self, *_a):
        """「视觉识别」切开关：两个开关同步 + 立刻生效。

        ★★★ 2026-10-13（用户实测 bug）：以前这里**只管自己**，而"要不要跑模型"由
          打怪模式决定（_sync_vision_for_modes 会把视觉识别偷偷改回"开"）——
          于是"先把视觉识别调成关、再动一下站桩的怪物识别"就会**把模型又拉起来**，
          界面显示（已关闭）和实际（YOLO 在跑、预览还在预测）对不上。
          现在：
            · 这里记下**用户意图** _vision_user_on，并把它当作总开关；
            · 「视觉识别」和站桩的「怪物识别」**双向同步**：一关一起关、一开一起开。
        """
        try:
            on = self.vision_enabled_var.get() == "开"
        except Exception:
            return
        if getattr(self, "_sw_sync", False):
            return
        try:
            self._vision_user_on = bool(on)
        except Exception:
            pass
        # ★★★ 2026-10-13（用户要求：反过来也一样）：把「视觉识别」打开 = 要用识别模型，
        #   那就必须**自动退出站桩模式**（站桩固定不识别怪物）。
        #   以前只做了"开站桩 -> 关识别"，反向没做，于是两个都显示"开"。
        if on and str(self.stand_mode_var.get()) == "开":
            try:
                self._sw_sync = True
                try:
                    self.stand_mode_var.set("关")     # 会走 _on_stand_mode_change（它会关掉站桩并存配置）
                finally:
                    self._sw_sync = False
                self.log("🧍 视觉识别已打开 -> 自动退出站桩模式（站桩固定不识别怪物）")
            except Exception:
                pass
        # 两个开关同步（内部有 _sw_sync 防递归）
        try:
            _s = "开" if on else "关"
            if str(self.stand_monster_var.get()) != _s:
                self._sw_sync = True
                try:
                    self.stand_monster_var.set(_s)
                finally:
                    self._sw_sync = False
        except Exception:
            pass
        self._apply_vision_on(on)

    def _apply_vision_on(self, on):
        """按总开关状态落地：通知 bot / 预览窗 / 状态文字（不碰开关本身）。"""
        on = bool(on)
        try:
            self.bot.set_vision_options(enabled=on)
        except Exception:
            pass
        self._sync_vision_model_label()
        vp = getattr(self, "vision_panel", None)
        if vp is not None:
            try:
                vp.set_vision_on(on)
            except Exception:
                pass
        try:
            if on:
                self.vision_status_label.config(text="视觉识别已开启", fg=Theme.GOOD)
            else:
                self.vision_status_label.config(
                    text="🛑 视觉识别已关闭，怪物识别/智能打怪已停用", fg=Theme.WARN)
        except Exception:
            pass

    def _build_international_alert(self, parent):
        self._international_alert = None
        self._international_sound = None
        self._international_event = None
        self._international_alert_stream = None
        self._international_wait_for_clear = None
        self._international_source_scope = None
        self._international_monitor_status = None
        self._international_enabled_var = tk.BooleanVar(
            value=bool(self.cfg.get("international_alert_enabled", False)))
        row = tk.Frame(parent, bg=Theme.BG)
        row.pack(fill="x", padx=8, pady=(6, 2))
        tk.Checkbutton(row, text="开启测谎报警", variable=self._international_enabled_var,
                       command=self._toggle_international_alert, bg=Theme.BG, fg=Theme.TEXT,
                       activebackground=Theme.BG, activeforeground=Theme.ACCENT,
                       selectcolor=Theme.INSET, bd=0, font=("Microsoft YaHei UI", 9)).pack(side="left")
        for text, command in (("测试响铃", self._test_international_sound),
                              ("选择铃声", self._choose_international_sound),
                              ("模板目录", self._open_international_template_dir)):
            ModernButton(row, text=text, command=command, bg_color=Theme.SURFACE,
                         fg_color=Theme.TEXT, padx=8, pady=4).pack(side="left", padx=(6, 0))
        self._international_stop_btn = ModernButton(
            row, text="停止报警", command=self._acknowledge_international_alert,
            bg_color=Theme.SURFACE, fg_color=Theme.WARN, padx=8, pady=4)
        self._international_stop_btn.pack(side="left", padx=(6, 0))
        self._international_status = tk.Label(
            parent, bg=Theme.BG, fg=Theme.TEXT2, anchor="w", justify="left", wraplength=475,
            font=("Microsoft YaHei UI", 9))
        self._international_status.pack(fill="x", padx=10, pady=(2, 5))
        self._set_international_status()

    def _set_international_status(self, message=None, color=None):
        if message is None:
            enabled = self._international_enabled_var.get()
            wav = self.cfg.get("international_alert_wav")
            audio = Path(wav).name if wav else "系统提示音"
            status = self._international_monitor_status
            if not enabled:
                message, color = f"已关闭 · {audio}", Theme.TEXT2
            elif status is None or not status[2]:
                message, color = f"已开启 · 等待采集画面 · {audio}", Theme.TEXT2
            else:
                count, running, _ = status
                activity = "运行监控中" if running else "待机监控中"
                message, color = f"{activity} · 管理员气泡 · {count} 个 PNG 模板 · {audio}", Theme.GOOD
        self._international_status.config(text=message, fg=color or Theme.TEXT2)
        sound = self._international_sound
        self._international_stop_btn.set_enabled(
            self._international_event is not None or (sound is not None and sound.testing))

    @staticmethod
    def _international_template_dir():
        return Path(APP_DIR) / "assets" / "lie_detector_templates"

    def _open_international_template_dir(self):
        folder = self._international_template_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(str(folder))
        except OSError as exc:
            self.log(f"[本地报警] 无法打开模板目录：{exc}")

    def _toggle_international_alert(self):
        enabled = self._international_enabled_var.get()
        self.cfg["international_alert_enabled"] = enabled
        save_config(self.cfg)
        if enabled:
            self._stop_lie()
            if getattr(self, "_lie_pass_on", False):
                self._lie_pass_end("已切换为本地报警", ok=False)
            self._lie_paused = False
        elif self._international_event is None:
            self._on_lie_option_change()
        self._reset_international_monitor()
        if self._international_event is None:
            self._set_international_status()
        self._lie_state_apply()

    def _international_audio(self):
        if self._international_sound is None:
            from vision_module.local_alert_sound import LocalAlertSound
            self._international_sound = LocalAlertSound()
        return self._international_sound

    def _choose_international_sound(self):
        from tkinter import filedialog
        wav = filedialog.askopenfilename(parent=self.root, title="选择 WAV 铃声",
                                         filetypes=[("WAV 音频", "*.wav")])
        if wav:
            self.cfg["international_alert_wav"] = wav
        elif self.cfg.get("international_alert_wav") and messagebox.askyesno(
                "恢复系统提示音", "清除当前自定义铃声？", parent=self.root):
            self.cfg["international_alert_wav"] = ""
        else:
            return
        save_config(self.cfg)
        if self._international_event is None:
            self._set_international_status()

    def _test_international_sound(self):
        if self._international_event is not None:
            return
        sound = self._international_audio()
        if sound.start(self.cfg.get("international_alert_wav"), test=True):
            self._set_international_status("正在测试响铃", Theme.GOOD)
            self.root.after(1800, self._finish_international_sound_test)
        elif sound.last_error:
            self._set_international_status(sound.last_error, Theme.WARN)

    def _finish_international_sound_test(self):
        if self._international_event is None:
            error = self._international_sound.last_error
            self._set_international_status(error, Theme.WARN if error else None)

    def _acknowledge_international_alert(self):
        if self._international_sound is not None:
            self._international_sound.stop()
        if self._international_event is None:
            self._set_international_status()
            return
        self._international_wait_for_clear = self._international_alert_stream
        self._international_alert_stream = None
        self._international_event = None
        self._international_banner.pack_forget()
        self._set_international_status("报警已停止 · 处理后请手动点「开始」")
        self.log("[本地报警] 已手动停止响铃，继续待机")

    def _reset_international_monitor(self):
        self._international_monitor_status = None
        if self._international_source_scope is not None:
            self._international_source_scope = None
            self._international_alert.reset()

    def _poll_international_alert(self):
        if self._international_event is not None:
            return
        source = self._frame_source
        if source is None:
            if self._international_source_scope is not None:
                self._reset_international_monitor()
                self._set_international_status()
            return
        running = bool(self.bot.run)
        from vision_module.international_alert import InternationalAlert, InternationalAlertConfig
        from vision_module.international_alert_map import InternationalMapProbe

        cfg = self.bot.map_cfg or {}
        asset = cfg.get("cw_minimap_path")
        inner = getattr(source, "inner", source)
        epoch = getattr(inner, "stream_epoch", 0)
        scope = source, epoch, cfg.get("cw_map_id"), asset
        if scope != self._international_source_scope:
            if self._international_alert is None:
                from vision_module.international_administrator_bubble import AdministratorBubbleProbe
                self._international_alert = InternationalAlert(
                    self._international_template_dir(), bubble_probe=AdministratorBubbleProbe())
            try:
                options = InternationalAlertConfig(
                    threshold=float(self.cfg.get("international_alert_threshold", .80)),
                    confirm_frames=int(self.cfg.get("international_alert_confirm_frames", 3)),
                    map_timeout_s=float(self.cfg.get("international_alert_map_timeout_s", 3.0)))
            except (ValueError, TypeError, OverflowError) as exc:
                options = InternationalAlertConfig()
                self.log(f"[本地报警] 配置无效，使用默认值（{exc}）")
            map_id = str(cfg.get("cw_map_id", ""))
            alternatives = ()
            if asset and map_id.isdecimal():
                neighboring_maps = []
                for entry in self._map_title_catalog.values():
                    rival_asset = entry.get("cw_minimap_path")
                    rival_id = str(entry.get("cw_map_id", ""))
                    if (rival_asset and rival_asset != asset and rival_id.isdecimal()
                            and entry.get("cw_area") == cfg.get("cw_area")):
                        neighboring_maps.append((abs(int(rival_id) - int(map_id)), rival_asset))
                alternatives = tuple(path for _, path in sorted(neighboring_maps)[:3])
            self._international_map_probe = InternationalMapProbe(asset, alternatives)
            prior_stream, prior_reason = self._international_wait_for_clear or (None, False)
            self._international_alert.begin(
                options, wait_for_clear=prior_reason if prior_stream == scope[:2] else False)
            self._international_wait_for_clear = None
            self._international_source_scope = scope
            self._international_sequence = None
            self._international_preview_frame = None
            self._international_last_submit = 0.0
            self._international_last_video_at = float("-inf")
            self._international_monitor_status = None

        event = self._international_alert.poll()
        if event is not None:
            visual_alert = event.reason in ("template", "administrator_bubble")
            if running or visual_alert:
                self._trip_international_alert(event)
            else:
                # 刚手动停止时，后台仍可能交还上一帧的切图结果。
                self._reset_international_monitor()
                self._set_international_status()
            return

        now = time.monotonic()
        status = (self._international_alert.template_count, running,
                  0 <= now - self._international_last_video_at <= .65)
        if status != self._international_monitor_status:
            self._international_monitor_status = status
            self._set_international_status()
        if now - self._international_last_submit < .10:
            return
        wait_sample = getattr(source, "wait_for_new_sample", None)
        if callable(wait_sample):
            sample = wait_sample(self._international_sequence, timeout=0)
            if sample is None:
                return
            self._international_sequence = sample.sequence
            if (sample.epoch != epoch or (sample.signal != "video" and not (running and sample.signal == "blank"))
                    or not 0 <= time.monotonic() - sample.captured_mono <= .25):
                return
            if sample.signal == "video":
                self._international_last_video_at = sample.captured_mono
            frame, sequence = sample.frame, sample.sequence
            captured_mono, captured_at = sample.captured_mono, sample.captured_at
        else:
            panel = getattr(self, "vision_panel", None)
            packet = panel.latest_detection_frame(max_age=.25) if panel is not None else None
            if packet is None or packet[0] is self._international_preview_frame:
                return
            frame = self._international_preview_frame = packet[0]
            sequence = self._international_sequence = (self._international_sequence or 0) + 1
            captured_mono, captured_at = now, time.time()
            self._international_last_video_at = captured_mono
        self._international_last_submit = now
        self._international_alert.submit(
            frame, sequence=sequence, captured_mono=captured_mono, captured_at=captured_at,
            stream_epoch=epoch, watch_anomalies=running,
            map_probe=self._international_map_probe if running else None)

    def _trip_international_alert(self, event):
        from vision_module.international_alert import save_alert_frame

        was_running = self.bot.run
        self._international_event = event
        scope = self._international_source_scope
        if scope is not None and event.reason in ("template", "administrator_bubble"):
            self._international_alert_stream = scope[:2], event.reason
        else:
            self._international_alert_stream = None
        self._reset_international_monitor()
        try:
            self.bot.kc.pause_for_local_alert()
        except Exception:
            logger.exception("本地报警释放键鼠异常")
        sound = self._international_audio()
        sound.start(self.cfg.get("international_alert_wav"))
        self._stop()
        state = "已停手" if was_running else "待机报警"
        message = f"{state} · {event.detail}"
        if sound.last_error:
            message += f" · {sound.last_error}"
        self._international_banner.config(text=message)
        self._international_banner.pack(fill="x", padx=14, pady=(0, 4))
        self._set_international_status(message, Theme.WARN)
        self.tab_bar._on_click(self.LOG_TAB)
        self._section_bars[self.tab3]._on_click(1)
        self.log(f"[本地报警] {message}")
        if event.template:
            self.log(f"[本地报警] 模板 {event.template}（相似度 {event.score:.3f}）")

        def save_evidence():
            try:
                path = save_alert_frame(event, Path(APP_DIR) / "alerts" / "international")
                self.log(f"[本地报警] 已保存现场：{path}")
            except Exception as exc:
                self.log(f"[本地报警] 现场保存失败：{exc}")

        threading.Thread(target=save_evidence, name="international-alert-evidence", daemon=True).start()

    # ================= 测谎提醒 =================
    def _lie_alert_frame(self):
        """给「测谎提醒」取一帧：双机用画面来源的帧，本机模式返回 None（走抓窗口）。"""
        try:
            if self._dm_frame_source_key() == "window":
                return None
        except Exception:
            return None
        try:
            src = getattr(self, "_frame_source", None)
            if src is None:
                return None
            f = src.grab()
            return f
        except Exception:
            return None

    def _lie_alert(self):
        """懒创建（避免没用到时也去加载模型）"""
        if getattr(self, "_lie", None) is None:
            try:
                import sys as _s
                _vp = os.path.join(BASE_DIR, "vision_module")
                if _vp not in _s.path:
                    _s.path.insert(0, _vp)
                from lie_alert import LieAlert
                self._lie = LieAlert(
                    {"enable": False,
                     "interval_sec": 1.0,
                     "audio": "assets/alert.wav"},
                    log=self.log,
                    get_hwnd=lambda: getattr(self, "hwnd", None),
                    # ★ 2026-10-19（用户要求）：双机时脚本机上没有游戏窗口，
                    #   测谎提醒必须吃**画面来源的帧**，否则永远检测不到。
                    get_frame=self._lie_alert_frame,
                    # ★ 2026-10-02：把主程序的输入管理器交给测谎跟随复用 ——
                                # ★ 2026-10-02 修正：_im 属于 KeyCtrl（不是 App！），全项目统一这么取。
                    #   上一版写成 self._im 是**空操作**（恒 None），等于没修。
                    get_input_mgr=lambda: getattr(
                        getattr(getattr(self, "bot", None), "kc", None), "_im", None))
                self.log("[测谎] 模块已就绪")
            except Exception as e:
                self.log("[测谎] 模块加载失败：%s" % str(e)[:120])
                self._lie = "err"
        return None if self._lie == "err" else self._lie

    def _lie_test_sound(self):
        """「试听」按钮：立刻放一次测谎提醒音（远程排查"开了也没声音"用）。

        ★ 2026-10-12（用户要求）：不看开关、不看冷却，直接走三层兜底发声，
          成功方式/失败原因都进日志 —— 这样"声卡通道到底通不通"一按就知道。
        """
        if (getattr(self, "cfg", {}).get("international_alert_enabled")
                or getattr(self, "_international_event", None) is not None):
            self._test_international_sound()
            return
        try:
            la = self._lie_alert()
        except Exception as e:
            self.log("[测谎] 试听异常：%r" % (e,))
            return
        if la is None:
            self.log("[测谎] ❌ 试听失败：测谎模块没加载起来（看前面的 [测谎] 日志）")
            return
        try:
            la.test_sound()
        except Exception as e:
            self.log("[测谎] 试听异常：%r" % (e,))

    def _lie_set_vision(self, on):
        """开/关**预览窗里的**怪物识别（YOLO）。

        ★★★ 2026-10-10（用户实测追问"预览窗口还显示图像，真的关掉 YOLO 了吗"）：
          关键：怪物识别的模型在 **VisionPanel** 里（预览窗），**不在** bot 的检测线程里 ——
          只停 bot.stop_detection_thread() 的话预览窗照样在跑 YOLO、照样画框。
        """
        tried = []
        for attr in ("_vp", "_vision_panel", "vp", "vision_panel", "_panel"):
            p = getattr(self, attr, None)
            if p is None:
                continue
            for m in ("set_vision_on", "set_enabled"):
                if hasattr(p, m):
                    try:
                        getattr(p, m)(bool(on))
                        self.log("🎥 预览窗怪物识别已%s（%s.%s）"
                                 % ("恢复" if on else "关闭", attr, m))
                        return True
                    except Exception as _e:
                        tried.append("%s.%s:%r" % (attr, m, str(_e)[:40]))
        self.log("⚠️ 没能切换预览窗怪物识别：%s" % ("; ".join(tried) or "没找到预览窗对象"))
        return False

    def _lie_pause_for_test(self):
        """检测到测谎介绍弹窗：**真正全停** —— 松键 + 停脚本 + 停检测线程 + 关预览窗 YOLO。"""
        # ★ 2026-10-14（用户要求加回来）：测谎中状态
        try:
            self._lie_state_apply("⏸ 测谎中（挂机+怪物识别已暂停）",
                                  Theme.WARN, ttl=3600.0)
        except Exception:
            pass
        try:
            if getattr(self, "_lie_paused", False):
                return
            self._lie_paused = True
            self.log("🛑 检测到测谎：暂停挂机 + 关闭怪物识别（YOLO），给过测谎程序让路")
            # ① 松开所有按着的键（不然人物会一直朝一个方向跑 —— 这就是"动作没全停"）
            try:
                self.bot.kc.release_all()
            except Exception as _e:
                self.log("⚠️ 松键失败：%r" % (_e,))
            # ② 停脚本决策
            try:
                self.bot.run = False
            except Exception:
                pass
            # ③ 停检测线程（黄点/血蓝/击杀）
            try:
                self.bot.stop_detection_thread()
            except Exception as _e:
                self.log("⚠️ 关闭检测线程失败：%r" % (_e,))
            # ④ ★ 关掉预览窗里真正的 YOLO
            self._lie_set_vision(False)
            try:
                self._lie_state_apply()
            except Exception:
                pass
        except Exception as e:
            self.log("⚠️ 测谎暂停出错：%s" % str(e)[:80])

    def _lie_resume_after_test(self):
        """测谎成功弹窗已点掉：恢复怪物识别 + 重新开始挂机。"""
        # ★ 2026-10-14（用户要求加回来）：已恢复挂机（6 秒后自动回到"等待测谎"）
        try:
            self._lie_state_apply("已恢复挂机", Theme.GOOD, ttl=6.0)
        except Exception:
            pass
        # ★ 2026-10-18：有触发没结局时补一条结果（常驻检测场景）
        try:
            if (not getattr(self, "_lie_pass_on", False)
                    and not getattr(self, "_lie_rec_result_written", False)):
                self._lie_log_write("结果：成功", "常驻检测到成功弹窗")
                self._lie_rec_result_written = True
        except Exception:
            pass
        try:
            if not getattr(self, "_lie_paused", False):
                return
            self._lie_paused = False
            self.log("▶ 测谎结束：恢复怪物识别（YOLO）并重新开始挂机")
            try:
                self._lie_set_vision(True)
            except Exception as _e:
                self.log("⚠️ 恢复预览窗识别失败：%r" % (_e,))
            try:
                self.bot.start_detection_thread()
            except Exception as _e:
                self.log("⚠️ 恢复检测线程失败：%r" % (_e,))
            try:
                self.bot.run = True
            except Exception:
                pass
            try:
                self._lie_state_apply()
            except Exception:
                pass
        except Exception as e:
            self.log("⚠️ 测谎恢复出错：%s" % str(e)[:80])

    def _lie_interval_value(self):
        """界面上「检测间隔」下拉 -> 秒。默认 0.5 秒（用户 2026-10-11 要求：
        0.5 秒一次，介绍页一出现就抓到，又不像每帧检测那样白烧 CPU）。"""
        try:
            _s = str(self.lie_interval_var.get())
        except Exception:
            return 0.5
        # ★★★ 2026-10-14（用户实测 bug）：**漏了 0.2 档** —— 界面选"0.2秒"时
        #   会掉到最后的 return 0.5，于是存进配置的是 0.5，重开就变回 0.5 秒。
        if _s.startswith("0.2"):
            return 0.2
        if _s.startswith("2"):
            return 2.0
        if _s.startswith("1"):
            return 1.0
        if _s.startswith("0.5"):
            return 0.5
        return 0.5

    def _on_lie_option_change(self, *_a):
        # ★ 2026-10-14（用户要求）：切「自动过测谎 / 播放声音 / 检测间隔」立刻刷新状态文案
        try:
            self._lie_state_apply()
        except Exception:
            pass
        """开关 / 间隔一改就立刻生效"""
        try:
            on = self.lie_enable_var.get() == "开"
        except Exception:
            return
        sec = self._lie_interval_value()
        self.cfg["lie_enable"] = on
        self.cfg["lie_interval"] = sec
        if (self.cfg.get("international_alert_enabled")
                or getattr(self, "_international_event", None) is not None):
            return
        la = self._lie_alert()
        if la is None:
            return
        la.set_interval(sec)
        # ★★★ 2026-10-10（用户澄清）：检测**常驻**，这个开关只管"检测到之后要不要出声"。
        la.set_sound(on)
        la.set_enabled(True)
        running = bool(getattr(self, "_running", False))
        if on and running:
            la.set_active(True)      # ★ 只有脚本在跑才允许检测
            la.start()
        else:
            la.set_active(False)     # ★ 脚本没跑 -> 一帧都不检测
            la.stop()
        # ★ 2026-10-02：这里原本直接再调一次 _lie_status_tick()，
        #   会在既有 500ms 链之外**再造一条**（每切一次开关多一条，越切越多）。
        #   状态标签由那条链在 500ms 内刷新，够快，不再手动补一次。


    def _lie_status_tick(self):
        """界面状态刷新（只在主线程跑，绝不从工作线程碰 Tk）"""
        try:
            # 窗口销毁后就别再续期了（评审 MINOR-3：原来靠"恰好抛异常"来停止）
            if not self.root.winfo_exists():
                return
        except Exception:
            return
        try:
            # 顺手把子线程日志 flush 出去（这个 tick 每 500ms 一定在跑）
            try:
                q = getattr(self, "_log_queue", None)
                if q:
                    batch = q[:40]
                    del q[:40]
                    for m in batch:
                        self._log_ui(m)
            except Exception:
                pass
            la = getattr(self, "_lie", None)
            # ★★★ 2026-10-10（用户明确要求）：测谎检测**常驻**（模块内每秒一次），这里只处理
            #   "检测到之后干什么"：
            #     ① 检测到介绍弹窗 -> **停脚本 + 关掉怪物识别的 YOLO**（不停会和过测谎的程序打架，
            #        而且两个 YOLO 同时跑很卡 -> 过不了测谎）；
            #     ② 检测到"测谎成功"弹窗并已点掉 -> **恢复 YOLO + 重新开始挂机**。
            try:
                if (la and la != "err" and not getattr(self, "cfg", {}).get("international_alert_enabled")
                        and getattr(self, "_international_event", None) is None):
                    _ev = int(getattr(la, "lie_event", 0) or 0)
                    if _ev:
                        la.lie_event = 0          # 取走事件（一次性）
                    if _ev == 1:
                        self._lie_pause_for_test()
                    elif _ev == 2:
                        self._lie_resume_after_test()
            except Exception:
                pass
            # ★★★ 2026-10-14（用户要求）：状态栏**只跟「自动过测谎」设置相关** ——
            #   原来这里刷的是测谎模块自己的运行状态（待机中 / 已响铃 N 次 / 检测到…），
            #   全部去掉；开 = 绿色「已开启，等待测谎」，关 = 红色「已关闭」。
            self._lie_state_apply()
        except Exception:
            pass
        finally:
            # ★ 2026-10-02：续期必须放在 finally ——
            #   以前 after(500) 写在 try 里，except 不续期，体内任何一次异常
            #   （例如 lie_status_lbl 已销毁）就会让这条链**永久死亡**；
            #   而它同时是 _log_queue 的兜底刷出口 → 表现就是"子线程日志突然不再显示"。
            try:
                if self.root.winfo_exists():
                    self.root.after(500, self._lie_status_tick)
            except Exception:
                pass

    def _sync_stand_dir_state(self):
        """攻击方向下拉：站桩固定不识别怪物，所以永远可选（2026-10-13 起）。"""
        try:
            self.stand_dir_cmb.cmb.config(state="readonly")
        except Exception:
            pass
        try:
            self.stand_dir_hint.config(
                text="站桩不识别怪物，按这个方向一直打",
                fg=Theme.WARN)
        except Exception:
            pass

    def _vision_switch_on(self):
        """★ 2026-10-13（用户要求·唯一判据）：模型到底跑不跑。

        以前是"总开关 AND 模式需要"，而"模式需要"只有「智能打怪」才为真 ——
        于是用户把「视觉识别」开着（预览里模型明明在跑、能锁定），YOLO 字样却是红的。
        现在统一成**一条**：模型跑不跑 = 「视觉识别」开关是不是"开"。
        （站桩模式会把开关顶成"关"，所以站桩下这里自然是 False -> 红字，符合预期。）
        """
        try:
            return str(self.vision_enabled_var.get()) == "开"
        except Exception:
            return bool(getattr(self, "_vision_user_on", True))

    def _sync_vision_rate(self):
        panel = self.vision_panel
        now = time.monotonic()
        count = getattr(panel, "yolo_frame_count", 0)
        before = self._vision_rate_sample
        if self._vision_switch_on() and panel is not None and before and before[0] is panel:
            rate = (count - before[1]) / max(now - before[2], 0.01)
            self.vision_rate_label.config(text=f"识别 {rate:.1f} 帧/秒")
        else:
            self.vision_rate_label.config(text="")
        self._vision_rate_sample = (panel, count, now)

    def _sync_vision_model_label(self):
        """同步所选模型名称和加载状态。"""
        try:
            on = self._vision_switch_on()
            vp = getattr(self, "vision_panel", None)
            cfg = vp.cfg if vp is not None else self._read_vision_cfg()
            raw = cfg.get("yolo_cw_model")
            backend = str(cfg.get("detector_backend", "yolo")).lower()
            text = "怪物识别  YOLO"
            color = Theme.GOOD if on else Theme.WARN
            if isinstance(raw, str) and raw.strip() and backend in ("yolo", "auto"):
                detector = getattr(vp, "yolo", None)
                path = getattr(detector, "cw_model_path", None)
                name = os.path.basename(str(path or raw.strip()))
                if not on:
                    status, color = "已关闭", Theme.WARN
                elif self._vision_health_bad or (vp is not None and not getattr(detector, "available", False)):
                    status, color = "不可用", Theme.WARN
                elif getattr(detector, "loaded", False):
                    status, color = "已就绪", Theme.GOOD
                elif vp is not None and vp.running:
                    status, color = "加载中", Theme.TEXT2
                else:
                    status, color = "待加载", Theme.TEXT2
                text = f"怪物识别  YOLO {status}（{name}）"
            elif getattr(self, "_vision_health_bad", ""):
                text, color = "怪物识别  加载失败", Theme.WARN
            self.vision_model_label.config(text=text, fg=color)
        except Exception:
            pass

    def _sync_vision_for_modes(self):
        """按当前模式决定"要不要跑识别模型"，并把界面颜色/开关一起对齐。

        三种打怪模式是**互斥**的，而且只有需要看怪的时候才启动模型：
          智能打怪 -> 要模型；站桩+识别怪物 -> 要模型；盲打/站桩不识别 -> **完全不要**。
        """
        if getattr(self, "_mode_syncing", False):
            return
        self._mode_syncing = True
        try:
            try:
                # ★★★ 2026-10-13：**必须**乘上用户的总开关 ——
                #   用户把「视觉识别」关掉之后，任何模式都不许再把模型拉起来
                #   （以前这里只看 _model_wanted()，所以"智能打怪=开"时会
                #    把用户刚关掉的视觉识别又改回"开"，模型就偷跑了）。
                # ★ 2026-10-13：与 _vision_switch_on 统一 —— 用户开关是唯一的"
                #   模型跑不跑"判据（模式是否互斥由站桩那条强制关开关来保证）。
                want = self._vision_switch_on()
            except Exception:
                want = False
            # ★ 不再回写 vision_enabled_var：那个开关现在**只表示用户意图**，
            #   当前模式需不需要模型由下面的状态文字说明（红色=不跑）。
            try:
                self.bot.set_vision_options(enabled=want)
            except Exception:
                pass
            vp = getattr(self, "vision_panel", None)
            if vp is not None:
                try:
                    vp.set_vision_on(want)
                except Exception:
                    pass
            self._sync_vision_model_label()
            try:
                if want:
                    self.vision_status_label.config(text="识别模型运行中", fg=Theme.GOOD)
                elif not bool(getattr(self, "_vision_user_on", True)):
                    # ★ 2026-10-13：总开关关掉时说清楚原因，别让人以为是"模式不需要"
                    self.vision_status_label.config(
                        text="🛑 视觉识别已关闭，识别模型不会运行", fg=Theme.WARN)
                else:
                    self.vision_status_label.config(
                        text="🛑 识别模型未启动（当前模式不需要）", fg=Theme.WARN)
            except Exception:
                pass
        finally:
            self._mode_syncing = False

    def _on_stand_option_change(self, *_a):
        """站桩选项（现在只剩攻击方向）变了。"""
        # ★★★ 2026-10-13（用户要求：站桩改成自动关掉怪物识别）：
        #   站桩的「怪物识别」开关已经删掉，**不再和「视觉识别」联动** ——
        #   否则改一下攻击方向就会把视觉识别一起关掉（智能打怪跟着废掉）。
        #   站桩要不要跑模型由 bot._model_wanted() 决定：站桩固定返回 False，
        #   所以"开站桩 = 自动关掉识别模型"，不需要在这里动开关。
        self._sync_stand_dir_state()
        try:
            self.bot.set_stand_attack(monster=(self.stand_monster_var.get() == "开"),
                                      direction=self.stand_dir_var.get())
        except Exception:
            pass
        # ★ 2026-10-08：子选项也写配置（原来只推给机器人，重启就丢）
        try:
            self.cfg["stand_attack_monster"] = (self.stand_monster_var.get() == "开")
            self.cfg["stand_attack_dir"] = {"只打左边": "left", "只打右边": "right",
                                            "左右随机": "left"}.get(self.stand_dir_var.get(),
                                                                    "left")
            self._save_cfg(_silent=True)
        except Exception:
            pass
        # 「站桩 + 识别怪物」会改变"要不要跑模型"，所以要重新对齐一次
        self._sync_vision_for_modes()

    def _on_stand_mode_change(self, *_a):
        """站桩模式开关：只允许在"当前地图只有 1 个巡航点"时开启。

        ★ 三种打怪模式（智能打怪 / 盲打 / 站桩）互斥：开了这个，另外两个自动关。
        """
        try:
            on = self.stand_mode_var.get() == "开"
        except Exception:
            return
        if on:
            try:
                n = len(getattr(self.bot, "wps", None) or [])
            except Exception:
                n = 0
            if n != 1:
                self.stand_mode_var.set("关")       # 会再次触发本函数，此时 on=False
                if n == 0:
                    msg = "当前地图还没有巡航点，无法开启站桩模式。\n\n请先在地图工坊里加一个巡航点。"
                else:
                    msg = ("当前地图有 %d 个巡航点，无法开启站桩模式。\n\n"
                           "站桩模式要求地图上【只有 1 个巡航点】。\n"
                           "想用请先把多余的点位删掉，只留一个。" % n)
                try:
                    messagebox.showinfo("站桩模式", msg)
                except Exception:
                    pass
                self.log("⚠️ 站桩模式开启失败：%s" % msg.replace("\n", " "))
                return
        # —— 互斥：开了站桩就关掉另外两个 ——
        if on:
            try:
                if self.smart_monster_var.get() == "开":
                    self.smart_monster_var.set("关")
                if self.blind_attack_var.get() == "开":
                    self.blind_attack_var.set("关")
            except Exception:
                pass
        # ★★★ 2026-10-13（用户要求）：站桩固定不识别怪物，界面上那个「视觉识别」下拉框
        #   也要**同步成"关"**（以前只是内部不跑模型、界面还显示"开"，看着不一致）。
        #   这里不动 _vision_user_on（那是用户意图），退出站桩时再按下拉框恢复。
        try:
            _want_s = "关" if on else ("开" if bool(getattr(self, "_vision_user_on", True)) else "关")
            if str(self.vision_enabled_var.get()) != _want_s:
                self._sw_sync = True
                try:
                    self.vision_enabled_var.set(_want_s)
                finally:
                    self._sw_sync = False
                self._apply_vision_on(_want_s == "开")
        except Exception:
            pass
        try:
            self.bot.set_stand_mode(on)
        except Exception:
            pass
        # ★★ 2026-10-08（用户实测"每次重开脚本都要重新打开站桩"）：以前这里**只推给机器人
        #   不写配置** -> UI 从配置读出来显示"开"，但机器人启动时是 False，行为完全是巡航。
        #   现在写进配置并立即保存，重启后自动生效。
        try:
            self.cfg["stand_mode"] = bool(on)
            self._save_cfg(_silent=True)
        except Exception:
            pass
        self.log("🪑 站桩模式已%s：只会在唯一那个点位站着打，不启动巡航换点" % ("开启" if on else "关闭"))
        try:
            self.bot.set_vision_options(smart=(self.smart_monster_var.get() == "开"),
                                        blind=(self.blind_attack_var.get() == "开"))
        except Exception:
            pass
        self.log("🧍 站桩模式：%s" % ("开（到唯一航点后站着打，不换点）" if on else "关"))
        self._sync_vision_for_modes()

    def _sync_vision_smart(self, on):
        """视觉识别 与 智能打怪 绑定：一开一起开，一关一起关。

        用 _vs_syncing 挡住递归（两个变量都挂了 trace，会互相触发）。
        """
        if getattr(self, "_vs_syncing", False):
            return
        self._vs_syncing = True
        try:
            want = "开" if on else "关"
            if self.vision_enabled_var.get() != want:
                self.vision_enabled_var.set(want)
            if self.smart_monster_var.get() != want:
                self.smart_monster_var.set(want)
        except Exception:
            pass
        finally:
            self._vs_syncing = False

    def _on_monster_mode_change(self, who):
        """三种打怪模式（智能打怪 / 盲打 / 站桩）互斥：开一个就把另外两个关掉。"""
        try:
            smart_on = self.smart_monster_var.get() == "开"
            blind_on = self.blind_attack_var.get() == "开"
            try:
                stand_on = self.stand_mode_var.get() == "开"
            except Exception:
                stand_on = False
        except Exception:
            return
        changed = False
        if who == "smart" and smart_on:
            if blind_on:
                self.blind_attack_var.set("关"); changed = True
            if stand_on:
                self.stand_mode_var.set("关"); changed = True
            if changed:
                self.log("ℹ️ 已开启智能打怪 → 盲打/站桩模式自动关闭（三个只能开一个）")
        elif who == "blind" and blind_on:
            if smart_on:
                self.smart_monster_var.set("关"); changed = True
            if stand_on:
                self.stand_mode_var.set("关"); changed = True
            if changed:
                self.log("ℹ️ 已开启盲打模式 → 智能打怪/站桩模式自动关闭（三个只能开一个）")
        try:
            smart_on = self.smart_monster_var.get() == "开"
            blind_on = self.blind_attack_var.get() == "开"
            stand_on = self.stand_mode_var.get() == "开"
        except Exception:
            return
        try:
            self.bot.set_vision_options(smart=smart_on, blind=blind_on)
            self.bot.set_stand_mode(stand_on)
        except Exception:
            pass
        # 模式变了 -> "要不要跑模型"跟着变（智能打怪/站桩+识别怪物 才要）
        self._sync_vision_for_modes()

    def _configured_frame_source_key(self):
        try:
            index = max(0, int(self.capture_index_var.get()))
        except (AttributeError, TypeError, ValueError, tk.TclError):
            index = max(0, int(self.cfg.get("capture_index", 0) or 0))
        return (index, str(self.cfg.get("capture_backend") or "").strip().upper(),
                tuple(self._capture_mode_settings().values()))


    def _capture_connection_settings(self, index, backend):
        return {
            "kind": "capture_card", "index": index, "backend": backend,
            **self._capture_mode_settings(),
            "rect_provider": getattr(self.bot.kc, "query_rect", None),
            **self._capture_crop_settings(),
            "fast_resize": bool(self.cfg.get("capture_fast_resize", True)),
        }

    def _build_frame_source(self, settings):
        from vision_module.frame_source import make_source, set_log
        set_log(self.log)
        return make_source(settings)

    def _ensure_vision_panel(self, auto_start=False, *, quiet=False):
        src = self._frame_source
        ready, status = self._source_ready(src)
        if not ready:
            self.vision_status_label.config(text=status, fg=Theme.WARN)
            return False
        panel = self.vision_panel
        try:
            if panel is None:
                if VisionPanel is None:
                    raise RuntimeError("视觉模块加载失败，请确认 vision_module 文件夹完整")
                panel = VisionPanel(self.root, None, APP_DIR, log=self.log, frame_source=src)
                def role_direction():
                    held = self.bot.kc.get_pressed()
                    return int("right" in held) - int("left" in held)
                panel.role_direction = role_direction
                panel.role_movement_active = self.bot.kc.movement_active
                self.vision_panel = panel
                panel.set_group_attack(self.bot.attack_pattern == "group")
                locked_map = self._map_title_catalog.get(self._workshop_locked_map(), {})
                panel.set_overlap_map(locked_map.get("cw_map_id"))
                panel.set_preview_overlap_map(self._map_title_preview)
                panel.merge_to_game_view = self._game_view is not None
                if panel.cfg.get("detector_backend") != "yolo":
                    self._apply_vision_engine(_silent=True)
                panel.set_vision_on(self._vision_switch_on())
                self._push_attack_range()
                self._vision_health_bad = ""
            if auto_start and panel.vision_on and not panel.running:
                panel.set_enabled(True, show_preview=False)
            self._sync_vision_model_label()
        except Exception as error:
            if panel is not None:
                panel.destroy()
            self.vision_panel = None
            self._vision_health_bad = str(error)
            self.log(f"视觉模块启动失败：{error}")
            self._sync_vision_model_label()
            self.vision_status_label.config(text="视觉模块启动失败，详情见日志", fg=Theme.WARN)
            if not quiet:
                messagebox.showerror("视觉模块启动失败", str(error), parent=self.root)
            return False
        return True

    def _on_vision_win_change(self, *_a):
        if self.vision_win_var.get() == "开":
            if self._ensure_vision_panel(auto_start=True):
                self.vision_panel.show()
            else:
                self.vision_win_var.set("关")
        elif self.vision_panel is not None and self.vision_panel.visible:
            self.vision_panel.hide()

    def _on_attack_times_change(self, *_a):
        """攻击次数：勾选才生效；数字自动夹到 1~5；**立即生效**（推给机器人）。

        不勾选 = 1；输入超过 5 会自动变成 5；输入非法也退回 1。
        """
        if getattr(self, "_at_busy", False):
            return
        self._at_busy = True
        try:
            _v = 1                              # ★ 2026-10-18：不勾选 = 1 次
            if bool(self.attack_times_on_var.get()):
                try:
                    _v = int(str(self.attack_times_var.get()).strip())
                except Exception:
                    _v = 2
                _v = max(1, min(5, _v))         # ★ 1~5（用户要求 1 次可用）
                # 2026-10-14 用户实测 bug：打字过程中**绝不改写显示**，
                #   否则"输 2"会和原有的 1 拼成 12 -> 夹成 5；退格删空又被写回 1（删不掉）。
                pass
            else:
                pass
            self.cfg["smart_attack_times"] = int(_v)
            try:
                if getattr(self, "bot", None) is not None:
                    self.bot.SMART_ATTACK_TIMES = int(_v)
            except Exception:
                pass
            try:
                self._on_vision_option_change()
            except Exception:
                pass
        except Exception:
            pass
        finally:
            self._at_busy = False
        # 2026-10-14：停手 0.7 秒后把显示规范成 1~5（打字时不动它）
        try:
            _a = getattr(self, "_at_after", None)
            if _a:
                self.after_cancel(_a)
            _w = getattr(self, "root", None)
            if _w is None:
                _w = self
            self._at_after = _w.after(700, self._normalize_attack_times)   # App 不是 Tk 控件，必须用 root
        except Exception:
            pass

    def _clear_hp_attack_key(self):
        self.hp_attack_key_var.set("")
        self._save_key_settings()

    def _on_hp_attack_change(self, *_a):
        """应用掉血补按键开关和次数。"""
        if getattr(self, "_ha_busy", False):
            return
        self._ha_busy = True
        try:
            _on = bool(self.hp_attack_on_var.get())
            _v = 1
            if _on:
                try:
                    _v = int(str(self.hp_attack_times_var.get()).strip())
                except Exception:
                    _v = 1
                _v = max(1, min(5, _v))
                # 2026-10-14 修 bug：打字过程中不改写显示（否则输 2 会变 5）
                pass
            self.cfg["hp_attack_on"] = _on
            self.cfg["hp_attack_times"] = int(_v)
            try:
                if getattr(self, "bot", None) is not None:
                    self.bot.hp_attack_on = _on
                    self.bot.hp_attack_times = int(_v)
            except Exception:
                pass
        except Exception:
            pass
        finally:
            self._ha_busy = False
        # 2026-10-14：停手 0.7 秒后把显示规范成 1~5（打字时不动它）
        try:
            _a = getattr(self, "_ha_after", None)
            if _a:
                self.after_cancel(_a)
            _w = getattr(self, "root", None)
            if _w is None:
                _w = self
            self._ha_after = _w.after(700, self._normalize_hp_attack)   # App 不是 Tk 控件，必须用 root
        except Exception:
            pass

    def _normalize_attack_times(self):
        """停手后把"攻击次数"显示规范到 1~5（勾选态）；不勾选显示 1。"""
        try:
            if not bool(self.attack_times_on_var.get()):
                if str(self.attack_times_var.get()).strip() != "1":
                    self.attack_times_var.set("1")
                return
            try:
                _v = int(str(self.attack_times_var.get()).strip())
            except Exception:
                _v = 1
            _v = max(1, min(5, _v))
            if str(self.attack_times_var.get()).strip() != str(_v):
                self.attack_times_var.set(str(_v))
        except Exception:
            pass

    def _normalize_hp_attack(self):
        """停手后把"掉血补技能次数"显示规范到 1~5；不勾选显示 1。"""
        try:
            if not bool(self.hp_attack_on_var.get()):
                if str(self.hp_attack_times_var.get()).strip() != "1":
                    self.hp_attack_times_var.set("1")
                return
            try:
                _v = int(str(self.hp_attack_times_var.get()).strip())
            except Exception:
                _v = 1
            _v = max(1, min(5, _v))
            if str(self.hp_attack_times_var.get()).strip() != str(_v):
                self.hp_attack_times_var.set(str(_v))
        except Exception:
            pass

    def _relock_maple_role(self):
        if not self._vision_switch_on():
            self.vision_status_label.config(text="请开启视觉识别，再重新锁定人物", fg=Theme.WARN)
            return
        if not self._ensure_vision_panel(auto_start=True, quiet=True):
            return
        panel = self.vision_panel
        panel.reload_role_templates(refresh_appearance=True)
        self.vision_status_label.config(text="正在重新锁定人物…", fg=Theme.ACCENT)
        self.log("重新锁定人物，正在读取当前外观")
        deadline = time.monotonic() + 10.
        request = object()
        self._role_relock_request = request

        def update_status():
            if self._role_relock_request is not request or self.vision_panel is not panel:
                return
            player = panel.latest().get("player")
            if (player is not None and player.locked and not player.predicted
                    and player.nameplate_status != "正在重新锁定本人"):
                self.vision_status_label.config(text="人物已锁定", fg=Theme.GOOD)
            elif time.monotonic() < deadline:
                self.root.after(200, update_status)
            else:
                self.vision_status_label.config(text="暂未锁定，请露出本人名牌后重试", fg=Theme.WARN)

        self.root.after(200, update_status)

    def _open_maple_calibration(self):
        dialog = getattr(self, "_maple_calibration_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            return
        if not self._ensure_vision_panel(quiet=True):
            messagebox.showwarning("角色标定", "请先连接采集卡，等游戏画面出现后再标定。", parent=self.root)
            return
        source = self._frame_source
        grab_fresh = getattr(source, "grab_action_frame", source.grab)
        frame = grab_fresh()
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            messagebox.showwarning("角色标定", "还没有可用的游戏画面，请稍后再试。", parent=self.root)
            return
        panel = self.vision_panel
        try:
            from vision_module.maple_calibration_ui import MapleCalibrationDialog

            def save(still, nameplate, feet, body, polygon, facing):
                if not panel.standalone_role_assets.save(frame=still, nameplate=nameplate, feet=feet,
                                                          body=body, polygon=polygon, facing=facing,
                                                          facing_confirmed=True):
                    return False
                panel.reload_role_templates()
                self.log("独立 CV 角色标定已保存")
                return True

            self._maple_calibration_dialog = MapleCalibrationDialog(self.root, frame, save, Theme)
        except (ImportError, OSError, tk.TclError, ValueError) as error:
            messagebox.showerror("角色标定", f"无法打开标定窗口（{error}）", parent=self.root)

    def _vision_monsters(self):
        if not self._ensure_vision_panel(): return
        self.vision_panel.select_monsters()

    def _vision_reload(self):
        if not self._ensure_vision_panel(): return
        self.vision_panel.reload()
        self.vision_status_label.config(text="模板已重新加载", fg=Theme.ACCENT)

    def _gallery_dir(self):
        """模型识别图鉴目录：图片由用户自己往里放（不显示名字）。"""
        for base in (APP_DIR, BASE_DIR):
            if base and os.path.isdir(os.path.join(base, "vision_module")):
                p = os.path.join(base, "vision_module", "vision_assets", "recognized")
                try:
                    os.makedirs(p, exist_ok=True)
                    return p
                except Exception:
                    pass
        return None

    def _open_folder(self, path):
        """在资源管理器里打开目录。"""
        try:
            if not path or not os.path.isdir(path):
                return
            if hasattr(os, "startfile"):
                os.startfile(path)
            else:
                import subprocess
                subprocess.Popen(["explorer", os.path.normpath(path)])
        except Exception as e:
            self.log(f"⚠️ 打开目录失败：{e}")

    def _vision_gallery(self):
        """模型识别图鉴：显示图鉴目录里的图片（纯黑底、不显示名字），可随时刷新。"""
        d = self._gallery_dir()
        if not d:
            messagebox.showinfo("模型识别图鉴", "找不到图鉴目录。")
            return
        win = tk.Toplevel(self.root)
        win.title("模型识别图鉴")
        win.configure(bg="#1a1a2e")
        win.geometry("900x660")
        head = tk.Label(win, text="", bg="#1a1a2e", fg=Theme.ACCENT,
                        font=("Microsoft YaHei", 11, "bold"))
        head.pack(pady=(8, 2))
        # 红字提示（图鉴暂时先不维护）
        tk.Label(win, text="常见怪物都已经加入识别，如果你想刷的怪没有识别，联系作者加上",
                 bg="#1a1a2e", fg=Theme.WARN,
                 font=("Microsoft YaHei", 9, "bold")).pack(pady=(0, 6))
        body = tk.Frame(win, bg="#1a1a2e"); body.pack(fill="both", expand=True, padx=8)
        cv_ = tk.Canvas(body, bg="#111122", highlightthickness=1,
                        highlightbackground=Theme.ACCENT)
        sb = ttk.Scrollbar(body, orient="vertical", command=cv_.yview)
        cv_.configure(yscrollcommand=sb.set)
        cv_.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        state = {"photos": []}

        def _fill():
            cv_.delete("all")
            state["photos"] = []
            try:
                files = sorted([f for f in os.listdir(d)
                                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))])
            except Exception:
                files = []
            head.config(text="当前模型能识别的怪物（共 %d 种外观）" % len(files))
            COLS, CW, CH, GAP = 6, 124, 124, 8
            rows = max(1, (len(files) + COLS - 1) // COLS)
            cv_.configure(scrollregion=(0, 0, COLS * (CW + GAP) + GAP,
                                        rows * (CH + GAP) + GAP))
            for i, f in enumerate(files):
                r, c = divmod(i, COLS)
                x = GAP + c * (CW + GAP)
                y = GAP + r * (CH + GAP)
                cv_.create_rectangle(x, y, x + CW, y + CH, fill="#000000", outline="#353550")
                try:
                    im = Image.open(os.path.join(d, f)).convert("RGB")
                    im.thumbnail((CW - 8, CH - 8), Image.LANCZOS)
                    ph = ImageTk.PhotoImage(im)
                    state["photos"].append(ph)
                    cv_.create_image(x + CW / 2, y + CH / 2, image=ph)
                except Exception:
                    cv_.create_text(x + CW / 2, y + CH / 2, text="?", fill="#8899aa")

        _fill()
        cv_.bind("<MouseWheel>",
                 lambda e: cv_.yview_scroll(int(-e.delta / 120), "units"))
        btns = tk.Frame(win, bg="#1a1a2e"); btns.pack(pady=8)
        tk.Button(btns, text="关闭", command=win.destroy,
                  bg=Theme.SURFACE, fg=Theme.TEXT, bd=0,
                  font=("Microsoft YaHei", 10, "bold"), padx=24, pady=5).pack(side="left", padx=6)
        win._gallery_state = state   # 防止 PhotoImage 被GC

    # ---------- vision_config.json 读写（识别引擎 / 图色模板集都在这里） ----------
    def _vision_cfg_path(self):
        # 放进 _data 子目录，保持程序根目录干净（只有 config.json / 玩家快照 / exe）
        d = os.path.join(APP_DIR, "_data")
        try:
            os.makedirs(d, exist_ok=True)
            import ctypes as _ct
            _ct.windll.kernel32.SetFileAttributesW(d, 0x02)   # 隐藏目录
        except Exception:
            pass
        return os.path.join(d, "vision_config.json")

    def _read_vision_cfg(self):
        try:
            import json as _json
            p = self._vision_cfg_path()
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    d = _json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
        return {}

    def _write_vision_cfg(self, updates):
        """合并写入 vision_config.json 并热重载视觉模块。"""
        try:
            import json as _json
            d = self._read_vision_cfg()
            d.update(updates)
            p = self._vision_cfg_path()
            tmp = p + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                _json.dump(d, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
            if self.vision_panel is not None:
                self.vision_panel.reload()
            return True
        except Exception as e:
            self.log(f"⚠️ 写入视觉配置失败：{e}")
            return False

    def _list_mob_sets(self):
        return []

    # ---------- 识别置信度（YOLO 阈值） ----------
    def _read_yolo_conf(self):
        """当前置信度：以 vision_config.json 为准，回退默认 0.85。"""
        try:
            v = float(self._read_vision_cfg().get("yolo_conf", 0.85))
        except Exception:
            v = 0.85
        return max(0.05, min(0.95, v))

    def _on_vision_conf_move(self, _val=None):
        """拖动时只更新数字显示，松手才真正写配置（避免疯狂热重载）。"""
        try:
            self.vision_conf_lbl.config(text="%.2f" % float(self.vision_conf_var.get()))
        except Exception:
            pass

    def _apply_human_idle(self, _e=None):
        """随机发呆开关 -> 存配置并立即推给机器人（2026-10-13 用户要求，默认勾选）。

        文案口径：防止服务器检测行为层问题（挂机时偶尔停一下、像人在操作）。
        """
        try:
            on = bool(self.human_idle_var.get())
        except Exception:
            on = True
        self.cfg["human_idle_on"] = on
        try:
            self.bot.human_idle_on = on
        except Exception:
            pass
        try:
            self._save_cfg(_silent=True)
        except Exception:
            pass
        self.log("随机发呆（防止服务器检测行为层问题）：%s" % ("开" if on else "关"))

    def _apply_stand_jiggle(self, _e=None):
        """站桩防无效化微动设置 -> 存配置并立即推给机器人（2026-10-13 用户要求）。"""
        try:
            on = bool(self.stand_jiggle_var.get())
        except Exception:
            on = True
        try:
            sec = float(str(self.stand_jiggle_sec_var.get()).strip() or 100.0)
        except Exception:
            sec = 100.0
        sec = max(5.0, min(3600.0, sec))
        try:
            self.stand_jiggle_sec_var.set("%.0f" % sec)
        except Exception:
            pass
        self.cfg["stand_jiggle_on"] = on
        self.cfg["stand_jiggle_sec"] = sec
        try:
            self.bot.set_stand_jiggle(on=on, sec=sec)
        except Exception:
            pass
        try:
            self._save_cfg(_silent=True)
        except Exception:
            pass
        self.log("站桩防无效化微动：%s（每 %.0f 秒一次，只打左边=右到左 / 只打右边=左到右）"
                 % ("开" if on else "关", sec))

    def _apply_rope_cd(self, _e=None):
        """爬绳冷却：开关 + 秒数 -> 存配置并立即推给机器人（2026-10-08 用户要求找回）。"""
        try:
            on = bool(self.rope_cd_on_var.get())
        except Exception:
            on = True
        try:
            sec = float(str(self.rope_cd_sec_var.get()).strip() or 6.0)
        except Exception:
            sec = 6.0
        sec = max(0.0, min(300.0, sec))   # 2026-10-08(用户要求): 上限 60 -> 300 秒
        try:
            self.rope_cd_sec_var.set("%.1f" % sec)
        except Exception:
            pass
        self.cfg["rope_cd_on"] = on
        self.cfg["rope_cd_sec"] = sec
        try:
            self.bot.rope_cd_on = on
            self.bot.rope_cd_sec = sec
        except Exception:
            pass
        try:
            self._save_cfg(_silent=True)
        except Exception:
            pass
        self.log("爬绳冷却：%s（%.1f 秒）" % ("开" if on else "关", sec))

    def _apply_vision_conf(self, _e=None):
        """松手：置信度对齐到 0.05 的整数倍，写进 vision_config.json 并热重载。"""
        try:
            raw = float(self.vision_conf_var.get())
        except Exception:
            return
        v = round(round(raw / 0.05) * 0.05, 2)
        v = max(0.05, min(0.95, v))
        try:
            self.vision_conf_var.set(v)      # 滑块吸附到整档
        except Exception:
            pass
        if self._write_vision_cfg({"yolo_conf": v}):
            try:
                self.vision_conf_lbl.config(text="%.2f" % v)
            except Exception:
                pass
            self.log(f"🎯 识别置信度已设为 {v:.2f}（立即生效）")
            if self.vision_status_label is not None:
                try:
                    self.vision_status_label.config(text=f"置信度 {v:.2f}", fg=Theme.ACCENT)
                except Exception:
                    pass

    def _read_vision_backend(self):
        """读取当前识别引擎：以 vision_config.json 为准，回退 config.json。"""
        b = str(self._read_vision_cfg().get("detector_backend", "")).lower()
        if b in ("yolo", "template", "auto"):
            return b
        return str(self.cfg.get("detector_backend", "yolo")).lower()

    def _apply_vision_engine(self, _silent=False):
        """把界面选择的识别引擎写入 vision_config.json 并热重载视觉模块。"""
        _map = {"YOLO": "yolo", "自动": "auto", "模板": "template"}
        label = self.vision_engine_var.get()
        backend = _map.get(label, "template")
        if self._write_vision_cfg({"detector_backend": backend}):
            self.cfg["detector_backend"] = backend
            save_config(self.cfg)
            if not _silent:
                self.log(f"识别引擎已切换为：{label}")
        elif not _silent:
            self.log("⚠️ 切换识别引擎失败")






    def _on_input_backend_pick(self, label):
        """输入方式下拉：选完立刻生效（不用等点开始）。

        四项：本机 · 驱动输入 / 双机 · 网络 / HID 盒子（需自备）
        / 硬件级输入（盒子插在本机 USB）。切换本身很轻
        （只是换一个后端引用 + 起一个后台发送线程），不碰窗口/网络，所以直接在主线程做。
        选到盒子时先把界面上的 IP/端口/协议下发给盒子后端（probe=False，不等网络回包）。
        """
        try:
            from input_driver.input_manager import mode_of, label_of
            _mode = mode_of(label)
        except Exception:
            _mode = "driver"
        # 界面/日志一律用**归一后的**中文名：老配置或代码里如果还传旧文案
        # （历史值里有带上游项目名的写法），也不会被原样显示/写进日志。
        try:
            label = label_of(_mode)
        except Exception:
            pass
        try:
            # 下拉框已经改过变量了；这里再同步一次，保证用代码直接调这个回调时
            # 界面（下拉显示 + 盒子配置区的显示/隐藏）也跟着一致
            self.input_backend_var.set(label)
        except Exception:
            pass
        try:
            self.cfg["input_backend"] = _mode
            if _mode == "vnc":
                self._apply_vnc_input()
            else:
                try:
                    _imv = getattr(getattr(self.bot, "kc", None), "_im", None)
                    if _imv is not None and getattr(_imv, "vnc", None) is not None:
                        _imv.set_vnc_input("")
                except Exception:
                    pass
            if _mode == "hidbox":
                try:
                    self._hidbox_apply_cfg(probe=False)
                except Exception:
                    pass
            if _mode == "hardware":
                # ★ 2026-10-17：选「硬件级输入」时重探一次盒子 ——
                #   程序启动后才把盒子插上是常见情况，不能要求重启程序。
                try:
                    _im = getattr(self.bot.kc, "_im", None)
                    if _im is not None and hasattr(_im, "hardware_recheck"):
                        _im.hardware_recheck(min_interval=0)
                except Exception:
                    pass
            try:
                save_config(self.cfg)
            except Exception:
                pass
            try:
                self.bot.kc.set_input_mode(_mode)
                if _mode == "esp32":
                    self._apply_esp32_cfg()
                    self._probe_esp32()
            except Exception:
                pass
            try:
                self._refresh_input_warn()
            except Exception:
                pass
            # ★ 选完立刻刷新「当前: …」那一行 —— 不能等 0.5 秒轮询，
            #   更不能让它继续显示上一个模式的状态（用户实测的串台就是这个）。
            try:
                self._refresh_input_status_line()
            except Exception:
                pass
            try:
                self._refresh_hidbox_ui()
            except Exception:
                pass
            # ★ 2026-10-21：连接页的行显隐跟着输入方式变
            try:
                self._refresh_dm_page()
            except Exception:
                pass
            self.log("🎮 输入方式已切换为：%s" % label)
            try:
                self._update_conn_status()
            except Exception:
                pass
            try:
                self._update_src_label()
            except Exception:
                pass
        except Exception as e:
            self.log("⚠️ 切换输入方式失败：%r" % e)





    @staticmethod
    def _capture_has_frame(source):
        if source is None:
            return False
        try:
            return source.frame_age() <= 1.5 and source.grab() is not None
        except (AttributeError, TypeError, ValueError):
            return False

    def _capture_status(self, source=None):
        source = self._frame_source if source is None else source
        if self._capture_probe_busy:
            return "connecting", "正在连接采集卡"
        if source is None:
            return "offline", self._capture_error or "等待连接采集卡"
        info = source.info() if hasattr(source, "info") else {}
        signal = info.get("signal_status")
        if signal == "hdcp":
            return "hdcp", "HDMI 受 HDCP 保护"
        if signal == "no_signal":
            return "no_signal", "采集卡已连接，HDMI 无信号"
        if signal == "blank":
            return "blank", "HDMI 当前为黑屏"
        if signal == "crop_searching":
            return "crop_searching", "正在自动寻找游戏窗口"
        if signal == "awaiting" or not self._capture_has_frame(source):
            if not getattr(source, "opened", False):
                return "offline", "采集卡暂未就绪"
            return "awaiting", "等待 HDMI 画面"
        card = getattr(source, "inner", source)
        if getattr(card, "visual_crop", False):
            return "video", "采集画面正常 · 已自动框选"
        return "video", "采集画面正常"

    def _source_ready(self, source):
        state, status = self._capture_status(source)
        return state == "video", status

    def _conn_status_tick(self):
        """独立的小定时器：左上角连接状态每 0.5 秒自己刷新一次。

        ★ 以前只在主 tick 里刷新，主 tick 一旦没及时跑到（刚启动、或被别的
          耗时操作占住），状态就不会变，用户得手动点一下才更新。
          这里单独排一个很轻的定时器，保证"连上就立刻显示"。
        """
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return
        try:
            self._update_conn_status()
        except Exception:
            pass
        # 输入能力也可能中途变化（驱动被卸载/被驱动商店更新），一并刷新
        # ★ 先让输入层真的重新探测一次驱动（内部节流：最多约 2 秒探一次），
        #   再刷新界面 —— 这样"中途装上驱动"也会自己变绿，不用重开程序。
        try:
            _im = getattr(self.bot.kc, "_im", None)
            if getattr(_im, "mode", None) in ("driver", "auto"):
                _im.recheck_driver()
            # HID 盒子同理：盒子中途插上/掉线也要能自己翻状态（内部节流约 5 秒一次，
            # 且只在「输入方式 = HID 盒子」时才真的去探，其它模式一个包都不发）
            if _im is not None and hasattr(_im, "recheck_hidbox"):
                _im.recheck_hidbox()
            self._probe_esp32()
        except Exception:
            pass
        try:
            self._refresh_input_warn()
        except Exception:
            pass
        # ★「当前: …」也跟 0.5 秒轮询一起刷新：它**只读**，不探测、不建设备，
        #   这样驱动/盒子/双机状态中途变化，这一行会自己跟着变。
        try:
            self._update_src_label()
        except Exception:
            pass
        try:
            self._refresh_hidbox_state()
        except Exception:
            pass
        try:
            self.root.after(500, self._conn_status_tick)
        except Exception:
            pass

    def _update_conn_status(self):
        state, text = self._capture_status()
        color = Theme.GOOD if state == "video" else Theme.ACCENT if state == "connecting" else Theme.WARN
        self.lbl_status.config(text=text, fg=color)



    # ---------- 窗口枚举（安全版：跳过无响应窗口） ----------


    def _conn_busy(self, text):
        """连接/扫描期间给用户一个即时反馈（只碰界面，不做重活）。"""
        try:
            self.lbl_status.config(text=text, fg=Theme.ACCENT)
        except Exception:
            pass




    def _load_tpl(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="选择模板", filetypes=[("PNG","*.png")],
                                       initialdir=os.path.dirname(TPL_PATH))
        if p:
            ok, m = self.dot.load(p); self.log(f"{'✅' if ok else '❌'} {m}")

    _BUFF_ROWS_PER_PAGE = 4

    def _show_buff_page(self, page):
        rows_per_page = self._BUFF_ROWS_PER_PAGE
        total_pages = max(1, (len(self.buff_rows) + rows_per_page - 1) // rows_per_page)
        self._buff_page = max(0, min(page, total_pages - 1))
        start = self._buff_page * rows_per_page
        for row in self.buff_rows:
            row["frame"].pack_forget()
        for row in self.buff_rows[start:start + rows_per_page]:
            row["frame"].pack(fill="x", pady=1)
            row["remove"].set_enabled(len(self.buff_rows) > 1)
        self._buff_page_label.configure(text=f"{self._buff_page + 1} / {total_pages}")
        self._buff_prev.set_enabled(self._buff_page > 0)
        self._buff_next.set_enabled(self._buff_page + 1 < total_pages)

    def _add_buff_row(self, key="f1", interval=180, *, show=True):
        row = tk.Frame(self.buff_container, bg=Theme.BG)
        tk.Label(row, text="按键:", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        key_var = tk.StringVar(value=key)
        key_button = KeyBindingButton(row, key_var, width=8, on_change=self._save_key_settings)
        key_button.pack(side="left", padx=(4, 12))
        tk.Label(row, text="间隔:", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        interval_var = tk.StringVar(value=str(interval))
        tk.Entry(row, textvariable=interval_var, width=6, bg="#151525", fg=Theme.TEXT,
                 insertbackground=Theme.ACCENT, font=("Microsoft YaHei", 10)).pack(side="left", padx=(4, 4))
        tk.Label(row, text="秒", bg=Theme.BG, fg=Theme.TEXT2,
                 font=("Microsoft YaHei", 9)).pack(side="left")
        del_btn = ModernButton(row, text="删除", command=lambda r=row: self._remove_buff_row(r),
                               bg_color=Theme.SURFACE, fg_color=Theme.WARN,
                               font=("Microsoft YaHei UI", 9),
                               radius=6, padx=10, pady=2)
        del_btn.pack(side="left", padx=(12, 0))
        self.buff_rows.append({"frame": row, "key_var": key_var, "interval_var": interval_var,
                               "remove": del_btn})
        if show:
            self._show_buff_page((len(self.buff_rows) - 1) // self._BUFF_ROWS_PER_PAGE)
            if not key:
                key_button.record(on_cancel=lambda: self._remove_buff_row(row))

    def _remove_buff_row(self, frame):
        if len(self.buff_rows) <= 1:
            return
        for i, rd in enumerate(self.buff_rows):
            if rd["frame"] == frame:
                saved = bool(rd["key_var"].get())
                self.buff_rows.pop(i)
                frame.destroy()
                self._show_buff_page(self._buff_page)
                if saved:
                    self._save_key_settings()
                return

    def _validate_dur(self, val, default, _silent=False):
        try:
            d = float(val)
            if d < 0.5 or d > 20:
                if not _silent:
                    messagebox.showwarning("提示", f"攻击时长需在0.5~20秒之间，已恢复默认值{default}")
                return default
            return d
        except Exception:
            if not _silent:
                messagebox.showwarning("提示", f"攻击时长格式错误，已恢复默认值{default}")
            return default

    def _get_buffs(self):
        buffs = []
        for rd in self.buff_rows:
            key = rd["key_var"].get()
            if not key:
                continue
            try:
                interval = int(rd["interval_var"].get())
            except Exception:
                interval = 180
            interval = max(10, interval)
            buffs.append({"key": key, "interval": interval})
        return buffs

    def _add_attack_key(self):
        self.akey2.set("")
        self._toggle_atk2(True)
        self._atk2_key_button.record(on_cancel=lambda: self._toggle_atk2(False))

    def _remove_attack_key(self):
        self._toggle_atk2(False)
        self._save_key_settings()

    def _clear_group_attack_key(self):
        self.group_attack_key_var.set("")
        self._save_key_settings()

    def _toggle_atk2(self, show):
        """显示/隐藏攻击键Ⅱ"""
        self._atk2_visible = show
        if show:
            self._atk2_frame.pack(fill="x", padx=8, pady=(0, 2), before=self._atk_note)
            self._btn_add_atk2.grid_remove()
        else:
            self._atk2_frame.pack_forget()
            self._btn_add_atk2.grid()
            self.akey2.set("s")

    def _on_prob_change(self, event=None):
        """攻击键概率变化时，自动计算攻击键Ⅱ概率"""
        try:
            p1 = int(self.atk1_prob_var.get().replace("%", ""))
        except Exception:
            p1 = 50
        p2 = 100 - p1
        self.atk2_prob_var.set(f"{p2}%")

    def _apply_attack_pattern_settings(self):
        label = self.attack_pattern_var.get()
        pattern = next((key for key, name in ATTACK_PATTERN_LABELS.items() if name == label), "normal")
        low, high = resolve_jump_attack_delay(self.jump_attack_low_var.get(), self.jump_attack_high_var.get())
        self.cfg["attack_pattern"] = pattern
        self.cfg["jump_attack_delay_min"] = low
        self.cfg["jump_attack_delay_max"] = high
        self.bot.set_attack_pattern(pattern, low, high)
        panel = getattr(self, "vision_panel", None)
        if panel is not None:
            panel.set_group_attack(pattern == "group")
        return low, high

    def _on_attack_pattern_change(self, *_args):
        low, high = self._apply_attack_pattern_settings()
        self.jump_attack_low_var.set(str(low))
        self.jump_attack_high_var.set(str(high))
        save_config(self.cfg)

    def _apply_normal_attack_interval(self, _event=None, *, save=True):
        values = (self.normal_attack_interval_low_var.get().strip(),
                  self.normal_attack_interval_high_var.get().strip())
        bounds = _parse_fast_move_cooldown(values)
        if any(values) and bounds is None:
            self.normal_attack_interval_notice.config(text="两项填正数，最短 ≤ 最长", fg=Theme.WARN)
            return
        self.normal_attack_interval_notice.config(text="留空自动 · 仅普通单次", fg=Theme.TEXT2)
        if self.bot.normal_attack_interval != bounds:
            self.bot.normal_attack_interval = bounds
            self.cfg["normal_attack_interval"] = list(bounds) if bounds is not None else None
            if save:
                save_config(self.cfg)

    def _collect_key_settings(self):
        self.cfg["attack"] = self.akey.get()
        if self._atk2_visible:
            self.cfg["attack2"] = self.akey2.get()
            try:
                p1 = int(self.atk1_prob_var.get().replace("%", ""))
                self.cfg["attack2_prob"] = 100 - p1
            except Exception:
                self.cfg["attack2_prob"] = 50
        else:
            self.cfg["attack2"] = ""
        self.cfg["jump"] = self.jkey.get()
        self.bot.set_group_attack_key(self.group_attack_key_var.get(),
                                      symmetric_key=self.cfg.get("symmetric_group_attack_key"))
        self.cfg["group_attack_key"] = self.bot.group_attack_key
        self.cfg["dash_key"] = self.dash_key.get()
        self.bot.hp_attack_key = self.hp_attack_key_var.get().strip().lower()
        self.cfg["hp_attack_key"] = self.bot.hp_attack_key
        self.cfg["hp_key"] = self.hp_key_var.get()
        self.cfg["mp_key"] = self.mp_key_var.get()
        self.cfg["potion_hotkey"] = self.potion_hotkey_var.get()
        self.cfg["buffs"] = self._get_buffs()

    def _save_key_settings(self):
        self._collect_key_settings()
        save_config(self.cfg)

    def _apply_fast_move_cooldown(self, mode, *, save=True):
        low, high, error = self._fast_move_cooldown_fields[mode]
        bounds = _parse_fast_move_cooldown((low.get(), high.get()))
        if bounds is None:
            error.config(text="请填大于 0 的秒数，且最短不大于最长")
            error.grid(row=1, column=1, columnspan=4, sticky="w", padx=6)
            return
        error.grid_remove()
        cooldowns = resolve_fast_move_cooldowns(self.cfg.get("fast_move_cooldowns"))
        if cooldowns[mode] != bounds:
            cooldowns[mode] = bounds
            self.cfg["fast_move_cooldowns"] = cooldowns
            self.bot.fast_move_cooldowns = cooldowns
            if save:
                save_config(self.cfg)

    def _save_cfg(self, _silent=False):
        self._collect_key_settings()
        for mode in self._fast_move_cooldown_fields:
            self._apply_fast_move_cooldown(mode, save=False)
        self._apply_attack_pattern_settings()
        self._apply_normal_attack_interval(save=False)
        self.cfg["fast_move"] = (self.fast_move_var.get() == "开")
        self.cfg["move_type"] = self.move_type_var.get()
        try:
            self.cfg["kill_threshold"] = int(self.kill_thresh_var.get())
        except Exception:
            self.cfg["kill_threshold"] = 50
        try:
            self.cfg["hp_threshold"] = int(self.hp_thresh_var.get())
        except Exception:
            self.cfg["hp_threshold"] = 30
        try:
            self.cfg["mp_threshold"] = int(self.mp_thresh_var.get())
        except Exception:
            self.cfg["mp_threshold"] = 20
        self.cfg["attack_min_low"] = self._validate_dur(self.attack_min_low_var.get(), 0.5, _silent=_silent)
        self.cfg["attack_min_high"] = self._validate_dur(self.attack_min_high_var.get(), 2.0, _silent=_silent)
        self.cfg["attack_max_dur"] = self._validate_dur(self.attack_max_var.get(), 3.0, _silent=_silent)
        # 小地图预览开关为纯内存态（默认关），不写入配置；顺带剔除旧版本可能残留的键
        self.cfg.pop("show_minimap", None)
        self.cfg["vision_enabled"] = (self.vision_enabled_var.get() == "开")
        self.cfg["smart_monster"] = (self.smart_monster_var.get() == "开")
        self.cfg["blind_attack"] = (self.blind_attack_var.get() == "开")
        self.cfg["job_type"] = self.job_type_var.get()
        try:
            self.cfg["stand_mode"] = (self.stand_mode_var.get() == "开")
        except Exception:
            pass
        try:
            self.cfg["stand_attack_monster"] = (self.stand_monster_var.get() == "开")
            # ★ 2026-10-12：删掉"左右随机"，认不出的值一律按"只打左边"
            self.cfg["stand_attack_dir"] = {
                "只打左边": "left", "只打右边": "right",
                "左右随机": "left"}.get(self.stand_dir_var.get(), "left")
        except Exception:
            pass

        try:
            self.cfg["lie_enable"] = (self.lie_enable_var.get() == "开")
            self.cfg["lie_interval"] = self._lie_interval_value()
            self.cfg["lie_pass_enable"] = self._lie_pass_on_ui()
        except Exception:
            pass
        # ★ 2026-10-12：自定义红框（X=横向半宽 / Y=高度）落盘；
        #   同时把老的 attack_range 键写成"当前有效的 X"，回退到老版本也不会一下不能用。
        try:
            self.cfg["attack_range_custom"] = (self.attack_custom_var.get() == "开")
            self.cfg["attack_range_x"] = str(self.attack_x_var.get()).strip()
            self.cfg["attack_range_y"] = str(self.attack_y_var.get()).strip()
            _eff = self._resolve_attack_range()
            if _eff is None:
                _eff = self.bot.job_range_px(self.job_type_var.get())
            self.cfg["attack_range"] = str(int(_eff))
        except Exception:
            pass
        _gv = self._resolve_giveup()
        self.cfg["smart_giveup_sec"] = _gv if _gv is not None else 3.0
        self.cfg["smart_fake_enable"] = (self.fake_detect_var.get() == "开")
        try:
            self.cfg["smart_attack_times"] = self._resolve_attack_times()
        except Exception:
            pass
        self.cfg["input_backend"] = self._input_backend_value()
        self.cfg["net_code"] = (self.net_code_var.get() or "").strip()
        # HID 盒子（客户自备）：IP / 端口 / 协议 / 机器码 一起落盘（启动时回填）
        try:
            _hc = self._hidbox_read_ui()
            self.cfg["hidbox_ip"] = _hc["ip"]
            self.cfg["hidbox_port"] = int(_hc["port"])
            self.cfg["hidbox_proto"] = _hc["proto"]
            self.cfg["hidbox_uuid"] = _hc["uuid"]
        except Exception:
            pass
        self.cfg["frame_source"] = "capture_card"
        try:
            self.cfg["capture_index"] = max(0, int(self.capture_index_var.get()))
        except (TypeError, ValueError):
            pass
        save_config(self.cfg)
        # 同步到 bot / 输入层（配置保存即生效，含自动保存）
        try:
            self.bot.set_vision_options(
                enabled=self.cfg.get("vision_enabled", True),
                smart=self.cfg.get("smart_monster", True),
                blind=self.cfg.get("blind_attack", False),
                job=self.cfg.get("job_type", "短手"),
                stand=bool(self.cfg.get("stand_mode", False)),
                stand_monster=bool(self.cfg.get("stand_attack_monster", True)),
                stand_dir=str(self.cfg.get("stand_attack_dir", "left")),

                attack_range=self._resolve_attack_range(),
                attack_range_y=self._resolve_attack_box_y()[0],
                attack_range_y_custom=self._resolve_attack_box_y()[1],
                giveup=self._resolve_giveup(),
                fake_on=(self.fake_detect_var.get() == "开")
            )
        except Exception as e:
            print(f"[WARN] set_vision_options: {e}")
        # ★ 2026-10-08（用户要求）：站桩模式启动时在日志页明确提醒
        if self.cfg.get("stand_mode", False):
            self.log("当前是站桩模式：只会在唯一那个点位站着打（不巡航换点）")
            self.log("掉层后会自动尝试返回（有爬绳点就爬回去，没有就走到点位正下方）")
        try:
            _im = getattr(self.bot.kc, "_im", None)
            # 老配置里的 auto/sendinput 统一归一到 driver（不会再走到系统按键）
            try:
                from input_driver.input_manager import mode_of as _mode_of
                _mode = _mode_of(self.cfg.get("input_backend", "driver"))
            except Exception:
                _mode = "driver"
            self.cfg["input_backend"] = _mode
            # 双机模式：先把被控端地址/配对码喂给网络后端，再切过去
            if _mode == "net" and _im is not None:
                _code = str(self.cfg.get("net_code", "") or "")
                _host = str(self.cfg.get("net_host", "") or "")
                _port = int(self.cfg.get("net_port", 47653) or 47653)
                if _host:
                    _im.set_net(host=_host, port=_port, code=_code)
                elif _code:
                    _im.set_net(code=_code)
            # HID 盒子：把界面上的 IP/端口/协议喂给盒子后端再切过去
            # （probe=False：不在界面线程等网络回包，探测交给后台状态轮询）
            if _mode in ("hidbox", "auto") and _im is not None:
                try:
                    _hc = self._hidbox_read_ui()
                    _im.hidbox_configure(ip=_hc["ip"], port=_hc["port"],
                                         proto=_hc["proto"], uuid=_hc["uuid"], probe=False)
                except Exception:
                    pass
            self.bot.kc.set_input_mode(_mode)
            # ★★★ 2026-10-10（用户要求：「让脚本更智能一点，不要老出问题」）：
            #   选了"当前根本发不出按键"的输入方式时，**自动改用能用的驱动输入**。
            #   否则表现就是"机器人启动了、但人不动、还一直触发防卡死"，用户完全摸不着头脑。
            #   这里不做"假装能用"，而是老实用能用的那一套（下拉框/配置一起改，界面=实际）。
            try:
                _im_now = getattr(self.bot.kc, "_im", None)
                _ok_now = bool(_im_now is None or _im_now.input_available)
                # ★ 2026-10-25：VNC 输入是**后台异步连**的，刚启动时"不可用"是正常的。
                #   绝不能因此把它降级成 driver —— 那会把键鼠打到脚本机自己身上，
                #   而游戏机那边一个指令都收不到（比不跑更糟）。
                if (not _ok_now) and _mode not in ("driver", "vnc", "esp32") and _im_now is not None:
                    _drv_ok = bool(getattr(_im_now, "driver_available", False))
                    if _drv_ok:
                        self.log("⚠️ 输入方式「%s」当前不可用（发不出按键）—— 已自动改用「本机 · 驱动输入」"
                                 % _mode)
                        try:
                            self.bot.kc.set_input_mode("driver")
                            self.cfg["input_backend"] = "driver"
                            try:
                                save_config(self.cfg)
                            except Exception:
                                pass
                            _mode = "driver"
                            self.log("✅ 已切到驱动输入（当前可用=%s）"
                                     % bool(getattr(_im_now, "input_available", True)))
                            # ★★ 2026-10-11（用户实测"好像两种输入方式一起在动"）：
                            #   这里以前只改了 cfg/后端，**没改界面下拉框** —— 界面显示的
                            #   输入方式和实际走的不一致；现在同步把下拉框和状态行改成
                            #   驱动输入，界面 = 实际。
                            try:
                                from input_driver.input_manager import label_of as _label_of
                                self.input_backend_var.set(_label_of("driver"))
                            except Exception:
                                pass
                            try:
                                self._refresh_input_status_line()
                            except Exception:
                                pass
                        except Exception as _sw_e:
                            self.log("⚠️ 自动切换输入方式失败：%r" % (_sw_e,))
            except Exception as _fb_e:
                self.log("⚠️ 自动回退输入方式时出错：%r" % (_fb_e,))
            _ok = bool(_im is None or _im.input_available)
            # ★「当前: …」这一行统一由 _refresh_input_status_line() 画：
            #   它只跟"当前选中的输入方式"走，不会再被 friendly_name() 带偏到别的模式。
            try:
                self._refresh_input_status_line()
            except Exception:
                pass
            # 没有输入能力时：日志留一条（InputManager 内部 15 秒冷却），界面也标红
            if not _ok and _im is not None:
                try:
                    _im.warn_no_input()
                except Exception:
                    pass
            self._refresh_input_warn()
            try:
                # 盒子探测不在这里做（这里是界面线程，等网络回包会卡界面）：
                # 交给 0.5 秒的连接状态轮询 _conn_status_tick -> recheck_hidbox()（内部节流）
                self._refresh_hidbox_state()
            except Exception:
                pass
        except Exception as e:
            print(f"[WARN] set_input_mode: {e}")

    def _resolve_attack_range(self):
        """红框横向半宽：自定义红框开了**且 X 填了** -> 用 X；
        否则返回 None = 用「攻击距离」档位默认值（短手70/中短手117/长手162/超长手280）。
        """
        try:
            if self.attack_custom_var.get() == "开":
                x = self._parse_box_num(self.attack_x_var.get())
                if x:
                    return x
        except Exception:
            pass
        return None

    def _parse_box_num(self, raw):
        """自定义红框输入框 -> 正整数；空 / 非数字 / <=0 都返回 0（= 用默认值）。"""
        try:
            s = str(raw or "").strip()
            if not s:
                return 0
            try:
                v = int(s)
            except ValueError:
                v = int(float(s))  # 兼容旧配置中的小数格式
            return max(0, v)
        except Exception:
            return 0

    def _resolve_attack_box_y(self):
        """返回 (红框高度 or None, 是不是用户自定义的)。

        ★ 只有"自定义红框 开 + Y 填了数"才返回 (Y, True)：
          此时预览红框高度=Y，且打怪时**纵向**也要在红框里才算接战；
          否则 (None, False) = 高度不动、纵向判定也不启用（默认行为完全不变）。
        """
        try:
            if self.attack_custom_var.get() == "开":
                y = self._parse_box_num(self.attack_y_var.get())
                if y:
                    return y, True
        except Exception:
            pass
        # ★ 没开自定义 / Y 留空 -> 用**默认红框高度**（并关掉纵向判定）。
        #   注意这里必须显式给默认值：否则会残留上一次的自定义高度，
        #   用户看到的就是"关掉自定义了红框还是那么矮"。
        return int(getattr(self.bot, "ATTACK_BOX_H_DEFAULT", 78)), False

    def _start(self, _silent=False):
        if vars(self).get("_international_event") is not None:
            self.log("[本地报警] 请处理现场并按「停止报警」，再手动开始")
            return
        if self._map_workshop.recording_route:
            self.tab_bar._on_click(0)
            self.log("请先结束路线录制，再开始巡航。")
            return
        # ★ 2026-10-18：点「开始」要能解除上次失败留下的"永久停止"
        try:
            if getattr(self, "_lie_perm_stop", False):
                self._lie_perm_stop = False
                self.log("🔓 [过测谎] 已解除上次失败留下的「永久停止」，本次会正常检测测谎")
            self._lie_paused = False
            self._lie_pass_on = False
            self._lie_worker_stat = None
        except Exception:
            pass
        # 点开始后自动跳到「日志」页，方便看运行输出
        try:
            self._section_bars[self.tab3]._on_click(0)
            self.tab_bar._on_click(self.LOG_TAB)
        except Exception:
            pass
        # ★★★ 2026-10-11：点「开始」必须确保主心跳在跑。
        #   双机模式没有游戏窗口时心跳以前不会启动，于是"点开始角色一步不动"。
        #   正常情况（App 建好就跑）这里是空操作；只有心跳意外死掉时才兜底重启。
        try:
            self._ensure_tick_loop()
        except Exception:
            pass
        ready, status = self._source_ready(self._frame_source)
        if not ready:
            self.log(f"无法开始：{status}")
            if not _silent:
                messagebox.showwarning("采集卡画面未就绪", status)
            return
        if self._cw_map_catalog and not self._workshop_locked_map():
            self.log("请先在顶部确认并锁定当前地图。")
            if not _silent:
                messagebox.showinfo("确认地图", "请在顶部核对识别结果，再点「确认锁图」。")
            return
        if self._input_backend_value() == "esp32" and not self.bot.kc.input_available:
            im = getattr(self.bot.kc, "_im", None)
            status = (im.esp32_status() if im is not None else "ESP32-S3 输入模块未加载。")
            self.log(str(status))
            if not _silent:
                messagebox.showwarning("ESP32-S3 键鼠板未就绪", str(status))
            return
        if (self.bot.kc.board_jump_selected() and self.bot.attack_pattern == "jump"
                and not self.bot.kc._im.esp32_jump_available()):
            status = "跳跃后攻击需要支持板端计时的 ESP32-S3 固件。"
            self.log(status)
            if not _silent:
                messagebox.showwarning("ESP32-S3 固件需更新", status)
            return
        vision_ready = self._vision_switch_on() and self._ensure_vision_panel(auto_start=True, quiet=True)
        try:
            problem = ""
            if not self._on_map(_silent=_silent):
                problem = "当前地图加载失败，请核对锁图和地图设置。"
            elif self.bot.wps:
                if self.dot.tpl is None:
                    problem = "请先加载小地图黄点模板。"
            elif not self.bot.can_start_without_waypoints():
                problem = "当前地图没有可用的巡航点。请开启智能打怪和视觉识别，或设置巡航点。"
            elif not vision_ready:
                problem = "视觉识别未能启动，请在日志中查看原因。"
            if problem:
                self.log(f"无法启动：{problem}")
                if not _silent:
                    messagebox.showwarning("无法启动", problem)
                return
            # 点击开始：运行时长清零并重新计时
            self._run_accum = 0.0
            self._run_seg_start = time.monotonic()
            self.lbl_runtime.config(text="运行时长: 00:00:00", fg=Theme.ACCENT)
            self._last_hp = None  # 重置血量基准，避免重启后误触发反击
            self._mp_zero_since = None  # 重置蓝量归零计时
            self._hp_zero_start = None  # 重置死亡计时，避免残留值导致误判
            self._zero_alerted = False
            self._mp_alerted = False    # 重置空蓝停止标志
            self._save_cfg(_silent=_silent)
            if not self.cfg.get("international_alert_enabled"):
                # ★★★ 2026-10-14（用户要求）：**点开始挂机的这一刻就开始预热过测谎定位器**，
                #   做到"随时可以立刻启动"（弹窗只给 3 秒反应时间）。
                try:
                    self._lie_pass_preheat()
                except Exception:
                    pass
                # 测谎检测：**常驻**（不受开关控制 —— 必须能检测到才能给过测谎程序让路）；
                # 开关只管"检测到之后要不要播放声音"（用户 2026-10-10 明确）。
                try:
                    la = self._lie_alert()
                    if la is not None:
                        la.set_interval(self._lie_interval_value())
                        la.set_sound(self.lie_enable_var.get() == "开")
                        la.set_enabled(True)         # ★ 常驻检测
                        la.set_active(True)          # ★ 脚本开始跑 -> 允许检测
                        la.start()
                        self.log("[测谎] 检测已常驻（每 %s 一次；声音=%s）"
                                 % (self.lie_interval_var.get(), self.lie_enable_var.get()))
                except Exception as _e:
                    self.log("[测谎] 启动失败：%s" % str(_e)[:80])
            self.bot.set_akey(self.akey.get())
            # 修复：开始时必须把界面选择的跳跃键同步给bot，否则bot一直用默认alt，改键后不会跳
            self.bot.set_jkey(self.jkey.get())
            # ★★★ 2026-10-08（用户反馈："站桩模式又不会加蓝和血了，你的闸门总是坏事"）：
            #   站桩闸门 refresh_keys 是按 bot.hp_key / bot.mp_key 来"放行药水键"的，
            #   但主程序**从来没有把这两个键推给 bot**（界面上的药水按钮是直接
            #   kc.tap(界面变量) 按的，不需要 bot 知道）。于是 getattr(b, "hp_key") 永远是 None
            #   -> 药水键（默认 shift/ctrl）没被移出"位移键"名单 -> 站桩下点按被当位移拒掉
            #   -> "使用蓝药"日志在刷、MP 却不动。
            #   这里补上推送（纯新增，不改任何原有行为）。
            try:
                self.bot.hp_key = self.hp_key_var.get()
                self.bot.mp_key = self.mp_key_var.get()
            except Exception:
                pass
            if self._atk2_visible:
                try:
                    prob2 = int(self.atk2_prob_var.get().replace("%", "")) / 100.0
                except Exception:
                    prob2 = 0.5
                self.bot.set_akey2(self.akey2.get(), prob2)
                self._on_prob_change()
            else:
                self.bot.set_akey2("", 0)
            self.bot.set_buffs(self._get_buffs())
            self.bot.set_attack_duration(
                self._validate_dur(self.attack_min_low_var.get(), 0.5, _silent=_silent),
                self._validate_dur(self.attack_min_high_var.get(), 2.0, _silent=_silent),
                self._validate_dur(self.attack_max_var.get(), 3.0, _silent=_silent)
            )
            # M12修复：set_fast_move 必须在 bot.start() 之前设置，避免启动后短暂窗口期使用旧配置
            self.bot.set_fast_move(
                self.fast_move_var.get() == "开",
                self.move_type_var.get(),
                self.dash_key.get(),
                self.cfg.get("fast_move_cooldowns"),
            )
            # 问题3修复：bot.start()可能因无航点失败，失败时恢复按钮，不进入"伪运行"
            self._capture_run_paused = False
            if getattr(self.bot.kc, "_alert_inputs_paused", False):
                self.bot.kc._alert_inputs_paused = False
            if not self.bot.start():
                if not _silent:
                    messagebox.showwarning("无法启动", "脚本启动失败：未设置可用的巡航航点。")
                else:
                    self.log("⚠️ 自动恢复失败：脚本启动失败，无可用巡航航点")
                self.btn_start.config(state="normal", text="开始")
                self.btn_stop.config(state="disabled")
                return
            self.btn_start.config(state="disabled", text="运行中...")
            self.btn_stop.config(state="normal")
        except Exception as e:
            import traceback
            err = traceback.format_exc()
            print(f"[ERROR] _start 异常: {e}\n{err}")
            try:
                self.log(f"❌ 启动失败: {e}")
            except Exception:
                logger.exception("Unexpected error")
            if not _silent:
                messagebox.showerror("启动失败", str(e))

    def _stop_lie(self):
        try:
            la = getattr(self, "_lie", None)
            if la and la != "err":
                la.set_active(False)     # ★ 脚本停了 -> 不再检测
                la.stop()
        except Exception:
            pass

    def _stop(self):
        self._capture_run_paused = False
        self.bot.stop()
        if self.vision_panel is not None:
            self.vision_panel.set_stationary_directional_combat(False)
        self._stop_lie()          # 脚本停止 -> 测谎提醒也停
        self.btn_start.config(state="normal", text="开始")
        self.btn_stop.config(state="disabled")

    def _capture_actions_ready(self):
        source = self._frame_source
        state, _ = self._capture_status(source)
        issue = getattr(source, "capture_issue", None)
        if state == "hdcp":
            self.log("HDMI 输入显示 HDCP 保护，已停止运行。")
            self._stop()
            return False
        reason = state if state != "video" else ""
        if not reason and callable(issue):
            reason = issue()
        if reason:
            if not getattr(self, "_capture_run_paused", False):
                self._capture_run_paused = True
                self.bot.set_vision(None)
                self.bot._smart_exit(None)
                self.bot.kc.clear_burst()
                self.bot._hp_attack_until = 0.0
                self.bot._attack_jump_until = 0.0
                self.bot._stand_attack_jump_until = 0.0
                self.bot._jp_seq = None
                if self.bot.wps and self.bot.st in (self.bot.CRUISE, self.bot.ATTACK):
                    self.bot.st = self.bot.CRUISE
                    self.bot._enter_nav_horiz()
                message = {"frozen": "采集画面持续无变化", "no_signal": "HDMI 无信号",
                           "blank": "HDMI 当前为黑屏", "crop_searching": "正在自动寻找游戏窗口"}.get(
                    reason, "等待新的 HDMI 画面")
                self.log(f"{message}，已暂停操作。")
            self.bot._nav_pause_freeze()
            return False
        if getattr(self, "_capture_run_paused", False):
            self._capture_run_paused = False
            self.bot._nav_pause_freeze()
            self.log("采集画面已恢复，继续运行。")
        return True

    def _refresh_stationary_combat_lease(self, actions_ready):
        panel = self.vision_panel
        bot = self.bot
        if actions_ready:
            blocker = bot._stationary_symmetric_combat_blocker()
        else:
            blocker = "capture_actions_unready" if bot.run else "stopped"
        panel.set_stationary_symmetric_combat(blocker is None)

        map_id = panel._nearby_map[0]
        lease = panel._stationary_symmetric_combat_lease
        previous = getattr(self, "_stationary_lease_review", None)
        self._stationary_lease_review = (panel, lease) if map_id == "010004134" and lease else None
        if map_id != "010004134" or previous is None or previous[0] is not panel:
            return
        previous_start, previous_deadline = previous[1]
        if lease is not None and lease[0] == previous_start:
            return

        now = time.monotonic()
        if blocker is not None:
            reason = blocker
        elif lease is None:
            reason = "panel_group_disabled"
        else:
            reason = "refresh_deadline_elapsed" if lease[0] >= previous_deadline else "panel_lease_reset"
        timing = (bot._vision or {}).get("timing") or {}
        capture = timing.get("captured_mono")
        capture_text = f"{capture:.6f}" if capture is not None else "-"
        bot._log_combat_sample(
            "站桩群攻租约 event=lease_end", bot._vision_player(), None,
            detail=(f" map={map_id} reason={reason} nav_state={bot.sub_st or '-'}"
                    f" lease_start_mono_s={previous_start:.6f} lease_deadline_mono_s={previous_deadline:.6f}"
                    f" observed_mono_s={now:.6f} expired={int(now >= previous_deadline)}"
                    f" restarted={int(lease is not None)}"
                    f" capture_mono_s={capture_text} capture_epoch={timing.get('capture_epoch', '-')}")
        )

    def _tick(self):
        global _KAMI_EXIT_FLAG
        try:
            self._tick_last = time.time()
        except Exception:
            pass
        try:
            if getattr(self, "cfg", {}).get("international_alert_enabled"):
                try:
                    self._poll_international_alert()
                except Exception:
                    logger.exception("本地报警监控异常")
            elif getattr(self, "_international_event", None) is None:
                try:
                    self._lie_pass_tick()
                except Exception:
                    pass

            # ★ 2026-10-14（用户反馈）：预览窗口关掉后，下拉框要自动变"关"。
            #   面板的 X 按钮走的是 hide()，界面上那个下拉框不会自己知道，这里同步一下。
            try:
                _vp2 = getattr(self, "vision_panel", None)
                if _vp2 is not None and getattr(self, "_cmb_vision_win", None) is not None:
                    _live = bool(getattr(_vp2, "visible", False))
                    _cur = str(self.vision_win_var.get()).strip() == "开"
                    if _live != _cur:
                        # 只改显示；回调本身是幂等的（状态一致时什么都不做），不会循环
                        self.vision_win_var.set("开" if _live else "关")
            except Exception:
                pass

            # ★ 2026-10-14（用户反馈）：确保预览窗口**只有一个** ——
            #   如果窗口已经不存在（异常退出/被销毁），把引用清掉，允许重新建；
            #   只要窗口还活着就复用，绝不新建第二个。
            try:
                _vp3 = getattr(self, "vision_panel", None)
                if _vp3 is not None:
                    _w3 = getattr(_vp3, "window", None)
                    _alive = bool(_w3 is not None and _w3.winfo_exists())
                    if not _alive:
                        try:
                            _vp3.destroy()
                        except Exception:
                            pass
                        self.vision_panel = None
                        self._cap_kind_logged = False
            except Exception:
                pass
            # ★ 2026-10-14（用户要求）：每 10 分钟自动清一次内存（不打扰挂机）
            try:
                self._mem_clean_tick()
            except Exception:
                pass
            # ★ 2026-10-14（用户要求）：启动时自动拉满性能（只做一次）
            try:
                if not getattr(self, "_perf_boosted", False):
                    self._perf_boosted = True
                    self._boost_performance()
                    try:
                        self._clean_stale_temp()      # 顺手清掉自己遗留的解压目录
                    except Exception:
                        pass
                    try:
                        self._cap_data_dirs()          # 脚本自身数据的体积保险
                    except Exception:
                        pass
            except Exception:
                pass
            # ★ 2026-10-14（用户要求）：连接窗口后会自动显示画面，
            #   这时报**一条**采集方式（DXGI 加速 / 普通抓屏），之后不再打印。
            try:
                if not getattr(self, "_cap_kind_logged", False):
                    _vp3 = getattr(self, "vision_panel", None)
                    _cap3 = getattr(_vp3, "cap", None) if _vp3 is not None else None
                    _k3 = getattr(_cap3, "cap_kind", None) if _cap3 is not None else None
                    if _k3:
                        self._cap_kind_logged = True
                        self.log("🧭 画面采集方式 = %s"
                                 % ("DXGI 加速" if _k3 == "dxgi" else "普通抓屏（DXGI 不可用）"))
            except Exception:
                pass
            # ★ 2026-10-14：每 10 秒复查一次客户区尺寸（只提醒；超过 3 条不再打印）
            try:
                if time.monotonic() - float(getattr(self, "_res_chk_t", 0.0)) > 10.0:
                    self._res_chk_t = time.monotonic()
                    self._check_client_resolution()
            except Exception:
                pass
            # C2修复：心跳连续失败触发退出标志，执行完整清理后退出
            if _KAMI_EXIT_FLAG.is_set():
                self.log("⏹️ 卡密验证心跳失败，执行完整清理后退出")
                try:
                    self._perform_full_cleanup()
                except Exception:
                    logger.exception("kami 退出清理异常")
                self.root.destroy()
                return

            # root 已销毁时停止调度
            if not self.root.winfo_exists():
                return

            # 1. 窗口是否存在？若已关闭或句柄失效，立即停止脚本
            #    （双机模式下画面不依赖窗口，所以跳过这两项检查）
            _has_fs = getattr(self, "_frame_source", None) is not None
            if self.hwnd and not _has_fs and not win32gui.IsWindow(self.hwnd):
                if self.bot.run:
                    self.log("❌ 游戏窗口已关闭或句柄失效，自动停止脚本")
                    self.bot.stop()
                    self.btn_start.config(state="normal", text="开始")
                    self.btn_stop.config(state="disabled")
                self._schedule_next_tick()
                return

            # 2. 窗口最小化处理（双机模式下画面不依赖窗口，跳过）
            if self.hwnd and not _has_fs and win32gui.IsIconic(self.hwnd):
                if self.bot.run:
                    # 仅在脚本“运行中”才保持游戏最大化：自动暂停并恢复窗口（窗口恢复后自动续跑）
                    self.log("⚠️ 窗口最小化，自动暂停并尝试恢复窗口")
                    self._was_running = True
                    self.bot.stop()
                    self.btn_start.config(state="normal", text="开始")
                    self.btn_stop.config(state="disabled")
                    try:
                        win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
                        win32gui.SetForegroundWindow(self.hwnd)
                    except Exception:
                        pass
                # 脚本已停止时允许用户自由最小化，不再强制恢复窗口；两种情况都照常更新时长/自动保存
                self._update_runtime()
                if time.monotonic() - self._last_save_time > 600:
                    self._save_cfg(_silent=True)  # M5修复：自动保存时静默，防止弹窗冻结
                    self._last_save_time = time.monotonic()
                self._schedule_next_tick()
                return

            # 3. 窗口已恢复（非最小化），检查是否需要自动重启
            if self._was_running:
                self._was_running = False
                # m4修复：恢复前重置异常计数，避免在异常状态下启动
                self._tick_error_count = 0
                if self.hwnd and not self.bot.run:
                    self.log("🔄 窗口恢复，自动重新开始")
                    self._start(_silent=True)

            # 4. 自动保存配置
            if time.monotonic() - self._last_save_time > 600:
                self._save_cfg(_silent=True)  # M1修复：自动保存静默，防止弹窗冻结
                self._last_save_time = time.monotonic()

            # 5. 更新运行时长
            self._update_runtime()
            # 5a. 执行后台线程排进队列的 UI 回调（配对完成等）
            #     兜底 _ui_post：跨线程 after() 失败时也不会把界面卡在中间状态
            self._drain_ui_queue()
            # 5b. 刷新「输入/画面」来源指示（每 tick 一次，串流状态/帧率实时可见）
            self._update_src_label()
            # 5c. 左上角连接状态：有推流/采集卡也算已连接（双机模式没有窗口）
            self._update_conn_status()

            # 6. 主逻辑：运行中 vs 未运行
            actions_ready = self.bot.run and self._capture_actions_ready()
            if self.vision_panel is not None:
                self._refresh_stationary_combat_lease(actions_ready)
                if not actions_ready:
                    self.vision_panel.set_stationary_directional_combat(False)
            if actions_ready:
                if self.bot._detection_thread is not None and not self.bot._detection_thread.is_alive():
                    self.log("⚠️ 检测线程已死，自动重启")
                    self.bot.start_detection_thread()
                # 注入最新视觉结果（玩家位置 + 怪物框），供智能打怪/反击使用
                if self.vision_panel is not None and self.bot.vision_enabled:
                    try:
                        self.bot.set_vision(self.vision_panel.latest())
                    except Exception:
                        self.bot.set_vision(None)
                else:
                    self.bot.set_vision(None)
                r = self.bot.update()
                if self.vision_panel is not None:
                    expires_at = self.bot._stationary_directional_combat()
                    self.vision_panel.set_stationary_directional_combat(expires_at is not None, expires_at=expires_at)
                attack = getattr(self.bot, "_monster_attack", None)
                if self.vision_panel is not None and attack is not None:
                    self.vision_panel.report_monster_attack(attack)
                self._update_ui(r)
                        #   看起来像脚本没真正跑起来"）：加一个**可选**状态诊断，
                #   config.json 里写 "debug_state": true 才生效（默认关，不打扰别人）。
                #   它每 3 秒打一行"状态机到底在不在跑、跑在哪个状态、按着什么键"，
                #   用来区分两种完全不同的故障：
                #     · 有 [状态] 行、st/sub 在变      -> 脚本在跑，是"最后一跳没被游戏接受"
                #     · 有 [状态] 行、一直 st=attack  -> 脚本在跑，只是被智能打怪接管
                #       （防卡死在此期间是**故意冻结**的，所以不会刷防卡死，见 _check_stuck）
                #     · 一条 [状态] 都没有             -> 主心跳/状态机真的没跑，是我们这边的问题
                try:
                    if self.cfg.get("debug_state", False):
                        _nowdbg = time.monotonic()
                        if _nowdbg - getattr(self, "_dbg_state_t", 0.0) >= 3.0:
                            self._dbg_state_t = _nowdbg
                            try:
                                _held = ",".join(sorted(self.bot.kc.get_pressed() or [])) or "-"
                            except Exception:
                                _held = "?"
                            self.log("[状态] run=%s st=%s sub=%s 智能打怪=%s 防卡死冻结=%s "
                                     "坐标=%s 按住=%s"
                                     % (self.bot.run, self.bot.st, self.bot.sub_st,
                                        bool(getattr(self.bot, "_smart_active", False)),
                                        bool(getattr(self.bot, "_stuck_frozen", False)),
                                        self.bot.last, _held))
                except Exception:
                    pass
                # 右上角小地图实时预览：纯内存开关（默认关、不持久化），且只在“小地图”页渲染，避免无谓的 PIL/Tk 开销
                if self._mm_preview_on and self._cur_tab == self.COORD_TAB:
                    mm = r.get("minimap_img")
                    if mm is not None:
                        self._disp_mm(mm, player_pos=r.get("position"))
                self._check_hp_mp(r.get("hp", -1), r.get("mp", -1))
            elif not self.bot.run:
                # M3: 未运行时不调用 dot.detect()，避免与检测线程竞争
                self._update_mm()
            # C3: tick 成功完成，重置异常计数
            self._tick_error_count = 0
        except Exception as e:
            # MAJOR修复：整个错误处理体包裹在内层try/except中，
            # 防止错误处理自身抛异常导致_schedule_next_tick()不被执行、tick循环永久死亡
            try:
                import traceback
                err_msg = f"[ERROR] tick异常: {e}\n{traceback.format_exc()}"
                print(err_msg)
                try:
                    self.log(f"❌ 脚本异常: {e}")
                except Exception:
                    pass

                self._tick_error_count += 1
                if self._tick_error_count >= 5:
                    self.log("⚠️ 连续异常超过5次，自动停止脚本")
                    self.bot.stop()
                    self.btn_start.config(state="normal", text="开始")
                    self.btn_stop.config(state="disabled")
                    self._tick_error_count = 0
                else:
                    self.log("🔄 尝试自动恢复")
                    self.bot.kc.release_all()
                    # 重置子状态，避免卡在CLIMBING/VERT_ALIGN等状态反复报错
                    if self.bot.run:
                        self.bot.sub_st = self.bot.NAV_HORIZ
                        self.bot._stuck_last_x = None
                        self.bot._stuck_phase = "none"
                        self.bot._vert_phase = None
                        self.bot._vert_attempts = 0
                        # M6: 重置超时计时器，避免恢复后立即超时
                        self.bot._vert_t0 = time.monotonic()
                        self.bot._nav_t0 = time.monotonic()
                        # 重置爬绳/下跳相关计时器，避免残留值导致恢复后行为异常
                        self.bot._climb_jump_t = 0
                        self.bot._climb_fail_count = 0
                        self.bot._climb_t0 = time.monotonic()  # M2修复：同步重置爬绳超时计时器
                        self.bot._jkey_pressed = False
                        self.bot._jump_fail_count = 0
                        self.bot._jd_phase = 0
                        self.bot._jd_phase_t = None
                        self.bot._jump_start_y = None
            except Exception:
                pass
        self._schedule_next_tick()

    def _ensure_tick_loop(self):
        """启动主心跳 tick 与两个配套定时器 —— **全局只启动一次**。

        ★★★ 2026-10-11（用户实测：双机模式配对成功后点「开始」，画面出来了、
          角色却一步不动、被控端日志「强制释放 0 个按键」）：
          主心跳 tick 以前只在「连接游戏窗口」那条路（_connect_heavy）里启动。
          双机模式（局域网推流/采集卡）脚本机上没有游戏窗口，用户不会去连窗口 ->
          _tick 永远不跑 -> bot.update() 不被调用 -> 状态机停在 start_delay、
          一个按键都不发。而检测线程（bot.start() 里起的）照常在跑、预览窗也自动
          弹出来了，所以"看着像在跑，其实一步没动"。
          用户手动切一次「本机窗口」时 _find() 连上了窗口，_connect_heavy 才把心跳
          启动 —— 这就是"切回本机窗口、再切局域网推流、点开始就会动"的原因。
          现在心跳独立出来：程序建好就跑，_start 里也再兜一次。
        """
        if getattr(self, "_tick_started", False):
            return
        self._tick_started = True
        try:
            self._tick()
        except Exception:
            logger.exception("启动主心跳失败，改用定时器重试")
            try:
                self.root.after(500, self._tick)
            except Exception:
                pass
        try:
            self.root.after(120, self._potion_loop)      # 独立快速吃药循环，只启动一次
        except Exception:
            pass
        try:
            # 左上角连接/输入状态独立刷新（不依赖主 tick，保证连上就立刻变）
            self.root.after(300, self._conn_status_tick)
        except Exception:
            pass
        try:
            # ★ 2026-10-25：上次输入方式是 VNC 的话，启动后自动把 VNC 指令通道连上
            #   （以前这个方法没被调用，重启后键鼠会静默退回 driver）
            self.root.after(1500, self._vnc_input_at_start)
        except Exception:
            pass

    def _schedule_next_tick(self):
        """安全调度下一次 tick，root 已销毁时不调度"""
        try:
            if self.root.winfo_exists():
                delay = 200
                if (self.bot.run and self.bot.smart_monster and self.bot.vision_enabled
                        and self.bot.st == self.bot.CRUISE and self.bot.sub_st in (None, self.bot.NAV_HORIZ)):
                    delay = 70 if self.bot._smart_active else 120
                self.root.after(delay, self._tick)
        except Exception:
            pass

    def _draw_bar(self, canvas, pct_label, percent, color):
        try:
            canvas.delete("all")
            w = canvas.winfo_width()
            h = canvas.winfo_height()
            if w < 10: w = 140
            if h < 5: h = 14
            fill_w = int(w * max(0, min(100, percent)) / 100)
            if fill_w > 0:
                canvas.create_rectangle(0, 0, fill_w, h, fill=color, outline="")
            pct_label.config(text=f"{percent}%")
        except Exception:
            pass

    def _update_hp_bar(self, percent):
        self._draw_bar(self.hp_canvas, self.hp_pct, percent, "#FF1744")

    def _update_mp_bar(self, percent):
        self._draw_bar(self.mp_canvas, self.mp_pct, percent, "#2979FF")

    def _check_hp_mp(self, hp, mp):
        try:
            if hp >= 0:
                self._update_hp_bar(hp)
                if self._last_hp is not None and hp < self._last_hp and self.bot.run:
                    if self.bot.st == self.bot.CRUISE:
                        self.log(f"🩸 血量减少: {self._last_hp}% → {hp}%")
                        # 掉血后可在下一轮智能攻击追加指定键。
                        try:
                            self.bot.notify_hp_drop()
                        except Exception:
                            pass
                        if random.random() < 0.60:
                            self.bot.trigger_road_attack()
                self._last_hp = hp
            if mp >= 0:
                self._update_mp_bar(mp)
            now = time.monotonic()

            # 血量归零：连续 HP_ZERO_STOP_SEC 秒仍为0才判定死亡（原 5 秒太激进）
            # ★ 护栏：HP 与 MP "同时都读到 0" 更可能是血蓝条识别失败（不是真死），
            #   这种情况不计入死亡计时 —— 这正是用户反馈的那次故障的样子。
            if hp == 0 and self.bot.run and mp is not None and mp == 0:
                self._hp_zero_start = None          # 疑似识别失败：清零计时，不判死
            elif hp == 0 and self.bot.run:
                if self._hp_zero_start is None:
                    self._hp_zero_start = now  # 开始计时
                elif (now - self._hp_zero_start >= float(self.cfg.get("hp_zero_stop_sec", 30.0))
                      and not self._zero_alerted):
                    self._zero_alerted = True  # 置位，防止任何情况下重复弹窗
                    self._hp_zero_start = None
                    self.log("☠️ 血量连续%d秒为0，检测到角色死亡，停止脚本"
                             % int(float(self.cfg.get("hp_zero_stop_sec", 30.0))))
                    self.bot.stop()
                    self.btn_start.config(state="normal", text="开始")
                    self.btn_stop.config(state="disabled")
                    self._ui_post(lambda: messagebox.showerror("脚本已停止",
                                                               "血量持续为 0，请检查角色状态后再启动。"))
                    return
            elif hp > 0:
                # C2修复：真正回血时重置死亡计时
                self._hp_zero_start = None
            elif hp < 0:
                # C2修复：检测失败时同样重置，避免误累积导致误判死亡
                self._hp_zero_start = None

            # MP 逻辑独立于 HP
            if mp == 0 and self.bot.run and hp is not None and hp == 0:
                self._mp_zero_since = None          # 血蓝同时为0：疑似识别失败，不判"没蓝药"
            elif mp == 0 and self.bot.run:
                if self._mp_zero_since is None:
                    self._mp_zero_since = now
                elif now - self._mp_zero_since >= 30.0 and not self._mp_alerted:
                    # 问题2修复：蓝量连续30秒为0（没蓝药），停止脚本并提示
                    self._mp_alerted = True
                    self._mp_zero_since = None
                    self.log("蓝量连续 30 秒为 0，已停止运行")
                    self.bot.stop()
                    self.btn_start.config(state="normal", text="开始")
                    self.btn_stop.config(state="disabled")
                    self._ui_post(lambda: messagebox.showerror("脚本已停止", "蓝量持续为 0，请恢复蓝量后再启动。"))
                    return
            elif mp > 0:
                # C2修复：只有真正回蓝(mp>0)才重置；检测失败(mp<0)同样重置，避免误判
                self._mp_zero_since = None
            elif mp < 0:
                # C2修复：检测失败时同样重置蓝量归零计时，避免误判
                self._mp_zero_since = None

            # 实际吃药按键已移到独立的 _potion_loop（120ms，分级冷却，响应更快）
        except Exception as e:
            print(f"[ERROR] _check_hp_mp: {e}")

    def _toggle_auto_potion(self):
        self._auto_potion_on = not self._auto_potion_on
        enabled = self._auto_potion_on
        self._auto_potion_btn.base = Theme.ACCENT_BG if enabled else Theme.SURFACE
        self._auto_potion_btn.set_text("自动补药：开" if enabled else "自动补药：关")
        self.log("已开启自动补血补蓝" if enabled else "已关闭自动补血补蓝")

    def _on_potion_shortcut(self, event):
        if f"Ctrl+{event.keysym}" != self.potion_hotkey_var.get():
            return None
        if event.keysym != self._potion_key_down:
            self._potion_key_down = event.keysym
            self._toggle_auto_potion()
        return "break"

    def _release_potion_shortcut(self, event):
        if event.type == tk.EventType.FocusOut or event.keysym == self._potion_key_down:
            self._potion_key_down = None

    def _potion_loop(self):
        """吃药循环（120ms）。

        ★ 按用户要求【简化到最简】：低于阈值就按一次，固定 1 秒冷却。
          之前那套"危急分级 / 0.8 秒补按 / 确认回血"的分支越多越容易出问题，
          现在只保留最核心的一条：低了就吃，吃完 1 秒内不重复按。
        """
        try:
            if (self._auto_potion_on and self.root.winfo_exists() and self.bot.run and
                    not self._capture_run_paused and self._source_ready(self._frame_source)[0] and
                    self._frame_source.grab_action_frame() is not None and
                    getattr(self.bot, "_detection_thread", None) is not None):
                _r = self.bot._detection_thread.get_all_results(with_dot_time=True)
                hp, mp = _r[5], _r[6]
                now = time.monotonic()
                if not 0 <= now - _r[7] <= 0.35:
                    return
                COOLDOWN = 1.0
                # ---- 血药：低于阈值就吃 ----
                if hp is not None and hp >= 0:
                    try:
                        hp_thresh = int(self.hp_thresh_var.get())
                    except Exception:
                        hp_thresh = 30
                    if hp < hp_thresh and (now - self._last_hp_potion) >= COOLDOWN:
                        self.bot.kc.tap(self.hp_key_var.get())
                        self._last_hp_potion = now
                        self.log(f"💊 血量 {hp}% < {hp_thresh}%，使用血药")
                # ---- 蓝药：低于阈值就吃 ----
                if mp is not None and mp >= 0:
                    try:
                        mp_thresh = int(self.mp_thresh_var.get())
                    except Exception:
                        mp_thresh = 20
                    if mp < mp_thresh and (now - self._last_mp_potion) >= COOLDOWN:
                        self.bot.kc.tap(self.mp_key_var.get())
                        self._last_mp_potion = now
                        self.log(f"💧 蓝量 {mp}% < {mp_thresh}%，使用蓝药")
        except Exception as e:
            print(f"[ERROR] _potion_loop: {e}")
        finally:
            try:
                if self.root.winfo_exists():
                    self.root.after(120, self._potion_loop)
            except Exception:
                pass

    @staticmethod
    def _fmt_runtime(sec):
        sec = int(max(0, sec))
        h = sec // 3600; m = (sec % 3600) // 60; s = sec % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _update_runtime(self):
        try:
            now = time.monotonic()
            if self.bot.run:
                if self._run_seg_start is None:
                    self._run_seg_start = now
                total = self._run_accum + (now - self._run_seg_start)
            else:
                # 停止/暂停：把当前段结算进累计值并冻结显示
                if self._run_seg_start is not None:
                    self._run_accum += now - self._run_seg_start
                    self._run_seg_start = None
                total = self._run_accum
            self.lbl_runtime.config(text=f"运行时长: {self._fmt_runtime(total)}")
        except Exception:
            pass

    def _update_ui(self, r):
        if not r: return
        p, c, ok = r.get("position"), r.get("confidence",0.0), r.get("found",False)
        if ok and p:
            self.lbl_pos.config(text=f"坐标: ({p[0]},{p[1]})", fg=Theme.GOOD)
            self.lbl_conf.config(text=f"可信度: {c:.3f}", fg=Theme.GOOD)
            self.lbl_lock.config(text="小地图: 已定位", fg=Theme.ACCENT)
        else:
            self.lbl_pos.config(text="坐标: --", fg=Theme.WARN)
            self.lbl_conf.config(text="可信度: --", fg=Theme.TEXT2)
            self.lbl_lock.config(text="小地图: --", fg=Theme.TEXT2)

    def _update_mm(self):
        if not self._source_ready(self._frame_source)[0]:
            return
        try:
            if self.bot._detection_thread is not None and self.bot._detection_thread.is_alive():
                # ★ 以前这里把 img 写死成 None，于是【运行中】小地图预览永远不显示
                #   （只有"预览已开启，正在等待画面…"）。检测线程其实一直在算这张图，
                #   直接从它那儿取回来用即可；顺带把分数也取回来，
                #   否则"可信度"会一直显示 0.000。
                ok = p = img = None
                c = 0.0
                try:
                    res = self.bot._detection_thread.get_all_results()
                    ok, p, c, img = res[0], res[1], res[2], res[3]
                except Exception:
                    ok, p, c, img = True, self.bot.last, 0.0, None
            else:
                ok, p, c, img = self.dot.detect()
            if self.vision_panel is not None:
                try:
                    self.vision_panel.update_minimap_hint(p if ok and p else None, c if ok else 0.0, img)
                except Exception:
                    pass
            # “小地图”页实时预览：仅在手动开启且停留在该页时渲染（默认关、不写配置）
            if self._mm_preview_on and self._cur_tab == self.COORD_TAB and img is not None:
                self._disp_mm(img, player_pos=p if ok and p else None)
            if ok and p:
                self.lbl_pos.config(text=f"坐标: ({p[0]},{p[1]})", fg=Theme.GOOD)
                self.lbl_conf.config(text=f"可信度: {c:.3f}", fg=Theme.GOOD)
                self.lbl_lock.config(text="小地图: 已定位", fg=Theme.ACCENT)
            else:
                self.lbl_pos.config(text="坐标: --", fg=Theme.WARN)
                self.lbl_conf.config(text="可信度: --", fg=Theme.TEXT2)
                self.lbl_lock.config(text="小地图: 暂未定位", fg=Theme.TEXT2)
        except Exception as e:
            print(f"[WARN] _update_mm 异常: {e}")

    def _set_mm_btn_color(self, color):
        btn = self.btn_mm_preview
        btn.base = color
        btn._draw()

    def _toggle_mm_preview(self):
        """在坐标页切换路线编辑与实时小地图。"""
        self._mm_preview_on = not self._mm_preview_on
        if self._mm_preview_on:
            self._map_workshop_host.pack_forget()
            self._mm_preview_panel.pack(fill="both", expand=True, padx=10, pady=(0, 4))
            self._set_mm_btn_color(Theme.WARN)
            self.btn_mm_preview.config(text="关闭小地图预览")
            # 立刻给个反馈：还没连窗口/还没出图时，面板不能还留着"预览已关闭"，
            # 否则按钮显示"已开启"、画面写着"已关闭"，看着就像功能坏了。
            try:
                if not Capture.ready(self.hwnd):
                    self.mm_lbl.config(image="", text="等待采集卡画面")
                else:
                    self.mm_lbl.config(image="", text="预览已开启，正在等待画面…")
            except Exception:
                pass
            self.log("小地图预览已开启")
        else:
            self._mm_preview_panel.pack_forget()
            self._map_workshop_host.pack(fill="both", expand=True)
            self._set_mm_btn_color(Theme.SURFACE)
            self.btn_mm_preview.config(text="开启小地图预览")
            # 关闭即清空画面，回到提示文字，释放 PhotoImage 引用
            try:
                self._mm_photo = None
                self.mm_lbl.config(image="", text="")
            except Exception:
                pass
            self.log("小地图预览已关闭")

    def _on_mm_toggle(self, e=None):
        # 兼容旧绑定：小地图预览改由“小地图”页的纯内存开关 _toggle_mm_preview 控制，
        # 这里不再读写/保存 config。
        self._toggle_mm_preview()

    def _disp_mm(self, img, player_pos=None):
        if img is None:
            return
        try:
            self.mm_lbl.update_idletasks()
            lw = self.mm_lbl.winfo_width()
            lh = self.mm_lbl.winfo_height()
            if lw < 50 or lh < 50:
                lw = self.mm_lbl.master.winfo_width() - 8
                lh = self.mm_lbl.master.winfo_height() - 8
            if lw < 50 or lh < 50:
                lw, lh = 450, 280
            scale = min(lw / img.shape[1], lh / img.shape[0])
            new_w = int(img.shape[1] * scale)
            new_h = int(img.shape[0] * scale)
            if new_w > 0 and new_h > 0 and (new_w != img.shape[1] or new_h != img.shape[0]):
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            layer_colors = [(0, 255, 0), (0, 140, 255), (255, 0, 255), (0, 75, 150)]
            for li, layer in enumerate(self.bot.layers):
                color = layer_colors[min(li, len(layer_colors) - 1)]
                for wp in layer.get("waypoints", []):
                    wx, wy = int(wp[0]*scale), int(wp[1]*scale)
                    cv2.circle(img, (wx, wy), max(3, int(5*scale)), color, -1)
            for li, layer in enumerate(self.bot.layers):
                for cp in layer.get("climb_points", []):
                    cx, cy = int(cp[0]*scale), int(cp[1]*scale)
                    cv2.circle(img, (cx, cy), max(2, int(3*scale)), (255, 255, 0), -1)
            if self.bot.tgt:
                tx, ty = int(self.bot.tgt[0]*scale), int(self.bot.tgt[1]*scale)
                cv2.circle(img, (tx, ty), max(4, int(7*scale)), (0, 0, 255), 2)
            if player_pos:
                px, py = int(player_pos[0]*scale), int(player_pos[1]*scale)
                cv2.circle(img, (px, py), max(3, int(4*scale)), (0, 255, 255), -1)
                cv2.circle(img, (px, py), max(5, int(6*scale)), (0, 255, 255), 1)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            # m1修复：先清除旧PhotoImage的引用再创建新对象，减少Tk内部引用泄漏
            if self._mm_photo is not None:
                self.mm_lbl.config(image="")
            self._mm_photo = ImageTk.PhotoImage(image=pil)
            self.mm_lbl.config(image=self._mm_photo)
        except Exception as e:
            print(f"[WARN] _disp_mm 异常: {e}")

    def _perform_full_cleanup(self):
        """停止输入与采集。"""
        self._capture_closing = True
        for worker in (getattr(self, "_international_alert", None), getattr(self, "_international_sound", None)):
            if worker is not None:
                worker.close()
        try:
            try:
                self.cfg["win_w"] = max(self.MIN_WIDTH, self.root.winfo_width())
                self.cfg["win_h"] = self.root.winfo_height()
            except Exception:
                logger.exception("Unexpected error")
            self._save_cfg(_silent=True)  # M1修复：退出清理静默保存
            self.bot.stop()
            # 顺序必须是：先 release_all 把 key-up 入队，再 stop_writer 排空落盘；
            # 反过来会导致 writer 已停、key-up 永远写不出去，按键物理卡住
            self.bot.kc.release_all()
            self.bot.kc.stop_writer()
            # 退出时**显式关掉输入后端**（释放按下的键 + 关设备句柄），退出即干净。
            try:
                _im = getattr(self.bot.kc, "_im", None)
                if _im is not None and hasattr(_im, "close"):
                    _im.close()
            except Exception:
                logger.exception("关闭输入后端异常")
            for _closer in (self.dot.close, self.kill.close, self.hpmp.close):
                try:
                    _closer()
                except Exception:
                    logger.exception("cleanup close 异常")
        finally:
            try:
                if self.vision_panel is not None:
                    try: self.vision_panel.destroy()
                    except Exception: pass
                    self.vision_panel = None
            except Exception:
                pass
            if self._game_view is not None:
                self._game_view.destroy()
                self._game_view = None
            self._release_frame_source_for_capture(settle=0)

    def on_close(self):
        workshop = getattr(self, "_map_workshop", None)
        if workshop is not None:
            if workshop.has_unsaved_changes() and not messagebox.askyesno(
                    "地图工坊", "还有未保存的地图坐标。确定直接关闭吗？", parent=self.root):
                return
            workshop.on_close()
        try:
            self._perform_full_cleanup()
        except Exception:
            logger.exception("on_close 清理异常")
        finally:
            # ★ 2026-10-17（用户要求：用完不要在电脑上留残留）：
            #   退出前再扫一次临时解压目录 / 临时日志。
            #   只删"用不着的临时产物"；卡密缓存、配置、快照、背身截图都不动。
            try:
                _n, _freed = clean_temp_footprint()
                if _n:
                    try:
                        self.log("🧹 退出清理：已删除 %d 项临时残留（约 %.1f MB）"
                                 % (_n, _freed / 1048576.0))
                    except Exception:
                        pass
            except Exception:
                pass
            # ★ 2026-10-17 防护加固：停掉周期自检线程（daemon，停了更干净）
            try:
                import security_guard as _sg_close
                _sg_close.guard_shutdown()
            except Exception:
                pass
            self.root.destroy()

# ================= 单实例限制 =================
# 用命名互斥体（Windows 内核对象）：进程退出时自动释放，不会留残留状态。
# 放在卡密验证【之前】，这样第二个实例不会白白消耗一次验证 / 把第一个踢下线。
_MUTEX_NAME = "Global\\MaplestoryAIVision_SingleInstance_v11"
_INSTANCE_MUTEX = None          # 必须保持引用，否则会被 GC 掉、互斥体失效


def _acquire_single_instance():
    """True = 可以继续启动；False = 已经有实例在跑"""
    global _INSTANCE_MUTEX
    if sys.platform != "win32":
        return True
    try:
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        h = k32.CreateMutexW(None, 0, _MUTEX_NAME)
        if not h:
            return True                     # 建不出来就不拦，宁可放行也别拦死
        if k32.GetLastError() == 183:       # ERROR_ALREADY_EXISTS
            k32.CloseHandle(ctypes.c_void_p(h))
            return False
        _INSTANCE_MUTEX = h
        return True
    except Exception:
        return True


def _release_single_instance():
    global _INSTANCE_MUTEX
    handle, _INSTANCE_MUTEX = _INSTANCE_MUTEX, None
    if handle is not None:
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))


def _focus_existing_window():
    """把已经在跑的那个窗口显示出来并置顶（让用户看到它没坏，只是开着了）"""
    if sys.platform != "win32":
        return False
    try:
        u = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        found = []

        def _cb(hwnd, _lp):
            if not u.IsWindowVisible(hwnd):
                return True
            n = u.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            t = buf.value
            if "Halcyon" in t:   # 2026-10-15 用户要求：删掉与游戏/被控端的互斥，只认自己
                found.append(hwnd)
            return True

        u.EnumWindows(WNDENUMPROC(_cb), 0)
        for h in found:
            u.ShowWindow(h, 9)              # SW_RESTORE
            u.SetForegroundWindow(h)
            return True
    except Exception:
        pass
    return False


def _warn_already_running():
    """弹个提示框（不依赖 Tk，纯 Win32）"""
    if _focus_existing_window():
        msg = "Halcyon 已经在运行。请继续使用已打开的窗口。"
    else:
        msg = "Halcyon 的上一实例正在启动或退出，暂时没有可显示的窗口。请稍后重新打开。"
    try:
        ctypes.windll.user32.MessageBoxW(None, msg, "已经在运行", 0x00000040)
    except Exception:
        print(msg)


def _migrate_vision_cfg():
    r"""把旧位置(程序根目录)的 vision_config.json 迁到 _data\ 下，保持根目录干净"""
    try:
        old = os.path.join(APP_DIR, "vision_config.json")
        new = os.path.join(APP_DIR, "_data", "vision_config.json")
        if os.path.exists(old):
            os.makedirs(os.path.dirname(new), exist_ok=True)
            if not os.path.exists(new):
                import shutil as _sh
                _sh.copy2(old, new)
            os.remove(old)
            _kami_log("已迁移 vision_config.json -> _data\\")
    except Exception as e:
        try:
            _kami_log(f"迁移 vision_config 失败(忽略): {e}")
        except Exception:
            pass


def _ensure_admin_or_relaunch():
    """启动时自动要管理员权限（用户要求 2026-10-14）。

    · 已经是管理员 -> 返回 False（不用重启，直接继续跑）
    · 不是管理员 -> 用 runas 重新拉起自己 -> 返回 True（调用方应退出）
    · 用户拒绝 UAC 或提权失败 -> 返回 False，**照常以普通权限继续**（不卡死）
    · --lie-runner 子进程**绝不**提权：它由主程序启动，本身已经是管理员，
      再提权会多弹一个 UAC、甚至多开一个界面。
    """
    try:
        if _is_admin_user():
            return False
        if "--lie-runner" in sys.argv:
            return False
        exe = ""
        try:
            _c = globals().get("__compiled__")
            if _c is not None:
                exe = str(getattr(_c, "original_argv0", "") or "")
        except Exception:
            exe = ""
        if (not exe) or (not os.path.exists(exe)):
            exe = sys.executable or ""
        if (not exe) or (not os.path.exists(exe)):
            return False
        import ctypes
        from ctypes import wintypes
        class _SEI(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong),
                        ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR),
                        ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                        ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int),
                        ("hInstApp", wintypes.HINSTANCE),
                        ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR),
                        ("hkeyClass", wintypes.HKEY), ("dwHotKey", wintypes.DWORD),
                        ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]
        sei = _SEI()
        sei.cbSize = ctypes.sizeof(_SEI)
        sei.fMask = 0x00000040
        sei.lpVerb = "runas"
        sei.lpFile = exe
        par = ""
        _bn = os.path.basename(exe).lower()
        if (not _bn.endswith(".exe")) or ("python" in _bn):
            par = chr(34) + os.path.abspath(sys.argv[0]) + chr(34)
        sei.lpParameters = par if par else None
        _d = os.path.dirname(exe)
        sei.lpDirectory = _d if os.path.isdir(_d) else None
        sei.nShow = 1
        ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei))
        return bool(sei.hProcess)
    except Exception:
        return False

def _guard_console(msg):
    """防护模块的输出去处：**只写控制台**。

    ★ 2026-10-17（用户要求：防护提示不要打印脚本日志，只打印在控制台）：
      · 源码运行：控制台窗口里能看到，方便自己排查；
      · 打包版：--windows-console-mode=disable 没有控制台，stdout 不可用，
        这里静默失败 —— 客户在界面日志里**完全看不到**任何防护字样。
      所以这里**绝不能**用 app.log / logger，否则又会进界面日志和日志文件。
    """
    try:
        print(msg, flush=True)
    except Exception:
        pass


def main():
    # 2026-10-14（用户要求）：启动时自动要管理员权限；已提权则本实例退出
    try:
        if _ensure_admin_or_relaunch():
            return
    except Exception:
        pass
    _migrate_vision_cfg()
    # ★ 2026-10-18：装崩溃/卡死日志（crash.log）
    try:
        _install_crash_log()
    except Exception:
        pass
    # ① 单实例检查：已经在跑就直接退出（在卡密验证之前，避免重复消耗验证）
    if not _acquire_single_instance():
        _warn_already_running()
        sys.exit(0)

    kami_result = start_kami_auth()
    if not kami_result or not kami_result.get('success'):
        sys.exit(0)
    # 心跳退出标志可能在验证窗口结束后、主程序启动前被设置（少见），提前检查
    if _KAMI_EXIT_FLAG.is_set():
        sys.exit(0)

    root = tk.Tk()
    app = App(root)
    _set_app_instance(app)
    # ========================================================================
    # ★ 2026-10-17 防护加固（security_guard）—— 卡密已通过、主界面已构造之后，
    #   做一次运行时自检：反调试 / 解压目录完整性 / 运行位置约束。
    #   · 默认 policy=warn：只写日志，绝不打断正常使用。strict 才拒绝启动，
    #     由环境变量 MAPLE_GUARD 或 config.json 的 guard_policy 指定。
    #   · 周期检查**永远只报告**，而且测谎期间跳过（测谎零容忍卡顿）。
    #   · 本段任何异常都不影响主程序；只有 strict 下的 SecurityBlocked 会提示+退出。
    #   背景与"能做到什么程度"见 交接文档_20261017_防护加固.md
    # ========================================================================
    try:
        import security_guard as _sg
    except Exception as _e:
        _sg = None
        try:
            _guard_console("[防护] security_guard 未加载（忽略）: %s" % _e)
        except Exception:
            pass
    if _sg is not None:
        _rep = None
        try:
            _rep = _sg.guard_startup(base_dir=BASE_DIR, app_dir=APP_DIR, log=_guard_console)
        except _sg.SecurityBlocked as _sb:
            try:
                messagebox.showerror("安全自检未通过", str(_sb))
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass
            sys.exit(3)
        except Exception as _e:
            try:
                _guard_console("[防护] 启动自检异常（忽略）: %s" % _e)
            except Exception:
                pass
        try:
            # ★ 2026-10-17：把启动自检报过的项传进去，周期检查不会把同一条再刷一遍
            #   （源码运行时"未找到完整性清单 guard.dat"那条最明显，
            #    看着像报错，其实只是"还没打包/没打进包"的提示）
            _sg.start_periodic_check(
                base_dir=BASE_DIR, log=_guard_console,
                initial_findings=((_rep or {}).get("findings") or []),
                is_busy=lambda: bool(getattr(app, "_lie_pass_on", False)
                                     or getattr(app, "_lie_manual_mode", False)))
        except Exception:
            pass

        # 可选加固：强制"模型密钥只能由卡密服务器下发"（默认关）。
        #   ★ 前提：模型必须已经用服务器密钥重新加密过，否则模型全部解不开。
        #   开关：环境变量 MAPLE_MODEL_KEY_ENFORCE=1 或 config.json 里
        #         "model_key_enforce": true
        try:
            _enforce = (os.environ.get("MAPLE_MODEL_KEY_ENFORCE") or "").strip() == "1"
            if not _enforce:
                try:
                    with open(os.path.join(APP_DIR, "config.json"), "r", encoding="utf-8") as _cf:
                        _enforce = bool(json.load(_cf).get("model_key_enforce", False))
                except Exception:
                    pass
            if _enforce:
                from vision_module import model_crypt as _mc_enf
                _mc_enf.set_enforce_server_key(True)
                _guard_console("[防护] 已开启：模型密钥仅接受服务器下发（当前来源 %s）"
                               % _mc_enf.key_state().get("source"))
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", app.on_close)
    app._start_map_watch()
    try:
        root.mainloop()
    finally:
        # ★ 2026-10-17：不论正常关闭还是 mainloop 抛异常，都清一次临时残留
        #   （on_close 里已经清过；这里是兜底，重复跑是安全的）
        try:
            clean_temp_footprint()
        except Exception:
            pass
        try:
            import security_guard as _sg2
            _sg2.guard_shutdown()
        except Exception:
            pass

# ============================================================================
# ★★★ 2026-10-14：同一个 exe 兼任"过测谎 runner"（独立进程跑 —— 绕开主程序进程里
#   已经被抢先设置过的 DPI 感知；项目自己的抓屏在独立进程里几何才是对的）。
#   主程序用 subprocess 启动它： [exe] --lie-runner --seconds 60 ...
# ============================================================================
if "--lie-runner" in sys.argv:
    try:
        # ★ 打包版判定：Nuitka 没有 sys.frozen，用 __compiled__（或文件存在性）
        _is_frozen = ("__compiled__" in globals()) or bool(getattr(sys, "frozen", False))
        if not _is_frozen:
            _base = globals().get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))
            _lr = os.path.join(_base, "lie_pass")
            if _lr not in sys.path:
                sys.path.append(_lr)      # 源码运行：从数据目录 import
        from lie_runner import main as _lie_runner_main
        sys.exit(_lie_runner_main(sys.argv))
    except Exception as _e:
        print("RESULT: FAIL entry %r" % (_e,), flush=True)
        sys.exit(3)


# ==================== 崩溃 / 卡死日志（2026-10-18） ====================
#   ★ 用户反馈"脚本卡一下直接退出"时没有任何线索。这里做两件事：
#     ① faulthandler 把 Python 级崩溃（段错误/非法指令）写进 crash.log；
#     ② 一个看门狗线程：主线程 tick 超过 10 秒没跑，就把所有线程的栈 dump 一次。
#   crash.log 放在 exe 同目录（APP_DIR），用户直接发给我们就能定位。
def _install_crash_log():
    import faulthandler
    try:
        p = os.path.join(APP_DIR, "crash.log")
        f = open(p, "a", encoding="utf-8", errors="replace")
        f.write("\n===== %s 启动 =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
        f.write("python=%s  frozen=%s  pid=%d\n"
                % (sys.version.split()[0], "__compiled__" in globals(), os.getpid()))
        f.flush()
        faulthandler.enable(file=f, all_threads=True)
        return f
    except Exception:
        return None


def _start_hang_monitor(app):
    """主线程卡死监控：tick 超过 10 秒没跑，就把所有线程的栈写进 crash.log。"""
    import faulthandler

    def _watch():
        while True:
            try:
                time.sleep(3.0)
                last = float(getattr(app, "_tick_last", 0.0) or 0.0)
                if last <= 0.0:
                    continue
                if (time.time() - last) > 10.0:
                    try:
                        with open(os.path.join(APP_DIR, "crash.log"), "a",
                                  encoding="utf-8", errors="replace") as f:
                            f.write("\n===== %s 主线程卡死 %.1f 秒 =====\n"
                                    % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                       time.time() - last))
                            faulthandler.dump_traceback(file=f, all_threads=True)
                    except Exception:
                        pass
                    app._tick_last = time.time()      # 别一直刷
            except Exception:
                pass

    try:
        import threading
        threading.Thread(target=_watch, daemon=True, name="hang-monitor").start()
    except Exception:
        pass


def _cap_probe_cli(argv):
    """--cap-probe：在**独立进程**里枚举/打开采集卡，把结果打成一行 JSON。

    ★ 2026-10-20（用户实测：点「检测采集卡」脚本直接闪退）：
      采集卡驱动（DirectShow/USB）在少数机器上打开/枚举时会在驱动层崩掉，
      Python 的 try/except 根本拦不住，整个进程一起没。所以把这一步丢到子进程里跑。
    """
    import json as _json
    out = {"ok": True, "devices": [], "devices_all": [], "index": 0, "opened": False, "opened_dev": False,
           "size": None, "fourcc": "", "fps": 0.0, "diff": None, "error": ""}
    try:
        if "--index" in argv:
            out["index"] = int(argv[argv.index("--index") + 1])
    except Exception:
        out["index"] = 0
    # ★ 2026-10-26：--list 模式 —— 把 DSHOW / MSMF **两套编号**全部枚举一遍，
    #   返回"哪个后端 + 哪个序号 + 打开成什么分辨率/亮度/帧间变化"，
    #   让用户/主程序挑（采集卡常常只在其中一个后端里）。
    if "--list" in argv:
        _maxi = 6
        try:
            if "--max-index" in argv:
                _maxi = int(argv[argv.index("--max-index") + 1])
        except Exception:
            _maxi = 6
        try:
            try:
                from frame_source import probe_capture_devices
            except Exception:
                from vision_module.frame_source import probe_capture_devices
            _devs = probe_capture_devices(max_index=_maxi, keep_frames=False,
                                          log=lambda _m: print("[probe] " + str(_m), flush=True))
            out["devices_all"] = [
                {"backend": int(d.get("backend") or 0),
                 "backend_name": str(d.get("backend_name") or ""),
                 "index": int(d.get("index") or 0),
                 "width": int(d.get("width") or 0),
                 "height": int(d.get("height") or 0),
                 "fps": float(d.get("fps") or 0),
                 "fourcc": str(d.get("fourcc") or ""),
                 "mean": d.get("mean"),
                 # ★ 2026-11-04：把"打开但没帧"也带出来，列表才不会莫名其妙是空的
                 "no_frame": bool(d.get("no_frame")),
                 "reason": str(d.get("reason") or ""),
                 "diff": d.get("diff")}
                for d in _devs]
        except Exception as e:
            out["ok"] = False
            out["error"] = repr(e)
        try:
            print("CAPPROBE " + _json.dumps(out, ensure_ascii=False), flush=True)
        except Exception:
            pass
        return 0
    try:
        import time as _t
        import numpy as _np
        try:
            from frame_source import CaptureCardSource, _backend_name_of
        except Exception:
            from vision_module.frame_source import CaptureCardSource, _backend_name_of
        idx = int(out["index"])
        _be = ""
        try:
            if "--backend" in argv:
                _be = str(argv[argv.index("--backend") + 1] or "").strip()
        except Exception:
            _be = ""
        settings = {"fourcc": "MJPG", "width": 1920, "height": 1080, "fps": 60}
        for name, default in settings.items():
            flag = "--" + name
            if flag in argv:
                settings[name] = type(default)(argv[argv.index(flag) + 1])
        src = CaptureCardSource(index=idx, backend=_be, normalize=False, crop_to_window=False, **settings)
        try:
            out["actual_index"] = int(src.index)
            out["backend"] = _backend_name_of(src.backend)
            out["opened_dev"] = bool(src.opened_device)
            if src.opened:
                f1 = None
                for _ in range(20):
                    f1 = src.grab()
                    if f1 is not None and getattr(f1, "size", 0):
                        break
                    f1 = None
                    _t.sleep(0.1)
                if f1 is not None:
                    out["opened"] = True
                    out["size"] = [int(f1.shape[1]), int(f1.shape[0])]
                    try:
                        out["fourcc"] = str(src.fourcc_str())
                        out["fps"] = float(src.raw_fps())
                    except Exception:
                        pass
                    f2 = None
                    for _ in range(10):
                        _t.sleep(0.1)
                        f2 = src.grab()
                        if f2 is not None and f2.shape == f1.shape:
                            break
                    if f2 is not None and f2.shape == f1.shape:
                        out["diff"] = float(_np.abs(f1.astype(_np.int16)
                                                    - f2.astype(_np.int16)).mean())
        finally:
            try:
                src.close()
            except Exception:
                pass
    except Exception as e:
        out["ok"] = False
        out["error"] = repr(e)
    try:
        print("CAPPROBE " + _json.dumps(out, ensure_ascii=False), flush=True)
    except Exception:
        pass
    return 0


if "--cap-probe" in sys.argv:
    try:
        sys.exit(_cap_probe_cli(sys.argv))
    except Exception as _e:
        try:
            print('CAPPROBE {"ok": false, "error": "%s"}' % str(_e).replace('"', "'"), flush=True)
        except Exception:
            pass
        sys.exit(4)

# ★★★ 2026-10-31（用户要求）：地图编辑器改名叫「地图工坊」，并且**作为脚本模块**
#   编进主程序 —— 不再单独打一个 exe 塞进去。
#   主程序打开它时就是再起一个自己：<exe> --map-editor --config-dir <exe所在目录>
#   这里把命令行参数接过来，直接 import map_editor 跑界面。
if "--map-editor" in sys.argv:
    try:
        import map_editor as _map_editor
        _map_editor.main()
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as _e:
        try:
            import traceback
            traceback.print_exc()
        except Exception:
            pass
        sys.exit(5)

if __name__ == "__main__":
    try:
        main()
    finally:
        _release_single_instance()
