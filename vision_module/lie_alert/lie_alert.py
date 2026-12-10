# -*- coding: utf-8 -*-
"""测谎提醒：**只做提醒**（检测到「谎言探测器」弹窗就响铃）。

★ 2026-10-02 大幅精简（用户要求）：**删掉一切跟随相关的东西**。
   旧版除响铃外还会：加载第二个 ONNX 模型（follow_shape.onnx）→ 用 DirectML
   建**第二份推理会话** → 以 25Hz 无节流跟踪小游戏图形 → 用鼠标通道把光标移过去，
   还带"真人接管检测"、跟踪器、面板花纹判据等一整套。
   这一整套在用户机器上：
     · 让显存压力翻倍（1GB 核显上就是崩溃起点）；
     · 用虚拟 HID 时根本发不出位移，还每 15 秒谎报一次「驱动未安装」。
   现在这些**全部删除**：不加载任何模型、不碰鼠标键盘、不做任何输入 ——
   所以它在输入层面**不可能**影响主脚本，也不可能再报"驱动未安装"。

现在只保留：
  · 自己的守护线程，每隔 interval_sec 抓一帧画面（mss），
  · 用**弹窗正文长文字**模板判「谎言探测器」弹窗（见 popup_locate.find_lie_text），
  · 连续 2 帧确认才算数 → 响铃（winsound 异步，不阻塞）。

对外接口（线程安全，与旧版保持兼容）：
    la = LieAlert(config, log=print, get_hwnd=lambda: hwnd)
    la.start() / la.stop() / la.set_enabled(True) / la.set_interval(1.0) /
    la.set_active(True)              # 只有脚本在跑才检测
    la.status -> str   la.hits -> int   la.checks -> int
    la.following -> False            # 兼容保留：本模块已不做任何跟随
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

from .notice_templates import PopupNoticeTemplates
from .popup_locate import find_lie_dialog, find_lie_text

# ----------------------------------------------------------------- 资源
BASE = Path(__file__).resolve().parent


def _find_assets():
    """找 assets 目录（打包后代码被编译进 exe，__file__ 不指向磁盘，所以要多候选）"""
    cands = [
        BASE / "assets",
        BASE.parent / "lie_alert" / "assets",
        BASE.parent / "vision_module" / "lie_alert" / "assets",
    ]
    try:
        import sys as _s
        try:
            _main = _s.modules.get("__main__")
            _mf = getattr(_main, "__file__", None)
            if _mf:
                _root = Path(_mf).resolve().parent
                cands.append(_root / "vision_module" / "lie_alert" / "assets")
                cands.append(_root / "lie_alert" / "assets")
                cands.append(_root / "assets")
        except Exception:
            pass
        for k in ("_MEIPASS",):
            v = getattr(_s, k, None)
            if v:
                cands.append(Path(v) / "vision_module" / "lie_alert" / "assets")
        if getattr(_s, "executable", None):
            exe_dir = Path(_s.executable).resolve().parent
            cands.append(exe_dir / "vision_module" / "lie_alert" / "assets")
            cands.append(exe_dir / "lie_alert" / "assets")
    except Exception:
        pass
    for c in cands:
        try:
            if c.is_dir():
                return c
        except Exception:
            pass
    return cands[0]


ASSETS = _find_assets()
ALERT_WAV = ASSETS / "alert.wav"
# 主判据：弹窗**正文长文字**模板（信息量大，实测分离度 真弹窗 0.958~1.000 / 花纹 0.25~0.42）
POPUP_TEXT_TPL = ASSETS / "popup_text.png"
# ★★★ 2026-10-10（用户要求：测谎成功要自动点掉那个弹窗）：
#   成功弹窗模板直接用模拟器 assets/cg.png（1:1 素材，实测自身匹配 1.000、
#   真实游戏画面最高只有 0.27 —— 不会误报）。
POPUP_SUCCESS_TPL = ASSETS / "popup_success.png"
# 兜底判据：弹窗标题「谎言探测器」+ 下方平面浅灰（文字模板缺失时才用）
POPUP_TPL = ASSETS / "popup_title.png"

# ----------------------------------------------------------------- Win32
# ★ 2026-10-12：私有 WinDLL —— 共享的 ctypes.windll.user32 会被别的模块改 argtypes，
#   这里 ClientToScreen 传自己的 _POINT 就会 ArgumentError（被吞掉 -> 坐标换算失败）。
_user32 = ctypes.WinDLL("user32", use_last_error=True)
try:
    _user32.SetProcessDPIAware()
except Exception:
    pass


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


# ----------------------------------------------------------------- 配置
DEFAULT = {
    "enable": False,
    # ★★ 2026-10-11（用户要求）：默认 0.5 秒检测一次 —— 介绍页只显示约 2 秒，
    #   0.5 秒一次才能"一出现就抓到"，又不会像每帧检测那样白烧 CPU。界面可调 0.5/1/2 秒。
    "interval_sec": 0.5,      # 弹窗检测间隔（0.5 / 1 / 2 秒）
    "text_score_thr": 0.85,   # 文字模板阈值（实测真弹窗 ≥0.90，花纹 ≤0.45）
    "dialog_score_thr": 0.80,  # 兜底标题判据阈值
    # ★★ 2026-10-11（用户明确要求：检测到那个"2秒后，测谎小游戏开始。"的介绍弹窗要**马上**响）：
    #   默认改成 1 帧确认。原因：这个判据抓的就是介绍页那两行；弹窗只显示约 2 秒，
    #   以前要"连续 2 帧 + 间隔 1~2 秒"才算数 -> 提醒比弹窗晚 1~2 秒（间隔选 2 秒时
    #   甚至等不到第二帧，干脆不响）—— 等于没有提前量。
    #   分离度足够大（实测真弹窗 0.958~1.000，小游戏花纹 0.25~0.42，阈值 0.85），
    #   单帧不会误报；想保守的话把这里改回 2 即可。
    "confirm_frames": 1,      # 连续几帧确认才响铃（1=介绍页一出现就响）
    "cooldown_sec": 20,       # 响铃冷却
}


# ================================================================= 主类

# ---------------------------------------------------------------- 音量拉满
# ★★★ 2026-10-13（用户要求）：测谎提醒触发时**自动把电脑音量调到最大**，确保最响；
#   并且"只受系统音量影响，不受其他影响" —— 所以除了主音量，也把 wave 设备音量拉满，
#   避免混音器里本程序/设备的滑块把提醒声拖小。
class _GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_ulong), ("d2", ctypes.c_ushort),
                ("d3", ctypes.c_ushort), ("d4", ctypes.c_ubyte * 8)]


def _mk_guid(txt):
    from uuid import UUID
    u = UUID(str(txt))
    g = _GUID()
    g.d1, g.d2, g.d3 = u.time_low, u.time_mid, u.time_hi_version
    for i, b in enumerate(u.bytes[8:]):
        g.d4[i] = b
    return g


_CLSID_MMDEV_ENUM = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_MMDEV_ENUM = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_ENDPOINT_VOL = "{5CDF2C82-841E-4546-9722-0CF74078229A}"
_CLSCTX_ALL = 23


def _vt(p, idx, restype, *args):
    """取 COM 接口第 idx 个虚函数（0..2 是 IUnknown）。"""
    tbl = ctypes.cast(p, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *args)
    return proto(tbl[idx])


def system_volume_max():
    """把系统音量拉到 100% 并取消静音；返回 (ok, 备注)。

    纯 ctypes 调 Core Audio（不依赖 pycaw/comtypes）；任何一步失败都只返回原因，绝不抛异常。
    """
    note = []
    try:
        ole32 = ctypes.windll.ole32
    except Exception as e:
        return False, "ole32 不可用：%r" % (e,)
    try:
        ole32.CoInitializeEx(None, 0x2)          # COINIT_APARTMENTTHREADED
    except Exception:
        pass
    enum = ctypes.c_void_p()
    dev = ctypes.c_void_p()
    epv = ctypes.c_void_p()
    try:
        clsid = _mk_guid(_CLSID_MMDEV_ENUM)
        iid = _mk_guid(_IID_MMDEV_ENUM)
        hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, _CLSCTX_ALL,
                                    ctypes.byref(iid), ctypes.byref(enum))
        if hr != 0 or not enum:
            return False, "CoCreateInstance hr=0x%08X" % (hr & 0xFFFFFFFF)
        _getep = _vt(enum, 4, ctypes.c_long, ctypes.c_int, ctypes.c_int,
                     ctypes.POINTER(ctypes.c_void_p))
        hr = _getep(enum, 0, 0, ctypes.byref(dev))       # eRender, eConsole
        if hr != 0 or not dev:
            return False, "GetDefaultAudioEndpoint hr=0x%08X" % (hr & 0xFFFFFFFF)
        iid_epv = _mk_guid(_IID_ENDPOINT_VOL)
        _activate = _vt(dev, 3, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.c_uint,
                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        hr = _activate(dev, ctypes.byref(iid_epv), _CLSCTX_ALL, None, ctypes.byref(epv))
        if hr != 0 or not epv:
            return False, "Activate(音量接口) hr=0x%08X" % (hr & 0xFFFFFFFF)
        _set_mute = _vt(epv, 14, ctypes.c_long, ctypes.c_int, ctypes.c_void_p)
        _set_scalar = _vt(epv, 7, ctypes.c_long, ctypes.c_float, ctypes.c_void_p)
        _get_scalar = _vt(epv, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_float))
        _set_mute(epv, 0, None)                          # 取消静音
        _set_scalar(epv, ctypes.c_float(1.0), None)      # 主音量 100%
        cur = ctypes.c_float(-1.0)
        try:
            _get_scalar(epv, ctypes.byref(cur))
            note.append("主音量=%.0f%%" % (float(cur.value) * 100.0))
        except Exception:
            note.append("主音量已设为100%")
    except Exception as e:
        note.append("Core Audio 异常：%r" % (e,))
    finally:
        for _p in (epv, dev, enum):
            try:
                if _p:
                    _vt(_p, 2, ctypes.c_ulong)(_p)       # Release
            except Exception:
                pass
    try:
        ctypes.windll.winmm.waveOutSetVolume(0, 0xFFFFFFFF)   # 设备/wave 音量拉满
        note.append("wave音量已拉满")
    except Exception:
        pass
    ok = any(("主音量" in x) for x in note)
    return ok, "；".join(note)


class LieAlert:
    def __init__(self, config: dict | None = None, log=print, get_hwnd=None,
                 get_input_mgr=None, get_frame=None):
        self.cfg = dict(DEFAULT)
        if config:
            self.cfg.update({k: v for k, v in config.items() if v is not None})
        self.log = log or (lambda m: None)
        self.get_hwnd = get_hwnd or (lambda: None)
        # ★★ 2026-10-19（用户要求：过测谎也要响应双机画面）：
        #   双机时脚本机上没有"真游戏窗口"，靠 hwnd 抓屏是抓不到东西的
        #   （以前 get_hwnd() 返回 0 -> 每帧 None -> 一直"未连接窗口" -> 测谎永远不触发）。
        #   所以加一个**帧源回调**：主程序把当前画面来源（VNC/推流/采集卡）的最新帧交进来，
        #   检测就用这一帧，不再碰屏幕。传了 get_frame 就优先生效。
        self.get_frame = get_frame or (lambda: None)
        # 兼容旧调用：本模块已不做任何输入/跟随，这个回调保留但不再使用。
        self.get_input_mgr = get_input_mgr

        self._lock = threading.RLock()   # 可重入：避免嵌套加锁死锁
        self._thread = None
        self._run = False
        self._enabled = bool(self.cfg.get("enable", False))
        self._active = False
        self._interval = float(self.cfg.get("interval_sec", 0.5) or 0.5)

        self._status = "未启动"
        self._why = ""
        self._text_tpl = None
        self._tpl = None
        self._succ_tpl = None
        self._last_succ_score = 0.0
        self.lie_event = 0          # 0=无 1=刚检测到测谎 2=刚点掉成功弹窗（供主程序轮询）
        self._sound_on = True       # 检测到测谎是否出声（检测本身常驻，见 set_sound）
        self._popup_on = False        # 本帧是否确认「谎言探测器」弹窗
        self._popup_streak = 0        # 连续确认帧数
        self._last_score = 0.0
        self._on = False              # 上一轮是否已确认（用于"从未确认->确认"那一刻响铃）
        self._last_check_t = 0.0
        self._last_alert = 0.0
        self._notice_templates = PopupNoticeTemplates(ASSETS / "window_notice")
        self._notice_visible = False
        self._last_notice_alert = float("-inf")
        self._det_ms = 0.0
        self._sct = None
        self.hits = 0
        self.checks = 0
        self._frames = 0

        # ---- 模板加载（只加载，不碰模型/输入）----
        try:
            if POPUP_TEXT_TPL.exists():
                # ★ 2026-10-03（审查 P2-2，已核实）：裸 cv2.imread 在**非 ASCII 路径**
                #   （含中文的目录）下会静默失败、返回 None。用 numpy 读文件再解码。
                import numpy as _np
                self._text_tpl = cv2.imdecode(
                    _np.fromfile(str(POPUP_TEXT_TPL), dtype=_np.uint8), cv2.IMREAD_COLOR)
            if self._text_tpl is None:
                self.log("[测谎] ⚠️ 找不到弹窗文字模板 %s —— 退回标题判据"
                         % POPUP_TEXT_TPL.name)
            else:
                self.log("[测谎] 弹窗文字模板已加载：%dx%d（主判据）"
                         % (self._text_tpl.shape[1], self._text_tpl.shape[0]))
        except Exception as _e:
            self.log("[测谎] ⚠️ 弹窗文字模板加载失败：%s（退回标题判据）" % str(_e)[:60])
        try:
            if POPUP_TPL.exists():
                import numpy as _np
                self._tpl = cv2.imdecode(
                    _np.fromfile(str(POPUP_TPL), dtype=_np.uint8), cv2.IMREAD_COLOR)
            if self._tpl is None:
                self.log("[测谎] ⚠️ 找不到弹窗标题模板 %s —— 测谎提醒**不会响铃**"
                         "（宁可不响，也绝不乱误报）" % POPUP_TPL.name)
        except Exception as _e2:
            self.log("[测谎] ⚠️ 弹窗标题模板加载失败：%s" % str(_e2)[:60])
        # ★ 成功弹窗模板（cg.png，1:1 素材）
        try:
            if POPUP_SUCCESS_TPL.exists():
                import numpy as _np3
                self._succ_tpl = cv2.imdecode(
                    _np3.fromfile(str(POPUP_SUCCESS_TPL), dtype=_np3.uint8), cv2.IMREAD_COLOR)
            if self._succ_tpl is not None:
                self.log("[测谎] 成功弹窗模板已加载：%dx%d（用于自动点确认）"
                         % (self._succ_tpl.shape[1], self._succ_tpl.shape[0]))
            else:
                self.log("[测谎] ⚠️ 缺 popup_success.png —— 成功弹窗不会自动点掉")
        except Exception as _e3:
            self.log("[测谎] ⚠️ 成功弹窗模板加载失败：%s" % str(_e3)[:60])

    # ---------------- 对外接口（线程安全） ----------------
    def start(self):
        """启动守护线程。线程的 start() 必须在锁【外面】调用，避免死锁。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._run = True
            self._status_note_stuck = False
            self._thread = threading.Thread(target=self._loop, name="LieAlert",
                                            daemon=True)
            th = self._thread
        th.start()
        self._set_status("待机中")

    def stop(self):
        """停线程（join 超时保留引用，避免下次 start() 起出第二个线程）。"""
        with self._lock:
            self._run = False
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
            elif self._thread is not None and self._thread.is_alive():
                self._status_note_stuck = True
                try:
                    self.log("[测谎] ⚠️ 测谎线程 3 秒内没停下（可能卡在抓屏），"
                             "保留引用、暂不重启；稍后再点一次开关即可")
                except Exception:
                    pass
        self._release()
        if getattr(self, "_status_note_stuck", False) and self._thread is not None:
            self._set_status("正在停止（线程未响应）")
        else:
            self._set_status("待机中" if self._enabled else "已关闭")

    def set_sound(self, on: bool):
        """检测到测谎时要不要播放声音（检测本身始终进行）。"""
        self._sound_on = bool(on)

    def set_enabled(self, on: bool):
        with self._lock:
            self._enabled = bool(on)
            self.cfg["enable"] = bool(on)
        if not on:
            self._release()
            self._set_status("已关闭")
        else:
            self._set_status("待机中")
        self.log("[测谎] 测谎提醒%s" % ("已开启" if on else "已关闭"))

    def set_interval(self, sec):
        try:
            self._interval = float(sec)
            self.cfg["interval_sec"] = self._interval
        except Exception:
            pass

    def set_active(self, on: bool):
        """脚本开始/停止时调用：只有 active 才真正去检测画面"""
        self._active = bool(on)
        if not on:
            self._release()
            self._set_status("待机中" if self._enabled else "已关闭")

    @property
    def enabled(self):
        return self._enabled

    @property
    def active(self):
        return self._active

    @property
    def interval(self):
        return self._interval

    @property
    def status(self):
        with self._lock:
            return self._status

    @property
    def following(self):
        """兼容保留：本模块只提醒，永远不在跟随。"""
        return False

    @property
    def panel(self):
        return None

    # ---------------- 内部 ----------------
    def _set_status(self, s):
        with self._lock:
            self._status = s

    def _release(self):
        """收尾：释放抓屏句柄（不碰键盘、不碰鼠标 —— 本模块没有任何输入）。"""
        try:
            # ★ 和 _grab 用同一把锁互斥：本方法会被主线程调用，
            #   而测谎线程可能正在同一个 mss 对象上 grab()；
            #   mss.close() 释放的是 GDI DC/DIB → 并发就是 use-after-free 硬崩。
            with self._lock:
                if getattr(self, "_sct", None) is not None:
                    try:
                        self._sct.close()
                    except Exception:
                        pass
                    self._sct = None
        except Exception:
            pass

    def _grab(self):
        """抓一帧给检测用。返回 (BGR 数组, 屏幕矩形) 或 (None, None)。

        ★ 优先用**帧源回调**（双机：VNC/推流/采集卡 —— 画面已经归一化到 1366x768），
          没有回调才退回"抓窗口客户区屏幕"（本机模式）。
        """
        try:
            _gf = getattr(self, "get_frame", None)
            if callable(_gf):
                try:
                    _f = _gf()
                except Exception:
                    _f = None
                if _f is not None and getattr(_f, "size", 0):
                    h, w = _f.shape[:2]
                    return _f, (0, 0, int(w), int(h))
        except Exception:
            pass
        try:
            hwnd = self.get_hwnd()
            if not hwnd:
                return None, None
            r = wintypes.RECT()
            _user32.GetClientRect(hwnd, ctypes.byref(r))
            cw, ch = r.right, r.bottom
            if cw < 100 or ch < 100:
                return None, None
            pt = _POINT(0, 0)
            _user32.ClientToScreen(hwnd, ctypes.byref(pt))
            with self._lock:      # ★ 与 _release() 互斥（见 _release 注释）
                sct = getattr(self, "_sct", None)
                if sct is None:
                    import mss
                    self._sct = sct = mss.mss()
                img = np.array(sct.grab({"left": int(pt.x), "top": int(pt.y),
                                         "width": int(cw), "height": int(ch)}))
            return img[:, :, :3], (int(pt.x), int(pt.y), int(cw), int(ch))
        except Exception:
            return None, None

    # ---------------- 图案判据（用户方案） ----------------
    def _check_shapes(self, frame):
        """在**固定的弹窗区域**里匹配"三张图案"模板；命中返回 True。

        ★ 2026-10-13（用户要求）：
          · 弹窗里的**正文文字会变**（"2秒后…" / "3秒后…" / 别的提示），
            但**那三张图案永远一样** —— 所以用图案当主判据最稳；
          · 游戏内这个窗口位置**固定**，因此只在固定区域里找，
            既快又几乎不可能误报（115 张实机负样本最高 0.36）。
        区域按客户区比例取（x 22%~78%、y 56%~90%），模板按 帧宽/1366 自动缩放。
        """
        # ★★★ 2026-10-14（用户实测：模拟器弹出的测谎检测不到）：
        #   弹窗在**真机**和**模拟器**上的大小/字体不一样，所以**两套模板都收**：
        #     popup_shapes.png（真机截图裁的） + popup_shapes_sim.png（模拟器截图裁的）
        #   任一命中即算 —— 这样真机、模拟器都能触发。
        tpls = getattr(self, "_shapes_tpls", None)
        if tpls is None:
            tpls = []
            for _n in ("popup_shapes.png",):   # ★ 只用用户给的那套三颗星星
                try:
                    _p = ALERT_WAV.parent / _n
                    if _p.exists():
                        _im = cv2.imread(str(_p), cv2.IMREAD_COLOR)
                        if _im is not None:
                            tpls.append(_im)
                except Exception:
                    pass
            self._shapes_tpls = tpls
        if not tpls or frame is None:
            return False
        self._shape_score = 0.0
        # ★★★ 2026-10-14（用户要求）：阈值 0.85 -> **0.6**。
        #   依据（实测）：真机介绍弹窗用这套星星 0.67、115 张实机负样本最高 0.41 ->
        #   0.6 正好把两者分开，既能全范围检出、又不会误报。
        _thr = float(self.cfg.get("shapes_score_thr", 0.6) or 0.6)
        for tpl in tpls:
            if self._check_one_shapes(frame, tpl, _thr):
                return True
        return False

    def _check_one_shapes(self, frame, tpl, thr):
        """单套图案模板：固定区域内匹配。命中返回 True。"""
        if tpl is None:
            return False
        try:
            fh, fw = frame.shape[:2]
            if fh < 200 or fw < 300:
                return False
            # ★★★ 2026-10-14（用户要求）：**只在"测谎介绍弹窗"的范围内匹配**。
            #   两个弹窗（真机 / 模拟器）的并集范围，取宽一点：
            #     真机弹窗 x 20.6%~79.3%、y 14.5%~93.3%；模拟器弹窗 x 29.8%~70.3%、y 21.8%~80.5%。
            #   区域小 = 又快又几乎不可能误报（负样本实测见日志）。
            x0, x1 = int(fw * 0.18), int(fw * 0.82)
            y0, y1 = int(fh * 0.12), int(fh * 0.95)
            roi = frame[y0:y1, x0:x1]
            # ★ 尺度扫描：用户给的模板与真机/模拟器的星星大小都不完全一样，
            #   固定 1:1 会漏，所以按 帧宽/1366 为基准再乘一个范围。
            k0 = float(fw) / 1366.0
            best = 0.0
            for _sc in (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60):
                _k = k0 * _sc
                tw = max(8, int(round(tpl.shape[1] * _k)))
                th = max(8, int(round(tpl.shape[0] * _k)))
                if roi.shape[0] < th or roi.shape[1] < tw or tw < 20 or th < 8:
                    continue
                t = cv2.resize(tpl, (tw, th),
                               interpolation=cv2.INTER_AREA if _k < 1 else cv2.INTER_CUBIC)
                r = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
                _mn, mx, _ml, _loc = cv2.minMaxLoc(r)
                if float(mx) > best:
                    best = float(mx)
            if best > float(getattr(self, "_shape_score", 0.0) or 0.0):
                self._shape_score = best
            return best >= float(thr)
        except Exception:
            return False

    # ---------------- 响铃 ----------------
    def _play_sound(self, *, adjust_volume=True):
        """真正出声（三层兜底）。返回 (是否成功, 方式, 备注/失败原因)。

        ★★ 2026-10-12（用户反馈"开了声音提醒也没声音"）：
          以前只有一条路 —— alert.wav 在就 PlaySound、不在就 Beep(880,110)；
          而且任何异常都被 except 吞成 how="none"，日志照样写"已响铃（winsound）"，
          客户那边到底有没有出声、为什么没出，完全看不出来。
          现在三层兜底，并把原因带进日志：
            ① alert.wav 在      -> PlaySound(SND_FILENAME|SND_ASYNC)
            ② wav 不在/播放失败 -> 「滴滴滴」三声 Beep（**不依赖任何文件**）
            ③ Beep 也失败       -> 系统提示音 MessageBeep
        """
        # ★★★ 2026-10-13（用户要求）：出声前先把**系统音量拉到最大**（并取消静音），
        #   确保提醒是最响的；音量状态写进备注，方便排查"响是响了但很小"。
        _vol_note = ""
        if adjust_volume:
            try:
                _vok, _vnote = system_volume_max()
                _vol_note = _vnote
            except Exception as _ve:
                _vol_note = "音量拉满失败：%r" % (_ve,)
        try:
            import winsound
        except Exception as e:
            return False, "none", ("winsound 不可用：%r" % (e,)) + (("；" + _vol_note) if _vol_note else "")
        note = _vol_note
        try:
            if ALERT_WAV.exists():
                winsound.PlaySound(str(ALERT_WAV), winsound.SND_FILENAME | winsound.SND_ASYNC)
                # ★ 2026-10-13：把"音量已拉满"的状态一起带进日志（排查"响了但很小"用）
                return True, "alert.wav", note
            note = "找不到音频文件(%s)" % ALERT_WAV
        except Exception as e:
            note = "alert.wav 播放失败：%r" % (e,)
        try:
            for _i in range(3):
                winsound.Beep(880, 160)
                time.sleep(0.09)
            return True, "滴滴滴", note
        except Exception as e2:
            note = (note + "；" if note else "") + "Beep 失败：%r" % (e2,)
        try:
            winsound.MessageBeep()
            return True, "系统提示音", note
        except Exception as e3:
            note = (note + "；" if note else "") + "MessageBeep 失败：%r" % (e3,)
        return False, "none", note

    def test_sound(self):
        """手动试听：不看开关、不看冷却，只为验证"声卡通道到底通不通"。"""
        ok, how, note = self._play_sound()
        try:
            if ok:
                self.log("[测谎] 🎵 试听：已用「%s」播放%s"
                         % (how, ("（" + note + "）") if note else ""))
            else:
                self.log("[测谎] ❌ 试听失败（没能出声）：%s" % note)
        except Exception:
            pass
        return bool(ok)

    def _alert(self):
        # ★★★ 2026-10-10（用户澄清）：测谎检测是**常驻**的（不受开关控制），
        #   这个开关只管「检测到之后**要不要出声**」。
        if not bool(getattr(self, "_sound_on", True)):
            self.hits += 1
            return False
        now = time.monotonic()
        if now - self._last_alert < float(self.cfg.get("cooldown_sec", 20)):
            return False
        self._last_alert = now
        self.hits += 1
        if self._notice_templates:
            return False
        ok, how, note = self._play_sound()
        try:
            if ok:
                self.log("[测谎] 🔔 检测到测谎弹窗，已响铃（第%d次，%s%s）"
                         % (self.hits, how, ("；" + note) if note else ""))
            else:
                self.log("[测谎] ⚠️ 检测到测谎弹窗，但**没能出声**（第%d次）：%s"
                         % (self.hits, note))
        except Exception:
            pass
        return bool(ok)

    def _notify_imported_popup(self, frame):
        if not self._notice_templates or not self._sound_on:
            self._notice_visible = False
            return False
        label = self._notice_templates.match(frame)
        appeared = bool(label and not self._notice_visible)
        self._notice_visible = bool(label)
        now = time.monotonic()
        if not appeared or now - self._last_notice_alert < float(self.cfg.get("cooldown_sec", 20)):
            return False
        self._last_notice_alert = now
        played, _method, note = self._play_sound(adjust_volume=False)
        self.log(f"[测谎警报] {label}，{'已响铃' if played else '播放失败'}" + (f"（{note}）" if note else ""))
        return played

    # ---------------- 判据：弹窗在不在 ----------------
    def detect_success(self, frame):
        """屏幕上有没有「测谎成功」弹窗。返回 (bool, box)。

        ★★★ 2026-10-10（用户要求）：检测到就把右下角那个【确认】点掉。
          模板 = 模拟器 assets/cg.png（1:1 素材，实测自身 1.000、真实画面最高 0.27）。
        """
        if frame is None or self._succ_tpl is None:
            return False, None
        try:
            tpl = self._succ_tpl
            fh, fw = frame.shape[:2]
            if fh < tpl.shape[0] or fw < tpl.shape[1]:
                return False, None
            thr = float(self.cfg.get("success_score_thr", 0.80) or 0.80)
            # ★ 2026-10-11：同样改成"半分辨率粗搜 -> 命中才全分辨率复验"。
            #   成功弹窗是整块 UI 面板，半分辨率分数和全分辨率很接近，
            #   粗搜门槛放宽到 thr-0.20，只有真像的帧才会多花这几毫秒做复验。
            small = cv2.resize(frame, (max(1, fw // 2), max(1, fh // 2)),
                               interpolation=cv2.INTER_AREA)
            st = cv2.resize(tpl, (max(4, tpl.shape[1] // 2), max(4, tpl.shape[0] // 2)),
                            interpolation=cv2.INTER_AREA)
            if st.shape[0] > small.shape[0] or st.shape[1] > small.shape[1]:
                return False, None
            r = cv2.matchTemplate(small, st, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _ml, ml = cv2.minMaxLoc(r)
            if float(mx) < max(0.50, thr - 0.20):
                return False, None
            pad = 24
            x0 = max(0, int(ml[0]) * 2 - pad)
            y0 = max(0, int(ml[1]) * 2 - pad)
            x1 = min(fw, int(ml[0]) * 2 + tpl.shape[1] + pad)
            y1 = min(fh, int(ml[1]) * 2 + tpl.shape[0] + pad)
            roi = frame[y0:y1, x0:x1]
            if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
                return False, None
            r2 = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _mn2, mx2, _ml2, ml2 = cv2.minMaxLoc(r2)
            if float(mx2) >= thr:
                self._last_succ_score = float(mx2)
                return True, (x0 + int(ml2[0]), y0 + int(ml2[1]),
                              int(tpl.shape[1]), int(tpl.shape[0]))
        except Exception:
            pass
        return False, None

    def click_success_confirm(self, box):
        """点掉成功弹窗右下角的【确认】按钮（位置按 cg.png 比例算：w*0.86, h*0.88）。

        坐标换算：box 是**归一化画面(1366x768)**里的位置，而输入后端吃的是游戏客户区坐标 ——
        这里按当前窗口客户区尺寸等比放大（和 click_precision 的做法一致）。
        """
        # ★★★ 2026-10-15（用户要求：所有低级钩子全部删除，只保留 HID 和驱动）：
        #   原先这里的软件注入（SetCursorPos + SendInput）已**彻底移除** ——
        #   它发出来的事件带 LLMHF_INJECTED 标记，反作弊一眼就能看出不是真人点的。
        #   现在只用脚本的硬件输入通道（驱动 / 虚拟HID，装了哪个用哪个）。
        try:
            if not box:
                return False
            _mgr = self.get_input_mgr() if callable(getattr(self, "get_input_mgr", None)) else None
            x = int(box[0] + box[2] * 0.86)
            y = int(box[1] + box[3] * 0.88)
            # 归一化坐标 -> 客户区坐标
            try:
                cw, ch = int(self.cfg.get("client_w", 1366) or 1366), int(self.cfg.get("client_h", 768) or 768)
            except Exception:
                cw, ch = 1366, 768
            sx = cw / 1366.0
            sy = ch / 768.0
            cx, cy = int(round(x * sx)), int(round(y * sy))
            # ★★★ 实测修正：InputManager.click 的签名是 **(hwnd, x, y)** —— 少了 hwnd 会报
            #   "missing 1 required positional argument: 'y'"，导致成功弹窗永远点不掉。
            _hwnd = None
            try:
                _hwnd = self.get_hwnd() if callable(getattr(self, "get_hwnd", None)) else None
            except Exception:
                _hwnd = None
            if _mgr is not None and hasattr(_mgr, "click"):
                try:
                    _ok_click = bool(_mgr.click(_hwnd, cx, cy))
                except TypeError:
                    _ok_click = bool(_mgr.click(cx, cy))
            elif _mgr is not None and hasattr(_mgr, "click_at"):
                _ok_click = bool(_mgr.click_at(cx, cy))
            else:
                return False
            if not _ok_click:
                self.log("[测谎] ⚠️ 点击通道没成功（hwnd=%r, %d,%d）" % (_hwnd, cx, cy))
                return False
            self.log("[测谎] ✅ 已点掉「测谎成功」弹窗（点击 %d,%d）" % (cx, cy))
            return True
        except Exception as e:
            self.log("[测谎] ⚠️ 点成功弹窗失败：%s" % str(e)[:80])
            return False

    def detect(self, frame):
        """返回 (屏幕上是否有测谎弹窗, 面板框 or None, 说明)。

        判据与 2026-10-02 定稿一致：
          · 主判据 = 弹窗**正文长文字**模板（整帧搜索，阈值 0.85）—— 分离度极大；
          · 兜底   = 标题模板 + 下方平面浅灰（仅在文字模板缺失时用）；
          · 连续 confirm_frames 帧确认才算数（单帧噪声不响铃）。
        """
        if frame is None:
            self._popup_on = False
            self._popup_streak = 0
            return False, None, "no-frame"

        dlg_ok = False
        why = "tpl-missing"
        box = None
        # ★★★ 2026-10-13（用户方案）：**优先用弹窗里那三张图案判定**。
        #   理由（用户原话）：文字会变（2秒/3秒/其它提示），但那三张图案永远一样；
        #   而且游戏内这个窗口位置固定，所以只在**固定区域**里匹配图案 ——
        #   实测 115 张实机负样本最高分只有 0.36，阈值 0.85 下**零误报**。
        _shape_ok = False
        try:
            _shape_ok = self._check_shapes(frame)
        except Exception as _se:
            _shape_ok = False
        if _shape_ok:
            dlg_ok, why, box = True, "shapes-hit", None
            self._last_score = float(getattr(self, "_shape_score", 0.0))
            self._last_succ_score = self._last_score
        elif self._text_tpl is not None:
            try:
                dlg_ok, score, box, why = find_lie_text(
                    frame, self._text_tpl,
                    score_thr=float(self.cfg.get("text_score_thr", 0.85)))
                self._last_score = float(score)
            except Exception as e:
                dlg_ok, why = False, "text-err:%s" % str(e)[:40]
        elif self._tpl is not None:
            try:
                dlg_ok, score, _panel, box, why = find_lie_dialog(
                    frame, self._tpl,
                    score_thr=float(self.cfg.get("dialog_score_thr", 0.80)))
                self._last_score = float(score)
            except Exception as e:
                dlg_ok, why = False, "dlg-err:%s" % str(e)[:40]

        self._popup_streak = (self._popup_streak + 1) if dlg_ok else 0
        need = max(1, int(self.cfg.get("confirm_frames", 1) or 1))
        self._popup_on = bool(dlg_ok and self._popup_streak >= need)
        return self._popup_on, box, why

    def check(self, frame) -> bool:
        """外部喂帧入口（给独立测试工具用）：确认弹窗刚出现就响一次。"""
        if not (self._enabled and self._active):
            return False
        now = time.monotonic()
        if self.interval > 0 and (now - self._last_check_t) < self.interval:
            return False
        self._last_check_t = now
        self.checks += 1
        _on, _box, why = self.detect(frame)
        self._why = why
        fired = self._notify_imported_popup(frame)
        if self._popup_on and not self._on:
            fired = self._alert() or fired
        self._on = bool(self._popup_on)
        return fired

    # ---------------- 线程主循环（只检测 + 响铃） ----------------
    def _loop(self):
        next_check = 0.0
        while True:
            with self._lock:
                if not self._run:
                    break
                enabled = self._enabled
                interval = self._interval
            if not enabled or not self._active:
                time.sleep(0.2)
                continue

            # ★★ 2026-10-11（用户要求：0.5 秒检测一次，避免性能浪费）：
            #   先看"到没到点"，**没到点就一帧都不抓**。以前是先抓一帧、再判断到没到点，
            #   等于白抓 20 次/秒（抓屏才是大头），间隔越小越亏。
            now = time.monotonic()
            if now < next_check:
                time.sleep(min(0.05, max(0.005, next_check - now)))
                continue

            try:
                frame, rect = self._grab()
            except Exception as _e:
                try:
                    self.log("[测谎] 抓屏异常（已忽略，继续）：%s" % str(_e)[:100])
                except Exception:
                    pass
                frame, rect = None, None
            if frame is None:
                self._set_status("未连接窗口")
                time.sleep(0.3)
                continue

            next_check = time.monotonic() + interval

            t0 = time.perf_counter()
            try:
                _on, _box, why = self.detect(frame)
            except Exception as _e:
                _on, _box, why = False, None, "detect-exc:%s" % str(_e)[:60]
            self._why = why
            self._det_ms = (time.perf_counter() - t0) * 1000
            try:
                self._notify_imported_popup(frame)
            except (cv2.error, TypeError, ValueError) as error:
                self.log(f"[测谎警报] 模板匹配失败：{error}")

            # ★★★ 2026-10-10（实测抓到的 bug）：**成功弹窗必须在任何时刻都检查** ——
            #   介绍弹窗（开始）和成功弹窗（结束）**不会同时出现**，以前把成功检查写在
            #   "介绍弹窗正在显示"的分支里 -> 真实流程永远检查不到成功弹窗，
            #   表现就是"点了确认也没恢复挂机"。现在独立检查、独立处理。
            _sok, _sbox = self.detect_success(frame)
            if _sok:
                # ★★★ 实测修正：**恢复挂机不能依赖点击是否成功** —— 万一输入后端点不到
                #   （没连窗口/输入不可用），以前就不会发 lie_event=2 -> 挂机永远不恢复。
                #   现在：只要确认看到成功弹窗就发事件；点击失败只记日志。
                _clicked = self.click_success_confirm(_sbox)
                self.lie_event = 2              # ★ 主程序据此"恢复 YOLO + 重新挂机"
                self._set_status("✅ 测谎成功弹窗%s（score=%.2f）"
                                 % ("已点掉" if _clicked else "已识别（点击未成功，请看日志）",
                                    self._last_succ_score))
                self._on = False                # 这轮测谎结束，下一轮可以重新报"检测到"
            if self._popup_on:
                if not self._on:
                    self.lie_event = 1          # ★ 主程序据此"停脚本 + 关怪物识别"
                self._alert()          # 内部有 20 秒冷却，弹窗期间不会连响
                if not _sok:
                    self._set_status("★ 检测到测谎弹窗（score=%.2f）" % self._last_score)
            else:
                self._set_status("待机中（%.0fms）" % self._det_ms)
            # ★★ 2026-10-11：这里以前漏了更新「_on」—— 它永远是 False，
            #   于是只要弹窗还在，每轮都会重复发 lie_event=1（主程序那边有幂等保护，所以没炸），
            #   "从没确认 -> 刚确认"的判断在 _loop 里其实是失效的。
            #   现在如实更新：弹窗消失后归 False，下一次出现才会再报一次。
            self._on = bool(self._popup_on)

        self._release()
        self._set_status("已停止")
