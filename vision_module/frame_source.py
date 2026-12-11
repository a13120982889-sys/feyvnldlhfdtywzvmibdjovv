# -*- coding: utf-8 -*-
"""画面来源抽象：窗口抓屏 / 采集卡 / 被控端推流 —— 三者接口完全一致。

为什么要有这一层
----------------
现在 `vision_panel.GameCapture` 是用 mss 抓游戏窗口。双机方案里画面有两个新来源：

  · **采集卡**：游戏机 HDMI -> 采集卡 -> USB 插脚本机。在脚本机上就是一个 UVC
    摄像头，`cv2.VideoCapture` 直接读，**画面根本不走局域网**。
  · **被控端推流**：没采集卡时，由被控端 agent 抓屏压缩后走局域网推过来。

三者对上层完全一样，所以抽成 FrameSource，上层（视觉面板 / 检测器）一行不用改。

统一归一化
----------
所有来源都把帧缩放到 TARGET_W x TARGET_H（默认 1366x768）再交出去。
项目里的小地图、血蓝条、`roi_left/right/top/bottom`、`attack_range_px`、`bottom_ui_px`
**全都是在 1366x768 这个坐标系下标定的** —— 归一化之后：
  · 换成 1080p 采集卡不用重新标定
  · 采集卡和窗口抓屏可以随时互换
  · 双机上线时标定值一个都不用改

现有 `ceshi_latest.Capture` 里 `REF_CLIENT_W/H = 1366/768` 的归一化思路和这里是一致的，
只是它归一的是"局部裁剪"，这里归一的是"整帧"。
"""
import contextlib
import hashlib
import hmac
import os
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

TARGET_W = 1366
TARGET_H = 768
CAPTURE_ACTION_MAX_AGE = 0.25
CAPTURE_FREEZE_SEC = 0.50


@dataclass(frozen=True)
class FrameSample:
    frame: np.ndarray
    sequence: int
    epoch: int
    captured_at: float
    captured_mono: float
    content_since: float
    signal: str = "video"
    captured_perf_ns: int | None = None

# 日志出口：默认什么都不打（这个模块也可能被单独 import 用）；
# 主程序启动时用 set_log(self.log) 接上，采集卡自动降级之类的消息才看得到。
_LOG = lambda _m: None       # noqa: E731


def set_log(fn):
    global _LOG
    _LOG = fn or (lambda _m: None)

# ---------------------------------------------------------------------------
# Windows 定时器精度
# ---------------------------------------------------------------------------
_TIMER_1MS_DONE = False


def _win_timer_1ms():
    """把本进程的 Windows 定时器精度提到 1ms（幂等，只需调一次）。

    ★ 为什么必须有这个（2026-10-01 实测）：
      Windows 默认定时器精度是 **15.6ms**，`threading.Event.wait(t)` / `time.sleep(t)`
      只要 t 小于这个粒度，实际就会睡满 15.6ms。推流链路里两头都被它坑过：
        · 被控端推送线程：抓屏+编码 11ms + 睡 15.6ms = 26.6ms -> 实测 36fps；
        · 脚本机读取线程：解码+缩放 8ms + 睡 15.6ms = 23.6ms -> 实测 38.9fps。
      提到 1ms 后两条循环都能按 16.7ms 的节拍走（实测推送端 36->52fps）。
      timeBeginPeriod 是 winmm 的标准用法，进程退出时由系统回收；
      重复调用是引用计数的，这里用一个模块级标志保证只调一次。
    """
    global _TIMER_1MS_DONE
    if _TIMER_1MS_DONE:
        return True
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
        _TIMER_1MS_DONE = True
        return True
    except Exception:
        return False


@contextlib.contextmanager
def silence_c_stderr():
    """临时把 C 层的 fd 2 重定向到 null。

    OpenCV 的 videoio 在探测不存在的摄像头序号时会**直接往 stderr 写**警告
    （"backend is generally available but can't be used to capture by index"），
    Python 的 contextlib.redirect_stderr / cv2.setLogLevel 都拦不住它。
    """
    try:
        import sys
        sys.stderr.flush()
    except Exception:
        pass
    saved = None
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception:
        if saved is not None:
            try:
                os.close(saved)
            except Exception:
                pass
        yield
        return
    try:
        yield
    finally:
        try:
            os.dup2(saved, 2)
        except Exception:
            pass
        try:
            os.close(saved)
        except Exception:
            pass


def _resize_to(img, w, h, fast=True):
    """缩放到目标尺寸。

    ★ 2026-10-31（采集卡帧率优化）：1920x1080 -> 1366x768 这种"轻微缩小"
      原来一律用 INTER_AREA（实测 4.2 ms/帧）；改成 INTER_LINEAR 只要 1.4 ms。
      0.71 这种缩放比例下两者对模板匹配的差别很小，但每秒能省 ~3 ms x 30 帧
      ≈ 一个核的 9%。只有缩小比例 < 0.5（比如 4K -> 768）才继续用 AREA 保质量。
    """
    if img is None:
        return None
    if img.shape[1] == w and img.shape[0] == h:
        return img
    if img.shape[1] >= w:
        ratio = float(w) / float(max(1, img.shape[1]))
        if fast and ratio >= 0.5:
            interp = cv2.INTER_LINEAR
        else:
            interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


class FrameSource:
    """统一取帧接口。grab() 返回 BGR ndarray（已归一化）或 None。"""
    name = "?"
    kind = "?"

    def __init__(self, target_w=TARGET_W, target_h=TARGET_H, normalize=True):
        self.target_w = int(target_w)
        self.target_h = int(target_h)
        self.normalize = bool(normalize)
        self._last_error = ""

    def _fit(self, img):
        if img is None or not self.normalize:
            return img
        return _resize_to(img, self.target_w, self.target_h,
                          fast=bool(getattr(self, "fast_resize", True)))

    def grab(self):
        raise NotImplementedError

    def close(self):
        pass

    def raw_size(self):
        """来源的原始分辨率 (w, h)；未知返回 None。"""
        return None

    def info(self):
        return {"kind": self.kind, "name": self.name,
                "raw": self.raw_size(),
                "target": (self.target_w, self.target_h),
                "error": self._last_error}


# ---------------------------------------------------------------------------
# 最新帧共享缓存（双机/采集卡）
# ---------------------------------------------------------------------------
class LatestFrameHub(FrameSource):
    """把“会消耗帧”的来源变成“所有消费者共享同一最新帧”。

    双机视觉里预览、YOLO、小地图、血蓝可能同时需要画面；如果它们轮流调用
    NetStreamSource.grab()/CaptureCardSource.grab()，每个消费者拿到的都是不同时间点的帧。
    这里单独起一个读取线程持续消费底层来源，只保留最后一帧，上层 grab() 永不阻塞网络/采集卡。
    """
    kind = "latest_hub"

    def __init__(self, inner, reader_fps=30.0):
        self.inner = inner
        super().__init__(getattr(inner, 'target_w', TARGET_W),
                         getattr(inner, 'target_h', TARGET_H),
                         getattr(inner, 'normalize', True))
        self.name = getattr(inner, 'name', '?')
        # ★★★ 2026-10-10（用户实测：「画面来源」选了局域网推流，控制面板却一直显示
        #   「画面: 本机窗口 26帧」）：Hub 是**包装层**，它自己的 kind 是 latest_hub，
        #   主程序按 kind 取显示名时认不出来，就回退成默认的「本机窗口」——
        #   画面明明走的是推流，标签却骗人，用户根本没法判断。
        #   这里把**内层来源**的 kind 透出来（net_stream / capture_card / window）。
        try:
            self.kind = getattr(inner, 'kind', 'latest_hub') or 'latest_hub'
        except Exception:
            pass
        self._reader_fps = max(0.0, float(30.0 if reader_fps is None else reader_fps))
        # ★★ 2026-10-01：Windows 默认定时器精度 15.6ms —— 读取线程里的
        #   `self._stop.wait(1/60=16.7ms)` 实际会睡满 15.6 的倍数，解码+缩放只花 8ms
        #   的循环被硬生生压到 ~40fps（实测接收端 38.9fps，而推送端有 51fps）。
        #   提到 1ms 精度后，读取线程才能真正按 60Hz 跑。
        _win_timer_1ms()
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._frame = None
        self._sample = None
        self._ts = 0.0
        self._seq = 0
        self._fps = 0.0
        self._fps_count = 0
        self._fps_mark = time.monotonic()
        self._last_seq = None          # ★ 只在真的换了一帧时才计数（见 _run）
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read_until_closed, name='FrameHub', daemon=True)
        self._thread.start()

    @property
    def opened(self):
        try:
            return bool(getattr(self.inner, 'opened', True))
        except Exception:
            return True

    def raw_size(self):
        try:
            return self.inner.raw_size()
        except Exception:
            return None

    def _inner_seq(self):
        """底层来源有没有"帧序号"。有就按序号去重（见 _run 的注释）。"""
        for _a in ("frame_seq", "seq"):
            _f = getattr(self.inner, _a, None)
            if callable(_f):
                try:
                    return int(_f())
                except Exception:
                    return None
        return None

    def _read_until_closed(self):
        try:
            self._run()
        finally:
            if self.kind == "capture_card":
                try:
                    self.inner.close()
                except Exception:
                    pass

    def _run(self):
        period = 1.0 / self._reader_fps if self._reader_fps else 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            f = None
            try:
                # ★★ 2026-10-22（VNC 5 帧 / 预览卡顿）：
                #   以前这里**每 1/30 秒都无条件调 inner.grab()**。对 VNC 来说
                #   grab() 要复制一份帧（3 MB），哪怕服务端根本没发新帧 ——
                #   30Hz × 3 MB = 90 MB/s 的无用内存拷贝，弱机上直接吃满一个核。
                #   现在先看内层帧序号：没新帧就跳过，既不拷贝也不重复计数
                #   （所以右上角显示的"VNC xx帧"是**真帧率**，不再是轮询次数）。
                _s = self._inner_seq()
                # ★ 2026-10-25（长跑实测抓到的真 bug）：
                #   上面"没新帧就跳过"有个致命副作用 —— VNC 的**重连是在 grab() 里做的**，
                #   断线后帧序号永远不变，于是这里永远跳过 grab -> 永远不重连，
                #   画面就永久卡在最后一帧（实测停掉 VNC 服务后 60 秒都没恢复）。
                #   所以：来源自己报"不健康"时必须照样调 grab()，让它有机会重连。
                _alive = True
                try:
                    _h = getattr(self.inner, "healthy", None)
                    if callable(_h):
                        _alive = bool(_h())
                except Exception:
                    _alive = True
                if _alive and _s is not None and _s == self._last_seq and self._frame is not None:
                    self._last_seq = _s
                    spent = time.monotonic() - t0
                    if self._stop.wait(max(0.001, period - spent)):
                        break
                    continue
                f = self.inner.grab()
                if f is not None:
                    self._last_seq = _s if _s is not None else self._last_seq
                    now = time.monotonic()
                    timing = getattr(self.inner, "frame_timing", None)
                    epoch, captured_mono, captured_at, signal = (
                        timing() if callable(timing) else (0, now, time.time(), "video"))
                    captured_perf_ns = getattr(self.inner, "captured_perf_ns", None)
                    previous = self._sample
                    content_since = captured_mono
                    if (self.kind == "capture_card" and previous is not None
                            and previous.epoch == epoch and previous.signal == signal
                            and f.shape == previous.frame.shape and f.dtype == previous.frame.dtype
                            and cv2.norm(f, previous.frame, cv2.NORM_INF) == 0):
                        content_since = previous.content_since
                    with self._frame_ready:
                        self._frame = f
                        self._ts = captured_mono
                        self._seq += 1
                        self._sample = FrameSample(f, self._seq, epoch, captured_at, captured_mono,
                                                   content_since, signal, captured_perf_ns)
                        self._fps_count += 1
                        if now - self._fps_mark >= 1.0:
                            self._fps = self._fps_count / max(0.001, now - self._fps_mark)
                            self._fps_count = 0
                            self._fps_mark = now
                        self._frame_ready.notify_all()
                    self._last_error = ''
                else:
                    self._last_error = getattr(self.inner, '_last_error', '') or '底层来源无新帧'
            except Exception as e:
                self._last_error = repr(e)
            spent = time.monotonic() - t0
            delay = max(0.015 if f is None else 0.0, period - spent)
            if delay and self._stop.wait(delay):
                break

    def grab(self):
        with self._lock:
            # 返回只读共享引用：上层视觉全部是读操作，避免每个消费者复制 1366x768 帧。
            return None if self._stop.is_set() else self._frame

    def wait_for_new_frame(self, previous, timeout=0.25):
        with self._frame_ready:
            changed = self._frame_ready.wait_for(
                lambda: self._frame is not previous or self._stop.is_set(), timeout=timeout)
            if changed and not self._stop.is_set():
                if self.kind == "capture_card" and self.sample_issue(self._sample) == "awaiting":
                    return None
                return self._frame
            return None

    def wait_for_new_sample(self, previous_seq, timeout=0.25):
        """Return the latest transport sample. Use sample_issue before acting on it."""
        with self._frame_ready:
            changed = self._frame_ready.wait_for(
                lambda: (self._stop.is_set() or self._sample is not None
                         and self._sample.sequence != previous_seq), timeout=timeout)
            return self._sample if changed and not self._stop.is_set() else None

    def sample_issue(self, sample, now=None):
        now = time.monotonic() if now is None else now
        if (self._stop.is_set() or sample is None
                or sample.epoch != getattr(self.inner, "stream_epoch", 0)
                or not 0 <= now - sample.captured_mono <= CAPTURE_ACTION_MAX_AGE):
            return "awaiting"
        if sample.signal in ("hdcp", "no_signal", "blank"):
            return sample.signal
        if self.kind == "capture_card" and now - sample.content_since >= CAPTURE_FREEZE_SEC:
            return "frozen"
        return ""

    def capture_issue(self):
        with self._lock:
            sample = self._sample
        return self.sample_issue(sample)

    def grab_action_frame(self):
        with self._lock:
            sample = self._sample
        return None if self.sample_issue(sample) else sample.frame

    def frame_age(self):
        with self._lock:
            ts = self._ts
        return time.monotonic() - ts if ts and not self._stop.is_set() else 1e9

    def frame_seq(self):
        with self._lock:
            return int(self._seq)

    def fps(self):
        with self._lock:
            return float(self._fps)

    def healthy(self, max_age=1.0):
        """画面还算"活着"吗。

        ★ 2026-10-22：屏幕静止时（挂机站城里）底层可能好几秒不发新帧，
          单看 frame_age 会误判成掉线。内层能自己回答就先问它（VNC 看连接状态）。
        """
        try:
            _h = getattr(self.inner, "healthy", None)
            if callable(_h):
                r = _h()
                if r:
                    return True
        except Exception:
            pass
        return self.frame_age() <= float(max_age)

    def info(self):
        d = dict(getattr(self.inner, 'info', lambda: {})() or {})
        d.update({'kind': self.kind, 'name': self.name,
                  'age': self.frame_age(), 'fps': self.fps(), 'seq': self.frame_seq()})
        return d

    def close(self, *, timeout=2.5):
        self._stop.set()
        with self._frame_ready:
            self._frame_ready.notify_all()
        if self.kind != "capture_card":
            try:
                self.inner.close()
            except Exception:
                pass
        try:
            if self._thread.is_alive():
                self._thread.join(timeout=timeout)
        except Exception:
            pass
        return not self._thread.is_alive()


# ---------------------------------------------------------------------------
# 视频文件回放（离线测试 / 用录像回归验证视觉管线）
# ---------------------------------------------------------------------------
class VideoFileSource(FrameSource):
    """把一段录像当成"画面来源"回放。

    用途：没有采集卡、也不想开游戏时，用一段录好的游戏视频跑通整条视觉管线；
    或者拿它做识别效果的回归对比（同一段视频，改动前后结果应该一致）。
    循环播放，读到头自动回到开头。
    """

    kind = "video_file"

    def __init__(self, path, target_w=TARGET_W, target_h=TARGET_H, normalize=True,
                 loop=True, realtime=False):
        super().__init__(target_w, target_h, normalize)
        self.path = str(path)
        self.loop = bool(loop)
        self.realtime = bool(realtime)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            self._last_error = "打不开视频 %s" % self.path
            self.name = "视频（失败）"
            return
        self.name = "视频 %s" % os.path.basename(self.path)
        self._fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
        self._t_next = time.monotonic()

    @property
    def opened(self):
        return self.cap is not None and self.cap.isOpened()

    def raw_size(self):
        if not self.opened:
            return None
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def grab(self):
        if not self.opened:
            self._last_error = "未打开"
            return None
        if self.realtime and self._fps > 1:
            # 按视频原速播放（想模拟真实采集节奏时用）
            now = time.monotonic()
            if now < self._t_next:
                time.sleep(min(0.05, self._t_next - now))
            self._t_next = max(now, self._t_next) + 1.0 / self._fps
        ok, f = self.cap.read()
        if not ok or f is None:
            if not self.loop:
                return None
            try:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            except Exception:
                pass
            ok, f = self.cap.read()
            if not ok or f is None:
                return None
        return self._fit(f)

    def close(self):
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 窗口抓屏（现有行为）
# ---------------------------------------------------------------------------
class WindowSource(FrameSource):
    """抓游戏窗口客户区。★ 优先 dxcam（桌面复制，最快）-> mss 兜底。"""

    kind = "window"

    def __init__(self, hwnd, target_w=TARGET_W, target_h=TARGET_H, normalize=True):
        super().__init__(target_w, target_h, normalize)
        self.hwnd = int(hwnd)
        self.sct = None
        self._dx = None                 # dxcam 相机（桌面复制）
        self._last_dx = None            # dxcam 某一瞬间没有新帧时，复用上一帧
        self._dx_fail = 0
        self._dx_err = ""
        self._win32gui = None
        try:
            from mss import MSS
            import win32gui
        except Exception as e:
            # 依赖缺失（例如在只有 venv 的机器上跑）时不要抛异常，标记不可用即可
            self._last_error = "缺少依赖: %r" % e
            self.name = "窗口源（依赖缺失）"
            return
        self._win32gui = win32gui
        self.sct = MSS()
        # ★ 2026-10-01（预览帧率）：mss 抓 1366x768 客户区实测 **17.9ms/帧**（≈56fps 上限），
        #   而推理本身只要 ~36ms —— 两项加起来 54ms，预览最多 18fps，稳不了 30。
        #   dxcam 走桌面复制只要几毫秒，是被控端早就在用的后端（那边是 dxcam>mss>PrintWindow）。
        #   这里让**主程序/预览**也优先用它；不支持的环境（比如虚拟显示、远程桌面）会抛
        #   DXGI_ERROR_UNSUPPORTED，直接退回 mss，功能不受影响。
        try:
            import dxcam
            self._dx = dxcam.create(output_color="BGR")
            if self._dx is None:
                raise RuntimeError("dxcam.create() 返回 None")
            self.name = "窗口 hwnd=%d（dxcam）" % self.hwnd
        except Exception as e:
            self._dx = None
            self._dx_err = str(e)[:80]
            self.name = "窗口 hwnd=%d（mss）" % self.hwnd

    @property
    def opened(self):
        return self.sct is not None

    def geometry(self):
        if self.sct is None or self._win32gui is None:
            return None
        try:
            if not self.hwnd or not self._win32gui.IsWindow(self.hwnd):
                return None
            x, y = self._win32gui.ClientToScreen(self.hwnd, (0, 0))
            r = self._win32gui.GetClientRect(self.hwnd)
            return int(x), int(y), int(r[2]), int(r[3])
        except Exception:
            return None

    def raw_size(self):
        g = self.geometry()
        return (g[2], g[3]) if g else None

    def _on_primary(self, x, y, w, h):
        """窗口是不是完全在主显示器上？（dxcam 默认只抓主输出，不在就退回 mss，免得抓错区域）"""
        try:
            import win32api
            pw = win32api.GetSystemMetrics(0)
            ph = win32api.GetSystemMetrics(1)
            return x >= 0 and y >= 0 and (x + w) <= pw and (y + h) <= ph
        except Exception:
            return True

    def _grab_printwindow(self):
        """用 PrintWindow 抓客户区（**不需要窗口在前台、被别的窗口盖住也行**）。

        ★ 2026-10-02 真机实测加的兜底：
          以前只走"屏幕区域截图"（dxcam/mss）—— 一旦游戏被别的窗口盖住（比如用户
          开着浏览器/聊天窗口），抓到的就是**盖在上面的那个窗口**，模板全不命中，
          表现成"点了没反应"。实测这个客户端支持 PrintWindow(PW_RENDERFULLCONTENT)，
          抓到的帧和前台截图**逐像素一致**（"开始游戏"模板 1.0000 命中）。
        返回 BGR ndarray 或 None。
        """
        try:
            import ctypes
            import ctypes.wintypes as wt
            import numpy as np
            import cv2
        except Exception:
            return None
        try:
            g = self.geometry()
            if not g:
                return None
            _x, _y, w, h = g
            if w < 8 or h < 8:
                return None
            u = ctypes.WinDLL("user32", use_last_error=True)
            gdi = ctypes.WinDLL("gdi32", use_last_error=True)
            hdc = u.GetDC(0)
            if not hdc:
                return None
            memdc = gdi.CreateCompatibleDC(hdc)
            bmp = gdi.CreateCompatibleBitmap(hdc, int(w), int(h))
            old = gdi.SelectObject(memdc, bmp)
            try:
                # 2 = PW_RENDERFULLCONTENT（DirectComposition 内容也能抓到）
                okpw = u.PrintWindow(ctypes.c_void_p(int(self.hwnd)), memdc, 2)
                if not okpw:
                    return None

                class _BIH(ctypes.Structure):
                    _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long),
                                ("biHeight", ctypes.c_long), ("biPlanes", wt.WORD),
                                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                                ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wt.DWORD),
                                ("biClrImportant", wt.DWORD)]

                bi = _BIH()
                bi.biSize = ctypes.sizeof(_BIH)
                bi.biWidth = int(w)
                bi.biHeight = -int(h)
                bi.biPlanes = 1
                bi.biBitCount = 32
                buf = ctypes.create_string_buffer(int(w) * int(h) * 4)
                if not gdi.GetDIBits(memdc, bmp, 0, int(h), buf, ctypes.byref(bi), 0):
                    return None
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(int(h), int(w), 4)
                img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                # 纯黑/纯色说明没抓到真实内容 -> 当作失败，让调用方退回屏幕截图
                if img is None or img.size == 0:
                    return None
                if float(img.mean()) < 3.0 or float(img.std()) < 1.0:
                    return None
                return img
            finally:
                try:
                    gdi.SelectObject(memdc, old)
                    gdi.DeleteObject(bmp)
                    gdi.DeleteDC(memdc)
                    u.ReleaseDC(0, hdc)
                except Exception:
                    pass
        except Exception:
            return None

    def _foreground_is_me(self):
        """游戏窗口现在是不是前台窗口。"""
        try:
            u = ctypes.WinDLL("user32", use_last_error=True)
            return int(u.GetForegroundWindow() or 0) == int(self.hwnd)
        except Exception:
            return True

    def grab(self):
        # ★ 2026-10-02：不在前台就先试 PrintWindow（防止抓到盖在游戏上面的别的窗口）
        if not self._foreground_is_me():
            _pw = self._grab_printwindow()
            if _pw is not None:
                return self.process(_pw)
        g = self.geometry()
        if not g:
            self._last_error = "窗口无效"
            return None
        x, y, w, h = g
        if w <= 0 or h <= 0:
            self._last_error = "客户区尺寸为 0"
            return None
        # ① dxcam（最快）：region=(left, top, right, bottom)；返回 None = 这一瞬没有新帧
        if self._dx is not None:
            try:
                if self._on_primary(x, y, w, h):
                    frame = self._dx.grab(region=(x, y, x + w, y + h))
                    if frame is not None:
                        arr = np.asarray(frame)
                        if arr.shape[0] == h and arr.shape[1] == w:
                            self._last_dx = arr
                            return self._fit(arr)
                        # 尺寸不符 = 抓到了别的输出，退回 mss
                        self._dx_fail = 99
                    elif self._last_dx is not None:
                        return self._fit(self._last_dx)   # 没有新帧：复用上一帧，预览不闪
            except Exception as e:
                self._dx_fail += 1
                self._last_error = "dxcam: %r" % e
            if self._dx_fail >= 5:
                try:
                    self._dx.release()
                except Exception:
                    pass
                self._dx = None
                self.name = "窗口 hwnd=%d（mss，dxcam 已弃用）" % self.hwnd
        # ② mss 兜底
        try:
            raw = np.asarray(self.sct.grab({"left": x, "top": y, "width": w, "height": h}))
            return self._fit(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR))
        except Exception as e:
            self._last_error = repr(e)
            return None

    def close(self):
        if self._dx is not None:
            try:
                self._dx.release()
            except Exception:
                pass
            self._dx = None
        try:
            self.sct.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 采集卡（UVC 摄像头）
# ---------------------------------------------------------------------------
# ============================================================================
# 游戏窗口匹配（采集卡裁切 / 被控端抓屏共用同一套规则）
# ----------------------------------------------------------------------------
# 用户要求：按顺序找这三个窗口，命中其一就抓那个 ——
#     ① 冒险岛怀旧服   ② 新風之谷：經典版   ③ MapleStory Classic World
# 用户特别提醒：②里那个冒号不确定是全角「：」还是半角「:」，不要因此匹配不上。
# 所以这里把标题**归一化**再比：全角/半角冒号、繁简常用字、空格、大小写全部抹平，
# 两种冒号、繁简写法都能命中。
# ============================================================================
GAME_WINDOW_TITLES = ("冒险岛怀旧服", "新風之谷：經典版", "MapleStory Classic World")

# ★ 关键：繁体写「新風之谷」、简体写「新枫之谷」—— 風/枫 是**两个字**（不是简繁对应），
#   所以四个写法（風/楓/风/枫）全部归一到同一个字，否则用户换客户端语言就找不到窗口。
_T2S = str.maketrans({"風": "枫", "楓": "枫", "风": "枫",
                      "經": "经", "懷": "怀", "舊": "旧", "島": "岛",
                      "谷": "谷", "典": "典", "冒": "冒", "险": "险", "險": "险"})


def game_title_key(s):
    """标题归一化：全角/半角冒号、繁简常用字、空格、大小写全部抹平。"""
    s = str(s or "").replace("：", ":").replace("　", " ")
    try:
        s = s.translate(_T2S)
    except Exception:
        pass
    return "".join(ch for ch in s if not ch.isspace()).lower()


_GAME_KEYS = tuple(game_title_key(t) for t in GAME_WINDOW_TITLES)
# 兜底核心词：标题里可能还带别的前后缀（版本号、服务器名等）
_GAME_SOFT_KEYS = ("冒险岛怀旧服", "风之谷", "经典版", "maplestoryclassic", "maplestory")
# ★ 注意：**不能**把"冒险岛"单独当兜底词 —— 我方助手窗口标题是「朦胧冒险岛AI视觉助手」，
#   带"冒险岛"三个字，实测会被误判成游戏（自己把自己抓了）。


def title_matches_game(title):
    """这个窗口标题是不是我们要找的游戏窗口。"""
    k = game_title_key(title)
    if not k:
        return False
    for g in _GAME_KEYS:
        if g and (g in k or k in g):
            return True
    for g in _GAME_SOFT_KEYS:
        if g and g in k:
            return True
    return False


def _title_in_list(title, titles):
    """标题是否命中给定列表里的任意一项（归一化比较；也吃进程名形态）。"""
    k = game_title_key(title)
    if not k:
        return False
    for t in (titles or ()):
        g = game_title_key(t)
        if g and (g in k or k in g):
            return True
    # 单个标题的核心词兜底（例如「新風之谷：經典版」写成「新枫之谷经典版」）
    for t in (titles or ()):
        g = game_title_key(t)
        if not g:
            continue
        core = g.replace("：", "").replace(":", "")
        if len(core) >= 3 and core in k:
            return True
    return False


def find_game_window(titles=GAME_WINDOW_TITLES):
    """按**顺序**找游戏窗口：第 1 个命中的标题就用它（同级里进程名命中优先、客户区大优先）。

    返回 (hwnd, title, (l, t, w, h))；找不到返回 None。rect 为客户区屏幕坐标。
    """
    try:
        import ctypes
        import ctypes.wintypes as _wt      # ★ 必须单独 import：只用 ctypes.wintypes 会 AttributeError
        # ★ 2026-10-12：私有 WinDLL（共享 windll 会被别的模块改 argtypes -> 这里 ClientToScreen 抛异常）
        u = ctypes.WinDLL("user32", use_last_error=True)
    except Exception:
        return None
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    found = []

    # ★★ 2026-10-19：**跳过本进程自己的窗口**。
    #   双机时脚本机上那个"冒充游戏窗口"的 GameViewWindow 标题也叫「冒险岛怀旧服」，
    #   如果这里把它当成真游戏窗口，坐标换算就会拿脚本机的窗口去算 —— 点击直接飞到
    #   游戏机的错误位置。真游戏一定在**别的进程**里，用进程 id 一刀切开最稳。
    import os as _os
    _my_pid = _os.getpid()

    def _cb(hwnd, _lp):
        try:
            if not u.IsWindowVisible(hwnd):
                return True
            _pid = _wt.DWORD(0)
            try:
                u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(_pid))
                if int(_pid.value) == _my_pid:
                    return True
            except Exception:
                pass
            n = u.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            title = buf.value
            if _title_in_list(title, titles):
                r = _wt.RECT()
                u.GetClientRect(ctypes.c_void_p(hwnd), ctypes.byref(r))
                w, h = int(r.right - r.left), int(r.bottom - r.top)
                if w > 50 and h > 50:
                    found.append((hwnd, title, w * h, w, h))
        except Exception:
            pass
        return True

    try:
        u.EnumWindows(CB(_cb), 0)
    except Exception:
        return None
    if not found:
        return None
    found.sort(key=lambda x: -x[2])
    hwnd, title, _area, w, h = found[0]
    pt = _wt.POINT(0, 0)
    try:
        u.ClientToScreen(ctypes.c_void_p(hwnd), ctypes.byref(pt))
    except Exception:
        return None
    return (int(hwnd), title, (int(pt.x), int(pt.y), int(w), int(h)))


def parse_crop_frac(v):
    """把 (x0,y0,x1,y1) 比例校验成合法元组；非法返回 None。

    ★ 2026-10-19：采集卡"只显示游戏窗口"用的框选区域。存比例而不存像素，
      换采集卡分辨率（1080p/720p）或换屏都不用重新框。
    """
    try:
        if not v or len(v) < 4:
            return None
        f = [float(x) for x in v[:4]]
        if not (0.0 <= f[0] < f[2] <= 1.0):
            return None
        if not (0.0 <= f[1] < f[3] <= 1.0):
            return None
        if (f[2] - f[0]) * (f[3] - f[1]) < 0.01:      # 面积太小（<1%）当没设置
            return None
        return tuple(f)
    except Exception:
        return None


@lru_cache(maxsize=2)
def _capture_banner_prefix(name):
    path = Path(__file__).resolve().parent / "vision_assets" / name
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error):
        return None


def _matches_capture_hdcp(hsv):
    reference = _capture_banner_prefix("capture_hdcp_prefix.png")
    if reference is None:
        return False
    height = hsv.shape[0]
    mint = cv2.inRange(hsv, (57, 60, 65), (99, 230, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mint)
    glyphs = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
                    if 0.06 * height <= h <= 0.28 * height and 0.32 * height <= y <= 0.68 * height
                    and 0.25 * h <= w <= 1.1 * h and area >= 0.12 * w * h)
    for start in range(len(glyphs) - 4):
        group = glyphs[start:start + 5]
        left = group[0][0]
        right = max(x + w for x, _, w, _ in group)
        top = min(y for _, y, _, _ in group)
        bottom = max(y + h for _, y, _, h in group)
        if max(y for _, y, _, _ in group) - top > 0.2 * (bottom - top):
            continue
        if not 3.2 <= (right - left) / (bottom - top) <= 5.6:
            continue
        prefix = cv2.resize(mint[top:bottom, left:right], reference.shape[::-1],
                            interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(prefix, reference, cv2.TM_CCOEFF_NORMED)[0, 0]
        if score >= 0.82:
            return True
    return False


def _matches_capture_no_video(hsv):
    reference = _capture_banner_prefix("capture_no_video_prefix.png")
    if reference is None:
        return False
    height = hsv.shape[0]
    mask = cv2.inRange(hsv, (0, 91, 86), (179, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = []
    for label, (x, y, width, glyph_height, area) in enumerate(stats[1:], 1):
        if (0.07 * height <= glyph_height <= 0.28 * height and 0.24 * height <= y <= 0.72 * height
                and 0.25 * glyph_height <= width <= 1.1 * glyph_height
                and area >= 0.12 * width * glyph_height):
            region = np.s_[y:y + glyph_height, x:x + width]
            hue = np.median(hsv[region][:, :, 0][labels[region] == label])
            glyphs.append((x, y, width, glyph_height, hue))
    glyphs.sort()
    bands = ((-13, 10), (10, 25), (24, 38), (55, 86), (88, 110), (108, 135))
    # The first six letters are enough when the last letter falls outside the preview.
    for start in range(len(glyphs) - 5):
        group = glyphs[start:start + 6]
        hues = [glyph[4] for glyph in group]
        if hues[0] >= 167:
            hues[0] -= 180
        if not all(low <= hue <= high for hue, (low, high) in zip(hues, bands)):
            continue
        left = group[0][0]
        right = max(x + width for x, _, width, _, _ in group)
        top = min(y for _, y, _, _, _ in group)
        bottoms = [y + glyph_height for _, y, _, glyph_height, _ in group]
        extent = max(bottoms) - top
        if max(bottoms) - min(bottoms) > 0.19 * extent or not 3.7 <= (right - left) / extent <= 6.5:
            continue
        prefix = cv2.resize(mask[top:max(bottoms), left:right], reference.shape[::-1],
                            interpolation=cv2.INTER_AREA)
        if cv2.matchTemplate(prefix, reference, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.84:
            return True
    return False


def _capture_input_signal(frame):
    if frame is None or frame.ndim != 3 or min(frame.shape[:2]) < 80:
        return "video"
    height, width = frame.shape[:2]
    if width > 640:
        frame = cv2.resize(frame, (640, round(height * 640 / width)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if int(hsv[:, :, 2].max()) <= 12:
        return "blank"
    dark = np.count_nonzero(hsv[:, :, 2] < 48) / hsv[:, :, 2].size
    if dark >= 0.87 and _matches_capture_hdcp(hsv):
        return "hdcp"
    if dark >= 0.92 and _matches_capture_no_video(hsv):
        return "no_signal"
    return "video"


class CaptureCardSource(FrameSource):
    """采集卡 = UVC 摄像头设备。

    为长期双机运行增加两层保护：
      · CAPTURE BUFFERSIZE=1：优先低延迟；
      · 连续读帧失败自动重开设备，USB/驱动偶发异常不会永久卡死。
    """
    kind = "capture_card"

    def __init__(self, index=0, target_w=TARGET_W, target_h=TARGET_H, normalize=True,
                 fourcc=None, width=1920, height=1080, fps=60, backend=None,
                 crop_to_window=True, window_titles=GAME_WINDOW_TITLES, rect_provider=None,
                 crop_frac=None, fast_resize=True, visual_crop=False):
        super().__init__(target_w, target_h, normalize)
        # ★★★ 2026-10-10（用户要求）：采集卡拿到的整屏画面里**只保留游戏窗口**那部分。
        #   以前 grab() 直接把整屏交出去，脚本按 1366x768 标定的坐标去认小地图/血蓝就会全错。
        #   现在按 GAME_WINDOW_TITLES 顺序找到游戏窗口，裁它的客户区再交出去；
        #   找不到窗口（例如游戏在另一台机器上）就退回整屏，并用日志说清楚。
        self.crop_to_window = bool(crop_to_window)
        self.window_titles = tuple(window_titles or GAME_WINDOW_TITLES)
        # ★ 被控端回报窗口位置的回调（可选）：两机模式下游戏在另一台机器上，
        #   脚本机本地找不到窗口，只能问被控端要坐标。调用方把 query_rect 传进来即可。
        self.rect_provider = rect_provider
        # ★ 2026-10-19（用户要求：采集卡"只拿游戏窗口"，且游戏机不跑任何程序）：
        #   crop_frac = (x0, y0, x1, y1) 全是 0~1 的比例 —— 由**脚本机**上一次"框选"
        #   记下来的游戏窗口区域。用比例存，换采集卡分辨率/换屏幕都不用重新框。
        self.crop_frac = parse_crop_frac(crop_frac)
        self._last_raw = None
        self._last_game_frame = None
        self._reported_frame_shapes = None
        self._signal_snapshot = (0.0, "awaiting", None)
        self._next_signal_check = 0.0
        self.stream_epoch = 0
        self._frame_timing = (0, 0.0, 0.0, "awaiting")
        self.captured_perf_ns = None
        self._crop_from_remote = False
        self.res_note = ""
        self._crop_rect = None
        self._crop_find_t = 0.0
        self._crop_logged = ""
        self.visual_crop = bool(visual_crop)
        self._visual_crop_lock = threading.Lock()
        self._visual_input_shape = None
        self._visual_pending_rect = None
        self._visual_last_seen = 0.
        self._visual_next_probe = 0.
        self._want_index = int(index)      # 用户指定的序号（自动换号时用来打日志）
        self.index = int(index)
        self.fourcc = fourcc
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        # backend 可以是 "DSHOW"/"MSMF" 字符串（配置里存的就是这个），也可以是 cv2 常量
        self._picked_once = False
        # 轻微缩小用 LINEAR（快 3 倍）；想要以前的 AREA 质量可设 capture_fast_resize=false
        self.fast_resize = bool(fast_resize)
        _be = _cv_backend_id(backend)
        supported = {_cv_backend_id(name) for name, _display in CAPTURE_BACKENDS}
        self._pinned_backend = _be if _be in supported else None
        self.backend = self._pinned_backend or cv2.CAP_DSHOW
        self.cap = None
        self._io_lock = threading.RLock()
        self._fail_streak = 0
        self._reopen_after = 0.0
        # ★ 2026-10-22（用户反馈"采集卡只有 5 帧"）：
        #   CAP_PROP_FPS 只回"请求值"，很多卡明明只给 5 帧也报 30。
        #   这里在**后台**（grab 里）实测算出来的帧率，太低就自动降级一次
        #   （MJPG -> 720p），全程不碰界面线程，也不会卡住"连接"按钮。
        self._rate_n = 0
        self._rate_t0 = time.monotonic()
        self._rate_done = False
        self._rate_tries = 0
        self.delivered_fps = 0.0
        self._rate_note = ""
        # 性能诊断：解码/缩放各占多少（每 5 秒打一条，最多 3 条，方便售后看）
        self._perf_n = 0
        self._perf_read = 0.0
        self._perf_fit = 0.0
        self._perf_t = time.monotonic()
        self._perf_logs = 0
        self.fps_note = ""
        self._opened_ok = self._open_device()
        if self._opened_ok:
            self.name = "采集卡 #%d" % self.index
        else:
            self.name = "采集卡 #%d（失败）" % self.index

    def _try_open_index(self, idx, only_backend=None):
        """打开采集设备并确认能读到帧。两个 Windows 后端各自编号。"""
        _cands = []
        if self._pinned_backend is not None:
            idx = self._want_index
            _cands = [self._pinned_backend]
        elif only_backend is not None:
            _cands = [int(only_backend)]
        else:
            for _be in (self.backend, *self._alt_backends(), 0):
                if _be not in _cands:
                    _cands.append(_be)
        for be in _cands:
            cap = None
            try:
                with silence_c_stderr():
                    cap = cv2.VideoCapture(int(idx), int(be))
            except Exception:
                cap = None
            if cap is None or not cap.isOpened():
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
                continue
            self._opened_device_pairs.add((int(be), int(idx)))
            # BUFFERSIZE=1 低延迟优先（部分驱动忽略，不影响）
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if self.fourcc:
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                except Exception:
                    pass
            for prop, val in ((cv2.CAP_PROP_FRAME_WIDTH, self.req_width),
                              (cv2.CAP_PROP_FRAME_HEIGHT, self.req_height),
                              (cv2.CAP_PROP_FPS, self.req_fps)):
                try:
                    cap.set(prop, val)
                except Exception:
                    pass
            # 预热 + 必须真的读得到帧（打不开的设备有时 isOpened=True 但读不出）
            ok_read = False
            try:
                for _ in range(3):
                    r, fr = cap.read()
                    if r and fr is not None and getattr(fr, "size", 0):
                        ok_read = True
                        break
            except Exception:
                ok_read = False
            if not ok_read:
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            # 记下**实际**用的是哪个后端（OpenCV 5 支持 CAP_PROP_BACKEND）
            try:
                _b = int(cap.get(cv2.CAP_PROP_BACKEND))
                if _b:
                    if self._pinned_backend is not None and _b != self._pinned_backend:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        continue
                    self._opened_device_pairs.add((_b, int(idx)))
                    if _b != self.backend:
                        _LOG("采集卡：序号 %d 实际用的后端是 %s（配置里是 %s）"
                             % (int(idx), _backend_name_of(_b), _backend_name_of(self.backend)))
                    self.backend = _b
            except Exception:
                pass
            return cap
        return None

    @property
    def opened_device(self):
        """当前设备尝试打开过句柄，包括已打开但未读到画面的情况。"""
        return (self.backend, self.index) in self._opened_device_pairs

    def _alt_backends(self):
        """除主后端之外还要试的后端（DSHOW <-> MSMF），ANY 放到最后。"""
        out = []
        for _n, _d in CAPTURE_BACKENDS:
            _b = _cv_backend_id(_n)
            if _b is not None and _b != self.backend:
                out.append(_b)
        return out

    def _measure_open(self, cap):
        """打开成功的 cap 亮一下分辨率/是否 16:9，用来给候选设备打分。"""
        try:
            self._apply_cap_params(cap)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ok, f = cap.read()
            if ok and f is not None and getattr(f, "size", 0):
                h, w = int(f.shape[0]), int(f.shape[1])
            return (w, h)
        except Exception:
            return (0, 0)

    def _apply_cap_params(self, cap):
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if self.fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            except Exception:
                pass
        for prop, val in ((cv2.CAP_PROP_FRAME_WIDTH, self.req_width),
                          (cv2.CAP_PROP_FRAME_HEIGHT, self.req_height),
                          (cv2.CAP_PROP_FPS, self.req_fps)):
            try:
                cap.set(prop, val)
            except Exception:
                pass

    def _open_device(self):
        self._opened_device_pairs = set()
        cap = None
        attempted_pair = None
        if self._pinned_backend is not None:
            self.index = self._want_index
            self.backend = self._pinned_backend
            cap = self._try_open_index(self.index, only_backend=self.backend)
            if cap is None:
                self._last_error = "未能读取 %s #%d 的画面" % (
                    _backend_name_of(self.backend), self.index)
                return False
        elif self._picked_once:
            attempted_pair = (self.backend, self.index)
            cap = self._try_open_index(self.index, only_backend=self.backend)
        if cap is None:
            # ★★ 2026-10-26：以前这里"按顺序试 0..3，第一个能打开就用" —— 于是
            #   摄像头/虚拟摄像头先被打开，用户看到的画面就是摄像头，采集卡永远轮不到。
            #   现在：**两个后端都扫、每个都量分辨率，再按"像不像采集卡"挑**：
            #   1080p + 16:9 优先，其次 720p，最后才轮到 640x480 那种。
            #   先扫 DirectShow（快），它一个 720p 以上都没有才去扫 MSMF（慢，可能要几十秒）。
            best = None      # (score, cap, idx, backend)
            indices = list(range(4))
            if self._want_index >= 4:
                indices.insert(0, self._want_index)
            for be_name, _disp in CAPTURE_BACKENDS:
                _bid = _cv_backend_id(be_name)
                if _bid is None:
                    continue
                for _i in indices:
                    if (_bid, _i) == attempted_pair:
                        continue
                    try:
                        c = self._try_open_index(_i, only_backend=_bid)
                    except Exception:
                        c = None
                    if c is None:
                        continue
                    w, h = self._measure_open(c)
                    sc = 0.0
                    if w >= 1920 and h >= 1080:
                        sc = 100.0
                    elif w >= 1280 and h >= 720:
                        sc = 60.0
                    elif w >= 640:
                        sc = 10.0
                    try:
                        if h and abs(float(w) / float(h) - 1.7778) < 0.08:
                            sc += 15.0
                    except Exception:
                        pass
                    if best is None or sc > best[0]:
                        if best is not None:
                            try:
                                best[1].release()
                            except Exception:
                                pass
                        # 记下**这个 cap 实际用的后端**（扫描时 self.backend 会被改来改去，
                        #  最后如果不还原，重连时就会用错后端 -> 打开另一个设备）
                        try:
                            _ab = int(c.get(cv2.CAP_PROP_BACKEND)) or int(_bid)
                        except Exception:
                            _ab = int(_bid)
                        best = (sc, c, _i, _ab)
                    else:
                        try:
                            c.release()
                        except Exception:
                            pass
                if best is not None:
                    break      # DirectShow 已经找到像采集卡的，就别再等 MSMF（很慢）
            if best is not None:
                _sc, cap2, _i, _bid = best
                # 扫描过程会反复改 self.backend，这里**还原成选中那个设备的实际后端**
                self.backend = int(_bid)
                self.index = int(_i)
                self._auto_index = int(_i)
                cap = cap2
                self.res_note = "（自动选 #%d / %s）" % (_i, _backend_name_of(self.backend))
                _LOG("采集卡：自动选了 %s #%d" % (_backend_name_of(self.backend), _i))
        if cap is not None:
            self._picked_once = True      # 记住"这个会话已经挑好设备了"，重连别乱换
        if cap is None:
            self._last_error = "本次扫描未找到可读取画面的采集设备"
            return False
        # ★ BUFFERSIZE=1 是低延迟优先；部分驱动会忽略此属性，不影响后面的重连。
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if self.fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            except Exception:
                pass
        for prop, val in ((cv2.CAP_PROP_FRAME_WIDTH, self.req_width),
                          (cv2.CAP_PROP_FRAME_HEIGHT, self.req_height),
                          (cv2.CAP_PROP_FPS, self.req_fps)):
            try:
                cap.set(prop, val)
            except Exception:
                pass
        self.cap = cap
        # 预热：前几帧可能黑屏/花屏。
        try:
            for _ in range(5):
                cap.read()
        except Exception:
            pass
        self._fail_streak = 0
        self._reopen_after = 0.0
        self._last_error = ""
        # ★★★ 关键自检：采集卡经常**忽略**请求的分辨率（实测手上这张一直给 640x480），
        #   这里把真实分辨率记下来显示在名字里，避免"以为在跑 1080p、其实只有 480p"。
        try:
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if aw and ah:
                if aw != self.req_width or ah != self.req_height:
                    self.res_note = ("分辨率 %dx%d（请求 %dx%d，卡忽略了设置）"
                                     % (aw, ah, self.req_width, self.req_height))
                    self.name = "采集卡 #%d（%dx%d，注意：请求的是 %dx%d）" % (
                        self.index, aw, ah, self.req_width, self.req_height)
                else:
                    self.res_note = "分辨率 %dx%d" % (aw, ah)
        except Exception:
            pass
        # ★★★ 2026-10-21（用户反馈"采集卡只有 5 帧"）：
        #   1080p 用 YUY2 时 USB 带宽不够，很多卡会掉到 5~10 帧 —— 必须明确要 MJPG。
        #   这里把**实际协商到的帧率**读出来：太低就再试一次"不指定像素格式"，谁快用谁。
        self.fps_note = ""
        try:
            _got = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        except Exception:
            _got = 0.0
        if self.fourcc and 0 < _got < 20:
            _alt = self._reopen_no_fourcc()
            if _alt is not None and _alt > _got + 1.0:
                _got = _alt
        if 0 < _got < 20:
            self.fps_note = ("设备只给 %.0f 帧/秒" % _got)
            self.name = (self.name or "采集卡") + "（%.0f 帧/秒：换 MJPG 或 USB3 口）" % _got
        return True

    def _reopen_no_fourcc(self):
        """用"不指定像素格式"重开一次，返回实际帧率；失败恢复原格式并返回 None。

        ★ 2026-10-21：个别卡请求 MJPG 反而更慢（驱动 bug），谁快就用谁。
        """
        _saved = self.fourcc
        cap = None
        try:
            with self._io_lock:
                try:
                    if self.cap is not None:
                        self.cap.release()
                except Exception:
                    pass
                self.cap = None
                self.fourcc = None
                cap = self._try_open_index(self.index)
                if cap is None:
                    self.fourcc = _saved
                    cap = self._try_open_index(self.index)
                    if cap is None:
                        return None
                self.cap = cap
                try:
                    return float(cap.get(cv2.CAP_PROP_FPS) or 0)
                except Exception:
                    return 0.0
        except Exception:
            self.fourcc = _saved
            return None

    def _reopen_device(self):
        now = time.monotonic()
        if now < self._reopen_after:
            return False
        self._reopen_after = now + 2.0
        try:
            with self._io_lock:
                self._invalidate_stream()
                if self.cap is not None:
                    self.cap.release()
                self.cap = None
                ok = self._open_device()
        except Exception as e:
            self._last_error = "采集卡重连失败: %r" % e
            return False
        if ok:
            self._last_error = ""
            return True
        return False

    @property
    def opened(self):
        return self.cap is not None and self.cap.isOpened()

    def raw_size(self):
        if not self.opened:
            return None
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def raw_fps(self):
        if not self.opened:
            return 0.0
        try:
            return float(self.cap.get(cv2.CAP_PROP_FPS))
        except Exception:
            return 0.0

    def fourcc_str(self):
        if not self.opened:
            return "?"
        try:
            v = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
        except Exception:
            return "?"

    def _observe_input_frame(self, frame):
        now = time.monotonic()
        last_at, status, _ = self._signal_snapshot
        if now >= self._next_signal_check or now - last_at > 1.25:
            self._next_signal_check = now + 0.4
            try:
                status = _capture_input_signal(frame)
            except cv2.error:
                status = "video"
        height, width = frame.shape[:2]
        self._signal_snapshot = (now, status, (width, height))

    def info(self):
        at, status, size = self._signal_snapshot
        if not at or time.monotonic() - at > 1.25:
            status = "awaiting"
        if status == "video" and self.visual_crop and self._crop_rect is None:
            status = "crop_searching"
        messages = {"hdcp": "HDMI 输入显示 HDCP 保护提示",
                    "no_signal": "采集卡已连接，HDMI 无信号",
                    "blank": "HDMI 当前为黑屏",
                    "awaiting": "尚未收到新画面帧",
                    "crop_searching": "正在识别游戏画面的边界",
                    "video": "已收到采集画面"}
        return {"kind": self.kind, "name": self.name, "raw": size,
                "target": (self.target_w, self.target_h), "error": self._last_error,
                "signal_status": status, "signal_message": messages[status]}

    def grab(self):
        if not self.opened:
            self._reopen_device()
            if not self.opened:
                self._last_error = "设备未打开"
                return None
        try:
            _t_read0 = time.perf_counter()
            with self._io_lock:
                ok, f = self.cap.read()
                _t_read = time.perf_counter() - _t_read0
                if ok and f is not None and f.size:
                    captured_perf_ns = time.perf_counter_ns()
                    epoch, captured_mono, captured_at = self.stream_epoch, time.monotonic(), time.time()
                    self._observe_input_frame(f)
                    signal = self._signal_snapshot[1]
            if not ok or f is None or not f.size:
                self._fail_streak += 1
                self._last_error = "read 失败 (%d)" % self._fail_streak
                if self._fail_streak >= 3:
                    self._reopen_device()
                return None
            self._fail_streak = 0
            self._last_error = ""
            self._rate_tick(f)
            if epoch != self.stream_epoch:
                return None
            raw_shape = f.shape
            f = self._maybe_crop(f)
            if f is None or epoch != self.stream_epoch:
                return None
            self._last_game_frame = f
            out = self._fit(f)
            self._frame_timing = (epoch, captured_mono, captured_at, signal)
            self.captured_perf_ns = captured_perf_ns
            try:
                self._perf_tick(_t_read, time.perf_counter() - _t_read0 - _t_read)
                if out is not None:
                    shapes = epoch, raw_shape, f.shape, out.shape
                    if shapes != self._reported_frame_shapes:
                        self._reported_frame_shapes = shapes
                        _LOG("采集卡帧尺寸：epoch=%d raw_shape=%s crop_shape=%s working_shape=%s" % shapes)
            except Exception:
                pass
            return out
        except Exception as e:
            self._fail_streak += 1
            self._last_error = repr(e)
            if self._fail_streak >= 3:
                self._reopen_device()
            return None

    def latest_unscaled_game_frame(self):
        """Return the last cropped capture before resizing, for small text OCR."""
        return self._last_game_frame

    def frame_timing(self):
        return self._frame_timing

    def _invalidate_stream(self):
        self.stream_epoch += 1
        self.captured_perf_ns = None
        self._signal_snapshot = (0.0, "awaiting", None)
        self._next_signal_check = 0.0
        self._last_raw = self._last_game_frame = None
        if getattr(self, "visual_crop", False):
            self._reset_visual_crop()

    def _reset_visual_crop(self):
        self._crop_rect = None
        self._visual_input_shape = None
        self._visual_pending_rect = None
        self._visual_last_seen = 0.
        self._visual_next_probe = 0.

    def set_crop_mode(self, *, visual_crop, crop_to_window, crop_frac):
        visual_crop = bool(visual_crop)
        mode = (visual_crop, bool(crop_to_window) and not visual_crop,
                None if visual_crop else parse_crop_frac(crop_frac))
        with self._visual_crop_lock:
            if mode != (self.visual_crop, self.crop_to_window, self.crop_frac):
                self.visual_crop, self.crop_to_window, self.crop_frac = mode
                self._crop_find_t = 0.
                self._invalidate_stream()
                if not visual_crop:
                    self._reset_visual_crop()

    @staticmethod
    def _same_client_rect(first, second):
        return first is not None and second is not None and all(
            abs(a - b) <= 2 for a, b in zip(first, second)
        )

    def _crop_visual_client(self, frame):
        from .game_client_crop import locate_game_client

        with self._visual_crop_lock:
            now = time.monotonic()
            if frame.shape[:2] != self._visual_input_shape:
                if self._crop_rect is not None:
                    self._invalidate_stream()
                self._visual_input_shape = frame.shape[:2]
                self._visual_pending_rect = None
                self._visual_next_probe = 0.
            if now >= self._visual_next_probe:
                self._visual_next_probe = now + .35
                candidate = locate_game_client(frame)
                if self._same_client_rect(candidate, self._crop_rect):
                    self._visual_last_seen = now
                elif candidate is not None:
                    if self._crop_rect is not None:
                        # Existing samples use the old screen-to-game transform.
                        self._invalidate_stream()
                        self._visual_input_shape = frame.shape[:2]
                        self._visual_next_probe = now + .35
                    if self._same_client_rect(candidate, self._visual_pending_rect):
                        self._crop_rect = candidate
                        self._visual_last_seen = now
                        self._visual_pending_rect = None
                        _LOG("自动框选游戏画面：x=%d y=%d 宽=%d 高=%d" % candidate)
                    else:
                        self._visual_pending_rect = candidate
                else:
                    self._visual_pending_rect = None
                    if self._crop_rect is not None and now - self._visual_last_seen > 1.:
                        self._invalidate_stream()
                        _LOG("自动框选：正在重新识别游戏画面")
            if self._crop_rect is None:
                return None
            l, t, w, h = self._crop_rect
            return frame[t:t + h, l:l + w]

    # ---------- 采集卡：实测帧率 + 自动降级（2026-10-22） ----------

    def _perf_tick(self, read_s, fit_s):
        """每 5 秒汇总一次"每帧花了多少"，写明解码/缩放各多少（最多打 3 条）。"""
        if self._perf_logs >= 3:
            return
        self._perf_n += 1
        self._perf_read += float(read_s)
        self._perf_fit += float(fit_s)
        now = time.monotonic()
        if now - self._perf_t < 5.0:
            return
        n = max(1, self._perf_n)
        _LOG("采集卡性能：解码 %.1f ms/帧，缩放 %.1f ms/帧，实测 %.1f 帧/秒"
             "（%s，%dx%d %s）"
             % (1000.0 * self._perf_read / n, 1000.0 * self._perf_fit / n,
                n / max(0.001, now - self._perf_t),
                _backend_name_of(self.backend), self.req_width, self.req_height,
                (self.fourcc or "驱动默认")))
        self._perf_logs += 1
        self._perf_n = 0
        self._perf_read = 0.0
        self._perf_fit = 0.0
        self._perf_t = now

    def _rate_tick(self, frame=None):
        """统计**实测**交付帧率；太低就自动降级一次参数（MJPG -> 720p）。

        为什么不信 CAP_PROP_FPS：绝大多数 UVC 驱动只把这个属性回成"请求值"
        （请求 60 就报 60），实际 USB 带宽不够时真正只给 5~10 帧。
        所以这里按"真的读到多少帧 / 真的过了多少秒"算。
        """
        if self._rate_done:
            return
        self._rate_n += 1
        _el = time.monotonic() - self._rate_t0
        # ★ 2026-10-26：样本太少不下结论。采集卡没信号时 read() 可能很慢，
        #   2.5 秒内只到几帧 —— 那时判"帧率太低"会来回降级，反而把参数搞乱。
        if _el < 4.0 or self._rate_n < 8:
            return
        # 低对比度画面无法用来判断 HDMI 信号或带宽，保留当前采集参数。
        _flat = False
        try:
            if frame is not None and getattr(frame, "size", 0):
                _flat = float(frame.std()) < 3.0
        except Exception:
            _flat = False
        _rate = self._rate_n / max(0.001, _el)
        self.delivered_fps = _rate
        if _rate >= 12.0:
            self._rate_done = True
            if _rate < 20.0:
                self._rate_note = "实测只有 %.0f 帧/秒" % _rate
            return
        if _flat:
            self._rate_done = True
            self._rate_note = "画面接近全黑或低对比度，实测 %.0f 帧/秒" % _rate
            try:
                _LOG("采集卡：" + self._rate_note)
            except Exception:
                pass
            return
        # 太慢：按顺序试"更省带宽"的参数，每次只试一次
        attempts = [
            # ★ 2026-10-31：第一顺位是"**不指定像素格式**"——很多卡在这种模式下给
            #   NV12/YUY2，解码比 MJPG 快得多（MJPG 1080p 软解要 10~15 ms）。
            (None, int(self.req_width), int(self.req_height)),
            ("MJPG", int(self.req_width), int(self.req_height)),
            (None, 1280, 720),
            ("MJPG", 1280, 720),
        ]
        while self._rate_tries < len(attempts):
            _fc, _w, _h = attempts[self._rate_tries]
            self._rate_tries += 1
            if (_fc == self.fourcc and _w == int(self.req_width)
                    and _h == int(self.req_height)):
                continue
            try:
                _LOG("采集卡实测只有 %.0f 帧/秒，试着换成 %s %dx%d 重新打开"
                     % (_rate, _fc or "默认格式", _w, _h))
            except Exception:
                pass
            if self._reopen_with(_fc, _w, _h):
                self._rate_n = 0
                self._rate_t0 = time.monotonic()
                self._rate_note = "已自动降级到 %s %dx%d" % (_fc or "默认格式", _w, _h)
                return
        self._rate_done = True
        self._rate_note = ("实测只有 %.0f 帧/秒（换 MJPG / 换 USB3 口 / 加采集卡电源）"
                           % _rate)
        try:
            _LOG("采集卡" + self._rate_note)
        except Exception:
            pass

    def _reopen_with(self, fourcc, w, h):
        """用指定（像素格式, 宽, 高）重开设备；成功返回 True。"""
        cap = None
        try:
            with self._io_lock:
                self._invalidate_stream()
                try:
                    if self.cap is not None:
                        self.cap.release()
                except Exception:
                    pass
                self.cap = None
                _old = (self.fourcc, self.req_width, self.req_height)
                self.fourcc, self.req_width, self.req_height = fourcc, int(w), int(h)
                cap = self._try_open_index(self.index)
                if cap is None:
                    self.fourcc, self.req_width, self.req_height = _old
                    cap = self._try_open_index(self.index)
                    if cap is None:
                        return False
                self.cap = cap
            try:
                self._fail_streak = 0
                self._last_error = ""
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _maybe_crop(self, frame):
        """把整屏画面裁到游戏窗口客户区（按 GAME_WINDOW_TITLES 顺序找）。

        找不到窗口就原样返回（比如游戏在另一台机器、或窗口最小化）——
        这时会在日志里说清楚，而不是悄悄交一整屏出去让识别全错。
        """
        if frame is None:
            return frame
        # 留一份**裁切前**的整屏帧：界面"框选游戏画面"要拿它画
        try:
            self._last_raw = frame
        except Exception:
            pass
        if getattr(self, "visual_crop", False):
            return self._crop_visual_client(frame)
        if self.crop_frac and not self.crop_to_window:
            # 只按框选区域裁（连窗口查找都不做，最省）
            try:
                h0, w0 = frame.shape[:2]
                x0, y0, x1, y1 = self.crop_frac
                l, t = int(x0 * w0), int(y0 * h0)
                w, h = int((x1 - x0) * w0), int((y1 - y0) * h0)
                if w > 8 and h > 8:
                    return frame[t:t + h, l:l + w]
            except Exception:
                pass
            return frame
        if not self.crop_to_window:
            return frame
        now = time.monotonic()
        if self._crop_rect is None or now - self._crop_find_t >= 2.0:
            self._crop_find_t = now
            try:
                hit = find_game_window(self.window_titles)
            except Exception:
                hit = None
            if hit is not None:
                self._crop_rect = hit[2]
                self._crop_from_remote = False
                if self._crop_logged != hit[1]:
                    self._crop_logged = hit[1]
                    self._last_error = ""
                    self.name = "采集卡 #%d（裁到窗口 %s）" % (self.index, hit[1])
            else:
                # 本地没找到（两机模式）-> 问被控端要游戏窗口坐标
                self._crop_rect = None
                got_remote = False
                if callable(self.rect_provider):
                    try:
                        rr = self.rect_provider()
                    except Exception:
                        rr = None
                    if rr and len(rr) >= 4 and int(rr[2]) > 8 and int(rr[3]) > 8:
                        # ★ 2026-10-19：被控端可能再多带 (屏幕宽, 屏幕高) —— 采集卡抓的是
                        #   **整屏**（比如 1920x1080），而窗口矩形是那台机器的屏幕坐标；
                        #   两边分辨率不一样时必须按比例换算，否则裁出来会偏/缺一块。
                        _l, _t, _w, _h = int(rr[0]), int(rr[1]), int(rr[2]), int(rr[3])
                        if len(rr) >= 6:
                            try:
                                _sw, _sh = int(rr[4]), int(rr[5])
                            except Exception:
                                _sw = _sh = 0
                            if _sw > 0 and _sh > 0:
                                _fh, _fw = frame.shape[:2]
                                if (_fw, _fh) != (_sw, _sh):
                                    _kx = float(_fw) / float(_sw)
                                    _ky = float(_fh) / float(_sh)
                                    _l, _t = int(round(_l * _kx)), int(round(_t * _ky))
                                    _w, _h = int(round(_w * _kx)), int(round(_h * _ky))
                        self._crop_rect = (_l, _t, _w, _h)
                        got_remote = True
                        self._crop_from_remote = True
                        if self._crop_logged != "(远端)":
                            self._crop_logged = "(远端)"
                            self._last_error = ""
                            self.name = "采集卡 #%d（按被控端回报的窗口位置裁切）" % self.index
                if not got_remote and self._crop_logged != "(整屏)":
                    self._crop_logged = "(整屏)"
                    self._last_error = ("未找到游戏窗口（%s），采集卡暂时按整屏处理；"
                                        "被控端也没回报窗口位置" % ("/".join(self.window_titles)))
        if not self._crop_rect:
            return frame
        try:
            h, w = frame.shape[:2]
            l, t, cw, ch = self._crop_rect
            l = max(0, min(int(l), max(0, w - 8)))
            t = max(0, min(int(t), max(0, h - 8)))
            r = max(l + 8, min(l + int(cw), w))
            b = max(t + 8, min(t + int(ch), h))
            return frame[t:b, l:r]
        except Exception:
            return frame

    def close(self):
        with self._io_lock:
            try:
                if self.cap is not None:
                    self.cap.release()
            except Exception:
                pass
            finally:
                self.cap = None
                self._invalidate_stream()



# ---------------------------------------------------------------------------
# 采集设备枚举（2026-10-26 重做）
# ---------------------------------------------------------------------------
#  为什么以前会"连到摄像头、连不到采集卡"：
#    · OpenCV 的 **DirectShow 序号**和 **MSMF 序号**是两套完全不同的编号；
#    · 采集卡在 Win10/11 上常常**只有 MSMF 能打开**（DirectShow 里根本没有它），
#      而摄像头/虚拟摄像头（OBS）往往正好占着 DirectShow 的低序号；
#    · 旧代码只试 CAP_DSHOW，还"打不开就换下一个序号"，于是第一个能打开的就是摄像头。
#  现在：两个后端**都枚举**，谁打开、打开成什么分辨率、什么格式，全部记录下来给上层挑。
CAPTURE_BACKENDS = [
    ("DSHOW", "DirectShow"),
    ("MSMF", "Media Foundation"),
]


def _cv_backend_id(name):
    """'DSHOW'/'MSMF' -> cv2 常量；认不出返回 None。"""
    n = str(name or "").strip().upper()
    if n in ("DSHOW", "DIRECTSHOW"):
        return getattr(cv2, "CAP_DSHOW", 700)
    if n in ("MSMF", "MEDIAFOUNDATION", " MEDIA"):
        return getattr(cv2, "CAP_MSMF", 1400)
    if n in ("ANY", "AUTO"):
        return 0
    if n == "":
        return None          # 空 = 让程序自己挑（不是"任意后端"）
    try:
        return int(n)
    except Exception:
        return None


def _backend_name_of(bid):
    try:
        bid = int(bid)
    except Exception:
        return "?"
    if bid == getattr(cv2, "CAP_DSHOW", 700):
        return "DSHOW"
    if bid == getattr(cv2, "CAP_MSMF", 1400):
        return "MSMF"
    if bid == 0:
        return "ANY"
    return str(bid)


def probe_capture_devices(max_index=6, backends=None, want=(1920, 1080),
                          fps=60, keep_frames=True, log=None):
    """把每个（后端, 序号）都打开试一次，返回设备清单。

    返回 [{backend, backend_name, index, opened, width, height, fps, fourcc,
           mean, diff, frame}]（frame 只在 keep_frames 时给，缩略图用）。
    注意：MSMF 打开"无信号"的采集卡可能要 5~10 秒，整个枚举慢是正常的。
    """
    _log = log or (lambda _m: None)
    _old_level = None
    try:
        _old_level = cv2.setLogLevel(0)
    except Exception:
        pass
    want_w, want_h = int(want[0]), int(want[1])
    pairs = []
    for name, _disp in (backends or CAPTURE_BACKENDS):
        bid = _cv_backend_id(name)
        if bid is None:
            continue
        for idx in range(int(max_index)):
            pairs.append((name, bid, idx))
    out = []
    for name, bid, idx in pairs:
        cap = None
        item = {"backend": bid, "backend_name": name, "index": idx,
                "opened": False, "width": 0, "height": 0, "fps": 0.0,
                "fourcc": "", "mean": None, "diff": None, "frame": None,
                # ★ 2026-11-04：区分"打不开"和"打开了但读不到帧"。
                #   以前 f1 is None 直接 continue —> 采集卡无信号 / 被半占用 /
                #   USB 带宽不足时，**整个设备列表会变成空的**（用户以为没设备）。
                #   现在保留这条记录并打标记，列表至少能显示出"这个设备存在但没画面"。
                "no_frame": False, "reason": ""}
        try:
            with silence_c_stderr():
                cap = cv2.VideoCapture(int(idx), int(bid))
                if not cap.isOpened():
                    item["reason"] = "打不开（被别的程序占用 / 序号不对）"
                    continue
                # 先设参数再读第一帧：MSMF 下"先读再 set"会触发 OpenCV 的
                # (_step >= minstep) 断言（实测 5.0.0），必须先设后读。
                for prop, val in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                                  (cv2.CAP_PROP_FRAME_WIDTH, want_w),
                                  (cv2.CAP_PROP_FRAME_HEIGHT, want_h),
                                  (cv2.CAP_PROP_FPS, int(fps)),
                                  (cv2.CAP_PROP_BUFFERSIZE, 1)):
                    try:
                        cap.set(prop, val)
                    except Exception:
                        pass
                f1 = None
                for _ in range(12):
                    ok, f = cap.read()
                    if ok and f is not None and getattr(f, "size", 0):
                        f1 = f
                if f1 is None:
                    item["no_frame"] = True
                    item["reason"] = "设备已打开，本次检测未读到画面"
                    _log("采集设备：%s #%d，%s" % (name, idx, item["reason"]))
                    continue
                item["opened"] = True
                item["height"], item["width"] = int(f1.shape[0]), int(f1.shape[1])
                item["mean"] = round(float(f1.mean()), 1)
                try:
                    v = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
                    item["fourcc"] = "".join(chr((v >> (8 * k)) & 0xFF) for k in range(4)) if v else "?"
                except Exception:
                    pass
                try:
                    item["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0)
                except Exception:
                    pass
                f2 = None
                for _ in range(3):
                    ok, f = cap.read()
                    if ok and f is not None and getattr(f, "size", 0) and f.shape == f1.shape:
                        f2 = f
                if f2 is not None:
                    try:
                        item["diff"] = round(float(np.abs(f1.astype(np.int16)
                                                          - f2.astype(np.int16)).mean()), 3)
                    except Exception:
                        pass
                if keep_frames:
                    try:
                        item["frame"] = f1.copy()
                    except Exception:
                        pass
                _log("采集设备：%s #%d -> %dx%d %s @%.0f"
                     % (name, idx, item["width"], item["height"],
                        item["fourcc"] or "?", item["fps"]))
        except Exception as _e:
            _log("采集设备：%s #%d 探测异常 %r" % (name, idx, _e))
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            if item["opened"] or item["no_frame"]:
                out.append(item)
    try:
        if _old_level is not None:
            cv2.setLogLevel(_old_level)
    except Exception:
        pass
    return out


def pick_capture_device(devices, prefer_backend=None, prefer_index=None):
    """从 probe_capture_devices() 的结果里挑一个最像"采集卡"的。

    排序依据（没有设备名可用，只能靠能力）：
      1) 明确指定过（配置里记着上次用的 backend+index）且还在 -> 直接用；
      2) 能开成 1280x720 及以上、且是 16:9 的优先（采集卡基本都吃 1080p60；
         笔记本内置摄像头多是 4:3/720p）；
      3) 同分时优先 DSHOW（打开快），再比分辨率高的。
    """
    if not devices:
        return None
    if prefer_backend or prefer_index is not None:
        pb = _cv_backend_id(prefer_backend) if prefer_backend else None
        for d in devices:
            if pb is not None and int(d["backend"]) != int(pb):
                continue
            if prefer_index is not None and int(d["index"]) != int(prefer_index):
                continue
            return d

    def score(d):
        w, h = int(d.get("width") or 0), int(d.get("height") or 0)
        s = 0.0
        # ★ 2026-11-04：读不到帧的设备（no_frame）显著降权 —— 它们只是"存在"，
        #   不能让自动挑选把用户带到一台没画面的设备上。
        if d.get("no_frame"):
            s -= 20.0
        if w >= 1280 and h >= 720:
            s += 10.0
        if w >= 1920 and h >= 1080:
            s += 6.0
        # 16:9 加分（4:3 多半是内置摄像头）
        try:
            if h and abs((float(w) / float(h)) - 1.7778) < 0.08:
                s += 4.0
        except Exception:
            pass
        s += min(3.0, (w * h) / 1e6 * 1.0)
        if str(d.get("backend_name")) == "DSHOW":
            s += 1.0
        return s

    return sorted(devices, key=score, reverse=True)[0]


def list_capture_devices(max_index=6, backend=None):
    """枚举可用的摄像头/采集卡设备，返回 [(index, w, h, fps)]。"""
    if backend is None:
        backend = getattr(cv2, "CAP_DSHOW", 0)
    # 探测不存在的序号时 OpenCV 会刷一堆 WARN，压掉
    _old_level = None
    try:
        _old_level = cv2.getLogLevel()
        cv2.setLogLevel(0)
    except Exception:
        pass
    found = []
    try:
        with silence_c_stderr():
            for i in range(max_index):
                cap = None
                try:
                    cap = cv2.VideoCapture(i, backend)
                    if cap.isOpened():
                        ok, _ = cap.read()
                        if ok:
                            found.append((i,
                                          int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                          float(cap.get(cv2.CAP_PROP_FPS))))
                except Exception:
                    pass
                finally:
                    try:
                        if cap:
                            cap.release()
                    except Exception:
                        pass
    finally:
        try:
            if _old_level is not None:
                cv2.setLogLevel(_old_level)
        except Exception:
            pass
    return found


# ---------------------------------------------------------------------------
# 被控端推流（没采集卡时用）
# ---------------------------------------------------------------------------
class NetStreamSource(FrameSource):
    """连被控端 agent 的抓屏端口，收「4 字节长度 + JPEG」的帧流。

    延迟和画质都不如采集卡（多一次编码 + 网络传输），但零硬件。
    断线会自动重连。
    """

    kind = "net_stream"

    def __init__(self, host, port, target_w=TARGET_W, target_h=TARGET_H, normalize=True,
                 timeout=2.0, token=""):
        super().__init__(target_w, target_h, normalize)
        self.host = str(host)
        self.port = int(port)
        # timeout 保留为常规帧读取超时；它可能被主程序设为 0.25 秒。
        # TCP 握手和“每条新连接的第一帧”必须有独立的宽限期：被控端完成鉴权后，
        # 还要启动/唤醒抓屏与 JPEG 编码线程，第一张图未必能在 0.25 秒内发出。
        self.timeout = max(0.1, float(timeout or 2.0))
        self._handshake_timeout = max(2.0, self.timeout)
        self._first_frame_timeout = max(3.0, self.timeout)
        self.token = (str(token or "").strip() or
                      os.environ.get("HALCYON_LAN_TOKEN", "").strip())
        if not self.token:
            raise ValueError("请设置配对码或 HALCYON_LAN_TOKEN")
        self._sock = None
        self._awaiting_first_frame = True
        self._lock = threading.Lock()
        self.name = "推流 %s:%d" % (self.host, self.port)
        self._stat_frames = 0
        self._stat_last = time.monotonic()
        self._stat_fps = 0.0
        # ★ 连续失败退避：grab() 是在**主线程的 tick 里**被调到的（小地图/血蓝），
        #   而失败一次要等 timeout×2（重试一轮）。被控端一旦挂掉，
        #   每个 tick 都各卡好几秒，界面就变「(未响应)」。
        #   连续失败到一定次数后先歇一会儿，让 UI 不至于被反复拖死。
        self._fail_streak = 0
        self._fail_until = 0.0
        self._fail_backoff = 2.0
        # single-instance of retry policy: honour the ban the agent tells us about,
        # and stop reconnecting at all after an auth failure (otherwise we keep the
        # ban alive forever by hammering the video port).
        self._banned_until = 0.0
        self._auth_bad = False
        self._last_ok_t = 0.0        # 最近一次成功取到帧的时刻（判断"是否就绪"用）
        self.dropped = 0             # 累计丢掉的"过期积压帧"数（用于诊断延迟）
        self._last_shape = None      # 最近一帧的 (h, w)，给 raw_size() 用

    @staticmethod
    def _read_line(s, maxlen=128):
        """逐字节读完一行握手响应，不能把紧随其后的 JPEG 帧一起读走。

        不再把 socket 超时当作“读完一行”：旧逻辑会把半截 HELLO/OK 当成完整响应，
        并留下未关闭的临时 socket；高延迟或刚启动时会形成快速失败/重连循环。
        """
        buf = bytearray()
        while len(buf) < maxlen:
            try:
                ch = s.recv(1)
            except socket.timeout as e:
                raise TimeoutError("等待画面端握手响应超时") from e
            if not ch:
                if buf:
                    raise IOError("画面端握手响应不完整")
                return ""
            if ch == b"\n":
                return bytes(buf).decode("ascii", "replace").strip()
            buf.extend(ch)
        raise IOError("画面端握手响应过长")

    def _connect(self):
        # 这是独立读取线程在调用，但连接/鉴权也不应该被 0.25 秒的帧超时限制。
        # 用足够的时间完成 TCP + challenge/response；成功后再恢复常规读取超时。
        s = None
        try:
            s = socket.create_connection(
                (self.host, self.port), timeout=self._handshake_timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(self._handshake_timeout)
            first = self._read_line(s)
            if first == "OK":
                s.settimeout(self.timeout)
                return s                       # 被控端没设配对码（一般不会）
            if first.startswith("BANNED"):
                self._banned_until = time.monotonic() + 300.0   # agent bans for ~300s; do not hammer it
                # 被控端因连续鉴权失败临时封了本机。必须说清楚，
                # 否则用户看到"握手失败"只会去改配对码 —— 码其实是对的。
                left = 0
                try:
                    left = int(float(first.split()[1]))
                except Exception:
                    pass
                raise IOError("被控端暂时封禁了本机（连续配对码错误触发），还要等约 %d 秒"
                              % left if left else "被控端暂时封禁了本机")
            if not first.startswith("HELLO "):
                raise IOError("握手失败: %r" % first)
            if not self.token:
                raise IOError("被控端要求鉴权，但脚本机没填配对码")
            nonce = bytes.fromhex(first.split()[1])
            sig = hmac.new(self.token.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
            s.sendall(("AUTH %s\n" % sig).encode())
            resp = self._read_line(s)
            if resp != "OK":
                if resp == "AUTHFAIL":
                    self._auth_bad = True                       # wrong pairing code: stop reconnecting
                    self._fail_until = time.monotonic() + 30.0
                    raise IOError("画面端口鉴权失败：配对码不对")
                raise IOError("画面端口鉴权失败（配对码对不对？）")
            s.settimeout(self.timeout)
            return s
        except Exception:
            # 原实现只在 self._sock 已赋值后才关 socket；握手阶段失败时 s 是局部变量，
            # 会泄漏连接并让被控端等待 AUTH 到超时，快速重试时可能触发鉴权失败限流。
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
            raise

    def _recv_exact(self, s, n):
        buf = b""
        while len(buf) < n:
            d = s.recv(n - len(buf))
            if not d:
                return None
            buf += d
        return buf

    def _read_one(self, timeout):
        """从已连接的 socket 读一帧并解码。失败抛异常。"""
        try:
            self._sock.settimeout(timeout)
        except Exception:
            pass
        hdr = self._recv_exact(self._sock, 4)
        if hdr is None:
            raise IOError("对端关闭")
        n = struct.unpack(">I", hdr)[0]
        if n <= 0 or n > 8 * 1024 * 1024:
            raise IOError("帧长度异常 %d" % n)
        data = self._recv_exact(self._sock, n)
        if data is None:
            raise IOError("帧数据不完整")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError("JPEG 解码失败")
        # 记住真实帧尺寸（raw_size() 用它；主程序缩放/校验都要）
        try:
            self._last_shape = img.shape[:2]
        except Exception:
            pass
        return img

    def _drain_to_latest(self, newest, max_drop=15):
        """把已经积压在 TCP 缓冲里的旧帧丢掉，只保留最新的一帧。

        ★ 为什么必须有这一步（"预览比实际慢两三秒"的根因）：
          被控端是**按固定帧率一直推**的；而消费者按自己的速度取 ——
          视觉那边每帧要跑一次 YOLO 推理，比推流慢得多。
          消费 < 生产，旧帧就在 TCP 缓冲里越堆越多，于是每次 grab() 拿到的
          都是"好几秒前的那一帧"：角色都走到别处了，预览还显示原地。
          这不是网络慢，是**积压**。
          这里在成功读到一帧后，只要缓冲里还有数据就继续读并丢弃，
          最后返回最新的一帧 —— 直接把它拉回实时。
        """
        if self._sock is None:
            return newest
        for _ in range(max_drop):
            try:
                r, _, _ = select.select([self._sock], [], [], 0)
            except Exception:
                return newest
            if not r:
                return newest            # 已经读干净了
            try:
                newest = self._read_one(0.2)
                self.dropped += 1
            except Exception:
                # 丢帧过程中出错说明流错位了，直接断开让下次重连，别返回脏数据
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
                return newest
        return newest

    def grab(self):
        # ★ 2026-10-31（代码审查 R3）：这个 lock 里会做**阻塞**的 socket.recv()（最多 timeout 秒）。
        #   现在只有 LatestFrameHub 的读线程会调它，所以不会卡到别的线程；
        #   但**以后不要让第二个线程直接调 grab()** —— 一次慢 recv 会把整把锁占住。
        #   真要多人用，请把 recv 移到锁外，或让调用方各自持有独立的解复用逻辑。
        with self._lock:
            # 连续失败后的退避期：直接返回 None，不再去等超时，
            # 免得主线程每个 tick 都被拖住。
            _now = time.monotonic()
            if _now < self._fail_until or _now < self._banned_until:
                return None
            if self._auth_bad:
                return None
            for attempt in (0, 1):
                if self._sock is None:
                    try:
                        self._sock = self._connect()
                        # 每条 TCP 连接都要给服务端启动抓屏/编码并发送首帧留出时间。
                        # 后续帧仍使用短超时，断流时可以快速发现并重连。
                        self._awaiting_first_frame = True
                    except Exception as e:
                        self._last_error = "连接失败 %r" % e
                        self._note_fail()
                        return None
                try:
                    _read_timeout = (self._first_frame_timeout if self._awaiting_first_frame
                                     else self.timeout)
                    img = self._read_one(_read_timeout)
                    self._awaiting_first_frame = False
                    # ★ 关键：把积压的旧帧丢掉，只交最新的一帧（否则预览会越来越滞后）
                    img = self._drain_to_latest(img)
                    self._fail_streak = 0
                    self._last_error = ""
                    self._last_ok_t = time.monotonic()
                    self._stat_frames += 1
                    now = time.monotonic()
                    if now - self._stat_last >= 1.0:
                        self._stat_fps = self._stat_frames / (now - self._stat_last)
                        self._stat_frames = 0
                        self._stat_last = now
                    return self._fit(img)
                except Exception as e:
                    self._last_error = repr(e)
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None
                    if attempt == 1:
                        self._note_fail()
                        return None
            return None

    def _note_fail(self):
        """记一次失败；连续失败到 3 次就进入退避期。"""
        self._fail_streak += 1
        if self._fail_streak >= 3:
            self._fail_until = time.monotonic() + self._fail_backoff

    def raw_size(self):
        """被控端推来的原始分辨率。

        ★ 2026-10-01 修：以前这里返回 None（基类默认），于是主程序拿不到真实尺寸，
          只能退回参考尺寸估算 —— 双机缩放的日志/校验都不准。
          现在记住最近一次解码出来的帧尺寸（推流端换分辨率也能跟上）。
        """
        s = getattr(self, "_last_shape", None)
        if s:
            return (int(s[1]), int(s[0]))       # (w, h)
        return None

    def fps(self):
        return self._stat_fps

    def close(self):
        with self._lock:
            try:
                if self._sock:
                    self._sock.close()
            except Exception:
                pass
            self._sock = None


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------
def make_source(cfg):
    """按配置造一个 FrameSource。

    cfg 例：
      {"kind": "window",  "hwnd": 12345}
      {"kind": "capture_card", "index": 0, "fourcc": "YUY2", "width": 1920, "height": 1080}
      {"kind": "net_stream", "host": "192.168.1.50", "port": 47654}
    公共项：target_w / target_h / normalize
    """
    cfg = dict(cfg or {})
    kind = str(cfg.get("kind", "window")).lower()
    tw = int(cfg.get("target_w", TARGET_W))
    th = int(cfg.get("target_h", TARGET_H))
    nz = bool(cfg.get("normalize", True))
    if kind in ("capture", "capture_card", "card", "uvc"):
        base = CaptureCardSource(index=cfg.get("index", 0), target_w=tw, target_h=th,
                                 normalize=nz, fourcc=cfg.get("fourcc"),
                                 backend=cfg.get("backend"),
                                 width=int(cfg.get("width", 1920)),
                                 height=int(cfg.get("height", 1080)),
                                 fps=int(cfg.get("fps", 60)),
                                 crop_to_window=bool(cfg.get("crop_to_window", True)),
                                 window_titles=cfg.get("window_titles") or GAME_WINDOW_TITLES,
                                 rect_provider=cfg.get("rect_provider"),
                                 crop_frac=cfg.get("crop_frac"),
                                 fast_resize=bool(cfg.get("fast_resize", True)),
                                 visual_crop=bool(cfg.get("visual_crop", False)))
        return LatestFrameHub(base, reader_fps=0.0)
    if kind in ("net", "net_stream", "stream"):
        base = NetStreamSource(cfg.get("host", "127.0.0.1"), int(cfg.get("port", 47654)),
                               target_w=tw, target_h=th, normalize=nz,
                               timeout=float(cfg.get("timeout", 2.0) or 2.0),
                               token=cfg.get("token", ""))
        return LatestFrameHub(base, reader_fps=float(cfg.get("reader_fps", 30) or 30))
    if kind in ("vnc", "vnc_stream", "远程桌面"):
        # ★ 2026-10-19（用户要求：改成用 VNC 传画面）：
        #   脚本机直接连游戏机上的 VNC 服务端拿帧缓冲 —— 不需要被控端程序、
        #   不需要开 VNC Viewer 窗口，画面是服务端的原始帧（无缩放、无工具栏遮挡）。
        try:
            try:
                from .vnc_source import VncSource
            except Exception:
                from vnc_source import VncSource
        except Exception as e:
            raise RuntimeError("VNC 画面模块加载失败：%r" % (e,))
        base = VncSource(cfg.get("host", "127.0.0.1"),
                         int(cfg.get("port", 5900) or 5900),
                         str(cfg.get("password", "") or ""),
                         target_w=tw, target_h=th, normalize=nz,
                         timeout=float(cfg.get("timeout", 4.0) or 4.0),
                         shared=bool(cfg.get("shared", True)),
                         # 整屏里只留游戏那块（框选比例，和采集卡同一套）
                         crop_frac=cfg.get("crop_frac"))
        return LatestFrameHub(base, reader_fps=float(cfg.get("reader_fps", 30) or 30))
    if kind in ("video", "video_file", "file"):
        return VideoFileSource(cfg.get("path", ""), target_w=tw, target_h=th,
                               normalize=nz, loop=bool(cfg.get("loop", True)),
                               realtime=bool(cfg.get("realtime", False)))
    return WindowSource(int(cfg.get("hwnd", 0)), target_w=tw, target_h=th, normalize=nz)
