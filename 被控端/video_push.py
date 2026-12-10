# -*- coding: utf-8 -*-
"""画面推流模块（从 agent.py 抽出来，给「盒子中继」复用）。

要点：
  · 只依赖 mss / cv2 / numpy（**不含任何输入/驱动代码**）；
  · 支持只抓游戏窗口客户区（--window），找不到窗口才退回整屏；
  · 支持多订阅者（每路连接一个线程，共享最新帧）；
  · 端口/IP 由调用方传进来。

★ 2026-10-19（用户要求）：双机时游戏机上只跑「盒子中继.exe」一个程序 ——
  键鼠转发 + 画面推流都在里面，所以把推流这段单独成模块，
  agent.py 和 box_relay.py 都能用，且都不会把 Interception 拖进来。
"""
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np

try:
    import mss
except Exception:            # 没装 mss 时整屏抓不了，但窗口 PrintWindow 仍可用
    mss = None

# ★ 2026-10-19（真 bug，已修）：游戏窗口标题候选必须定义在所有使用点**之前** ——
#   title_matches_game() 把它当默认参数（titles=GAME_WINDOW_TITLES），
#   Python 在 import 时就要取这个默认值，写在后面直接就
#   NameError: name 'GAME_WINDOW_TITLES' is not defined，整个模块根本导不进来。
#   表现就是中继「推流线程起不来、而且连一行日志都没有」（外层 except 里那句
#   带 ⚠️ 的日志在 GBK 控制台又编码失败被吞掉了）—— 见 box_relay.log() 的修复。
GAME_WINDOW_TITLES = ("冒险岛怀旧服", "新風之谷：經典版", "MapleStory Classic World")

# ★ 2026-10-19：这段是从 agent.py 抽出来的，它原来用的是模块级 log()。
#   抽出来之后由调用方注入（中继注入自己的 log），不注入就静默。
_LOG = lambda _m: None


def set_log(fn):
    global _LOG
    _LOG = fn or (lambda _m: None)


def log(msg):
    try:
        _LOG(msg)
    except Exception:
        pass


def auth_handshake(conn, token, timeout=5.0):
    """服务端侧挑战-应答鉴权（和 agent.py 同一个协议）。

    ★ 2026-10-19：这段原来只在 agent.py 里，抽出来给中继用 —— 以前中继调用
      不存在的 auth_handshake，一连接就 NameError，客户端永远收不到帧。
    """
    import hashlib as _h, hmac as _hm, os as _os
    if not token:
        return True
    try:
        nonce = _os.urandom(16)
        conn.sendall(b"HELLO " + nonce.hex().encode() + b"\n")
        old = None
        try:
            old = conn.gettimeout()
        except Exception:
            old = None
        conn.settimeout(timeout)
        buf = b""
        while b"\n" not in buf:
            d = conn.recv(256)
            if not d:
                return False
            buf += d
            if len(buf) > 512:
                return False
        line = buf.split(b"\n")[0].decode("ascii", "replace").strip()
        parts = line.split()
        if len(parts) != 2 or parts[0].upper() != "AUTH":
            return False
        want = _hm.new(token.encode("utf-8"), nonce, _h.sha256).hexdigest()
        if not _hm.compare_digest(want, parts[1].lower()):
            try:
                conn.sendall(b"AUTHFAIL\n")
            except Exception:
                pass
            return False
        return True
    except Exception:
        return False
    finally:
        try:
            if old is not None:
                conn.settimeout(old)
        except Exception:
            pass


def auth_blocked(_ip):
    """中继已删掉封禁机制（用户要求），这里保留同名函数只为兼容。"""
    return False

class _Capturer:
    """抓屏后端自动选择：dxcam（最快）-> mss（次快）-> PrintWindow（兜底，被遮挡也能抓）。

    ★ 2026-10-01 本机实测（1920x1080，远程/虚拟显示环境）：
        mss 全屏            27.4 ms -> 36.5 fps
        mss 区域 1280x720   14.2 ms -> 70.6 fps   ← 只抓游戏客户区，直接快一倍
        PrintWindow         43.5 ms -> 23.0 fps   ← 老默认路径，最慢（而且强迫窗口重绘）
        dxcam              本机 DXGI_ERROR_UNSUPPORTED（虚拟显示不支持桌面复制），
                           但业界数据是 238fps vs mss 76fps —— 普通游戏机上是首选快路径。
    所以：默认**只抓游戏窗口客户区**（不是整屏），并优先用 dxcam。
    """

    def __init__(self, window="", monitor=1, log=None):
        self.window = window or ""
        self.monitor = int(monitor or 1)
        self._log = log or (lambda m: None)
        self.mode = "none"
        self._mss = None
        self._dx = None
        self._hwnd = None
        self._hwnd_t = 0.0
        self.last_region = None
        self._init_backend()

    # ---------- 后端初始化 ----------
    def _init_backend(self):
        # ① dxcam（Desktop Duplication）：最快，但部分显示环境不支持
        try:
            import dxcam
            self._dx = dxcam.create(output_color="BGR")
            if self._dx is not None:
                self.mode = "dxcam"
                self._log("抓屏后端: dxcam（桌面复制，最快）")
                return
        except Exception as e:
            self._log("dxcam 不可用（%s），退回 mss" % str(e)[:60])
            self._dx = None
        # ② mss（BitBlt/GDI）：通用，只抓客户区时够快
        try:
            import mss
            try:
                self._mss = mss.MSS()
            except Exception:
                self._mss = mss.mss()
            self.mode = "mss"
            self._log("抓屏后端: mss（BitBlt）")
            return
        except Exception as e:
            self._log("mss 不可用（%s）" % str(e)[:60])
            self._mss = None
        self.mode = "printwindow"
        self._log("抓屏后端: PrintWindow（兜底；较慢，建议装 mss/dxcam）")

    # ---------- 目标区域 ----------
    def hwnd(self):
        if not self.window:
            return None
        now = time.monotonic()
        ok = False
        try:
            ok = bool(ctypes.windll.user32.IsWindow(ctypes.c_void_p(self._hwnd))) if self._hwnd else False
        except Exception:
            ok = False
        # ★★★ 2026-10-09（用户要求：支持手动选择窗口，且要隐蔽）：
        #   手动绑定的窗口是**粘性**的 —— 一旦用绑窗热键选定，这里就优先用它，
        #   并且**不再每秒自动搜索**（否则 1 秒后就被自动结果覆盖，等于白绑）。
        #   只有手动窗口被关掉/失效时才自动清掉，退回自动搜索。
        _m = _MANUAL_HWND[0]
        if _m:
            try:
                _alive = bool(ctypes.windll.user32.IsWindow(ctypes.c_void_p(_m)))
            except Exception:
                _alive = False
            if _alive:
                return _m
            log("⚠️ 手动绑定的窗口已失效，退回自动搜索")
            _MANUAL_HWND[0] = None
        if (not ok) or now >= self._hwnd_t:
            # ★ 2026-10-19：每秒重找一次，但**只在句柄变了才记日志** ——
            #   以前 verbose=True 每秒刷一行"按标题命中游戏窗口"，中继跑一整晚就是几千行垃圾。
            _new = find_window_ordered(self.window, verbose=False)   # ①冒险岛怀旧服 ②新風之谷：經典版 ③MapleStory Classic World
            if int(_new or 0) != int(self._hwnd or 0):
                if _new:
                    log("抓屏窗口已锁定 hwnd=%d（标题 %r）" % (int(_new), self.window))
                else:
                    log("⚠️ 找不到游戏窗口 %r，抓屏暂时没有目标" % (self.window,))
            self._hwnd = _new
            self._hwnd_t = now + 1.0
        return self._hwnd

    def region(self):
        """(left, top, width, height)：优先游戏客户区；没窗口就整屏。"""
        if self.window:
            hwnd = self.hwnd()
            r = client_rect(hwnd) if hwnd else None
            if r is not None:
                self.last_region = r
                return r
        try:
            mons = self._mss.monitors if self._mss is not None else None
            if mons:
                m = mons[self.monitor] if len(mons) > self.monitor else mons[0]
                reg = (m["left"], m["top"], m["width"], m["height"])
                self.last_region = reg
                return reg
        except Exception:
            pass
        return None

    # ---------- 抓一帧 ----------
    def grab(self):
        reg = self.region()
        if reg is None:
            return None
        l, t, w, h = reg
        if w <= 8 or h <= 8:
            return None
        # ① dxcam：区域抓取，返回 None 表示"这一瞬间没有新帧"
        if self.mode == "dxcam" and self._dx is not None:
            try:
                f = self._dx.grab(region=(l, t, l + w, t + h))
                if f is not None:
                    return f
                return None
            except Exception:
                pass
        # ② mss：只抓这块区域（实测比整屏快一倍）
        if self.mode == "mss" and self._mss is not None:
            try:
                raw = self._mss.grab({"left": l, "top": t, "width": w, "height": h})
                try:
                    import numpy as _np
                except Exception:
                    return None
                return _np.asarray(raw)[:, :, :3]
            except Exception:
                pass
        # ③ PrintWindow 兜底（被遮挡也能抓到，但慢）
        if self.window:
            hwnd = self.hwnd()
            if hwnd:
                try:
                    return grab_window(hwnd)
                except Exception:
                    return None
        return None

    def close(self):
        try:
            if self._dx is not None:
                self._dx.release()
        except Exception:
            pass
        try:
            if self._mss is not None:
                self._mss.close()
        except Exception:
            pass
        self._dx = None
        self._mss = None


class ScreenPusher(threading.Thread):
    """抓画面 -> JPEG -> 长度前缀二进制推给脚本机的抓屏端口。

    双机稳定性原则：
      1. 抓屏/编码线程和网络发送线程彻底解耦；
      2. 始终只保留“最新一帧”，网络慢时直接丢旧帧；
      3. 发送端卡住超过 TCP 超时就主动断开，让脚本机自动重连；
      4. 窗口句柄缓存，不再每一帧枚举窗口；
      5. 保持原来的 4-byte 长度 + JPEG 协议，不需要改客户端。

    `window` 给了标题子串就只抓那个窗口的客户区；没给就抓整个显示器。
    有采集卡时无需启用这个推流端。
    """

    def __init__(self, port, interval=0.0, quality=92, scale=1.0, monitor=1,
                 window="", token="", target_fps=30, min_fps=0):
        super().__init__(daemon=True)
        self.port = port
        # ★ 2026-10-01 改：支持"目标帧率"（默认 60fps）与"保底帧率"（默认 30fps）。
        #   以前 interval 默认 0.05 = **20fps 硬上限** —— 不管脚本机多快、网络多好，
        #   画面最多 20 帧/秒，用户看到的就是"推流很卡/不跟手"。
        #   现在：target_fps>0 时用 1/fps 作为节拍；显式给了 interval（不是默认 0.05）时
        #   以 interval 为准（保持老命令行参数兼容）。min_fps 低于时会自动降质量/降分辨率。
        self.target_fps = float(target_fps or 0)
        self.min_fps = float(min_fps or 0)
        _iv = float(interval or 0)
        if _iv > 0 and abs(_iv - 0.05) > 1e-9:
            self.interval = max(0.001, _iv)          # 用户显式指定了间隔 -> 听他的
        elif self.target_fps > 0:
            self.interval = max(0.001, 1.0 / self.target_fps)   # 目标帧率优先
        else:
            self.interval = max(0.001, _iv or 0.05)
        self.quality = int(max(30, min(95, int(quality or 70))))
        self.scale = float(scale or 1.0)
        self.monitor = monitor
        self.window = window or ""
        self.token = token or ""
        self._stop = threading.Event()
        self._srv = None
        self._mss = None
        self._window_hwnd = None
        self._window_refresh_t = 0.0

        # 生产者与发送者之间只留一个“最新帧槽位”。
        self._latest_lock = threading.Condition()
        self._latest_packet = None       # (seq, capture_ts, payload_bytes)
        self._latest_seq = 0
        # 实测帧率统计（日志里会打印，用户能直接看到有没有到 60）
        self.stat_fps = 0.0
        self.stat_kbps = 0.0
        self._fps_count = 0
        self._fps_bytes = 0
        self._fps_mark = time.monotonic()
        # ★★ 2026-10-01 关键修复：把 Windows 定时器精度提到 1ms。
        #   默认精度是 15.6ms —— Event.wait(1/60=16.7ms) 或 wait(5ms) 实际都会睡满
        #   15.6ms 的倍数。实测：单帧工作 11ms + 睡眠 15.6ms = 26.6ms -> **37fps**，
        #   和修复前实测的 36.2fps 完全吻合。提精度后节拍才能真的按 16.7ms 走。
        #   （timeBeginPeriod 是 winmm 的标准用法，进程退出时恢复。）
        self.capturer = None
        # ★★ 2026-11-03 流水线改造（本机实测 27fps -> 47.8fps）：
        #   以前「抓屏 20.8ms + 编码 11.8ms」串行在一个循环里 = 32.6ms/帧（27fps）。
        #   现在拆成两级：抓屏线程只往这里放「最新一帧」，各订阅者线程各自取走编码。
        #   吞吐由慢的那一级决定（max(20.8, 11.8) ≈ 20.8ms -> 48fps）。
        #   抓屏线程在 ScreenPusher 级**共享**：预览窗 + 主程序同时连也只抓一份；
        #   没有订阅者就停掉，不白烧 CPU。
        self._cap_seq = 0
        self._cap_ts = 0.0
        self._cap_frame = None
        # 抓屏**帧率**（按秒计数，不是间隔平均）。编码线程用它决定丢帧比例：
        # ★ 用间隔滑动平均会严重偏高——偶尔一次 80ms 卡顿会被 0.8/0.2 的权重
        #   迅速冲淡，估出来的帧率偏高，丢帧比例就偏小（实测 30 档掉到 24）。
        #   按"1 秒内数了多少帧"才是真实速率。
        self._cap_fps = 0.0
        self._cap_cnt = 0
        self._cap_win_t = 0.0
        self._cap_last_t = 0.0
        self._cap_cond = threading.Condition()
        self._cap_stop = threading.Event()
        self._cap_thread = None
        self._enc_thread = None
        self._cap_users = 0
        self._cap_lock = threading.Lock()
        # 降档后的实际缩放（抓屏线程要用；JPEG 质量仍由每个订阅者自己算）
        self._live_scale = self.scale
        self._timer_period = False
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            self._timer_period = True
        except Exception:
            self._timer_period = False

    def region(self):
        """这一帧要抓哪块。窗口不存在/最小化时返回 None。"""
        if self.window:
            now = time.monotonic()
            _alive = False
            try:
                _alive = bool(
                    ctypes.windll.user32.IsWindow(ctypes.c_void_p(self._window_hwnd))
                ) if self._window_hwnd else False
            except Exception:
                _alive = False
            if (not _alive) or now >= self._window_refresh_t:
                _new = find_window_ordered(self.window, verbose=False)   # ★ 同上：三个标题按顺序找
                if int(_new or 0) != int(self._window_hwnd or 0):
                    if _new:
                        log("抓屏窗口已锁定 hwnd=%d（标题 %r）" % (int(_new), self.window))
                    else:
                        log("⚠️ 找不到游戏窗口 %r，抓屏暂时没有目标" % (self.window,))
                self._window_hwnd = _new
                self._window_refresh_t = now + 1.0
            hwnd = self._window_hwnd
            r = client_rect(hwnd) if hwnd else None
            if r is None:
                self._window_hwnd = None
                return None
            return {"left": r[0], "top": r[1], "width": r[2], "height": r[3]}
        try:
            return (self._mss.monitors[self.monitor]
                    if len(self._mss.monitors) > self.monitor else self._mss.monitors[0])
        except Exception:
            try:
                return self._mss.monitors[0]
            except Exception:
                return None

    def stop(self):
        self._stop.set()
        with self._latest_lock:
            self._latest_lock.notify_all()
        # ★ 2026-11-03：共享抓屏线程也要停，否则进程退出前它还在 grab
        self._cap_stop.set()
        with self._cap_cond:
            self._cap_cond.notify_all()
        try:
            if self._srv:
                self._srv.close()
        except Exception:
            pass
        # 恢复系统定时器精度（timeBeginPeriod 的配平调用）
        if getattr(self, "_timer_period", False):
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._timer_period = False

    def _publish_packet(self, data):
        """发布最新 JPEG；旧包永远覆盖，不形成发送队列。"""
        now = time.monotonic()
        with self._latest_lock:
            self._latest_seq += 1
            self._latest_packet = (self._latest_seq, now, data)
            self._latest_lock.notify_all()

    def _capture_acquire(self, cv2, np):
        """订阅者 +1；第一个订阅者到来时启动共享的「抓屏 + 编码」两级流水线。

        ★ 2026-11-03：编码也做成全局共享（不按订阅者重复做）。以前每个订阅者
          各自跑一份 _produce，两个订阅者（预览窗 + 主程序）就会把同一帧编码两遍，
          CPU 翻倍、还会因为共享槽位互相覆盖而出现重复帧。现在整条流水线只有
          一份：抓屏 1 线程 + 编码 1 线程，所有订阅者从同一个最新帧槽位取。
        """
        with self._cap_lock:
            self._cap_users += 1
            if self._cap_thread is None or not self._cap_thread.is_alive():
                self._cap_stop.clear()
                self._cap_thread = threading.Thread(
                    target=self._capture_loop, args=(cv2, np),
                    name="ScreenCapture", daemon=True,
                )
                self._cap_thread.start()
            if self._enc_thread is None or not self._enc_thread.is_alive():
                self._enc_thread = threading.Thread(
                    target=self._produce, args=(cv2, np),
                    name="ScreenEncoder", daemon=True,
                )
                self._enc_thread.start()

    def _capture_release(self):
        """订阅者 -1；最后一个走了就停掉抓屏和编码线程（没人看就别抓）。"""
        with self._cap_lock:
            self._cap_users = max(0, self._cap_users - 1)
            if self._cap_users > 0:
                return
            self._cap_stop.set()
            with self._cap_cond:
                self._cap_cond.notify_all()
            t, self._cap_thread = self._cap_thread, None
            e, self._enc_thread = self._enc_thread, None
        for th in (e, t):
            if th is not None:
                try:
                    th.join(timeout=2.0)
                except Exception:
                    pass

    def _capture_loop(self, cv2, np):
        """只抓屏：把最新一帧放进共享槽位，编码交给各订阅者线程。

        ★ 2026-11-03：这是从 _produce 拆出来的第一级。它按抓屏后端的最快速度一直跑
          （mss BitBlt 1366x768 实测 20.8ms/帧），谁要就取最新，不等人。
        """
        cap = _Capturer(window=self.window, monitor=self.monitor, log=log)
        self.capturer = cap
        wait_log = time.monotonic()   # 初始化成当前时间，避免启动瞬间误报一次"等待画面"
        while not self._stop.is_set() and not self._cap_stop.is_set():
            frame = None
            try:
                frame = cap.grab()
                if frame is not None:
                    _sc = self._live_scale
                    if _sc != 1.0:
                        frame = cv2.resize(frame, None, fx=_sc, fy=_sc,
                                           interpolation=cv2.INTER_AREA)
            except Exception as e:
                if time.monotonic() - wait_log > 5.0:
                    wait_log = time.monotonic()
                    log("⚠️ 抓屏异常：%s" % str(e)[:160])
                frame = None
            if frame is None:
                # 没抓到（窗口还没出现/最小化/这一瞬没有新帧）
                if time.monotonic() - wait_log > 5.0:
                    wait_log = time.monotonic()
                    log("⚠️ 暂时抓不到画面（窗口「%s」未出现/最小化，或后端无新帧），稍后重试"
                        % (self.window or "整屏"))
                self._cap_stop.wait(0.05)
                continue
            with self._cap_cond:
                _now = time.monotonic()
                self._cap_seq += 1
                self._cap_ts = _now
                self._cap_frame = frame
                self._cap_cond.notify_all()
            # 冷启动：第一帧间隔就立刻给个粗略估计，否则头 2 秒 _cap_fps=0
            # 等于闸门没开，会先按满速推一段（实测 --fps 30 头几秒跑到 34）。
            if self._cap_fps <= 0 and self._cap_last_t > 0:
                _iv0 = _now - self._cap_last_t
                if 0 < _iv0 < 1.0:
                    self._cap_fps = 1.0 / _iv0
            self._cap_last_t = _now
            # 每 2 秒统计一次真实抓屏帧率（给编码线程算丢帧比例）。
            # 窗口取 2 秒并再做一次平滑：1 秒窗口抖动太大（22~40fps），
            # 低目标档会忽高忽低（实测目标 10 跑到 15）。
            self._cap_cnt += 1
            if self._cap_win_t <= 0:
                self._cap_win_t = _now
            elif _now - self._cap_win_t >= 2.0:
                _fps = self._cap_cnt / (_now - self._cap_win_t)
                self._cap_fps = (_fps if self._cap_fps <= 0
                                 else self._cap_fps * 0.6 + _fps * 0.4)
                self._cap_cnt = 0
                self._cap_win_t = _now

    def _get_latest_packet(self, after_seq=0, wait=0.25):
        with self._latest_lock:
            if self._latest_packet is not None and self._latest_packet[0] > after_seq:
                return self._latest_packet
            self._latest_lock.wait(timeout=max(0.01, float(wait)))
            return self._latest_packet

    def run(self):
        # ★ 2026-10-01：抓屏后端由 _Capturer 自己挑（dxcam > mss > PrintWindow），
        #   这里只要求 opencv/numpy —— 以前这里强行 import mss，没装 mss 就整条推流不启动。
        try:
            import cv2
            import numpy as np
        except Exception as e:
            log("抓屏需要 opencv/numpy：%r —— 已关闭画面推送" % e)
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", self.port))
        # ★★★ 2026-10-10（用户实测：脚本机「预览窗有画面、主程序却视频帧未就绪」）：
        #   以前是 listen(1) + 单线程 _serve()，**一次只能服务一个订阅者**：
        #   预览窗先连上拿着，主程序再连就只能排队，永远收不到帧 -> 反复重连 -> 撞鉴权 ->
        #   被本机防爆破临时封禁（日志里的「拒绝已临时封禁的地址」就是这么来的）。
        #   现在：backlog 放大 + **每个订阅者一个线程**，共享最新帧缓存（本来就是线程安全的），
        #   预览窗和主程序可以同时收图。
        srv.listen(8)
        srv.settimeout(0.5)
        self._srv = srv
        log("画面推送端口已监听 %d（JPEG q%d，间隔 %.0fms，最新帧模式，支持多订阅者）"
            % (self.port, self.quality, self.interval * 1000))
        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except Exception:
                break
            log("画面订阅者接入 %s:%d" % addr[:2])
            set_keepalive(conn)
            # 每个订阅者独立线程：接受循环立刻回去等下一个人，互不阻塞
            def _one(c=conn, a=addr):
                try:
                    self._serve(c, cv2, np)
                except Exception as e:
                    log("画面推送结束(%s:%d): %r" % (a[0], a[1], e))
                finally:
                    try:
                        c.close()
                    except Exception:
                        pass
                    log("画面订阅者断开 %s:%d" % (a[0], a[1]))
            threading.Thread(target=_one, daemon=True).start()

    def _produce(self, cv2, np):
        """编码线程（全局唯一）：从共享抓屏槽位取最新帧 -> 编码 -> 发布。

        ★★ 2026-11-03 流水线改造（本机实测 27fps -> 47.8fps）：
          以前「抓屏 20.8ms + 编码 11.8ms」串行在同一个循环里 = 32.6ms/帧，
          目标 30 和 60fps 都只能跑到 27fps。现在抓屏交给 ScreenPusher 级的共享
          _capture_loop，这里只做「取最新帧 + 编码」，吞吐由慢的一级决定
          （max(20.8, 11.8) ≈ 20.8ms -> 48fps）。
          仍然只发最新帧：编码跟不上就丢旧帧，不积压。
          这条线程全局只有一条（不是每个订阅者一条），所以多个订阅者不会重复编码。

        保留的原有行为：
          1. 节拍 = max(1/target_fps, 实测编码耗时×1.15)，慢机器不硬撑；
          2. 若实测帧率连续低于 min_fps，自动降质量、再降分辨率（记日志）。
        """
        wait_log = time.monotonic()   # 初始化成当前时间，避免启动瞬间误报一次"等待画面"
        # 新连接建立时清空旧包，避免把上一个连接的历史帧瞬间吐出去。
        with self._latest_lock:
            self._latest_packet = None
            self._latest_seq = 0
            self._latest_lock.notify_all()

        degrade_step = 0
        low_fps_since = 0.0
        quality = self.quality
        last_cap_seq = 0
        # ---- 帧率闸门状态（见下面循环里的说明）----
        period = self.interval
        _acc = 0.0

        while not self._stop.is_set() and not self._cap_stop.is_set():
            # 等抓屏线程给一帧**新的**（没有就等，别把同一帧重复编码发出去）
            with self._cap_cond:
                if self._cap_seq <= last_cap_seq:
                    self._cap_cond.wait(timeout=0.05)
                seq, ts, frame = self._cap_seq, self._cap_ts, self._cap_frame
            if frame is None or seq <= last_cap_seq:
                if time.monotonic() - wait_log > 5.0:
                    wait_log = time.monotonic()
                    log("⚠️ 等待抓屏画面中（窗口「%s」未出现/最小化）..."
                        % (self.window or "整屏"))
                continue
            last_cap_seq = seq

            # ---- 帧率闸门：丢帧累加器（Bresenham 式），不用 sleep ----
            #   ★ 2026-11-03：试过三种，这是唯一稳的：
            #     · 截止时间网格（累加 period）→ 抓屏间隔乱跳时漏帧/重发；
            #     · "睡够 1/target"→ 睡醒要抢 GIL，每圈固定多 5~30ms，
            #       实测低目标一致欠 25%（10→7.7、30→23.5）；
            #     · 现在这个：每来一帧累加 cap_iv/period（抓屏间隔 / 目标周期），
            #       累加不到 1 就丢掉这帧（连编码都不做），到 1 就发并减 1。
            #       抓屏比目标慢时 step>=1，等于每帧都发 —— 天然就是"以抓屏速率为上限"。
            if self._cap_fps > 0:
                _step = 1.0 / (period * self._cap_fps)      # 目标帧率 / 抓屏帧率
            else:
                _step = 1.0
            _acc += _step
            if _acc < 1.0:
                continue
            _acc -= 1.0
            if _acc > 1.5:          # 防止长时间卡顿后连发补帧
                _acc = 1.0

            try:
                ok, buf = cv2.imencode(
                    ".jpg", frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                )
                if ok:
                    _payload = buf.tobytes()
                    self._publish_packet(_payload)
                    self._fps_count += 1
                    self._fps_bytes += len(_payload)
            except Exception as e:
                if time.monotonic() - wait_log > 5.0:
                    wait_log = time.monotonic()
                    log("⚠️ 编码异常：%s" % str(e)[:160])


            # ---- 帧率统计 + 自动降档（保底 min_fps）----
            _now = time.monotonic()
            if _now - self._fps_mark >= 5.0:
                _el = max(0.001, _now - self._fps_mark)
                self.stat_fps = self._fps_count / _el
                self.stat_kbps = (self._fps_bytes / 1024.0) / _el
                self._fps_count = 0
                self._fps_bytes = 0
                self._fps_mark = _now
                _tgt = self.target_fps or (1.0 / self.interval)
                _cap_mode = getattr(self.capturer, "mode", "?") or "?"
                log("📶 画面推送实测 %.1f fps / %.0f KB/s（目标 %.0f fps，q%d%s，后端 %s）"
                    % (self.stat_fps, self.stat_kbps, _tgt, quality,
                       ("，缩放 %.2f" % self._live_scale) if self._live_scale != 1.0 else "",
                       _cap_mode))
                # 连续低于底线 -> 降档
                if self.min_fps > 0 and self.stat_fps < self.min_fps:
                    if low_fps_since <= 0:
                        low_fps_since = _now
                    elif _now - low_fps_since >= 10.0 and degrade_step < 3:
                        degrade_step += 1
                        low_fps_since = _now
                        if quality > 55:
                            quality = max(50, quality - 10)
                        elif self._live_scale > 0.6:
                            # 抓屏线程读的是 self._live_scale，改这里才真的生效
                            self._live_scale = round(max(0.6, self._live_scale - 0.15), 2)
                        log("⬇️ 帧率低于 %d，自动降档（第 %d 次）：JPEG q%d%s"
                            % (self.min_fps, degrade_step, quality,
                               ("，缩放 %.2f" % self._live_scale)
                               if self._live_scale != 1.0 else ""))
                else:
                    low_fps_since = 0.0

    def _serve(self, conn, cv2, np):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # 画面订阅允许 1 秒发送超时；卡住就断开，由客户端自动重连，避免整个推流线程被拖死。
        conn.settimeout(1.0)
        _pip = "?"
        try:
            _pip = conn.getpeername()[0]
        except Exception:
            pass
        if not auth_handshake(conn, self.token):
            if auth_blocked(_pip):
                log("画面订阅者被拒：%s 仍在临时封禁中" % _pip)
            else:
                log("画面订阅者鉴权失败，拒绝（来自 %s）" % _pip)
            return
        try:
            conn.sendall(b"OK\n")
        except Exception:
            return

        # ★ 2026-11-03：确保共享的「抓屏 + 编码」流水线在跑（全局各一条线程），
        #   本连接只负责把最新帧发出去，不再自己起编码线程。
        self._capture_acquire(cv2, np)
        log("开始推画面（%s）" % ("窗口「%s」" % self.window if self.window else "整屏"))

        sent_seq = 0
        stale_limit = max(0.35, min(1.0, self.interval * 8.0))
        dead_since = 0.0
        try:
            while not self._stop.is_set():
                # ★ 评审 N-3：抓屏线程若**自己**挂了（抓不到窗口/编码异常连续失败），
                #   发送线程以前会一直等在"最新帧"上（每轮 0.3s）永不返回 ——
                #   客户端看到的是一条**卡住的画面流**，而不会重连。
                #   现在：连续 2 秒没有新帧且流水线已死 -> 主动断开，让客户端重连。
                enc = self._enc_thread
                if enc is None or not enc.is_alive():
                    if dead_since <= 0:
                        dead_since = time.monotonic()
                    elif time.monotonic() - dead_since >= 2.0:
                        log("⚠️ 抓屏线程已停止，主动断开画面连接等待客户端重连")
                        return
                else:
                    dead_since = 0.0
                item = self._get_latest_packet(sent_seq, wait=0.30)
                if not item:
                    continue
                seq, ts, data = item
                if seq <= sent_seq:
                    continue
                # 如果抓屏线程刚好被系统拖慢，宁可等待下一帧，也不发送陈旧画面。
                age = time.monotonic() - ts
                if age > stale_limit:
                    continue
                packet = struct.pack(">I", len(data)) + data
                try:
                    conn.sendall(packet)
                except (socket.timeout, TimeoutError):
                    log("⚠️ 画面发送超时（%s），主动断开等待重连" % _pip)
                    return
                except Exception:
                    return
                sent_seq = seq
        finally:
            with self._latest_lock:
                self._latest_lock.notify_all()
            # ★ 2026-11-03：最后一个订阅者走了就停掉共享流水线（抓屏 + 编码）
            self._capture_release()




# ===== 以下从 agent.py 原样搬过来（纯 ctypes，不涉及任何输入/驱动）=====
def set_keepalive(sock):
    """打开 TCP keepalive。

    对端突然断电/拔网线时不会发 FIN，没有 keepalive 的话这条连接会一直挂着
    （表现就是"脚本机那边显示已连接，实际根本没数据"）。
    """
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "SIO_KEEPALIVE_VALS"):
            sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 5000))
    except Exception:
        pass

def client_rect(hwnd):
    """窗口**客户区**在屏幕上的 (x, y, w, h)；窗口无效/最小化返回 None。

    ★ 抓这块而不是整屏 —— 拿到的画面就和脚本机本地 mss 抓窗口客户区**逐像素一致**，
      现有全部标定值（ROI / 攻击距离 / 小地图偏移 / 血蓝条）一个都不用重标。
    """
    if not hwnd:
        return None
    u = ctypes.windll.user32
    try:
        if not u.IsWindow(hwnd) or u.IsIconic(hwnd):
            return None
        r = _RECT()
        if not u.GetClientRect(hwnd, ctypes.byref(r)):
            return None
        w, h = int(r.right - r.left), int(r.bottom - r.top)
        if w <= 0 or h <= 0:
            return None
        pt = _POINT(0, 0)
        if not u.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None
        return (int(pt.x), int(pt.y), w, h)
    except Exception:
        return None

def window_rect(hwnd):
    """整个窗口（含标题栏边框）在屏幕上的 (x, y, w, h)。"""
    if not hwnd:
        return None
    u = ctypes.windll.user32
    try:
        if not u.IsWindow(hwnd) or u.IsIconic(hwnd):
            return None
        r = _RECT()
        if not u.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        w, h = int(r.right - r.left), int(r.bottom - r.top)
        if w <= 0 or h <= 0:
            return None
        return (int(r.left), int(r.top), w, h)
    except Exception:
        return None

def grab_window(hwnd, use_client=True):
    """用 PrintWindow 抓**窗口自身**的画面（被别的窗口挡住也能抓到）。返回 BGR 数组。

    两个坑，都踩过：

    ① 不能用 mss 抓窗口矩形 —— mss 抓的是**屏幕像素**，游戏窗口一旦被别的窗口
       （弹窗、聊天、资源管理器）盖住，抓到的就是盖住它的那个窗口，画面直接废掉。
       PrintWindow 是让窗口自己把内容画进内存 DC，被遮挡也拿得到。

    ② **PrintWindow 画的是整个窗口（含标题栏），不是客户区**。所以必须按【窗口尺寸】
       开位图，再把客户区那块裁出来；按客户区尺寸开的话，整幅图会下移一个标题栏高度
       （实测 1366x768 的窗口差 32px），底部还缺一条 —— 识别坐标全偏。
    """
    if not hwnd:
        return None
    u = ctypes.windll.user32
    g = ctypes.windll.gdi32
    hdc = memdc = bmp = old = None
    try:
        if not u.IsWindow(hwnd) or u.IsIconic(hwnd):
            return None
        wr = window_rect(hwnd)
        if wr is None:
            return None
        wx, wy, ww, wh = wr
        if ww > 8192 or wh > 8192:
            return None
        hdc = u.GetDC(0)
        memdc = g.CreateCompatibleDC(hdc)
        bmp = g.CreateCompatibleBitmap(hdc, ww, wh)
        old = g.SelectObject(memdc, bmp)
        ok = u.PrintWindow(hwnd, memdc, PW_RENDERFULLCONTENT)
        if not ok:
            ok = u.PrintWindow(hwnd, memdc, 0)      # 少数窗口不吃 2 这个标志
        buf = ctypes.create_string_buffer(ww * wh * 4)
        bi = _BITMAPINFO()
        bi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bi.bmiHeader.biWidth = ww
        bi.bmiHeader.biHeight = -wh                 # 负数 = 自上而下
        bi.bmiHeader.biPlanes = 1
        bi.bmiHeader.biBitCount = 32
        bi.bmiHeader.biCompression = 0              # BI_RGB
        got = g.GetDIBits(memdc, bmp, 0, wh, buf, ctypes.byref(bi), 0)
        if not ok or got == 0:
            return None
        import numpy as np
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(wh, ww, 4)[:, :, :3].copy()
        if not use_client:
            return arr
        # 裁出客户区：客户区左上角相对窗口左上角的偏移
        cr = client_rect(hwnd)
        if cr is None:
            return arr
        cx, cy, cw, ch = cr
        ox = max(0, min(ww - 1, cx - wx))
        oy = max(0, min(wh - 1, cy - wy))
        cw = max(1, min(cw, ww - ox))
        ch = max(1, min(ch, wh - oy))
        return arr[oy:oy + ch, ox:ox + cw].copy()
    except Exception:
        return None
    finally:
        try:
            if memdc and old:
                g.SelectObject(memdc, old)
            if bmp:
                g.DeleteObject(bmp)
            if memdc:
                g.DeleteDC(memdc)
            if hdc:
                u.ReleaseDC(0, hdc)
        except Exception:
            pass

def proc_name_of(hwnd):
    """窗口所属进程的可执行文件名（如 Maplestory_Classic.exe）。拿不到返回 ""。"""
    u = ctypes.windll.user32
    k = ctypes.windll.kernel32
    h = None
    try:
        pid = ctypes.c_ulong(0)
        u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p,
                                               ctypes.POINTER(ctypes.c_ulong)]
        u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        if not pid.value:
            return ""
        k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, pid.value)     # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        # ★ W 版要的是宽字符缓冲区；argtypes 里写成 c_char_p 会让调用直接失败
        #   （上一版就是这么静默拿不到进程名的）
        k.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                                 ctypes.c_void_p,
                                                 ctypes.POINTER(ctypes.c_ulong)]
        k.QueryFullProcessImageNameW.restype = ctypes.c_bool
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.c_ulong(1024)
        if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return os.path.basename(buf.value)
    except Exception:
        pass
    finally:
        try:
            if h:
                k.CloseHandle.argtypes = [ctypes.c_void_p]
                k.CloseHandle(h)
        except Exception:
            pass
    return ""

def class_name_of(hwnd):
    """窗口类名。进程名拿不到时的兜底线索。"""
    try:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetClassNameW(ctypes.c_void_p(hwnd), buf, 256)
        return buf.value
    except Exception:
        return ""

def game_title_key(s):
    """标题归一化：全角/半角冒号、繁简常用字、空格、大小写全部抹平。

    ★ 用户提醒：「新風之谷：經典版」里那个冒号不确定是全角「：」还是半角「:」，
      所以两种冒号都抹平、繁简也互通 —— 不会因为一个符号就找不到窗口。
    """
    s = str(s or "").replace("：", ":").replace("　", " ")
    try:
        s = s.translate(_T2S)
    except Exception:
        pass
    return "".join(ch for ch in s if not ch.isspace()).lower()

def title_matches_game(title, titles=GAME_WINDOW_TITLES):
    """标题是否命中给定列表里任意一项（归一化比较；也吃进程名形态）。"""
    k = game_title_key(title)
    if not k:
        return False
    for t in (titles or ()):
        g = game_title_key(t)
        if g and (g in k or k in g):
            return True
        core = g.replace(":", "")
        if len(core) >= 3 and core in k:
            return True
    return False

def find_window(substr, verbose=False):
    """按标题子串**或进程名**找游戏窗口。

    ★ 只按标题子串找是不可靠的：浏览器标签页标题里也可能出现"冒险岛"
      （实测真搜到过 Edge 的攻略页"冒险岛1-80挂机路线"），
      那样推流推的就是浏览器而不是游戏，画面全错。
      所以这里把所有匹配都收集起来，按 ①进程名命中 ②客户区面积大 排序，取最像游戏的那个。
    """
    if not substr:
        return None
    spec = str(substr).strip().lower()
    if spec.endswith(".exe"):
        spec = spec[:-4]
    user32 = ctypes.windll.user32
    hits = []
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _cb(hwnd, _lp):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            title = ""
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                title = buf.value
            proc = proc_name_of(hwnd)
            t_hit = bool(title) and (spec in title.lower())
            p_hit = bool(proc) and (spec in proc.lower().replace(".exe", ""))
            if t_hit or p_hit:
                cr = client_rect(hwnd)
                area = (cr[2] * cr[3]) if cr else 0
                hits.append((1 if p_hit else 0, area, hwnd, title, proc))
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(CB(_cb), 0)
    except Exception:
        return None
    if not hits:
        return None
    # 进程名命中优先；其次客户区大的（游戏窗口一般比浏览器小窗大得多）
    hits.sort(key=lambda x: (-x[0], -x[1]))
    p_hit, area, hwnd, title, proc = hits[0]
    if verbose:
        log("选中窗口: hwnd=%d 进程=%s 标题=%r 客户区面积=%d（共 %d 个候选）"
            % (hwnd, proc or "?", title[:50], area, len(hits)))
        for alt in hits[1:4]:
            log("   （其它候选: 进程=%s 标题=%r 面积=%d）" % (alt[4] or "?", alt[3][:40], alt[1]))
        # ★ 这个警告很有用：浏览器标签页标题里出现游戏名是很常见的事
        #   （实测搜到过 Edge 的攻略页），静默选错的话推流推的就是浏览器，画面全错。
        _pl = (proc or "").lower()
        if not p_hit and any(b in _pl for b in ("msedge", "chrome", "firefox",
                                                "iexplore", "brave", "opera", "360se")):
            log("⚠️ 选中的窗口看起来是【浏览器】(%s) 而不是游戏！" % proc)
            log("   建议把 --window 改成游戏进程名，例如 --window Maplestory_Classic")
    return hwnd

def find_window_ordered(extra="", verbose=True):
    """按顺序找游戏窗口：① 冒险岛怀旧服 ② 新風之谷：經典版 ③ MapleStory Classic World。

    命中其一就用它；都不中再退回用户 --window 指定的值。返回 hwnd 或 None。
    用户不用管那个冒号是全角还是半角、也不用管繁简。
    """
    specs = list(GAME_WINDOW_TITLES)
    ex = str(extra or "").strip()
    if ex and ex not in specs:
        specs.append(ex)
    try:
        hits = []
        u = ctypes.windll.user32
        CB = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _cb(hwnd, _lp):
            try:
                if not u.IsWindowVisible(hwnd):
                    return True
                n = u.GetWindowTextLengthW(hwnd)
                if n <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(hwnd, buf, n + 1)
                title = buf.value
                for idx, spec in enumerate(specs):
                    if title_matches_game(title, (spec,)):
                        cr = client_rect(hwnd)
                        area = (cr[2] * cr[3]) if cr else 0
                        hits.append((idx, -area, hwnd, title))
                        break
            except Exception:
                pass
            return True

        u.EnumWindows(CB(_cb), 0)
        if hits:
            hits.sort()
            idx, _na, hwnd, title = hits[0]
            if verbose:
                log("按标题命中游戏窗口(顺序%d): hwnd=%d 标题=%r" % (idx + 1, hwnd, title))
            return hwnd
    except Exception:
        pass
    for spec in specs:
        try:
            h = find_window(spec, verbose=False)
        except Exception:
            h = None
        if h:
            if verbose:
                log("按子串命中游戏窗口: %r" % spec)
            return h
    return None



# ---- ctypes 依赖（从 agent.py 搬）----
import ctypes
import ctypes.wintypes as wt

class _POINT(ctypes.Structure):
    _fields_ = [('x', ctypes.c_long), ('y', ctypes.c_long)]

class _RECT(ctypes.Structure):
    _fields_ = [('left', ctypes.c_long), ('top', ctypes.c_long), ('right', ctypes.c_long), ('bottom', ctypes.c_long)]

class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [('biSize', ctypes.c_uint32), ('biWidth', ctypes.c_long), ('biHeight', ctypes.c_long), ('biPlanes', ctypes.c_ushort), ('biBitCount', ctypes.c_ushort), ('biCompression', ctypes.c_uint32), ('biSizeImage', ctypes.c_uint32), ('biXPelsPerMeter', ctypes.c_long), ('biYPelsPerMeter', ctypes.c_long), ('biClrUsed', ctypes.c_uint32), ('biClrImportant', ctypes.c_uint32)]

class _BITMAPINFO(ctypes.Structure):
    _fields_ = [('bmiHeader', _BITMAPINFOHEADER), ('bmiColors', ctypes.c_uint32 * 3)]

PW_RENDERFULLCONTENT = 0x00000002
_MANUAL_HWND = [None]
def _bind_user32():
    """给用到的 user32/gdi32 函数设好参数类型。

    ★ 不设的话 ctypes 默认把 HWND 当 **32 位 int** 传；64 位下句柄是 64 位，
      大句柄会被截断。小句柄平时看不出问题，真出问题极难查。
    """
    u = ctypes.windll.user32
    g = ctypes.windll.gdi32
    try:
        u.IsWindow.argtypes = [ctypes.c_void_p]
        u.IsWindowVisible.argtypes = [ctypes.c_void_p]
        u.IsIconic.argtypes = [ctypes.c_void_p]
        u.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        u.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        u.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
        u.GetClientRect.restype = ctypes.c_bool
        u.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
        u.GetWindowRect.restype = ctypes.c_bool
        u.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.POINTER(_POINT)]
        u.ClientToScreen.restype = ctypes.c_bool
        u.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        u.PrintWindow.restype = ctypes.c_bool
        u.GetDC.argtypes = [ctypes.c_void_p]
        u.GetDC.restype = ctypes.c_void_p
        u.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u.GetSystemMetrics.argtypes = [ctypes.c_int]
        u.GetSystemMetrics.restype = ctypes.c_int
        g.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
        g.CreateCompatibleDC.restype = ctypes.c_void_p
        g.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        g.CreateCompatibleBitmap.restype = ctypes.c_void_p
        g.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.SelectObject.restype = ctypes.c_void_p
        g.DeleteObject.argtypes = [ctypes.c_void_p]
        g.DeleteDC.argtypes = [ctypes.c_void_p]
        g.GetDIBits.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_uint]
        g.GetDIBits.restype = ctypes.c_int
    except Exception:
        pass

_T2S = str.maketrans({"風": "枫", "楓": "枫", "风": "枫",
                      "經": "经", "懷": "怀", "舊": "旧", "島": "岛",
                      "谷": "谷", "典": "典", "冒": "冒", "险": "险", "險": "险"})

