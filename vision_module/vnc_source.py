# -*- coding: utf-8 -*-
"""VNC（RFB 3.8）画面来源 —— 脚本机直接连游戏机上的 VNC 服务端取画面。

为什么要有这个（2026-10-19 用户要求）：
    「双机」之前靠被控端 agent / 盒子中继推 JPEG（自研协议，要装我们的程序）。
    用户希望改成业界常见做法：游戏机上装 VNC 服务端（RealVNC/TightVNC/UltraVNC 都行），
    脚本机这边由程序**直接吃 VNC 的帧缓冲** —— 不需要开 VNC Viewer 窗口，
    也就没有窗口缩放、工具栏遮挡、DPI 不一致这些破事。

协议覆盖（够连 RealVNC Server 7 / TightVNC / UltraVNC / TigerVNC）：
    · RFB 3.3 / 3.7 / 3.8 握手
    · 安全类型 None(1) 与 VNC 密码(2, DES)；TLS/VeNCrypt 明确报错（用 PreferOff 即可）
    · 像素格式：自己 SetPixelFormat 成 32bpp 真彩（BGRX），服务端负责转换
    · 编码：ZRLE(16) / Hextile(5) / CopyRect(1) / Raw(0)，按这个顺序请求
    · 伪编码 DesktopSize：画面尺寸变了就重连（游戏机分辨率固定，够用）

★ RealVNC Server 7 默认「加密 = AlwaysOn（强制 AES）」，第三方客户端连不上。
  游戏机上要把加密改成 **PreferOff / PreferOn**，并且把密码用
  「允许旧版 VNC Viewer 连接」的方式重设一次（见 VNC_接入说明.md）。
"""
import os
import socket
import struct
import threading
import time
import zlib

import numpy as np

try:
    from .frame_source import FrameSource, TARGET_W, TARGET_H, parse_crop_frac
except Exception:                                     # 以 vision_module 目录直接 import 时
    from frame_source import FrameSource, TARGET_W, TARGET_H, parse_crop_frac

_LOG = lambda _m: None


def set_log(fn):
    global _LOG
    _LOG = fn or (lambda _m: None)


def log(msg):
    try:
        _LOG(msg)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# DES（VNC 密码认证）：走 Windows CNG，避免纯 Python 实现写错表
# ---------------------------------------------------------------------------
class _Des(object):
    _inst = None
    _lock = threading.Lock()

    def __init__(self):
        import ctypes
        from ctypes import wintypes as wt
        self._ct = ctypes
        bcrypt = ctypes.WinDLL("bcrypt", use_last_error=True)
        bcrypt.BCryptOpenAlgorithmProvider.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                       wt.LPCWSTR, wt.LPCWSTR, wt.ULONG]
        bcrypt.BCryptOpenAlgorithmProvider.restype = ctypes.c_long
        bcrypt.BCryptSetProperty.argtypes = [ctypes.c_void_p, wt.LPCWSTR,
                                             ctypes.c_void_p, wt.ULONG, wt.ULONG]
        bcrypt.BCryptSetProperty.restype = ctypes.c_long
        bcrypt.BCryptGenerateSymmetricKey.argtypes = [ctypes.c_void_p,
                                                      ctypes.POINTER(ctypes.c_void_p),
                                                      ctypes.c_void_p, wt.ULONG,
                                                      ctypes.c_void_p, wt.ULONG, wt.ULONG]
        bcrypt.BCryptGenerateSymmetricKey.restype = ctypes.c_long
        bcrypt.BCryptEncrypt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.ULONG,
                                         ctypes.c_void_p, ctypes.c_void_p, wt.ULONG,
                                         ctypes.c_void_p, wt.ULONG,
                                         ctypes.POINTER(wt.ULONG), wt.ULONG]
        bcrypt.BCryptEncrypt.restype = ctypes.c_long
        bcrypt.BCryptDestroyKey.argtypes = [ctypes.c_void_p]
        bcrypt.BCryptDestroyKey.restype = ctypes.c_long
        self._b = bcrypt
        self.hAlg = ctypes.c_void_p(0)
        st = bcrypt.BCryptOpenAlgorithmProvider(ctypes.byref(self.hAlg), "DES", None, 0)
        if st != 0:
            raise OSError("VNC 需要 DES，但系统 CNG 打不开 DES（0x%08X）" % (st & 0xFFFFFFFF))
        mode = ctypes.create_unicode_buffer("ChainingModeECB")
        st = bcrypt.BCryptSetProperty(self.hAlg, "ChainingMode", mode,
                                      ctypes.sizeof(mode), 0)
        if st != 0:
            raise OSError("CNG 设 ECB 模式失败（0x%08X）" % (st & 0xFFFFFFFF))

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._inst is None:
                cls._inst = cls()
            return cls._inst

    def encrypt_ecb(self, key8, data):
        ct = self._ct
        from ctypes import wintypes as wt
        hKey = ct.c_void_p(0)
        kb = ct.create_string_buffer(bytes(key8[:8]), 8)
        st = self._b.BCryptGenerateSymmetricKey(self.hAlg, ct.byref(hKey), None, 0,
                                                ct.cast(kb, ct.c_void_p), 8, 0)
        if st != 0:
            raise OSError("CNG 导入 DES 密钥失败（0x%08X）" % (st & 0xFFFFFFFF))
        try:
            ib = ct.create_string_buffer(bytes(data), len(data))
            ob = ct.create_string_buffer(len(data))
            done = wt.ULONG(0)
            st = self._b.BCryptEncrypt(hKey, ct.cast(ib, ct.c_void_p), len(data),
                                       None, None, 0, ct.cast(ob, ct.c_void_p),
                                       len(data), ct.byref(done), 0)
            if st != 0:
                raise OSError("CNG DES 加密失败（0x%08X）" % (st & 0xFFFFFFFF))
            return ob.raw[:done.value]
        finally:
            self._b.BCryptDestroyKey(hKey)


def _rev_bits(b):
    r = 0
    for i in range(8):
        if b & (1 << i):
            r |= 1 << (7 - i)
    return r


def vnc_key(password):
    """VNC 密码 -> DES 密钥（每字节位反转，不足 8 字节补 0）。"""
    p = (password or "").encode("latin-1", "replace")[:8]
    p = p + b"\x00" * (8 - len(p))
    return bytes(_rev_bits(b) for b in p)


class RfbError(Exception):
    pass


# 我们自己要求的像素格式：32bpp / depth 24 / 小端 / RGB 顺序
# 内存字节序 = B,G,R,X —— 正好可以直接当 BGRX 用
_PF = struct.pack(">BBBBHHHBBB3x", 32, 24, 0, 1, 255, 255, 255, 16, 8, 0)


class VncClient(object):
    """一个到 VNC 服务端的连接：后台线程收帧，永远只保留最新一帧。"""

    def __init__(self, host, port=5900, password="", timeout=4.0,
                 shared=True, name="", encodings=None, debug=False, input_only=False):
        self.host = str(host or "").strip()
        self.port = int(port or 5900)
        self.password = str(password or "")
        self.timeout = float(timeout or 4.0)
        self.shared = bool(shared)
        self.name = name or ("VNC %s:%d" % (self.host, self.port))
        # ★ 2026-10-19：这两个是给「连真服务端排错」用的 ——
        #   encodings 可以只留一种（例如 [0] 只收 Raw），debug=True 会把每个矩形打出来。
        self.encodings = list(encodings) if encodings else None
        # ★ 2026-10-21（用户要求"键鼠也走 VNC"）：只发指令、不收画面。
        #   True 时握手完就**不再要画面**（也不起收帧线程），只用来发 PointerEvent/KeyEvent。
        self.input_only = bool(input_only)
        self.debug = bool(debug)
        self.width = 0
        self.height = 0
        self.desktop_name = ""
        self._sock = None
        self._wlock = threading.Lock()
        # ★ 2026-10-22：带缓冲的读 —— 见 _recv() 的注释（5 帧的根因）
        self._rbuf = bytearray()
        self._rpos = 0
        # ★ 2026-10-22：只向服务端要"游戏窗口那一块"，整屏解 8160 个瓦片太贵了
        self._region = None
        self._lock = threading.Lock()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._stop = threading.Event()
        self._thread = None
        self._fb = None
        self._back = None
        self._encodings = []
        self._zobj = None            # ZRLE 的 zlib 解压器（可能跨矩形连续，见 _zrle_inflate）
        # ★★ 2026-10-19（用户实测"一直闪屏"）：真 RealVNC 7.13.1 的**第一张全屏**经常是
        #   全黑的（抓屏还没就绪），紧接着第二张全屏才是真画面。我们以前两张都发布，
        #   而且两块缓冲轮流用 —— 结果那一块"全黑"的缓冲一直留在轮换里，
        #   每次轮到它就只有几条小增量，画面就黑一下 → 肉眼看到的就是**闪屏**。
        #   现在：① 首张全屏如果全黑就丢掉重要一张（最多 3 次）；
        #         ② 每次拿到全屏（keyframe）后把另一块缓冲也同步成同一张，
        #            黑缓冲再也不会混进轮换；
        #         ③ 还没拿到合格全屏之前，增量更新一律不发布。
        self._have_full = False
        self._full_tries = 0
        self.last_error = ""
        self.connected = False
        self._fps = 0.0
        self._fps_n = 0
        self._fps_t = time.monotonic()
        # 诊断：等包时间 / 解码时间（排查"到底是我们慢还是服务端慢"）
        self._wait_acc = 0.0
        self._dec_acc = 0.0
        self._msg_n = 0

    # ---------------- 连接 / 握手 ----------------
    def open(self):
        self.close()
        self._stop.clear()
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            # ★ 2026-10-22：Windows 默认 keepalive 是 2 小时，等于没有。
            #   改成 10 秒空闲 + 3 秒间隔：对端进程没了/网线断了，20~30 秒内
            #   recv 就会报错，我们按正常流程重连（而不是永远卡在上一帧）。
            if hasattr(socket, "SIO_KEEPALIVE_VALS"):
                s.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))
        except Exception:
            pass
        s.settimeout(self.timeout)
        self._sock = s
        self._rbuf = bytearray()      # 新连接：读缓冲必须清空（旧数据会错位）
        self._rpos = 0
        self.last_error = ""      # 新连接成功：把上一次的断线原因清掉（否则界面一直挂着旧错误）
        self._handshake()
        if not self.input_only:
            self._thread = threading.Thread(target=self._run, name="VncReader", daemon=True)
            self._thread.start()
        self.connected = True
        return True

    def _recv(self, n):
        """从**带缓冲**的读缓冲里取 n 字节。

        ★★★ 2026-10-22（用户反馈"VNC 只有 5 帧"，本机实测复现）：
          以前这里是"要多少就 recv 多少" —— Hextile 每个 16x16 瓦片都要
          recv(1)/recv(4)/recv(2) 各来一次，一帧 1920x1080 有 8160 个瓦片，
          也就是**上万次小 syscall**；而 RealVNC 是每个瓦片一小段写出来，
          TCP_NODELAY 下一段就是一个包 —— 每次 recv 都在等下一个包。
          实测：一帧全屏 **880 ms**（≈1.1 fps），增量也只有 8.5 fps。
          这就是"VNC 只有 5 帧"的真根因：不是网络慢、也不是服务端慢，
          是**我们自己按字节拆着收**。
          现在一次 recv 读满 256 KB 进缓冲，解析全在内存里做。
        """
        if n <= 0:
            return b""
        if len(self._rbuf) - self._rpos < n:
            self._read_more(n)
        s = self._rpos
        self._rpos = s + n
        return bytes(self._rbuf[s:self._rpos])

    def _read_more(self, want):
        """把读缓冲补到至少 want 字节（一次最多读 256 KB，避免小包往返）。

        注意：不能叫 _fill —— 那个名字已经是 Hextile 的"填色块"静态方法。
        """
        buf = self._rbuf
        if self._rpos:
            del buf[:self._rpos]
            self._rpos = 0
        while len(buf) < want:
            d = self._sock.recv(max(262144, int(want)))
            if not d:
                raise RfbError("连接被服务端关闭（要 %d 字节，已收 %d）" % (want, len(buf)))
            buf += d

    def _send(self, data):
        with self._wlock:
            self._sock.sendall(data)

    # ---------------- 输入（RFB PointerEvent / KeyEvent） ----------------
    #   ★ 2026-10-21（用户要求）：VNC 本身就带指令通道，用它把鼠标/键盘直接
    #     打到游戏机（服务端在游戏机上，收到后就是"本机输入"）。
    #   坐标为**服务端帧缓冲原始像素**（不是归一化后的 1366x768）。
    def fb_size(self):
        """服务端帧缓冲尺寸（握手时拿到的真实分辨率）。"""
        try:
            return int(self.width or 0), int(self.height or 0)
        except Exception:
            return 0, 0

    def pointer(self, x, y, buttons=0):
        """发一次鼠标位置/按键（buttons 位：1=左 2=中 4=右）。"""
        x = max(0, min(65535, int(x)))
        y = max(0, min(65535, int(y)))
        self._send(struct.pack(">BBHH", 5, int(buttons) & 0xFF, x, y))

    def key_event(self, keysym, down=True):
        """发一次按键（X11 keysym，见 vnc_backend 的映射表）。"""
        self._send(struct.pack(">BBxxI", 4, 1 if down else 0, int(keysym) & 0xFFFFFFFF))

    def _handshake(self):
        ver = self._recv(12)
        if not ver.startswith(b"RFB "):
            raise RfbError("对方不是 VNC 服务端（返回 %r）" % (ver[:12],))
        try:
            major, minor = int(ver[4:7]), int(ver[8:11])
        except Exception:
            major, minor = 3, 8
        if (major, minor) >= (3, 8):
            self._send(b"RFB 003.008\n")
            n = self._recv(1)[0]
            if n == 0:
                reason = self._recv(struct.unpack(">I", self._recv(4))[0]).decode("utf-8", "replace")
                raise RfbError("服务端拒绝连接：%s" % reason)
            types = list(self._recv(n))
        elif (major, minor) == (3, 7):
            self._send(b"RFB 003.007\n")
            n = self._recv(1)[0]
            types = list(self._recv(n))
        else:
            self._send(b"RFB 003.003\n")
            st = struct.unpack(">I", self._recv(4))[0]
            if st == 0:
                reason = self._recv(struct.unpack(">I", self._recv(4))[0]).decode("utf-8", "replace")
                raise RfbError("服务端拒绝连接：%s" % reason)
            types = [st]
        # 选安全类型：优先无认证（局域网自用），否则 VNC 密码
        chosen = None
        for t in (1, 2):
            if t in types:
                chosen = t
                break
        if chosen is None:
            hint = ""
            if 18 in types or 19 in types or 113 in types or 114 in types:
                hint = ("（服务端只提供加密/RealVNC 私有认证 18/19/113/114 —— "
                        "请在游戏机的 VNC Server 里把「加密」改成 PreferOff，"
                        "并用「允许旧版 VNC Viewer」重设一次密码）")
            raise RfbError("服务端不支持的安全类型：%s%s" % (types, hint))
        if (major, minor) >= (3, 7):
            self._send(bytes([chosen]))
        if chosen == 2:
            if not self.password:
                raise RfbError("服务端要求 VNC 密码，但配置里没填")
            challenge = self._recv(16)
            key = vnc_key(self.password)
            enc = _Des.get().encrypt_ecb(key, challenge)
            self._send(enc)
        # SecurityResult
        if (major, minor) >= (3, 8) or chosen == 2:
            res = struct.unpack(">I", self._recv(4))[0]
            if res != 0:
                if (major, minor) >= (3, 8):
                    try:
                        ln = struct.unpack(">I", self._recv(4))[0]
                        msg = self._recv(ln).decode("utf-8", "replace") if ln else ""
                    except Exception:
                        msg = ""
                else:
                    msg = ""
                raise RfbError("VNC 认证失败（密码不对？）%s" % (msg or ""))
        # ClientInit
        self._send(bytes([1 if self.shared else 0]))
        # ServerInit
        hdr = self._recv(24)
        self.width, self.height = struct.unpack(">HH", hdr[0:4])
        pf = hdr[4:20]
        nlen = struct.unpack(">I", hdr[20:24])[0]
        self.desktop_name = self._recv(nlen).decode("utf-8", "replace") if nlen else ""
        if self.width <= 0 or self.height <= 0:
            raise RfbError("服务端报的画面尺寸不合法：%dx%d" % (self.width, self.height))
        self._fb = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self._back = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        with self._lock:
            self._frame = None
        # 用我们自己的像素格式（服务端负责转换），再声明编码偏好
        self._send(b"\x00\x00\x00\x00" + _PF)
        # ★★ 2026-10-19（连真 RealVNC 7.13.1 实测后定的默认）：
        #   默认**不请求 ZRLE**。RealVNC 的 ZRLE 实现和 RFC 有出入（整条连接共用一段
        #   zlib 流 + 调色板/CPIXEL 细节不一致），我们的解码器在真机上会错位；
        #   而 **Hextile 在真机上逐像素正确**（和截屏比平均差 0.1），且
        #   RealVNC / TightVNC / UltraVNC / TigerVNC 全都支持。
        #   ZRLE 代码保留，需要时用 VncClient(encodings=[16]) 或配置打开。
        encs = list(self.encodings or [5, 1, 0, -223])   # Hextile / CopyRect / Raw / DesktopSize
        self._encodings = encs
        self._send(b"\x02\x00" + struct.pack(">H", len(encs))
                   + b"".join(struct.pack(">i", e) for e in encs))
        self._have_full = False
        self._full_tries = 0
        self._request_update(incremental=False)
        log("VNC 已连上 %s（%dx%d，%s，编码 %s）"
            % (self.name, self.width, self.height,
               self.desktop_name or "未命名桌面", encs))

    def set_region(self, rect=None):
        """只请求画面中的一块矩形（x, y, w, h，**服务端原始像素**）。

        ★ 2026-10-22（"VNC 只有 5 帧"）：VNC 传的是整个桌面，而我们只要游戏窗口那块。
          整屏 1920x1080 一帧要解 8160 个 Hextile 瓦片；框到 1366x768 只要 4080 个，
          解码时间和带宽都直接减半 —— 对本来就慢的机器就是 5 帧 -> 10 帧的差别。
          rect=None 恢复整屏（「框选游戏画面」需要用整屏来画框）。
        """
        try:
            if not rect:
                self._region = None
            else:
                x, y, w, h = (int(v) for v in rect)
                if self.width and self.height:
                    x = max(0, min(x, self.width - 8))
                    y = max(0, min(y, self.height - 8))
                    w = max(8, min(w, self.width - x))
                    h = max(8, min(h, self.height - y))
                self._region = (x, y, w, h)
            # 区域变了：之前那张"全屏"的历史作废，必须重新画一遍这块
            self._have_full = False
            self._full_tries = 0
            if self.connected:
                self._request_update(incremental=False)
            return self._region
        except Exception:
            self._region = None
            return None

    def region(self):
        return self._region

    def snapshot(self, rect=None):
        """线程安全地取当前帧的**一份拷贝**（或其中一块）。

        ★ 2026-10-22（用户反馈"VNC 的画面会闪"）：以前 grab() 直接把内部缓冲
          交出去 —— 解码线程下一帧就会把这块缓冲当后备缓冲继续写，
          上层偶尔读到的就是"半新半旧"的一帧（撕裂/闪）。
          这里在锁里复制：复制期间不会发生缓冲交换，交出去的一定是一张完整的图。
          只复制需要的那块（裁到游戏窗口），省内存带宽。
        """
        with self._lock:
            f = self._frame
            if f is None:
                return None
            try:
                if rect:
                    x, y, w, h = (int(v) for v in rect)
                    return np.array(f[y:y + h, x:x + w], copy=True)
                return np.array(f, copy=True)
            except Exception:
                return np.array(f, copy=True)

    def _request_update(self, incremental=True, x=0, y=0, w=None, h=None):
        if self._region is not None:
            # 有区域限制：只问这一块（服务端只发这块的变化）
            x, y, w, h = self._region
        else:
            w = self.width if w is None else w
            h = self.height if h is None else h
        try:
            self._send(struct.pack(">BBHHHH", 3, 1 if incremental else 0, x, y, w, h))
        except Exception:
            pass

    # ---------------- 收帧线程 ----------------
    def _run(self):
        err = ""
        try:
            # ★ 2026-10-25：6 秒（以前 15 秒）。静止画面的"主动刷新"要在这个超时上触发，
            #   15 秒太久 —— 用户会看到画面停 15 秒才刷新一次。局域网下 6 秒没有字节
            #   基本只会出现在"屏幕完全静止"的情况。
            self._sock.settimeout(6.0)
            while not self._stop.is_set():
                _t0 = time.monotonic()
                try:
                    mt = self._recv(1)[0]
                except socket.timeout:
                    # ★ 2026-10-22：屏幕完全静止时服务端可以一直不回包（请求挂在服务端），
                    #   以前这里 15 秒超时就把整条连接判死 -> 重连 -> 画面"闪一下又没了"。
                    #   消息边界上超时是安全的：说明我们上一帧已经收完，只要再要一张即可。
                    # ★★ 2026-10-25（40 分钟长跑实测）：游戏关掉以后桌面完全静止，
                    #   RealVNC 一个包都不发 —— 客户端虽然"在线"，但帧龄一路涨到 6 分钟，
                    #   上层就一直拿着最后一帧（看着像卡死）。而"静止"和"服务端挂了"
                    #   从外部看起来一模一样。
                    #   所以：空闲超过 5 秒就主动要一张**非增量**的全屏（只要求我们那块区域），
                    #   既确认服务端还活着，也把帧龄/画面刷新掉。有画面在动时不会走到这里。
                    _idle = time.monotonic() - (self._ts or 0.0)
                    if _idle > 5.0:
                        self._request_update(incremental=False)
                    else:
                        self._request_update(incremental=True)
                    continue
                if mt == 0:                       # FramebufferUpdate
                    _t1 = time.monotonic()
                    self._read_update()
                    self._wait_acc += _t1 - _t0
                    self._dec_acc += time.monotonic() - _t1
                    self._msg_n += 1
                elif mt == 1:                     # SetColourMapEntries
                    self._recv(3)
                    n = struct.unpack(">H", self._recv(2))[0]
                    self._recv(6 * n)
                elif mt == 2:                     # Bell
                    pass
                elif mt == 3:                     # ServerCutText
                    self._recv(3)
                    ln = struct.unpack(">I", self._recv(4))[0]
                    if ln:
                        self._recv(ln)
                else:
                    raise RfbError("不认识的 VNC 消息类型 %d" % mt)
        except Exception as e:
            err = "" if self._stop.is_set() else ("%s" % (e,))
        finally:
            self.last_error = err or self.last_error
            self.connected = False
            # ★ 2026-10-22：断线原因以前只藏在 last_error 里，用户界面上只能看到
            #   "VNC 未就绪"，根本不知道是编码不支持 / 服务端关闭 / 超时。
            #   这里直接说出来（每断一次一条，不刷屏）。
            if err:
                try:
                    log("VNC 断开 %s：%s" % (self.name, err))
                except Exception:
                    pass
            try:
                if self._sock:
                    self._sock.close()
            except Exception:
                pass

    def _read_update(self):
        self._recv(1)                                  # padding
        n = struct.unpack(">H", self._recv(2))[0]
        self._msg_area = 0
        resize = False
        for _ in range(n):
            x, y, w, h = struct.unpack(">HHHH", self._recv(8))
            enc = struct.unpack(">i", self._recv(4))[0]
            if self.debug:
                print("[rect] %dx%d+%d+%d enc=%d" % (w, h, x, y, enc), flush=True)
            if enc >= 0:
                self._msg_area += int(w) * int(h)
            if enc == 0:
                self._dec_raw(x, y, w, h)
            elif enc == 1:
                sx, sy = struct.unpack(">HH", self._recv(4))
                self._dec_copyrect(x, y, w, h, sx, sy)
            elif enc == 5:
                self._dec_hextile(x, y, w, h)
            elif enc == 16:
                self._dec_zrle(x, y, w, h)
            elif enc == -223:
                resize = True
            elif enc == -224:                          # LastRect（增量请求时可能带）
                break
            else:
                raise RfbError("服务端用了不支持的编码 %d（我们只要了 %s）"
                               % (enc, self._encodings))
        if resize:
            raise RfbError("远端分辨率变了，重连一次")
        if self._region is not None:
            # 只请求了一块：判断"画全了"要按这块算，否则永远等不到"全屏"
            _area = max(1, int(self._region[2]) * int(self._region[3]))
        else:
            _area = max(1, int(self.width) * int(self.height))
        _is_key = self._msg_area >= _area * 0.98      # 这一条消息把这(块)屏幕都画了
        if self.debug:
            print("[update] nrects=%d screen=%d msg_area=%d key=%s have_full=%s tries=%s"
                  % (n, _area, self._msg_area, _is_key, self._have_full,
                     self._full_tries), flush=True)
        if _is_key:
            if not self._have_full:
                # 首张全屏如果全黑，说明服务端抓屏还没就绪 —— 丢掉，再要一张
                try:
                    if self._region is not None:
                        _x, _y, _w, _h = self._region
                        _m = float(self._back[_y:_y + _h, _x:_x + _w, :3].mean())
                    else:
                        _m = float(self._back[:, :, :3].mean())
                except Exception:
                    _m = 255.0
                if _m < 2.0 and self._full_tries < 3:
                    self._full_tries += 1
                    self._request_update(incremental=False)
                    return
                self._have_full = True
            self._publish()      # 内部会把这份完整图同步回下一块缓冲（见 _publish 的注释）
        elif self._have_full:
            self._publish()
        self._request_update(incremental=True)

    def _publish(self):
        """把当前解码完成的图发布出去。

        ★★★ 2026-10-31（用户反馈"VNC 画面闪屏、不连贯"，这是**丢源码时丢掉的修复**）：
          以前这里只做"交换 _fb/_back"，然后**只在整屏消息**时才把另一块同步回来。
          但 RealVNC 平时发的都是**局部增量**（只画改动过的那块），交换之后"下一块"
          还停在上一次的画面 —— 于是：
              第 1 帧打补丁 A -> 发布（有 A）
              第 2 帧打在"没有 A"的那块上、打补丁 B -> 发布（有 B、**A 反而退回去了**）
              第 3 帧再打 A ... 画面就在 A/B 之间来回闪。
          表现就是"画面闪、不连贯"（尤其实时动的区域）。
          修法：**每次发布之后，把发布的这张完整图拷回下一块缓冲**，
          保证下一次增量永远打在"完整的一帧"上。只拷需要的那块（框选时更省）。
        """
        with self._lock:
            self._fb, self._back = self._back, self._fb
            self._frame = self._fb
            # 关键：让"下一次解码"从这张完整图开始（不能省，省了就是上面那个闪烁）
            try:
                if self._region is not None:
                    _rx, _ry, _rw, _rh = self._region
                    self._back[_ry:_ry + _rh, _rx:_rx + _rw] = self._fb[_ry:_ry + _rh, _rx:_rx + _rw]
                else:
                    self._back[:] = self._fb
            except Exception:
                pass
            if self.debug:
                try:
                    print("[publish] seq=%d mean=%.1f have_full=%s msg_area=%d"
                          % (self._seq + 1, float(self._fb[:, :, :3].mean()),
                             self._have_full, getattr(self, "_msg_area", -1)), flush=True)
                except Exception:
                    pass
            self._ts = time.monotonic()
            self._seq += 1
            self._fps_n += 1
            now = self._ts
            if now - self._fps_t >= 1.0:
                self._fps = self._fps_n / max(0.001, now - self._fps_t)
                self._fps_n = 0
                self._fps_t = now

    # ---------------- 解码器 ----------------
    def _dec_raw(self, x, y, w, h):
        need = w * h * 4
        data = self._recv(need)
        arr = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)
        self._back[y:y + h, x:x + w] = arr

    def _dec_copyrect(self, x, y, w, h, sx, sy):
        # 以"正在构建的这块"为源（_fb 是上一次发布的快照，可能少一次增量）；
        # 区域重叠时必须先 copy()，否则 numpy 的赋值在自重叠时结果不可靠。
        try:
            src = self._back[sy:sy + h, sx:sx + w]
        except Exception:
            src = self._fb[sy:sy + h, sx:sx + w]
        self._back[y:y + h, x:x + w] = np.array(src, copy=True)

    def _dec_hextile(self, x, y, w, h):
        """Hextile 解码（★ 2026-10-22 重写热路径：一帧几千个瓦片，必须够快）。

        老写法每个瓦片要 3~4 次 self._recv()：每次都是一遍函数调用 + 切片 +
        bytes 拷贝。真机实测：一帧全屏 220 ms，游戏画面每帧也要 ~50 ms
        —— 用户看到的就是"VNC 只有 5 帧"。
        新写法：本地持有读缓冲 + 游标，只有缓冲不够时才补一次（一次最多 256 KB）；
        Raw 瓦片用 np.frombuffer 直接映射，不再产生中间 bytes。
        """
        fb = self._back
        data = self._rbuf
        pos = self._rpos
        unpack_from = struct.unpack_from
        frombuffer = np.frombuffer
        recv = self._sock.recv
        bg = np.zeros(4, dtype=np.uint8)
        fg = np.zeros(4, dtype=np.uint8)

        def need(n):
            """保证游标后至少有 n 字节；不够才补（左移缓冲，游标归零）。

            ★ 2026-10-22：这里**只能要"确实需要"的字节数**。
              一开始写成了"每次补都凑够 4096 字节"，结果一条更新的最后一个矩形
              后面根本没有 4096 字节 —— recv 就永远等在那里，
              整条连接卡死（画面停在上一帧、看着像闪/卡）。
              现在的调用点全部传精确需求（1/4/6/2），不许多要。
            """
            nonlocal data, pos
            if len(data) - pos >= n:
                return
            data = data[pos:]
            pos = 0
            while len(data) < n:
                d = recv(max(262144, int(n)))
                if not d:
                    raise RfbError("连接被服务端关闭（Hextile 数据不足）")
                data += d

        for ty in range(0, h, 16):
            th = 16 if h - ty >= 16 else h - ty
            row = y + ty
            for tx in range(0, w, 16):
                tw = 16 if w - tx >= 16 else w - tx
                if pos >= len(data):
                    need(1)
                sub = data[pos]
                pos += 1
                if sub & 0x01:                          # Raw tile
                    nb = tw * th * 4
                    if len(data) - pos < nb:
                        need(nb)
                    fb[row:row + th, x + tx:x + tx + tw] = \
                        frombuffer(data, np.uint8, nb, pos).reshape(th, tw, 4)
                    pos += nb
                    continue
                if sub & 0x02:
                    if len(data) - pos < 4:
                        need(4)
                    bg = frombuffer(data, np.uint8, 4, pos)
                    pos += 4
                if sub & 0x04:
                    if len(data) - pos < 4:
                        need(4)
                    fg = frombuffer(data, np.uint8, 4, pos)
                    pos += 4
                tile = fb[row:row + th, x + tx:x + tx + tw]
                tile[:] = bg
                if sub & 0x08:
                    if len(data) - pos < 1:
                        need(1)
                    nsub = data[pos]
                    pos += 1
                    colored = bool(sub & 0x10)
                    for _ in range(nsub):
                        if colored:                     # 彩色子矩形
                            if len(data) - pos < 6:
                                need(6)
                            pix = frombuffer(data, np.uint8, 4, pos)
                            pos += 4
                            b1 = data[pos]
                            b2 = data[pos + 1]
                            pos += 2
                        else:
                            if len(data) - pos < 2:
                                need(2)
                            pix = fg
                            b1 = data[pos]
                            b2 = data[pos + 1]
                            pos += 2
                        self._fill(tile, b1 >> 4, b1 & 0xF,
                                   (b2 >> 4) + 1, (b2 & 0xF) + 1, pix)
        if self.debug:
            print("[hex] %dx%d+%d+%d 原始 %d 字节" % (w, h, x, y, int(pos)), flush=True)
        self._rbuf = data
        self._rpos = pos

    @staticmethod
    def _fill(tile, sx, sy, sw, sh, pix):
        try:
            tile[sy:sy + sh, sx:sx + sw] = pix
        except Exception:
            pass

    @staticmethod
    def _is_zlib_head(b):
        """这段字节像不像一个新的 zlib 流头（CMF/FLG 合法）。"""
        if len(b) < 2:
            return False
        cmf, flg = b[0], b[1]
        return (cmf & 0x0F) == 8 and ((cmf << 8) | flg) % 31 == 0

    def _zrle_inflate(self, raw, ln):
        """解 ZRLE 的压缩块。

        ★★ 2026-10-19 连真 RealVNC 7.13.1 才发现的坑：
          RealVNC **不是**每个矩形开一段新的 zlib 流 —— 它整条连接共用一段流，
          每个矩形只 flush 一下（Z_SYNC_FLUSH），所以：
            · zlib.decompress() 会报 "incomplete or truncated stream"（第 2 个矩形起
              连 zlib 头都没有，直接 "unknown compression method"）；
            · 但用 decompressobj() 增量喂，每个矩形拿到的解压结果**正好**是这个矩形的
              全部瓦片数据（实测 1920x64 的矩形 -> 120 字节 = 30 个 64x64 瓦片 x 4 字节）。
          TigerVNC/UltraVNC 则是每个矩形一段独立流（带 78 9C 头）。两种都要吃：
            看到合法 zlib 头 -> 开新流；否则 -> 接着上一段流喂。
        """
        try:
            if ln <= 0:
                return b""
            if self._zobj is None or self._is_zlib_head(raw):
                self._zobj = zlib.decompressobj()
            out = self._zobj.decompress(raw)
            if self._zobj is not None and self._zobj.eof:
                rest = b""
                try:
                    rest = self._zobj.unused_data
                except Exception:
                    rest = b""
                self._zobj = None
                if rest:
                    out += self._zrle_inflate(rest, len(rest))
            return out
        except Exception as e:
            raise RfbError("ZRLE 解压失败：%r（%d 字节）" % (e, ln))

    def _dec_zrle(self, x, y, w, h):
        """ZRLE 解码（**矢量化**，逐像素 Python 循环会慢到 6fps，实测过）。

        ZRLE = zlib 压过的 64x64 瓦片流，每块开头一个 subencoding 字节：
          低 4 位 = 调色板长度（0 = 不用调色板），bit4 = 是否 RLE。
        CPIXEL 的字节数由**我们声明的像素格式**决定：32bpp + depth 24 -> 3 字节。
        所以这里每个瓦片先拼成 numpy 数组再一次性写回，Python 只按"游程"迭代。
        """
        ln = struct.unpack(">I", self._recv(4))[0]
        raw = self._recv(ln)
        data = self._zrle_inflate(raw, ln)
        i = 0
        n = len(data)
        # CPIXEL 字节数：32bpp + depth<=24 时按 RFC 是 3 字节；
        # 但个别服务端会用 4 字节（可用 self.cpix 覆盖，排错时用）。
        cpix = int(getattr(self, "cpix", 3) or 3)
        fb = self._back
        for ty in range(0, h, 64):
            th = min(64, h - ty)
            for tx in range(0, w, 64):
                tw = min(64, w - tx)
                if i >= n:
                    raise RfbError("ZRLE 数据不足（块还没读够就没了）")
                sub = data[i]; i += 1
                pal_size = sub & 0x0F
                rle = bool(sub & 0x10)
                total = tw * th
                if pal_size == 0:
                    if not rle:
                        need = total * cpix
                        if i + need > n:
                            raise RfbError("ZRLE raw 段长度不够")
                        img_t = np.frombuffer(data, np.uint8, need, i).reshape(th, tw, cpix)
                        i += need
                    else:
                        cols = []
                        lens = []
                        pos = 0
                        while pos < total:
                            if i + cpix + 1 > n:
                                raise RfbError("ZRLE RLE 段长度不够")
                            cols.append(data[i:i + cpix])
                            i += cpix
                            run = data[i] + 1
                            i += 1
                            if run > total - pos:
                                run = total - pos
                            lens.append(run)
                            pos += run
                        arr = np.frombuffer(b"".join(cols), np.uint8).reshape(-1, cpix)
                        img_t = np.repeat(arr, lens, axis=0)[:total].reshape(th, tw, cpix)
                else:
                    need = pal_size * cpix
                    if i + need > n:
                        raise RfbError("ZRLE 调色板长度不够")
                    pal = np.frombuffer(data, np.uint8, need, i).reshape(pal_size, cpix)
                    i += need
                    if pal_size == 1 and not rle:
                        # ★★ 2026-10-19：调色板只有 1 色 = 整块纯色，**后面没有索引字节**。
                        #   这是 RFC 6143 的优化写法，RealVNC 7.13.1 就是这么发的
                        #   （实测 1920x64 的矩形解出 120 字节 = 30 个瓦片 x 4 字节：
                        #     1 字节 subencoding=0x01 + 3 字节 CPIXEL，没有索引）。
                        #   以前按"每像素 1 字节索引"去读，直接把这 120 字节读穿 ->
                        #   "ZRLE raw 段长度不够"，整条流就废了。
                        img_t = np.repeat(pal[0:1], total, axis=0).reshape(th, tw, cpix)
                    elif not rle:
                        if i + total > n:
                            raise RfbError("ZRLE 索引段长度不够")
                        idx = np.frombuffer(data, np.uint8, total, i)
                        i += total
                        idx = np.minimum(idx, pal_size - 1)
                        img_t = pal[idx].reshape(th, tw, cpix)
                    else:
                        idxs = []
                        lens = []
                        pos = 0
                        while pos < total:
                            if i >= n:
                                raise RfbError("ZRLE 调色板 RLE 段长度不够")
                            b = data[i]; i += 1
                            idxs.append((b >> 4) & 0x0F)
                            run = (b & 0x0F) + 1
                            if run > total - pos:
                                run = total - pos
                            lens.append(run)
                            pos += run
                        a = np.asarray(idxs, dtype=np.intp)
                        a = np.minimum(a, pal_size - 1)
                        img_t = np.repeat(pal[a], lens, axis=0)[:total].reshape(th, tw, cpix)
                tile = fb[y + ty:y + ty + th, x + tx:x + tx + tw]
                if img_t.shape[2] == cpix and cpix > 3:
                    tile[:, :, 0:3] = img_t[:, :, 0:3]
                else:
                    tile[:, :, 0:3] = img_t
                tile[:, :, 3] = 255

    # ---------------- 对外 ----------------
    def grab(self):
        with self._lock:
            return self._frame

    def frame_age(self):
        with self._lock:
            return (time.monotonic() - self._ts) if self._ts else 1e9

    def fps(self):
        with self._lock:
            return float(self._fps)

    def seq(self):
        with self._lock:
            return int(self._seq)

    def close(self):
        self._stop.set()
        try:
            if self._sock:
                self._sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            if self._sock:
                self._sock.close()
        except Exception:
            pass
        try:
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2.0)
        except Exception:
            pass
        self._sock = None
        self._thread = None
        self.connected = False


class VncSource(FrameSource):
    """把 VncClient 包成统一的 FrameSource（自动重连 + 归一化到 1366x768）。"""

    kind = "vnc"

    def __init__(self, host, port=5900, password="", target_w=TARGET_W,
                 target_h=TARGET_H, normalize=True, timeout=4.0, shared=True,
                 name=None, retry=2.0, crop_frac=None):
        super().__init__(target_w, target_h, normalize)
        # ★ 2026-10-19（用户要求）：VNC 传的是**整个桌面**，游戏通常只占一块。
        #   这里支持"框选游戏画面"（0~1 的比例，和采集卡那套完全一样）：
        #   框了就先把那块裁出来再归一化，没框就整屏（老行为）。
        self.crop_frac = parse_crop_frac(crop_frac)
        self._last_raw = None
        self.client = VncClient(host, port, password, timeout=timeout, shared=shared,
                               name=name or "")
        self.name = name or ("VNC %s:%d" % (str(host), int(port)))
        self.retry = max(0.5, float(retry or 2.0))
        self._next_try = 0.0
        self._ever = False
        # ★ 2026-10-19：**不在构造函数里连**。_apply_frame_source() 跑在界面线程上，
        #   一个填错的 IP 会让 socket.create_connection 卡到超时（4 秒）—— 界面直接假死。
        #   真正连接交给第一次 grab()（在 LatestFrameHub 的后台线程里），界面永远不等网络。
        self._last_error = "尚未连接"

    @property
    def opened(self):
        return bool(self.client.connected)

    def raw_size(self):
        if self.client.width and self.client.height:
            return (int(self.client.width), int(self.client.height))
        return None

    def _crop_px(self):
        """crop_frac -> 服务端像素矩形 (x, y, w, h)；不需要裁返回 None。"""
        if not self.crop_frac:
            return None
        try:
            W, H = int(self.client.width or 0), int(self.client.height or 0)
            if W <= 0 or H <= 0:
                return None
            # 原始分辨率已经等于目标（1366x768）：不裁，也不设区域
            if (W, H) == (int(self.target_w), int(self.target_h)):
                return None
            x0, y0, x1, y1 = self.crop_frac
            x, y = int(x0 * W), int(y0 * H)
            w, h = int((x1 - x0) * W), int((y1 - y0) * H)
            if w <= 8 or h <= 8:
                return None
            return (x, y, w, h)
        except Exception:
            return None

    def _apply_region(self):
        """把「框选游戏画面」告诉 VNC 客户端 —— 服务端就只发这一块。"""
        try:
            return self.client.set_region(self._crop_px())
        except Exception:
            return None

    def raw_frame(self):
        """整屏帧（「框选游戏画面」要用它画框）。

        ★ 2026-10-22：设了区域之后，缓冲区里只有游戏窗口那块是亮的，
          其余是黑的 —— 框选界面直接拿它会看到一片黑。
          这里临时取消区域限制、等一张新的全屏，再恢复。
        """
        try:
            s0 = self.client.seq()
            self.client.set_region(None)
            t0 = time.time()
            got = None
            while time.time() - t0 < 2.5:
                if self.client.seq() > s0 + 1:
                    got = self.client.snapshot(None)
                    if got is not None:
                        break
                time.sleep(0.05)
            if got is None:
                got = self.client.snapshot(None)
        except Exception:
            got = None
        try:
            self._apply_region()
        except Exception:
            pass
        return None if got is None else got[:, :, :3]

    def grab(self):
        now = time.monotonic()
        if not self.client.connected:
            if now >= self._next_try:
                self._next_try = now + self.retry
                try:
                    self.client.open()
                    self._ever = True
                    self._last_error = ""
                    log("VNC 已连接：%s（%dx%d）" % (self.name, self.client.width, self.client.height))
                    self._apply_region()
                except Exception as e:
                    self._last_error = str(e)
                    # ★ 失败原因必须说出来（只在这一条不变时打一次，别每 2 秒刷屏）。
                    #   不打印的话界面上只会显示"还没连上"，用户完全不知道该改服务端哪里。
                    if str(e) != getattr(self, "_last_msg", ""):
                        self._last_msg = str(e)
                        log("VNC 连接失败 %s：%s" % (self.name, e))
            return None
        # ★ 2026-10-22：这里原来想用"多久没有新画面"判卡死 —— 但**屏幕静止本来
        #   就没有新画面**（挂机站城里很常见），会把正常情况误判成掉线、反复重连，
        #   用户看到的就是"画面一直闪"。真正该死的情况交给 TCP keepalive
        #   （见 open() 里的 SIO_KEEPALIVE_VALS）：对端进程没了/网络断了，
        #   20~30 秒内系统就会让 recv 报错，然后走正常重连。
        # ★ 这里的 snapshot() 一定返回**拷贝**：解码线程不会再把这块内存写掉，
        #   从根上消掉"画面会闪/撕裂"（以前是靠 shares_memory 事后判断，会漏）。
        img = self.client.snapshot(self._crop_px())
        if img is None:
            return None
        # 有帧就是好的：不要把上一次断线的 last_error 一直挂在界面上
        self._last_error = ""
        return self._fit(img[:, :, :3])

    def fps(self):
        return self.client.fps()

    def frame_age(self):
        return self.client.frame_age()

    def frame_seq(self):
        """已经收到多少张（自增）。上层用它判断"有没有新帧"，避免重复劳动。"""
        try:
            return int(self.client.seq())
        except Exception:
            return 0

    def healthy(self, max_age=0.0):
        """连接还在就算健康。

        ★ 2026-10-22：屏幕完全静止时服务端不发更新，frame_age 会一直涨 ——
          拿它判"掉线"会误报（挂机站在城里不动很常见）。
        """
        try:
            return bool(self.client.connected)
        except Exception:
            return False

    def info(self):
        d = super().info()
        d.update({"host": self.client.host, "port": self.client.port,
                  "desktop": self.client.desktop_name,
                  "fps": self.client.fps(), "age": self.client.frame_age(),
                  "connected": self.client.connected})
        return d

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass


def selftest(host, port=5900, password="", seconds=5.0):
    """命令行自检：连上后连续取帧，打印 fps/帧龄/分辨率。游戏机装好 VNC 后跑这个。"""
    import sys
    set_log(lambda m: print(m, flush=True))
    src = VncSource(host, port, password)
    t0 = time.time()
    got = 0
    last_seq = -1
    while time.time() - t0 < seconds:
        f = src.grab()
        if f is not None:
            got += 1
            s = src.client.seq()
            if s != last_seq:
                last_seq = s
        time.sleep(0.01)
    ok = got > 0
    print("结果：%s  收到 %d 帧  原始 %s  归一化 %s  fps=%.1f 帧龄=%.3fs"
          % ("成功" if ok else "失败", got, src.raw_size(),
             None if src.grab() is None else src.grab().shape,
             src.fps(), src.frame_age()), flush=True)
    src.close()
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法：python vnc_source.py <主机> [端口] [密码] [秒数]")
        sys.exit(2)
    _h = sys.argv[1]
    _p = int(sys.argv[2]) if len(sys.argv) > 2 else 5900
    _pw = sys.argv[3] if len(sys.argv) > 3 else ""
    _sec = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    sys.exit(selftest(_h, _p, _pw, _sec))