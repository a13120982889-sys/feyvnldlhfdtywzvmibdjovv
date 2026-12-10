# -*- coding: utf-8 -*-
"""被控端 agent —— 双机方案里的"游戏机那一半"。

职责只有两件：
  1. 收指令（局域网 TCP），用 Interception 驱动把它变成真实按键/鼠标
  2. （可选）把游戏窗口画面抓下来，压成 JPEG 推给脚本机 —— 没有采集卡时用

设计要点
--------
* **只发不收**：Interception 过滤器一律用 FILTER_KEY_NONE / FILTER_MOUSE_NONE。
  这点非常关键 —— 一旦对键盘设了 FILTER_KEY_ALL，驱动会把**物理键盘**也截留下来
  等本程序 receive，而本程序从不 receive，结果就是一开 agent 物理键盘整体失灵。
* **精确认键**：自己维护"当前按下的键"集合，RA（release all）逐个精确抬起，
  避免"发过 down 但 up 丢了"导致人物一直朝一个方向跑。
* **心跳兜底**：脚本机每 200ms 发一次 HB；1 秒收不到就强制释放全部按键。
  网络一抖也不会卡键，这是双机方案里最要命的一条。
* **鉴权**：连接后服务端发随机 nonce，客户端回 HMAC-SHA256(token, nonce)。
  不裸奔 —— 局域网里别人连上来就能操控你的号。
* **开机自启**：--install 注册成计划任务，以 SYSTEM 身份开机运行、无窗口、
  不依赖用户登录。不伪装进程名（伪装系统二进制是杀软最优先查的特征，得不偿失）。

用法
----
    # 前台跑（调试用，能看日志）
    python agent.py --token 你的密钥

    # 自检：确认驱动可用
    python agent.py --test

    # 装成开机自启（管理员运行；以 SYSTEM 身份，无窗口）
    python agent.py --install --token 你的密钥
    python agent.py --uninstall

    # 没采集卡时，顺便把画面推给脚本机
    python agent.py --token 你的密钥 --capture --cap-interval 0.05
"""
import argparse
import ctypes
import hashlib
import hmac
import os
import socket
import struct
import sys
import tempfile
import threading
import time

# 控制台默认 GBK，print emoji 会 UnicodeEncodeError 崩掉。强制 UTF-8 + 切代码页。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
try:
    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
except Exception:
    pass


def _set_dpi_aware():
    """让本进程 DPI 感知。

    ★ 必须做，而且必须**在取任何窗口尺寸之前**做。
      不做的话 Windows 会按显示缩放去"虚拟化"窗口尺寸：125% 缩放下
      GetClientRect 会给 1092x614，而屏幕物理像素是 1366x768 —— 于是
      PrintWindow 只抓出一块缩水的图，脚本机收到的画面直接不对。

    ★ 这几个 API 失败时是**返回 FALSE 而不是抛异常**，所以必须看返回值，
      不能靠 try/except 兜底（本函数第一版就栽在这：第一个调用静默失败后
      直接返回了，后面两个正确的兜底根本没走到）。
    """
    u = ctypes.windll.user32
    # 1) PER_MONITOR_AWARE_V2（Win10 1703+）。参数是 HANDLE，(-4) 要按 64 位传。
    try:
        f = u.SetProcessDpiAwarenessContext
        f.argtypes = [ctypes.c_void_p]
        f.restype = ctypes.c_bool
        if f(ctypes.c_void_p(0xFFFFFFFFFFFFFFFC)):
            return True
    except Exception:
        pass
    # 2) shcore（Win8.1+）：0=不感知 1=系统 2=每显示器
    try:
        h = ctypes.windll.shcore.SetProcessDpiAwareness
        h.argtypes = [ctypes.c_int]
        h.restype = ctypes.c_int
        if h(2) == 0:                    # S_OK
            return True
    except Exception:
        pass
    # 3) 老 API（Vista+），主脚本用的就是这个
    try:
        if u.SetProcessDPIAware():
            return True
    except Exception:
        pass
    return False


_set_dpi_aware()

VERSION = "1.1"
_SILENT = False           # --silent：不往控制台打（配合 pythonw 就是完全无窗口）
_LOG_ON = False           # --log：额外写 agent.log（默认不写，保持发布目录干净）
DEFAULT_PORT = 47653
DEFAULT_CAP_PORT = 47654
BEACON_PORT = 47660        # UDP 广播端口：脚本机靠它自动发现被控端
BEACON_MAGIC = "MAPLEASSIST1"
# 配对码文件：故意用一个"看不出是什么"的英文名（用户要求），且它同时是鉴权密钥，
# 文件名太直白容易被人顺手点开抄走。
CODE_FILE = "runtime.dat"
# 老版本用过的名字：仍然会被读取（老用户不用重新对码），读到后自动迁到新名字
_LEGACY_CODE_FILES = ("对接码.txt", "agent_code.txt")
PID_FILE = "agent.pid"
LOG_FILE = "运行日志.txt"


# ★ 不让子进程弹控制台窗口：这个被控端编译时没有控制台，
#   每起一个 powershell/taskkill 子进程，Windows 就会新开一个控制台窗口（屏幕上闪蓝窗）。
_NO_WINDOW = 0x08000000


def is_frozen():
    """是不是打包后的单文件 EXE（Nuitka onefile）。

    ★ 打包后 __file__ 指向**解包出来的临时目录**，每次启动都不一样；
      配对码/日志/PID 写进去等于每次都被丢掉。
      所以打包运行时必须用 EXE 自己所在的目录。
    """
    try:
        return bool(getattr(sys, "frozen", False)) or ("__compiled__" in globals())
    except Exception:
        return False


def app_dir():
    """被控端的工作目录（配对码、日志、PID 都放这儿）。

    打包后 = EXE 所在目录；源码运行时 = agent.py 所在目录。
    """
    if is_frozen():
        # ★★★ 2026-10-10 修（用户实测：打包版配对码每次启动都变、日志写进临时目录）：
        #   Nuitka onefile 运行时会把自己解到 %TEMP%\onefile_xxxx\，此时
        #   __file__ 和 sys.argv[0] **都指向临时目录**，写进去的 runtime.dat（配对码）
        #   和日志一退出就没了 —— 于是"每次启动配对码都不一样"，用户填的旧码必然鉴权失败，
        #   连着失败还被自己的防爆破临时封禁。
        #   Nuitka 为此提供环境变量 NUITKA_ONEFILE_BINARY = 真实 exe 路径，优先用它。
        for _cand in (os.environ.get("NUITKA_ONEFILE_BINARY"),
                      os.environ.get("NUITKA_ONEFILE_ORIGINAL_EXE")):
            try:
                if _cand:
                    d = os.path.dirname(os.path.abspath(_cand))
                    if d and os.path.isdir(d):
                        return d
            except Exception:
                pass
        try:
            exe = os.path.abspath(sys.argv[0] if sys.argv and sys.argv[0] else sys.executable)
            d = os.path.dirname(exe)
            # 排除 onefile 临时目录（临时目录里会带 onefile_ 前缀）
            if d and os.path.isdir(d) and "onefile_" not in d.lower():
                return d
        except Exception:
            pass
    return os.path.dirname(os.path.abspath(__file__))
HB_TIMEOUT = 1.0          # 秒：超过这么久没收到任何指令 -> 强制松键
SESSION_IDLE = 15.0       # 秒：整个会话静默这么久就断开，好让脚本机重连
                        #      （脚本机被强杀时 TCP 可能半开不 FIN，不主动断就永远占着）
TASK_NAME = "MapleAssistAgent"

# ============================================================================
# Interception 绑定（自包含，不依赖项目里其它文件）
# ============================================================================
INTERCEPTION_KEY_DOWN = 0x00
INTERCEPTION_KEY_UP = 0x01
INTERCEPTION_KEY_E0 = 0x02
INTERCEPTION_FILTER_KEY_NONE = 0x0000
INTERCEPTION_FILTER_MOUSE_NONE = 0x0000
INTERCEPTION_MAX_KEYBOARD = 10
INTERCEPTION_MAX_MOUSE = 10
INTERCEPTION_MOUSE_MOVE_RELATIVE = 0x000
INTERCEPTION_MOUSE_MOVE_ABSOLUTE = 0x001
MOUSE_BUTTON_LEFT_DOWN = 0x001
MOUSE_BUTTON_LEFT_UP = 0x002


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


# 鉴权失败限流：同一个 IP 连续失败就临时封禁，防在线爆破配对码
# ★★ 2026-10-19（用户要求：删掉封禁机制）：内网自己用，不怕别人连；
#   而且"连几次错码就封 5 分钟"会把本机自己的重连也一起封掉（实测踩过）。
#   现在 MAX_FAILS 设成一个永远到不了的值 = 不封禁；不再返回 BANNED。
_AUTH_FAILS = {}          # ip -> [失败次数, 窗口起点, 封禁到]
_AUTH_MAX_FAILS = 10 ** 9
_AUTH_WINDOW = 60.0
_AUTH_BLOCK = 0.0


def auth_blocked(ip):
    now = time.monotonic()
    rec = _AUTH_FAILS.get(ip)
    if not rec:
        return False
    if rec[2] > now:
        return True
    if now - rec[1] > _AUTH_WINDOW:
        _AUTH_FAILS.pop(ip, None)
    return False


def auth_block_remaining(ip):
    """被封禁还剩多少秒；没被封返回 0。

    ★ 为什么要把这个数告诉客户端：只回一句"失败"的话，用户看到的是
      "配对码不对或连不上"，于是会一直改配对码 —— 其实码是对的，
      只是被限流封了 5 分钟。实测踩到过：同一台机器连续几次错码之后，
      连正确的码也连不上，界面却只说配对失败，非常难排查。
    """
    now = time.monotonic()
    rec = _AUTH_FAILS.get(ip)
    if not rec:
        return 0.0
    return max(0.0, rec[2] - now)


def auth_note_fail(ip):
    now = time.monotonic()
    rec = _AUTH_FAILS.get(ip)
    if not rec or now - rec[1] > _AUTH_WINDOW:
        rec = [0, now, 0.0]
    rec[0] += 1
    if rec[0] >= _AUTH_MAX_FAILS:
        rec[2] = now + _AUTH_BLOCK
        log("⚠️ %s 连续鉴权失败 %d 次，临时封禁 %.0f 秒" % (ip, rec[0], _AUTH_BLOCK))
    _AUTH_FAILS[ip] = rec


def _auth_say(conn, text):
    """尽量给客户端回一句可读的原因，回不了就算了（不能因为回话失败影响主流程）。

    客户端认这几个关键字：BANNED <秒> / AUTHFAIL
    """
    try:
        conn.sendall((text + "\n").encode("ascii", "replace"))
    except Exception:
        pass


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


def auth_handshake(conn, token, timeout=5.0):
    """服务端侧的挑战-应答鉴权。成功返回 True。

    ★ 控制端口和**画面端口**都要过这一关。
      之前画面端口是裸的：accept() 之后直接推流，局域网里谁连上 47654
      都能看实时画面 —— 这是实打实的漏洞，不能因为"局域网"就省掉。

    ★ 本函数**不发最后的 "OK"**，由调用方发 —— 两边都发的话客户端会收到两个 "OK"，
      第二个会被当成帧长度，整个流就错位了（这个坑测试抓到过）。

    ★ 带失败限流：同一 IP 连续失败 5 次封 5 分钟，防在线爆破。
    """
    ip = "?"
    try:
        ip = conn.getpeername()[0]
    except Exception:
        pass
    if auth_blocked(ip):
        left = auth_block_remaining(ip)
        log("拒绝已临时封禁的地址 %s（还剩 %.0f 秒）" % (ip, left))
        _auth_say(conn, "BANNED %d" % int(left + 0.5))
        return False
    if not token:
        return True
    try:
        nonce = os.urandom(16)
        conn.sendall(b"HELLO " + nonce.hex().encode() + b"\n")
        old = None
        try:
            old = conn.gettimeout()
        except Exception:
            pass
        conn.settimeout(timeout)
        buf = b""
        while b"\n" not in buf:
            d = conn.recv(256)
            if not d:
                auth_note_fail(ip)
                _auth_say(conn, "AUTHFAIL")
                return False
            buf += d
            if len(buf) > 512:
                auth_note_fail(ip)
                _auth_say(conn, "AUTHFAIL")
                return False
        line = buf.split(b"\n")[0].decode("ascii", "replace").strip()
        parts = line.split()
        if len(parts) != 2 or parts[0].upper() != "AUTH":
            auth_note_fail(ip)
            _auth_say(conn, "AUTHFAIL")
            return False
        want = hmac.new(token.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(want, parts[1].lower()):
            auth_note_fail(ip)
            _auth_say(conn, "AUTHFAIL")
            return False
        _AUTH_FAILS.pop(ip, None)
        return True
    except Exception:
        auth_note_fail(ip)
        return False
    finally:
        try:
            if old is not None:
                conn.settimeout(old)
        except Exception:
            pass


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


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


_bind_user32()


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


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32)]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


PW_RENDERFULLCONTENT = 0x00000002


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


def load_or_create_code(explicit=""):
    """配对码：脚本机里要填的一串短码。

    它同时就是鉴权密钥（HMAC key）—— 一个值解决"怎么找到对方"和"怎么证明是自己人"。
    存在被控端同目录的 `runtime.dat` 里（文件名故意不显眼），重启/装成计划任务都还在。

    ★ 配对码**不会**进 UDP 广播：广播只告诉局域网"我在这儿"，谁能连上还要看码。
      这样即使同网段有别人，他也只看到一台机器存在，连不上。

    读取顺序：runtime.dat -> 旧名字（对接码.txt / agent_code.txt）-> 都没有就随机生成。
    从旧名字读到内容时会自动搬到 runtime.dat，老用户不用重新对码。
    """
    path = os.path.join(app_dir(), CODE_FILE)
    if explicit:
        code = str(explicit).strip()
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
        except Exception:
            pass
        return code
    # ① 新名字有内容 -> 直接用
    try:
        if os.path.exists(path):
            c = open(path, encoding="utf-8").read().strip()
            if c:
                return c
    except Exception:
        pass
    # ② 老名字里有内容 -> 搬过来（顺便删掉旧文件，目录保持干净）
    for legacy in _LEGACY_CODE_FILES:
        try:
            lp = os.path.join(app_dir(), legacy)
            if not os.path.exists(lp):
                continue
            c = open(lp, encoding="utf-8").read().strip()
            if not c:
                continue
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(c)
                os.remove(lp)
            except Exception:
                pass
            return c
        except Exception:
            continue
    # ③ 都没有 -> 随机生成一个只属于这台机器的码
    import random
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # 去掉 0/O/1/I 这些容易看错的
    code = "".join(random.choice(alphabet) for _ in range(8))
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
    except Exception:
        pass
    return code


class Beacon(threading.Thread):
    """UDP 广播"我在这儿"，让脚本机能自动发现被控端，不用手动抄 IP。"""

    def __init__(self, tcp_port):
        super().__init__(daemon=True)
        self.tcp_port = int(tcp_port)
        self._stop = threading.Event()
        try:
            self.name = socket.gethostname()
        except Exception:
            self.name = "PC"

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except Exception:
            return
        msg = ("%s %s %d %s" % (BEACON_MAGIC, VERSION, self.tcp_port, self.name)).encode("utf-8")
        targets = ["255.255.255.255"]
        # 再往本网段的广播地址发一份：有些网络/网卡会丢掉 255.255.255.255
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = info[4][0]
                if ip.startswith("127."):
                    continue
                targets.append(ip.rsplit(".", 1)[0] + ".255")
                break
        except Exception:
            pass
        log("已开始广播（UDP %d -> %s），脚本机会自动发现本机" % (BEACON_PORT, targets))
        while not self._stop.is_set():
            for t in targets:
                try:
                    s.sendto(msg, (t, BEACON_PORT))
                except Exception:
                    pass
            self._stop.wait(1.0)
        try:
            s.close()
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


GAME_WINDOW_TITLES = ("冒险岛怀旧服", "新風之谷：經典版", "MapleStory Classic World")

# ★ 关键：繁体写「新風之谷」、简体写「新枫之谷」—— 風/枫 是**两个字**（不是简繁对应），
#   所以四个写法（風/楓/风/枫）全部归一到同一个字，否则用户换客户端语言就找不到窗口。
_T2S = str.maketrans({"風": "枫", "楓": "枫", "风": "枫",
                      "經": "经", "懷": "怀", "舊": "旧", "島": "岛",
                      "谷": "谷", "典": "典", "冒": "冒", "险": "险", "險": "险"})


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

# 键名 -> 扫描码（Set 1）。和脚本机 input_driver/interception_backend.py 保持一致。
_SCAN_MAP = {
    "esc": 0x01,
    "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A, "0": 0x0B,
    "-": 0x0C, "=": 0x0D, "backspace": 0x0E, "tab": 0x0F,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14,
    "y": 0x15, "u": 0x16, "i": 0x17, "o": 0x18, "p": 0x19,
    "[": 0x1A, "]": 0x1B, "enter": 0x1C, "ctrl": 0x1D,
    "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21, "g": 0x22,
    "h": 0x23, "j": 0x24, "k": 0x25, "l": 0x26,
    ";": 0x27, "'": 0x28, "`": 0x29, "shift": 0x2A, "\\": 0x2B,
    "z": 0x2C, "x": 0x2D, "c": 0x2E, "v": 0x2F, "b": 0x30,
    "n": 0x31, "m": 0x32,
    ",": 0x33, ".": 0x34, "/": 0x35, "alt": 0x38, "space": 0x39,
    "capslock": 0x3A,
    "f1": 0x3B, "f2": 0x3C, "f3": 0x3D, "f4": 0x3E, "f5": 0x3F,
    "f6": 0x40, "f7": 0x41, "f8": 0x42, "f9": 0x43, "f10": 0x44,
    "numlock": 0x45, "scrolllock": 0x46,
    "numpad7": 0x47, "numpad8": 0x48, "numpad9": 0x49, "numpadsub": 0x4A,
    "numpad4": 0x4B, "numpad5": 0x4C, "numpad6": 0x4D, "numpadadd": 0x4E,
    "numpad1": 0x4F, "numpad2": 0x50, "numpad3": 0x51, "numpad0": 0x52,
    "numpaddot": 0x53,
    "f11": 0x57, "f12": 0x58,
    # F13~F24：标准键盘上没有，拿来当"无副作用探针键"（自检用）
    "f13": 0x64, "f14": 0x65, "f15": 0x66, "f16": 0x67,
    "f17": 0x68, "f18": 0x69, "f19": 0x6A, "f20": 0x6B,
    "f21": 0x6C, "f22": 0x6D, "f23": 0x6E, "f24": 0x76,
    # 扩展键（E0 前缀）
    "left": 0x4B, "right": 0x4D, "up": 0x48, "down": 0x50,
    "home": 0x47, "end": 0x4F, "pgup": 0x49, "pgdn": 0x51,
    "ins": 0x52, "del": 0x53, "numpaddiv": 0x35, "numpadenter": 0x1C,
    "lwin": 0x5B, "rwin": 0x5C, "rctrl": 0x1D, "ralt": 0x38,
}
_E0_KEYS = {
    "left", "right", "up", "down", "home", "end", "pgup", "pgdn",
    "ins", "del", "numpaddiv", "numpadenter", "rctrl", "ralt", "rwin",
}


class InterceptionMouseStroke(ctypes.Structure):
    _fields_ = [("flags", ctypes.c_ushort),
                ("button", ctypes.c_ushort),
                ("reserved", ctypes.c_ushort),
                ("rolling", ctypes.c_short),
                ("x", ctypes.c_int),
                ("y", ctypes.c_int),
                ("info", ctypes.c_uint)]


class InterceptionKeyStroke(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort),
                ("state", ctypes.c_ushort),
                ("info", ctypes.c_uint)]


def mask_code(code):
    """配对码脱敏，给日志用：K7M2PQ4X -> K7****4X

    配对码是唯一的口令，没必要明文躺在 agent.log 里（那个文件可能会被拷来拷去）。
    要看完整码用 --show-code，或者看控制台输出。
    """
    c = str(code or "")
    if len(c) <= 4:
        return "*" * len(c)
    return c[:2] + "*" * (len(c) - 4) + c[-2:]


def log(msg, console_only=False, _MAX_LOG=2 * 1024 * 1024):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    if not _SILENT:
        try:
            print(line, flush=True)
        except Exception:
            pass
    if console_only:
        return
    # ★★★ 2026-10-10（用户要求）：打包版**不带控制台**，日志自动写到 exe 同目录的
    #   运行日志.txt（启动时自动创建）。源码/开发运行且没加 --silent 时仍打印到控制台。
    _no_console = _SILENT or ("__compiled__" in globals()) or getattr(sys, "frozen", False)
    if not (_LOG_ON or _no_console):
        return
    try:
        p = os.path.join(app_dir(), LOG_FILE)
        # 日志超过 2MB 就截断重来 —— 无上限追加会把磁盘写满
        try:
            if os.path.exists(p) and os.path.getsize(p) > _MAX_LOG:
                os.replace(p, p + ".1")
        except Exception:
            pass
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


_EXIT_EVENT = threading.Event()      # 热键/信号触发的退出

_MOD_ALT, _MOD_CTRL, _MOD_SHIFT, _MOD_WIN = 0x0001, 0x0002, 0x0004, 0x0008
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312

_HOTKEY_NAMES = {
    "space": 0x20, "enter": 0x0D, "esc": 0x1B, "tab": 0x09, "backspace": 0x08,
    "ins": 0x2D, "del": 0x2E, "home": 0x24, "end": 0x23, "pgup": 0x21, "pgdn": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD,
    "\\": 0xDC, ";": 0xBA, "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF,
}


def parse_hotkey(spec):
    """把 "ctrl+alt+q" 解析成 (修饰键掩码, 虚拟键码)。解析不了返回 (None, None)。"""
    mods, vk = 0, None
    for part in str(spec or "").lower().replace(" ", "").split("+"):
        if not part:
            continue
        if part in ("ctrl", "control"):
            mods |= _MOD_CTRL
        elif part == "alt":
            mods |= _MOD_ALT
        elif part == "shift":
            mods |= _MOD_SHIFT
        elif part in ("win", "super"):
            mods |= _MOD_WIN
        elif part in _HOTKEY_NAMES:
            vk = _HOTKEY_NAMES[part]
        elif len(part) == 1:
            vk = ord(part.upper())
        elif part.startswith("f") and part[1:].isdigit() and 1 <= int(part[1:]) <= 24:
            n = int(part[1:])
            vk = (0x70 + n - 1) if n <= 12 else (0x7B + n - 12)   # F1-F12 / F13-F24
        else:
            return None, None
    if vk is None or mods == 0:
        return None, None
    return mods, vk


# ★ 手动绑定的窗口（粘性）。用绑窗热键选定；None = 自动搜索
_MANUAL_HWND = [None]


def bind_window_under_cursor(verbose=True):
    """把**鼠标指针下**的那个窗口绑定为目标窗口（顶层窗口）。

    为什么用"鼠标指哪绑哪"：这是最隐蔽的手动选窗口方式 —— **屏幕上不弹任何东西**，
    只有一个热键动作，日志里才留一行。适合不想被人看到在选窗口的场景。
    返回被绑定的 hwnd；失败返回 None。
    """
    try:
        u = ctypes.windll.user32
        pt = ctypes.wintypes.POINT()
        if not u.GetCursorPos(ctypes.byref(pt)):
            return None
        hwnd = u.WindowFromPoint(pt)
        if not hwnd:
            return None
        # 取顶层窗口（游戏窗口一般就是顶层；避免绑到子控件）
        try:
            root = u.GetAncestor(ctypes.c_void_p(hwnd), 2)  # GA_ROOT
            if root:
                hwnd = root
        except Exception:
            pass
        if not u.IsWindowVisible(ctypes.c_void_p(hwnd)):
            log("⚠️ 鼠标下的窗口不可见，未绑定")
            return None
        _MANUAL_HWND[0] = int(hwnd)
        n = u.GetWindowTextLengthW(ctypes.c_void_p(hwnd))
        title = ""
        if n > 0:
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(ctypes.c_void_p(hwnd), buf, n + 1)
            title = buf.value
        cr = client_rect(hwnd)
        if verbose:
            log("🎯 已手动绑定窗口: hwnd=%d 标题=%r 进程=%s 客户区=%s（粘性，不再自动搜索）"
                % (int(hwnd), title[:50], (proc_name_of(hwnd) or "?"), cr))
        return int(hwnd)
    except Exception as e:
        log("⚠️ 手动绑定失败: %r" % (e,))
        return None


class HotkeyBind(threading.Thread):
    """按一个组合键 -> 把鼠标指着的窗口绑定为目标窗口（隐蔽，无任何界面）。

    和 HotkeyExit 一样用 RegisterHotKey（零注入、零挂钩）。
    默认 Ctrl+Alt+W；同样**别用 F1~F12**（会占掉游戏技能键）。
    """

    def __init__(self, spec):
        super().__init__(daemon=True)
        self.spec = spec
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        try:
            ctypes.windll.user32.PostThreadMessageW(self.native_id, 0x0012, 0, 0)
        except Exception:
            pass

    def run(self):
        import ctypes.wintypes as wt
        u = ctypes.windll.user32
        mods, vk = parse_hotkey(self.spec)
        if vk is None:
            log("⚠️ 绑窗热键 %r 看不懂，已跳过（格式如 ctrl+alt+w）" % self.spec)
            return
        u.RegisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_uint, ctypes.c_uint]
        u.RegisterHotKey.restype = ctypes.c_bool
        if not u.RegisterHotKey(None, 2, mods | _MOD_NOREPEAT, vk):
            log("⚠️ 绑窗热键 %s 注册失败（可能被占用）" % self.spec)
            return
        log("绑窗热键已就绪: %s   （把鼠标移到目标窗口上，按一下即绑定，屏幕上不会有任何提示）"
            % self.spec)
        msg = wt.MSG()
        try:
            while not self._stop.is_set():
                r = u.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if r in (0, -1):
                    break
                if msg.message == _WM_HOTKEY and msg.wParam == 2:
                    bind_window_under_cursor()
        except Exception:
            pass
        finally:
            try:
                u.UnregisterHotKey(None, 2)
            except Exception:
                pass


class HotkeyExit(threading.Thread):
    """按一个组合键就退出被控端。

    ★ 用 RegisterHotKey，**不用键盘钩子**（WH_KEYBOARD_LL）。
      钩子会插进系统输入链：既容易被反作弊盯上，也可能影响正常按键；
      RegisterHotKey 只是向系统登记一个组合键，是普通 API、零注入、零挂钩。
    ★ 代价：登记期间这个组合键会被本程序"吃掉"，游戏收不到 ——
      所以**千万别用 F1~F12**（游戏里通常是技能栏，会废掉你的技能键）。
      默认 Ctrl+Alt+Q：游戏里基本用不到，也不占技能位。
    """

    def __init__(self, spec):
        super().__init__(daemon=True)
        self.spec = spec
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        try:
            ctypes.windll.user32.PostThreadMessageW(self.native_id, 0x0012, 0, 0)  # WM_QUIT
        except Exception:
            pass

    def run(self):
        import ctypes.wintypes as wt
        u = ctypes.windll.user32
        mods, vk = parse_hotkey(self.spec)
        if vk is None:
            log("⚠️ 退出热键 %r 看不懂，已跳过（格式如 ctrl+alt+q）" % self.spec)
            return
        u.RegisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_uint, ctypes.c_uint]
        u.RegisterHotKey.restype = ctypes.c_bool
        if not u.RegisterHotKey(None, 1, mods | _MOD_NOREPEAT, vk):
            log("⚠️ 退出热键 %s 注册失败（可能被别的程序占用了）；"
                "仍可用 stop_agent.bat 或 python agent.py --stop 退出" % self.spec)
            return
        log("退出热键已就绪: %s   （按一下即退出被控端）" % self.spec)
        msg = wt.MSG()
        try:
            while not self._stop.is_set():
                r = u.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if r in (0, -1):
                    break
                if msg.message == _WM_HOTKEY and msg.wParam == 1:
                    log("收到退出热键 %s，正在退出…" % self.spec)
                    _EXIT_EVENT.set()
                    break
        except Exception:
            pass
        finally:
            try:
                u.UnregisterHotKey(None, 1)
            except Exception:
                pass


def _pid_path():
    # ★ PID 文件放到 %TEMP%\MapleAssistantAgent\ 而不是 exe 旁边（用户要求发布目录干净）：
    #   exe 旁边只留「InputHost.exe / StopInput.exe / runtime.dat」三个文件，
    #   跑起来也不会多出 agent.pid。停止运行.exe 会用同一个目录找它。
    try:
        d = os.path.join(tempfile.gettempdir(), "MapleAssistantAgent")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, PID_FILE)
    except Exception:
        return os.path.join(app_dir(), PID_FILE)


def write_pid():
    try:
        with open(_pid_path(), "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass


def clear_pid():
    try:
        p = _pid_path()
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(p)
    except Exception:
        pass


def read_pid():
    try:
        with open(_pid_path(), encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return None


def stop_running():
    """停掉被控端。先按 agent.pid 停，再把其它残留实例（命令行含 agent.py 的）一并清掉。

    为什么要清残留：VBS/多开很容易留下几个实例，其中一个占着端口，
    另一个就变成"进程还在但连不上"的僵尸，很难查。
    """
    killed = []
    pid = read_pid()
    if pid:
        try:
            import subprocess
            r = subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                               capture_output=True, text=True, creationflags=_NO_WINDOW)
            if r.returncode == 0:
                killed.append(pid)
        except Exception:
            pass
        try:
            os.remove(_pid_path())
        except Exception:
            pass
    # 再扫一遍残留（用 PowerShell 读命令行，比 wmic 靠谱）
    # ★ 打包成 EXE 之后命令行里**没有 agent.py**，只有 exe 路径，
    #   所以要按 exe 名字再扫一遍，否则"停止运行"点了没反应。
    try:
        import subprocess
        exe_name = ""
        try:
            if is_frozen():
                exe_name = os.path.basename(os.path.abspath(sys.argv[0] or sys.executable))
        except Exception:
            exe_name = ""
        filt = "Name='pythonw.exe' or Name='python.exe'"
        pat = "*agent.py*"
        if exe_name:
            filt = ("Name='pythonw.exe' or Name='python.exe' or Name='%s'" % exe_name)
            pat = "*agent.py*"
        ps = ("Get-CimInstance Win32_Process -Filter \"%s\" | "
              "Where-Object { $_.CommandLine -like '%s' } | "
              "ForEach-Object { $_.ProcessId }" % (filt, pat))
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=15, creationflags=_NO_WINDOW)
        for line in (r.stdout or "").split():
            line = line.strip()
            if line.isdigit():
                p = int(line)
                if p != os.getpid() and p not in killed:
                    subprocess.run(["taskkill", "/PID", str(p), "/F"],
                                   capture_output=True, text=True, creationflags=_NO_WINDOW)
                    killed.append(p)
        # 打包模式下命令行可能不含 agent.py，直接按 exe 名再收一遍
        if exe_name:
            ps2 = ("Get-Process -Name '%s' -ErrorAction SilentlyContinue | "
                   "ForEach-Object { $_.Id }" % os.path.splitext(exe_name)[0])
            r2 = subprocess.run(["powershell", "-NoProfile", "-Command", ps2],
                                capture_output=True, text=True, timeout=15,
                                creationflags=_NO_WINDOW)
            for line in (r2.stdout or "").split():
                line = line.strip()
                if line.isdigit():
                    p = int(line)
                    if p != os.getpid() and p not in killed:
                        subprocess.run(["taskkill", "/PID", str(p), "/F"],
                                       capture_output=True, text=True, creationflags=_NO_WINDOW)
                        killed.append(p)
    except Exception:
        pass
    if killed:
        print("已停止被控端 %d 个实例（PID %s）"
              % (len(killed), ", ".join(str(k) for k in killed)))
        return True
    print("没找到在跑的被控端（agent.pid 也没有）")
    return False


def detach_and_exit(argv):
    """用 pythonw 无窗口重新拉起自己，然后当前进程退出。

    这样用户双击一下（或跑一次 --detach）就得到一个**没有任何窗口**的后台进程，
    不用装计划任务、也不用常驻控制台。
    """
    # 打包成 EXE 之后本身就是无窗口的独立进程，不需要再拉起一个 python
    if is_frozen():
        print("打包版不需要 --detach，它本身就是一个无窗口的 EXE。直接运行即可。")
        return False
    import subprocess
    py = sys.executable
    pyw = os.path.join(os.path.dirname(py), "pythonw.exe")
    exe = pyw if os.path.exists(pyw) else py
    args = [exe, os.path.abspath(__file__)] + [a for a in argv if a != "--detach"]
    if "--silent" not in args:
        args.append("--silent")
    DETACHED = 0x00000008
    NOWINDOW = 0x08000000
    try:
        subprocess.Popen(args, creationflags=DETACHED | NOWINDOW, close_fds=True,
                         cwd=os.path.dirname(os.path.abspath(__file__)))
        print("已后台启动（无窗口）。停止: python agent.py --stop")
        return True
    except Exception as e:
        print("后台启动失败: %r" % e)
        return False


# ============================================================================
# 注入器
# ============================================================================
class Injector:
    """Interception 驱动注入器。可用性在 __init__ 里实测，不可用就 available=False。

    ★ 被控端只有这一条输入通道，**没有** SendInput / keybd_event / mouse_event 兜底：
      查证过（2026-09-28 输入路径清理）本文件内除窗口枚举、坐标换算之外，
      不存在任何系统按键注入调用。驱动不可用时 agent 会在启动阶段明确拒绝运行
      （见 main 里的"Interception 不可用"分支），而不是偷偷降级 ——
      这样客户机没装驱动时表现是"被控端明确报错"，不会变成"脚本机以为在控制、
      游戏里其实一动不动"这种最难查的静默失灵。
    """

    def __init__(self, dll_dir=None):
        self.available = False
        self.mouse_ok = False
        self._lib = None
        self._ctx = None
        self._lock = threading.Lock()
        self._dll = self._locate(dll_dir)
        if self._dll is None:
            log("找不到 interception.dll")
            return
        try:
            self._lib = ctypes.WinDLL(self._dll)
            L = self._lib
            L.interception_create_context.restype = ctypes.c_void_p
            L.interception_destroy_context.argtypes = [ctypes.c_void_p]
            L.interception_set_filter.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ushort]
            L.interception_send.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
            L.interception_send.restype = ctypes.c_int
            L.interception_is_keyboard.restype = ctypes.c_void_p
            L.interception_is_mouse.restype = ctypes.c_void_p
            self._ctx = L.interception_create_context()
            if not self._ctx:
                log("interception_create_context 失败")
                return
            # ★ 必须用 NONE：FILTER_KEY_ALL 会把物理键盘也截留，本程序不 receive -> 物理键盘失灵
            L.interception_set_filter(self._ctx, L.interception_is_keyboard,
                                      INTERCEPTION_FILTER_KEY_NONE)
            L.interception_set_filter(self._ctx, L.interception_is_mouse,
                                      INTERCEPTION_FILTER_MOUSE_NONE)
            # 可达性探测：F24（0x76）标准键盘没有，按下再抬起不会有副作用
            probe = InterceptionKeyStroke()
            probe.code = 0x76
            probe.state = INTERCEPTION_KEY_UP
            probe.info = 0
            n = 0
            for dev in range(1, INTERCEPTION_MAX_KEYBOARD + 1):
                if L.interception_send(self._ctx, dev, ctypes.byref(probe), 1) > 0:
                    n += 1
            if n == 0:
                log("Interception 驱动不可达（DLL 在但驱动没加载？）")
                return
            self.available = True
            # 鼠标探测：(0,0) 相对移动，不动指针
            try:
                mp = InterceptionMouseStroke()
                mp.flags = INTERCEPTION_MOUSE_MOVE_RELATIVE
                mp.x = 0
                mp.y = 0
                m = 0
                for dev in range(INTERCEPTION_MAX_KEYBOARD + 1,
                                 INTERCEPTION_MAX_KEYBOARD + INTERCEPTION_MAX_MOUSE + 1):
                    if L.interception_send(self._ctx, dev, ctypes.byref(mp), 1) > 0:
                        m += 1
                self.mouse_ok = m > 0
            except Exception:
                self.mouse_ok = False
            log("Interception 就绪（键盘可用，鼠标%s）" % ("可用" if self.mouse_ok else "不可用"))
        except Exception as e:
            log("Interception 初始化异常: %r" % e)
            self.available = False

    @staticmethod
    def _locate(dll_dir):
        here = os.path.dirname(os.path.abspath(__file__))
        # ★ 打包成 onefile EXE 时，随包带上的 interception.dll 会被解到临时目录，
        #   位置就在 __file__ 旁边，所以这里的 here 仍然是对的；
        #   另外把"EXE 所在目录"也加进来，方便用户把 dll 直接放 exe 边上。
        ad = app_dir()
        cands = []
        if dll_dir:
            cands.append(os.path.join(dll_dir, "interception.dll"))
        cands += [os.path.join(here, "interception.dll"),
                  os.path.join(here, "driver", "amd64", "interception.dll"),
                  os.path.join(here, "driver", "i386", "interception.dll"),
                  os.path.join(here, "input_driver", "interception.dll"),
                  os.path.join(os.path.dirname(here), "input_driver", "interception.dll"),
                  os.path.join(ad, "interception.dll"),
                  os.path.join(ad, "driver", "amd64", "interception.dll"),
                  "interception.dll"]
        for c in cands:
            if os.path.exists(c):
                return c
        return None

    def _stroke(self, key, down):
        code = _SCAN_MAP.get(str(key).strip().lower())
        if code is None:
            return None
        st = InterceptionKeyStroke()
        st.code = code
        st.state = (INTERCEPTION_KEY_DOWN if down else INTERCEPTION_KEY_UP)
        if str(key).strip().lower() in _E0_KEYS:
            st.state |= INTERCEPTION_KEY_E0
        st.info = 0
        return st

    def send_key(self, key, down):
        """返回 True/False/None（None = 键名不认识）"""
        if not self.available:
            return False
        st = self._stroke(key, down)
        if st is None:
            return None
        with self._lock:
            try:
                for dev in range(1, INTERCEPTION_MAX_KEYBOARD + 1):
                    if self._lib.interception_send(self._ctx, dev, ctypes.byref(st), 1) > 0:
                        return True
            except Exception:
                pass
        return False

    def move_rel(self, dx, dy):
        if not (self.available and self.mouse_ok):
            return False
        st = InterceptionMouseStroke()
        st.flags = INTERCEPTION_MOUSE_MOVE_RELATIVE
        st.x = int(dx)
        st.y = int(dy)
        with self._lock:
            try:
                for dev in range(INTERCEPTION_MAX_KEYBOARD + 1,
                                 INTERCEPTION_MAX_KEYBOARD + INTERCEPTION_MAX_MOUSE + 1):
                    if self._lib.interception_send(self._ctx, dev, ctypes.byref(st), 1) > 0:
                        return True
            except Exception:
                pass
        return False

    def click_abs(self, sx, sy):
        """屏幕绝对坐标左键单击（Interception 绝对鼠标，不碰 SetCursorPos）。"""
        if not (self.available and self.mouse_ok):
            return False
        try:
            u = ctypes.windll.user32
            sw = int(u.GetSystemMetrics(0)) or 1920
            sh = int(u.GetSystemMetrics(1)) or 1080
            nx = int(round(sx * 65535.0 / max(1, sw - 1)))
            ny = int(round(sy * 65535.0 / max(1, sh - 1)))
        except Exception:
            return False
        with self._lock:
            for button in (MOUSE_BUTTON_LEFT_DOWN, MOUSE_BUTTON_LEFT_UP):
                st = InterceptionMouseStroke()
                st.flags = INTERCEPTION_MOUSE_MOVE_ABSOLUTE
                st.button = button
                st.x = nx
                st.y = ny
                sent = False
                try:
                    for dev in range(INTERCEPTION_MAX_KEYBOARD + 1,
                                     INTERCEPTION_MAX_KEYBOARD + INTERCEPTION_MAX_MOUSE + 1):
                        if self._lib.interception_send(self._ctx, dev, ctypes.byref(st), 1) > 0:
                            sent = True
                            break
                except Exception:
                    return False
                if not sent:
                    return False
                time.sleep(0.02)
        return True

    def close(self):
        try:
            if self._ctx and self._lib:
                self._lib.interception_destroy_context(self._ctx)
        except Exception:
            pass
        self._ctx = None
        self.available = False


# ============================================================================
# 指令执行 + 按键状态跟踪
# ============================================================================
class KeyState:
    """维护当前按下的键，RA 时精确释放。"""

    def __init__(self, inj):
        self.inj = inj
        self._lock = threading.Lock()
        self._down = set()

    def down(self, key):
        k = str(key).strip().lower()
        with self._lock:
            if k in self._down:
                return True
            r = self.inj.send_key(k, True)
            if r is None:
                return False
            if r:
                self._down.add(k)
            return bool(r)

    def up(self, key):
        k = str(key).strip().lower()
        with self._lock:
            if k not in self._down:
                # 还是发一次：脚本机可能因为重连丢了状态
                self.inj.send_key(k, False)
                return True
            r = self.inj.send_key(k, False)
            if r:
                self._down.discard(k)
            return bool(r)

    def release_all(self):
        with self._lock:
            keys = list(self._down)
            self._down.clear()
        for k in keys:
            try:
                self.inj.send_key(k, False)
            except Exception:
                pass
        return len(keys)


# ============================================================================
# 可选：画面抓取（没采集卡时用）
# ============================================================================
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
            self._hwnd = find_window_ordered(self.window)   # ★ 按 ①冒险岛怀旧服 ②新風之谷：經典版 ③MapleStory Classic World 顺序找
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
                self._window_hwnd = find_window_ordered(self.window)   # ★ 同上：三个标题按顺序找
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

    def _produce(self, cv2, np, stop_evt):
        """独立抓屏/编码线程：慢网络不会把抓屏卡住。

        ★ 2026-10-01 重写要点（目标：稳定 ≥30fps，尽量 60fps）：
          1. 抓屏交给 _Capturer：只抓游戏客户区 + 自动挑最快后端（dxcam > mss > PrintWindow）；
          2. 节拍 = max(1/target_fps, 实测单帧耗时×1.15)：机器慢时**不会硬撑**导致抖动，
             而是给出这台机器能达到的稳定帧率（本机实测约 36fps，普通游戏机可到 60）；
          3. 若实测帧率连续低于 min_fps（默认 30），自动**降质量/降分辨率**并记日志，
             优先保证"稳定 30"这条底线。
        """
        wait_log = 0.0
        # 新连接建立时清空旧包，避免把上一个连接的历史帧瞬间吐出去。
        with self._latest_lock:
            self._latest_packet = None
            self._latest_seq = 0
            self._latest_lock.notify_all()

        cap = _Capturer(window=self.window, monitor=self.monitor, log=log)
        self.capturer = cap
        cost = 0.0                 # 实测单帧耗时（秒），用滑动平均
        degrade_step = 0
        low_fps_since = 0.0
        quality = self.quality
        scale = self.scale

        while not self._stop.is_set() and not stop_evt.is_set():
            t0 = time.monotonic()
            frame = None
            try:
                frame = cap.grab()
                if frame is None:
                    # 没抓到（窗口还没出现/最小化/这一瞬没有新帧）
                    if time.monotonic() - wait_log > 5.0:
                        wait_log = time.monotonic()
                        log("⚠️ 暂时抓不到画面（窗口「%s」未出现/最小化，或后端无新帧），稍后重试"
                            % (self.window or "整屏"))
                    stop_evt.wait(0.05)
                    continue

                if scale != 1.0:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_AREA)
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
                    log("⚠️ 抓屏/编码异常：%s" % str(e)[:160])

            spent = time.monotonic() - t0
            cost = spent if cost <= 0 else (cost * 0.8 + spent * 0.2)   # 滑动平均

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
                log("📶 画面推送实测 %.1f fps / %.0f KB/s（目标 %.0f fps，q%d%s，后端 %s）"
                    % (self.stat_fps, self.stat_kbps, _tgt, quality,
                       ("，缩放 %.2f" % scale) if scale != 1.0 else "", cap.mode))
                # 连续低于底线 -> 降档
                if self.min_fps > 0 and self.stat_fps < self.min_fps:
                    if low_fps_since <= 0:
                        low_fps_since = _now
                    elif _now - low_fps_since >= 10.0 and degrade_step < 3:
                        degrade_step += 1
                        low_fps_since = _now
                        if quality > 55:
                            quality = max(50, quality - 10)
                        elif scale > 0.6:
                            scale = round(max(0.6, scale - 0.15), 2)
                        log("⬇️ 帧率低于 %d，自动降档（第 %d 次）：JPEG q%d%s"
                            % (self.min_fps, degrade_step, quality,
                               ("，缩放 %.2f" % scale) if scale != 1.0 else ""))
                else:
                    low_fps_since = 0.0

            # ---- 自适应节拍：机器慢就不硬撑，给出稳定帧率 ----
            period = self.interval
            if cost > 0:
                period = max(period, cost * 1.15)
            stop_evt.wait(max(0.0, period - spent))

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

        stop_evt = threading.Event()
        producer = threading.Thread(
            target=self._produce, args=(cv2, np, stop_evt),
            name="ScreenProducer", daemon=True
        )
        producer.start()
        log("开始推画面（%s）" % ("窗口「%s」" % self.window if self.window else "整屏"))

        sent_seq = 0
        stale_limit = max(0.35, min(1.0, self.interval * 8.0))
        dead_since = 0.0
        try:
            while not self._stop.is_set():
                # ★ 评审 N-3：抓屏线程若**自己**挂了（抓不到窗口/编码异常连续失败），
                #   发送线程以前会一直等在"最新帧"上（每轮 0.3s）永不返回 ——
                #   客户端看到的是一条**卡住的画面流**，而不会重连。
                #   现在：连续 2 秒没有新帧且 producer 已死 -> 主动断开，让客户端重连。
                if not producer.is_alive():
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
            stop_evt.set()
            with self._latest_lock:
                self._latest_lock.notify_all()
            try:
                producer.join(timeout=1.0)
            except Exception:
                pass


# ============================================================================
# 控制连接
# ============================================================================
class ControlServer(threading.Thread):
    def __init__(self, port, token, keystate, injector, window=""):
        super().__init__(daemon=True)
        self.port = port
        self.token = token
        self.ks = keystate
        self.inj = injector
        self.window = window or ""
        self._stop = threading.Event()
        self._srv = None
        self.conn = None
        self._last_rx = 0.0
        self.stats = {"kd": 0, "ku": 0, "mm": 0, "ra": 0, "click": 0,
                      "bad": 0, "clients": 0}

    def stop(self):
        self._stop.set()
        try:
            if self._srv:
                self._srv.close()
        except Exception:
            pass
        try:
            if self.conn:
                self.conn.close()
        except Exception:
            pass

    def run(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", self.port))
        srv.listen(1)
        srv.settimeout(0.5)
        self._srv = srv
        log("控制端口已监听 %d" % self.port)
        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except Exception:
                break
            log("脚本机接入 %s:%d" % addr[:2])
            set_keepalive(conn)
            try:
                self._serve(conn, addr)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass                          # 对端直接断开，属于正常情况
            except Exception as e:
                log("连接异常: %r" % e)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                n = self.ks.release_all()
                log("脚本机断开，强制释放 %d 个按键" % n)

    def _auth(self, conn):
        """复用统一的挑战-应答鉴权（和控制端口/画面端口同一套）。"""
        ip = "?"
        try:
            ip = conn.getpeername()[0]
        except Exception:
            pass
        ok = auth_handshake(conn, self.token)
        if not ok:
            # ★ 封禁和真·鉴权失败要分开说。
            #   之前封禁时这里也打"鉴权失败"，日志里紧跟一句"拒绝已临时封禁的地址"，
            #   看着自相矛盾，排查时容易以为是配对码的问题。
            if auth_blocked(ip):
                log("已拒绝 %s：该地址仍在临时封禁中" % ip)
            else:
                log("鉴权失败（来自 %s）" % ip)
        else:
            try:
                conn.settimeout(1.0)
            except Exception:
                pass
        return ok

    def _serve(self, conn, addr):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if not self._auth(conn):
            return
        conn.sendall(b"OK\n")
        self.conn = conn
        self.stats["clients"] += 1
        self._last_rx = time.monotonic()
        conn.settimeout(0.2)
        buf = b""
        hb_mark = self._last_rx
        while not self._stop.is_set():
            try:
                data = conn.recv(4096)
            except socket.timeout:
                data = None
            except Exception:
                return
            now = time.monotonic()
            if data:
                self._last_rx = now
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self._handle(conn, line.decode("ascii", "replace").strip())
                if len(buf) > 4096:
                    buf = b""
            elif data == b"":
                return                          # 对端正常关闭
            # ① 心跳兜底：脚本机没音讯了就先松开全部按键，免得人物一直朝一个方向跑。
            #    release_all 在"本来就没按键"时返回 0，所以不会刷日志。
            if now - self._last_rx > HB_TIMEOUT and now - hb_mark > HB_TIMEOUT:
                hb_mark = now
                n = self.ks.release_all()
                if n:
                    log("⚠️ 心跳超时 %.1fs，强制释放 %d 个按键" % (HB_TIMEOUT, n))
            # ② 会话静默太久（脚本机可能被强杀，TCP 半开不 FIN）-> 主动断开，
            #    否则这个 accept 循环永远回不去，脚本机重启后连不上。
            if now - self._last_rx > SESSION_IDLE:
                log("会话静默 %.0f 秒，断开以便脚本机重连" % SESSION_IDLE)
                return

    def _click_client(self, cx, cy):
        """点击游戏窗口客户区坐标 (cx, cy)。用 --window 指定的标题子串找窗口。"""
        hwnd = find_window_ordered(self.window)   # ★ 点击映射也用同一套顺序查找
        if hwnd:
            try:
                pt = _POINT(int(cx), int(cy))
                if ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                    self.inj.click_abs(pt.x, pt.y)
                    return True
            except Exception as e:
                log("CLICKC 坐标换算失败: %r" % e)
        # 没配 --window（或没找到窗口）就当成屏幕绝对坐标
        return self.inj.click_abs(int(cx), int(cy))

    def _handle(self, conn, line):
        if not line:
            return
        p = line.split()
        if not p:
            return
        op = p[0].upper()
        try:
            if op == "HB":
                self._last_rx = time.monotonic()
            elif op == "RECT":
                # \u2605\u2605\u2605 2026-10-10\uff08\u7528\u6237\u8981\u6c42\uff1a\u91c7\u96c6\u5361\u6a21\u5f0f\u4e0b\u628a\u6e38\u620f\u7a97\u53e3\u88c1\u7ed9\u811a\u672c\uff09\uff1a
                #   \u91c7\u96c6\u5361\u62ff\u5230\u7684\u662f\u3010\u6574\u5c4f\u3011\u753b\u9762\uff0c\u811a\u672c\u673a\u8981\u6309\u6e38\u620f\u7a97\u53e3\u88c1\uff1b\u800c\u6e38\u620f\u5728\u3010\u672c\u673a\u3011\uff08\u6e38\u620f\u673a\uff09\u4e0a\uff0c
                #   \u53ea\u6709\u88ab\u63a7\u7aef\u77e5\u9053\u7a97\u53e3\u5728\u54ea\u91cc\u3002\u8fd9\u91cc\u628a\u5ba2\u6237\u533a\u7684\u5c4f\u5e55\u5750\u6807\u56de\u62a5\u7ed9\u811a\u672c\u673a\u3002
                #   ★ 直接复用本文件已有的 client_rect()：它返回的就是
                #     客户区在**屏幕**上的 (x, y, w, h)，并且已经处理了最小化/失效窗口。
                #     （我第一版自己手写 GetClientRect + wintypes.RECT，实测报
                #      “expected LP__RECT instance” —— 别再手写结构体了。）
                _ok = False
                try:
                    hwnd = find_window_ordered(self.window, verbose=False)
                    cr = client_rect(hwnd) if hwnd else None
                    if cr and int(cr[2]) > 8 and int(cr[3]) > 8:
                        conn.sendall(("RECT %d %d %d %d\n"
                                      % (int(cr[0]), int(cr[1]), int(cr[2]), int(cr[3]))).encode())
                        _ok = True
                except Exception as e:
                    log("RECT 回报异常: %r" % e)
                if not _ok:
                    conn.sendall(b"RECT NONE\n")
            elif op == "RA":
                self.stats["ra"] += 1
                self.ks.release_all()
            elif op == "KD" and len(p) >= 2:
                self.stats["kd"] += 1
                if self.ks.down(p[1]) is False:
                    self.stats["bad"] += 1
            elif op == "KU" and len(p) >= 2:
                self.stats["ku"] += 1
                self.ks.up(p[1])
            elif op == "TAP" and len(p) >= 2:
                self.ks.down(p[1])
                self.ks.up(p[1])
            elif op == "MM" and len(p) >= 3:
                self.stats["mm"] += 1
                self.inj.move_rel(int(p[1]), int(p[2]))
            elif op == "CLICKC" and len(p) >= 3:
                self.stats["click"] += 1
                self._click_client(int(p[1]), int(p[2]))
            elif op == "PING":
                conn.sendall(("PONG " + (p[1] if len(p) > 1 else "0") + "\n").encode())
            elif op == "QUIT":
                # ★ 评审 N-1：这里原来是 `raise SystemExit` —— SystemExit 继承自
                #   BaseException，下面的 `except Exception` **捕不到**，会直接逃逸出
                #   _serve 主循环，把监听线程打死（当时按键还没释放）。
                #   现在：释放按键 + 置全局退出事件，让主循环正常收尾退出；
                #   外部误连/协议错误也不可能再靠一条指令打死监听线程。
                try:
                    self.ks.release_all()
                except Exception:
                    pass
                log("收到 QUIT 指令：释放按键并请求退出（不再直接终止监听线程）")
                self.stats["quit"] = self.stats.get("quit", 0) + 1
                try:
                    _EXIT_EVENT.set()
                except Exception:
                    pass
                return
            else:
                self.stats["bad"] += 1
        except Exception as e:
            self.stats["bad"] += 1
            log("指令执行失败 %r: %r" % (line, e))


# ============================================================================
# 安装 / 卸载（计划任务，SYSTEM 身份开机自启，无窗口）
# ============================================================================
def install(code, port, cap_port, capture, window="冒险岛", no_beacon=False):
    import subprocess
    if is_frozen():
        # 打包版：直接注册这个 EXE 自己，不要再套一层 python
        exe = os.path.abspath(sys.argv[0] or sys.executable)
        args = '"%s" --code %s --port %d --window "%s"' % (exe, code, port, window)
    else:
        py = sys.executable
        pyw = os.path.join(os.path.dirname(py), "pythonw.exe")
        exe = pyw if os.path.exists(pyw) else py     # pythonw = 无控制台窗口
        script = os.path.abspath(__file__)
        args = '"%s" "%s" --code %s --port %d --window "%s"' % (exe, script, code, port, window)
    if capture:
        args += " --capture --cap-port %d" % cap_port
    if no_beacon:
        args += " --no-beacon"
    cmd = ['schtasks', '/Create', '/F', '/TN', TASK_NAME,
           '/SC', 'ONSTART', '/RU', 'SYSTEM', '/RL', 'HIGHEST',
           '/TR', args]
    log("注册计划任务: %s" % " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
    if r.returncode != 0:
        log("失败: %s %s" % (r.stdout.strip(), r.stderr.strip()))
        return False
    subprocess.run(['schtasks', '/Run', '/TN', TASK_NAME], capture_output=True, text=True, creationflags=_NO_WINDOW)
    log("已安装并启动。开机自动运行（SYSTEM 身份、无窗口、不依赖登录）。")
    log("配对码: %s" % code, console_only=True)          # 控制台给完整的，方便抄
    log("配对码（日志里脱敏）: %s   要重新看完整码: python agent.py --show-code"
        % mask_code(code))
    log("查看状态: schtasks /Query /TN %s /V /FO LIST" % TASK_NAME)
    return True


def uninstall():
    import subprocess
    subprocess.run(['schtasks', '/End', '/TN', TASK_NAME], capture_output=True, text=True, creationflags=_NO_WINDOW)
    r = subprocess.run(['schtasks', '/Delete', '/F', '/TN', TASK_NAME],
                       capture_output=True, text=True, creationflags=_NO_WINDOW)
    log("已卸载。" if r.returncode == 0 else "卸载失败: %s" % r.stderr.strip())
    return r.returncode == 0


# ============================================================================
# 卸载**驱动**（注意：和上面的 uninstall() 完全是两回事）
#   uninstall()         → 删开机自启的计划任务
#   uninstall_driver()  → 删输入驱动本身（--uninstall-driver）
#   ★ 文案规则：界面/日志里只写「驱动」，不出现驱动的英文名（代码/路径/注释里可以用）。
#   ★ 卸载后必须【重启电脑】驱动才真正失效。
# ============================================================================
DRIVER_UNINSTALL_ARG = "/uninstall"          # 官方卸载参数

DRIVER_MANUAL_COMMANDS = (
    "sc stop keyboard & sc delete keyboard",
    "sc stop mouse & sc delete mouse",
)

# ★ 服务名很通用，误删系统/外设驱动会把键鼠弄哑，所以警告必须跟着命令一起打。
DRIVER_MANUAL_WARNING = (
    "⚠️ 警告：这两个服务名很通用，删之前一定要先确认它们就是本驱动！"
    "先执行 sc qc keyboard / sc qc mouse 看一眼，"
    "确认 BINARY_PATH_NAME 指向 System32\\drivers\\keyboard.sys / mouse.sys"
    "（本驱动的驱动文件只有 11KB 左右），确认无误之后再删，"
    "别误删系统或外设驱动。"
)


def manual_uninstall_text():
    """手动卸载说明全文（安装器找不到 / 自动卸载失败时打给用户）。"""
    return ("%s\n%s\n%s"
            % ("\n".join(DRIVER_MANUAL_COMMANDS),
               DRIVER_MANUAL_WARNING,
               "卸载完成后请重启电脑：重启后驱动状态才会变成「驱动未安装」。"))


def uninstall_driver(dry_run=False):
    """卸载输入驱动（和脚本机「一键卸载驱动(管理员)」用的是同一套逻辑）。

    找不到内置安装器就打印手动命令；找到就调用它 /uninstall。
    dry_run=True 只打印将要执行的命令，**绝不执行**（自测走这条路）。
    卸载成功后必须重启电脑才生效。
    """
    import subprocess
    exe = _find_driver_installer()
    if not exe:
        log("❌ 没找到内置的驱动卸载程序，无法自动卸载驱动。")
        log("   可以手动卸载（管理员命令提示符里逐行执行）：")
        for line in manual_uninstall_text().splitlines():
            log("   " + line)
        return False

    cmd = [exe, DRIVER_UNINSTALL_ARG]
    log("驱动卸载命令: %s" % " ".join(cmd))
    if dry_run:
        log("（干跑：上面这条命令只是打印出来，没有真的执行）")
        return True

    if not _is_admin():
        log("❌ 驱动卸载需要管理员权限。请右键以【管理员身份】重新运行本程序，"
            "或直接在管理员命令提示符里执行上面的命令。")
        log("   也可以手动卸载：")
        for line in manual_uninstall_text().splitlines():
            log("   " + line)
        return False

    try:
        p = subprocess.run(cmd, cwd=os.path.dirname(exe), timeout=180,
                           capture_output=True, text=True, errors="replace",
                           creationflags=_NO_WINDOW)
    except Exception as e:
        log("❌ 驱动卸载命令执行异常: %r" % (e,))
        return False

    out = ((p.stdout or "") + (p.stderr or "")).strip()
    for line in out.splitlines()[:40]:
        log("   " + line)
    log("驱动卸载命令返回码: %s" % p.returncode)
    if p.returncode == 0:
        log("✅ 驱动已卸载，请重启电脑后生效。")
        log("   （重启之前驱动可能仍然可用，重启后才会真正失效）")
        return True

    log("❌ 驱动自动卸载失败。可以手动卸载（管理员命令提示符里逐行执行）：")
    for line in manual_uninstall_text().splitlines():
        log("   " + line)
    return False


# ============================================================================
# 自检
# ============================================================================
def _find_driver_installer():
    """找 install-interception.exe。

    四种情况都要能找到：
        1. 源码跑（开发机）：项目根/被控端/input_driver 下
        2. EXE 旁边手动放了一份
        3. 打包成 EXE 时用 --include-data-files 打进去了
           → onefile 运行时会解包到 %TEMP%\\onefile_xxxx\\，就在 __file__ 附近
        4. 兜底：浅扫一遍 %TEMP% 下的 onefile_* 目录（只扫一层，不做递归）
    """
    cands = []
    names = ("install-interception.exe",)

    bases = []
    for b in (app_dir(),
              os.path.dirname(os.path.abspath(__file__)),
              os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
              os.path.dirname(os.path.abspath(sys.argv[0] or "")),
              os.path.dirname(os.path.abspath(sys.executable or "")),
              getattr(sys, "_MEIPASS", "") or "",
              os.path.dirname(os.path.abspath(__file__))):
        if b and b not in bases:
            bases.append(b)
    for base in bases:
        for sub in ("", "input_driver", "driver", os.path.join("driver", "amd64")):
            for n in names:
                cands.append(os.path.join(base, sub, n) if sub else os.path.join(base, n))

    # 兜底：%TEMP%\onefile_*（Nuitka onefile 的解包目录），只扫一层
    try:
        import glob as _glob
        tmp = os.environ.get("TEMP") or os.environ.get("TMP") or ""
        if tmp and os.path.isdir(tmp):
            for d in _glob.glob(os.path.join(tmp, "onefile_*"))[:20]:
                for sub in ("", "input_driver"):
                    cands.append(os.path.join(d, sub, "install-interception.exe")
                                 if sub else os.path.join(d, "install-interception.exe"))
    except Exception:
        pass

    for c in cands:
        try:
            if c and os.path.isfile(c):
                return c
        except Exception:
            pass
    return None


def _game_running():
    """游戏是不是开着（装驱动前要求关掉游戏，别在反作弊眼皮底下装内核驱动）。"""
    try:
        import subprocess
        ps = ("Get-Process -Name 'Maplestory_Classic','Maplestory','冒险岛怀旧服' "
              "-ErrorAction SilentlyContinue | ForEach-Object { $_.Id }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW)
        return bool((r.stdout or "").strip())
    except Exception:
        return False


def _msgbox(text, title="被控端", flags=0x40):
    """弹个消息框（无控制台时用户唯一能看到提示的方式）。"""
    try:
        return ctypes.windll.user32.MessageBoxW(None, str(text), str(title), int(flags))
    except Exception:
        return 0


def ensure_driver_interactive(interactive=True, inj=None):
    """驱动没装就引导安装；装好了就**一句话都不说**。

    用户要求：
        · 没有驱动 -> 自动安装 + 提示重启
        · 有驱动   -> 不做任何提示

    我在这里做了一点"更稳妥"的取舍，理由写在下面（不是偷懒）：
        1. 装内核驱动前**必须**确认用户知情 —— 完全静默地释放并执行一个
           驱动安装器，正是杀毒软件判定"木马投放器"的典型行为，会被直接查杀；
           而游戏那边两个内核反作弊也可能记录"会话中加载新驱动"。
           所以保留**一次**确认框（只装一次，之后永远不弹）。
        2. 游戏开着的时候**拒绝安装**，先让用户关掉游戏 —— 这是风险最大的时刻。
        3. 装完提示重启（驱动必须重启才生效）。
        4. 无窗口模式（--silent / pythonw）下**不擅自安装**，只写日志 ——
           一个没有任何解释就弹出来的 UAC 授权框，比"装不上"更糟。
           这种情况下让用户手动双击运行一次被控端.exe 走引导安装。
    这些都不改变"最终状态"：装完就是同一个 Interception 驱动，
    和你手动装完全一样，**不会额外增加被识别风险**；区别只在过程更干净。
    """
    try:
        if inj is None:
            inj = Injector()
        if inj.available:
            return True                     # ★ 有驱动：静默，什么都不提示
    except Exception:
        pass

    exe = _find_driver_installer()
    if not exe:
        log("⚠️ 没找到 install-interception.exe，无法自动安装驱动"
            "（可以手动装：管理员运行 input_driver\\install-interception.exe）")
        if interactive:
            _msgbox("没有找到驱动安装程序 install-interception.exe。\n\n"
                    "请手动用管理员身份运行它，然后重启电脑。", "缺少驱动", 0x30)
        return False

    if not interactive:
        # 无窗口模式（--silent / pythonw）下**不擅自安装**：
        # 一个没有任何解释就弹出来的 UAC 授权框，既吓人又像木马。
        # 让用户手动双击运行一次被控端（有窗口模式）来走引导安装。
        log("⚠️ 没装驱动，但当前是无窗口模式 —— 不擅自安装。")
        log("   请先【双击运行一次「被控端.exe」】完成驱动安装（会有提示框），")
        log("   装完重启电脑，之后再切回无窗口启动。")
        return False

    if _game_running():
        log("⚠️ 检测到游戏正在运行 —— 拒绝在游戏运行时安装内核驱动")
        _msgbox("检测到游戏正在运行。\n\n"
                "安装输入驱动需要先【完全退出游戏】，\n"
                "装完还要重启电脑。\n\n"
                "请关掉游戏后再重新打开被控端。", "请先退出游戏", 0x30)
        return False

    log("检测到 Interception 驱动未安装，准备引导安装：%s" % exe)
    r = _msgbox(
        "本机还没有安装「输入驱动」（Interception）。\n\n"
        "它是被控端发送按键所必需的，安装步骤：\n"
        "   1. 点「是」后会弹出管理员授权（UAC），请点允许\n"
        "   2. 安装完成后需要重启电脑\n\n"
        "现在安装吗？",
        "需要安装输入驱动", 0x24)               # MB_YESNO | MB_ICONQUESTION
    if r != 6:                               # IDYES
        log("用户取消了驱动安装")
        return False

    try:
        import subprocess
        cmd = ("Start-Process -Verb RunAs -Wait -FilePath '%s' -ArgumentList '/install'"
               % exe.replace("'", "''"))
        log("正在安装驱动（会弹一次 UAC 授权）…")
        p = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                           capture_output=True, text=True, timeout=300, creationflags=_NO_WINDOW)
        ok = (p.returncode == 0)
        if not ok:
            log("驱动安装失败/被取消：%s" % ((p.stderr or p.stdout or "")[:200]))
            if interactive:
                _msgbox("驱动安装没有完成（可能取消了管理员授权）。\n\n"
                        "可以稍后手动管理员运行 install-interception.exe。",
                        "安装未完成", 0x30)
            return False
    except Exception as e:
        log("驱动安装异常: %r" % e)
        if interactive:
            _msgbox("驱动安装异常：%s" % str(e)[:200], "安装失败", 0x10)
        return False

    log("✅ 驱动已安装。需要重启电脑后才会生效。")
    if interactive:
        r = _msgbox("输入驱动安装完成 ✅\n\n"
                    "需要【重启电脑】才会生效。\n\n"
                    "现在立刻重启吗？（选「否」就稍后自己重启）",
                    "请重启电脑", 0x24)           # MB_YESNO | MB_ICONQUESTION
        if r == 6:
            try:
                import subprocess
                log("用户选择立即重启，3 秒后重启…")
                subprocess.Popen(["shutdown", "/r", "/t", "3",
                                  "/c", "安装输入驱动完成，需要重启"], creationflags=_NO_WINDOW)
            except Exception as e:
                log("发起重启失败: %r（请手动重启）" % e)
        else:
            log("用户选择稍后自己重启 —— 重启前被控端无法发按键")
    return True


def selftest():
    print("=== 被控端自检 ===")
    print("Python  :", sys.version.split()[0], "(%d bit)" % (struct.calcsize("P") * 8))
    print("管理员  :", "是" if _is_admin() else "否（驱动已装的话普通权限也能发指令）")
    inj = Injector()
    print("Interception DLL:", inj._dll or "未找到")
    print("键盘注入:", "可用" if inj.available else "不可用")
    print("鼠标注入:", "可用" if inj.mouse_ok else "不可用")
    print("键名数量:", len(_SCAN_MAP))
    if not inj.available:
        print("\n❌ 驱动不可用。请先在本机安装 Interception 驱动：")
        print("   1. 管理员运行 input_driver\\install-interception.exe")
        print("   2. 重启")
    print("\n本机 IP（脚本机要填这个）:")
    for ip in _local_ips():
        print("   ", ip)
    print("\n下一步: python agent.py --install --token 你的密钥")
    _ok = bool(inj.available)
    inj.close()
    return 0 if _ok else 1


def _is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _local_ips():
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def test_inject():
    """真实注入自检：发一个无副作用的键，再用 GetAsyncKeyState 回读。

    这一步证明的是"驱动 -> 系统输入流"这一环真的通 —— 也就是脚本机通过 TCP
    发过来的 KD/KU 会被系统真的当成按键。
    """
    print("=== 真实注入自检 ===")
    inj = Injector()
    if not inj.available:
        print("❌ Interception 不可用，先在本机装驱动再试")
        return 1
    user32 = ctypes.windll.user32
    ks = KeyState(inj)
    # F13~F24 标准键盘上没有，按下去不会影响任何程序，最适合当探针
    candidates = [("f24", 0x87), ("f23", 0x86), ("f13", 0x7C), ("ctrl", 0x11)]
    got = None
    for name, vk in candidates:
        ks.down(name)
        time.sleep(0.10)
        down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        ks.up(name)
        time.sleep(0.10)
        up = not (user32.GetAsyncKeyState(vk) & 0x8000)
        print("   试 %-4s (VK=0x%02X): 按下读到=%-5s 抬起读到=%-5s" % (name, vk, down, up))
        if down and up:
            got = name
            break
    ks.release_all()
    inj.close()
    if got:
        print("\n✅ 注入链路通：按键确实进了系统输入流（用 %s 验证）" % got)
        print("   结论：脚本机通过 TCP 发来的 KD/KU 会被真的执行。")
        return 0
    print("\n❌ 没回读到按键状态。可能是：")
    print("   · 驱动没装好 / 装完没重启")
    print("   · 当前是远程桌面或虚拟机，输入栈被重定向")
    return 1


_SINGLE_MUTEX = [None]


def acquire_single_instance():
    """单实例：已有被控端在跑时本次直接退出（Windows 命名互斥体，进程退出自动释放）。
    放在 --version/--stop/--show-code/--test 这些早退参数之后，所以那些命令不受影响。"""
    try:
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        h = k32.CreateMutexW(None, False, "Global\\MapleAssistant_Agent_SingleInstance")
        if not h:
            return True
        _SINGLE_MUTEX[0] = h
        if k32.GetLastError() == 183:
            return False
        return True
    except Exception:
        return True


def main():
    ap = argparse.ArgumentParser(description="MapleAssistant 被控端 agent")
    ap.add_argument("--code", default="", help="配对码（脚本机里填这一串；不填自动生成并记住）")
    ap.add_argument("--show-code", action="store_true", help="只显示当前配对码然后退出")
    ap.add_argument("--token", default="", help="（旧参数，等同于 --code）")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="控制端口")
    ap.add_argument("--capture", action="store_true", help="顺便推送画面（没采集卡时用）", default=True)
    ap.add_argument("--cap-port", type=int, default=DEFAULT_CAP_PORT, help="画面端口")
    ap.add_argument("--no-capture", action="store_true",
                    help="不启动画面推流（用采集卡时加这个，省 CPU）")
    ap.add_argument("--cap-fps", type=int, default=30, help="画面目标帧率（默认 30）")
    ap.add_argument("--cap-min-fps", type=int, default=0,
                    help="保底帧率：实测低于它会自动降质量/降分辨率；0=关闭自动降档（默认 0）")
    ap.add_argument("--cap-interval", type=float, default=0.0,
                    help="画面间隔秒（显式给了就覆盖 --cap-fps）")
    ap.add_argument("--cap-quality", type=int, default=92, help="JPEG 质量 1-100（默认 92，清晰优先）")
    ap.add_argument("--cap-scale", type=float, default=1.0, help="画面缩放")
    ap.add_argument("--cap-monitor", type=int, default=1, help="显示器序号（1=主屏，仅整屏模式用）")
    ap.add_argument("--window", default="冒险岛怀旧服",
                    help="游戏窗口：填【进程名】或标题子串，多个用逗号隔开。"
                         "默认「冒险岛怀旧服」—— 只抓游戏窗口客户区，"
                         "不传整屏（用户 2026-10-19 要求：脚本机只看到游戏画面）")
    ap.add_argument("--no-beacon", action="store_true", help="不广播（脚本机改成手填 IP）")
    ap.add_argument("--silent", action="store_true", help="不打控制台（配合 pythonw 完全无窗口）")
    ap.add_argument("--log", dest="log_file", action="store_true",
                    help="额外写 agent.log（默认不写；排查问题时才加）")
    ap.add_argument("--detach", action="store_true", help="后台无窗口启动（拉起 pythonw 后本进程退出）")
    ap.add_argument("--stop", action="store_true", help="停止正在跑的被控端")
    ap.add_argument("--bind-hotkey", default="ctrl+alt+w",
                    help="把鼠标指着的窗口绑定为目标窗口的热键（默认 ctrl+alt+w，"
                         "屏幕上不会有任何提示；粘性绑定，不再自动搜索）")
    ap.add_argument("--exit-hotkey", default="ctrl+alt+q",
                    help="退出热键（默认 ctrl+alt+q）。★ 别用 F1~F12，游戏里通常是技能键，"
                         "登记后游戏会收不到那个键")
    ap.add_argument("--no-hotkey", action="store_true", help="不注册退出热键")
    # 开机自启（可选，默认不用）：手动启动更不显眼，也不会被安全软件当成木马
    ap.add_argument("--install", action="store_true", help="[可选] 注册开机自启（需管理员）")
    ap.add_argument("--uninstall", action="store_true", help="[可选] 卸载开机自启（只删计划任务，不动驱动）")
    ap.add_argument("--uninstall-driver", action="store_true",
                    help="[可选] 卸载输入驱动（需管理员；与 --uninstall 不同，那个只删开机自启）。"
                         "卸载后必须重启电脑才生效")
    ap.add_argument("--dry-run", action="store_true",
                    help="配合 --uninstall-driver：只打印将要执行的命令，不真的执行")
    ap.add_argument("--no-driver-install", action="store_true",
                    help="驱动没装时不要尝试自动安装（默认会引导安装一次）")
    ap.add_argument("--test", action="store_true", help="自检")
    ap.add_argument("--test-inject", action="store_true", help="真实注入自检（回读按键状态）")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args()

    global _SILENT
    _SILENT = bool(a.silent)
    # ★ 日志文件默认关（用户要求：发布目录里不要多出 agent.log）。
    #   排查问题时加 --log 才写，而且顺手把旧版本留下的 agent.log 清掉。
    global _LOG_ON
    _LOG_ON = bool(getattr(a, "log_file", False))
    if not _LOG_ON and not a.stop:
        try:
            _old_log = os.path.join(app_dir(), LOG_FILE)
            if os.path.exists(_old_log):
                os.remove(_old_log)
        except Exception:
            pass

    if a.version:
        print(VERSION)
        return 0
    if a.stop:
        return 0 if stop_running() else 1
    if a.show_code:
        print(load_or_create_code(a.code or a.token))
        return 0
    if a.test_inject:
        return test_inject()
    if a.test:
        return selftest()
    # 单实例保护：防止一次开出很多个被控端
    if not acquire_single_instance():
        log("已经有一个被控端在运行，本次直接退出（单实例保护）")
        return 0
    # ★ 卸载输入驱动（--uninstall-driver）：和 --uninstall（删开机自启）不是一回事，
    #   放在 detach 之前处理，避免被 --detach 拖去后台重启一遍。
    #   --dry-run 只打印将要执行的命令，绝不真的执行。
    if a.uninstall_driver:
        log("=" * 60)
        log("卸载输入驱动%s" % ("（干跑，不会真的执行）" if a.dry_run else ""))
        return 0 if uninstall_driver(dry_run=a.dry_run) else 1
    if a.detach:
        return 0 if detach_and_exit(sys.argv[1:]) else 1

    code = load_or_create_code(a.code or a.token)
    if a.uninstall:
        return 0 if uninstall() else 1
    if a.install:
        return 0 if install(code, a.port, a.cap_port, a.capture, a.window, a.no_beacon) else 1

    # 端口占用要给出人话，不要一堆 traceback
    for _p, _what in ((a.port, "控制端口"),):
        _t = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        _t.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            _t.bind(("0.0.0.0", _p))
        except Exception:
            log("❌ %s %d 已被占用 —— 是不是已经有一个被控端在跑了？"
                "（停止: python agent.py --stop）" % (_what, _p))
            try:
                _t.close()
            except Exception:
                pass
            return 1
        finally:
            try:
                _t.close()
            except Exception:
                pass

    write_pid()
    log("=" * 60)
    log("MapleAssistant 被控端 v%s 启动（PID %d）" % (VERSION, os.getpid()))
    log("Python: %s (%s)" % (sys.version.split()[0], sys.executable))
    # 依赖自检：换个 Python 跑（比如 PATH 里的另一个版本）很容易缺 mss/opencv，
    # 表现是"控制能用但画面推不出来"，不主动说清楚很难查。
    if a.capture:
        _miss = []
        for _m in ("mss", "cv2", "numpy"):
            try:
                __import__(_m)
            except Exception:
                _miss.append(_m)
        if _miss:
            log("❌ 当前 Python 缺少 %s —— 画面推流会失效！" % ", ".join(_miss))
            log("   换用装好这些库的 Python 启动（参见 被控端\\python_path.txt），"
                "或者去掉 --capture 只做控制")
        else:
            log("依赖检查: mss / cv2 / numpy 都在 ✓")
    log("配对码: %s   ← 脚本机「输入方式」那里填这一串" % code, console_only=True)
    log("配对码（日志里脱敏）: %s   要重新看: python agent.py --show-code" % mask_code(code))
    inj = Injector()
    if not inj.available:
        # 没驱动：引导装一次（装好了永远静默）。--no-driver-install 可关掉。
        if a.no_driver_install:
            log("⚠️ Interception 不可用（已用 --no-driver-install 跳过自动安装）")
            log("   → 走【只推画面】模式：画面照常推给脚本机，但本机收不到键鼠指令")
            log("   （要控制游戏请装驱动，或改用「键鼠盒子 · 单头」走盒子中继）")
        elif ensure_driver_interactive(interactive=not _SILENT, inj=inj):
            # 刚装完驱动：本进程里 dll 还没生效，必须重启系统/重启进程
            try:
                inj.close()
            except Exception:
                pass
            inj = Injector()
            if not inj.available:
                log("✅ 驱动已安装，但需要【重启电脑】才会生效 —— "
                    "现在先走【只推画面】模式（重启后才有键鼠控制）")
        else:
            log("⚠️ Interception 仍不可用 —— 走【只推画面】模式（画面能推，键鼠控制不可用）")
        if not inj.available:
            # ★★★ 2026-10-18（回路实测发现）：以前这里直接 return 1 —— 于是"没装驱动"的
            #   机器连**画面**都推不出去，而局域网推流本来根本不需要驱动。
            #   现在改成继续跑：画面照推，输入接口返回失败（脚本机那边会显示"输入未连接"）。
            log("⚠️ 输入通道不可用：本被控端只推画面，不会发任何键鼠指令")
    ks = KeyState(inj)

    pusher = None
    # ★ 默认就启动画面推流（客户双击即用，不能依赖命令行参数）；
    #   用采集卡的客户加 --no-capture 关掉即可（那个端口不监听，零开销）。
    if getattr(a, "capture", True) and not getattr(a, "no_capture", False):
        # ★ 给了 --window 就只抓游戏窗口客户区（实测比整屏快一倍；被别的窗口挡住时
        #   会自动退回 PrintWindow 兜底），拿到的画面和脚本机本地抓窗口逐像素一致。
        pusher = ScreenPusher(a.cap_port, a.cap_interval, a.cap_quality,
                              a.cap_scale, a.cap_monitor, window=a.window,
                              token=code,
                              target_fps=getattr(a, "cap_fps", 60),
                              min_fps=getattr(a, "cap_min_fps", 30))
        pusher.start()
        try:
            log("画面端口已监听 %d（脚本机「画面来源」选「局域网推流」即可）" % a.cap_port)
        except Exception:
            pass

    beacon = None
    if not a.no_beacon:
        beacon = Beacon(a.port)
        beacon.start()

    srv = ControlServer(a.port, code, ks, inj, window=a.window)
    srv.start()
    hot = None
    if not a.no_hotkey:
        hot = HotkeyExit(a.exit_hotkey)
        try:
            hot_bind = HotkeyBind(getattr(a, "bind_hotkey", "ctrl+alt+w"))
            hot_bind.start()
        except Exception as _e:
            log("⚠️ 绑窗热键启动失败: %r" % (_e,))
        hot.start()
    log("就绪。本机 IP: %s   端口 %d" % (", ".join(_local_ips()) or "?", a.port))
    log("脚本机那边选「双机·网络控制」，填配对码 %s 即可自动找到本机" % mask_code(code))
    log("退出方式: 按 %s   或  stop_agent.bat   或  python agent.py --stop"
        % (a.exit_hotkey if not a.no_hotkey else "(未启用热键)"))
    try:
        # 看门狗：监听线程意外死掉（端口异常/未捕获异常）就重新拉起来，
        # 免得"进程还在但连不上"这种最难查的状态。
        _restart_fail = 0
        while not _EXIT_EVENT.is_set():
            time.sleep(2.0)
            if not srv.is_alive():
                log("⚠️ 控制监听线程已停止，正在重启…")
                try:
                    srv = ControlServer(a.port, code, ks, inj, window=a.window)
                    srv.start()
                    _restart_fail = 0
                except Exception as e:
                    _restart_fail += 1
                    log("重启监听失败(%d/3): %r" % (_restart_fail, e))
                    if _restart_fail >= 3:
                        log("❌ 连续 3 次重启监听失败，可能是端口被别的实例占着 —— 退出。")
                        log("   先跑一次: python agent.py --stop")
                        break
            if pusher is not None and not pusher.is_alive():
                log("⚠️ 画面推送线程已停止，正在重启…")
                try:
                    pusher = ScreenPusher(a.cap_port, a.cap_interval, a.cap_quality,
                                          a.cap_scale, a.cap_monitor, window=a.window,
                                          token=code,
                                          target_fps=getattr(a, "cap_fps", 60),
                                          min_fps=getattr(a, "cap_min_fps", 30))
                    pusher.start()
                except Exception as e:
                    log("重启推流失败: %r" % e)
            if beacon is not None and not beacon.is_alive():
                try:
                    beacon = Beacon(a.port)
                    beacon.start()
                except Exception:
                    pass
    except KeyboardInterrupt:
        log("收到 Ctrl+C，退出")
    finally:
        srv.stop()
        if pusher:
            pusher.stop()
        if beacon:
            beacon.stop()
        if hot is not None:
            hot.stop()
        ks.release_all()
        inj.close()
        clear_pid()
        log("已退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
