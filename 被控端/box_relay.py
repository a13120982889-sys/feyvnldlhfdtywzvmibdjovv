# -*- coding: utf-8 -*-
"""盒子中继（box relay）—— 跑在【游戏机】上，把脚本机的指令转成易键鼠盒子的 msdk 调用。

用途：**只有一个单头盒子**时也能双机。
    单头盒子本身就是"同一个 USB 口既收命令、又当 HID"，只能插在要被操作的那台机；
    所以把盒子插**游戏机**，游戏机跑这个中继，脚本机通过网络发指令。

    脚本机 App（输入方式 = 双机·网络）
        │  TCP：HELLO/AUTH 鉴权 + HB/RECT/RA/KD/KU/TAP/MM/CLICKC/ABS/PING/STATUS
        ▼
    游戏机 box_relay.py ── ctypes ── msdk.dll ── 单头盒子 ── 真实 HID ── 游戏

协议与"被控端 agent"完全一致（同一个 NetBackend 客户端不用改一行）。

它**不做任何注入、不做钩子**：只加载厂商 DLL 转命令，游戏看到的仍然是真实 HID 事件。

用法（游戏机上）：
    python box_relay.py --port 47653 --token 你的配对码 --window 冒险岛
    python box_relay.py --port 47653 --token 1234 --window 冒险岛 --target-res 1366x768

参数：
    --port        监听端口（默认 47653，和 App 的 net_port 对应）
    --token       配对码（留空 = 用HALCYON_LAN_TOKEN 环境变量；脚本机那边也留空即可）
    --window      游戏窗口标题子串（用它把客户区坐标换算成屏幕坐标）
    --target-res  被控机分辨率 WxH（默认用本机屏幕；游戏机就是本机时不用填）
    --dll-dir     msdk.dll 所在目录（默认本文件所在目录 / 项目 input_driver）
"""
import argparse
import ctypes
import hmac
import hashlib
import json
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def exe_dir():
    """用户在资源管理器里看到的那个目录（端口IP.txt 放这里）。

    ★ Nuitka onefile 下 __file__ 指向临时解压目录、sys.argv[0] 才是原始 exe ——
      这是本项目踩过的坑（编辑器就是因为这个把地图文件写进了解压目录）。
    """
    try:
        if "__compiled__" in globals() or getattr(sys, "frozen", False):
            return os.path.dirname(os.path.abspath(sys.argv[0]))
    except Exception:
        pass
    return HERE


def code_dir():
    """能找到 msdk.dll 的目录（打包后是解压目录，源码运行时是这里）。"""
    return HERE


# ---------------- msdk_backend：**只从本目录取** ----------------
# ★★★ 2026-10-18（用户要求）：中继里**不许出现原先那个驱动（Interception）的任何东西**。
#   以前这里还会 import input_driver.xxx —— 那个包的 __init__ 会把 InterceptionBackend
#   一起拖进 exe（静态分析两条分支都跟），等于把有风险的驱动代码塞进了游戏机。
#   现在 msdk_backend.py / click_precision.py 直接放在中继同目录，只认这一份；
#   连 input_driver 这个包名都不会出现在中继的依赖里。
for _p in (HERE,):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from msdk_backend import MsdkBackend
except Exception as _e:                            # pragma: no cover
    raise SystemExit("缺少 msdk_backend.py（必须和盒子中继放在同一目录）：%r" % (_e,))

# ★ 2026-10-18：和脚本机 input_driver / net_backend.py 里的 DEFAULT_LAN_TOKEN
#   **必须完全一致**。--token 留空就用它 —— 于是"填个 IP 就能连"，不用抄配对码。
DEFAULT_TOKEN = os.environ.get("HALCYON_LAN_TOKEN", "").strip()

HB_TIMEOUT = 3.0        # 这么久没收到任何指令 -> 强制松键（防止人物一直跑）
SESSION_IDLE = 120.0    # 会话静默太久 -> 主动断开，等脚本机重连
WIN_CACHE_SEC = 0.5     # 找窗口的缓存时间（每帧都 EnumWindows 太浪费）
LOOKUP_BUDGET = 0.25    # 单次找窗口最多等这么久（目标窗口假死时别把输入链路堵死）
INFO_NAME = "端口IP.txt"   # 幽灵模式：所有信息只写这个文件
HOTKEY_DESC = "Ctrl+R"     # 唯一退出方式（全局热键，窗口/托盘都没有）


# ---------------- 日志 ----------------
_LOG_LOCK = threading.Lock()

def _safe_write(s):
    """写日志到 stdout —— **编码失败也不能把这条日志弄丢**。

    ★ 2026-10-19（踩过的坑）：控制台/重定向是 GBK(cp936) 时，日志里只要夹一个
      emoji（⚠️📶⬇️…）就会 UnicodeEncodeError；以前的 log() 把它 except 掉，
      于是"推流启动失败"这条最关键的排错信息**静默消失**，看起来像进程卡死。
      现在：编码不了就按当前编码 replace，宁可显示成 ? 也不整行丢。
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        sys.stdout.write(s)
        sys.stdout.flush()
        return
    except UnicodeEncodeError:
        pass
    except Exception:
        return
    try:
        sys.stdout.write(s.encode(enc, "replace").decode(enc, "replace"))
        sys.stdout.flush()
    except Exception:
        pass


def log(msg):
    with _LOG_LOCK:
        _safe_write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))


# ---------------- 幽灵模式：端口IP.txt ----------------
def local_ips():
    """本机 IPv4（默认出口 IP 排最前）。只是为了写进 txt 给人看。"""
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127.") and ip not in out:
                out.append(ip)
        finally:
            s.close()
    except Exception:
        pass
    try:
        host = socket.gethostname()
        for ip in socket.gethostbyname_ex(host)[2]:
            if ip and not ip.startswith("127.") and ip not in out:
                out.append(ip)
    except Exception:
        pass
    return out or ["127.0.0.1"]


def info_path():
    return os.path.join(exe_dir(), INFO_NAME)


def write_info(port, box_status, cap_port=0):
    """把"我在哪、怎么连、怎么退出、注意什么"写进 端口IP.txt。

    幽灵模式：程序没有窗口、没有托盘图标，所有可见信息只有这个文件。
    ★ 2026-10-19：画面推流也并进中继了 —— 这里顺手把**画面端口**也写清楚，
      脚本机「画面来源=局域网推流」直接照抄 IP + 这个端口就行。
    """
    ips = local_ips()
    lines = [
        "======== 盒子中继 · 运行中 ========",
        "启动时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "本机 IP：%s" % " / ".join(ips),
        "端口（键鼠）：%d" % int(port),
        ("画面端口：%d（脚本机「画面来源=局域网推流」填 IP + 这个端口）" % int(cap_port))
        if int(cap_port or 0) > 0 else "画面端口：未开启（--no-video）",
        "配对码：不用填（脚本机那边也留空即可）",
        "",
        "退出：按 %s（唯一退出方式）" % HOTKEY_DESC,
        "",
        "---------- 脚本机那边怎么连 ----------",
        "1. 打开程序，进「双机」页。",
        "2. 输入方式选「键鼠盒子」，盒子类型：单头=本机跑中继；双头=指令由盒子直达。",
        "3. 游戏机 IP 填上面那个，端口填 %d，点「连接」。" % int(port),
        ("4. 画面来源选「局域网推流」，端口填 %d —— 点「连接推流」就能看到画面。"
         % int(cap_port)) if int(cap_port or 0) > 0
        else "4. 画面来源选「采集卡」（本机没开推流）。",
        "",
        "---------- 注意事项 ----------",
        "1. 盒子插在**本机** USB 口上；状态显示未连接时，拔插一次或换个 USB 口。",
        "2. 本机防火墙要放行 TCP %d，否则脚本机连不上。" % int(port),
        "3. 退出请按 %s，不要用任务管理器强杀（强杀可能留下按住的键）。" % HOTKEY_DESC,
        "4. 这个文件只是给你看的，删掉不影响运行；正常退出时会自动删除。",
        "",
        "盒子状态：%s" % (box_status or "未知"),
    ]
    p = info_path()
    try:
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, p)
    except Exception as e:
        log("写 %s 失败：%r" % (INFO_NAME, e))


def remove_info():
    try:
        os.remove(info_path())
    except Exception:
        pass


def start_hotkey(on_hit, vk=0x52, mod=0x0002):
    """注册全局热键（默认 Ctrl+R）。成功返回线程，失败返回 None。

    为什么用 RegisterHotKey 而不是轮询：程序没有窗口、没有焦点，
    GetAsyncKeyState 在别的程序前台时也能读，但要一直占一个线程轮询；
    RegisterHotKey 由系统派发，最省事也最可靠。
    """
    import ctypes.wintypes as wt
    u = ctypes.windll.user32

    def _run():
        ok = False
        try:
            ok = bool(u.RegisterHotKey(None, 1, int(mod), int(vk)))
        except Exception:
            ok = False
        if not ok:
            log("⚠️ 热键 %s 注册失败（可能被别的程序占用）——只能用任务管理器结束" % HOTKEY_DESC)
            return
        try:
            msg = wt.MSG()
            while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312:        # WM_HOTKEY
                    log("收到 %s：正在退出" % HOTKEY_DESC)
                    try:
                        on_hit()
                    except Exception:
                        pass
                    break
        finally:
            try:
                u.UnregisterHotKey(None, 1)
            except Exception:
                pass

    th = threading.Thread(target=_run, name="hotkey", daemon=True)
    th.start()
    return th


# ---------------- Win32 小工具 ----------------
class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def set_dpi_aware():
    """按物理像素干活（和盒子/截图坐标一致，否则高 DPI 下坐标会差一倍）。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def mouse_settings():
    """当前指针设置：((th1, th2, accel), speed)。accel != 0 就是"提高指针精确度"开着。"""
    u = ctypes.windll.user32
    arr = (ctypes.c_int * 3)()
    ok1 = u.SystemParametersInfoW(0x0003, 0, ctypes.byref(arr), 0)   # SPI_GETMOUSE
    spd = ctypes.c_int(0)
    ok2 = u.SystemParametersInfoW(0x0070, 0, ctypes.byref(spd), 0)   # SPI_GETMOUSESPEED
    return (list(arr) if ok1 else None), (int(spd.value) if ok2 else None)


def client_rect(hwnd):
    """窗口客户区在屏幕上的 (x, y, w, h)；最小化/无效返回 None。"""
    u = ctypes.windll.user32
    if not hwnd or not u.IsWindow(hwnd):
        return None
    if u.IsIconic(hwnd):
        return None
    r = _RECT()
    if not u.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    w, h = int(r.right - r.left), int(r.bottom - r.top)
    if w <= 8 or h <= 8:
        return None
    pt = _POINT(0, 0)
    if not u.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y), w, h


def scale_frame_to_client(cx, cy, fw, fh, rect):
    """把**帧坐标**换成被控机窗口的**客户区像素**。

    ★ 2026-10-18（用户问"1920x1080 + 游戏 1366x768 + DPI 缩放，坐标对不对"）：
      画面在脚本机那边被归一化成 1366x768（FrameSource 的 target），
      而被控机的客户区是**物理像素** —— 100% 缩放时正好 1366x768（1:1），
      但 125%/150% 缩放时客户区会变成 1707x960 / 2049x1152，
      以前直接把帧坐标当客户区像素用，点击就会按缩放比例偏出去。
      这里按 rect 的实际宽高做比例换算，并夹在客户区内。

    rect=(l, t, w, h) 是 client_rect() 的返回；fw/fh<=0 表示"脚本没给帧尺寸"，按 1:1。
    """
    try:
        cx, cy = int(cx), int(cy)
    except Exception:
        return int(cx or 0), int(cy or 0)
    try:
        if not rect:
            return cx, cy
        _l, _t, w, h = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        if w <= 0 or h <= 0:
            return cx, cy
        try:
            fw, fh = int(fw or 0), int(fh or 0)
        except Exception:
            fw, fh = 0, 0
        if fw <= 0 or fh <= 0:
            return max(0, min(w - 1, cx)), max(0, min(h - 1, cy))
        px = int(round(cx * w / float(fw)))
        py = int(round(cy * h / float(fh)))
        return max(0, min(w - 1, px)), max(0, min(h - 1, py))
    except Exception:
        return cx, cy


def find_window(substr):
    """按标题子串找窗口：可见、没最小化、面积最大的那个。找不到返回 0。"""
    u = ctypes.windll.user32
    key = str(substr or "").strip().lower()
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _cb(hwnd, _lp):
        try:
            if not u.IsWindowVisible(hwnd) or u.IsIconic(hwnd):
                return True
            n = int(u.GetWindowTextLengthW(hwnd))
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            title = buf.value
            if key and key not in title.lower():
                return True
            r = _RECT()
            if not u.GetWindowRect(hwnd, ctypes.byref(r)):
                return True
            area = max(0, r.right - r.left) * max(0, r.bottom - r.top)
            if area < 200 * 150:
                return True
            found.append((area, int(hwnd), title))
        except Exception:
            pass
        return True

    try:
        u.EnumWindows(_cb, 0)
    except Exception:
        return 0
    if not found:
        return 0
    found.sort(reverse=True)
    return int(found[0][1])


# ---------------- 鉴权（与服务端 agent 同一套挑战-应答） ----------------
class AuthGuard:
    def __init__(self, token):
        self.token = str(token or "").strip() or DEFAULT_TOKEN
        if not self.token:
            raise ValueError("请设置 --token 或 HALCYON_LAN_TOKEN")
        self.fails = {}
        self.lock = threading.Lock()

    def blocked(self, ip):
        with self.lock:
            n, until = self.fails.get(ip, (0, 0.0))
            return until > time.time()

    def note_fail(self, ip):
        with self.lock:
            n, until = self.fails.get(ip, (0, 0.0))
            n += 1
            self.fails[ip] = (n, time.time() + 300.0 if n >= 5 else 0.0)

    def handshake(self, conn):
        """成功返回 True（**不发 OK**，由调用方发）。"""
        if not self.token:
            return True
        try:
            ip = conn.getpeername()[0]
        except Exception:
            ip = "?"
        if self.blocked(ip):
            try:
                conn.sendall(b"BANNED 300\n")
            except Exception:
                pass
            return False
        nonce = os.urandom(16)
        try:
            conn.sendall(b"HELLO " + nonce.hex().encode() + b"\n")
            conn.settimeout(5.0)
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
                self.note_fail(ip)
                conn.sendall(b"AUTHFAIL\n")
                return False
            want = hmac.new(self.token.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(want, parts[1].lower()):
                self.note_fail(ip)
                conn.sendall(b"AUTHFAIL\n")
                return False
            with self.lock:
                self.fails.pop(ip, None)
            return True
        except Exception:
            return False


# ---------------- 中继本体 ----------------
class BoxRelay:
    def __init__(self, port, token, window="", target_res=None, host="0.0.0.0",
                 dll_dir=None):
        self.port = int(port)
        self.host = host
        self.window = str(window or "")
        self.guard = AuthGuard(token)
        self.box = MsdkBackend(dll_dir=dll_dir or HERE, log=log,
                               target_res=target_res, remote=False)
        self._stop = threading.Event()
        self._srv = None
        self._lock = threading.Lock()
        self._down = set()
        self._win = 0
        self._win_t = 0.0
        self._lookup_warned = False
        # ★ 2026-10-19（真 bug，已修）：画面端口要记在这里 ——
        #   以前只有 main() 里那次 write_info 带 cap_port，run()/_info_loop() 里的两次
        #   更新都用默认值 0，于是启动后**两秒内**就把「画面端口：47854」覆盖成
        #   「画面端口：未开启（--no-video）」，用户照着 txt 填端口当然连不上画面。
        self.cap_port = 0
        self.stats = {"clients": 0, "kd": 0, "ku": 0, "tap": 0, "mm": 0,
                      "click": 0, "click_ok": 0, "click_no_win": 0, "ra": 0,
                      "bad": 0, "ping": 0}

    # ---------- 窗口 ----------
    def win(self):
        """找游戏窗口（带缓存 + 时间预算）。

        ★ 为什么要预算：EnumWindows 之后 GetWindowText 会向**窗口线程**发消息，
          万一游戏卡死/假死，这一步会一直等下去 —— 而它跑在中继的连接线程里，
          等于整条输入链路被堵住（脚本点击全停）。所以放进小线程，最多等 LOOKUP_BUDGET，
          超时就沿用上一次的句柄，下次再试。
        """
        if not self.window:
            return 0
        now = time.monotonic()
        if (now - self._win_t) < WIN_CACHE_SEC:
            return self._win
        res = {}

        def _work():
            try:
                res["v"] = find_window(self.window)
            except Exception:
                res["v"] = 0

        th = threading.Thread(target=_work, name="find-window", daemon=True)
        th.start()
        th.join(LOOKUP_BUDGET)
        self._win_t = time.monotonic()
        if "v" in res:
            self._win = int(res["v"])
        elif not self._lookup_warned:
            self._lookup_warned = True
            log("⚠️ 找窗口超时（目标窗口可能假死），先沿用上一次句柄 %s" % self._win)
        return self._win

    def rect(self):
        return client_rect(self.win()) if self.window else None

    # ---------- 键 ----------
    def key_down(self, k):
        with self._lock:
            if k in self._down:
                return True
            self._down.add(k)
        return bool(self.box.key_down(k))

    def key_up(self, k):
        with self._lock:
            self._down.discard(k)
        return bool(self.box.key_up(k))

    def release_all(self):
        with self._lock:
            self._down.clear()
        try:
            return int(self.box.release_all() or 0)
        except Exception:
            return 0

    # ---------- 相对移动（能读光标就闭环） ----------
    def move_rel(self, dx, dy):
        """相对移动。

        ★ 为什么要闭环：Windows 的"提高指针精确度 + 指针速度"会把盒子发的位移**放大**
          （本机实测 3 倍：要 60px 实际走了 181px）。单头模式下盒子就插在本机，
          能读光标，就闭环收敛；双头模式读不到被控机光标，只能原样下发
          （那种情况必须把游戏机的鼠标速度设成 6/11 并关掉"提高指针精确度"）。
        """
        if getattr(self.box, "_remote", False):
            return self.box.mouse_move_rel(dx, dy)
        p0 = self.box.cursor_pos()
        if p0 is None:
            return self.box.mouse_move_rel(dx, dy)
        tx, ty = int(p0[0]) + int(dx), int(p0[1]) + int(dy)
        # ★ 2026-10-18（回路实测）：原来是 6 轮 × 20ms = 最长 120ms，**堵住单连接线程**，
        #   30fps 的移动指令在队列里互相覆盖 —— 实测发 20×(10,6) 只走了 (175,107)。
        #   收敛两轮（每轮 5ms，≤10ms）就够把指针加速的偏差压到很小，
        #   剩下的交给脚本机自己的闭环（它本来每帧都在逼近）。
        for _ in range(2):
            cur = self.box.cursor_pos()
            if cur is None:
                break
            rx, ry = tx - cur[0], ty - cur[1]
            if abs(rx) <= 1 and abs(ry) <= 1:
                return True
            self.box.mouse_rel = None
            self.box.mouse_move_rel(rx, ry)
            time.sleep(0.005)
        return True

    # ---------- 命令 ----------
    def handle(self, conn, line):
        p = line.split()
        if not p:
            return
        op = p[0].upper()
        # ★ 2026-10-19：双头盒子 = 指令由盒子直达游戏机，中继只负责推画面
        #   （INPUT/STATUS/PING/RECT 这些查询照常回答，不受影响）
        if (op in ("KD", "KU", "TAP", "MM", "CLICKC", "ABS", "RA")
                and not bool(getattr(self, "input_on", True))):
            self.stats["skip_noinput"] = self.stats.get("skip_noinput", 0) + 1
            return
        try:
            if op == "HB":
                return
            if op == "INPUT":
                # INPUT 0/1：脚本机按盒子类型切换 —— 双头盒子时中继只推画面
                self.input_on = (len(p) < 2 or str(p[1]).strip() not in ("0", "off", "false"))
                log("键鼠转发已%s（脚本机下发 INPUT %s）"
                    % ("打开" if self.input_on else "关闭", p[1] if len(p) > 1 else "1"))
                return
            if op == "RECT":
                cr = self.rect()
                if cr:
                    # ★ 2026-10-19：多带 2 个数（本机屏幕尺寸）—— 脚本机用采集卡时，
                    #   整屏画面要按"帧宽 / 屏幕宽"的比例把窗口矩形换算过来再裁。
                    _sw = _sh = 0
                    try:
                        _sw = int(ctypes.windll.user32.GetSystemMetrics(0))
                        _sh = int(ctypes.windll.user32.GetSystemMetrics(1))
                    except Exception:
                        _sw = _sh = 0
                    if _sw > 0 and _sh > 0:
                        conn.sendall(("RECT %d %d %d %d %d %d\n"
                                      % (cr[0], cr[1], cr[2], cr[3], _sw, _sh)).encode())
                    else:
                        conn.sendall(("RECT %d %d %d %d\n" % cr).encode())
                else:
                    conn.sendall(b"RECT NONE\n")
                return
            if op == "STATUS":
                cr = self.rect()
                info = {"box": self.box.status_text(),
                        "available": bool(self.box.available),
                        "mouse_ok": bool(getattr(self.box, "mouse_ok", False)),
                        "abs_ok": bool(getattr(self.box, "_abs_ok", False)),
                        "window": bool(self.win()),
                        "rect": list(cr) if cr else None,
                        "stats": dict(self.stats)}
                conn.sendall(("STATUS " + json.dumps(info, ensure_ascii=False) + "\n").encode("utf-8"))
                return
            if op == "RA":
                self.stats["ra"] += 1
                self.release_all()
                return
            if op == "KD" and len(p) >= 2:
                self.stats["kd"] += 1
                self.key_down(p[1])
                return
            if op == "KU" and len(p) >= 2:
                self.stats["ku"] += 1
                self.key_up(p[1])
                return
            if op == "TAP" and len(p) >= 2:
                self.stats["tap"] += 1
                self.key_down(p[1])
                time.sleep(0.06)      # ★ 太短（20ms）会被 HID/游戏合并成"只有抬起"
                self.key_up(p[1])
                return
            if op == "MM" and len(p) >= 3:
                self.stats["mm"] += 1
                self.move_rel(int(p[1]), int(p[2]))
                return
            if op == "ABS" and len(p) >= 3:
                # 屏幕绝对坐标（诊断用，不点击）
                self.box.mouse_move_abs(int(p[1]), int(p[2]))
                return
            if op == "CLICKC" and len(p) >= 3:
                self.stats["click"] += 1
                cx, cy = int(p[1]), int(p[2])
                # CLICKC x y [帧宽 帧高] —— 后面两个是脚本机画面被归一化后的尺寸
                fw = fh = 0
                if len(p) >= 5:
                    try:
                        fw, fh = int(p[3]), int(p[4])
                    except Exception:
                        fw = fh = 0
                if self.window:
                    hwnd = self.win()
                    if not hwnd:
                        # ★ 配了窗口却找不到：**绝不**退化成"点桌面"
                        self.stats["click_no_win"] += 1
                        return
                    # ★ 2026-10-18：帧坐标 -> 客户区像素（DPI 缩放下客户区不是 1366x768）
                    _cr = client_rect(hwnd)
                    cx, cy = scale_frame_to_client(cx, cy, fw, fh, _cr)
                    pt = _POINT(cx, cy)
                    ctypes.windll.user32.ClientToScreen(hwnd, ctypes.byref(pt))
                    ok = self.box.click(None, int(pt.x), int(pt.y))
                else:
                    ok = self.box.click(None, cx, cy)
                if ok:
                    self.stats["click_ok"] += 1
                else:
                    log("⚠️ 点击未执行成功（%d,%d）盒子=%s" % (cx, cy, self.box.status_text()))
                return
            if op == "PING":
                self.stats["ping"] += 1
                conn.sendall(("PONG " + (p[1] if len(p) > 1 else "0") + "\n").encode())
                return
            self.stats["bad"] += 1
            log("未知指令: %r" % (line[:60],))
        except Exception as e:
            self.stats["bad"] += 1
            log("指令失败 %r: %r" % (line[:60], e))

    # ---------- 连接 ----------
    def serve_conn(self, conn, addr):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except Exception:
            pass
        if not self.guard.handshake(conn):
            log("鉴权失败（来自 %s）" % (addr[0],))
            return
        conn.sendall(b"OK\n")
        self.stats["clients"] += 1
        log("脚本机接入 %s:%d（累计 %d 次）" % (addr[0], addr[1], self.stats["clients"]))
        conn.settimeout(0.2)
        last_rx = time.monotonic()
        hb_mark = last_rx
        buf = b""
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    data = None
                except Exception:
                    return
                now = time.monotonic()
                if data:
                    last_rx = now
                    buf += data
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        self.handle(conn, raw.decode("ascii", "replace").strip())
                    if len(buf) > 4096:
                        buf = b""
                elif data == b"":
                    return
                if now - last_rx > HB_TIMEOUT and now - hb_mark > HB_TIMEOUT:
                    hb_mark = now
                    n = self.release_all()
                    if n:
                        log("⚠️ 心跳超时 %.1fs，强制释放 %d 个按键" % (HB_TIMEOUT, n))
                if now - last_rx > SESSION_IDLE:
                    log("会话静默 %.0f 秒，断开等重连" % SESSION_IDLE)
                    return
        finally:
            n = self.release_all()
            log("脚本机断开，强制释放 %d 个按键" % n)

    def run(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(4)
        srv.settimeout(0.5)
        self._srv = srv
        log("盒子中继已监听 %s:%d（窗口=%r）" % (self.host, self.port, self.window))
        log("盒子状态：%s" % self.box.status_text())
        # 指针设置：相对移动会被它放大，绝对点击不受影响 —— 双头模式尤其要知道
        try:
            acc, spd = mouse_settings()
            log("指针设置：加速=%s 速度=%s（相对移动会被放大；绝对点击不受影响）"
                % (acc, spd))
            if acc is not None and int(acc[2]) != 0:
                log("⚠️ 本机开着『提高指针精确度』；双头跨机时请在被控机上关掉它，"
                    "并把指针速度设为 6/11（否则相对移动会被放大）")
        except Exception:
            pass
        # ★ 幽灵模式：状态写进 端口IP.txt（盒子插拔、状态变化时自动更新）
        try:
            write_info(self.port, self.box.status_text(), cap_port=self.cap_port)
            threading.Thread(target=self._info_loop, name="info", daemon=True).start()
        except Exception:
            pass
        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except Exception:
                break
            try:
                self.serve_conn(conn, addr)
            except Exception as e:
                log("连接异常: %r" % (e,))
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        try:
            srv.close()
        except Exception:
            pass

    def _info_loop(self):
        """每 2 秒看一眼盒子状态，变了就更新 端口IP.txt（插拔盒子不用重启）。"""
        last = None
        while not self._stop.is_set():
            try:
                st = self.box.status_text()
                if st != last:
                    write_info(self.port, st, cap_port=self.cap_port)
                    last = st
            except Exception:
                pass
            self._stop.wait(2.0)

    def stop(self):
        self._stop.set()
        try:
            if self._srv:
                self._srv.close()
        except Exception:
            pass
        self.release_all()
        try:
            self.box.close(release=False)
        except Exception:
            pass


# ★ 2026-10-18（用户要求）：单实例 —— 双击两次不会起两个中继，避免两个进程抢
#   同一个盒子句柄 / 同一个端口（实测会表现成"脚本机连上了但点了没反应"）。
_MUTEX_NAME = "Global\\YijianshuBoxRelay_SingleInstance_v1"
_INSTANCE_MUTEX = None          # 必须保持引用，否则互斥体被 GC 释放、单实例失效


def _acquire_single_instance():
    """True = 本进程是唯一实例；False = 已经有一个在跑（本进程应立刻退出）。"""
    global _INSTANCE_MUTEX
    try:
        if os.name != "nt":
            return True
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        h = k32.CreateMutexW(None, 0, _MUTEX_NAME)
        if not h:
            return True                      # 建不出来就不拦，宁可放行
        if k32.GetLastError() == 183:        # ERROR_ALREADY_EXISTS
            try:
                k32.CloseHandle(ctypes.c_void_p(h))
            except Exception:
                pass
            return False
        _INSTANCE_MUTEX = h
        return True
    except Exception:
        return True


def _notify_exited(port):
    """退出确认弹窗：告诉用户"已经真的退出了"（端口释放、txt 已删）。

    ★ 为什么要有：这个程序平时**没有任何窗口**，用户按了 Ctrl+R 之后界面毫无变化，
      很容易以为没退成功、又去双击一次（然后被单实例拦住，更迷惑）。
      这里在**清理完成之后**才弹，所以看到框 = 已经彻底退干净了。

    ★★ 为什么不用 MessageBoxW：这个 exe 是 PER_MONITOR DPI 感知的（见 set_dpi_aware），
       MessageBox 会按 96DPI 的系统字体算宽度、却按当前 DPI（实测 120/144）渲染字体，
       结果**框比字窄、右边被裁掉**（"已释放"变成"已释"）。试过补空格、切线程 DPI
       上下文都不稳，所以这里自己建一个小窗口：尺寸、字体、换行全部按 DPI 算，
       STATIC 用 DT_WORDBREAK 自动换行，永远不会裁。
    """
    try:
        import ctypes.wintypes as _wt
        u = ctypes.windll.user32
        g = ctypes.windll.gdi32
        k = ctypes.windll.kernel32
        try:
            dpi = int(u.GetDpiForSystem())
        except Exception:
            dpi = 96
        s = max(1.0, float(dpi) / 96.0)
        text = ("盒子中继已退出。\n\n"
                "· 端口 %d 已释放\n"
                "· 同一目录的「%s」已删除\n\n"
                "要重新开始：双击「盒子中继.exe」即可。" % (int(port), INFO_NAME))
        W, H = int(430 * s), int(250 * s)
        try:
            sw, sh = int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
        except Exception:
            sw, sh = 1920, 1080
        x, y = max(0, (sw - W) // 2), max(0, (sh - H) // 2)
        hInst = k.GetModuleHandleW(None)
        hfont = g.CreateFontW(int(-15 * s), 0, 0, 0, 400, 0, 0, 0, 0x01, 0, 0, 0, 0,
                              "Microsoft YaHei")
        # ★ 64 位下必须声明这些签名：否则 LPARAM 被当成 c_int、句柄被当成 c_int
        #   （实测报 "OverflowError: int too long to convert"，窗口直接建不出来）
        try:
            u.DefWindowProcW.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                         ctypes.c_size_t, ctypes.c_ssize_t]
            u.DefWindowProcW.restype = ctypes.c_ssize_t
            u.CreateWindowExW.restype = ctypes.c_void_p
            u.CreateWindowExW.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_wchar_p,
                                          ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                                          ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            u.DestroyWindow.argtypes = [ctypes.c_void_p]
            u.DestroyWindow.restype = ctypes.c_bool
            u.PostQuitMessage.argtypes = [ctypes.c_int]
            u.SendMessageW.restype = ctypes.c_ssize_t
            u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint,
                                       ctypes.c_size_t, ctypes.c_ssize_t]
            u.LoadCursorW.restype = ctypes.c_void_p
            u.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            u.RegisterClassW.argtypes = [ctypes.c_void_p]
            u.RegisterClassW.restype = ctypes.c_ushort
            u.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            u.GetClientRect.restype = ctypes.c_bool
            u.GetMessageW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
            u.DispatchMessageW.argtypes = [ctypes.c_void_p]
            u.DispatchMessageW.restype = ctypes.c_ssize_t
            u.TranslateMessage.argtypes = [ctypes.c_void_p]
            u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u.UpdateWindow.argtypes = [ctypes.c_void_p]
            u.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        except Exception:
            pass

        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint,
                                     ctypes.c_size_t, ctypes.c_ssize_t)

        def _proc(hwnd, msg, wp, lp):
            if msg in (0x0111, 0x0010):        # WM_COMMAND / WM_CLOSE -> 关掉
                u.DestroyWindow(hwnd)
                return 0
            if msg == 0x0002:                  # WM_DESTROY -> 结束消息循环
                u.PostQuitMessage(0)
                return 0
            return u.DefWindowProcW(hwnd, msg, wp, lp)

        proc = WNDPROC(_proc)                  # 必须保引用，否则回调被 GC

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [("style", ctypes.c_uint), ("lpfnWndProc", WNDPROC),
                        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                        ("hInstance", ctypes.c_void_p), ("hIcon", ctypes.c_void_p),
                        ("hCursor", ctypes.c_void_p), ("hbrBackground", ctypes.c_void_p),
                        ("lpszMenuName", ctypes.c_wchar_p),
                        ("lpszClassName", ctypes.c_wchar_p)]

        cls = "BoxRelayByeWnd"
        wc = WNDCLASSW()
        wc.lpfnWndProc = proc
        wc.hInstance = hInst
        wc.hCursor = u.LoadCursorW(None, ctypes.c_void_p(32512))   # IDC_ARROW
        wc.hbrBackground = ctypes.c_void_p(6)                      # COLOR_WINDOW+1
        wc.lpszClassName = cls
        try:
            u.RegisterClassW(ctypes.byref(wc))
        except Exception:
            pass

        WS_POPUP, WS_CAPTION, WS_SYSMENU, WS_VISIBLE = 0x80000000, 0x00C00000, 0x00080000, 0x10000000
        hwnd = u.CreateWindowExW(0x00000008 | 0x00040000, cls, "盒子中继",
                                 WS_POPUP | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
                                 x, y, W, H, None, None, hInst, None)
        if not hwnd:
            return
        # ★ SS_LEFT 就是 0；之前写成 1 其实是 SS_CENTER（文字居中、行首的"·"会被甩到左边）
        # ★ 子控件按**客户区**算（窗口高包含标题栏，按窗口高算按钮会被底部切掉）
        class _RECT(ctypes.Structure):
            _fields_ = [("l", ctypes.c_long), ("t", ctypes.c_long),
                        ("r", ctypes.c_long), ("b", ctypes.c_long)]
        _cr = _RECT()
        try:
            u.GetClientRect(hwnd, ctypes.byref(_cr))
            cw, ch = int(_cr.r - _cr.l), int(_cr.b - _cr.t)
        except Exception:
            cw, ch = W, H
        if cw <= 50 or ch <= 50:
            cw, ch = W, H
        st = u.CreateWindowExW(0, "STATIC", text,
                               0x40000000 | 0x10000000 | 0x00000000,   # WS_CHILD|WS_VISIBLE|SS_LEFT
                               int(18 * s), int(16 * s),
                               cw - int(36 * s), ch - int(72 * s),
                               hwnd, None, hInst, None)
        u.SendMessageW(st, 0x0030, hfont, 1)          # WM_SETFONT
        btn = u.CreateWindowExW(0, "BUTTON", "确定",
                                0x40000000 | 0x10000000,       # WS_CHILD|WS_VISIBLE
                                cw - int(116 * s), ch - int(52 * s),
                                int(96 * s), int(32 * s),
                                hwnd, ctypes.c_void_p(1), hInst, None)   # IDOK=1
        u.SendMessageW(btn, 0x0030, hfont, 1)
        u.ShowWindow(hwnd, 5)          # SW_SHOW
        u.UpdateWindow(hwnd)
        try:
            u.SetForegroundWindow(hwnd)
        except Exception:
            pass
        msg = _wt.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u.TranslateMessage(ctypes.byref(msg))
            u.DispatchMessageW(ctypes.byref(msg))
    except Exception:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="易键鼠盒子中继（游戏机上跑）")
    ap.add_argument("--port", type=int, default=47653)
    ap.add_argument("--token", default="",
                    help="配对码；留空=HALCYON_LAN_TOKEN 环境变量（脚本机那边同样留空即可）")
    ap.add_argument("--window", default="冒险岛怀旧服", help="游戏窗口标题子串（只推这个窗口）")
    # ★ 2026-10-19（用户要求）：画面推流并进中继 —— 游戏机上只跑这一个程序。
    ap.add_argument("--cap-port", type=int, default=47654, help="画面推流端口（默认 47654）")
    ap.add_argument("--no-video", action="store_true", help="不推画面（有采集卡时用）")
    ap.add_argument("--cap-fps", type=int, default=30, help="推流目标帧率（默认 30）")
    ap.add_argument("--cap-quality", type=int, default=80, help="JPEG 质量（默认 80）")
    ap.add_argument("--input", default="on", choices=("on", "off"),
                    help="on=转发键鼠（单头盒子）；off=只推画面（双头盒子，指令由盒子直达）")
    ap.add_argument("--target-res", default="", help="被控机分辨率 WxH，如 1366x768")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--dll-dir", default="")
    a = ap.parse_args(argv)

    # ★ 单实例：已经在跑就直接静默退出（幽灵软件，不弹窗、不改 txt）
    if not _acquire_single_instance():
        log("已经有一个中继在跑，本实例退出（单实例保护）")
        return 0

    set_dpi_aware()
    res = None
    if a.target_res:
        try:
            w, h = a.target_res.lower().split("x")
            res = (int(w), int(h))
        except Exception:
            log("--target-res 格式应为 1366x768，已忽略")
    # msdk.dll 可能被打进 exe（解压目录），也可能与 exe 放在一起
    dll_dir = a.dll_dir
    if not dll_dir:
        for _c in (code_dir(), exe_dir(), os.path.join(exe_dir(), "input_driver")):
            try:
                if os.path.exists(os.path.join(_c, "msdk.dll")):
                    dll_dir = _c
                    break
            except Exception:
                continue
    relay = BoxRelay(a.port, a.token, window=a.window, target_res=res,
                     host=a.host, dll_dir=(dll_dir or None))
    # ★★ 2026-10-19（用户要求）：画面推流并进中继 —— 游戏机上只跑这一个程序。
    #   · 单头盒子：中继同时转发键鼠 + 推画面；
    #   · 双头盒子（--input off）：中继只推画面，键鼠由双头盒子直达游戏机。
    relay.input_on = (str(a.input).lower() != "off")
    if not relay.input_on:
        log("键鼠转发已关闭（--input off）：本机只推画面，指令由双头盒子直达")
    _pusher = None
    relay.cap_port = (0 if a.no_video else int(a.cap_port))
    if not a.no_video:
        try:
            import video_push as _vp
            _vp.set_log(log)
            from video_push import ScreenPusher
            _pusher = ScreenPusher(int(a.cap_port), 0.0, int(a.cap_quality), 1.0, 1,
                                   window=str(a.window or ""),
                                   token=(a.token or DEFAULT_TOKEN),
                                   target_fps=int(a.cap_fps), min_fps=0)
            log("画面端口已监听 %d（脚本机「画面来源=局域网推流」填本机 IP + 这个端口）"
                % int(a.cap_port))
            _pusher.start()
        except Exception as _ve:
            log("⚠️ 画面推流启动失败（键鼠照常可用）：%r" % (_ve,))
            try:
                import traceback as _tb
                for _ln in _tb.format_exc().splitlines()[-6:]:
                    log("   " + _ln)
            except Exception:
                pass
            _pusher = None
    else:
        log("已用 --no-video 关闭画面推流（有采集卡时用）")
    log("盒子：%s" % relay.box.status_text())
    log("提示：脚本机那边把【输入方式】选成 双机·网络，IP 填本机 IP，端口 %d"
        % a.port)
    if relay.cap_port > 0:
        log("提示：画面那边「画面来源=局域网推流」，IP 同上，端口 %d"
            % int(relay.cap_port))
    # ★ 幽灵模式：先写好 端口IP.txt，再挂全局热键，然后才进监听循环
    try:
        write_info(a.port, relay.box.status_text(), cap_port=relay.cap_port)
        log("已写 %s" % info_path())
    except Exception:
        pass
    # ★ 2026-10-18（用户要求）：用快捷键退出后弹一个确认框 —— 幽灵软件平时什么都看不见，
    #   退出时得让用户确认"它真的停了"，否则会以为还挂着。
    _stopped_by_hotkey = threading.Event()

    def _on_hotkey():
        _stopped_by_hotkey.set()
        relay.stop()

    _hk = start_hotkey(_on_hotkey)
    try:
        relay.run()
    except KeyboardInterrupt:
        _stopped_by_hotkey.set()
    finally:
        relay.stop()
        remove_info()
        log("已退出（%s），%s 已删除" % (HOTKEY_DESC, INFO_NAME))
        if _stopped_by_hotkey.is_set():
            _notify_exited(a.port)


if __name__ == "__main__":
    main()
