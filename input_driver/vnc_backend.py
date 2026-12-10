# -*- coding: utf-8 -*-
"""VNC 输入后端：把鼠标/键盘直接通过 RFB 协议打到游戏机。

★ 2026-10-21（用户要求）：
  "VNC 本来就自带指令传输" —— 连上 VNC 之后，脚本的键鼠指令不用再过键鼠盒子，
  直接走 VNC 的 PointerEvent / KeyEvent，服务端（游戏机上的 RealVNC）收到后
  就是**游戏机本机的输入**。少一层硬件、少一套驱动，链路最简单。

约定：
  · 坐标一律用脚本侧的**画面坐标**（默认 1366x768，和识别/点击同一套），
    这里按 VNC 服务端的真实帧缓冲尺寸自动换算；
  · 键名与输入模块其它后端完全同名（"a" / "ctrl" / "up" / "f1" ...）；
  · 只负责发，不读画面（input_only 连接），断了会自己重连。

限制（写在这里免得以后猜）：
  · VNC 服务端注入的是 SendInput 级别的输入。绝大多数游戏（含冒险岛）能收到；
    个别用 Raw Input 独占的游戏可能收不到 —— 那种情况请继续用键鼠盒子。
  · 需要 VNC 服务端允许远程输入（RealVNC 默认允许）。
"""
import threading
import time


# 键名 -> X11 keysym（RFB KeyEvent 用的就是 keysym）
_KEYSYM = {
    "esc": 0xFF1B, "tab": 0xFF09, "backspace": 0xFF08,
    "enter": 0xFF0D, "numpadenter": 0xFF0D, "space": 0x20,
    "ctrl": 0xFFE3, "lctrl": 0xFFE3, "rctrl": 0xFFE4,
    "shift": 0xFFE1, "lshift": 0xFFE1, "rshift": 0xFFE2,
    "alt": 0xFFE9, "lalt": 0xFFE9, "ralt": 0xFFEA,
    "lwin": 0xFFEB, "rwin": 0xFFEC,
    "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54,
    "home": 0xFF50, "end": 0xFF57, "pgup": 0xFF55, "pgdn": 0xFF56,
    "ins": 0xFF63, "del": 0xFFFF,
    "capslock": 0xFFE5, "numlock": 0xFF7F, "scrolllock": 0xFF14,
    "f1": 0xFFBE, "f2": 0xFFBF, "f3": 0xFFC0, "f4": 0xFFC1,
    "f5": 0xFFC2, "f6": 0xFFC3, "f7": 0xFFC4, "f8": 0xFFC5,
    "f9": 0xFFC6, "f10": 0xFFC7, "f11": 0xFFC8, "f12": 0xFFC9,
    "numpad0": 0xFFB0, "numpad1": 0xFFB1, "numpad2": 0xFFB2, "numpad3": 0xFFB3,
    "numpad4": 0xFFB4, "numpad5": 0xFFB5, "numpad6": 0xFFB6, "numpad7": 0xFFB7,
    "numpad8": 0xFFB8, "numpad9": 0xFFB9,
    "numpadadd": 0xFFAB, "numpadsub": 0xFFAD, "numpaddiv": 0xFFAF, "numpaddot": 0xFFAE,
    "-": 0x2D, "=": 0x3D, "[": 0x5B, "]": 0x5D, ";": 0x3B, "'": 0x27,
    chr(96): 0x60, chr(92): 0x5C, ",": 0x2C, ".": 0x2E, "/": 0x2F,
}


def keysym_of(key):
    """键名 -> X11 keysym；不认识返回 None。"""
    k = str(key or "").strip().lower()
    if not k:
        return None
    if k in _KEYSYM:
        return _KEYSYM[k]
    if len(k) == 1:
        return ord(k)
    return None


class VncInputBackend(object):
    """用 VNC 的 RFB 通道发键鼠。"""

    name = "vnc"

    def __init__(self, host="", port=5900, password="", frame_size=(1366, 768),
                 log=None, auto_connect=True, crop_frac=None):
        self.host = str(host or "").strip()
        self.port = int(port or 5900)
        self.password = str(password or "")
        self._frame = (max(1, int(frame_size[0])), max(1, int(frame_size[1])))
        # ★ 2026-10-22：VNC 传整个桌面 + 界面里「框选游戏画面」时，指针必须映射到框内，
        #   否则点下去位置会偏（框外的地方）。
        self._crop = None
        self.set_crop_frac(crop_frac)
        self._log = log
        self.available = False
        self.mouse_ok = False
        self.last_error = ""
        self._client = None
        self._lock = threading.RLock()
        self._buttons = 0
        self._down = set()
        self._pos = (0, 0)
        self._t_reconnect = 0.0
        self._connecting = False
        if auto_connect and self.host:
            # ★ 2026-10-21（自查发现）：connect() 是阻塞的（socket 建连最长 4 秒 + 握手），
            #   而这里会在**界面线程**上被调用 —— 游戏机没开机时整个界面会卡住。
            #   所以第一次连接也丢到后台线程。
            try:
                threading.Thread(target=self._connect_bg, daemon=True,
                                 name="vnc-in-conn").start()
            except Exception:
                pass

    # ---------------- 连接 ----------------
    def set_log(self, fn):
        self._log = fn

    def _say(self, msg, warn=False):
        try:
            if self._log:
                self._log(("⚠️ " if warn else "") + str(msg))
        except Exception:
            pass

    def connect(self):
        """连上 VNC（只发指令，不要画面）。"""
        try:
            from vnc_source import VncClient
        except Exception:
            try:
                from vision_module.vnc_source import VncClient
            except Exception as e:
                self.last_error = "VNC 模块加载失败：%r" % (e,)
                self.available = False
                return False
        with self._lock:
            try:
                if self._client is not None:
                    try:
                        self._client.close()
                    except Exception:
                        pass
                c = VncClient(self.host, self.port, self.password, timeout=4.0,
                              shared=True, name="VNC-input", input_only=True)
                c.open()
                self._client = c
                self.available = bool(getattr(c, "connected", False))
                self.mouse_ok = self.available
                self.last_error = "" if self.available else "连接失败"
                if self.available:
                    w, h = c.fb_size()
                    self._say("🖱️ VNC 输入已连上 %s:%d（帧缓冲 %dx%d）"
                              % (self.host, self.port, w, h))
                return self.available
            except Exception as e:
                self.last_error = repr(e)
                self._client = None
                self.available = False
                self.mouse_ok = False
                self._say("VNC 输入连接失败：%s" % (self.last_error,), warn=True)
                return False

    def _connect_bg(self):
        self._connecting = True
        try:
            self.connect()
        finally:
            self._connecting = False

    def _ensure(self):
        """能用就直接用；断了在**后台**重连（绝不在界面线程上等网络）。"""
        if self.available and self._client is not None:
            return True
        now = time.monotonic()
        if self._connecting or (now - self._t_reconnect) < 2.0:
            return False
        self._t_reconnect = now
        try:
            threading.Thread(target=self._connect_bg, daemon=True,
                             name="vnc-in-reconn").start()
        except Exception:
            return False
        return False

    def close(self, release=True):
        with self._lock:
            try:
                if release:
                    self.release_all()
            except Exception:
                pass
            try:
                if self._client is not None:
                    self._client.close()
            except Exception:
                pass
            self._client = None
            self.available = False
            self.mouse_ok = False

    # ---------------- 坐标换算 ----------------
    def set_frame_size(self, w, h):
        try:
            self._frame = (max(1, int(w)), max(1, int(h)))
        except Exception:
            pass

    def set_crop_frac(self, crop_frac=None):
        """设置"画面只显示整屏的一块"的比例（0~1），键鼠跟着映射到这块里。"""
        c = None
        try:
            if crop_frac and len(crop_frac) == 4:
                x0, y0, x1, y1 = [float(v) for v in crop_frac]
                if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
                    c = (x0, y0, x1, y1)
        except Exception:
            c = None
        self._crop = c
        return c

    def _to_fb(self, x, y):
        w, h = self._frame
        fw, fh = (0, 0)
        try:
            fw, fh = self._client.fb_size()
        except Exception:
            pass
        fw = fw or w
        fh = fh or h
        fx = float(x) / float(w)
        fy = float(y) / float(h)
        if self._crop:
            x0, y0, x1, y1 = self._crop
            fx = x0 + fx * (x1 - x0)
            fy = y0 + fy * (y1 - y0)
        return (int(round(fx * fw)), int(round(fy * fh)))

    # ---------------- 鼠标 ----------------
    def cursor_pos(self):
        return None                      # 光标在游戏机上，本机读不到

    def mouse_move_abs(self, x, y):
        if not self._ensure():
            return False
        try:
            fx, fy = self._to_fb(x, y)
            self._client.pointer(fx, fy, self._buttons)
            self._pos = (int(x), int(y))
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    def move_to(self, x, y):
        return self.mouse_move_abs(x, y)

    def mouse_move_rel(self, dx, dy):
        x = int(self._pos[0]) + int(dx)
        y = int(self._pos[1]) + int(dy)
        return self.mouse_move_abs(x, y)

    def _down_button(self, button="left"):
        if not self._ensure():
            return False
        bit = {"left": 1, "middle": 2, "right": 4}.get(str(button).lower(), 1)
        self._buttons |= bit
        try:
            fx, fy = self._to_fb(*self._pos)
            self._client.pointer(fx, fy, self._buttons)
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    def _up_button(self, button="left"):
        if not self._ensure():
            return False
        bit = {"left": 1, "middle": 2, "right": 4}.get(str(button).lower(), 1)
        self._buttons &= ~bit
        try:
            fx, fy = self._to_fb(*self._pos)
            self._client.pointer(fx, fy, self._buttons)
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    def mouse_down(self, *args, **kw):
        """兼容接口：mouse_down(hwnd, x, y) 或 mouse_down(button)。"""
        if len(args) >= 3 and not self.mouse_move_abs(args[1], args[2]):
            return False
        return self._down_button(kw.get("button", "left"))

    def mouse_up(self, *args, **kw):
        """兼容接口：mouse_up() 抬起左键（可传 button=）。"""
        return self._up_button(kw.get("button", "left"))

    def click(self, *args, **kw):
        """兼容 InputManager 的调用约定：click(hwnd, x, y) —— hwnd 忽略（坐标是画面坐标）。"""
        if len(args) >= 3:
            _hwnd, x, y = args[0], args[1], args[2]
        elif len(args) == 2:
            x, y = args[0], args[1]
        else:
            return False
        button = kw.get("button", "left")
        hold = float(kw.get("hold", 0.02))
        if not self.mouse_move_abs(x, y):
            return False
        if not self._down_button(button):
            return False
        if hold > 0:
            time.sleep(hold)
        return self._up_button(button)

    def wheel(self, clicks=1):
        """滚轮：RFB 里是"按一下 4/5 号键"（8=上，16=下）。"""
        if not self._ensure():
            return False
        n = int(clicks or 1)
        bit = 8 if n > 0 else 16
        try:
            fx, fy = self._to_fb(*self._pos)
            for _ in range(max(1, abs(n))):
                self._client.pointer(fx, fy, self._buttons | bit)
                self._client.pointer(fx, fy, self._buttons)
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    # ---------------- 键盘 ----------------
    def key_down(self, key):
        ks = keysym_of(key)
        if ks is None or not self._ensure():
            return False
        try:
            self._client.key_event(ks, True)
            self._down.add(str(key).strip().lower())
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    def key_up(self, key):
        ks = keysym_of(key)
        if ks is None or not self._ensure():
            return False
        try:
            self._client.key_event(ks, False)
            self._down.discard(str(key).strip().lower())
            return True
        except Exception as e:
            self.last_error = repr(e)
            self.available = False
            return False

    def press(self, key, hold=0.03):
        if not self.key_down(key):
            return False
        time.sleep(max(0.0, hold))
        return self.key_up(key)

    def tap(self, key):
        return self.press(key)

    def release_all(self):
        ok = True
        for k in list(self._down):
            try:
                ok = self.key_up(k) and ok
            except Exception:
                ok = False
        if self._buttons:
            try:
                self._buttons = 0
                if self._client is not None:
                    fx, fy = self._to_fb(*self._pos)
                    self._client.pointer(fx, fy, 0)
            except Exception:
                ok = False
        return ok

    def status_text(self):
        if self.available:
            return "VNC 输入已连接"
        return "VNC 输入未连接" + (("（%s）" % self.last_error) if self.last_error else "")
