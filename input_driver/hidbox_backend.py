# -*- coding: utf-8 -*-
"""HID 盒子后端：把键鼠指令发给客户自备的硬件 HID 盒子（局域网 UDP 为主，可选 TCP）。

一句话定位
==========
盒子插在**游戏机**上，对游戏机来说它就是一个真实的 USB 键鼠；脚本机（本程序）
只把指令发给盒子。对 InputManager 来说，本后端和本机驱动后端
（interception_backend.py）、双机网络后端（net_backend.py）**接口完全一致**，
主脚本一行都不用改。

★ 本项目仍然只有三条输入通道：本机驱动 / 双机网络 / HID 盒子。
  客户没有盒子就选「本机 · 驱动输入」，本后端连一个网络包都不会发出去。

接口（与 InterceptionBackend 完全一致，另有盒子专属的几个）
-----------------------------------------------------------
    available             已配置 且 最近一次探测成功（且其后没有发送失败）
    mouse_ok              盒子一定有鼠标能力，恒为 True（仅为接口对齐）
    configure(ip, port, proto="kmbox_net", timeout=0.05, uuid=None, transport=None)
    test_connection()     -> (ok: bool, detail: str)   给界面「测试连接」用
    click(hwnd, x, y)     客户区坐标（与本机驱动后端同一套换算）
    key_down(key) / key_up(key) / tap(key)
    mouse_move_rel(dx, dy)
    release_all()         逐个 up + 最后再发一次"全部松开"
    close()
    status_text()         -> 「未配置 / 已连接 / 未连接：<原因>」给界面显示

===========================================================================
★★★  换一个不同型号的盒子：只需要改下面这两个函数  ★★★
===========================================================================
    HidBoxBackend._encode(cmd, **kw)   发送：把一条语义指令编成字节帧
    HidBoxBackend._decode(resp)        接收：把盒子的回话解析成 {"ok": bool, ...}

  语义指令只有 5 种（所有协议适配都只需要处理这 5 种）：

    "connect"      连接/握手探测。kw: 无
    "move"         鼠标移动。kw: dx, dy（相对）, abs=(x, y)（绝对屏幕像素，可选）
    "button"       鼠标按键。kw: button="left"/"right"/"middle", down=True/False
    "key"          键盘事件。kw: name="right"（键名）, down=True/False,
                               mods=["ctrl", ...]（事件后仍按住的修饰键名）,
                               keys=["right", ...]（事件后仍按住的普通键名）
    "release_all"  全部松开。kw: 无

  ★ _encode 可以返回一帧 bytes，也可以返回 [bytes, ...]（一条语义指令对应多帧，
    例如"单击"= 按下帧 + 抬起帧）。

  最简单的通用格式示例（就是本文件里的 "ascii" 协议，纯文本 + "\\n"）：

    MOVE <dx> <dy>                  鼠标相对移动
    ABS <x> <y>                     鼠标绝对移动（屏幕像素；很多盒子不支持）
    CLICK <left|right|middle>       单击（按下+抬起）
    HOLD <left|right|middle> <1|0>  按下/松开鼠标键
    KEY <down|up> <键名>            按下/松开键盘
    RELEASEALL                      全部松开
    PING                            探测连接

  只要把 _encode / _decode 改成你自己盒子的格式，其它代码（客户区坐标换算、
  按下集合维护、失败日志 15 秒冷却、连接状态、测试连接、断线探测）全都不用动。

===========================================================================
默认协议：KMBox Net 公开帧结构（proto="kmbox_net"，界面写作「标准协议（常用盒子）」）
===========================================================================
来源（公开资料，2026 年查证）：
  · 官方 wiki（API 说明；init(ip, port, mac) 必须先调用成功）：
    https://www.kmbox.top/wiki_doc/kmboxNet/site/python/
  · 官方/社区 C++ demo（包头 + 键鼠结构体 + 命令码 + 回包校验逻辑）：
    https://github.com/OzymoGit/Kmbox-net-document
        Demo/c demo/NetConfig/kmboxNet.h 与 kmboxNet.cpp
  · 机读文档（HID 键码表、move 为相对移动、init 必填）：
    https://github.com/OzymoGit/Kmbox-net-document  README.me
  · 社区 Rust 实现（同类帧结构、命令码一致）：
    https://docs.rs/kmbox-net/0.1.0/src/kmbox_net/protocol.rs.html

帧结构（小端 little-endian）：
  包头 16 字节：  mac(u32) | rand(u32) | indexpts(u32) | cmd(u32)
    · mac       盒子机器码（盒子自己的显示屏上会显示，例如 12345 / 06BE5C53）。
                官方要求 init(ip, port, mac) 先调用成功，否则盒子不接收指令。
    · rand      随机混淆值，官方 demo 每条指令都重新 rand()。
    · indexpts  指令序号，从 1 开始每条 +1；盒子回包会原样带回，
                回包与请求的 cmd/indexpts 不一致就当失败（官方 NetRxReturnHandle 逻辑）。
                connect 那一条用 0。
    · cmd       命令码：
                  connect        0xaf3c2828   （只发 16 字节包头，等盒子回一包）
                  mouse_move     0xaede7345
                  mouse_left     0x9823ae8d
                  mouse_right    0x238d8212
                  mouse_middle   0x97a3ae8d
                  keyboard_all   0x123c2c2f
  鼠标载荷 soft_mouse_t = 14 个 int32（56 字节）：
    button(按键位掩码 1=左 2=右 4=中) | x(i32 相对位移) | y(i32 相对位移)
    | wheel(i32) | point[10](预留/贝塞尔控制点)
  键盘载荷 soft_keyboard_t = 12 字节：
    ctrl(1 字节修饰键位掩码：bit0 左Ctrl bit1 左Shift bit2 左Alt bit3 左Win
         bit4 右Ctrl bit5 右Shift bit6 右Alt bit7 右Win)
    resvel(1 字节保留，填 0)
    button[10]（当前按下的普通键，USB HID Usage ID，0 = 空位）
  键码用 **USB HID Usage ID**： a=4 … z=29，1=30 … 0=39，空格=44，
    右=79 左=80 下=81 上=82，左Ctrl=224 … 右Win=231。

★★ 以上帧结构来自公开资料，**未在实物上验证**：本项目测试环境没有盒子，
   全部自测都用假 socket 断言字节。文件里所有 `# TODO 需实物确认` 的地方，
   拿到盒子后要对着抓包 / 官方工具逐条核一遍。

已知限制（只能拿实物才能验证）
==============================
1. 盒子只提供【相对】鼠标移动（官方 move(x,y) 就是相对位移，没有绝对坐标）。
   所以本后端的 click(hwnd, x, y) 先把客户区坐标按 interception_backend.click()
   的同一套公式（客户区 -> 屏幕 -> 0..65535 归一）换算，再折回屏幕像素，
   然后**用绝对坐标差算相对位移**（自己维护上一次位置 _last_x/_last_y）。
   第一次点击时若还不知道盒子那边鼠标在哪，会退而读一次本机光标位置
   （GetCursorPos）当基准 —— 盒子插在**脚本机自己**上时这是准的；
   盒子插在**另一台游戏机**上时基准只是猜测（只有盒子知道那边的鼠标在哪），
   前几次点击可能偏，之后靠相对位移累积就稳定了。
   TODO 需实物确认：盒子侧鼠标是否受 Windows 指针加速/两轴串扰影响。
2. UDP 发送成功 ≠ 盒子真的收到（UDP 没有确认）。所以 available **只由探测回包**
   （test_connection / recheck_hidbox）决定，不会因为一次 sendto 成功就点亮。
   TODO 需实物确认：断电/拔网线后盒子的回包行为，复位后是否要重新握手。
3. 官方 C++ demo 每条指令后都等一包回执；社区 Rust 实现只对 connect 等回执。
   本后端采用"指令只发不等回执"（否则每帧都要被 50ms 超时拖慢）。
   TODO 需实物确认：是否某些固件必须等到回执才真正执行指令。
4. 机器码（mac）有的固件会校验、有的可能不校验；未填时按 0 发送，
   并如实把"可能连不上"报到界面上（不会假装已连接）。
5. TCP（proto/transport="tcp"）下的帧边界未在实物上验证：这里按"一帧一包"
   直接 sendall，不加长度前缀。
   TODO 需实物确认：TCP 模式是否需要长度前缀/粘包处理；需要时改 _encode/_decode。
"""
import random
import socket
import struct
import threading
import time

try:
    import ctypes
except Exception:                       # pragma: no cover - 非 Windows 才会走到
    ctypes = None

# 同一条"没有输入/发送失败"的原因最多 15 秒报一次，避免每帧刷屏（与 input_manager 一致）
WARN_COOLDOWN = 15.0

# ---------------------------------------------------------------------------
# 默认协议（KMBox Net）常量 —— 见文件头「来源」
# ---------------------------------------------------------------------------
KMBOX_CMD_CONNECT = 0xAF3C2828
KMBOX_CMD_MOUSE_MOVE = 0xAEDE7345
KMBOX_CMD_MOUSE_LEFT = 0x9823AE8D
KMBOX_CMD_MOUSE_RIGHT = 0x238D8212
KMBOX_CMD_MOUSE_MIDDLE = 0x97A3AE8D
KMBOX_CMD_KEYBOARD_ALL = 0x123C2C2F

KMBOX_MOUSE_BUTTON_BIT = {"left": 0x01, "right": 0x02, "middle": 0x04}
KMBOX_BUTTON_CMD = {"left": KMBOX_CMD_MOUSE_LEFT,
                    "right": KMBOX_CMD_MOUSE_RIGHT,
                    "middle": KMBOX_CMD_MOUSE_MIDDLE}
KMBOX_HEADER = struct.Struct("<IIII")           # mac, rand, indexpts, cmd
KMBOX_MOUSE_PAYLOAD = struct.Struct("<14i")     # button,x,y,wheel,point[10]
KMBOX_KEY_PAYLOAD = struct.Struct("<BB10B")     # ctrl,resvel,button[10]

# 键名 -> USB HID Usage ID（键名与 interception_backend 的 _SCAN_MAP 保持一致，
# 这样脚本里用的 key 名字两条通道通用）。
_HID_MAP = {
    "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
    "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
    "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
    "y": 28, "z": 29,
    "1": 30, "2": 31, "3": 32, "4": 33, "5": 34, "6": 35, "7": 36, "8": 37,
    "9": 38, "0": 39,
    "enter": 40, "esc": 41, "backspace": 42, "tab": 43, "space": 44,
    "-": 45, "=": 46, "[": 47, "]": 48, "\\": 49, ";": 51, "'": 52, "`": 53,
    ",": 54, ".": 55, "/": 56, "capslock": 57,
    "f1": 58, "f2": 59, "f3": 60, "f4": 61, "f5": 62, "f6": 63, "f7": 64,
    "f8": 65, "f9": 66, "f10": 67, "f11": 68, "f12": 69,
    "printscreen": 70, "scrolllock": 71, "pause": 72,
    "ins": 73, "home": 74, "pgup": 75, "del": 76, "end": 77, "pgdn": 78,
    "right": 79, "left": 80, "down": 81, "up": 82,
    "numlock": 83, "numpaddiv": 84, "numpadmul": 85, "numpadsub": 86,
    "numpadadd": 87, "numpadenter": 88,
    "numpad1": 89, "numpad2": 90, "numpad3": 91, "numpad4": 92, "numpad5": 93,
    "numpad6": 94, "numpad7": 95, "numpad8": 96, "numpad9": 97, "numpad0": 98,
    "numpaddot": 99,
    # 修饰键（HID 224..231）
    "ctrl": 224, "lctrl": 224, "shift": 225, "lshift": 225, "alt": 226,
    "lalt": 226, "lwin": 227, "rctrl": 228, "rshift": 229, "ralt": 230,
    "rwin": 231,
}
# HID 修饰键码 -> ctrl 字节里的位
_HID_MOD_BIT = {224: 0x01, 225: 0x02, 226: 0x04, 227: 0x08,
                228: 0x10, 229: 0x20, 230: 0x40, 231: 0x80}

# 协议内部值 <-> 界面中文名（界面**不许**出现任何英文设备名）
PROTO_LABELS = {
    "kmbox_net": "标准协议（常用盒子）",
    "ascii": "通用文本协议",
}
PROTO_LABELS_REV = {v: k for k, v in PROTO_LABELS.items()}
DEFAULT_PROTO = "kmbox_net"
DEFAULT_PORT = 6234          # 官方 wiki 例子里盒子显示屏上的端口就是这种值，可改


def proto_of(value):
    """界面中文名 / 历史别名 -> 内部协议值（kmbox_net / ascii）。"""
    s = str(value or "").strip()
    if s in PROTO_LABELS:
        return s
    if s in PROTO_LABELS_REV:
        return PROTO_LABELS_REV[s]
    low = s.lower().replace("-", "_").replace(" ", "_")
    if low in ("ascii", "ascii_text", "text", "generic", "通用", "通用文本", "通用文本协议"):
        return "ascii"
    return DEFAULT_PROTO


def proto_label(proto):
    """内部协议值 -> 界面中文名。"""
    return PROTO_LABELS.get(proto_of(proto), PROTO_LABELS[DEFAULT_PROTO])


def _short_reason(e):
    """把 socket 异常翻成人话（界面状态行不许出现英文报错原文）。"""
    t = ""
    try:
        t = str(e)
    except Exception:
        t = ""
    if not t:
        t = type(e).__name__
    low = t.lower()
    if "timed out" in low or "timeout" in low:
        return "超时"
    if "refused" in low:
        return "对方拒绝连接"
    if "unreachable" in low or "network is" in low:
        return "网络不可达"
    if "getaddrinfo" in low or "name or service" in low:
        return "地址解析失败"
    return t[:60]


if ctypes is not None:
    class _POINT(ctypes.Structure):
        """Windows POINT（与 interception_backend 里的同一套）。"""
        _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]
else:                                              # pragma: no cover
    _POINT = None


class HidBoxBackend:
    """客户自备 HID 盒子后端。接口与 InterceptionBackend 完全一致。

    自测友好：sender / receiver / clock / rng / socket_factory / user32 /
    cursor_pos 都可以注入（见 __init__ 参数说明），自测时用假 sender 断言字节，
    绝不真的往网络发指令、也绝不注入键鼠。
    """
    name = "hidbox"

    def __init__(self, sender=None, receiver=None, clock=None, rng=None,
                 socket_factory=None, user32=None, cursor_pos=None, log=None):
        """
        sender(data: bytes) -> bool     发送一帧；None = 用真实 socket
        receiver(timeout: float) -> bytes | None
                                        收一帧（只有 test_connection 用）；
                                        None = 用真实 socket
        clock() -> float                单调时钟；None = time.monotonic
        rng() -> int                    包头 rand 的来源；None = 随机（自测注入固定值）
        socket_factory(family, type)    造 socket；None = socket.socket
        user32                          假 user32（自测注入；None = ctypes.windll.user32）
        cursor_pos() -> (x, y) | None   读本机光标；None = GetCursorPos
        log(msg)                        日志回调；None = print
        """
        self.ip = ""
        self.port = 0
        self.proto = DEFAULT_PROTO
        self.transport = "udp"
        self.timeout = 0.05
        self.uuid = ""                  # 盒子机器码（盒子上会显示；可留空）
        self.available = False          # 已配置 且 最近一次探测成功且其后没发送失败
        self.mouse_ok = True            # 盒子一定有鼠标能力（仅为接口对齐）
        self.click_hold = 0.02          # 按下与抬起之间的间隔（自测可设 0）
        self.stats = {"sent": 0, "errors": 0, "fails": 0, "last_error": ""}
        self.last_detail = "未配置"
        self._send_fn = sender
        self._recv_fn = receiver
        self._clock = clock or time.monotonic
        self._rng = rng or (lambda: random.randrange(1, 0x7FFFFFFF))
        self._socket_factory = socket_factory
        self._user32 = user32
        self._cursor_pos_fn = cursor_pos
        self._log = log
        self._sock = None
        self._lock = threading.RLock()
        self._index = 0                 # indexpts
        self._mods = []                 # 当前按住的修饰键名（按按下顺序）
        self._keys = []                 # 当前按住的普通键名（按按下顺序）
        self._last_x = None             # 上一次鼠标绝对屏幕坐标（算相对位移用）
        self._last_y = None
        self._warn_key = ""
        self._last_warn = 0.0

    # ------------------------------------------------ 配置 / 生命周期
    def set_log(self, fn):
        self._log = fn

    def configured(self):
        """ip + port 都填了才算配置过（配置过不代表连得上）。"""
        try:
            return bool(str(self.ip).strip()) and int(self.port or 0) > 0
        except Exception:
            return False

    def configure(self, ip, port, proto=DEFAULT_PROTO, timeout=0.05,
                  uuid=None, transport=None, probe=True):
        """配置（或改配）盒子。传 None 的项不改。

        ★ 改配置立刻生效：配置**真的变了**的时候会重置连接状态；
          紧接着（probe=True）会马上探一次（发一帧 connect），探通才 available=True，
          探不通 available=False 并把原因写进 last_detail。
          没填 ip 时不做任何网络动作（一个包都不发）。
        ★ 配置**没变**时什么都不做（不动网络、也不把已有的"已连接"打掉）——
          界面自动保存会反复调到这里，绝不能让每次保存都把盒子打成"未连接"。
        ★ 自测时探测帧同样会被假 sender 记下来，可以先断言它、再清空记录。
        """
        new_ip = self.ip if ip is None else str(ip).strip()
        if port is None:
            new_port = int(self.port or 0)
        else:
            try:
                new_port = int(port)
            except Exception:
                new_port = 0
        new_uuid = self.uuid if uuid is None else str(uuid).strip()
        new_proto = self.proto
        new_transport = self.transport
        if proto is not None:
            p = str(proto).strip().lower().replace("-", "_")
            # "tcp" 是历史/别名写法：它说的是"传输用 TCP"，协议格式仍按默认来
            if p in ("tcp", "tcp_ip", "udp_tcp"):
                new_transport = "tcp"
                p = DEFAULT_PROTO
            new_proto = proto_of(p)
        if transport is not None:
            t = str(transport).strip().lower()
            new_transport = "tcp" if t in ("tcp", "tcp_ip") else "udp"
        changed = (new_ip != self.ip or new_port != int(self.port or 0)
                   or new_proto != self.proto or new_uuid != self.uuid
                   or new_transport != self.transport)
        self.ip, self.port = new_ip, new_port
        self.uuid, self.proto, self.transport = new_uuid, new_proto, new_transport
        if timeout is not None:
            try:
                self.timeout = max(0.01, float(timeout))
            except Exception:
                pass
        if not changed and self.configured():
            # 配置没变：保留现有连接状态（自动保存反复调这里，不能把状态打掉）
            if probe and not self.available:
                ok, _d = self.test_connection()
                return ok
            return bool(self.available)
        # 配置变了（或第一次配）：旧状态作废，重新造 socket
        self._close_sock()
        with self._lock:
            self._mods = []
            self._keys = []
            self._last_x = None
            self._last_y = None
            self._index = 0
        if not self.configured():
            self.available = False
            self.last_detail = "未配置"
            return False
        if not probe:
            self.available = False
            self.last_detail = "未连接：还没测过"
            return False
        ok, _detail = self.test_connection()
        return ok

    def close(self):
        """关闭后端：不再发送、不再注入。按下集合只清本地（不补发 up）。"""
        self.available = False
        with self._lock:
            self._mods = []
            self._keys = []
        self._close_sock()

    def _close_sock(self):
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    # ------------------------------------------------ 状态（给界面显示用）
    def status_text(self):
        """界面状态行文案：未配置 / 已连接 / 未连接：<原因>。"""
        if not self.configured():
            return "未配置"
        if self.available:
            return "已连接"
        d = str(self.last_detail or "")
        if d.startswith("未连接"):
            return d
        return "未连接：%s" % (d or "盒子没回话")

    @property
    def target(self):
        return "%s:%d" % (self.ip, int(self.port or 0))

    # ------------------------------------------------ 探测 / 测试连接
    def test_connection(self):
        """给界面「测试连接」用：探一次，返回 (ok, detail)；**绝不抛异常**。"""
        if not self.configured():
            self.available = False
            self.last_detail = "未配置"
            return False, "未配置：请先填盒子 IP 和端口"
        frames = self._as_frames(self._encode("connect"))
        if not frames:
            self.available = False
            self.last_detail = "未连接：协议没编出连接帧"
            self._fail("探测失败", self.last_detail)
            return False, self.last_detail
        try:
            with self._lock:
                for f in frames:
                    if not self._raw_send(f):
                        raise IOError("发送失败")
                resp = self._recv_frame()
            self.stats["sent"] += len(frames)
        except Exception as e:
            why = _short_reason(e)
            self.available = False
            self.last_detail = "未连接：%s" % why
            self._fail("探测失败", self.last_detail)
            return False, self.last_detail
        info = self._decode(resp)
        if info.get("ok"):
            self.available = True
            self.last_detail = "已连接"
            self._warn_key = ""                 # 连上了：清掉冷却，下次失败能马上报
            self._say("✅ HID 盒子已连接（%s）" % self.target)
            return True, "已连接"
        if not resp:
            self.last_detail = "未连接：盒子没回话（检查 IP/端口、盒子是否通电、是否和脚本机同一局域网）"
        else:
            self.last_detail = ("未连接：盒子回话不对（收到 %d 字节，%s）"
                               % (len(resp), info.get("why") or "格式不认识"))
        self.available = False
        self._fail("探测失败", self.last_detail)
        return False, self.last_detail

    def recheck(self, min_interval=5.0):
        """后台复查（界面 0.5 秒轮询里调；内部节流）：盒子中途插上/掉线能自己翻状态。"""
        try:
            now = self._clock()
            if (now - float(getattr(self, "_last_probe_t", 0.0) or 0.0)) < float(min_interval):
                return self.available
            self._last_probe_t = now
            if not self.configured():
                self.available = False
                self.last_detail = "未配置"
                return False
            ok, _d = self.test_connection()
            return bool(ok)
        except Exception:
            return bool(self.available)

    # ------------------------------------------------ 发送
    def _ensure_sock(self):
        if self._sock is not None:
            return self._sock
        factory = self._socket_factory or socket.socket
        typ = socket.SOCK_STREAM if self.transport == "tcp" else socket.SOCK_DGRAM
        s = factory(socket.AF_INET, typ)
        try:
            s.settimeout(self.timeout)
            if self.transport == "tcp":
                s.connect((self.ip, int(self.port)))
        except Exception:
            try:
                s.close()
            except Exception:
                pass
            raise
        self._sock = s
        return s

    def _raw_send(self, data):
        """真正把一帧字节送出去；失败抛异常（由调用方兜住）。"""
        if self._send_fn is not None:
            if not bool(self._send_fn(bytes(data))):
                raise IOError("发送通道返回失败")
            return True
        s = self._ensure_sock()
        if s is None:
            raise IOError("socket 打不开")
        if self.transport == "tcp":
            s.sendall(bytes(data))
        else:
            s.sendto(bytes(data), (self.ip, int(self.port)))
        return True

    def _send(self, data):
        """安全发送一帧：**任何失败/超时都不抛异常**，返回 False 并把 available 置 False。"""
        if not self.configured():
            self.available = False
            self.last_detail = "未配置"
            self._fail("未配置", "❌ HID 盒子未配置：脚本不会有任何输入，"
                                 "请先在功能页填盒子 IP 和端口并点「测试连接」")
            return False
        try:
            with self._lock:
                self._raw_send(data)
        except Exception as e:
            self.stats["errors"] += 1
            self._fail("发送失败", "❌ HID 盒子发送失败（%s）：%s —— 脚本不会有任何输入"
                                  % (self.target, _short_reason(e)),
                       detail="未连接：%s" % _short_reason(e))
            return False
        self.stats["sent"] += 1
        return True

    def _send_frames(self, frames):
        for f in self._as_frames(frames):
            if not self._send(f):
                return False
        return True

    @staticmethod
    def _as_frames(frames):
        if frames is None:
            return []
        if isinstance(frames, (bytes, bytearray)):
            return [bytes(frames)]
        out = []
        for f in frames:
            if f:
                out.append(bytes(f))
        return out

    # ------------------------------------------------ 日志（同因 15 秒冷却）
    def _say(self, msg):
        fn = self._log
        try:
            if callable(fn):
                fn(str(msg))
            else:
                print(msg)
        except Exception:
            pass

    def _fail(self, key, msg=None, detail=None):
        """记一条失败日志（同一原因 15 秒冷却），并把可用状态置 False。"""
        self.available = False
        self.stats["fails"] = int(self.stats.get("fails", 0)) + 1
        if detail:
            self.last_detail = detail
        if msg:
            self.stats["last_error"] = str(msg)
        now = self._clock()
        if key == self._warn_key and (now - float(self._last_warn or 0.0)) < WARN_COOLDOWN:
            return
        self._warn_key = key
        self._last_warn = now
        if msg:
            self._say(msg)

    # ------------------------------------------------ 键盘
    @staticmethod
    def _key_name(key):
        return str(key).strip().lower()

    @staticmethod
    def _hid_of(key):
        return _HID_MAP.get(HidBoxBackend._key_name(key))

    def key_down(self, key):
        k = self._key_name(key)
        hid = _HID_MAP.get(k)
        if hid is None:
            # 键名不认识：这是配置/键名问题，不是链路问题 —— 不把 available 打掉
            return False
        with self._lock:
            if hid in _HID_MOD_BIT:
                if k not in self._mods:
                    self._mods.append(k)
            elif k not in self._keys:
                self._keys.append(k)
                if len(self._keys) > 10:        # 盒子只存 10 个普通键
                    self._keys.pop(0)
            mods = list(self._mods)
            keys = list(self._keys)
        return self._send_frames(self._encode("key", name=k, down=True,
                                              mods=mods, keys=keys))

    def key_up(self, key):
        k = self._key_name(key)
        hid = _HID_MAP.get(k)
        if hid is None:
            return False
        with self._lock:
            if hid in _HID_MOD_BIT:
                if k in self._mods:
                    self._mods.remove(k)
            elif k in self._keys:
                self._keys.remove(k)
            mods = list(self._mods)
            keys = list(self._keys)
        return self._send_frames(self._encode("key", name=k, down=False,
                                              mods=mods, keys=keys))

    def tap(self, key):
        if not self.key_down(key):
            return False
        return self.key_up(key)

    # ------------------------------------------------ 鼠标
    def mouse_move_rel(self, dx, dy):
        try:
            dx = int(dx)
            dy = int(dy)
        except Exception:
            return False
        if dx == 0 and dy == 0:
            return True
        ok = self._send_frames(self._encode("move", dx=dx, dy=dy))
        if ok:
            with self._lock:
                if self._last_x is not None:
                    self._last_x += dx
                    self._last_y += dy
        return ok

    def _load_user32(self):
        if ctypes is None:
            return None
        try:
            # ★ 2026-10-12：私有 WinDLL（共享 windll 的 argtypes 会被别的模块改掉）
            u = ctypes.WinDLL("user32", use_last_error=True)
            u.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            u.GetSystemMetrics.argtypes = [ctypes.c_int]
            return u
        except Exception:
            return None

    def _u32(self):
        if self._user32 is None:
            self._user32 = self._load_user32()
        return self._user32

    def screen_pos_of(self, hwnd, x, y):
        """客户区坐标 -> 盒子要的绝对屏幕像素坐标 (ax, ay)。

        ★ 完全照抄 interception_backend.click() 的换算：客户区 -> 屏幕 ->
          0..65535 归一 -> 再折回屏幕像素。这样"本机点击位置"和驱动通道一致。
        """
        u = self._u32()
        if u is None or _POINT is None or ctypes is None:
            return None
        try:
            px, py = int(x), int(y)
            if hwnd:
                pt = _POINT(int(x), int(y))
                u.ClientToScreen(hwnd, ctypes.byref(pt))
                px, py = int(pt.x), int(pt.y)
            sw = int(u.GetSystemMetrics(0)) or 1920
            sh = int(u.GetSystemMetrics(1)) or 1080
            nx = int(round(px * 65535.0 / max(1, sw - 1)))
            ny = int(round(py * 65535.0 / max(1, sh - 1)))
            ax = int(round(nx * max(1, sw - 1) / 65535.0))
            ay = int(round(ny * max(1, sh - 1) / 65535.0))
            return ax, ay
        except Exception:
            return None

    def cursor_pos(self):
        """盒子那边鼠标现在大概在哪：优先用我们自己维护的位置，其次读一次本机光标。

        ★ 盒子只支持相对移动，绝对定位只能靠"上一次位置 + 位移"推。
          盒子插在脚本机自己上时读本机光标是准的；插在另一台游戏机上时
          基准只是猜测（见文件头「已知限制」第 1 条）。
        """
        with self._lock:
            if self._last_x is not None and self._last_y is not None:
                return int(self._last_x), int(self._last_y)
        if callable(self._cursor_pos_fn):
            try:
                p = self._cursor_pos_fn()
                if p:
                    return int(p[0]), int(p[1])
            except Exception:
                pass
        u = self._u32()
        if u is None or _POINT is None or ctypes is None:
            return None
        try:
            pt = _POINT(0, 0)
            if u.GetCursorPos(ctypes.byref(pt)):
                return int(pt.x), int(pt.y)
        except Exception:
            pass
        return None

    def click(self, hwnd, x, y):
        """点击游戏窗口客户区坐标 (x, y)。

        盒子只认相对移动，所以：算出目标绝对屏幕坐标 -> 和"上一次位置"作差 ->
        发相对移动 -> 发左键按下/抬起。返回 False = 没点成（调用方不得再兜底注入）。
        """
        if not self.available:
            return False
        pos = self.screen_pos_of(hwnd, x, y)
        if pos is None:
            self._fail("鼠标坐标不可用",
                       "❌ HID 盒子鼠标定位失败：拿不到屏幕尺寸/客户区坐标",
                       detail="未连接：拿不到屏幕坐标")
            return False
        ax, ay = pos
        cur = self.cursor_pos()
        if cur is None:
            self._fail("鼠标位置未知",
                       "❌ HID 盒子不知道鼠标当前位置：无法用相对位移定位（不盲点）",
                       detail="未连接：不知道鼠标当前位置")
            return False
        dx, dy = ax - cur[0], ay - cur[1]
        # 相对协议的盒子：位移是 0 就不用发移动帧；绝对协议（通用文本）每次都要发
        if dx or dy or self.proto == "ascii":
            if not self._send_frames(self._encode("move", dx=dx, dy=dy, abs=(ax, ay))):
                return False
        with self._lock:
            self._last_x, self._last_y = ax, ay
        if not self._send_frames(self._encode("button", button="left", down=True)):
            return False
        try:
            if self.click_hold:
                time.sleep(float(self.click_hold))
        except Exception:
            pass
        return self._send_frames(self._encode("button", button="left", down=False))

    # ------------------------------------------------ 收尾
    def release_all(self):
        """把当前按下的键**逐个** up，最后再尽最大努力发一次"全部松开"。

        盒子（KMBox Net）的键盘包是"当前按下的全部键"这种全量状态，
        所以"少一个键的包"就等于松开那个键：按按下顺序逐个 up 即可，
        最后再补一个空包把残留状态清干净。
        """
        if not self.configured():
            return True                     # 没配过盒子：一个包都不发、也不报错
        try:
            with self._lock:
                mods = list(self._mods)
                keys = list(self._keys)
                self._mods = []
                self._keys = []
            if not mods and not keys:
                return True
            for k in list(mods) + list(keys):
                r_mods = [m for m in mods if m != k]
                r_keys = [x for x in keys if x != k]
                mods, keys = r_mods, r_keys
                self._send_frames(self._encode("key", name=k, down=False,
                                               mods=list(mods), keys=list(keys)))
            # 最后再补一帧"全部松开"（盒子那边万一有残留也能清掉）
            self._send_frames(self._encode("release_all"))
        except Exception as e:
            # 收尾路径不能把异常抛给主循环，但也不能悄悄失败（可能留下按住的键）
            self._say("⚠️ HID 盒子「全部松开」时出错：%s" % type(e).__name__)
        return True

    # =======================================================================
    # ★★★ 协议适配：换盒子型号只改下面这两个函数 ★★★
    # =======================================================================
    def _encode(self, cmd, **kw):
        """把一条语义指令编成字节帧（bytes 或 [bytes, ...]）。

        ★ 换盒子型号：只改这个函数（发送方向）+ _decode（接收方向）。
          语义指令一共 5 种：connect / move / button / key / release_all，
          参数见文件头说明。
        """
        if self.proto == "ascii":
            # ---- 通用文本协议（示范用；换成你自己盒子的文本格式也在这里改）----
            line = None
            if cmd == "connect":
                line = "PING"
            elif cmd == "move":
                ax, ay = kw.get("abs") or (None, None)
                if ax is not None:
                    line = "ABS %d %d" % (int(ax), int(ay))
                else:
                    line = "MOVE %d %d" % (int(kw.get("dx", 0)), int(kw.get("dy", 0)))
            elif cmd == "button":
                b = str(kw.get("button", "left"))
                if kw.get("down", True):
                    line = "HOLD %s 1" % b
                else:
                    line = "HOLD %s 0" % b
            elif cmd == "key":
                line = "KEY %s %s" % ("down" if kw.get("down", True) else "up",
                                      str(kw.get("name", "")))
            elif cmd == "release_all":
                line = "RELEASEALL"
            if line is None:
                return None
            return (line + "\n").encode("ascii", "replace")

        # ---- 默认：KMBox Net 公开帧结构（见文件头「来源」）----
        if cmd == "connect":
            # connect 只发 16 字节包头，indexpts 固定 0（官方 demo 就是这么做的）
            return self._kmbox_header(KMBOX_CMD_CONNECT, index=0)
        if cmd == "move":
            dx = int(kw.get("dx", 0))
            dy = int(kw.get("dy", 0))
            button = int(kw.get("button", 0) or 0)
            wheel = int(kw.get("wheel", 0) or 0)
            body = KMBOX_MOUSE_PAYLOAD.pack(button, dx, dy, wheel, *([0] * 10))
            return self._kmbox_header(KMBOX_CMD_MOUSE_MOVE) + body
        if cmd == "button":
            b = str(kw.get("button", "left"))
            code = KMBOX_BUTTON_CMD.get(b)
            if code is None:
                return None
            val = 1 if kw.get("down", True) else 0
            return self._kmbox_header(code) + struct.pack("<i", val)
        if cmd in ("key", "release_all"):
            if cmd == "release_all":
                ctrl, keys = 0, [0] * 10      # 空包 = 全部松开
            else:
                mods = [str(m).lower() for m in (kw.get("mods") or [])]
                ctrl = 0
                for m in mods:
                    hid = _HID_MAP.get(m)
                    if hid in _HID_MOD_BIT:
                        ctrl |= _HID_MOD_BIT[hid]
                keys = []
                for k in (kw.get("keys") or []):
                    hid = _HID_MAP.get(str(k).lower())
                    # 修饰键不进 button[]（它们在 ctrl 字节里）
                    if hid is not None and hid not in _HID_MOD_BIT:
                        keys.append(hid)
                keys = keys[:10]
                keys += [0] * (10 - len(keys))
            body = KMBOX_KEY_PAYLOAD.pack(ctrl & 0xFF, 0, *keys)
            return self._kmbox_header(KMBOX_CMD_KEYBOARD_ALL) + body
        return None

    def _decode(self, resp):
        """把盒子回话解析成 dict；**永远返回 dict、永远不抛异常**。

        至少要有 key "ok"（True = 这是一包有效的回话）。
        换盒子型号：只改这个函数 + _encode。
        """
        out = {"ok": False, "why": ""}
        try:
            if not resp:
                out["why"] = "没收到回话"
                return out
            data = bytes(resp)
            if self.proto == "ascii":
                txt = data.decode("ascii", "replace").strip()
                out["text"] = txt
                # TODO 需实物确认：通用文本盒子的探测回话格式（这里按"有回话就算通"）
                out["ok"] = bool(txt)
                out["why"] = "" if txt else "空回话"
                return out
            if len(data) < KMBOX_HEADER.size:
                out["why"] = "回话太短"
                return out
            mac, rand, indexpts, cmd = KMBOX_HEADER.unpack_from(data, 0)
            out.update({"mac": mac, "rand": rand, "indexpts": indexpts, "cmd": cmd})
            # TODO 需实物确认：官方 demo 是拿回包的 cmd/indexpts 跟请求比对
            #   （NetRxReturnHandle）。这里只认"cmd 是 connect"，
            #   拿到盒子后按实际回包把这条判断收紧。
            out["ok"] = (cmd == KMBOX_CMD_CONNECT)
            if not out["ok"]:
                out["why"] = "命令码不认识(0x%08x)" % cmd
            return out
        except Exception as e:
            out["why"] = _short_reason(e)
            return out

    # ---- 默认协议的包头（协议适配内部用）----
    def _kmbox_header(self, cmd, index=None):
        with self._lock:
            if index is None:
                self._index = (self._index + 1) & 0xFFFFFFFF
                idx = self._index
            else:
                idx = int(index) & 0xFFFFFFFF
        try:
            mac = int(str(self.uuid).strip(), 16) if str(self.uuid or "").strip() else 0
        except Exception:
            mac = 0
        rand = int(self._rng()) & 0xFFFFFFFF
        return KMBOX_HEADER.pack(mac & 0xFFFFFFFF, rand, idx, int(cmd) & 0xFFFFFFFF)

    # ---- 真实 socket 收一帧（只有 test_connection 用）----
    def _recv_frame(self):
        if self._recv_fn is not None:
            try:
                return self._recv_fn(max(self.timeout, 0.3))
            except Exception:
                return None
        if self._send_fn is not None:
            # 只注入了 sender（自测常见）：不许顺手开真 socket、更不许真收包
            return None
        s = self._ensure_sock()
        if s is None:
            return None
        try:
            s.settimeout(max(self.timeout, 0.3))
            if self.transport == "tcp":
                return s.recv(1024)
            return s.recvfrom(1024)[0]
        except Exception:
            return None
