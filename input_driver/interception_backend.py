# -*- coding: utf-8 -*-
"""Interception 驱动后端（纯设备 IO，不使用 interception.dll）。

Interception（oblitum/Interception）是社区最常用的驱动级键盘/鼠标注入方案。
本后端不依赖任何 Python 扩展包，也**不需要带 interception.dll**：
直接打开 interceptionNN 设备，用 DeviceIoControl 下发
KEYBOARD_INPUT_DATA / MOUSE_INPUT_DATA（即 pyinterception 的做法）。

注意：
- 驱动（keyboard.sys / mouse.sys）必须先在目标机器安装（管理员运行 install-interception.exe）。
- 64 位 Win10/11 且开启 Secure Boot 时，驱动未签名需要开启「测试签名模式」并重启。
- 驱动未安装 / 设备打不开时置 available=False（鼠标再置 mouse_ok=False）。
  ★ 这是**唯一**的本机输入后端：不可用时 InputManager 不会回退到 SendInput，
    而是把所有输入调用变成空操作 + 报一条明确日志（见 input_manager.py）。

Interception 按键使用扫描码（Set 1），扩展键需在 state 里带上 INTERCEPTION_KEY_E0。
"""
import ctypes
import time

# Interception 常量（与 interception.h 一致）
INTERCEPTION_KEY_DOWN = 0x00
INTERCEPTION_KEY_UP = 0x01
INTERCEPTION_KEY_E0 = 0x02
INTERCEPTION_KEY_E1 = 0x04

INTERCEPTION_FILTER_KEY_NONE = 0x0000
INTERCEPTION_FILTER_KEY_ALL = 0xFFFF

INTERCEPTION_MAX_KEYBOARD = 10

# 键名 -> 扫描码（Set 1）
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


# ---- 鼠标相关常量（见 Interception 官方 interception.h）----
INTERCEPTION_MAX_MOUSE = 10
INTERCEPTION_FILTER_MOUSE_NONE = 0x0000     # 不过滤 = 不劫持物理鼠标（只发不收）
INTERCEPTION_MOUSE_MOVE_RELATIVE = 0x000
# ★ 2026-10-13（用户要求）：点击前允许的最大偏差（像素）。
#   超过它就先补一次绝对定位，仍超 -> **不发点击**（宁可不点，也不能点在旧位置）。
CLICK_ARRIVE_MAX_PX = 20
INTERCEPTION_MOUSE_MOVE_ABSOLUTE = 0x001
# 设备 IO 侧的短名（同一批标志位）：_io_mouse_stroke / mouse_move_rel 用短名，
# _send_button 用 INTERCEPTION_ 前缀名；这里起别名统一，避免再出现「名字不存在」。
MOUSE_MOVE_RELATIVE = INTERCEPTION_MOUSE_MOVE_RELATIVE
MOUSE_MOVE_ABSOLUTE = INTERCEPTION_MOUSE_MOVE_ABSOLUTE
MOUSE_BUTTON_LEFT_DOWN = 0x001
MOUSE_BUTTON_LEFT_UP = 0x002
MOUSE_BUTTON_RIGHT_DOWN = 0x004
MOUSE_BUTTON_RIGHT_UP = 0x008
MOUSE_BUTTON_MIDDLE_DOWN = 0x010
MOUSE_BUTTON_MIDDLE_UP = 0x020


class _POINT(ctypes.Structure):
    """Windows POINT（LONG=4 字节）。"""
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]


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


# ---------------------------------------------------------------------------
# ★★★ 2026-10-16 真机实测重大修复：**鼠标按键必须走"设备 IO"，不能用 dll**。
#
#   症状（本机实测，非常隐蔽）：
#     · 键盘注入      正常
#     · 鼠标**移动**  正常（闭环跟随、真人轨迹都靠它，一直没问题）
#     · 鼠标**按键**  **完全不生效** —— RELATIVE 标志连 GetAsyncKeyState 都不变、
#       窗口收不到 WM_LBUTTONDOWN；ABSOLUTE 标志倒是能按下，但抬起丢失（左键
#       永久卡住），而且绝对坐标在这台机器上失控（任何非零值都把光标甩到屏幕角落）。
#     也就是说：interception.dll 的 interception_send 发鼠标按键是坏的。
#     这台机器上所有点击（掉线重连、组队邀请、测谎成功弹窗 QR）因此全部失效。
#
#   修法：绕开 dll，直接打开 \\.\interceptionNN 设备，用 DeviceIoControl 写
#     MOUSE_INPUT_DATA（24 字节）。实测按键立刻正常：按下/抬起都对、不卡键、
#     RELATIVE 标志也能用、也不需要 VIRTUAL_DESKTOP。
#   上游 pyinterception 正是因此**弃用 dll 改走设备 IO**，这里照它的做法补上。
#
#   注意两个坑：
#     1) 设备文件编号比 dll 的 device 号**小 1**（\\.\interception10 = dll 设备 11）。
#     2) 设备 IO 的结构体是 MOUSE_INPUT_DATA（24 字节），字段布局与 dll 的
#        InterceptionMouseStroke（20 字节）**完全不同**，绝对不能混用。
# ---------------------------------------------------------------------------
_IOCTL_SET_EVENT = 0x00222040        # ctl(FILE_DEVICE_UNKNOWN, 0x810, BUFFERED, ANY)
_IOCTL_WRITE = 0x00222080            # ctl(FILE_DEVICE_UNKNOWN, 0x820, BUFFERED, ANY)
_IOCTL_GET_HARDWARE_ID = 0x00222200  # ctl(FILE_DEVICE_UNKNOWN, 0x880, BUFFERED, ANY)
_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_OPEN_EXISTING = 3
_INVALID_HANDLE = ctypes.c_void_p(-1).value

# 设备编号区间（左闭右开）。注意：设备 IO 的编号比 interception.dll 的
# device id **小 1**（dll 的 keyboard 1..10 / mouse 11..20 对应这里的 00..09 / 10..19）。
# 2026-10-16 实测本机：interception10=ELAN 触摸板、11=ELAN、
# 12=HID\VID_2EA8&PID_2203（真实 HID 鼠标）、13+ 为空槽。
_KBD_DEV_LO = 0
_KBD_DEV_HI = 10
_MOUSE_DEV_LO = 10
_MOUSE_DEV_HI = 20


class MouseInputData(ctypes.Structure):
    """设备 IO 用的 MOUSE_INPUT_DATA（24 字节）。

    与 dll 的 InterceptionMouseStroke（20 字节）布局不同：
        UnitId / Flags / ButtonFlags / ButtonData / RawButtons / LastX / LastY / ExtraInformation
    """
    _fields_ = [("UnitId", ctypes.c_ushort),
                ("Flags", ctypes.c_ushort),
                ("ButtonFlags", ctypes.c_ushort),
                ("ButtonData", ctypes.c_ushort),
                ("RawButtons", ctypes.c_uint),
                ("LastX", ctypes.c_int),
                ("LastY", ctypes.c_int),
                ("ExtraInformation", ctypes.c_uint)]


class KeyboardInputData(ctypes.Structure):
    """设备 IO 用的 KEYBOARD_INPUT_DATA（12 字节）。

    UnitId / MakeCode / Flags / Reserved / ExtraInformation
    与 dll 的 InterceptionKeyStroke（8 字节：code/state/info）**完全不同**，
    绝对不能混用 —— 混用等于让内核读垃圾，键位乱飞或整条通道哑掉。
    """
    _fields_ = [("UnitId", ctypes.c_ushort),
                ("MakeCode", ctypes.c_ushort),
                ("Flags", ctypes.c_ushort),
                ("Reserved", ctypes.c_ushort),
                ("ExtraInformation", ctypes.c_uint)]


class InterceptionBackend:
    """驱动级键盘/鼠标后端（纯设备 IO）。驱动未加载时 available=False。"""
    name = "interception"

    def __init__(self, dll_dir=None):
        self.available = False
        self.mouse_ok = False
        # ★ 2026-10-16：鼠标按键的"设备 IO"句柄（见上面 _IOCTL_* 的说明）。
        #   None = 没拿到；此时该通道不可用，按键调用如实返回 False（无 dll 兜底）。
        self._mouse_io = None
        self._mouse_io_dev = -1
        self._mouse_io_hwid = ""
        self._k32 = None
        self._io_button_ok = False
        # ★ 2026-10-12：闭环/绝对定位的诊断要走界面日志，否则"点了没反应"时
        #   关键信息（闭环未收敛、被屏幕边缘挡住…）全被 getattr(self, "_log", None)
        #   安静吞掉 —— 用户什么都看不到，只能报"点了没反应"。
        self._log = None
        try:
            # ★ 2026-10-12：用私有 WinDLL，别用共享的 ctypes.windll.user32
            #   （共享句柄会被别的模块改 argtypes，导致这里 ClientToScreen 抛异常、
            #     而下面那句 except 把它吞掉 -> 坐标不换算 -> 点到窗口左上角附近）。
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        except Exception:
            self._user32 = None
        # ★★★ 2026-10-16 重大改造（用户要求：舍弃所有 DLL 方式调用驱动）：
        #   从这一行起**不再走 interception.dll** —— 实测 dll 发鼠标按键是坏的
        #   （RELATIVE 完全无效、ABSOLUTE 按下有效但抬起丢失并卡住左键，详见文件头）。
        #   全部改成**设备 IO**：打开 \\.\interceptionNN，用 DeviceIoControl 写
        #   KEYBOARD_INPUT_DATA / MOUSE_INPUT_DATA。这是本后端唯一会执行的初始化路径。
        try:
            self._open_devices()
            # ★★ 2026-10-17 撤回（重要）：**绝不能在这里 release_all()**。
            #   原因见 close() 的注释：InputManager.recheck_driver() 每 ~2 秒就会
            #   新建一个后端做探测，构造时就注入输入 = 每 2 秒往系统灌三条"鼠标抬起"
            #   （左/右/中），会**持续打断用户自己正在进行的鼠标操作**
            #   —— 实测表现就是"脚本一直动我的右键"。
            #   这条规矩 2026-10-16 就写明过，我当时为"崩溃后清残留"又加了回来，
            #   属于回归，现在撤回。
            #   崩溃残留按键的正确解法：① 上面那段"构造时试开设备"本来就会失败重试；
            #   ② 需要清残留时**由主程序在启动时显式调一次** release_all()（只调一次），
            #   绝不放在会被高频构造的 __init__ 里。
        except Exception as _e:
            self._close_handles()
            self._open_error = repr(_e)
            try:
                print("Interception 设备 IO 初始化失败：%r" % (_e,))
            except Exception:
                pass
    @staticmethod
    def _scan_of(key):
        k = str(key).strip().lower()
        return _SCAN_MAP.get(k)

    def _stroke(self, key, down):
        code = self._scan_of(key)
        if code is None:
            return None
        state = (INTERCEPTION_KEY_DOWN if down else INTERCEPTION_KEY_UP)
        if key in _E0_KEYS:
            state |= INTERCEPTION_KEY_E0
        st = InterceptionKeyStroke()
        st.code = code
        st.state = state
        st.info = 0
        return st

    def _send(self, key, down):
        """键盘按键 —— 走**设备 IO**（KEYBOARD_INPUT_DATA）。"""
        if not self.available:
            return False
        code = self._scan_of(key)
        if code is None:
            return False
        state = (INTERCEPTION_KEY_DOWN if down else INTERCEPTION_KEY_UP)
        if key in _E0_KEYS:
            state |= INTERCEPTION_KEY_E0
        ok = self._io_key(code, state)
        if ok:
            try:
                if down:
                    self._down_keys.add(str(key).strip().lower())
                else:
                    self._down_keys.discard(str(key).strip().lower())
            except Exception:
                pass
        return ok

    def set_log(self, fn):
        """接日志回调（闭环点击的诊断信息走界面日志）。"""
        self._log = fn

    # ---------------- 鼠标按键：设备 IO（唯一可靠的按键通道） ----------------
    # ---------------- 设备 IO：探测与发送原语（唯一在用的通道） ----------------
    def _open_devices(self):
        """打开键盘/鼠标的设备 IO 句柄（各挑一个 HWID 非空的设备）。

        available = 键盘通道拿到了；mouse_ok = 鼠标通道拿到了。
        驱动没装/没起来时两者都是 False，所有输入变空操作并报错（绝不回退软件注入）。
        """
        if not hasattr(self, "_down_keys") or self._down_keys is None:
            self._down_keys = set()
        self._kbd_io = None
        self._kbd_event = None
        self._kbd_io_dev = -1
        self._kbd_io_hwid = ""
        self._mouse_io = None
        self._mouse_event = None
        self._mouse_io_dev = -1
        self._mouse_io_hwid = ""
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileA.argtypes = [ctypes.c_char_p, ctypes.c_uint32,
                                        ctypes.c_uint32, ctypes.c_void_p,
                                        ctypes.c_uint32, ctypes.c_uint32,
                                        ctypes.c_void_p]
            k32.CreateFileA.restype = ctypes.c_void_p
            k32.CreateEventA.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_void_p]
            k32.CreateEventA.restype = ctypes.c_void_p
            k32.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.POINTER(ctypes.c_uint32),
                                            ctypes.c_void_p]
            k32.DeviceIoControl.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            self._k32 = k32
        except Exception:
            self._k32 = None
            return False
        self._kbd_io, self._kbd_event, self._kbd_io_dev, self._kbd_io_hwid = \
            self._pick_device(_KBD_DEV_LO, _KBD_DEV_HI)
        self._mouse_io, self._mouse_event, self._mouse_io_dev, self._mouse_io_hwid = \
            self._pick_device(_MOUSE_DEV_LO, _MOUSE_DEV_HI)
        self._io_button_ok = False
        self.available = self._kbd_io is not None
        self.mouse_ok = self._mouse_io is not None
        return self.available

    def _pick_device(self, lo, hi):
        r"""在 [lo, hi) 号设备里挑一个 HWID 非空的，返回 (设备句柄, 事件句柄, 设备号, hwid)。

        优先外接 HID 设备（HWID 含 HID\VID_）；只挑**一个** ——
        发到多个设备等于把一次按键发很多遍。
        """
        best = None
        for n in range(lo, hi):
            h = None
            ev = None
            try:
                h = self._k32.CreateFileA(("\\\\.\\interception%02d" % n).encode(),
                                          _GENERIC_READ | _GENERIC_WRITE, 0, None,
                                          _OPEN_EXISTING, 0, None)
                if h in (None, 0, _INVALID_HANDLE):
                    continue
                # 必须先登记事件对象，否则后续 IOCTL_WRITE 不生效
                ev = self._k32.CreateEventA(None, 0, 0, None)
                if ev in (None, 0, _INVALID_HANDLE):
                    continue
                evbuf = (ctypes.c_void_p * 2)(ev, 0)
                br = ctypes.c_uint32(0)
                if not self._k32.DeviceIoControl(h, _IOCTL_SET_EVENT, evbuf,
                                                 ctypes.sizeof(evbuf), None, 0,
                                                 ctypes.byref(br), None):
                    continue
                hw = ctypes.create_string_buffer(600)
                br2 = ctypes.c_uint32(0)
                hwid = ""
                if self._k32.DeviceIoControl(h, _IOCTL_GET_HARDWARE_ID, None, 0,
                                             hw, 600, ctypes.byref(br2), None) \
                        and br2.value:
                    try:
                        hwid = hw.raw[:br2.value].decode("utf-16", "replace")
                    except Exception:
                        hwid = ""
                if not hwid.strip("\x00 "):
                    continue
                pri = 0 if "HID\\VID_" in hwid.upper() else 1
                if best is None or pri < best[0]:
                    if best is not None:
                        self._close_device(best[1], best[2])
                    best = (pri, h, ev, n, hwid)
                    h = ev = None
            except Exception:
                pass
            finally:
                self._close_device(h, ev)
        if best is None:
            return (None, None, -1, "")
        return best[1:]

    def _close_device(self, device, event):
        api = getattr(self, "_k32", None)
        if api is None:
            return
        for handle in (device, event):
            if handle not in (None, 0, _INVALID_HANDLE):
                try:
                    api.CloseHandle(handle)
                except Exception:
                    pass

    def _io_key(self, code, state):
        """键盘设备 IO：写一条 KEYBOARD_INPUT_DATA（12 字节）。返回是否成功。"""
        if self._kbd_io is None or self._k32 is None:
            return False
        try:
            k = KeyboardInputData()
            k.UnitId = 0
            k.MakeCode = int(code)
            k.Flags = int(state)
            k.Reserved = 0
            k.ExtraInformation = 0
            br = ctypes.c_uint32(0)
            ok = self._k32.DeviceIoControl(self._kbd_io, _IOCTL_WRITE,
                                           ctypes.byref(k), ctypes.sizeof(k),
                                           None, 0, ctypes.byref(br), None)
            return bool(ok) and int(br.value) == ctypes.sizeof(k)
        except Exception:
            return False

    def _io_mouse_stroke(self, flags, button, x=0, y=0, wheel=0):
        """用设备 IO 写一条 MOUSE_INPUT_DATA。返回是否成功。"""
        if self._mouse_io is None or self._k32 is None:
            return False
        try:
            st = MouseInputData()
            st.UnitId = 0
            st.Flags = int(flags)
            st.ButtonFlags = int(button)
            st.ButtonData = int(wheel)
            st.RawButtons = 0
            st.LastX = int(x)
            st.LastY = int(y)
            st.ExtraInformation = 0
            br = ctypes.c_uint32(0)
            ok = self._k32.DeviceIoControl(self._mouse_io, _IOCTL_WRITE,
                                           ctypes.byref(st), ctypes.sizeof(st),
                                           None, 0, ctypes.byref(br), None)
            return bool(ok) and int(br.value) == ctypes.sizeof(st)
        except Exception:
            return False

    def _send_button(self, button):
        """发一个鼠标按键事件（只走设备 IO，没有任何 dll 兜底）。

        2026-10-16：dll 的 interception_send 发鼠标按键在本机是坏的（按下无效、
        或按下有效但抬起丢失把左键永久卡住），所以拿不到设备 IO 句柄时
        **如实返回 False**，让上层看到失败并重试，绝不假装成功。
        """
        if self._mouse_io is None:
            return False
        if self._io_mouse_stroke(INTERCEPTION_MOUSE_MOVE_RELATIVE, button):
            self._io_button_ok = True
            return True
        return False

    def mouse_button_capable(self):
        """现在按键通道到底可不可用（给界面/日志用）。"""
        return bool(self._mouse_io is not None)

    def mouse_move_rel(self, dx, dy):
        """驱动级【相对】鼠标移动（设备 IO）。返回是否成功。

        ★ 2026-10-16：改走设备 IO（MOUSE_INPUT_DATA + Flags=RELATIVE），不再用 dll。
        相对移动在游戏里看起来就是真实鼠标的移动，不会出现"坐标瞬移"那种一眼假的行为。
        """
        if not getattr(self, "mouse_ok", False):
            return False
        return self._io_mouse_stroke(MOUSE_MOVE_RELATIVE, 0, int(dx), int(dy))

    def key_down(self, key):
        return self._send(key, True)

    def key_up(self, key):
        return self._send(key, False)

    def tap(self, key):
        if not self.key_down(key):
            return False
        # Interception 需要显式 up；短延迟交给 KeyCtrl 的拟人时序层控制
        return self.key_up(key)

    def _send_mouse_stroke(self, st):
        """兼容入口：把 dll 风格的 InterceptionMouseStroke 转成设备 IO 发出去。

        ★ 2026-10-16：这里**不再调用 interception_send**，而是把 dll stroke 的字段
        映射到 MOUSE_INPUT_DATA 走设备 IO。这样 click() 里那些构造 dll stroke 的
        调用点一行都不用动，就已经全部走设备 IO 了。
        """
        try:
            return self._io_mouse_stroke(int(getattr(st, "flags", 0)),
                                         int(getattr(st, "button", 0)),
                                         int(getattr(st, "x", 0)),
                                         int(getattr(st, "y", 0)),
                                         int(getattr(st, "rolling", 0)))
        except Exception:
            return False

    def click(self, hwnd, x, y):
        """驱动级鼠标左键单击（客户区坐标 -> 屏幕坐标）。

        ★ 2026-10-01（用户要求：驱动和虚拟 HID 都要点得准）：
          旧写法是"算绝对坐标 -> 归一化 0~65535 -> 直接按下抬起"，**不校验落点**。
          绝对鼠标虽然不受指针加速影响，但归一化取整、多显示器、DPI 缩放都会留几像素
          残差，而游戏里的按钮只有几十像素 —— 偏一点就点不到。
          现在改成两步：
            ① 先用相对移动做**闭环定位**（读回真实光标、迭代补残差、
               需要时临时关掉指针加速、点完还原），和虚拟 HID 后端同一套保证；
            ② 落点确认之后，发"相对位移 0"的按下/抬起 —— **原地点击**，
               不会因为绝对坐标再算一遍而把光标带偏。
          闭环不可用时（读不回光标）自动退回原来的绝对定位。
        """
        if not (self.available and getattr(self, "mouse_ok", False)):
            return False
        if self._user32 is None:
            return False
        pt = _POINT(int(x), int(y))
        if hwnd:
            try:
                self._user32.ClientToScreen(hwnd, ctypes.byref(pt))
            except Exception:
                pass
        tx, ty = int(pt.x), int(pt.y)

        # ① 闭环定位
        placed = False
        try:
            try:
                from .click_precision import closed_loop_move as _clm
            except Exception:
                from click_precision import closed_loop_move as _clm
        except Exception:
            _clm = None
        if _clm is not None:
            try:
                _okc, _pos, _errc, _whyc = _clm(
                    lambda dx, dy: self.mouse_move_rel(int(dx), int(dy)),
                    tx, ty, log=getattr(self, "_log", None), scale=1.0)
                placed = bool(_okc)
                if not _okc:
                    _lg = getattr(self, "_log", None)
                    if _lg:
                        try:
                            _lg("  ⚠️ 驱动鼠标闭环未完全收敛：%s" % _whyc)
                        except Exception:
                            pass
            except Exception:
                placed = False

        # ①b 闭环不可用/没收敛 -> 退回原来的绝对定位（保底，不比旧版差）
        if not placed:
            try:
                sw = int(self._user32.GetSystemMetrics(0)) or 1920
                sh = int(self._user32.GetSystemMetrics(1)) or 1080
                st = InterceptionMouseStroke()
                st.flags = INTERCEPTION_MOUSE_MOVE_ABSOLUTE
                st.x = int(round(tx * 65535.0 / max(1, sw - 1)))
                st.y = int(round(ty * 65535.0 / max(1, sh - 1)))
                self._send_mouse_stroke(st)
                # ★ 2026-10-12：原来只等 10ms —— 光标刚"跳"过去、游戏还没看到，
                #   按键就发出去 = 点在旧位置（用户看到的"点了没反应"）。
                #   重连在每次匹配前会把光标挪到屏幕右下角，闭环更容易跑不满、
                #   更容易走到这条兜底路径上，所以这里必须给足时间。
                time.sleep(0.08)
            except Exception:
                pass

        # ①c ★★★ 2026-10-13（用户要求：每一步都要鼠标停到对应位置才发出点击指令）：
        #   闭环没收敛、或者走了绝对定位兜底时，**先确认光标真的到了目标附近**；
        #   如果光标还在半路（比如刚从屏幕右下角开始往目标移动），**绝不发按键** ——
        #   宁可让这一步失败重试，也不能点在旧位置（那正是"点了没反应/点错"的来源）。
        try:
            _arr = _POINT()
            if self._user32.GetCursorPos(ctypes.byref(_arr)):
                _off = max(abs(int(_arr.x) - tx), abs(int(_arr.y) - ty))
                if _off > CLICK_ARRIVE_MAX_PX:
                    _lg = getattr(self, "_log", None)
                    if _lg:
                        try:
                            _lg("  ⏳ 光标离目标还有 %dpx（目标 %d,%d，现在 %d,%d），先补一次定位再点"
                                % (_off, tx, ty, int(_arr.x), int(_arr.y)))
                        except Exception:
                            pass
                    try:
                        sw = int(self._user32.GetSystemMetrics(0)) or 1920
                        sh = int(self._user32.GetSystemMetrics(1)) or 1080
                        st2 = InterceptionMouseStroke()
                        st2.flags = INTERCEPTION_MOUSE_MOVE_ABSOLUTE
                        st2.x = int(round(tx * 65535.0 / max(1, sw - 1)))
                        st2.y = int(round(ty * 65535.0 / max(1, sh - 1)))
                        self._send_mouse_stroke(st2)
                        time.sleep(0.10)
                    except Exception:
                        pass
                    try:
                        self._user32.GetCursorPos(ctypes.byref(_arr))
                        _off2 = max(abs(int(_arr.x) - tx), abs(int(_arr.y) - ty))
                    except Exception:
                        _off2 = _off
                    if _off2 > CLICK_ARRIVE_MAX_PX:
                        if _lg:
                            try:
                                _lg("  ⛔ 光标仍未到位（还差 %dpx），**本次不发点击**（交给上层重试该步骤）"
                                    % _off2)
                            except Exception:
                                pass
                        return False

        except Exception:
            pass

        # ② 原地按下/抬起（位置就是闭环刚定位好的地方）
        #   ★★★ 2026-10-16 修复：按键改走**设备 IO**（_send_button）。
        #   dll 的 interception_send 发鼠标按键在这台机器上无效（按下无效、
        #   或按下有效但抬起丢失导致左键永久卡住），实测设备 IO 才可靠。
        try:
            if not self._send_button(MOUSE_BUTTON_LEFT_DOWN):
                return False
            time.sleep(0.07)            # ★ 按下-抬起间隔 70ms（更像人，也不容易被游戏丢）
            if not self._send_button(MOUSE_BUTTON_LEFT_UP):
                # 抬起失败必须补救，否则左键会卡在按下状态（整机鼠标都点不动）
                for _ in range(3):
                    if self._send_button(MOUSE_BUTTON_LEFT_UP):
                        break
                    time.sleep(0.05)
                else:
                    return False
        except Exception:
            return False
        return True

    def release_all(self, side_buttons=False):
        # 2026-10-16：全部输入改走设备 IO 后，这里必须真的把"按下未抬起"的东西全放掉。
        #   异常退出时卡住的左键会让整台机器点不动，按住不放的方向键会让角色一直走。
        #
        # ★★ 2026-10-17（用户实测："脚本一直动我的右键"）：**默认只抬左键**。
        #   本脚本从头到尾**只会按鼠标左键**（全项目搜不到任何 RIGHT_DOWN/MIDDLE_DOWN），
        #   所以右/中键抬起对"清残留"毫无用处，却会**持续干扰用户自己的鼠标**
        #   （用户按住右键时被我们反复抬掉）。
        #   需要连右/中一起放（例如排查硬件卡键）：release_all(side_buttons=True)。
        try:
            _btns = [MOUSE_BUTTON_LEFT_UP]
            if side_buttons:
                _btns += [MOUSE_BUTTON_RIGHT_UP, MOUSE_BUTTON_MIDDLE_UP]
            for _b in _btns:
                self._send_button(_b)
        except Exception:
            pass
        # 键盘同理：把 _send 记在 _down_keys 里的按键逐个抬起。
        try:
            for _k in list(getattr(self, "_down_keys", ()) or ()):
                self._send(_k, False)
        except Exception:
            pass
        return True

    def _close_handles(self):
        """关闭每对设备和事件句柄。"""
        for device_attr, event_attr in (("_mouse_io", "_mouse_event"), ("_kbd_io", "_kbd_event")):
            device = getattr(self, device_attr, None)
            event = getattr(self, event_attr, None)
            setattr(self, device_attr, None)
            setattr(self, event_attr, None)
            self._close_device(device, event)
        self.available = False
        self.mouse_ok = False

    def close(self, release=True):
        """收尾：先抬掉所有按下的键，再关设备句柄。

        2026-10-16：改纯设备 IO 之后，已经**没有 dll context 需要销毁**
        （interception_create_context 那套永久退役），只关我们自己打开的
        interceptionNN 设备句柄。关闭前必须先放掉按键，否则异常路径会留下
        卡住的左键 / 按住不放的方向键。

        release=False：只关句柄，**不注入任何输入**。
          ★ 2026-10-16 复查新增：InputManager.recheck_driver() 每 ~2 秒会新建一个
          后端做探测，结果一致时马上销毁它。那个临时后端从未发过输入，对它调用
          release_all() 等于每 2 秒往系统注入三条"鼠标抬起"——既打扰正在手动操作
          的用户，也可能打断一次点击的按下-抬起配对。所以那条路传 release=False。
        """
        if release:
            try:
                self.release_all()
            except Exception:
                pass
        self._close_handles()
