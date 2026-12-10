# -*- coding: utf-8 -*-
"""键鼠盒子后端：本机 USB 硬件模拟键鼠盒子（单/双头）—— 走厂商 msdk.dll。

定位
====
盒子插在**本机**（单头盒子，或双头盒子的两个 USB 头都插同一台电脑）时，
程序通过厂商的 msdk.dll 给盒子下指令，盒子再以**真实 USB 键鼠**的身份把
按键/鼠标动作发给系统。对 InputManager 来说，本后端和
interception_backend.py（本机驱动）、net_backend.py（双机网络）、
hidbox_backend.py（网络 HID 盒子）**接口完全一致**，主脚本一行都不用改。

★ 与 hidbox_backend.py 的区别（别混）：
  · hidbox_backend：盒子插在**别的机器**上，走**网络**（KMBox Net 帧），
    本程序不知道那边的鼠标在哪，只能靠相对位移累积。
  · 本文件：盒子插在**本机**，走厂商 **msdk.dll**（USB/HID），
    屏幕坐标、GetCursorPos 都是本机的，可以只靠系统坐标做闭环。

厂商资料：盒子自带的开发包（msdk.dll + msdk.h + 各语言例程）
========================================
  · 头文件 msdk.h：M_Open / M_KeyDown2 / M_MoveR / M_MoveTo3 / M_LeftDown …
  · python3 例程：ctypes 加载 msdk.dll，M_Open(1) -> 句柄
  · 厂家说明：键鼠都必须由程序发指令；双头盒子两端都插同一台电脑时可用 *2 系列接口
  · DLL 分 32/64 位：本程序是 64 位 Python，**必须用 64 位的 msdk.dll**
    （32 位的在 64 位进程里 LoadLibrary 会直接失败）

关键设计选择
============
1) 移动：优先用**绝对移动** M_MoveTo3（先调一次 M_ResolutionUsed 告诉盒子屏幕分辨率），
   它一步到位、误差 ±2px，比相对位移稳得多（实测相对位移会被盒子自己的加速放大约 1.4 倍）。
   绝对移动不可用时退回相对移动 M_MoveR + 系统 GetCursorPos 闭环。
   两者都拿不到就如实返回 False，让上层重试。
2) 点击：落点确认之后才按键（和 interception_backend.click 同一套保证）——
   闭环没收敛、光标还在半路时**绝不发按键**，宁可让这一步失败重试。
3) 键盘：用 M_KeyDown2 / M_KeyUp2（Windows VK 码，厂商明确推荐新程序用这套），
   键名与 interception_backend._SCAN_MAP **完全同名**，脚本不用改。
4) 收尾：M_ReleaseAllKey + M_ReleaseAllMouse 双保险，再加显式的键/键抬起，
   绝不留下卡住的左键或按住不放的方向键。
"""
import ctypes
import os
import re
import threading
import time

# ★ 2026-10-18（用户要求）：盒子的 VID/PID 默认按**罗技**写（他自己那只就是 046D:C228）。
#   盒子被"修改工具"改过 ID 之后 M_Open(n) 就打不开了，只能按 VID/PID 找；
#   把常用的这一个放最前，省得每次都从一堆系统 VID 里挨个试。
#   注意：这里只是"优先试"，**任何牌子都能用** —— 见 _candidate_vidpids 的完整清单。
_DEFAULT_VID = 0x046D
_DEFAULT_PID = 0xC228
# 厂商出厂 ID（没改过 ID 的盒子走这两个）
_VENDOR_IDS = ((0xC216, 0x0301), (0xC216, 0x0102))
_VIDPID_RE = re.compile(r"^VID_([0-9A-Fa-f]{4})&PID_([0-9A-Fa-f]{4})")

# 键名 -> Windows 虚拟键码（VK）。键名与 interception_backend._SCAN_MAP 保持一致，
# 这样 KeyCtrl / 状态机 / 智能打怪里现有的键名一个都不用改。
_VK_MAP = {
    "esc": 0x1B,
    "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34, "5": 0x35,
    "6": 0x36, "7": 0x37, "8": 0x38, "9": 0x39, "0": 0x30,
    "-": 0xBD, "=": 0xBB, "backspace": 0x08, "tab": 0x09,
    "q": 0x51, "w": 0x57, "e": 0x45, "r": 0x52, "t": 0x54,
    "y": 0x59, "u": 0x55, "i": 0x49, "o": 0x4F, "p": 0x50,
    "[": 0xDB, "]": 0xDD, "enter": 0x0D, "ctrl": 0x11,
    "a": 0x41, "s": 0x53, "d": 0x44, "f": 0x46, "g": 0x47,
    "h": 0x48, "j": 0x4A, "k": 0x4B, "l": 0x4C,
    ";": 0xBA, "'": 0xDE, "`": 0xC0, "shift": 0x10, "\\": 0xDC,
    "z": 0x5A, "x": 0x58, "c": 0x43, "v": 0x56, "b": 0x42,
    "n": 0x4E, "m": 0x4D,
    ",": 0xBC, ".": 0xBE, "/": 0xBF, "alt": 0x12, "space": 0x20,
    "capslock": 0x14,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74,
    "f6": 0x75, "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79,
    "f11": 0x7A, "f12": 0x7B,
    "numlock": 0x90, "scrolllock": 0x91,
    "numpad7": 0x67, "numpad8": 0x68, "numpad9": 0x69, "numpadsub": 0x6D,
    "numpad4": 0x64, "numpad5": 0x65, "numpad6": 0x66, "numpadadd": 0x6B,
    "numpad1": 0x61, "numpad2": 0x62, "numpad3": 0x63, "numpad0": 0x60,
    "numpaddot": 0x6E,
    # 方向键/编辑键
    "left": 0x25, "right": 0x27, "up": 0x26, "down": 0x28,
    "home": 0x24, "end": 0x23, "pgup": 0x21, "pgdn": 0x22,
    "ins": 0x2D, "del": 0x2E, "numpaddiv": 0x6F, "numpadenter": 0x0D,
    # 左右分工的修饰键（厂家对照表：左Shift 160 / 右Shift 161 / 左Ctrl 162 / 右Ctrl 163 / 左Alt 164 / 右Alt 165）
    "lshift": 0xA0, "rshift": 0xA1, "lctrl": 0xA2, "rctrl": 0xA3,
    "lalt": 0xA4, "ralt": 0xA5,
    "lwin": 0x5B, "rwin": 0x5C,
}

# 设备 IO / dll 均返回 0 表示成功（见厂商 msdk.h：``以下所有命令返回 0: 成功；-1: 失败``）
_OK = 0

# 点击前的最大允许偏差（像素）——和 interception_backend 同一个口径：
# 超过它就先补定位，仍超就**不发点击**（宁可不点，也不能点在旧位置）。
# ★★ 2026-10-19（用户实测：测谎成功后点不到"确认"）：原来 20px 太松 ——
#   按钮本身才几十像素宽，偏 20px 就点到隔壁/空白处了。测谎没有容错，必须是"点到为准"。
CLICK_ARRIVE_MAX_PX = 4


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]


class MsdkBackend:
    """硬件盒子后端（本机 USB / msdk.dll）。盒子没插或 DLL 缺失时 available=False。"""

    name = "hardware"

    def __init__(self, dll_dir=None, log=None, target_res=None, remote=False, vidpid=None):
        # ★ 2026-10-18（单头/双头 + 双机）：
        #   remote=True 表示**被控机不是本机**（典型：双头盒子的被控端插在另一台电脑上）。
        #   这种模式下本机光标和游戏机光标毫无关系，所以：
        #     · 存活自检、落点闭环一律跳过（否则"光标没动"会把好盒子误判成坏的）；
        #     · 绝对移动只用 M_ResolutionUsed(被控机分辨率) + M_MoveTo3_D，误差按厂商的 ±2px；
        #     · cursor_pos() 直接返回 None，避免任何调用方误用本机光标。
        #   target_res=(1366,768) 就是被控机（游戏机）的分辨率，双头模式**必须**传。
        self.available = False
        self.mouse_ok = False
        self._remote = bool(remote)
        self._target_res = None
        try:
            if target_res:
                self._target_res = (max(1, int(target_res[0])), max(1, int(target_res[1])))
        except Exception:
            self._target_res = None
        self._remote_pos = None
        # 界面/配置里填的 VID/PID（"046D:C228" 或 "046D C228"），最优先试
        self._user_vidpid = str(vidpid or "").strip()
        self._log = log
        self._hdl = None
        self._dll = None
        self._dll_path = ""
        self._abs_ok = False
        self._open_error = ""
        self._down_keys = set()
        self._lock = threading.RLock()
        self._user32 = None
        try:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            self._user32.GetCursorPos.argtypes = [ctypes.c_void_p]
            self._user32.GetCursorPos.restype = ctypes.c_int
        except Exception:
            self._user32 = None
        try:
            self._load_dll(dll_dir)
        except Exception as _e:
            self._open_error = repr(_e)
            self._say("键鼠盒子：加载组件失败 %r" % (_e,))
            return
        if self._dll is None:
            return
        try:
            self._open()
        except Exception as _e:
            self.available = False
            self.mouse_ok = False
            self._open_error = repr(_e)
            self._say("键鼠盒子：打开盒子失败 %r" % (_e,))

    # ---------------- 日志 ----------------
    def set_log(self, fn):
        self._log = fn

    def _invoke(self, fn, *args):
        """在锁里取句柄再调用 —— 防"句柄刚被 close 掉、这里还拿 None 去调 DLL"。

        ★ 2026-10-18（崩溃排查）：原来每个方法都是
              if not (self.available and self._hdl): return False
              with self._lock: fn(self._hdl)
          检查在锁外、调用在锁里。切输入方式/改盒子设置时主线程会 close()，
          正好插在这两步之间时，fn 收到的是 None —— ctypes 把 NULL 递给
          msdk.dll，DLL 解引用空指针 -> 访问违例 -> **进程直接没了，没有 Traceback**，
          表现就是"卡一下然后脚本消失"。所有指令一律走这里，这类崩溃就绝了。
        """
        if not callable(fn):
            return False
        with self._lock:
            h = self._hdl
            if not h or not self.available:
                return False
            try:
                return int(fn(h, *args)) == _OK
            except Exception:
                return False

    def _say(self, msg):
        try:
            if callable(self._log):
                self._log(msg)
        except Exception:
            pass

    # ---------------- 加载 DLL ----------------
    def _dll_candidates(self, dll_dir=None):
        here = os.path.dirname(os.path.abspath(__file__))
        cands = []
        if dll_dir:
            cands.append(os.path.join(str(dll_dir), "msdk.dll"))
            cands.append(os.path.join(str(dll_dir), "input_driver", "msdk.dll"))
        cands.append(os.path.join(here, "msdk.dll"))
        # 打包 onefile 时 __file__ 在解压目录，msdk.dll 也会被解到同目录；
        # 另外也认 exe 旁边的 input_driver\msdk.dll（用户手动放的那种）。
        try:
            exe_dir = os.path.dirname(os.path.abspath(os.sys.argv[0] if os.sys.argv else ""))
        except Exception:
            exe_dir = ""
        for base in (exe_dir, os.path.dirname(here)):
            if base:
                cands.append(os.path.join(base, "msdk.dll"))
                cands.append(os.path.join(base, "input_driver", "msdk.dll"))
        # 打包 onefile 的兜底：解压目录通常就在 sys.path 里（模块就在那儿），
        # 顺着 sys.path 再找一圈，免得 __file__ 在某些打包形态下指向别处。
        try:
            for _p in list(os.sys.path):
                if not _p:
                    continue
                cands.append(os.path.join(_p, "msdk.dll"))
                cands.append(os.path.join(_p, "input_driver", "msdk.dll"))
        except Exception:
            pass
        out = []
        for c in cands:
            if c and c not in out:
                out.append(c)
        return out

    def _load_dll(self, dll_dir=None):
        last = ""
        for p in self._dll_candidates(dll_dir):
            if not os.path.isfile(p):
                continue
            try:
                # 让同目录下的依赖也能被找到（厂商 DLL 自带依赖时更稳）
                try:
                    os.add_dll_directory(os.path.dirname(p))
                except Exception:
                    pass
                d = ctypes.WinDLL(p)
            except Exception as e:
                last = "%s -> %r" % (p, e)
                continue
            self._dll = d
            self._dll_path = p
            self._declare(d)
            self._say("键鼠盒子：已加载组件 %s" % p)
            return
        self._dll = None
        self._say("键鼠盒子：找不到可用的组件（msdk.dll）%s" % (last or ""))

    @staticmethod
    def _sig(dll, name, restype, argtypes):
        f = getattr(dll, name)
        f.restype = restype
        f.argtypes = argtypes
        return f

    # ---- 必须有的接口（缺任何一个 -> 这套 dll 不适用，直接报清楚缺谁）----
    _REQUIRED = ("M_Open", "M_Close", "M_MoveR", "M_LeftDown", "M_LeftUp",
                 "M_ReleaseAllMouse", "M_KeyDown2", "M_KeyUp2", "M_ReleaseAllKey")
    # ---- 可选接口（老固件/别的同系列盒子可能没有；没有就退化成相对移动）----
    _OPTIONAL = ("M_ScanAndOpen", "M_MoveTo3", "M_MoveTo3_D", "M_ResolutionUsed",
                 "M_GetAbsCfg", "M_SetAbsCfg", "M_LeftClick", "M_RightDown", "M_RightUp",
                 "M_MiddleDown", "M_MiddleUp", "M_MouseWheel", "M_SetParam")

    def _opt(self, d, name, restype, argtypes):
        """可选接口：dll 里没有就返回 None（调用点自己判）。"""
        if not hasattr(d, name):
            return None
        try:
            return self._sig(d, name, restype, argtypes)
        except Exception:
            return None

    def _declare(self, d):
        """绑定 msdk 接口。**不同型号/不同年代的盒子，只要这套接口就都能用** ——
        必需的缺一个就抛清楚，可选的缺了就退化成相对移动，不影响基本键鼠。
        """
        H = ctypes.c_void_p
        I = ctypes.c_int
        missing = [n for n in self._REQUIRED if not hasattr(d, n)]
        if missing:
            raise RuntimeError("组件缺少必需接口：%s（可能不是同一套 msdk.dll）"
                               % ", ".join(missing))
        self._M_Open = self._sig(d, "M_Open", H, [I])
        self._M_Close = self._sig(d, "M_Close", I, [H])
        self._M_MoveR = self._sig(d, "M_MoveR", I, [H, I, I])
        self._M_LeftDown = self._sig(d, "M_LeftDown", I, [H])
        self._M_LeftUp = self._sig(d, "M_LeftUp", I, [H])
        self._M_ReleaseAllMouse = self._sig(d, "M_ReleaseAllMouse", I, [H])
        self._M_KeyDown2 = self._sig(d, "M_KeyDown2", I, [H, I])
        self._M_KeyUp2 = self._sig(d, "M_KeyUp2", I, [H, I])
        self._M_ReleaseAllKey = self._sig(d, "M_ReleaseAllKey", I, [H])
        self._M_ScanAndOpen = self._opt(d, "M_ScanAndOpen", H, [])
        self._M_Open_VidPid = self._opt(d, "M_Open_VidPid", H, [I, I])
        self._M_MoveTo3 = self._opt(d, "M_MoveTo3", I, [H, I, I])
        self._M_MoveTo3_D = self._opt(d, "M_MoveTo3_D", I, [H, I, I])
        self._M_ResolutionUsed = self._opt(d, "M_ResolutionUsed", I, [H, I, I])
        self._M_GetAbsCfg = self._opt(d, "M_GetAbsCfg", I, [H])
        self._M_SetAbsCfg = self._opt(d, "M_SetAbsCfg", I, [H, I])
        self._M_LeftClick = self._opt(d, "M_LeftClick", I, [H, I])
        self._M_RightDown = self._opt(d, "M_RightDown", I, [H])
        self._M_RightUp = self._opt(d, "M_RightUp", I, [H])
        self._M_MiddleDown = self._opt(d, "M_MiddleDown", I, [H])
        self._M_MiddleUp = self._opt(d, "M_MiddleUp", I, [H])
        self._M_MouseWheel = self._opt(d, "M_MouseWheel", I, [H, I])
        self._M_SetParam = self._opt(d, "M_SetParam", I, [H, I, I, I])
        # ★ 厂商文档："如果出现过将鼠标移动的距离超过屏幕大小，再次 MoveTo 可能无法正确
        #   移动、读取到的坐标也可能不正确，需调用 ResetMousePos 复位"
        self._M_ResetMousePos = self._opt(d, "M_ResetMousePos", I, [H])

    # ---------------- 打开盒子 ----------------
    def _screen_size(self):
        """M_ResolutionUsed 要的那个分辨率。

        ★ 双头盒子必须填**被控机**的：绝对坐标是按这个分辨率换算的，
          填成本机分辨率会让游戏机上的落点整体按比例偏移（实测会差几十像素）。
        """
        if self._target_res is not None:
            return self._target_res
        try:
            w = int(self._user32.GetSystemMetrics(0)) or 1920
            h = int(self._user32.GetSystemMetrics(1)) or 1080
            return w, h
        except Exception:
            return 1920, 1080

    # M_Open 失败时返回 INVALID_HANDLE_VALUE（0xFFFFFFFFFFFFFFFF），**不是 0**。
    # ★ 2026-10-17 真机实测踩到的坑：盒子是**独占打开**的 —— 父进程持有时，
    #   子进程（过测谎 runner）再 M_Open 会拿到 INVALID_HANDLE_VALUE。
    #   旧写法"非零就当成功"会把它当成可用句柄，于是所有指令静默失败。
    _INVALID_HANDLE = 0xFFFFFFFFFFFFFFFF

    @classmethod
    def _valid_handle(cls, h):
        return bool(h) and int(h) != cls._INVALID_HANDLE

    def _verify_alive(self, h=None):
        """这个句柄真的能驱动光标吗？（读光标 -> 右移 -> 再读 -> 复位）

        只给"扫描打开"那条路用：有的固件 / 改过 VID-PID 的盒子会返回一个假句柄，
        所有指令都返回成功、但光标一动不动。读不到光标时按"活着"处理（宁可不拦）。

        ★ 2026-10-17 真机踩到的坑：**步长不能太小** —— 发 2px 时实测盒子（或系统）
          不一定响应，会误判成假句柄。这里用 10 -> 20 -> 40 三档递增试，
          任何一档让光标动了就算活着；无论成功失败都把位移还原。
        """
        h = h if self._valid_handle(h) else self._hdl
        if self._user32 is None or not self._valid_handle(h):
            return True
        # 双头：被控机不是本机，本机光标不会动 —— 用光标判活必然误判成"假句柄"
        if self._remote:
            try:
                if callable(self._M_GetAbsCfg):
                    return True          # 只要接口在就认为句柄可信，交给后面的绝对移动自检兜底
            except Exception:
                pass
            return True
        def _cur():
            p = _POINT()
            if not self._user32.GetCursorPos(ctypes.byref(p)):
                return None
            return (int(p.x), int(p.y))
        try:
            for step in (10, 20, 40):
                p0 = _cur()
                if p0 is None:
                    return True
                self._M_MoveR(h, step, 0)
                time.sleep(0.08)
                p1 = _cur()
                self._M_MoveR(h, -step, 0)
                time.sleep(0.05)
                p2 = _cur()
                if p1 is not None and p1 != p0:
                    return True
                if p2 is not None and p2 != p1:
                    return True
            return False
        except Exception:
            return True

    def _candidate_vidpids(self):
        """要尝试的 VID/PID 列表（**只读注册表，不写任何东西**）。

        顺序：
          ① 界面/配置里填的（box_vidpid，最优先 —— 客户知道自己的盒子是什么就填它）
          ② 默认罗技 046D:C228（本用户那只盒子被改成了这个 ID）
          ③ 厂商出厂 C216:0301（单头）/ C216:0102（双头主控端）
          ④ 本机现存的**所有** USB VID/PID（任何牌子、任何改过的 ID 都覆盖到）

        这样"不管别人用什么牌子的盒子"都能找到：找到不了只可能是盒子没枚举/没响应。
        """
        out = []
        # ① 用户填的（支持 "046D:C228" / "046D C228" / 多个用逗号隔开）
        try:
            raw = str(getattr(self, "_user_vidpid", "") or "")
            for item in raw.replace(";", ",").split(","):
                item = item.strip().replace(":", " ").replace("-", " ")
                if not item:
                    continue
                parts = item.split()
                if len(parts) >= 2:
                    vp = (int(parts[0], 16), int(parts[1], 16))
                    if vp not in out:
                        out.append(vp)
        except Exception:
            pass
        # ② 默认 + ③ 厂商出厂
        for vp in ((_DEFAULT_VID, _DEFAULT_PID),) + tuple(_VENDOR_IDS):
            if vp not in out:
                out.append(vp)
        # ④ 系统里全部
        self._probe_registry_vidpids(out)
        return out

    def _probe_registry_vidpids(self, out):
        """把本机注册表里现存的 USB VID/PID 追加到 out（已存在的跳过）。

        ★ 2026-10-17（用户要求：盒子改过 ID 之后脚本也要能用）：
          厂商的 M_Open(Nbr) 只认**默认** VID/PID，盒子一旦被改过 ID 就打不开，
          而 M_ScanAndOpen 在这种状态下会回一个"假句柄"。所以这里把系统里现存的
          VID/PID 都列出来，交给 _open 挨个用 M_Open_VidPid 试 —— 试到能打开
          **并且真的能驱动光标**的那个才算数（不是盒子的一律打不开/过不了存活校验）。
          本函数只读注册表，不写任何东西。
        """
        try:
            import winreg
        except Exception:
            return
        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"SYSTEM\CurrentControlSet\Enum\USB")
        except Exception:
            return
        try:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                m = _VIDPID_RE.match(str(name or ""))
                if not m:
                    continue
                vp = (int(m.group(1), 16), int(m.group(2), 16))
                if vp != (0, 0) and vp not in out:
                    out.append(vp)
                if i > 400:
                    break
        except Exception:
            pass
        finally:
            try:
                winreg.CloseKey(key)
            except Exception:
                pass
        # 顺序由调用方决定（用户填的 > 默认 > 厂商 > 其余），这里不再排序

    def _reset_mouse_pos(self, h):
        """复位盒子内部的鼠标坐标（厂商要求）。

        ★★★ 2026-10-19（用户实测："脚本很多操作都会把鼠标弄到角落"）：
          本机实测 M_ResetMousePos 会把光标**甩到屏幕左上角 (0,0)** —— 每次开盒
          （点开始 / 停一下再开始 / 连接窗口 / 改设置都会重建后端 -> 重新开盒）
          用户就看到鼠标乱跳。复位本身是必要的（厂商说明：多次 MoveTo 后内部坐标
          会错乱，"发 +100 实际走 -689" 就是它），所以：**记住原位置 -> 复位 ->
          _open 结束时再放回去**（见 _open 末尾的 restore）。
        """
        try:
            if callable(getattr(self, "_M_ResetMousePos", None)):
                self._M_ResetMousePos(h)
        except Exception:
            pass

    def _open(self):
        """打开盒子。三段式查找 —— **改过 VID/PID 的盒子也能找到**：

          ① M_Open(1..8)                     厂商默认 ID；正常情况走这条（最快）
          ② M_ScanAndOpen()                  厂商的扫描接口
          ③ M_Open_VidPid(vid,pid) 逐个试     按系统里现存的 VID/PID 找
                                              （盒子被改过 ID 时靠这条）

        ★ ②③ 两条路都必须过**存活校验**（真的能驱动光标，测完还原位移）：
          实测盒子 ID 被改过之后，SDK 会回一个"假句柄"——每条指令都返回 0、
          光标一动不动。不过校验就会骗用户说"已连接"，点下去却没反应。
        """
        h = None
        how = ""
        # ★ 2026-10-19：开盒过程里 M_ResetMousePos 会把光标甩到左上角 —— 先记下来，
        #   整个 _open 成功后把它放回去（用户要求：不要因为点开始/停止就跳鼠标）。
        _saved_cursor = None
        try:
            _saved_cursor = self.cursor_pos()
        except Exception:
            _saved_cursor = None
        # ---- ① 端口号（厂商默认 ID）----
        for n in range(1, 9):
            try:
                hh = self._M_Open(n)
            except Exception:
                hh = None
            if self._valid_handle(hh):
                h, how = hh, "端口 %d" % n
                break
        # ---- ② 厂商扫描 ----
        if not self._valid_handle(h) and callable(self._M_ScanAndOpen):
            try:
                hh = self._M_ScanAndOpen()
            except Exception:
                hh = None
            if self._valid_handle(hh):
                # ★ 先复位/关轨迹，再自检（否则盒子带着轨迹+错乱坐标，自检必失败）
                self._sanitize(hh)
                if self._verify_alive(hh):
                    h, how = hh, "扫描"
                else:
                    try:
                        self._M_Close(hh)
                    except Exception:
                        pass
                    self._say("键鼠盒子：扫描到的句柄不响应，继续按 VID/PID 找…")
        # ---- ③ 按系统里现存的 VID/PID 逐个试 ----
        if not self._valid_handle(h) and callable(self._M_Open_VidPid):
            for vid, pid in self._candidate_vidpids():
                try:
                    hh = self._M_Open_VidPid(int(vid), int(pid))
                except Exception:
                    hh = None
                if not self._valid_handle(hh):
                    continue
                self._sanitize(hh)
                if self._verify_alive(hh):
                    h, how = hh, "VID %04X:PID %04X（盒子改过 ID）" % (vid, pid)
                    self._connected_vidpid = (int(vid), int(pid))
                    break
                try:
                    self._M_Close(hh)
                except Exception:
                    pass
        if not self._valid_handle(h):
            self.available = False
            self.mouse_ok = False
            self._open_error = "no-device"
            try:
                _tried = len(self._candidate_vidpids())
            except Exception:
                _tried = 0
            self._say("键鼠盒子：没有检测到盒子（试了端口 1-8、扫描、%d 个 VID/PID；"
                      "请确认盒子插好、换一个 USB 口，或把盒子真实的 VID/PID 填到界面上的"
                      "「盒子 VID/PID」）" % _tried)
            return False
        self._hdl = h
        self.available = True
        self.mouse_ok = True
        # ★ 2026-10-17（用户问"崩溃后会不会留东西"）：开机先**清一次残留的按下状态**。
        #   盒子是硬件：只有被明确告诉才会松开。上次如果崩在"按下左键/按键之后、
        #   抬起之前"，进程死了没人发抬起，盒子就会一直保持按下 —— 表现是整台
        #   机器像卡住左键、点哪儿都怪。这里一开机就全抬一次，把这个坑抹掉。
        for _rh in (self._M_ReleaseAllMouse, self._M_ReleaseAllKey):
            try:
                if callable(_rh):
                    _rh(h)
            except Exception:
                pass
        # ★★ 2026-10-17（用户实测"鼠标滑了一个大圈"）：两条厂商文档写明的关键处理。
        #   ① M_ResetMousePos：厂商明确警告 ——「如果出现过将鼠标移动的距离超过屏幕大小，
        #      再次 MoveTo 可能无法正确移动到指定坐标，读取到的坐标也可能不正确，
        #      需调用 ResetMousePos 复位」。我们实测"发 +100 却走了 -689"就是这种
        #      内部坐标错乱状态。开盒先复位一次。
        #   ② ParamType=20 控制**鼠标移动轨迹**（由多条直线组成，每条之间的延时，
        #      默认 10~20ms）。这就是"滑行"的来源：一次相对移动要几百毫秒才走完，
        #      闭环当瞬时一步 -> 残差算错 -> 来回画圈、滑过目标就点击。设 0,0 = 不复位延迟。
        self._reset_mouse_pos(h)
        # ★ 2026-10-18（回归）：这里原来调 M_SetParam(h, 20, 0, 0)（关掉移动轨迹分段延时）。
        #   交接文档里已经写明"实测会让盒子连自检都过不去，已禁用"，代码却还在调 ——
        #   本机回路实测又复现了一次：调完之后绝对定位自检偶发失败。
        #   绝对定位走 M_MoveTo3_D（一步到位、没有轨迹），本来就不需要这个参数，
        #   所以直接不调（等厂商给出合法取值范围再考虑）。
        # 绝对移动：告诉盒子被控机（本机）的分辨率，之后绝对移动才能一步到位
        self._abs_ok = False
        try:
            if not (callable(self._M_ResolutionUsed) and callable(self._abs_fn())):
                raise RuntimeError("这套组件没有绝对定位接口")
            if callable(self._M_GetAbsCfg):
                try:
                    if int(self._M_GetAbsCfg(h)) != 1 and callable(self._M_SetAbsCfg):
                        self._M_SetAbsCfg(h, 1)
                except Exception:
                    pass
            w, hh = self._screen_size()
            ret = int(self._M_ResolutionUsed(h, int(w), int(hh)))
            self._abs_ok = (ret == _OK)
            # ★★ 2026-10-17（用户实测：过测谎时鼠标一动不动）：**绝对定位必须实测一次**。
            #   M_ResolutionUsed 返回 0 只说明接口调通了，不代表 M_MoveTo3 真会动。
            #   实测踩到：绝对移动全部返回 0（成功），光标却一点不动 —— 上层跟随于是
            #   一直以为自己移动了，整段鼠标不动。这里真挪一次做自检，不通过就把
            #   _abs_ok 置 False，上层自动走（可用的）相对移动闭环。
            if self._abs_ok and not self._remote:
                # ★ 2026-10-18：自检跑两轮（第一轮偶发失败——刚开盒时盒子状态可能还没就绪），
                #   两轮都不动才判定"绝对定位不可用"。
                _abs_bad = 0
                try:
                    for _try in range(2):
                        _p0 = self.cursor_pos()
                        if _p0 is None:
                            break
                        _tx, _ty = int(_p0[0]) + 40, int(_p0[1]) + 30
                        _af = self._abs_fn()
                        if not callable(_af) or int(_af(h, _tx, _ty)) != _OK:
                            _abs_bad += 1
                            continue
                        time.sleep(0.12)
                        _p1 = self.cursor_pos()
                        try:
                            if callable(_af):
                                _af(h, int(_p0[0]), int(_p0[1]))
                        except Exception:
                            pass
                        if _p1 is not None and _p1 != _p0:
                            _abs_bad = 0
                            break
                        _abs_bad += 1
                        time.sleep(0.05)
                except Exception:
                    pass
                if _abs_bad >= 2:
                    self._abs_ok = False
                if not self._abs_ok:
                    self._say("键鼠盒子：绝对定位自检没通过（命令返回成功但光标不动），"
                              "已自动改用相对移动闭环")
            self._say("键鼠盒子：盒子已连接（%s，分辨率 %dx%d，绝对移动=%s）"
                      % (how or "?", w, hh, "可用" if self._abs_ok else "不可用"))
        except Exception as e:
            self._abs_ok = False
            self._say("键鼠盒子：绝对移动初始化失败（改用相对移动闭环）：%r" % (e,))
        # 让盒子自己的点击/按键时序带一点随机，更像人（失败也不影响功能）
        try:
            self._M_SetParam(h, 0, 40, 90)     # 单击按键按下-抬起延时 40~90ms
            self._M_SetParam(h, 8, 40, 90)     # 单击鼠标按下-抬起延时
        except Exception:
            pass
        # ★ 2026-10-19：把开盒时被复位甩走的鼠标放回原位（绝对定位可用时才折腾）
        if _saved_cursor is not None and self._abs_ok:
            try:
                self.mouse_move_abs(int(_saved_cursor[0]), int(_saved_cursor[1]))
            except Exception:
                pass
        return True

    # ---------------- 查询 ----------------
    def mouse_button_capable(self):
        return bool(self._hdl)

    def cursor_pos(self):
        """光标屏幕坐标（屏幕物理像素）。读不到返回 None。

        ★ 双头模式返回 None：被控机的光标本机读不到，绝不能拿本机光标冒充。
        """
        if self._remote:
            return None
        if self._user32 is None:
            return None
        try:
            p = _POINT()
            if self._user32.GetCursorPos(ctypes.byref(p)):
                return (int(p.x), int(p.y))
        except Exception:
            pass
        return None

    def _note_remote_pos(self, x, y):
        """记一下盒子自己认为的坐标（双头模式下唯一能拿到的"位置"）。

        厂商文档写明 M_GetCurrMousePos 是 DLL 自己记账（记录 MoveTo/MoveTo3 调用），
        不是读被控机系统光标 —— 所以它只能证明"命令被接受"，不能证明"真的动了"。
        """
        self._remote_pos = (int(x), int(y))
        try:
            if callable(getattr(self, "_M_GetCurrMousePosX", None)):
                self._remote_pos = (int(self._M_GetCurrMousePosX(self._hdl)),
                                    int(self._M_GetCurrMousePosY(self._hdl)))
        except Exception:
            pass

    def remote_pos(self):
        """双头模式：盒子侧记账的坐标（诊断/日志用，不代表游戏机光标真的在这）。"""
        return self._remote_pos

    def status_text(self):
        if self._hdl:
            vp = getattr(self, "_connected_vidpid", None)
            if vp:
                return "已连接（%04X:%04X）" % (int(vp[0]), int(vp[1]))
            return "已连接"
        if self._dll is None:
            return "未连接：缺少组件（msdk.dll）"
        if self._open_error == "scan-handle-dead":
            return "未连接：盒子不响应（拔插一次，或恢复出厂设置）"
        if self._open_error == "no-device":
            return "未连接：没有检测到盒子"
        return "未连接"

    # ---------------- 键盘 ----------------
    @staticmethod
    def _vk_of(key):
        return _VK_MAP.get(str(key).strip().lower())

    def key_down(self, key):
        vk = self._vk_of(key)
        if vk is None:
            return False
        ok = self._invoke(self._M_KeyDown2, int(vk))
        if ok:
            try:
                self._down_keys.add(str(key).strip().lower())
            except Exception:
                pass
        return ok

    def key_up(self, key):
        vk = self._vk_of(key)
        if vk is None:
            return False
        ok = self._invoke(self._M_KeyUp2, int(vk))
        try:
            self._down_keys.discard(str(key).strip().lower())
        except Exception:
            pass
        return ok

    def tap(self, key):
        if not self.key_down(key):
            return False
        return self.key_up(key)

    # ---------------- 鼠标 ----------------
    def mouse_move_rel(self, dx, dy):
        """相对移动。返回是否成功。"""
        if not self.mouse_ok:
            return False
        return self._invoke(self._M_MoveR, int(dx), int(dy))

    def _sanitize(self, h):
        """拿到句柄后**立刻**做的两件事（厂商文档），必须在存活自检之前做。

        ★★ 2026-10-17 实测教训：盒子如果带着"移动轨迹分段延时（默认 10~20ms/段）
          + 内部坐标错乱"的状态，连**存活自检本身都会失败**（实测表现为
          "扫描到的句柄不响应" -> 最终误报"没有检测到盒子"）。所以顺序必须是
          先复位、先关轨迹，再做"真的动了吗"的自检。
        """
        self._reset_mouse_pos(h)
        # ★★ 2026-10-17 实测：ParamType=20 设成 (0,0) 之后，盒子连"存活自检"都过不了
        #   （表现为"扫描到的句柄不响应" -> 误报"没有检测到盒子"）。
        #   所以这里**先不设**，等拿到厂商确认的合法取值范围再启用。
        #   轨迹问题改用"移动后等它走完再算残差"来兜（见 _move_rel_small 的 settle）。
        pass

    def _abs_fn(self):
        """绝对移动函数：**优先 M_MoveTo3_D（一步到位、无移动轨迹）**。

        ★★ 2026-10-17（用户实测："点弹窗时鼠标滑了一个大圈"）：厂商文档写明
          M_MoveTo3 是"带移动轨迹"的，而 M_MoveTo3_D 是"一步到位（没有移动轨迹）"。
          带轨迹那个会花几百毫秒慢慢滑，闭环把它当瞬时一步 -> 越修越偏、画圈，
          还会在滑过目标的瞬间被误判"到位"就点了。所以默认用 _D 版本。
        """
        if callable(getattr(self, "_M_MoveTo3_D", None)):
            return self._M_MoveTo3_D
        if callable(getattr(self, "_M_MoveTo3", None)):
            return self._M_MoveTo3
        return None

    def mouse_move_abs(self, x, y):
        """绝对移动（屏幕像素）。绝对功能不可用、或**实际没挪动**时返回 False。

        ★★ 2026-10-17（用户实测：过测谎时鼠标一动不动）：盒子的 M_MoveTo3 会返回 0
        （=成功）却根本不移动光标 —— 和之前"扫描打开拿到假句柄"是同一类问题：
        **返回 0 不等于真的执行了**。所以这里读一次光标确认；真没动就报 False，
        调用方（跟随/点击）会立刻退回相对移动，不至于整段不动。
        """
        if not (self.available and self._hdl and self.mouse_ok and self._abs_ok):
            return False
        if self._remote:
            # ★ 双头：本机光标不会动，只能信 SDK 返回值 + 盒子自己的坐标记账
            try:
                with self._lock:
                    _af = self._abs_fn()
                    if not callable(_af) or int(_af(self._hdl, int(x), int(y))) != _OK:
                        return False
                self._note_remote_pos(x, y)
                return True
            except Exception:
                return False
        try:
            p0 = self.cursor_pos()
            with self._lock:
                _af = self._abs_fn()
                if not callable(_af) or int(_af(self._hdl, int(x), int(y))) != _OK:
                    return False
            time.sleep(0.012)
            p1 = self.cursor_pos()
            if p0 is None or p1 is None:
                return True          # 读不到光标就当成功（宁可不拦）
            return bool(p1 != p0)
        except Exception:
            return False

    def _button(self, which, down):
        fn = {
            ("left", True): self._M_LeftDown, ("left", False): self._M_LeftUp,
            ("right", True): self._M_RightDown, ("right", False): self._M_RightUp,
            ("middle", True): self._M_MiddleDown, ("middle", False): self._M_MiddleUp,
        }.get((which, bool(down)))
        return self._invoke(fn)          # 中/右键可能没有 -> _invoke 里 callable 判掉

    def mouse_wheel(self, n):
        return self._invoke(self._M_MouseWheel, int(n))

    def _move_rel_small(self, dx, dy, cap=6, settle=0.012):
        """把一次相对移动**拆成小步**发出去（每步 <= cap 单位）。

        ★★ 2026-10-17（用户实测：点测谎弹窗时鼠标"滑了一个大圈"）：
          Windows 的指针加速是**非线性**的 —— 位移超过加速阈值（本机 MouseThreshold1=6）
          会被放大（实测最高 2.63 倍）。闭环里一发大残差 -> 被放大 -> 冲过目标 ->
          下一拍残差更大 -> 在目标附近来回画圈；而且滑过容差的那一瞬间会被误判
          "已到位"，于是点在空中。拆成小步后每步都在线性区（增益 1:1），
          闭环才能收敛。用累计取整避免拆分漂移（和过测谎拆步同一套做法）。
        """
        try:
            dx, dy = int(dx), int(dy)
            if dx == 0 and dy == 0:
                return True
            _n = max(1, int(max(abs(dx), abs(dy)) // cap) + (1 if max(abs(dx), abs(dy)) % cap else 0))
            _ok = True
            _px = _py = 0
            for _i in range(1, _n + 1):
                _tx = int(round(dx * _i / _n))
                _ty = int(round(dy * _i / _n))
                _sx, _sy = _tx - _px, _ty - _py
                _px, _py = _tx, _ty
                if _sx or _sy:
                    if not self.mouse_move_rel(_sx, _sy):
                        _ok = False
                    time.sleep(settle)
            return _ok
        except Exception:
            return False

    def _place_cursor(self, tx, ty, log=None):
        """把光标精确放到 (tx,ty)。

        ★★★ 2026-10-19（用户实测：测谎成功后"确认"按钮点不到，鼠标一直滑）：
          以前的顺序是"绝对一次 + click_precision 相对闭环补残差"，实测这条路在本机
          根本收敛不了 —— 两个坐标系混用了：
            · 目标是 ClientToScreen 得到的坐标（本进程非 DPI 感知 -> 逻辑坐标）
            · click_precision 里读光标用 GetPhysicalCursorPos（物理坐标，= 逻辑 × 1.25）
          于是"差 -528px"这种数字其实是 1.25 倍缩放造成的假残差，越补越偏、来回滑圈。
          而**绝对定位是准的**（本机实测 0px，且不受指针加速/DPI 影响）。
          现在：绝对定位优先（最多 3 次，容差 4px）；只有绝对定位不可用时，
          才用**本文件自己**的相对闭环 —— 读回一律走 self.cursor_pos()，
          和目标严格同一个坐标系，不会再有缩放错位。
        """
        _say = log if callable(log) else (lambda _m: None)
        _tol = CLICK_ARRIVE_MAX_PX
        # ★ 双头：本机读不到被控机光标，闭环无从谈起 —— 只做绝对定位（厂商标称 ±2px）
        if self._remote:
            return bool(self.mouse_move_abs(tx, ty))
        cur = None
        if self._abs_ok:
            for _i in range(3):
                try:
                    self.mouse_move_abs(tx, ty)
                except Exception:
                    pass
                time.sleep(0.02)
                cur = self.cursor_pos()
                if cur is None:
                    return True                      # 读不到光标就当成功（宁可不拦）
                if max(abs(cur[0] - tx), abs(cur[1] - ty)) <= _tol:
                    return True
            _say("  ⚠️ 绝对定位没到位（目标 %d,%d 现在 %s），改用相对闭环补齐"
                 % (tx, ty, cur))
            # ★ 先重新告诉盒子一次分辨率：分辨率被改过（切分辨率/换屏）时绝对会整体缩放
            try:
                _w, _h = self._screen_size()
                if callable(self._M_ResolutionUsed):
                    self._M_ResolutionUsed(self._hdl, int(_w), int(_h))
                    time.sleep(0.01)
            except Exception:
                pass
        # ② 相对闭环补齐（**自己的**闭环：读回和目标同一个坐标系）
        #    ★ 不再用 click_precision.closed_loop_move —— 它内部用物理坐标读光标，
        #      和这里的逻辑坐标目标混用，1.25 倍缩放会让残差永远补不完。
        _AO = None
        try:
            try:
                from .click_precision import _AccelOff as _AO
            except Exception:
                from click_precision import _AccelOff as _AO
        except Exception:
            _AO = None
        _ctx = None
        try:
            if _AO is not None:
                _ctx = _AO(log)
                _ctx.__enter__()
            _deadline = time.monotonic() + 1.6
            _last = None
            for _i in range(30):
                cur = self.cursor_pos()
                if cur is None:
                    return False
                _last = cur
                _dx, _dy = tx - cur[0], ty - cur[1]
                if max(abs(_dx), abs(_dy)) <= _tol:
                    return True
                if time.monotonic() > _deadline:
                    break
                # 加速度已临时关闭 -> 位移 1:1；仍拆成小步（盒子固件对大步有平滑）
                self._move_rel_small(_dx, _dy, cap=40, settle=0.004)
                time.sleep(0.008)
            ok = (_last is not None
                  and max(abs(_last[0] - tx), abs(_last[1] - ty)) <= _tol)
            if not ok:
                _say("  ⚠️ 键鼠盒子闭环未收敛（目标 %d,%d 现在 %s）" % (tx, ty, _last))
            return bool(ok)
        except Exception:
            return False
        finally:
            if _ctx is not None:
                try:
                    _ctx.__exit__(None, None, None)
                except Exception:
                    pass

    def click(self, hwnd, x, y):
        """硬件级左键单击（客户区坐标 -> 屏幕坐标）。

        和 interception_backend.click 同一套保证：
          ① 先把光标弄到目标附近（绝对 + 闭环补残差）；
          ② 落点确认（超过 CLICK_ARRIVE_MAX_PX 就**不发按键**，交给上层重试）；
          ③ 原地按下/抬起，抬起失败重试 3 次，绝不留卡住的左键。
        """
        if not (self.available and self._hdl and self.mouse_ok):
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
        _lg = getattr(self, "_log", None)

        placed = self._place_cursor(tx, ty, log=_lg)
        # ★★ 2026-10-17（用户实测："在滑的过程中就触发了点击"）：闭环说"到位"可能是
        #   **滑过目标的那一瞬间**。这里等它停稳再确认一次，没停稳就再补一轮闭环；
        #   下面的落点确认仍然会拦住"没到位就不点"。
        #   ★ 2026-10-18：双头模式没有远端光标回读，这两次确认全部跳过（只信绝对定位）。
        if not self._remote:
            try:
                time.sleep(0.08)
                _c = self.cursor_pos()
                if _c is not None and max(abs(_c[0] - tx), abs(_c[1] - ty)) > CLICK_ARRIVE_MAX_PX:
                    placed = self._place_cursor(tx, ty, log=_lg)
                    time.sleep(0.08)
            except Exception:
                pass
        if not placed and not self._remote:
            # ② 落点确认：绝不点在旧位置
            cur = self.cursor_pos()
            if cur is None or max(abs(cur[0] - tx), abs(cur[1] - ty)) > CLICK_ARRIVE_MAX_PX:
                if callable(_lg):
                    try:
                        _lg("  ⛔ 键鼠盒子：光标未到位（目标 %d,%d，现在 %s），本次不发点击"
                            % (tx, ty, cur))
                    except Exception:
                        pass
                return False
        # ③ 按下 / 抬起
        try:
            if not self._button("left", True):
                return False
            time.sleep(0.07)
            if not self._button("left", False):
                for _ in range(3):
                    if self._button("left", False):
                        break
                    time.sleep(0.05)
                else:
                    return False
        except Exception:
            return False
        return True

    def release_all(self):
        """把按下的键和鼠标键全部放开（收尾安全网，必须真的释放）。"""
        try:
            with self._lock:
                if self._hdl:
                    try:
                        self._M_ReleaseAllKey(self._hdl)
                    except Exception:
                        pass
                    try:
                        self._M_ReleaseAllMouse(self._hdl)
                    except Exception:
                        pass
        except Exception:
            pass
        # 双保险：逐个显式抬起（有些固件的 ReleaseAll 只清状态、不发动作）
        try:
            for _b in ("left", "right", "middle"):
                self._button(_b, False)
        except Exception:
            pass
        try:
            for _k in list(getattr(self, "_down_keys", ()) or ()):
                try:
                    self.key_up(_k)
                except Exception:
                    pass
            try:
                self._down_keys.clear()
            except Exception:
                pass
        except Exception:
            pass
        return True

    def close(self, release=True):
        """收尾：先释放所有按键，再关盒子端口。可重复调用。"""
        if release:
            try:
                self.release_all()
            except Exception:
                pass
        # ★ 2026-10-18：句柄**在锁里**清空 —— 否则"命令线程刚检查完 _hdl 非空、
        #   这里把它置 None、命令线程再拿 None 调 DLL"这个窗口还在（会硬崩）。
        try:
            with self._lock:
                h, self._hdl = self._hdl, None
                self.available = False
                self.mouse_ok = False
                if h:
                    try:
                        self._M_Close(h)
                    except Exception:
                        pass
        except Exception:
            self._hdl = None
            self.available = False
            self.mouse_ok = False
