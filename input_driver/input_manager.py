# -*- coding: utf-8 -*-
"""统一输入管理器 —— 四条可选输入通道。

    "driver" -> 本机 Interception 驱动注入（本机软件驱动级）
    "net"    -> 双机：把指令发给被控端 agent，由它在游戏机上用驱动执行
    "hidbox" -> HID 盒子（客户自备）：把指令发给插在游戏机上的硬件 HID 盒子（网络）
    "hardware"   -> 硬件级输入（盒子**插在本机 USB**，走厂商 msdk.dll）

★ 本机 SendInput（系统按键）通道已按用户要求**彻底删除**：
  · 不再 import sendinput_backend（该文件已标记弃用，仅留作历史参考）；
  · 驱动不可用时**绝不**静默回退到系统按键，而是：
      - 打一条明确错误日志（同一原因 15 秒冷却，不刷屏）
      - driver_available 暴露为 False，供界面显示
      - 所有输入调用变成**空操作**（不抛异常、不打断主循环）；
  · 旧配置里的 "auto" / "sendinput" 一律归一到 "driver"，老 config.json 不会失效。

★ 三条通道的优先级（用户要求："有硬件用硬件，没硬件用现有驱动"）：
  · mode="hidbox" ：只走盒子。盒子不可用 -> **不注入任何输入**（绝不偷偷回落驱动，
                    免得用户以为在用盒子），日志/状态明确说"HID 盒子未连接"；
  · mode="auto"   ：盒子已配置且探测通 -> 盒子；否则 -> 本机驱动；两者都不行 -> 无输入。
                    ★ 注意这个 "auto" 是**代码里显式传进来的优先级模式**，
                      和 config.json 里的老值 "auto" 不是一回事：老配置值经
                      normalize_mode() 仍然归一到 "driver"（见下），保持不变。
  · mode="driver" / "net" ：行为与以前完全一致。

主脚本只调用 press(key, down) / tap(key) / click(x, y) / release_all / mouse_move_rel，
不关心底层实现。
"""
import time

from .interception_backend import InterceptionBackend
from .net_backend import NetBackend, discover as _net_discover, auto_pair as _net_auto_pair
from .esp32_backend import Esp32Backend


try:                                    # 盒子后端单独兜一层：它坏了也不许影响本机驱动/双机
    from .hidbox_backend import HidBoxBackend
    HIDBOX_IMPORT_OK = True
except Exception:                       # pragma: no cover
    HidBoxBackend = None                # type: ignore
    HIDBOX_IMPORT_OK = False

try:                                    # ★ 2026-10-17：硬件级输入（盒子的本机 USB 版）
    from .msdk_backend import MsdkBackend
    MSDK_IMPORT_OK = True
except Exception:                       # pragma: no cover
    MsdkBackend = None                  # type: ignore
    MSDK_IMPORT_OK = False

# 界面上显示的中文名（下拉框用）。键是存进 config.json 的值 —— 别改键，只改显示。
# ★ 界面文案一律不出现驱动英文名：只显示"驱动输入 / 网络 / HID 盒子"。
BACKEND_LABELS = {
    "driver":     "本机 · 驱动输入",
    # ★ 2026-10-18：「双机 · 网络」这个输入方式已删除（双机改由「键鼠盒子 · 单头」承担）。
    #   内部 net 后端仍然存在（键鼠盒子单头走它），但不作为可选输入方式出现。
    "hidbox":     "HID 盒子（需自备）",
    # ★ 2026-10-17（用户要求）：硬件级输入 —— 盒子**插在本机**（USB），
    #   走厂商 msdk.dll。与上面那个"网络 HID 盒子"是两回事：那个盒子插在别的机器上。
    "hardware":   "键鼠盒子",
    "esp32":      "ESP32-S3 键鼠板",
    # ★ 2026-10-21（用户要求）：VNC 自带指令通道 —— 连上 VNC 后键鼠直接走它，
    #   不用再插盒子。选中它就是"用 VNC 发指令"。
    "vnc":        "VNC（远程桌面）",
}
BACKEND_LABELS_REV = {v: k for k, v in BACKEND_LABELS.items()}
DEFAULT_PORT = 47653

# 同一条"没有输入"的原因最多 15 秒报一次，避免每帧刷屏
WARN_COOLDOWN = 15.0

DRIVER_MISSING_MSG = ("❌ 本机驱动未安装：脚本不会有任何输入。"
                      "① 把「输入方式」换成【键鼠盒子】（硬件，零安装，最稳）；"
                      "② 确实要用驱动再装驱动")
NET_OFFLINE_MSG = ("❌ 双机 · 网络未连接：脚本不会有任何输入，"
                   "请先填被控端配对码再点「自动发现并连接」")
HIDBOX_OFFLINE_MSG = ("❌ HID 盒子未连接：脚本不会有任何输入，"
                      "请在功能页填盒子 IP/端口后点「测试连接」；"
                      "没有盒子就选「本机 · 驱动输入」")
HIDBOX_MISSING_MSG = "❌ HID 盒子未连接：鼠标移动/点击不会有任何动作"
HARDWARE_OFFLINE_MSG = ("❌ 键鼠盒子未连接：脚本不会有任何输入，"
                        "请把硬件盒子插到本机 USB 口，再看一眼界面上的盒子状态")
HARDWARE_MISSING_MSG = "❌ 键鼠盒子未连接：鼠标移动/点击不会有任何动作"
MOUSE_MISSING_MSG = "❌ 驱动鼠标不可用：鼠标移动/点击不会有任何动作"

# 旧内部值 / 旧界面文案 -> 新内部值。
# 历史上 config.json 里存过 auto / sendinput，老代码里也可能直接传 "auto"
# （例如 vision_module/lie_alert 里的 InputManager(mode="auto")）——
# 统一在这里归一，保证不会再有任何一条路走到系统按键。
_LEGACY_ALIAS = {
    "auto": "driver",
    "sendinput": "driver",
    "driver": "driver",
    "net": "net",
    "hidbox": "hidbox",
    # ★ 2026-10-17 硬件级输入（本机 USB 盒子）
    "hardware": "hardware",
    "msdk": "hardware",
    "硬件级输入": "hardware",
    "键鼠盒子": "hardware",
    # ★ 2026-10-21：VNC 输入（走 RFB 指令通道）
    "vnc": "vnc",
    "远程桌面": "vnc",
    "VNC（远程桌面）": "vnc",
    "hid_box": "hidbox",
    "hid-box": "hidbox",
    "hid box": "hidbox",
    # 虚拟 HID（WinUHid）那一套已整体删除：老配置里的 virtualhid / winuhid /
    # virtual_hid / 本机 · 虚拟 HID 等写法，一律由 normalize_mode() 兜底归到 driver。
    "hid盒子": "hidbox",
    "盒子": "hidbox",
    "本机 · 驱动（Interception）": "driver",
    "本机 · 系统按键（SendInput）": "driver",
    "自动（有驱动用驱动，否则系统按键）": "driver",
    "双机 · 网络": "net",
    "双机 · 网络控制（连被控端）": "net",
    # HID 盒子：界面文案（含历史/别名写法）-> 内部值
    "HID 盒子（需自备）": "hidbox",
    "hid 盒子（需自备）": "hidbox",
    "HID 盒子（客户自备）": "hidbox",
    "hid 盒子（客户自备）": "hidbox",
    "HID 盒子": "hidbox",
    "hid 盒子": "hidbox",
}

# "auto" 作为**代码里显式传入**的优先级模式：有盒子用盒子，没盒子用本机驱动。
# （老配置里的 "auto" 归一到 driver —— 那条规则在 normalize_mode 里，没改。）
_AUTO_TOKENS = ("auto", "自动")


def normalize_mode(mode):
    """任何历史值 / 界面文案 -> "driver" / "net" / "hidbox"；认不出来的一律归到本机驱动。

    ★ 老配置值 "auto" / "sendinput" 仍然归一到 "driver"（保持现状，老 config.json 不失效）。
    """
    s = str(mode).strip()
    if s in BACKEND_LABELS:
        return s
    # ★ 2026-10-18：界面显示名（比如「键鼠盒子」）也要能直接反查回内部值 ——
    #   以前只认写死的别名表，改了显示名就会掉回 driver（实测：选「键鼠盒子」
    #   被当成「本机 · 驱动输入」，于是盒子完全不发指令）。
    try:
        if s in BACKEND_LABELS_REV:
            return BACKEND_LABELS_REV[s]
    except Exception:
        pass
    if s.lower() in _LEGACY_ALIAS:
        return _LEGACY_ALIAS[s.lower()]
    return _LEGACY_ALIAS.get(s, "driver")


def _mode_for_manager(mode):
    """InputManager 内部模式：显式传 "auto" = 优先级模式（盒子优先，其次本机驱动）。"""
    if str(mode).strip().lower() in _AUTO_TOKENS:
        return "auto"
    return normalize_mode(mode)



def label_of(mode):
    """内部值 -> 界面中文名（认不出来的就原样返回，别再抛 KeyError）。"""
    try:
        m = normalize_mode(mode)
        if m == "net":
            # net 不再是一个可选输入方式，它只是「键鼠盒子·单头」背后的中继通道
            return "键鼠盒子（单头 · 中继）"
        return BACKEND_LABELS.get(m, m)
    except Exception:
        return str(mode)


def mode_of(label):
    """界面中文名 -> 内部值。"""
    return normalize_mode(label)


# ★ 2026-10-17：进程内「开机清一次残留按键」的标志（见 InputManager.__init__）。
_STARTUP_RELEASED = [False]


class InputManager:
    def __init__(self, mode="driver", dll_dir=None, net_cfg=None, hidbox_cfg=None, log=None):
        self.mode = _mode_for_manager(mode)
        self._dll_dir = dll_dir          # 盒子/驱动共用；set_hardware 重开盒子时要用
        # ★ 本机唯一通道：Interception 驱动。没有 driver_available 就没有输入。
        self.driver = InterceptionBackend(dll_dir=dll_dir)
        # ★★ 2026-10-17（用户实测反馈：脚本一直动我的右键）：
        #   「上次崩溃留下的卡住按键」**只在整个进程里清一次**，就放在这里。
        #   绝不能放进 InterceptionBackend.__init__ —— 那个构造被 recheck_driver()
        #   每 ~2 秒调用一次，在里面注入输入会持续打断用户自己的鼠标操作。
        #   模块级标志保证一个进程只注入一次。
        try:
            if not _STARTUP_RELEASED[0]:
                _STARTUP_RELEASED[0] = True
                self.driver.release_all()          # 只抬左键（见 release_all 注释）
        except Exception:
            pass
        # 当前真正接管的通道；None = 现在没有任何输入能力（所有调用都是空操作）
        self.active = None
        # 双机模式：net_cfg = {"host": "...", "port": 47653, "token": "...", "log": fn}
        self.net = None
        if net_cfg:
            try:
                self.net = NetBackend(net_cfg.get("host", "127.0.0.1"),
                                      int(net_cfg.get("port", DEFAULT_PORT)),
                                      net_cfg.get("token", ""),
                                      log=net_cfg.get("log"))
                try:
                    self.net.frame_size = self._frame_size
                except Exception:
                    pass
                self.net.start()
            except Exception:
                self.net = None
        # ★ 2026-10-18（用户要求）：双机 = 键鼠盒子（单头，盒子插在游戏机，走中继/网络）。
        #   True 时「键鼠盒子」这个模式实际走 net 后端；False 时走本机 msdk。
        self._box_remote = False
        # ★ 2026-10-18：脚本机画面归一化尺寸（默认 1366x768），中继用它换算点击坐标
        self._frame_size = (1366, 768)
        # HID 盒子（客户自备）：hidbox_cfg = {"ip","port","proto","uuid"}（都可缺省）
        self.hidbox = HidBoxBackend(log=log) if HIDBOX_IMPORT_OK else None
        # ★ 2026-10-17（用户要求）：硬件级输入 —— 盒子插在**本机**，走 msdk.dll。
        #   它和上面那个"HID 盒子"不是一回事：那个盒子插在**别的机器**上走网络。
        #   构造时就会去开盒子端口（没插/缺 msdk.dll 就是 available=False，什么都不发）。
        #   外面再兜一层异常：硬件后端再怎么样也不许把 InputManager 构造搞崩。
        self.hardware = None
        self.esp32 = Esp32Backend()
        # ★ 2026-10-21：VNC 输入后端（连上 VNC 时用它发键鼠，不需要盒子）
        self.vnc = None
        if MSDK_IMPORT_OK:
            try:
                self.hardware = MsdkBackend(dll_dir=dll_dir, log=log)
            except Exception:
                self.hardware = None
        self._log = log
        self._warn_key = ""
        self._last_warn = 0.0
        # 驱动状态重探（给界面用）：只记节流时间戳
        self._driver_probe_t = 0.0
        if hidbox_cfg:
            try:
                self.hidbox_configure(ip=hidbox_cfg.get("ip"),
                                      port=hidbox_cfg.get("port"),
                                      proto=hidbox_cfg.get("proto"),
                                      uuid=hidbox_cfg.get("uuid"))
            except Exception:
                pass
        self._resolve()

    # ---------------- 通道选择 ----------------
    def _hidbox_ok(self):
        """盒子现在能不能发指令（= 已配置 且 最近一次探测通）。"""
        try:
            return bool(self.hidbox is not None and getattr(self.hidbox, "available", False))
        except Exception:
            return False

    def _hardware_ok(self):
        """键鼠盒子现在能不能发指令。

        · 双头（默认）：盒子主控端插在本机，走 msdk.dll —— 构造后端时已经开过端口；
        · 单头：盒子插在游戏机，本机通过**中继**（net 后端）发指令，这里看中继连没连上。
        两种情况不可用都是 False（所有调用空操作并报错，绝不回落本机驱动）。
        """
        try:
            if getattr(self, "_box_remote", False):
                return bool(self.net is not None and self.net.connected())
            return bool(self.hardware is not None
                        and getattr(self.hardware, "available", False))
        except Exception:
            return False

    def _pick_local(self):
        """本机通道自动选择：装了驱动就用驱动。

        ★ 驱动是**真设备级**输入（在系统里就是一台真实鼠标/键盘）；
          没有任何软件注入（SendInput / mouse_event / SetCursorPos 已全部移除）。
          没装驱动 -> None（空操作并报错，绝不回退软件注入）。
        ★ 2026-10-17：虚拟 HID 那一套已整体删除，这里不再有第二个候选。
        """
        try:
            if self.driver is not None and self.driver.available:
                return self.driver
        except Exception:
            pass
        return None

    def _resolve(self):
        if self.mode == "net":
            # 双机：只发给被控端。没配对成功就是空操作 ——
            # 绝不能在本机兜底（那会在脚本机的桌面上乱按键/乱点）。
            self.active = self.net
        elif self.mode == "hidbox":
            # 盒子模式：只走盒子。盒子不可用 -> active=None（空操作，绝不回落驱动）
            self.active = self.hidbox if self._hidbox_ok() else None
        elif self.mode == "hardware":
            # 硬件级输入：只走硬件盒子。没插盒子/组件缺失 -> active=None
            # （空操作并报错，**绝不**偷偷回落到本机驱动 —— 用户以为在用盒子时
            #   实际在本机乱按键是最糟的）。
            if getattr(self, "_box_remote", False):
                self.active = self.net if self._hardware_ok() else None
            else:
                self.active = self.hardware if self._hardware_ok() else None
        elif self.mode == "esp32":
            self.active = self.esp32 if self.esp32.available else None
        elif self.mode == "vnc":
            # ★ 2026-10-21：键鼠走 VNC 的 RFB 指令通道。没连上就空操作
            #   （绝不偷偷回落到本机驱动 —— 那会在脚本机桌面上乱点）。
            self.active = self.vnc if (self.vnc is not None
                                        and getattr(self.vnc, "available", False)) else None
        elif self.mode == "auto":
            # 有盒子先走盒子，否则本机按"装了哪个用哪个"选 HID / 驱动
            self.active = self.hidbox if self._hidbox_ok() else self._pick_local()
        else:
            # 本机（driver）：只走驱动；不装就是空操作（见 _pick_local）
            self.active = self._pick_local()

    def set_hardware(self, remote=None, target_res=None, vidpid=None):
        """★ 2026-10-18：按配置重新打开硬件盒子（双头模式用）。

        remote=True 表示**双头盒子**：主控端插脚本机、被控端插另一台电脑。
          这种模式下被控机不是本机 —— 必须告诉盒子**被控机**的分辨率，
          而且不能再用本机光标做存活/落点校验（详见 msdk_backend 的注释）。
        remote=False（默认）就是单头/双头都插本机，行为和以前完全一样。

        target_res 收 "1366x768" 这样的字符串或 (w,h)。
        """
        if not MSDK_IMPORT_OK:
            return None
        res = None
        try:
            if isinstance(target_res, (tuple, list)) and len(target_res) >= 2:
                res = (int(target_res[0]), int(target_res[1]))
            elif target_res:
                _w, _h = str(target_res).lower().split("x")
                res = (int(_w), int(_h))
        except Exception:
            res = None
        try:
            old = self.hardware
            if old is not None:
                try:
                    old.close(release=False)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            self.hardware = MsdkBackend(dll_dir=getattr(self, "_dll_dir", None),
                                        log=getattr(self, "_log", None),
                                        target_res=res, remote=bool(remote),
                                        vidpid=(vidpid or None))
        except Exception as e:
            self.hardware = None
            try:
                self._log("硬件盒子重开失败：%r" % (e,))
            except Exception:
                pass
            return None
        try:
            self._resolve()
        except Exception:
            pass
        return self.hardware

    def set_mode(self, mode):
        """切换输入方式并在离开 ESP32-S3 模式时释放板端键鼠。"""
        previous_mode = self.mode
        self.mode = _mode_for_manager(mode)
        self._resolve()
        if previous_mode == "esp32" and self.mode != "esp32":
            self.esp32.close()
        return self.mode

    def set_esp32(self, port, target_res):
        """配置串口和游戏机分辨率。连接由测试或定时探测建立。"""
        configured = self.esp32.configure(port, target_res)
        if self.mode == "esp32":
            self._resolve()
        return configured

    def esp32_status(self):
        return self.esp32.status_text()

    def esp32_test(self):
        if self.mode != "esp32":
            return False, "当前输入方式未启用 ESP32-S3 键鼠板"
        result = self.esp32.test_connection()
        if self.mode != "esp32":
            self.esp32.close()
            return False, "当前输入方式未启用 ESP32-S3 键鼠板"
        self._resolve()
        return result

    def recheck_esp32(self, min_interval=2.0):
        if self.mode != "esp32":
            return False
        ready = self.esp32.recheck(min_interval)
        if self.mode != "esp32":
            self.esp32.close()
            return False
        self._resolve()
        return ready

    def esp32_jump_available(self):
        return self.mode == "esp32" and self.esp32.supports_jump_attack

    def jump_attack(self, jump, attack, hold_ms, extra_ms, delays_ms, gaps_ms):
        return self.mode == "esp32" and self.esp32.jump_attack(
            jump, attack, hold_ms, extra_ms, delays_ms, gaps_ms)

    def cancel_jump_attack(self):
        return self.mode == "esp32" and self.esp32.cancel_jump_attack()

    def set_log(self, fn):
        """接一个日志回调（主程序把它接到界面日志上）。"""
        self._log = fn
        try:
            if self.hidbox is not None:
                self.hidbox.set_log(fn)
        except Exception:
            pass
        try:
            if self.hardware is not None and hasattr(self.hardware, "set_log"):
                self.hardware.set_log(fn)
        except Exception:
            pass
        # ★ 2026-10-12：驱动/网络后端以前**没接**日志 —— 它们内部"闭环未收敛、
        #   被屏幕边缘挡住"这类关键诊断全被吞掉，用户只能看到"点了没反应"。
        for _b in (getattr(self, "driver", None), getattr(self, "net", None)):
            try:
                if _b is not None and hasattr(_b, "set_log"):
                    _b.set_log(fn)
            except Exception:
                pass

    # ---------------- 状态（给界面显示用） ----------------
    @property
    def available(self):
        return bool(self.active is not None and getattr(self.active, "available", False))
    @property
    def input_available(self):
        """现在这条通道能不能真的发指令。"""
        if self.mode == "net":
            return self.net is not None
        if self.mode == "hidbox":
            return self._hidbox_ok()
        if self.mode == "hardware":
            return self._hardware_ok()
        if self.mode == "esp32":
            return self.esp32.available
        if self.mode == "vnc":
            _ok = bool(self.vnc is not None and getattr(self.vnc, "available", False))
            if _ok and self.active is None:
                self._resolve()
            return _ok
        if self.mode == "auto":
            return bool(self._hidbox_ok() or self.driver.available)
        return bool(self.driver.available)

    @property
    def backend_name(self):
        if self.active is None:
            return "none"
        return getattr(self.active, "name", "none")

    @property
    def driver_available(self):
        """本机驱动是否可用。False = 脚本不会有任何本机输入。"""
        return bool(self.driver.available)

    # ---------------- HID 盒子（客户自备） ----------------
    @property
    def hidbox_available(self):
        """盒子现在能不能发指令（界面的「已连接 / 未连接」看这个）。"""
        return self._hidbox_ok()

    @property
    def hidbox_configured(self):
        try:
            return bool(self.hidbox is not None and self.hidbox.configured())
        except Exception:
            return False

    def hidbox_status(self):
        """盒子状态行文案：未配置 / 已连接 / 未连接：<原因>（界面直接显示）。"""
        if self.hidbox is None:
            return "模块未加载"
        try:
            return str(self.hidbox.status_text())
        except Exception:
            return "未连接"

    # ---------------- 硬件盒子（本机 USB / msdk） ----------------
    @property
    def hardware_available(self):
        """盒子能不能发指令（单头时看中继，双头时看本机 msdk）。"""
        return self._hardware_ok()

    def hardware_status(self):
        """盒子状态行文案：已连接（…）/ 未连接：<原因>（界面直接显示）。

        ★ 2026-10-18：单头（盒子插在游戏机）时盒子本身不在本机 ——
          状态要看**中继连没连上**，不能去读本机 msdk。
        """
        if getattr(self, "_box_remote", False):
            try:
                if self.net is not None and self.net.connected():
                    return "已连接（单头 · 中继 %s:%d）" % (self.net.host, int(self.net.port))
                return "未连接：中继没连上"
            except Exception:
                return "未连接"
        if self.hardware is None:
            return "模块未加载"
        try:
            return str(self.hardware.status_text())
        except Exception:
            return "未连接"

    def hardware_recheck(self, min_interval=2.0):
        """后台复查盒子（界面 0.5 秒轮询里调；内部节流）。

        · 单头：盒子在游戏机，状态看中继连接；
        · 双头/单机：盒子在本机，掉了就按同样的参数重开一次（盒子中途插上能自己恢复）。
        """
        if getattr(self, "_box_remote", False):
            self._resolve()
            return self._hardware_ok()
        if self.hardware is None:
            return False
        try:
            if bool(getattr(self.hardware, "available", False)):
                return True
        except Exception:
            pass
        now = time.monotonic()
        if (now - float(getattr(self, "_hw_probe_t", 0.0) or 0.0)) < float(min_interval):
            return False
        self._hw_probe_t = now
        if not MSDK_IMPORT_OK:
            return False
        try:
            res = getattr(getattr(self, "hardware", None), "_target_res", None)
            self.set_hardware(remote=not bool(getattr(self, "_box_remote", False)),
                              target_res=res)
        except Exception:
            pass
        self._resolve()
        return self._hardware_ok()

    def hidbox_configure(self, ip=None, port=None, proto=None, timeout=None, uuid=None,
                         probe=True):
        """配置（或改配）盒子；改完**立刻生效**（重新选通道）。

        probe=True  ：马上探一次（发一帧连接包），探通才 available=True；
        probe=False ：只记配置、不动网络（界面线程用它，避免等网络回包卡界面）。

        返回：现在盒子能不能用。
        """
        if self.hidbox is None:
            return False
        try:
            kw = {"probe": bool(probe)}
            if timeout is not None:
                kw["timeout"] = timeout
            if uuid is not None:
                kw["uuid"] = uuid
            self.hidbox.configure(ip, port,
                                  proto if proto is not None else None,
                                  **kw)
        except Exception:
            pass
        self._resolve()
        return self._hidbox_ok()

    def hidbox_test(self):
        """探一次盒子连接，返回 (ok, detail)；detail 直接显示到界面上。"""
        if self.hidbox is None:
            return False, "HID 盒子模块没加载"
        try:
            ok, detail = self.hidbox.test_connection()
        except Exception as e:
            ok, detail = False, "测试失败（%s）" % type(e).__name__
        self._resolve()
        return bool(ok), str(detail)

    def recheck_hidbox(self, min_interval=5.0):
        """后台复查盒子（界面 0.5 秒轮询里调；内部节流；只在盒子模式下探）。"""
        if self.hidbox is None:
            return False
        if self.mode not in ("hidbox", "auto"):
            return self._hidbox_ok()
        try:
            ok = self.hidbox.recheck(min_interval=min_interval)
        except Exception:
            ok = self._hidbox_ok()
        self._resolve()
        return bool(ok)

    def recheck_driver(self, min_interval=2.0):
        """重新探测一次驱动是否可用（给界面 0.5 秒轮询调用；内部节流）。

        驱动可能**中途**装上（刚点完一键安装/刚重启）或中途失效，
        界面上的「可用 / 驱动未安装」要能自己跟着变，所以这里真的重探一次。
        探测结果和现在一致就不换后端（零影响）；不一致才换。
        """
        fresh = None
        try:
            now = time.monotonic()
            if (now - float(self._driver_probe_t or 0.0)) < float(min_interval):
                return self.driver_available
            self._driver_probe_t = now
            previous = self.driver
            previous_active = self.active
            fresh = InterceptionBackend(dll_dir=self._dll_dir)
            was = bool(getattr(previous, "available", False))
            now_ok = bool(getattr(fresh, "available", False))
            if now_ok == was:
                return was
            self.driver = fresh
            try:
                self._resolve()
            except Exception:
                self.driver = previous
                self.active = previous_active
                raise
            if previous is not None:
                previous.close(release=previous_active is previous)
            return now_ok
        except Exception:
            return self.driver_available
        finally:
            if fresh is not None and self.driver is not fresh:
                try:
                    fresh.close(release=False)
                except Exception:
                    pass

    # ---------------- "没有输入"的提示（不崩、不静默、不刷屏） ----------------
    def warn_no_input(self):
        """把"现在没有任何输入"的原因报到日志里（同一原因 15 秒冷却）。"""
        if self.mode == "net":
            self._warn("net", NET_OFFLINE_MSG)
        elif self.mode == "hidbox":
            self._warn("hidbox", HIDBOX_OFFLINE_MSG)
        elif self.mode == "hardware":
            self._warn("hardware", HARDWARE_OFFLINE_MSG + "（%s）" % self.hardware_status())
        elif self.mode == "esp32":
            self._warn("esp32", "❌ ESP32-S3 键鼠板：" + self.esp32_status())
        elif self.mode == "vnc":
            self._warn("vnc", "❌ VNC 输入未连接：脚本不会有任何输入，"
                              "先点「连接 VNC」（画面通了键鼠也就通了）")
        elif self.mode == "auto":
            if self.hidbox_configured:
                self._warn("hidbox", HIDBOX_OFFLINE_MSG)
            else:
                self._warn("driver", DRIVER_MISSING_MSG)
        else:
            self._warn("driver", DRIVER_MISSING_MSG)

    def _warn(self, key, msg):
        now = time.monotonic()
        if key == self._warn_key and (now - self._last_warn) < WARN_COOLDOWN:
            return
        self._warn_key = key
        self._last_warn = now
        try:
            fn = self._log
            if callable(fn):
                fn(msg)
            else:
                print(msg)
        except Exception:
            pass

    def _backend(self):
        """当前能用的后端；没有就报一次日志并返回 None（调用方当作空操作）。"""
        if self.mode == "esp32" and not self.esp32.available:
            self._resolve()
        # ★ 2026-10-21：VNC 输入是**异步连接**的 —— 连上之后必须重新 _resolve()，
        #   否则 active 一直是 None（键鼠永远发不出去，界面还显示"未连接"）。
        if self.mode == "vnc" and self.active is None \
                and self.vnc is not None and getattr(self.vnc, "available", False):
            self._resolve()
        if self.active is not None:
            if self.mode in ("hidbox", "auto") and self.active is self.hidbox \
                    and not self._hidbox_ok():
                self._resolve()
            if self.active is not None:
                return self.active
        self.warn_no_input()
        return None

    # ---------------- 键盘 ----------------
    def key_down(self, key):
        b = self._backend()
        if b is None:
            return False
        try:
            return b.key_down(key)
        except Exception:
            return False

    def key_up(self, key):
        b = self._backend()
        if b is None:
            return False
        try:
            return b.key_up(key)
        except Exception:
            return False

    def tap(self, key):
        b = self._backend()
        if b is None:
            return False
        try:
            return b.tap(key)
        except Exception:
            return False

    # ---------------- 鼠标 ----------------
    def mouse_move_rel(self, dx, dy):
        """鼠标【相对】移动：盒子/双机/VNC 走各自通道，单机走驱动；不可用就是空操作。

        不用 SetCursorPos（瞬间跳坐标，最容易被看出不是真人操作）。
        跟随本身是【闭环】的（每帧重读真实坐标再逼近），有偏差下一帧自然补回来。
        """
        m = self.mode
        if m in ("net", "hidbox", "hardware", "esp32", "vnc"):
            b = self._backend()
            if b is None:
                return False
            try:
                return bool(b.mouse_move_rel(int(dx), int(dy)))
            except Exception:
                return False
        if m == "auto" and self.active is not None and self.active is not self.driver:
            b = self._backend()
            if b is None:
                return False
            try:
                return bool(b.mouse_move_rel(int(dx), int(dy)))
            except Exception:
                return False
        if not self.driver.available:
            self.warn_no_input()
            return False
        if not getattr(self.driver, "mouse_ok", False):
            self._warn("mouse", MOUSE_MISSING_MSG)
            return False
        try:
            return bool(self.driver.mouse_move_rel(int(dx), int(dy)))
        except Exception:
            return False

    def mouse_abs_capable(self):
        """当前通道支不支持**绝对定位**（盒子的 M_MoveTo3）。

        ★ 2026-10-18：过测谎跟随用它决定"一次到位"还是"拆步闭环"。
        """
        try:
            b = self.active
        except Exception:
            return False
        if b is None:
            return False
        try:
            if bool(getattr(b, "_abs_ok", False)):
                return True
        except Exception:
            pass
        fn = getattr(b, "mouse_abs_capable", None)
        try:
            return bool(fn()) if callable(fn) else False
        except Exception:
            return False

    def mouse_move_abs(self, x, y):
        """绝对移动到屏幕坐标；后端不支持/失败都返回 False（调用方退回相对移动）。"""
        try:
            b = self.active
            fn = getattr(b, "mouse_move_abs", None) if b is not None else None
            if not callable(fn):
                return False
            return bool(fn(int(x), int(y)))
        except Exception:
            return False

    def mouse_backend_name(self):
        if self.mode == "esp32":
            return "esp32" if self.esp32.available else "none"
        if self.mode == "net" and self.net is not None:
            return "net"
        if self.active is self.hidbox and self.active is not None:
            return "hidbox"
        if self.active is self.hardware and self.active is not None:
            return "hardware"
        if self.mode == "vnc" and self.vnc is not None \
                and getattr(self.vnc, "available", False):
            return "vnc"
        if self.driver.available and getattr(self.driver, "mouse_ok", False):
            return "driver"
        return "none"

    def click(self, hwnd, x, y):
        """点击：盒子走盒子、双机发给被控端、单机走驱动鼠标。没有通道就空操作。"""
        b = self._backend()
        if b is None:
            return False
        try:
            ok = bool(b.click(hwnd, x, y))
        except Exception:
            ok = False
        if not ok and self.mode != "net":
            if b is self.hidbox:
                self._warn("mouse", HIDBOX_MISSING_MSG)
            elif b is self.hardware:
                self._warn("mouse", HARDWARE_MISSING_MSG)
            elif b is self.esp32:
                self._warn("esp32-click", "❌ ESP32-S3 点击失败，检查目标坐标和分辨率（%s）"
                           % self.esp32_status())
            elif b is self.vnc:
                self._warn("mouse", "❌ VNC 输入未连接：鼠标移动/点击不会有任何动作")
            else:
                self._warn("mouse", MOUSE_MISSING_MSG)
        return ok

    def release_all(self):
        try:
            if self.active is not None:
                self.active.release_all()
        except Exception:
            pass
        if self.mode in ("hidbox", "auto") and self.hidbox is not None \
                and self.active is not self.hidbox:
            try:
                self.hidbox.release_all()
            except Exception:
                pass
        return True

    def net_status(self):
        """双机模式下的连接状态，给界面显示用。"""
        if self.net is None:
            return None
        st = dict(getattr(self.net, "stats", {}) or {})
        st["connected"] = bool(self.net.connected())
        st["target"] = "%s:%d" % (self.net.host, self.net.port)
        return st

    def friendly_name(self):
        """当前输入方式的中文说明 —— 界面直接显示这一句。"""
        if self.mode == "net":
            if self.net is None:
                return "双机 · 网络（还没填配对码）"
            return "双机 · 网络（%s %s:%d）" % (
                "已连接" if self.net.connected() else "未连接",
                self.net.host, self.net.port)
        if self.mode == "hidbox":
            return "HID 盒子（%s）" % self._hidbox_short_status()
        if self.mode == "hardware":
            return "键鼠盒子（%s）" % self.hardware_status()
        if self.mode == "esp32":
            return "ESP32-S3 键鼠板（%s）" % self.esp32_status()
        if self.mode == "vnc":
            try:
                return "VNC 输入（%s）" % (self.vnc.status_text() if self.vnc else "未配置")
            except Exception:
                return "VNC 输入"
        if self.mode == "auto":
            if self._hidbox_ok():
                return "HID 盒子（已连接）"
            if self.driver.available:
                return "本机 · 驱动输入"
            if self.hidbox_configured:
                return "HID 盒子（未连接）"
            return "本机 · 驱动输入 · 驱动未安装（可改用键鼠盒子）"
        if self.driver.available:
            return "本机 · 驱动输入"
        return "本机 · 驱动输入 · 驱动未安装（可改用键鼠盒子）"

    def _hidbox_short_status(self):
        """盒子的短状态（未配置 / 已连接 / 未连接），不带具体原因。"""
        st = "未配置"
        try:
            st = str(self.hidbox.status_text()) if self.hidbox is not None else "模块未加载"
        except Exception:
            st = "未连接"
        if st.startswith("未连接"):
            return "未连接"
        return st

    # ---------------- 双机：配对 ----------------
    def set_net(self, host=None, port=None, code=None, log=None, keep_mode=False):
        """配置（或改配）双机后端；传 None 的项不改。

        keep_mode=True：只配置/连接，**不把模式切成 net** —— 键鼠盒子（单头）
        用这条：界面上的"输入方式"始终是「键鼠盒子」，内部由 _box_remote 决定走中继。
        """
        if self.net is None:
            self.net = NetBackend(host or "127.0.0.1", int(port or DEFAULT_PORT),
                                  code or "", log=log)
            try:
                self.net.frame_size = self._frame_size
            except Exception:
                pass
            self.net.start()
        else:
            if host is not None:
                self.net.host = str(host)
            if port is not None:
                self.net.port = int(port)
            if code is not None:
                self.net.token = str(code)
        if keep_mode:
            self._resolve()
        elif self.mode != "net":
            self.set_mode("net")
        else:
            self._resolve()
        return self.net

    def query_rect(self, timeout=0.8):
        """问被控端要游戏窗口客户区 (l, t, w, h)；连不上/单机返回 None。"""
        try:
            net = getattr(self, "net", None)
            if net is not None and getattr(net, "connected", lambda: False)():
                return net.query_rect(timeout)
        except Exception:
            pass
        return None

    def set_frame_size(self, w, h):
        """脚本机画面归一化后的尺寸（默认 1366x768）—— 中继用它把点击换算成客户区像素。"""
        try:
            self._frame_size = (int(w), int(h))
        except Exception:
            return
        try:
            if self.net is not None:
                self.net.frame_size = self._frame_size
        except Exception:
            pass

    def set_vnc_input(self, host=None, port=5900, password="", frame_size=None, log=None,
                      crop_frac=None):
        """配置/重连 VNC 输入后端（键鼠走 VNC 的 RFB 指令通道）。

        ★ 2026-10-21（用户要求）：VNC 本来就带指令传输 —— 连上 VNC 后键鼠直接
          发 PointerEvent/KeyEvent 到游戏机，不用按键盒。
          host 传 ""/None 表示关掉 VNC 输入。
        """
        try:
            if not host:
                old = self.vnc
                self.vnc = None
                if old is not None:
                    try:
                        old.close()
                    except Exception:
                        pass
                self._resolve()
                return None
            from .vnc_backend import VncInputBackend
        except Exception:
            try:
                from vnc_backend import VncInputBackend   # noqa
            except Exception as e:
                self._warn("vnc", "❌ VNC 输入模块加载失败：%r" % (e,))
                return None
        try:
            old = self.vnc
            try:
                if old is not None:
                    old.set_frame_size(*self._frame_size)
            except Exception:
                pass
            if old is not None and getattr(old, "host", "") == str(host).strip() \
                    and int(getattr(old, "port", 0) or 0) == int(port or 5900):
                try:
                    if crop_frac is not None and hasattr(old, "set_crop_frac"):
                        old.set_crop_frac(crop_frac)
                except Exception:
                    pass
                if not getattr(old, "available", False):
                    try:
                        import threading as _th
                        _th.Thread(target=old.connect, daemon=True,
                                   name="vnc-in-reconn").start()
                    except Exception:
                        pass
                self._resolve()
                return old
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            be = VncInputBackend(str(host).strip(), int(port or 5900), password or "",
                                 frame_size=self._frame_size, log=log or self._log,
                                 crop_frac=crop_frac)
            self.vnc = be
            self._resolve()
            return be
        except Exception as e:
            self.vnc = None
            self._warn("vnc", "❌ VNC 输入初始化失败：%r" % (e,))
            return None

    def set_box_remote(self, remote=None, host=None, port=None, code=None, log=None):
        """键鼠盒子是"单头（盒子在游戏机，走中继）"还是"双头（主控端插本机）"。"""
        if remote is not None:
            self._box_remote = bool(remote)
        if self._box_remote and (host is not None or port is not None or code is not None):
            self.set_net(host=host, port=port, code=code, log=log, keep_mode=True)
        self._resolve()
        return self._box_remote

    @staticmethod
    def net_discover(timeout=1.5):
        """广播找局域网里的被控端，返回 [{"ip","port","name"}]。"""
        return _net_discover(timeout=timeout)

    def net_auto_pair(self, code, hosts=None, log=None, timeout=1.5):
        """自动配对：广播找 + 手填地址兜底，配上第一个能连的。返回地址字典或 None。"""
        r = _net_auto_pair(code, hosts=hosts, log=log, timeout=timeout)
        if r:
            self.set_net(host=r["ip"], port=r["port"], code=code, log=log)
        return r

    def close(self):
        for b in (self.net, self.driver, self.hidbox, self.hardware, self.esp32,
                  getattr(self, "vnc", None)):
            try:
                if b is not None:
                    b.close()
            except Exception:
                pass
