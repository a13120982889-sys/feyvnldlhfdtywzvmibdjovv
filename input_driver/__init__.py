# -*- coding: utf-8 -*-
"""输入驱动包：统一键盘/鼠标后端（Interception + 双机网络 + HID 盒子 + 硬件级输入）。

用法：
    from input_driver.input_manager import InputManager
    im = InputManager(mode="driver")        # 本机：Interception 驱动
    im = InputManager(mode="net")           # 双机：发给被控端
    im = InputManager(mode="hidbox")        # HID 盒子（客户自备）：发给局域网里的盒子
    im = InputManager(mode="hardware")      # 硬件级输入：盒子插在本机 USB
    im.key_down("left")
    im.key_up("left")
    im.tap("a")
    im.click(hwnd, x, y)

★ 本机 SendInput（系统按键）通道已删除：
  `sendinput_backend.py` 只剩历史参考，**不再被任何代码 import**，不要再用它。
"""
from .input_manager import InputManager, normalize_mode, label_of, mode_of
from .interception_backend import InterceptionBackend
from .hidbox_backend import HidBoxBackend
# ★ 2026-10-17：硬件级输入（本机 USB 盒子 / msdk.dll）。纯 ctypes，
#   import 时不会碰硬件（真正开盒子端口发生在 InputManager 构造后端时）。
from .msdk_backend import MsdkBackend
# ★ 2026-10-16：模拟真人的鼠标轨迹（pyinterception 移植，纯标准库）。
#   这里显式 import 一次，是为了让 Nuitka 的静态分析一定能看到它 ——
#   lie_runner 和 komari_ld.mouse 里都是"函数内延迟 import"，
#   打包脚本又没有 --include-package=input_driver，只靠静态跟踪不够稳。
from . import human_trajectory  # noqa: F401
# ★ 2026-10-17（用户要求）：虚拟 HID（WinUHid）那一套已整体删除 ——
#   后端文件、下拉项、一键安装/卸载、状态标签全部移除。

__all__ = ["InputManager", "InterceptionBackend", "HidBoxBackend",
           "MsdkBackend", "normalize_mode", "label_of", "mode_of", "human_trajectory"]
