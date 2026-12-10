# -*- coding: utf-8 -*-
"""本地鼠标"闭环校正"定位（只服务**本机**后端）。

★ 为什么需要这个模块（真机实测出来的产品级 bug，2026-09-29）
  · 主程序 ceshi_latest.py 启动时调了 `SetProcessDPIAware()`，所以它拿到的
    `ClientToScreen` / `GetCursorPos` 都是**物理像素**。
  · 虚拟 HID（WinUHid）的相对鼠标位移，Windows 是按**逻辑像素**消费的 ——
    实测（DPI=120 / 缩放 125%，加速关）：
        发 40  → 光标走 50 物理像素
        发 80  → 走 100
        发 127 → 走 159
        发 200 → 走 250
    即 `物理位移 = HID 单位 × 1.25`，**1.25 正好是 DPI 缩放**。
  · 老代码 `winuhid_backend.click()` 是"算目标物理坐标 → 发一次相对位移 → 按键"，
    **不做校验** —— 于是 125% 缩放的机器上**行程超出 25%**。
    以本机 1366x768 客户区、屏幕原点 (546,44) 实测（加速关）：
        目标客户区(300,650)=屏幕(846,694)，发 (260,610)，落到 (911,846) → 误差 165px
        目标客户区(1000,120)=屏幕(1546,164)，发 (960,80)，落到 (1786,184) → 误差 241px
    按钮只有 104x66 → **点击必然失效**。100% 缩放的机器上才正常。
  · 另外**指针加速**会把这个偏差放大到不可预测：实测加速开时
        HID 200 → 走 619 物理像素（倍率 3.1），HID 32 → 走 81（倍率 2.5）……
    倍率随速度变，是**非线性**的，任何"猜一个比例"的写法都不可能准。

★ 修法（两步，缺一不可）
  1. **按 DPI 缩放换算**：`delta_hid = 残差物理像素 / S`，S = 当前 DPI / 96。
  2. **闭环校正**：移动 → `GetCursorPos` 读回 → 再算残差 → 再补……最多 N 次。
     第 1 步让"正确比例"的情况**一次到位**（实测 1 次迭代、误差 0.0px）；
     闭环负责吃掉"比例猜偏/系统有抖动"的零头（S 故意猜成 1.0 也只多花 4 次迭代）。
  3. **必须确保指针加速是关的**：加速开时倍率随速度变（1.0~3.1），是非线性的，
     闭环会震荡。本模块自己读加速设置，**如果不是关的就临时关掉、点完立刻还原**，
     并把这件事打进日志（只改指针加速，不动鼠标速度；用户"增强指针精确度"的勾选
     在点击结束时会回到原样）。

★ 适用范围
  · 适用：本机后端（`winuhid` / `virtualhid`）。光标本机、能读回位置、能量 DPI 缩放。
  · 不适用：**双机（net）/ HID 盒子（hidbox）** —— 光标在**远端**机器上，
    本机 `GetCursorPos` 读到的是本机光标，做闭环只会越修越偏。这两条路的出路是
    "被控端自己做闭环"或"要求被控端 100% 缩放且关加速"。
  · Interception（本机驱动）走**绝对坐标**协议（0~65535 归一化），没有"相对位移
    × DPI 缩放"这个问题，因此不需要闭环（已核对代码，见报告）。

★ 边界情况（贴屏幕边缘 / 目标在屏幕外）
  光标被屏幕边界夹住时怎么发都到不了目标。此时**有限次尝试后立刻放弃**，
  返回 `(False, 位置, 误差, "被屏幕边缘挡住")`，绝不空转 —— 调用方拿到 False
  就当"这次点击没点准"照常往下走，不会卡住整条重连流程。
"""
from __future__ import annotations

import ctypes
import threading
import time

# ---- 可调常量（自测/排查会把实际用的值打出来）----
CLICK_TOLERANCE_PX = 3      # 收敛判据：残差 <= 3 物理像素就算点到（按钮 104x66，3px 绰绰有余）
CLICK_MAX_ITERS = 60        # 迭代上限（含第一次移动）。实测：scale 猜对 1 次就够；
                            # scale 故意猜偏 2 倍也只要 8~9 次，这里留到 10 次。
CLICK_NO_PROGRESS_PX = 0.5  # 一步下来位移小于这个值 = 没动（被边界夹住）
CLICK_DEADLINE_S = 1.20     # 总时长上限，防止任何意外把流程拖住
CLICK_SETTLE_S = 0.006      # 每次移动后给系统一点时间更新光标位置
CLICK_MIN_EFFECTIVE = 2     # HID 单位 < 2 时系统常常直接忽略（实测发 1 走 0），补足到 2
# ★ 2026-10-01（点击乱跑的真根因）：单步位移上限。
#   虚拟 HID/驱动的相对移动是排队异步生效的，一次发太多会在队列里积压，
#   闭环读到的是滞后位置 -> 以为到了，其实还在走。限幅后每步都能被及时消费。
CLICK_MAX_STEP_PX = 40
# 单步之后等光标停稳的最长时间（秒）；连续两次读数一致就提前结束等待
CLICK_SETTLE_MAX_S = 0.08
# ★★ 2026-10-12（用户实测"掉线重连时鼠标来回移动但点不中"）：
#   细步限幅 40px/步 + 总时限 1.2 秒，遇到"光标离目标很远"（重连会在每次匹配前
#   把光标挪到屏幕右下角）就常常走不到就超时；调用方"没收敛也照常按键" -> 点在半路。
#   所以加一段"粗调"：离目标超过这个距离就一次性整段发过去，再进细步闭环收敛。
CLICK_COARSE_THRESHOLD_PX = 160   # 残差超过它就先粗调（整段发）
CLICK_COARSE_MAX_STEPS = 3        # 粗调最多几步（防贴边缘时空转）

SPI_GETMOUSE, SPI_SETMOUSE = 0x0003, 0x0004

_ACCEL_LOCK = threading.Lock()      # 多线程同时点击时，别把加速开关互相踩乱


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


# ★ 2026-10-01（真实窗口实测出来的故障）：**不要**用 ctypes.windll.user32。
#   ctypes.windll 会把 user32 缓存在进程级，函数对象也是共享的 —— 别的模块
#   （winuhid_backend.click）给它设了 argtypes=[POINTER(它自己的结构)] 之后，
#   我们这里传自己的 _POINT 就会抛 ArgumentError，被 except 吞掉变成"读不回光标位置"，
#   闭环立刻放弃 -> 盲发一次错误位移 -> 点击落空（用户看到的"点了没反应"）。
#   改用**私有** WinDLL 句柄：函数对象独立，argtypes 各设各的，互不干扰。
_u32 = ctypes.WinDLL("user32", use_last_error=True)
try:
    _u32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _u32.GetCursorPos.restype = ctypes.c_bool
except Exception:
    pass


def get_cursor_pos():
    """当前光标位置（**物理像素**，因为主程序是 DPI 感知的）。拿不到返回 None。"""
    p = _POINT(0, 0)
    try:
        if _u32.GetCursorPos(ctypes.byref(p)):
            return int(p.x), int(p.y)
    except Exception:
        # 万一 argtypes 又被别人动了：清掉再试一次（不吃哑巴亏）
        try:
            _u32.GetCursorPos.argtypes = None
            _u32.GetCursorPos.restype = ctypes.c_bool
            if _u32.GetCursorPos(ctypes.byref(p)):
                return int(p.x), int(p.y)
        except Exception:
            pass
    return None


def dpi_scale(hwnd=None):
    """当前 DPI 缩放 S = DPI/96（物理像素 = 逻辑像素 × S）。

    优先按**窗口**的 DPI（多屏不同缩放时更准），拿不到再退回系统 DPI，最后退回 1.0。
    实测：本机 DPI=120 -> S=1.25，与"发 40 走 50"完全吻合。

    ★ 必须显式声明 argtypes/restype：64 位下 ctypes 默认按 c_int 处理返回值，
      会把 DPI 值取错（实测过：不声明时这里返回了 1.0，而真实是 1.25）。
    """
    u = ctypes.windll.user32
    try:
        if hwnd:
            fn = u.GetDpiForWindow
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_uint
            d = int(fn(ctypes.c_void_p(int(hwnd))))
            if d > 0:
                return d / 96.0
    except Exception:
        pass
    try:
        fn = u.GetDpiForSystem
        fn.argtypes = []
        fn.restype = ctypes.c_uint
        d = int(fn())
        if d > 0:
            return d / 96.0
    except Exception:
        pass
    try:
        g = ctypes.windll.gdi32
        u.GetDC.argtypes = [ctypes.c_void_p]
        u.GetDC.restype = ctypes.c_void_p
        u.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GetDeviceCaps.argtypes = [ctypes.c_void_p, ctypes.c_int]
        g.GetDeviceCaps.restype = ctypes.c_int
        hdc = u.GetDC(None)
        d = int(g.GetDeviceCaps(hdc, 88))       # LOGPIXELSX
        u.ReleaseDC(None, hdc)
        if d > 0:
            return d / 96.0
    except Exception:
        pass
    return 1.0


def get_pointer_accel():
    """读指针加速设置 (threshold1, threshold2, accel)。读不到返回 None。"""
    try:
        a = (ctypes.c_int * 3)()
        if ctypes.windll.user32.SystemParametersInfoW(SPI_GETMOUSE, 0, ctypes.byref(a), 0):
            return [int(a[0]), int(a[1]), int(a[2])]
    except Exception:
        pass
    return None


def set_pointer_accel(v):
    """写指针加速设置。成功返回 True。"""
    try:
        a = (ctypes.c_int * 3)(int(v[0]), int(v[1]), int(v[2]))
        return bool(ctypes.windll.user32.SystemParametersInfoW(
            SPI_SETMOUSE, 0, ctypes.byref(a), 0))
    except Exception:
        return False


class _AccelOff(object):
    """上下文管理器：临时关掉指针加速（点完还原），并在日志里说一声。

    ★ 为什么必须关：加速开的倍率随速度变（实测 1.0~3.1），是非线性的，
      闭环会震荡到几百像素外（已实测）。关掉之后响应是纯线性的
      "物理位移 = HID 单位 × DPI缩放"，闭环一次就到位。
    ★ 只改"指针加速"，不动鼠标速度滑块；退出时**原样还原**。
    """

    def __init__(self, log=None):
        self.log = log
        self.saved = None
        self.changed = False
        self._locked = False

    def __enter__(self):
        self.saved = get_pointer_accel()
        if self.saved is None:
            return self
        # ★ 只有当"加速实际开着"时才动系统设置。判断口径与 Set 的语义一致：
        #   accel 标志位为 0 就是关的（SPI_SETMOUSE 用 [0,0,0] 关加速）。
        #   ★ 刻意**不**用 `== [0,0,0]` 来判：那种写法在有阈值/非零标志的组合下会漏判。
        if not int(self.saved[2]):
            return self
        # ★ 2026-10-02：记住"锁到底拿到没有"，__exit__ 按它释放。
        #   旧实现按 self.changed 释放 —— 一旦 set_pointer_accel 失败，
        #   changed 保持 False，锁就被**永久占住**，之后所有闭环点击
        #   都不再关指针加速（加速开着时闭环会震荡 → 点击落空）。
        self._locked = True
        if not _ACCEL_LOCK.acquire(blocking=False):
            self._locked = False
            # 另一个线程正在做闭环点击：它已经关过了，这里不重复动
            self.saved = None
            return self
        if set_pointer_accel([0, 0, 0]):
            self.changed = True
            self._say("闭环定位：指针加速 %s 已临时关闭（点击后立即还原）" % (self.saved,))
        else:
            self._say("⚠️ 闭环定位：想临时关掉指针加速(%s)但失败了；"
                      "加速开启时位移倍率非线性（实测 1.0~3.1），定位可能不准" % (self.saved,))
        return self

    def __exit__(self, *exc):
        if self.changed and self.saved is not None:
            if set_pointer_accel(self.saved):
                self._say("闭环定位：指针加速已还原为 %s" % (self.saved,))
            else:
                self._say("⚠️ 闭环定位：指针加速还原失败（原值 %s），请手动检查" % (self.saved,))
        # ★ 2026-10-02：按"是否真的拿到锁"释放（原来按 self.changed ——
        #   一次 set_pointer_accel 失败就会把锁永久占住，之后所有闭环点击
        #   都不再关指针加速 → 加速开着时闭环震荡、点击落空）。
        if getattr(self, "_locked", False):
            try:
                _ACCEL_LOCK.release()
            except Exception:
                pass
            self._locked = False
        return False

    def _say(self, msg):
        if self.log is None:
            return
        try:
            self.log(msg)
        except Exception:
            pass


def closed_loop_move(move_fn, target_x, target_y, log=None, scale=None, hwnd=None,
                     tolerance=CLICK_TOLERANCE_PX, max_iters=CLICK_MAX_ITERS,
                     deadline=CLICK_DEADLINE_S, manage_accel=True):
    """把光标移动到 (target_x, target_y)（**屏幕物理坐标**），靠读回残差迭代校正。

    参数：
        move_fn(dx, dy) -> bool  发一次**相对**位移（单位 = HID/逻辑像素）
        target_x/target_y        目标（屏幕物理坐标 = ClientToScreen 的结果）
        scale                    物理像素/HID 单位的比例；None = 自动读 DPI 缩放
        manage_accel             True = 需要时临时关掉指针加速（点完还原）
    返回 (ok, (x, y)|None, 最终误差|None, 说明文字)：
        ok=True  已收敛到容差内；ok=False 有限次尝试后仍未收敛（文字里写明原因）
    任何异常都被吞掉并返回 False —— **本函数保证不抛异常、不死循环**。
    """
    def _say(msg):
        if log is None:
            return
        try:
            log(msg)
        except Exception:
            pass

    try:
        tx, ty = int(target_x), int(target_y)
    except Exception:
        return False, None, None, "目标坐标非法"

    try:
        s = float(scale) if scale else float(dpi_scale(hwnd))
    except Exception:
        s = 1.0
    if not (0.2 <= s <= 8.0):        # 离谱值当 1.0，别把位移算爆
        s = 1.0
    try:
        iters = max(1, int(max_iters))
    except Exception:
        iters = CLICK_MAX_ITERS
    try:
        tol = float(tolerance)
    except Exception:
        tol = CLICK_TOLERANCE_PX
    t_end = time.perf_counter() + float(deadline)

    ctx = _AccelOff(log) if manage_accel else None
    if ctx is not None:
        ctx.__enter__()
    try:
        cur = get_cursor_pos()
        if cur is None:
            # 读不回位置就没法闭环 —— 退化成"按原来的方式发一次"，不假装成功
            try:
                move_fn(int(round(tx / s)), int(round(ty / s)))
            except Exception:
                pass
            return False, None, None, "读不回光标位置（无法闭环，已尽力发一次）"

        remaining = iters

        def _settle():
            """等光标停稳再读一次（连续两次一致或超时）。返回位置或 None。"""
            try:
                _maxs = float(CLICK_SETTLE_MAX_S)
            except Exception:
                _maxs = 0.08
            try:
                _minw = float(CLICK_SETTLE_S)
            except Exception:
                _minw = 0.006
            _t0 = time.perf_counter()
            _prev = None
            while True:
                _c = get_cursor_pos()
                if _c is not None and _prev is not None and _c == _prev \
                        and (time.perf_counter() - _t0) >= _minw:
                    return _c
                _prev = _c
                if time.perf_counter() - _t0 >= _maxs:
                    return _c
                time.sleep(0.004)

        # ---- 粗调：距离远时先整段发过去，把距离压到近处 ----
        #   ★ 2026-10-12（见 CLICK_COARSE_THRESHOLD_PX 注释）：只求快，不追求精度；
        #     粗调里就算 scale 猜偏（例如 1.0 vs 实际 1.25）也会快速逼近（残差每步乘 |1-1/s|）。
        try:
            _coarse_thr = int(CLICK_COARSE_THRESHOLD_PX)
        except Exception:
            _coarse_thr = 160
        try:
            _coarse_max = int(CLICK_COARSE_MAX_STEPS)
        except Exception:
            _coarse_max = 3
        for _ci in range(_coarse_max):
            dx, dy = tx - cur[0], ty - cur[1]
            err = (dx * dx + dy * dy) ** 0.5
            if err <= _coarse_thr or time.perf_counter() > t_end:
                break
            _say("闭环粗调[%d]：目标(%d,%d) 当前%s 残差(%.1f,%.1f) err=%.0fpx -> 整段发 HID(%d,%d)"
                 % (_ci + 1, tx, ty, cur, dx, dy, err,
                    int(round(dx / s)), int(round(dy / s))))
            try:
                if not move_fn(int(round(dx / s)), int(round(dy / s))):
                    return False, cur, err, "后端拒绝执行相对移动（粗调）"
            except Exception as e:
                return False, cur, err, "相对移动异常（粗调）：%r" % (e,)
            _nx = _settle()
            if _nx is None:
                return False, cur, err, "移动后读不回光标位置（粗调）"
            if _nx == cur:
                break          # 完全没动（多半被屏幕边缘夹住）：交给下面的细步/边界判定
            cur = _nx

        _noprog = 0          # ★ 连读"没动"计数：两次才算真被屏幕边缘挡住
        for i in range(iters):
            dx, dy = tx - cur[0], ty - cur[1]
            err = (dx * dx + dy * dy) ** 0.5
            if err <= tol:
                _say("闭环定位：%.4f 缩放假设下第 %d 次迭代已在容差内"
                     "（误差 %.1fpx <= %.1fpx）" % (s, i, err, tol))
                return True, cur, err, "已收敛"
            if time.perf_counter() > t_end:
                return False, cur, err, "超过总时长上限 %.2fs（未收敛）" % float(deadline)
            remaining -= 1
            # 物理残差 -> HID 单位（逻辑像素）
            def _unit(px):
                """把某一轴的物理残差换成 HID 单位；**只补足到最小有效值，绝不覆盖已有值**。

                ★ 这里踩过坑：原写法 `if mdy == 0 and dx != 0: mdx = MIN` 会在"y 残差为 0、
                  x 残差很大"时把已经算好的 mdx 直接覆盖成 2 —— 结果横向几乎不动，
                  表现为"闭环迭代 10 次每次只挪 2px"（已实测到这个现象）。
                """
                v = int(round(px / s))
                if v == 0 and px != 0:
                    v = CLICK_MIN_EFFECTIVE if px > 0 else -CLICK_MIN_EFFECTIVE
                return v

            mdx = _unit(dx)
            mdy = _unit(dy)
            # ★ 单步限幅：先只走一小段，等系统把它消费掉再走下一段（防队列积压 -> 读回位置滞后）
            try:
                _cap = int(CLICK_MAX_STEP_PX)
            except Exception:
                _cap = 40
            if _cap > 0:
                if mdx > _cap:
                    mdx = _cap
                elif mdx < -_cap:
                    mdx = -_cap
                if mdy > _cap:
                    mdy = _cap
                elif mdy < -_cap:
                    mdy = -_cap
            if mdx == 0 and mdy == 0:
                return True, cur, err, "已到目标（残差小于 1 个 HID 单位）"
            _say("闭环定位[%d]：目标(%d,%d) 当前%s 残差(%.1f,%.1f) err=%.1fpx "
                 "-> 发 HID(%d,%d)（scale=%.4f）"
                 % (i + 1, tx, ty, cur, dx, dy, err, mdx, mdy, s))
            try:
                if not move_fn(mdx, mdy):
                    return False, cur, err, "后端拒绝执行相对移动"
            except Exception as e:
                return False, cur, err, "相对移动异常：%r" % (e,)
            # ★ 等光标真正停稳再读（抽成 _settle()，粗调/细调共用同一套等待规则）
            nxt = _settle()
            if nxt is None:
                return False, cur, err, "移动后读不回光标位置"
            moved = ((nxt[0] - cur[0]) ** 2 + (nxt[1] - cur[1]) ** 2) ** 0.5
            cur = nxt
            if moved < CLICK_NO_PROGRESS_PX and err > tol:
                # 一步下来几乎没动：可能是撞到屏幕边缘/被系统夹住，
                # ★ 也可能只是"这一帧读数滞后"（刚被挪到角落时很常见）。
                #   所以**连读两次都没动**才判死，否则再给一次机会。
                _noprog += 1
                if _noprog >= 2:
                    return False, cur, err, ("光标被屏幕边缘挡住（发 %d,%d 只移动了 %.2fpx）"
                                             % (mdx, mdy, moved))
                time.sleep(0.02)
                continue
            _noprog = 0

        err = ((tx - cur[0]) ** 2 + (ty - cur[1]) ** 2) ** 0.5
        return False, cur, err, "迭代 %d 次仍未收敛" % iters
    except Exception as e:
        return False, None, None, "闭环定位异常：%r" % (e,)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)


def err_text(err):
    """把误差格式化成日志里好读的一小段。"""
    try:
        return "%.1fpx" % float(err)
    except Exception:
        return "未知"
