# -*- coding: utf-8 -*-
"""human_trajectory.py —— 模拟真人的鼠标轨迹（移植自 pyinterception / pyclick）。

★ 来源（2026-10-16，用户要求：把 pyinterception 的模拟真人鼠标轨迹放进过测谎）：
  · 上游项目 kennyhml/pyinterception（现代 Python 版 Interception 封装）。
    它的 interception.move_to() 在带 curve_params 时，用 pyclick 的 HumanCurve
    生成一条"随机控制点 + 贝塞尔曲线 + 高斯扰动 + 缓出重采样"的轨迹，然后
    **逐点**发相对位移（MOUSE_MOVE_RELATIVE），并以 25% 概率在相邻点之间插入
    5 到 10 毫秒的随机微停顿。
  · 本模块把那套算法**忠实**搬过来：BezierCurve.curvePoints、
    HumanCurve.generateInternalKnots / distortPoints / tweenPoints、
    pytweening.easeOutQuad 全部照抄，参数默认值与 pyclick 一致。

★ 为什么不用 pip 装 pyclick / pytweening：
  · 那会给打包（Nuitka onefile）多带两个第三方包；而算法本身只有几十行。
  · pyclick 内部用 numpy 做两件事（normal 扰动、choice 取控制点），
    这里换成等价的 random.gauss / random.randrange，于是**零第三方依赖**
    —— 冻结版里少一个可能加载失败的包，就少一个过测谎中途崩掉的理由。

★ 多出来的一层（上游没有，是过测谎场景逼出来的）：
  · pyclick 固定重采样 100 个点。过测谎的跟随是**闭环**的（每 0.12 秒重读
    光标再逼近），单次位移往往只有几十像素；固定 100 点会让绝大多数点的
    相对位移取整成 0，光耗时间不产生位移。
  · 所以这里加"按距离自适应点数 + 总时长预算"：距离越短点越少，
    并且不管曲线多长，一次移动都不会超出给它的时间预算（避免指令积压）。

★ 本模块只负责**轨迹形状与节奏**，不关心底层是驱动还是虚拟 HID：
  调用方把自己的 move_rel(dx, dy) 传进来即可（和 click_precision.closed_loop_move
  是同一个套路）。
"""
from __future__ import annotations

import math
import random
import time

# ---- pyclick HumanCurve 的默认参数（照抄，别随手改：改了就不再是"那个"轨迹）----
OFFSET_BOUNDARY_X = 100.0       # offsetBoundaryX：控制点可在起终点外扩的范围
OFFSET_BOUNDARY_Y = 100.0       # offsetBoundaryY
KNOTS_COUNT = 2                 # knotsCount：内部随机控制点个数
DISTORTION_MEAN = 1.0           # distortionMean
DISTORTION_STDEV = 1.0          # distortionStdev
DISTORTION_FREQUENCY = 0.5      # distortionFrequency：有一半点会被扰动
TARGET_POINTS = 100             # targetPoints：pyinterception 用的重采样点数

# ---- pyinterception move_to 的节奏参数（照抄）----
PAUSE_CHANCE = 0.25             # 上游写的是 random.uniform(0,1) > 0.75 才停 = 25%
PAUSE_MIN_S = 0.005
PAUSE_MAX_S = 0.010

# ---- 本模块新增：自适应点数与时长预算 ----
PX_PER_POINT = 2.0              # 期望每 2 个像素一个轨迹点
MIN_POINTS = 8                  # 再短的位移也至少这么多个点（否则看不出曲线）
DEFAULT_MAX_POINTS = 60         # 默认点数上限（过测谎按 pace 传更小的值）
DEFAULT_TIME_BUDGET = 0.10      # 单次移动默认总时长上限（秒）；None = 不限

# ★ 本模块新增：控制点外扩范围随距离收缩。
#   上游 pyclick 写死 offsetBoundary = 100 像素、**不随距离缩放**。它适合
#   "从桌面一头甩到另一头"这种长距离移动；但过测谎的跟随每 0.12 秒就要重新
#   逼近一次，单次位移常常只有几十像素 —— 这时 100 像素的外扩会让轨迹绕到
#   目标外面去（实测 80 像素的位移能被绕出 100 像素以上的偏差），既不像真人
#   跟随移动目标，也会让跟随误差变大。
#   规则：外扩 = clamp(位移 x 0.35, 25, 100) 像素；长距离时自然回到上游的 100。
ADAPTIVE_BOUNDARY_RATIO = 0.35
ADAPTIVE_BOUNDARY_MIN = 25.0
ADAPTIVE_BOUNDARY_MAX = 100.0

# 位移小于这个距离就认为"已经在目标上"，不发任何 stroke（省时间也避免抖动）
MIN_MOVE_PX = 1.0


def ease_out_quad(t):
    """pytweening.easeOutQuad 的等价实现（上游 tweenPoints 的默认缓动）。

    速度剖面 = 先快后慢：真人把光标甩向目标、最后减速对准，就是这条曲线。
    """
    return -t * (t - 2.0)


def _bezier_curve_points(n, knots):
    """BezierCurve.curvePoints 的等价实现：返回贝塞尔曲线上均匀的 n 个点。

    n 太小时直接返回控制点，避免除零。
    """
    pts = list(knots)
    if n <= 1 or len(pts) < 2:
        return [(float(p[0]), float(p[1])) for p in pts]
    degree = len(pts) - 1
    # 预先算好伯恩斯坦系数（原来每个 t 都重算一遍阶乘，长轨迹下很浪费）
    coeffs = []
    for i in range(len(pts)):
        coeffs.append(math.comb(degree, i))
    out = []
    for k in range(n):
        t = k / float(n - 1)
        x = y = 0.0
        for i, p in enumerate(pts):
            b = coeffs[i] * (t ** i) * ((1.0 - t) ** (degree - i))
            x += p[0] * b
            y += p[1] * b
        out.append((x, y))
    return out


def human_curve(from_point, to_point, *, target_points=TARGET_POINTS,
                knots_count=KNOTS_COUNT,
                offset_boundary_x=OFFSET_BOUNDARY_X, offset_boundary_y=OFFSET_BOUNDARY_Y,
                distortion_mean=DISTORTION_MEAN, distortion_stdev=DISTORTION_STDEV,
                distortion_frequency=DISTORTION_FREQUENCY,
                rng=None):
    """生成一条"像人"的从 from_point 到 to_point 的轨迹（点列表）。

    参数与 pyclick.HumanCurve.generateCurve 一一对应，只是换成下划线命名。
    rng 可注入（测试要可复现）；默认用全局 random。

    退化情况（起终点重合、参数离谱）一律**退回直线**或返回空列表，绝不抛异常
    —— 它跑在过测谎的主循环里，抛异常等于整轮作废。
    """
    r = rng or random
    try:
        fx, fy = float(from_point[0]), float(from_point[1])
        tx, ty = float(to_point[0]), float(to_point[1])
    except Exception:
        return []

    try:
        n = int(target_points)
    except Exception:
        n = TARGET_POINTS
    if n < 2:
        n = 2

    dist = math.hypot(tx - fx, ty - fy)
    if dist < 1e-9:
        return [(tx, ty)]

    try:
        # ---- 1) 内部随机控制点（pyclick.generateInternalKnots）----
        #   注意上游是 x、y **各自独立**在扩边后的矩形里随机取，而不是沿路径取；
        #   这正是曲线会"绕一点"的原因，别改。
        left = min(fx, tx) - float(offset_boundary_x)
        right = max(fx, tx) + float(offset_boundary_x)
        down = min(fy, ty) - float(offset_boundary_y)
        up = max(fy, ty) + float(offset_boundary_y)
        lo_x, hi_x = int(math.floor(left)), int(math.ceil(right))
        lo_y, hi_y = int(math.floor(down)), int(math.ceil(up))
        kc = max(0, int(knots_count))
        internal = []
        for _ in range(kc):
            kx = r.randrange(lo_x, hi_x) if hi_x > lo_x else lo_x
            ky = r.randrange(lo_y, hi_y) if hi_y > lo_y else lo_y
            internal.append((kx, ky))

        # ---- 2) 贝塞尔采样（pyclick.generatePoints）----
        #   上游的采样密度 midPtsCnt = max(横向差, 纵向差, 2)
        mid_cnt = max(abs(fx - tx), abs(fy - ty), 2.0)
        knots = [(fx, fy)] + internal + [(tx, ty)]
        points = _bezier_curve_points(int(round(mid_cnt)) + 1, knots)

        # ---- 3) 高斯扰动（pyclick.distortPoints）----
        #   ★ 忠实保留上游一个"怪"的地方：扰动只加在 **y** 上，x 不动。
        #     看着像笔误，但既然要复刻 pyinterception 的手感就照抄。
        distorted = []
        for i in range(1, len(points) - 1):
            px, py = points[i]
            delta = r.gauss(distortion_mean, distortion_stdev) \
                if r.random() < distortion_frequency else 0.0
            distorted.append((px, py + delta))
        points = [points[0]] + distorted + [points[-1]]

        # ---- 4) 缓出重采样（pyclick.tweenPoints）----
        res = []
        last = len(points) - 1
        for i in range(n):
            idx = int(ease_out_quad(float(i) / (n - 1)) * last)
            if idx < 0:
                idx = 0
            elif idx > last:
                idx = last
            res.append(points[idx])
        # 端点必须精确落在起点与终点（取整/采样都不该把落点弄偏）
        res[0] = (fx, fy)
        res[-1] = (tx, ty)
        return res
    except Exception:
        # 任何意外都退回"直线"，宁可不那么像人，也不能不动
        steps = max(2, int(n))
        return [(fx + (tx - fx) * i / (steps - 1.0),
                 fy + (ty - fy) * i / (steps - 1.0)) for i in range(steps)]


def auto_points(dist, max_points=DEFAULT_MAX_POINTS):
    """按位移距离决定轨迹点数：约每 PX_PER_POINT 像素一个点，并夹在上下限内。"""
    try:
        d = float(dist)
    except Exception:
        d = 0.0
    try:
        cap = int(max_points)
    except Exception:
        cap = DEFAULT_MAX_POINTS
    if cap < MIN_POINTS:
        cap = MIN_POINTS
    n = int(round(d / max(0.1, PX_PER_POINT)))
    if n < MIN_POINTS:
        n = MIN_POINTS
    if n > cap:
        n = cap
    return n


def rel_steps(points):
    """把绝对轨迹点转成**相对增量**序列（复刻 pyinterception 的取整累积）。

    上游做法：curr 从第一个点起，逐点 round(点 - curr) 得到整数增量，
    再把 curr 推进"已取整的增量"（而不是直接等于该点）——这样就复刻了
    上游在长曲线上会有的那点累积偏差，由上层闭环去补。
    """
    steps = []
    if not points:
        return steps
    cx, cy = points[0]
    for p in points[1:]:
        dx = int(round(p[0] - cx))
        dy = int(round(p[1] - cy))
        cx += dx
        cy += dy
        steps.append((dx, dy))
    return steps


def adaptive_boundary(dist):
    """按位移距离算出控制点外扩范围（见 ADAPTIVE_BOUNDARY_* 的说明）。"""
    try:
        d = float(dist)
    except Exception:
        d = 0.0
    b = d * ADAPTIVE_BOUNDARY_RATIO
    if b < ADAPTIVE_BOUNDARY_MIN:
        b = ADAPTIVE_BOUNDARY_MIN
    if b > ADAPTIVE_BOUNDARY_MAX:
        b = ADAPTIVE_BOUNDARY_MAX
    return b


def probe_move_scale(move_fn, get_pos, probe_units=8, wait=0.08):
    """实测"物理像素 / 发送单位"的倍率，顺便确认这条通道真的能挪光标。

    参数：
        move_fn(dx, dy) -> bool  发一次相对位移
        get_pos() -> (x, y) | None   读当前光标（屏幕物理像素）
        probe_units              正向探测的发送量（默认 8，落在指针加速阈值之下）
    返回 (倍率, 说明)。任何失败都返回 (1.0, 原因)，**绝不抛异常**；
    而且无论成功失败都会反向发一次同样大小的位移把光标还回去。

    ★ 为什么值得单独做这一步：
      它同时回答两个问题 ——"这条通道到底能不能动光标"（用户最常问的
      "鼠标调动正不正常"）和"发 1 个单位和走 1 个物理像素差多少倍"。
      倍率随机器变（DPI 缩放、指针加速阈值都影响），查表不如实测。
    """
    try:
        n = int(probe_units)
    except Exception:
        n = 8
    if n < 2:
        n = 2
    try:
        p0 = get_pos()
    except Exception:
        p0 = None
    if p0 is None:
        return 1.0, "no-cursor"
    try:
        if not move_fn(n, 0):
            return 1.0, "backend-refused"
    except Exception as e:
        return 1.0, "move-error %r" % (e,)
    p1 = p2 = None
    try:
        time.sleep(float(wait) * 0.6)
        p1 = get_pos()
        time.sleep(float(wait) * 0.4)
        p2 = get_pos()
    except Exception:
        pass
    # 还原：发 -n。加速是时不变的，同大小反向位移应当对称，能回到原处附近。
    try:
        move_fn(-n, 0)
        time.sleep(0.03)
    except Exception:
        pass
    last = p2 if p2 is not None else p1
    if last is None:
        return 1.0, "no-cursor"
    moved = int(last[0]) - int(p0[0])
    if moved == 0:
        return 1.0, "no-motion"
    s = float(moved) / float(n)
    if not (0.2 <= s <= 8.0):
        return 1.0, "bad-ratio moved=%d sent=%d" % (moved, n)
    return s, "moved=%d sent=%d" % (moved, n)


def split_steps(steps, max_step):
    """把一个较大的相对位移拆成若干个不超过 max_step 的小步（方向不变）。

    ★ 为什么需要：实测本机的"增强指针精确度"阈值是 [6,10]，单步位移超过
      阈值就会被非线性放大 —— 实测发 120 得到 381（3.17 倍）。
      把每步压在阈值以下，加速几乎不介入（实测整体只有 1.03 倍残差），
      轨迹形状与落点才保得住。max_step=None 表示不拆。
    """
    if not max_step or max_step <= 0:
        return list(steps)
    out = []
    for dx, dy in steps:
        n = int(max(abs(dx), abs(dy)) // max_step) + 1
        if n <= 1:
            out.append((dx, dy))
            continue
        # 用累积法拆分，保证分解出来的子步之和**精确**等于原步（不留取整残差）
        px = py = 0
        for i in range(1, n + 1):
            cx = int(round(dx * i / float(n)))
            cy = int(round(dy * i / float(n)))
            sx, sy = cx - px, cy - py
            px, py = cx, cy
            if sx or sy:
                out.append((sx, sy))
    return out


def human_move_rel(move_fn, from_point, to_point, *,
                   max_points=DEFAULT_MAX_POINTS,
                   time_budget=DEFAULT_TIME_BUDGET,
                   target_points=None,
                   scale=1.0,
                   max_step=None,
                   adaptive=True,
                   pause_chance=PAUSE_CHANCE,
                   pause_min=PAUSE_MIN_S, pause_max=PAUSE_MAX_S,
                   rng=None, log=None):
    """沿着真人轨迹，把光标从 from_point 挪向 to_point（**逐点发相对位移**）。

    参数：
        move_fn(dx, dy) -> bool   发一次相对位移（驱动 / 虚拟 HID 都行）
        max_points                本次点数上限（距离短会自动更少）
        time_budget               本次总时长上限（秒）；超了就停在当前点，
                                  绝不"发完为止"——指令积压会让光标慢半拍
                                  甚至飘到目标之外。None = 不限。
        target_points             直接点数（给测试用）；None = 按距离自适应
        scale                     物理像素 / 后端单位的倍率（实测本机 1.25）。
                                  1.0 = 不换算。传入"实测标定值"最准。
        max_step                  单个 stroke 的位移上限（后端单位）；超过就拆成多步。
                                  None = 不拆。压到指针加速阈值以下才保得住轨迹形状。
        adaptive                  True = 控制点外扩随距离收缩（本模块新增，见
                                  ADAPTIVE_BOUNDARY_*）；False = 上游原味的写死 100 像素
        pause_chance/pause_min/max  微停顿节奏（默认就是 pyinterception 的 25% / 5~10ms）
    返回 dict：
        ok        是否至少发出了一段位移（False = 没动，或后端拒绝）
        sent      实际发出的 stroke 数（>0 的增量才发）
        points    轨迹点数
        moved     本函数造成的**名义**位移 (dx, dy)（累加的请求量，后端单位）
        elapsed   实际耗时（秒）
        skipped   因时间预算被截断的剩余点数
    本函数保证不抛异常；任何异常都当作"没动"返回。
    """
    out = {"ok": False, "sent": 0, "points": 0, "moved": (0, 0),
           "elapsed": 0.0, "skipped": 0}
    r = rng or random
    t0 = time.perf_counter()
    try:
        try:
            fx, fy = float(from_point[0]), float(from_point[1])
            tx, ty = float(to_point[0]), float(to_point[1])
        except Exception:
            return out
        dist = math.hypot(tx - fx, ty - fy)
        if dist < MIN_MOVE_PX:
            out["ok"] = True          # 已经在目标上：算成功，只是不发
            return out
        n = int(target_points) if target_points else auto_points(dist, max_points)
        if adaptive:
            _b = adaptive_boundary(dist)
            pts = human_curve((fx, fy), (tx, ty), target_points=n,
                              offset_boundary_x=_b, offset_boundary_y=_b, rng=r)
        else:
            pts = human_curve((fx, fy), (tx, ty), target_points=n, rng=r)
        if len(pts) < 2:
            return out
        out["points"] = len(pts)
        # ★ scale：轨迹在**物理像素**空间生成，发送前换成后端单位
        #   （实测本机：物理位移 = 发送单位 x 1.25，1.25 正好是 DPI 缩放）。
        #   只缩放"相对起点的偏移"，起点保持不变 —— 等价于把整条曲线按比例缩短，
        #   形状不变、终点仍然落在目标上。
        try:
            _s = float(scale)
        except Exception:
            _s = 1.0
        if _s and _s > 0 and abs(_s - 1.0) > 1e-9:
            x0, y0 = pts[0]
            pts = [(x0 + (p[0] - x0) / _s, y0 + (p[1] - y0) / _s) for p in pts]
        steps = split_steps(rel_steps(pts), max_step)
        total_dx = total_dy = 0
        for dx, dy in steps:
            if time_budget is not None and (time.perf_counter() - t0) > float(time_budget):
                out["skipped"] = len(steps) - out["sent"]
                break
            if dx or dy:
                if not move_fn(dx, dy):
                    # 后端拒绝：已经发出去的那部分不回收，如实返回
                    out["moved"] = (total_dx, total_dy)
                    out["elapsed"] = time.perf_counter() - t0
                    return out
                total_dx += dx
                total_dy += dy
                out["sent"] += 1
            # ---- 微停顿：复刻 pyinterception 的 25% / 5~10ms ----
            if pause_chance and r.random() < float(pause_chance):
                d = r.uniform(float(pause_min), float(pause_max))
                if time_budget is not None and \
                        (time.perf_counter() - t0) + d > float(time_budget):
                    continue          # 预算不够就不睡了，直接继续发（不截断）
                time.sleep(d)
        out["moved"] = (total_dx, total_dy)
        out["elapsed"] = time.perf_counter() - t0
        out["ok"] = out["sent"] > 0
        return out
    except Exception:
        out["elapsed"] = time.perf_counter() - t0
        return out
