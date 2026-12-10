# -*- coding: utf-8 -*-
"""弹窗定位：原样搬自 maple_mouse_ai_v03/_analysis/popup_probe.py

   找画面里【最大的近白低饱和矩形】= 测谎小游戏的面板。
   搬过来而不是 import，是因为原脚本末尾有模块级代码，import 会直接跑视频分析。
"""
import cv2
import numpy as np


def popup_bbox(fr):
    """Largest near-white, low-saturation rectangle."""
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    s = hsv[..., 1]
    mask = ((v > 190) & (s < 70)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    best = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 20000:
            continue
        if best is None or a > best[0]:
            best = (a, x, y, w, h)
    return best


# ============================================================================
# ★ 2026-09-30 新增：「谎言探测器」弹窗确认（同时修误报和漏报）
#
# 为什么不能用 popup_bbox 当"弹窗出现"的判据（客户实测 + 32 帧真实录像样本）：
#   · 它只取"最大的近白块"。弹窗出现时画面里常常还有更大的一块白，
#     真正的弹窗就被漏掉；而底部血蓝条 HUD 的面积正好 20018（阈值 20000）也能过。
#   · 更根本的问题："近白大块"没有任何语义 —— 米色沙土地图（蚂蚁洞）、
#     白色 UI 面板、小游戏面板都会被判成"弹窗" -> 乱响铃。
#
# 所以改成**双信号确认**：
#   ① 标题文字模板「谎言探测器」（游戏 UI 固定文案；1280x720 下约 74x16）
#   ② 匹配位置正下方必须是"平面浅灰"（对话框体，不是花纹背景）
# 实测分离度（真实录像，客服那台机器上抽的 32 帧）：
#   真弹窗（7/8/9 秒）：模板分 1.000，体区灰度 207.8 / 饱和度 15.4
#   小游戏花纹的假匹配（10/11/13…秒）：0.862，体区灰度 131~146 / 饱和度 115~130
# ============================================================================


def near_white_blocks(fr, min_area=6000, v_thr=190, s_thr=70, close=5, min_w=120):
    """所有"近白低饱和"候选块 [(x, y, w, h, area)]。

    和 popup_bbox 的区别：**返回全部候选**而不是只取最大块 —— 弹窗不一定是画面里
    最大的白块（血蓝条、小游戏面板都可能更大）。闭运算故意取很小（5），避免把
    相距较远的白块粘成一大块（粘住了 bbox 就不贴着对话框，位置信息失真）。
    """
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] > v_thr) & (hsv[..., 1] < s_thr)).astype(np.uint8)
    if close > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((close, close), np.uint8), iterations=1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area and w >= min_w:
            out.append((int(x), int(y), int(w), int(h), int(a)))
    return out


def find_lie_dialog(fr, tpl, scales=(0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20),
                    score_thr=0.80, band_h=40, body_gray_min=185.0, body_sat_max=60.0):
    """确认「谎言探测器」弹窗是否在屏幕上。

    返回 (ok, best_score, panel_box, match_box, why)：
      ok          True = 确认弹窗在屏幕（调用方据此响铃）
      best_score  最高模板分（写日志/调参用）
      panel_box   包含该匹配的候选块 (x,y,w,h)，可当跟随 ROI
      match_box   模板命中的精确位置 (x,y,w,h)
    """
    if fr is None or tpl is None:
        return False, 0.0, None, None, "no-frame-or-tpl"
    fh, fw = fr.shape[:2]
    gray = None
    best = 0.0
    best_box = None
    best_panel = None
    why = "no-candidate"
    hit_score = -1.0            # 通过的候选里最高的那个分数
    hit_panel = hit_box = None
    hit_why = ""
    for (x, y, w, h, a) in near_white_blocks(fr):
        y2 = min(fh, y + band_h)
        x2 = min(fw, x + w)
        band = fr[y:y2, x:x2]
        if band.shape[0] < 8 or band.shape[1] < 8:
            continue
        for s in scales:
            tw = max(4, int(tpl.shape[1] * s))
            th = max(4, int(tpl.shape[0] * s))
            if th > band.shape[0] or tw > band.shape[1]:
                continue
            t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
            try:
                r = cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED)
            except Exception:
                continue
            _, mx, _, ml = cv2.minMaxLoc(r)
            if mx <= best:
                continue
            best = float(mx)
            best_box = (x + int(ml[0]), y + int(ml[1]), tw, th)
            best_panel = (x, y, w, h)
            if best < score_thr:
                why = "score-low(%.3f)" % best
                continue
            # ② 结构门：匹配位置正下方必须是"平面浅灰"（对话框体）
            yy1 = min(fh - 1, best_box[1] + th + 4)
            yy2 = min(fh, yy1 + 60)
            xx1 = max(0, best_box[0] - 4)
            xx2 = min(fw, best_box[0] + tw + 4)
            roi = fr[yy1:yy2, xx1:xx2]
            if roi.size == 0:
                why = "empty-body"
                continue
            if gray is None:
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g_mean = float(gray[yy1:yy2, xx1:xx2].mean())
            s_mean = float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[..., 1].mean())
            if g_mean >= body_gray_min and s_mean <= body_sat_max:
                # ★ 不在这里 return：继续把别的候选/尺度也看完，取**最高的通过分**，
                #   否则可能先碰到一个"勉强过线"的匹配就返回（实测出现过 0.807 顶掉 1.000）。
                if best > hit_score:
                    hit_score = best
                    hit_panel, hit_box = best_panel, best_box
                    hit_why = "dialog(score=%.3f gray=%.0f sat=%.0f)" % (best, g_mean, s_mean)
            else:
                why = "body-not-flat(score=%.3f gray=%.0f sat=%.0f)" % (best, g_mean, s_mean)
    if hit_score > 0:
        return True, hit_score, hit_panel, hit_box, hit_why
    return False, best, best_panel, best_box, why


# ============================================================================
# ★ 2026-10-02 新增：用**弹窗正文的长文字**确认弹窗（用户要求"识别测谎弹窗的字体，
#   确保一定不会误报"）。
#
# 为什么换判据：
#   · 旧判据是标题「谎言探测器」四个字（模板 74x16）+ 下方体区必须"平面浅灰"。
#     标题太短，实测在真实录像里假匹配能到 0.862（离阈值 0.80 只差 0.06），
#     只能再靠"体区浅灰"兜一道 —— 两道闸门、两套参数，都容易出问题。
#   · 正文那几行长文字（"移动鼠标，放置在逐渐透明且移动的图形上。" /
#     "根据鼠标光标位于图形上的时间决定通过/失败。"）信息量大得多，
#     模板裁出来 252x98。同一段 32 帧真实录像实测分离度：
#         真弹窗帧     0.958 ~ 1.0000
#         小游戏花纹   0.250 ~ 0.42
#     阈值取 0.85 有巨大余量 —— **一道判据就够**（机制越少越不容易出问题）。
#
# 只在**整帧**上搜（不再要求"先找到近白大块"），少一个前置条件。
# ============================================================================
def find_lie_text(fr, tpl, score_thr=0.85,
                  scales=(0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20), roi=None):
    """整帧搜索弹窗正文文字模板。返回 (ok, best_score, box, why)。

    ok=True 表示确认弹窗在屏幕上（调用方据此响铃）。
    box 是命中位置 (x, y, w, h)。

    ★★ 2026-10-11/12（用户要求：0.5 秒检测一次、别浪费性能）：
      两级 + 区域限定：
        ① **只搜画面中央一块**（默认 roi）：测谎弹窗在客户区里永远居中，
           用户实机截图（1080p / 1366x768 客户区 / 系统 125% 缩放）里弹窗约 552x492，
           和模板 554x490 基本 1:1 —— 抓的是客户区物理像素，系统缩放不影响。
        ② 区域半分辨率粗搜（尺度按离 1.00 近的优先，命中高置信就当场复验早退）
           + 全分辨率小片复验。**最终判定仍在全分辨率上做，阈值 0.85 一个不放宽。**
      本机实测（1372x803、8 尺度、纯 CPU）：整帧全分辨率 880 ms -> 区域化后约 100 ms；
      弹窗真在时因为早退只要十几毫秒。
    """
    if fr is None or tpl is None:
        return False, 0.0, None, "no-frame-or-tpl"
    fh, fw = fr.shape[:2]
    if fh < 8 or fw < 8:
        return False, 0.0, None, "frame-too-small"

    # ---------- 搜索区域：默认只搜画面中央那一块 ----------
    #   弹窗在客户区里永远居中；区域按比例取（换分辨率也不会跑偏），
    #   再给一个不小于 640x600 的下限，兜住窗口被拉得很小的情况。
    if roi is None:
        rw = min(fw, max(int(fw * 0.55), 640))
        rh = min(fh, max(int(fh * 0.85), 600))
        rx = max(0, (fw - rw) // 2)
        ry = max(0, (fh - rh) // 2)
    else:
        rx, ry, rw, rh = [int(v) for v in roi]
        rx = max(0, min(rx, fw - 8))
        ry = max(0, min(ry, fh - 8))
        rw = max(8, min(rw, fw - rx))
        rh = max(8, min(rh, fh - ry))
    sub = fr[ry:ry + rh, rx:rx + rw]

    def _fine_verify(cbox, cscale):
        """全分辨率复验：候选附近小片、cscale 上下 2% 三个尺度，取最高分。"""
        pad = 24
        x0 = max(rx, cbox[0] - pad)
        y0 = max(ry, cbox[1] - pad)
        x1 = min(rx + rw, cbox[0] + cbox[2] + pad)
        y1 = min(ry + rh, cbox[1] + cbox[3] + pad)
        region = fr[y0:y1, x0:x1]
        _bs, _bb = 0.0, None
        for ds in (0.98, 1.00, 1.02):
            s = cscale * ds
            tw = max(4, int(tpl.shape[1] * s))
            th = max(4, int(tpl.shape[0] * s))
            if th > region.shape[0] or tw > region.shape[1]:
                continue
            t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
            try:
                r = cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED)
            except Exception:
                continue
            _, mx, _, ml = cv2.minMaxLoc(r)
            if float(mx) > _bs:
                _bs = float(mx)
                _bb = (x0 + int(ml[0]), y0 + int(ml[1]), tw, th)
        return _bs, _bb

    # ---------- 第一级：区域半分辨率粗搜（尺度按离 1.00 近的优先） ----------
    sh, sw = max(1, rh // 2), max(1, rw // 2)
    small = cv2.resize(sub, (sw, sh), interpolation=cv2.INTER_AREA)
    best = 0.0
    best_box = None
    coarse_thr = 0.70          # 粗搜只判"值不值得复验"，比正式阈值低
    cands = []                 # [(粗分, 全分辨率框, 尺度)]
    for s in sorted(scales, key=lambda v: abs(float(v) - 1.0)):
        tw = max(4, int(tpl.shape[1] * s / 2.0))
        th = max(4, int(tpl.shape[0] * s / 2.0))
        if th > sh or tw > sw:
            continue
        t = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
        try:
            r = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
        except Exception:
            continue
        _, mx, _, ml = cv2.minMaxLoc(r)
        sc = float(mx)
        cbox = (rx + int(ml[0]) * 2, ry + int(ml[1]) * 2, tw * 2, th * 2)
        if sc > best:
            best = sc
            best_box = cbox
        if sc >= coarse_thr:
            cands.append((sc, cbox, float(s)))
        if sc >= float(score_thr):  # 粗分已到正式阈值：当场全分辨率复验，过了立刻返回（省掉其余尺度）
            fs, fb = _fine_verify(cbox, float(s))
            if fs >= float(score_thr):
                return True, fs, fb, "text(score=%.3f scale=%.2f)" % (fs, s)
    if not cands:
        return False, best, best_box, "text-low-coarse(score=%.3f thr=%.2f)" % (best, score_thr)

    # ---------- 第二级：按粗分从高到低，最多复验 3 个候选 ----------
    cands.sort(key=lambda c: -c[0])
    fine = 0.0
    fine_box = best_box
    for _cs, cbox, cscale in cands[:3]:
        fs, fb = _fine_verify(cbox, cscale)
        if fs > fine:
            fine = fs
            fine_box = fb
        if fine >= float(score_thr):
            return True, fine, fine_box, "text(score=%.3f)" % fine
    return False, max(fine, best), fine_box, "text-low(score=%.3f thr=%.2f)" % (fine, score_thr)
