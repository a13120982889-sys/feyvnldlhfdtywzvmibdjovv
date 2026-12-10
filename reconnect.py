# -*- coding: utf-8 -*-
"""
掉线重连 + 重登路径回放（独立模块，供 ceshi_latest.py 以最小侵入方式调用）

设计要点（照搬 E:\\BL\\bl.py 的步骤机与阈值）：
  1. 模板匹配：cv2.matchTemplate + TM_CCOEFF_NORMED，阈值默认 0.7；
     ★ 与 BL 的唯一区别：BL 只做一次 1:1 匹配，我们**多试几个尺度取最优**
       （候选至少含 1.0 = BL 原做法，以及 帧宽/1920 = 双机归一化场景），
       因为本机客户区不一定是 1920 宽，而游戏是把 1920 的 UI 原样渲染进客户区的。
       详见 find_in_image() 与文件头 RECONNECT_TEMPLATE_NATIVE_W 那段注释。
  2. 步骤顺序：确定 → 连接 → 服务器 → 频道 → 到选择的世界去 → 开始游戏；
     每步找不到就**回退重试上一步**，单步重试上限 12 次，总时长上限 90 秒；
  3. 取帧与输入**全部由主程序注入**：
       grab()      —— 主程序自己的取帧（本机 mss / 双机帧源），本模块绝不自己截图，
                      也绝不新建推流连接（被控端画面端口一次只服务一个订阅者！）
       click()     —— 必须走主程序的输入后端（SendInput / 驱动 / 双机网络），
                      本模块绝不 import pydirectinput / SendInput 之类的东西，
                      否则双机模式下会把点击打到脚本机自己的桌面上。
  4. 模板图放在本文件同级的 reconnect_imgs\\ 下，随程序发行，不依赖绝对路径。
  5. 坐标：本模块对外一律是"游戏窗口**客户区**像素"，与主程序输入后端同一套
     （后端自己做 客户区→屏幕 换算），换算细节见 find_in_image / scale_frame_coord_to_native。

对外 API：
  load_template(name)                     -> ndarray | None
  find_in_image(img, tpl, thr=0.7)        -> (cx, cy, score) | None
  find_on_frame(frame, name, thr=0.7)     -> (cx, cy, score) | None
  candidate_match_scales(frame)           -> [scale, ...]（本帧要试的候选尺度）
  match_scale_for_frame(frame)            -> 帧宽/1920（候选之一，护栏外返回 None）
  detect_disconnect(frame)                -> bool
  class Reconnector                       -> run() 执行完整重连流程
  load_path() / save_path(steps)          -> 重登路径读写（_data\\relogin_path.json）
  play_path(click, key_down, key_up, ...) -> 回放一次录制的重登路径
  POPUP_IMG / STEP_ORDER / DEFAULT_PATH    -> 常量
"""

import json
import os
import random
import sys
import threading
import time

try:
    import cv2
except Exception:  # pragma: no cover - 环境缺 opencv 时也不能让主程序 import 失败
    cv2 = None

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(_HERE, "reconnect_imgs")


def _app_dir_candidates():
    """返回"用户实际双击的 exe"所在目录的候选列表。

    ★ 为什么需要（2026-09-29 打包版实测）：Nuitka onefile 下本模块的 __file__ 在
      **临时解包目录**（%TEMP%\\onefile_xxx），而那个目录**程序一关就被清掉**。
      录制的重登路径如果写在那边，用户"录完 → 关程序 → 下次掉线"就什么都没有了。
      这里把"真 exe 位置"的几条线索都试一遍（sys.executable / Nuitka original_argv0 / argv[0]）。
    """
    out = []
    cands = []
    try:
        cands.append(getattr(sys, "executable", "") or "")
    except Exception:
        pass
    try:
        cands.append(getattr(getattr(sys, "__compiled__", None), "original_argv0", "") or "")
    except Exception:
        pass
    try:
        cands.append((sys.argv[0] if sys.argv else "") or "")
    except Exception:
        pass
    for a in cands:
        try:
            d = os.path.dirname(os.path.abspath(a))
        except Exception:
            d = ""
        if d and d not in out:
            out.append(d)
    return out


def _is_temp_path(p):
    r"""p 是否落在"程序一关就没"的解包目录里。

    ★ 2026-10-17：打包版的解压目录已经**不再是 %TEMP%\onefile_***，而是程序独占的
      %LOCALAPPDATA%\Halcyon\rt\<PID>（构建脚本 --onefile-tempdir-spec）。
      这里必须一并认出来 —— 否则 _data_dir_order() 会以为"模块目录是持久的"，
      把录制的重登路径写进那个退出即删的目录，用户"录完就丢"。
    """
    try:
        ap = os.path.abspath(p).lower()
    except Exception:
        return False
    roots = []
    for k in ("TEMP", "TMP"):
        t = (os.environ.get(k) or "").rstrip("\\/")
        if t:
            roots.append(t)
    # 本程序自己的解压目录（优先用环境变量，取不到就按同样的规则算）
    rt = (os.environ.get("MAPLE_RT_DIR") or "").strip()
    if not rt:
        _base = (os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or "")
        if _base:
            rt = os.path.join(_base, "Halcyon", "rt")
    if rt:
        roots.append(rt)
    for t in roots:
        try:
            if ap.startswith(os.path.abspath(t).lower()):
                return True
        except Exception:
            continue
    return False


def _data_dir_order():
    """_data 候选目录，**按优先级**排好（这一步是"录了会不会丢"的关键）：

      · 源码/开发运行（本模块不在临时目录里）→ **本模块旁边的 _data 优先**
        （打包机的 Python 目录不该被写进 _data，所以 exe 锚点在这条路里排后面）；
      · 打包 onefile（本模块在 %TEMP%\\onefile_xxx 里）→ **exe 旁边的 _data 优先**
        （用户可见、能持久；临时目录里那份会被清掉，只能当兜底）。
    """
    module_data = os.path.join(_HERE, "_data")
    exe_data = [os.path.join(d, "_data") for d in _app_dir_candidates()]
    order = []
    if not _is_temp_path(_HERE):
        order.append(module_data)
    order.extend(exe_data)
    if module_data not in order:
        order.append(module_data)
    seen, uniq = set(), []
    for p in order:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _resolve_data_dir():
    order = _data_dir_order()
    for p in order:                      # 已经存在就沿用（读得到旧文件）
        try:
            if os.path.isdir(p):
                return p
        except Exception:
            continue
    for p in order:                      # 否则挑第一个能建的
        try:
            os.makedirs(p, exist_ok=True)
            probe = os.path.join(p, ".writable_test")
            with open(probe, "w") as f:
                f.write("1")
            os.remove(probe)
            return p
        except Exception:
            continue
    return os.path.join(_HERE, "_data")


DATA_DIR = _resolve_data_dir()
PATH_FILE = os.path.join(DATA_DIR, "relogin_path.json")
# ★ 注意：读路径只认 PATH_FILE（调用时取模块全局，方便自检/调用方注入替换）。
#   之前试过"按多个候选依次找"，但那会绕过自检对 PATH_FILE 的注入替换（3 条自检因此失败），
#   而且真正要修的是"写到哪"（PATH_FILE 现在已解析到 exe 旁的持久目录），读取位置不必再兜。

# 掉线弹窗（整屏 UI）模板
POPUP_IMG = "1.png"
# ★★★ 2026-10-13（用户实测：客户端的掉线弹窗有两种样式）：
#   "与服务器连接发生错误。请稍后再试。" 这种弹窗 1.png 只匹配到 0.61、2.png(确定按钮) 0.76，
#   第 1 步「确定」永远找不到 -> 重试 12 次后放弃。
#   所以加一组**备用模板**：8.png = 整个弹窗，9.png = 它的「确定」按钮。
#   文件不存在时自动跳过（load_template 返回 None），不影响老流程。
POPUP_IMG_ALT = "8.png"
POPUP_IMGS = ("1.png", "8.png")
OK_BTN_IMGS = ("2.png", "9.png")

# ============================================================================
# 页面核对（2026-10-04，用户要求"点了之后确认是不是真点到了"）
#   关键词：用**大幅面页面模板**判断"还在不在这一页" —— 它对鼠标 hover 几乎不敏感
#   （录屏实测：整个掉线弹窗 1.png 0.97->0.93，只掉 0.04；而按钮 2.png 0.90->0.38）。
#   判断"这一页还在" = 该页任一核对模板仍 >= HOVER_VERIFY_THR。
# ============================================================================
HOVER_VERIFY_THR = 0.60      # 核对阈值（比点击阈值松，因为只需要"还在不在"）
REMEMBER_HIT_TTL = 45.0      # 记住的按钮坐标有效期（秒）
PAGE_VERIFY = {
    "确定": ("1.png", "8.png"),              # 整个掉线弹窗（两种样式）
    "连接": ("3.png",),                       # 连接页
    "服务器": ("server_1.png", "server_2.png", "server_3.png",
               "server_4.png", "server_5.png"),
    "频道": ("5.png", "channel_bar.png"),      # 频道面板
    "到选择的世界去": ("5.png", "channel_bar.png"),   # ★ 与频道同页（录屏实证）
    "开始游戏": ("7.png",),
}
INGAME_IMG = "ingame_buttons.png"



# 区服按钮模板（「选择频道」页面 y≈175 那一排，114x45）
#   已实测：server_4.png 与 BL 的 4.png 是同一张图（分数 1.000）；
#   server_1~5 两两之间的分数 0.26~0.74 —— 跨区服最高 0.74，已经**贴着 0.7 阈值**，
#   所以每一步的匹配分数都会打日志，方便用户按自己的客户端决定要不要调阈值。
# 区服序号 -> 名字（界面下拉框的选项，顺序必须与 server_N.png 一一对应）。
# 主程序 config.json 里的键是 server_index（1~5 的整数，默认 5）。
SERVER_INDEX_LABELS = (
    "1.蓝蜗牛",
    "2.蘑菇仔",
    "3.绿水灵",
    "4.漂漂猪",
    "5.小白兔",
)
SERVER_IMAGES = {
    1: "server_1.png",     # 1.蓝蜗牛
    2: "server_2.png",     # 2.蘑菇仔
    3: "server_3.png",     # 3.绿水灵
    4: "server_4.png",     # 4.漂漂猪（= BL 的 4.png；用户不是这个区，仅保留备用）
    5: "server_5.png",     # 5.小白兔 ← 默认
}
DEFAULT_SERVER_INDEX = 5
DEFAULT_SERVER_IMG = SERVER_IMAGES[DEFAULT_SERVER_INDEX]      # server_5.png

# ---------------------------------------------------------------------------
# ★★ 「选择频道」面板：坐标法（几何定位 + 算坐标点击），**不用模板认频道号** ★★
#
# 为什么不用模板认频道（真机实测，客户区 1366x768、DPI 感知）：
#   · 每格只有 84x33px，「频道」二字 + 背景 + 负载条**完全相同**，只有 1~2 个数字
#     （约 7x10px）不同 —— TM_CCOEFF_NORMED 被"共同部分"主导，分数被人为抬高：
#       全格两两相似度最高 0.9930 / 文字区最高 0.9708 / 只裁数字最好也只到 0.9387；
#       拿真实的「频道19」文字当模板去搜，>=0.85 的命中点有 **12 处**。
#     也就是说：模板法在这个页面上**必然误点隔壁频道**，不可用。
#   · 但网格本身极规整：负载条子模板一次命中 **20/20 格**，所以"定位"能做得非常准。
# 结论：位置靠**几何**（负载条形状模板 → 多峰 → 聚类成行列 → 算格中心），
#       频道号靠**算术**（row=(ch-1)//4, col=(ch-1)%4），全程不依赖识别数字。
#
# 实测网格（客户区 1366x768、屏幕 1920x1080、客户区屏幕原点 (515,52)）：
#   负载条中心  列 x = [566, 659, 752, 845]（间距 93）
#               行 y = [395, 426, 457, 488, 519]（间距 31）
#   共 20 格 = 4 列 × 5 行；整格 84x33；
#   **格中心 y = 负载条匹配 y − 8**（"频道 NN"文字带在上，负载条在下）
#   校验：频道19 -> (4-1)//4... 见下 -> 第4行第2列 -> 负载条 (752,519) -> 格中心 (752,511)，
#         与 BL 的 5.png 整格匹配结果 (747,511) 一致（差 5px，正常）。
#   垂直容差很紧：行距 31 < 格高 33 -> **上下误差 >15px 就会点到隔壁频道**；水平容差 ±46px。
#   （这也是为什么必须"完整检测到整个网格才点"，宁可跳过也不能瞎点。）
CHANNEL_IMG = "5.png"            # 只作为"这一页是不是频道页"的可选粗判据，**不用于定位**
CHANNEL_BAR_IMG = "channel_bar.png"   # 负载条子模板（同一套模板图，一起发行）
# 负载条模板的"原生客户区宽度"：模板是在 1366 宽客户区上 1:1 裁的（实测命中 1.0000），
# 所以"帧宽 / 这个值"就是画面来源被整体缩放时的模板缩放比（见 find_channel_grid 多尺度）。
RECONNECT_CHANNEL_NATIVE_W = 1366
CHANNEL_BAR_TPL_UP = 11               # 裁这张模板时，从负载条中心往上取的行数
CHANNEL_BAR_TPL_DN = 4                # ...往下取的行数（共 UP+DN+1 = 16 行）
CHANNEL_GRID_COLS = 4            # 面板应有列数
CHANNEL_GRID_ROWS = 5            # 面板应有行数
CHANNEL_GRID_CELLS = CHANNEL_GRID_COLS * CHANNEL_GRID_ROWS     # 20
CHANNEL_GRID_CELL_W = 84         # 整格宽（文字带 + 负载条）
CHANNEL_GRID_CELL_H = 33         # 整格高
CHANNEL_BAR_OFFSET_Y = -8        # 格中心 y = 负载条匹配 y + 这个偏移
CHANNEL_GRID_MIN_SCORE = 0.99    # 负载条子模板的匹配阈值（实测 20/20 在 0.99 也能全中）
CHANNEL_GRID_FALLBACK_SCORE = 0.95   # 多峰不足时的降级阈值（实测 0.95 同样 20/20）
CHANNEL_GRID_NMS_X = CHANNEL_GRID_CELL_W // 2    # 非极大值抑制：横向 42px
CHANNEL_GRID_NMS_Y = 8                            # 非极大值抑制：纵向 8px（< 行距 31）
CHANNEL_GRID_ROW_TOL = 6         # 归行时 y 的容许偏差
# 第 3 级降级用的"频道19 默认坐标"（实测）与居中补偿基准。
#   实测：客户区 1366x768 时，频道19 = 第4行第2列 -> 负载条中心 (752,519)
#         -> 格中心 (752,511)（= 负载条中心上移 8px，见 CHANNEL_BAR_OFFSET_Y）。
#   居中补偿依据：本客户端把 UI 原样 1:1 **并整体居中**渲染进客户区。
#     已实测复核：本帧(1366x768) 频道网格水平中心 x≈705.5 vs 帧中心 683（网格≈居中），
#     网格垂直中心 y≈457。客户区尺寸变化时整体平移即可：
#         x = 752 + (帧宽-1366)/2 ;  y = 511 + (帧高-768)/2
CHANNEL_19_DEFAULT_XY = (752, 511)
CHANNEL_19_REF_W = 1366
CHANNEL_19_REF_H = 768

CHANNEL_GRID_SPACING_TOL = 0.30  # 列/行间距的容许相对偏差（规整性校验）
DEFAULT_CHANNEL = 19             # 默认目标频道（= BL 的 5.png 打的那一格，保持老行为）

# 自动识别入口（auto_entry）用的"流程先后"顺序。
# ★ 必须按**真实游戏流程**排，而且和步骤表／步骤下标无关：
#     连接 → 服务器 → 频道 → 到选择的世界去 → 开始游戏
#   为什么"服务器"必须排在"频道"前面：真机实测（_rc_diag\frames\step2_channel.png /
#   step3_world.png）证明 **点进频道页之后，顶部那排大区按钮 server_1..5.png 仍然在画面上
#   （各 1.0000）**，所以"看得见区服按钮"这件事在服务器页之后的每一页都成立 ——
#   它只能代表"服务器页**或更后面**"，因此判定时必须把它当成**最早**的那一步。
#   反过来说：频道页的探针（负载条网格）只在频道页/更后面出现，所以"最早命中"
#   的规则下必须先问服务器、再问频道，才能落到正确的入口。
AUTO_ENTRY_FLOW_ORDER = (
    "连接",                # 连接按钮（登录页）
    "服务器",              # 选择大区（★ 这一步之后每页都还能看到这些按钮）
    "频道",                # 选择频道面板（负载条网格）
    "到选择的世界去",       # 世界选择页
    "开始游戏",            # 角色选择页
    "确定",                # 掉线弹窗（不跳过任何步骤）
)

# 实测网格的"默认布局"（只在**检测不到网格**、又必须尽力点一次时用来推算落点区域）。
# 换窗口尺寸时怎么自适应：负载条/整格是固定像素尺寸的 UI（实测客户区 1366 与 1092 上
# 负载条尺寸完全相同、1:1 命中 1.0000），所以偏移量固定；只有"面板原点"会随客户区变。
# 因此自适应方式 = **拿面板上的锚点反推原点**（优先用 6.png「到选择的世界去」按钮，
# 它就在频道面板正上方），拿不到锚点才退回下面这组实测的绝对坐标。
CHANNEL_DEFAULT_GRID_ORIGIN = (566, 395)   # 第 1 格（频道1）的负载条中心
CHANNEL_DEFAULT_COL_STEP = 93              # 列间距
CHANNEL_DEFAULT_ROW_STEP = 31              # 行间距
CHANNEL_ANCHOR_IMG = "6.png"               # 推算面板原点的锚点模板
# 锚点(6.png 中心) -> 第 1 格负载条中心 的实测偏移（真机 1366x768 量出来的）
#   锚点实测中心 (847, 340)；第 1 格负载条中心 (566, 395)  ->  (-281, +55)
CHANNEL_ANCHOR_DELTA = (-281, 55)

# 步骤顺序：与 BL 的 do_reconnect 一致。
# ★ 「服务器」这一步**不再用 BL 的 4.png**（那是 4.漂漂猪，用户是 5.小白兔，点错就进错区），
#   改由 Reconnector(server_img=...) 指定，默认 server_5.png。
# ★ 「频道」这一步的模板位是 None —— 它**不再靠模板匹配**，改成坐标法
#   （见上面 CHANNEL_* 那段注释）；None 表示"这一步没有模板，由专门的处理器负责"。
BASE_STEP_ORDER = (
    (OK_BTN_IMGS, "确定"),      # ★ 2026-10-13：两种弹窗的确定按钮
    ("3.png", "连接"),       # ★ 连接按钮（登录页）—— 必须排在"服务器"**前面**
    (None, "服务器"),        # None = 运行时替换成 server_img
    (None, "频道"),          # None = 坐标法（find_channel_grid + 算格中心）
    ("6.png", "到选择的世界去"),
    ("7.png", "开始游戏"),
)
# ★ 2026-10-02 真机实测修正步骤顺序（用户真实窗口跑出来的）：
#   以前这里把「服务器」排在「连接」前面 —— 错的。
#   实测：登录页上 服务器模板只有 0.44（不命中）-> 入口识别为「连接」；
#   点完「连接」之后游戏才进到**服务器选择页**（server_1/4/5 全部 0.99~1.00 命中）。
#   也就是说真实流程 = 连接 -> 服务器 -> 频道 -> 世界 -> 开始游戏
#   （与 _rc_diag\frames 的 step0_connect / step1_server / step2_channel 命名一致，
#     也与 STEP_ORDER 一致）。
#   旧顺序会让"从连接进入"的机器跳过服务器那一步 -> 后面全找不到 -> 重试 12 次中止。
# 历史顺序（BL 原样），保留给"按 BL 顺序跑"的调用方/回归测试。
# 「频道」同样走坐标法（模板位 None）。
STEP_ORDER = (
    (OK_BTN_IMGS, "确定"),       # ★ 2026-10-13：两种弹窗的确定按钮
    ("3.png", "连接"),
    (DEFAULT_SERVER_IMG, "服务器"),
    (None, "频道"),
    ("6.png", "到选择的世界去"),
    ("7.png", "开始游戏"),
)

# 模板原始分辨率：所有模板（1/2/3/5/6/7.png 与 server_1..5.png）都是在
# **1920x1080 客户区**上截的，所以这个宽度就是"原生参考宽度"。
#
# ★★ 匹配是"多尺度取最优"，不是"按帧宽定一个尺度" ★★（2026-xx 修复）
#   起因（真机实测，数据在 E:\deepseek\_rc_diag\ 与 E:\deepseek\_asm\）：
#     这台机器客户区就是 **1366x768**（不是 1920），游戏把 1920x1080 的 UI **原样 1:1**
#     渲染进 1366x768 客户区里（不缩放）。此时
#       · 尺度 1.0（BL 原做法）：3.png 匹配分 = 1.0000，中心 = 客户区 (871,404)  ✔
#       · 尺度 0.7115（帧宽/1920）：3.png 匹配分 = 0.4624 < 0.7 阈值           ✘ 必失败
#     而旧代码**只用** scale = 帧宽/1920，于是本机 1366 客户区上 5 个步骤里只有
#     「连接」靠盲点能过，其余 4 步全卡死 -> 重连根本跑不通。
#   现在的做法：候选尺度至少包含 {1.0（BL 原做法）, 帧宽/1920（双机归一化场景）}，
#     每个尺度各做一次 matchTemplate，**取分数最高的那个**；分数 >= 阈值才算命中。
#     两种场景因此都能命中，且各自的最优尺度分数最高、自然胜出：
#       · 本机（客户区 1:1 渲染）  -> 1.0 胜出（1366 宽客户区、1920 宽客户区都一样）
#       · 双机/采集卡（归一化到 1366）-> 0.7115 胜出（行为与修复前一致，未回归）
#   命中坐标一律按**胜出的那个尺度**换算回"原生客户区坐标"返回（命中点 / scale），
#   scale=1.0 时就是原样。调用方直接拿去点击即可。
#   （点击坐标系已确认：net_backend 发的是 CLICKC <x> <y> = 游戏窗口客户区坐标，
#     被控端收到后自己做 客户区→屏幕 的换算，所以本机和双机都是"原生客户区像素"）
RECONNECT_TEMPLATE_NATIVE_W = 1920
NATIVE_FRAME_W = RECONNECT_TEMPLATE_NATIVE_W      # 兼容旧名
NATIVE_FRAME_H = 1080

# scale 离谱时的护栏：超出这个范围说明画面来源尺寸异常，跳过匹配并警告一次
# 额外匹配尺度开关（默认关；只服务"画面被拉伸渲染"的假设场景，代价值得单独开关）
USE_EXTRA_MATCH_SCALES = False

MIN_MATCH_SCALE = 0.4
MAX_MATCH_SCALE = 2.5
# 两个候选尺度"算不算同一个尺度"的判据（相对差）：小于它就只留 1.0，
# 免得帧宽刚好 1920 时把同一个尺度做两遍 matchTemplate（白费时间）。
SCALE_DEDUP_REL = 0.02

# 阈值（BL 原值 0.7）
MATCH_THRESHOLD = 0.7
# ★「服务器」这一步单独提高阈值：5 个区服按钮**同屏同时可见**，而
#   server_4.png 与 server_5.png 互相能到 0.7398 —— 用 0.7 有跨区服误点的可能。
#   其它步骤不能一起提到 0.85（6.png 实测只有 0.832），所以只给这一步加。
SERVER_MATCH_THRESHOLD = max(MATCH_THRESHOLD, 0.85)
# 匹配分低于这个值就打"置信度偏低"告警（按最高分点击，但让用户看得见）
LOW_SCORE_WARN = 0.85

# 每步"盲点"坐标（模板匹配不到时按固定坐标点一下）—— ★ 只是**保险**，不是主路径 ★
#
# ★ 旧注释里"「连接」那一页是防截屏的，模板匹配不可能成功，必须靠盲点"是**错的**，
#   已被真机实测证伪（2026-xx，数据在 E:\deepseek\_rc_diag\rc_live_ab.json）：
#     客户区 1366x768 + DPI 感知 + 游戏窗口前台，用 BL 的 3.png 1:1 匹配
#       -> 分数 1.0000，中心 = 客户区 (871,404)（按钮矩形 104x66，(871,404) 是几何中心）
#   也就是说「连接」页**完全没有防截屏**，1:1 模板匹配 100% 命中。
#   当初之所以以为"匹配不到"，真因是本模块把模板按 帧宽/1920 缩放弄坏了（见文件头注释）。
#   所以：模板匹配是主路径，盲点只在模板真的匹配不到（画面异常/客户端改版）时兜一下。
#
# ★★ 盲点坐标是**绝对客户区坐标**，只在"当时那套窗口尺寸/分辨率"下成立 ★★
#   下面 (864, 418) 的来源：用户 1920x1080 屏 + 游戏客户区 1366x768（客户区屏幕原点
#   (515,52)）时，鼠标停在「连接」按钮上的位置。与实测中心 (871,404) 差 (7,-14)px，
#   按钮 104x66 -> 落在按钮内，可用；但**换分辨率/换窗口尺寸/换客户端版本就会偏**。
#   校准方法（任选其一）：
#     a) 功能页勾上「掉线重连」→ 点「测试重连一次」，看日志里这一步打出的
#        "原生客户区位置=(x,y)"（现在模板能命中了，日志会直接给出准确坐标），把它填进
#        config.json 的 reconnect_blind_clicks；
#     b) 用「重登路径」录制一次真实重登，把「连接」那一下的坐标填进
#        config.json 的 reconnect_blind_clicks；格式：
#          "reconnect_blind_clicks": {"连接": [x, y]}
#   坐标系 = 与模板匹配同一套（原生客户区像素），主程序 input_driver 后端
#   自己做 客户区→屏幕 换算，这里不要预先换算。
BLIND_CLICKS = {
    # ★ 2026-10-01 用用户真实登录截图（1368x801 客户区）实测校正：
    #   3.png（连接按钮）在**1:1 尺度下分数 1.0000**，命中中心 = 客户区 (872, 436)。
    #   也就是说：正常情况下**模板匹配就能命中，根本用不到盲点**（这一步以前的 (864,418)
    #   其实偏了 (8,18)px）。这里把实测值填进来，只在"模板连续 3 次都匹配不到"
    #   （客户端改版/画面异常）时兜底用一次。
    #   注：这个游戏的登录 UI 是**固定像素尺寸 1:1 渲染**的（不随窗口缩放），
    #   所以客户区坐标不会因为分辨率变化而改变 —— 只要窗口不小于这个位置就有效。
    "连接": (872, 436),
    # ★★★ 2026-10-13（用户方案 + 客户真机日志）：**「确定」的固定坐标**。
    #   来源：客户真机日志里 1.png（掉线弹窗）=0.95 命中，那一帧"确定"按钮的
    #   记住位置 = 客户区 (704,427)（鼠标压上去的地方）。登录 UI 是固定像素 1:1
    #   渲染（见上面注释），所以这个客户区坐标不随分辨率变。
    #   用途：不用再去找"确定"按钮的模板（鼠标压上去变 hover 样式就会失配）。
    "确定": (704, 427),
}

# 第几次重试开始用盲点（前 N 次只走模板匹配 + BL 的回退逻辑）
BLIND_CLICK_AFTER = 3
# 第几次重试开始用重登路径兜底（盲点也没解决时）
PATH_FALLBACK_AFTER = 6

MAX_STEP_RETRIES = 12          # 单一步骤最大重试次数（BL 原值）
MAX_TOTAL_SECONDS = 90.0       # 单次重连总时长上限（BL 原值）
INTER_STEP_MIN = 0.8           # 步骤之间的随机等待
INTER_STEP_MAX = 1.2
CLICK_WAIT_MIN = 1.5           # 点击后的随机等待（BL 原值 1.5~2.5）
CLICK_WAIT_MAX = 2.5
RETRY_WAIT_MIN = 0.5           # 找不到模板时的重试间隔（比 BL 的 RSLEEP_STEP 略短，失败时回退更快）
RETRY_WAIT_MAX = 1.0

# ============================================================================
# ★★ 2026-10-12（用户实测）：匹配模板前先把鼠标挪到"最右下角"
#   现象：鼠标停在按钮上时按钮变 hover 态，模板分数崩掉（录屏实测：整个掉线弹窗
#         1.png 0.97->0.93 只掉 0.04，但按钮 2.png 0.90->0.38）——
#         于是"点过没点动 -> 鼠标留在按钮上 -> 再也匹配不到 -> 重试到中止"。
#   做法：相对位移给足（4000 远超任何屏幕），光标会被屏幕边缘钳住 = 停在右下角。
#         不需要绝对坐标接口，也就不会和游戏里的坐标换算打架。
# ============================================================================
PARK_DX = 4000            # 相对位移（够大即可，光标会被屏幕边缘钳住）
PARK_DY = 4000
PARK_MIN_INTERVAL = 0.6   # 两次挪开之间至少隔这么久（别每抓一帧都挪，白费）
PARK_SETTLE = 0.10        # 挪开后等游戏把按钮从 hover 态变回来

_TEMPLATE_CACHE = {}
_TEMPLATE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 模板加载 + 匹配
# ---------------------------------------------------------------------------
def template_path(name):
    """模板图的绝对路径（相对本文件，发行时随程序走）。"""
    return os.path.join(IMG_DIR, str(name))


def load_template(name):
    """读取并缓存模板图（BGR）。读不到 / opencv 缺失时返回 None（不抛异常）。"""
    if cv2 is None or np is None:
        return None
    # ★ 2026-10-02：name 为空/None 时直接返回（步骤表里「频道」那一步模板位就是 None）。
    #   以前会真去读 reconnect_imgs\None，刷出一堆
    #   "cv::findDecoder imread_(...reconnect_imgs\None): can't open/read file" 警告。
    if name is None or str(name).strip() in ("", "None"):
        return None
    key = str(name)
    with _TEMPLATE_LOCK:
        tpl = _TEMPLATE_CACHE.get(key)
    if tpl is not None:
        return tpl
    path = template_path(key)
    try:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        # 兼容中文路径 / 非 ASCII 路径下的 imread 失败
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = None
    if img is None:
        return None
    with _TEMPLATE_LOCK:
        _TEMPLATE_CACHE[key] = img
    return img


def match_scale_for_frame(img, native_w=RECONNECT_TEMPLATE_NATIVE_W):
    """按帧实际宽度算出的"归一化尺度"：scale = 帧宽 / 1920。

    ★ 注意：现在这只是**候选尺度之一**（双机/采集卡把 1920 画面归一化到 1366 时用），
      不再是"本次唯一使用的尺度"。真正用哪些尺度见 candidate_match_scales()。

      · 帧宽 1920 -> 1.0
      · 帧宽 1366 -> ≈0.7115（双机归一化场景；但本机 1366 客户区是 1:1 渲染，
        这种帧要靠候选尺度里的 1.0 才能命中，见文件头注释）
    返回 None 表示尺度离谱（画面来源尺寸异常），调用方应跳过这次匹配。
    """
    if img is None:
        return None
    try:
        iw = int(img.shape[1])
        nw = float(native_w) if native_w else float(RECONNECT_TEMPLATE_NATIVE_W)
        if nw <= 0:
            return None
        s = iw / nw
    except Exception:
        return None
    if not (MIN_MATCH_SCALE <= s <= MAX_MATCH_SCALE):
        return None
    return s


def candidate_match_scales(img, native_w=RECONNECT_TEMPLATE_NATIVE_W):
    """本次匹配要试哪些模板缩放尺度（去重、过护栏）。

    顺序 = 优先级（同分时靠前者胜出）：
      1. 1.0                —— BL 的原做法：模板 1:1。本机（客户区原样渲染 1920 的 UI，
                               客户区多少宽都一样）靠它命中。
      2. 帧宽 / native_w    —— 双机/采集卡把 1920 画面归一化到 1366 时，模板按 0.7115
                               缩放才和画面同尺度；这一路保持修复前行为不变。
    护栏：每个候选都要落在 [MIN_MATCH_SCALE, MAX_MATCH_SCALE]，否则丢掉；
          与已入选尺度相对差 < SCALE_DEDUP_REL 的丢掉（避免同一尺度匹配两遍）。
    返回 [] 表示画面尺寸异常，调用方应跳过匹配并告警一次。
    """
    out = []
    try:
        iw = int(img.shape[1])
    except Exception:
        return out
    if iw < 4:
        return out
    s_frame = match_scale_for_frame(img, native_w)
    # ★ 2026-10-02（用户要求：100%~150% 缩放都要适配）：
    #   实测这个客户端的 UI 是**固定物理像素 1:1 渲染**的（1920x1080 / 1536x864 /
    #   1366x768 / 1280x720 / 1092x614 / 1024x576 六个客户区尺寸上，六步模板全部命中），
    #   所以 1.0 与"帧宽/1920"两档本来就够（已实测全绿）。
    #   这里再补几档是**防御性**的：万一某台机器/某个显卡驱动把画面**拉伸**渲染
    #   （不是 1:1，而是按某个比例放大缩小），只试那两档就会漏检。
    #   代价很小：匹配是"每一步算一次"，不是每帧算一次。
    #   ★ 2026-10-02 真机实测后收敛：额外尺度**默认关闭**。
    #   原因：入口识别要探 6 个模板，"没命中"的那些探针会把 7 档尺度全跑一遍，
    #   真机上实测从 1~2 秒涨到 **9 秒**（重试循环里更糟）。而这些额外尺度只服务
    #   "画面被拉伸渲染"这种**假设**场景（实测这个客户端在六个客户区尺寸上都是 1:1）。
    #   需要时把它打开即可（本文件顶部常量，或主程序启动时置 True）。
    _scales = [1.0, s_frame]
    if globals().get("USE_EXTRA_MATCH_SCALES", False):
        _scales += [1.1, 1.25, 0.9, 0.85, 0.75]
    for s in _scales:
        if s is None:
            continue
        try:
            s = float(s)
        except Exception:
            continue
        if not (MIN_MATCH_SCALE <= s <= MAX_MATCH_SCALE):
            continue
        dup = False
        for e in out:
            try:
                if abs(s - e) / max(abs(e), 1e-9) < SCALE_DEDUP_REL:
                    dup = True
                    break
            except Exception:
                continue
        if not dup:
            out.append(s)
    return out


def scale_frame_coord_to_native(x, y, scale):
    """把"帧坐标系"里的点换算回**原生客户区坐标**（1920 空间）。

    调用方拿到的一律是原生客户区坐标：net_backend 的 CLICKC 就是客户区坐标，
    被控端自己再做 客户区→屏幕 换算，所以本机和双机都是"原生客户区像素"。
    scale=1.0（本机 1:1 渲染，胜出尺度通常就是它）时原样返回。
    """
    try:
        s = float(scale)
        if s <= 0:
            return int(round(float(x))), int(round(float(y)))
        return int(round(float(x) / s)), int(round(float(y) / s))
    except Exception:
        return int(x), int(y)


def _resize_template_for_scale(tpl, scale):
    """按 scale 缩放模板；失败返回 None。scale≈1.0 时直接用原模板（不做插值）。"""
    try:
        if abs(float(scale) - 1.0) < 1e-6:
            return tpl
        th, tw = int(tpl.shape[0]), int(tpl.shape[1])
        nw_ = max(4, int(round(tw * float(scale))))
        nh_ = max(4, int(round(th * float(scale))))
        interp = cv2.INTER_AREA if float(scale) < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(tpl, (nw_, nh_), interpolation=interp)
    except Exception:
        return None


def find_in_image(img, tpl, thr=MATCH_THRESHOLD, native_w=RECONNECT_TEMPLATE_NATIVE_W,
                  log=None):
    """在 img 里找 tpl，返回**原生客户区坐标**的匹配中心 (cx, cy, score)；找不到返回 None。

    ★ 多尺度取最优（与 BL 的 _find_template_in_image 的关系）：
      BL 的做法是**只做一次** cv2.matchTemplate + TM_CCOEFF_NORMED，模板 1:1、不缩放。
      我们多了一步：对 candidate_match_scales() 给出的每个尺度各做一次 matchTemplate，
      **取分数最高的那个**；分数 >= thr 才算命中。
        · 候选里**一定包含 1.0**（= BL 原做法）—— 这一步就保证了"BL 能命中的画面我们也能命中"；
        · 还包含 帧宽/1920（双机归一化到 1366 的场景）—— 修复前唯一使用的尺度。
      命中坐标按**胜出的那个尺度** ÷scale 换回原生客户区坐标（scale=1.0 时原样），
      所以两种场景返回的都是同一套坐标，调用方（主程序 input_driver）直接点即可。

    排查用：
      · find_in_image.last_match_scale —— 本次胜出的尺度（没命中时是 None）
      · find_in_image.last_trace       —— 本次每个候选尺度的 (scale, 模板尺寸, 分数, 是否胜出)
      · 传 log=callable 时，命中会打一行"用哪个尺度、分数多少"
    """
    if cv2 is None or np is None:
        return None
    if img is None or tpl is None:
        return None
    try:
        find_in_image.last_match_scale = None
        find_in_image.last_trace = []
    except Exception:
        pass
    try:
        if getattr(img, "ndim", 0) != 3 or getattr(tpl, "ndim", 0) != 3:
            return None
        ih, iw = int(img.shape[0]), int(img.shape[1])
        if ih < 4 or iw < 4:
            return None

        scales = candidate_match_scales(img, native_w)
        if not scales:
            return None

        best = None          # (score, scale, fx, fy, tpl_w, tpl_h)
        trace = []
        for si, scale in enumerate(scales):
            t = _resize_template_for_scale(tpl, scale)
            if t is None:
                trace.append({"scale": float(scale), "tpl_w": 0, "tpl_h": 0,
                              "score": 0.0, "winner": False, "skipped": "resize失败"})
                continue
            if ih < t.shape[0] or iw < t.shape[1]:
                # 这个尺度的模板比帧还大：本尺度无解，跳过（不当作"匹配失败"）
                trace.append({"scale": float(scale), "tpl_w": int(t.shape[1]),
                              "tpl_h": int(t.shape[0]), "score": 0.0, "winner": False,
                              "skipped": "模板大于帧"})
                continue
            try:
                res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
                _mn, mx, _ml, loc = cv2.minMaxLoc(res)
            except Exception:
                trace.append({"scale": float(scale), "tpl_w": int(t.shape[1]),
                              "tpl_h": int(t.shape[0]), "score": 0.0, "winner": False,
                              "skipped": "matchTemplate异常"})
                continue
            mx = float(mx)
            # ★ 2026-10-02：**快路径提前退出**。
            #   候选尺度里前两档（1.0、帧宽/1920）覆盖了实测的全部正常场景
            #   （1:1 渲染 + 双机归一化），后面的 1.1/1.25/0.9/0.85/0.75 只是
            #   "万一画面被拉伸渲染"的防御性兜底。
            #   入口识别一次要探 6 个模板，如果每档都跑满，实测会从 1 秒级涨到 10 秒级
            #   （真机日志实证）。所以：前两档里已经达到阈值就不再试后面的。
            #   ★ 注意质量下限：探针调用时 thr 可能是 0.0，若只看 thr 就会在
            #     第 1 档就拿一个 0.37 的烂分数提前退出，害得后面的
            #     "帧宽/1920" 档（双机归一化场景）根本没机会跑（自检实测抓到的 bug）。
            if si >= 1 and best is not None and best[0] >= max(float(thr), 0.5):
                break
            entry = {"scale": float(scale), "tpl_w": int(t.shape[1]),
                     "tpl_h": int(t.shape[0]), "score": mx, "winner": False}
            trace.append(entry)
            if best is None or mx > best[0]:
                fx = int(loc[0] + t.shape[1] // 2)
                fy = int(loc[1] + t.shape[0] // 2)
                best = (mx, float(scale), fx, fy, int(t.shape[1]), int(t.shape[0]), entry)

        try:
            find_in_image.last_trace = trace
        except Exception:
            pass
        if best is None:
            return None
        if best[0] < float(thr):
            # 没到阈值：把最高分也记下来，方便排查"差多少"
            try:
                find_in_image.last_trace = trace
            except Exception:
                pass
            return None
        best[-1]["winner"] = True
        try:
            find_in_image.last_match_scale = float(best[1])
        except Exception:
            pass
        nx, ny = scale_frame_coord_to_native(best[2], best[3], best[1])
        if log is not None:
            try:
                log("模板匹配：尺度 %.4f 分数 %.4f（模板 %dx%d -> %dx%d，帧 %dx%d，"
                    "候选尺度 %s）→ 原生客户区 (%d,%d)"
                    % (best[1], best[0], int(tpl.shape[1]), int(tpl.shape[0]),
                       best[4], best[5], iw, ih,
                       ",".join("%.4f" % s for s in scales), nx, ny))
            except Exception:
                pass
        return nx, ny, float(best[0])
    except Exception:
        return None


def find_on_frame(frame, name, thr=MATCH_THRESHOLD, native_w=RECONNECT_TEMPLATE_NATIVE_W,
                  log=None):
    """在全屏帧里找 reconnect_imgs\\<name>。

    返回的 (cx, cy, score) **已经是原生客户区坐标**（可直接交给主程序点击）。

    ★ 2026-10-13：name 允许是多个模板名的元组/列表（同一个界面元素有几种样子，
      例如客户端的掉线弹窗有两种）—— **逐个试，谁先命中就用谁**。
    """
    if isinstance(name, (tuple, list)):
        for _nm in name:
            _r = find_on_frame(frame, _nm, thr, native_w=native_w, log=log)
            if _r is not None:
                return _r
        return None
    tpl = load_template(name)
    if tpl is None:
        return None
    return find_in_image(frame, tpl, thr, native_w=native_w, log=log)


def detect_disconnect(frame, thr=MATCH_THRESHOLD):
    """这一帧里有没有掉线弹窗（1.png）。frame 为 None 时返回 False。

    与其它步骤同一套"多尺度取最优"逻辑，所以本机 1:1 渲染的帧和
    双机归一化到 1366 的帧都能命中。
    """
    if frame is None:
        return False
    # ★ 2026-10-13：弹窗有多种样式（1.png / 8.png），逐个试
    return find_on_frame(frame, POPUP_IMGS, thr) is not None


# ---------------------------------------------------------------------------
# 「选择频道」面板：几何定位（坐标法）
#
# ★ 为什么这里不用 find_in_image 那套"多尺度取最优"：
#   多尺度是为**不同尺寸的画面来源**准备的（本机 1:1 vs 双机归一化到 1366）。
#   负载条是"细长横条"，它天生重复 20 份，用多尺度搜反而会把隔壁行也搜成候选、
#   徒增误配机会；而实测（客户区 1366 / 1092 两种窗口，负载条在两种客户区上
#   尺寸完全相同、1:1 命中 1.0000）说明负载条是**固定像素尺寸**的 UI，
#   1:1 就是它唯一的正确尺度。所以这里固定 scale=1.0，并把这个前提写进注释，
#   换分辨率/换客户端版本时按"实测"而非"猜"来调整 CHANNEL_* 常量。
# ---------------------------------------------------------------------------
def channel_bar_template():
    """读「负载条子模板」reconnect_imgs\\channel_bar.png（缓存，读不到返回 None）。

    这张小图是从真机画面上裁下来的**负载条**（频道格下半部分），只含：
      · 条的上沿/下沿的固定像素图案（形状，不随负载变）
      · 左侧固定宽度的起始段（避开右侧那个会变的数字）
    所以它匹配的是**静态形状**，不受"这个频道人多不多"影响。
    """
    return load_template(CHANNEL_BAR_IMG)


def _bar_template_center(v):
    """负载条模板的"模板坐标 -> 负载条中心"偏移 dy：负载条中心 y = 峰左上角 y + th//2 + dy。

    模板是从真机画面上裁的：**以负载条中心为基准，往上取 11 行、往下取 4 行**（共 16 行）。
    16 行的模板几何中心比真正的负载条中心**高 3px**，所以 dy=+3。
    实测核对：dy=3 时，检测出的 20 个负载条中心完全等于实测网格
      y = [395,426,457,488,519]、x = [566,659,752,845]（见 _rc_diag 活体验证原始输出）。
    换模板时按同样口径重算：dy = (往上取的行数) - (往下取的行数)。
      · 16 行（上 11 下 4）-> 11-4 = 7? 不对 —— 用**实测**为准：本模板 dy=3。
      公式保留"按行数偏移"的口径，避免下次裁模板时又踩这个坑：
        dy = CHANNEL_BAR_TPL_UP - CHANNEL_BAR_TPL_DN - (th//2 - CHANNEL_BAR_TPL_DN)
           = CHANNEL_BAR_TPL_UP - th//2
    """
    try:
        th = int(v)
    except Exception:
        return 3
    return CHANNEL_BAR_TPL_UP - th // 2


def _load_bar_template():
    """读负载条模板并返回 (tpl, dy)；读不到返回 (None, 0)。

    dy = "y + th//2 还要再加多少"才是负载条中心（见 _bar_template_center）。
    """
    tpl = load_template(CHANNEL_BAR_IMG)
    if tpl is None:
        return None, 0
    return tpl, _bar_template_center(int(tpl.shape[0]))


def _peak_list(img, tpl, thr, nms_x, nms_y, limit=200):
    """在 img 里找 tpl 的所有 >=thr 的峰，按分数从高到低做非极大值抑制。

    返回 [(score, x, y), ...]（x/y = 模板左上角）。
    """
    if img is None or tpl is None:
        return []
    try:
        if img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
            return []
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= float(thr))
        if len(ys) == 0:
            return []
        order = np.argsort(-res[ys, xs])
        keep = []
        for k in order:
            x = int(xs[k]); y = int(ys[k]); s = float(res[y, x])
            ok = True
            for _s, kx, ky in keep:
                if abs(x - kx) <= nms_x and abs(y - ky) <= nms_y:
                    ok = False
                    break
            if ok:
                keep.append((s, x, y))
                if len(keep) >= limit:
                    break
        return keep
    except Exception:
        return []


def _cluster_axis(values, tol):
    """把一维坐标按容差聚成簇，返回 [簇中心, ...]（升序）与每点所属簇下标。"""
    idx = sorted(range(len(values)), key=lambda i: values[i])
    centers = []
    members = {}
    for i in idx:
        v = float(values[i])
        if centers and abs(v - centers[-1]) <= tol:
            members[len(centers) - 1].append(i)
        else:
            centers.append(v)
            members[len(centers) - 1] = [i]
    out_centers, assign = [], {}
    for ci, mem in members.items():
        out_centers.append(sum(values[i] for i in mem) / float(len(mem)))
        for i in mem:
            assign[i] = ci
    return out_centers, assign


def _uniform(seq, tol_rel):
    """seq 是否"均匀"（相邻间距的最大相对偏差 <= tol_rel）。"""
    if len(seq) < 2:
        return True
    gaps = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    mean = sum(gaps) / float(len(gaps))
    if mean <= 0:
        return False
    return all(abs(g - mean) / mean <= tol_rel for g in gaps)


def find_channel_grid(img, log=None):
    """定位「选择频道」面板的频道网格。**只做定位，不认数字**。

    做法（全部基于负载条的**静态形状**，不依赖负载颜色）：
      1. 负载条子模板在整帧上 matchTemplate(TM_CCOEFF_NORMED)（固定 1:1 尺度）；
      2. 取所有 >= CHANNEL_GRID_MIN_SCORE 的峰，按分数做非极大值抑制
         （横向 42px、纵向 8px —— 纵向必须 < 行距 31，否则会把上下两行并成一个峰）；
      3. 峰数不足时用 CHANNEL_GRID_FALLBACK_SCORE 再试一次（实测两档都是 20/20）；
      4. 把峰的 y 聚类成行、行内把 x 聚类成列（容差见常量）；
      5. 返回排序后的网格 + 每个负载条中心坐标 + 格数。

    ★ 调用方必须检查 complete 才能点击（见 channel_slot_center）。
    返回 dict：
        {"cols": 列数, "rows": 行数, "cells": 格数, "complete": bool,
         "col_x": [每列中心 x 升序], "row_y": [每行负载条中心 y 升序],
         "bar_centers": {(row, col): (x, y)},      # (x, y) = 负载条中心
         "score_min": 最弱那一峰的分数, "score_max": 最强那一峰,
         "nms": (nms_x, nms_y), "peaks": 原始峰数, "reason": 中文说明}
    检测不到 / 布局不完整时返回 None。
    """
    if img is None or cv2 is None or np is None:
        return None
    tpl, bar_dy = _load_bar_template()
    if tpl is None:
        if log is not None:
            try:
                log("⚠️ 频道网格定位失败：读不到模板 reconnect_imgs\\%s" % CHANNEL_BAR_IMG)
            except Exception:
                pass
        return None
    try:
        ih, iw = int(img.shape[0]), int(img.shape[1])
        if ih < 12 or iw < 12:
            return None
    except Exception:
        return None

    # ---- 多尺度：负载条模板是**原生客户区**尺寸（实测 1366 宽客户区上 1:1 命中 1.0000）。
    #      画面来源被整体缩放时（双机归一化到 1366、或别的尺寸）模板也得跟着缩，
    #      否则一个条都匹配不到（实测把真机频道页缩到 1024x576 后 1:1 检测直接失败）。
    #      候选 = {帧宽/1366} ∪ {1.0, 0.75, 0.9, 1.1, 1.25}，每个尺度各试一遍，
    #      取"条数最多（并列时分数最高）"的那一组。
    try:
        s_frame = float(iw) / float(RECONNECT_CHANNEL_NATIVE_W)
    except Exception:
        s_frame = 1.0
    cands = []
    for s in (s_frame, 1.0, 0.75, 0.9, 1.1, 1.25):
        try:
            s = float(s)
        except Exception:
            continue
        if not (MIN_MATCH_SCALE <= s <= MAX_MATCH_SCALE):
            continue
        if all(abs(s - c) / max(c, 1e-9) >= SCALE_DEDUP_REL for c in cands):
            cands.append(s)

    best_group = None      # (n_bars, score_sum, scale, peaks, tpl, bar_dy, thr)
    scale_trace = []
    for s in cands:
        try:
            if abs(s - 1.0) < 1e-6:
                t_s = tpl
            else:
                t_s = cv2.resize(
                    tpl, (max(4, int(round(tpl.shape[1] * s))),
                          max(4, int(round(tpl.shape[0] * s)))),
                    interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
        except Exception:
            continue
        th_s, tw_s = int(t_s.shape[0]), int(t_s.shape[1])
        if ih < th_s + 4 or iw < tw_s + 4:
            scale_trace.append({"scale": s, "bars": 0, "skipped": "模板大于帧"})
            continue
        dy_s = _bar_template_center(th_s)
        # NMS 的纵向间距也要随尺度缩，否则缩小的帧里上下两行会被并成一个峰
        nms_y_s = max(3, int(round(CHANNEL_GRID_NMS_Y * s)))
        nms_x_s = max(8, int(round(CHANNEL_GRID_NMS_X * s)))
        pk = None
        used_thr = None
        for thr in (CHANNEL_GRID_MIN_SCORE, CHANNEL_GRID_FALLBACK_SCORE):
            pk = _peak_list(img, t_s, thr, nms_x_s, nms_y_s)
            used_thr = thr
            if len(pk) >= CHANNEL_GRID_CELLS:
                break
        n = len(pk or [])
        score_sum = sum(p[0] for p in (pk or []))
        scale_trace.append({"scale": round(s, 4), "bars": n,
                            "thr": used_thr, "score_sum": round(score_sum, 2)})
        # 先比"条数"，条数相同再比总分数；这样"1:1 恰好全中"的那一档自然胜出
        if best_group is None or (n, score_sum) > (best_group[0], best_group[1]):
            best_group = (n, score_sum, s, pk, t_s, dy_s, used_thr)

    if best_group is None or not best_group[3]:
        if log is not None:
            try:
                log("⚠️ 频道网格定位失败：所有候选尺度都没匹配到负载条"
                    "（试过 %s）" % (scale_trace,))
            except Exception:
                pass
        return None

    _n, _ss, used_scale, peaks, tpl_u, bar_dy_u, used_thr = best_group
    th, tw = int(tpl_u.shape[0]), int(tpl_u.shape[1])
    # 峰的中心坐标：负载条中心 = 模板左上角 + 模板中心 + bar_dy（见 _bar_template_center）
    centers = [(s, x + tw // 2, y + th // 2 + bar_dy_u) for (s, x, y) in peaks]
    # ★ 归行/归列的容差必须**随尺度缩**：画面来源被缩小时行距 (31) 也同比变小，
    #   用原生容差会把相邻两行并成一行（实测把真机频道页缩到 0.75x 后只识别出 4 行）。
    row_tol = max(2, int(round(CHANNEL_GRID_ROW_TOL * used_scale)))
    col_tol = max(8, int(round(CHANNEL_GRID_NMS_X * used_scale)))
    row_ys, row_assign = _cluster_axis([c[2] for c in centers], row_tol)
    cols_in_row = {}
    for i, c in enumerate(centers):
        cols_in_row.setdefault(row_assign[i], []).append((c[0], c[1], c[2]))
    row_xs = {}
    for r, items in cols_in_row.items():
        xs, _a = _cluster_axis([it[1] for it in items], col_tol)
        row_xs[r] = sorted(xs)

    # 以"出现次数最多"的那一行作为列基准（避免某一行被遮挡导致列基准塌掉）
    if not row_xs:
        return None
    base_r = max(row_xs, key=lambda r: len(row_xs[r]))
    base_cols = row_xs[base_r]

    col_x = list(base_cols)
    row_y = sorted(row_ys)
    n_cols = len(col_x)
    n_rows = len(row_y)
    cells = sum(len(v) for v in row_xs.values())

    complete = True
    reason = []
    if n_cols != CHANNEL_GRID_COLS:
        complete = False
        reason.append("列数 %d != %d" % (n_cols, CHANNEL_GRID_COLS))
    if n_rows != CHANNEL_GRID_ROWS:
        complete = False
        reason.append("行数 %d != %d" % (n_rows, CHANNEL_GRID_ROWS))
    if cells != CHANNEL_GRID_CELLS:
        complete = False
        reason.append("格数 %d != %d" % (cells, CHANNEL_GRID_CELLS))
    if complete:
        if not _uniform(col_x, CHANNEL_GRID_SPACING_TOL):
            complete = False
            reason.append("列间距不均匀 %s" % ([round(v, 1) for v in col_x],))
        if not _uniform(row_y, CHANNEL_GRID_SPACING_TOL):
            complete = False
            reason.append("行间距不均匀 %s" % ([round(v, 1) for v in row_y],))

    bar_centers = {}
    if complete:
        for r_i, y in enumerate(row_y):
            for c_i, x in enumerate(col_x):
                bar_centers[(r_i, c_i)] = (int(round(x)), int(round(y)))

    scores = [c[0] for c in centers]
    return {"cols": n_cols, "rows": n_rows, "cells": cells, "complete": bool(complete),
            "col_x": [float(v) for v in col_x], "row_y": [float(v) for v in row_y],
            "bar_centers": bar_centers,
            "score_min": float(min(scores)), "score_max": float(max(scores)),
            "thr": float(used_thr), "peaks": len(peaks),
            "scale": float(used_scale), "scale_trace": scale_trace,
            "nms": (CHANNEL_GRID_NMS_X, CHANNEL_GRID_NMS_Y),
            "row_cells": {int(r): len(v) for r, v in row_xs.items()},
            "reason": ("OK" if complete else "；".join(reason))}


def channel_slot_center(grid, channel):
    """目标频道 -> 该格中心（坐标与帧同一坐标系）。返回 ((x, y), (row, col)) 或 (None, None)。

    规则（实测，行主序）：左上 = 频道1，**横向递增**：
        row = (ch - 1) // 4      col = (ch - 1) % 4
      格中心 y = 负载条中心 y + CHANNEL_BAR_OFFSET_Y × 本帧网格尺度
      （★ 偏移量要乘尺度：画面被缩放时"条中心到格中心"的 8px 也同比缩小。
        不乘的话 1.098x 的帧上会偏 0.8px、0.7115x 的帧上会偏 2.2px。）
    越界（频道号 > 实际格数）返回 (None, None) —— 调用方必须跳过这一步。
    """
    try:
        ch = int(channel)
    except Exception:
        return None, None
    if ch < 1:
        return None, None
    if grid is None:
        return None, None
    idx = ch - 1
    row = idx // CHANNEL_GRID_COLS
    col = idx % CHANNEL_GRID_COLS
    try:
        s = float(grid.get("scale") or 1.0)
    except Exception:
        s = 1.0
    if not (0.2 <= s <= 8.0):
        s = 1.0

    # ★ 越界保护：频道号超过网格实际格数时必须跳过（不能靠"补格"算出屏幕外的坐标）。
    #   实测（自检用例）：频道 21 在 4x5=20 格的网格上必须返回 None -> 跳过这一步。
    try:
        _cells = int(grid.get("cells") or 0)
        _rows = int(grid.get("rows") or 0)
    except Exception:
        _cells, _rows = 0, 0
    if _cells and ch > _cells:
        return None, None
    if _rows and ch > CHANNEL_GRID_COLS * _rows:
        return None, None

    bc = (grid.get("bar_centers") or {}).get((row, col))
    if bc:
        # 精确命中该格（网格完整时的正常路径）
        x, y = int(bc[0]), int(round(int(bc[1]) + CHANNEL_BAR_OFFSET_Y * s))
        return (x, y), (row, col)

    # ★ 2026-10-01（用户要求：选频道必须生效）：
    #   真机常见"网格少 1~2 格"——鼠标光标压在某一根负载条上，那根条匹配不到
    #   （实测服务器页 19/20、世界页 18/20）。这时目标频道可能正好是缺的那一格，
    #   老写法直接返回 None -> 选频道静默失效。
    #   网格本身是**高度规整**的（实测列距 93、行距 31），所以缺格就用邻格间距补出来。
    try:
        cols = int(grid.get("cols") or 0)
        rows = int(grid.get("rows") or 0)
    except Exception:
        cols = rows = 0
    col_x = [float(v) for v in (grid.get("col_x") or [])]
    row_y = [float(v) for v in (grid.get("row_y") or [])]

    def _step(vals, default):
        """取相邻差的**中位数**当间距（比首尾平均更抗缺格）。"""
        ds = []
        for i in range(1, len(vals)):
            d = vals[i] - vals[i - 1]
            if d > 1.0:
                ds.append(d)
        if not ds:
            return float(default)
        ds.sort()
        return ds[len(ds) // 2]

    if col_x and row_y and cols >= CHANNEL_GRID_COLS and rows >= 3:
        step_x = _step(col_x, CHANNEL_DEFAULT_COL_STEP)
        step_y = _step(row_y, CHANNEL_DEFAULT_ROW_STEP)
        if not (10.0 <= step_x <= 400.0):
            step_x = float(CHANNEL_DEFAULT_COL_STEP)
        if not (5.0 <= step_y <= 200.0):
            step_y = float(CHANNEL_DEFAULT_ROW_STEP)
        x = int(round(col_x[0] + step_x * col))
        y_bar = row_y[0] + step_y * row
        y = int(round(y_bar + CHANNEL_BAR_OFFSET_Y * s))
        return (x, y), (row, col)
    return None, None


def channel_grid_page_hint(frame, thr=None):
    """粗判据（可选）：这一帧像不像"选择频道"页。

    只看"负载条网格能不能完整定位" —— 定位得到 4x5 规整网格就认为是频道页。
    ★ 刻意**不用** 5.png 文字模板做这个判断：那一步的实测数据表明文字模板
      在这个页面上有 12 处 >=0.85 的命中点，拿它当判据只会制造假信号。
    返回 (bool, grid)。
    """
    g = find_channel_grid(frame)
    return (bool(g and g.get("complete")), g)


def channel_grid_rect(grid=None, frame=None, anchor_xy=None):
    """频道网格的**外接矩形**（原生客户区坐标）：(x0, y0, x1, y1)。

    优先级：
      1. 已经检测到完整网格（grid 里带完整 col_x/row_y）-> 直接用它的
         [首列中心 - 半格] ~ [末列中心 + 半格] / [首行条中心 - 上留白] ~ [末行条中心 + 下留白]；
      2. 没检测到，但能拿到锚点（6.png「到选择的世界去」的中心，就在面板正上方）
         -> 由 CHANNEL_ANCHOR_DELTA 反推"第 1 格负载条中心"，再按实测默认布局铺 4x5；
      3. 都没有 -> 用实测默认布局的绝对坐标（仅在本机当前窗口布局下正确）。
    ★ 这个矩形就是"检测不到网格时**乱点一次**"的落点范围 —— 只在面板的网格区域内点，
      不整屏乱点（整屏乱点会点到「结束游戏」「回到首页」这类按钮，风险高得多）。
    """
    try:
        if grid and grid.get("complete") and grid.get("col_x") and grid.get("row_y"):
            col_x = [float(v) for v in grid["col_x"]]
            row_y = [float(v) for v in grid["row_y"]]
            hw = CHANNEL_GRID_CELL_W / 2.0
            up = CHANNEL_GRID_CELL_H - abs(CHANNEL_BAR_OFFSET_Y)      # 条中心以上的文字带高
            dn = abs(CHANNEL_BAR_OFFSET_Y)                            # 条中心以下
            return (int(round(col_x[0] - hw)), int(round(row_y[0] - up)),
                    int(round(col_x[-1] + hw)), int(round(row_y[-1] + dn)))
        # 2. 用锚点反推
        ax = ay = None
        if anchor_xy is not None:
            try:
                ax, ay = int(anchor_xy[0]), int(anchor_xy[1])
            except Exception:
                ax = ay = None
        if ax is None and frame is not None:
            r = find_on_frame(frame, CHANNEL_ANCHOR_IMG, MATCH_THRESHOLD)
            if r is not None:
                ax, ay = int(r[0]), int(r[1])
        if ax is not None:
            x0_bar = ax + CHANNEL_ANCHOR_DELTA[0]
            y0_bar = ay + CHANNEL_ANCHOR_DELTA[1]
        else:
            x0_bar, y0_bar = CHANNEL_DEFAULT_GRID_ORIGIN
        # 3. 按默认行/列间距铺开
        hw = CHANNEL_GRID_CELL_W / 2.0
        up = CHANNEL_GRID_CELL_H - abs(CHANNEL_BAR_OFFSET_Y)
        dn = abs(CHANNEL_BAR_OFFSET_Y)
        x_first = x0_bar
        y_first = y0_bar
        x_last = x0_bar + CHANNEL_DEFAULT_COL_STEP * (CHANNEL_GRID_COLS - 1)
        y_last = y0_bar + CHANNEL_DEFAULT_ROW_STEP * (CHANNEL_GRID_ROWS - 1)
        return (int(round(x_first - hw)), int(round(y_first - up)),
                int(round(x_last + hw)), int(round(y_last + dn)))
    except Exception:
        return None


def channel_bar_center(channel, origin=None):
    """目标频道的**负载条中心**坐标（面板几何：4 列 x 5 行，编号左上=1、横向递增）。

    ★ 2026-10-13 新增（用户实测 bug：选 10 频道却进了 19 频道时用）。
      默认几何来自真机实测：频道1 负载条中心 = CHANNEL_DEFAULT_GRID_ORIGIN(566,395)，
      列距 CHANNEL_DEFAULT_COL_STEP(93)、行距 CHANNEL_DEFAULT_ROW_STEP(31)。
      自检：频道19 -> (566+2*93, 395+4*31) = (752,519) = 常量里那个实测值。
    """
    if origin is None:
        origin = CHANNEL_DEFAULT_GRID_ORIGIN
    ch = _norm_channel(channel)
    i = max(0, int(ch) - 1)
    col = i % max(1, CHANNEL_GRID_COLS)
    row = i // max(1, CHANNEL_GRID_COLS)
    return (int(round(origin[0] + col * CHANNEL_DEFAULT_COL_STEP)),
            int(round(origin[1] + row * CHANNEL_DEFAULT_ROW_STEP)))


def channel_cell_center(channel, origin=None):
    """目标频道的**格中心**坐标 = 负载条中心 + CHANNEL_BAR_OFFSET_Y(-8)。"""
    bx, by = channel_bar_center(channel, origin)
    return (bx, by + CHANNEL_BAR_OFFSET_Y)


def channel_grid_fallback_xy(grid=None, frame=None, anchor_xy=None, channel=DEFAULT_CHANNEL):
    """★★ 降级落点："检测不到网格时，在网格区域内尽力点一次"的坐标 ★★

    这是**用户明确要求的产品取舍**（原话）："找不到网格直接在网格范围乱点一次，
    然后点到选择的世界去，**哪怕乱进一个频道也要登录上去**"。
    总原则 = **登录优先**：进错频道可以接受，卡在登录界面不可接受。
    所以本函数**永远返回一个坐标**（只要帧尺寸可用），绝不返回 None 把流程卡住。
    """
    rect = channel_grid_rect(grid=grid, frame=frame, anchor_xy=anchor_xy)
    if rect is None:
        return None, None
    x0, y0, x1, y1 = rect
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    # 目标格（按运行期网格或默认 4x5 布局算）——"乱点"也尽量点是**我们想要的那一格**，
    # 因为面板在的话它大概率是准的；这个点同时是矩形中心，最不容易点到面板外。
    idx = max(0, int(channel) - 1) if str(channel).lstrip("-").isdigit() else 0
    try:
        row = idx // CHANNEL_GRID_COLS
        col = idx % CHANNEL_GRID_COLS
        cw = (x1 - x0) / float(CHANNEL_GRID_COLS)
        chh = (y1 - y0) / float(CHANNEL_GRID_ROWS)
        x = int(round(x0 + cw * (col + 0.5)))
        y = int(round(y0 + chh * (row + 0.5)) + CHANNEL_BAR_OFFSET_Y)
    except Exception:
        x = int(round((x0 + x1) / 2.0))
        y = int(round((y0 + y1) / 2.0))
    # 兜住边界，保证一定落在矩形内
    x = min(max(x, x0 + 1), x1 - 1)
    y = min(max(y, y0 + 1), y1 - 1)
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None, None
    return x, y


def point_in_rect(rect, x, y):
    """点 (x, y) 在不在矩形内（自测/排查用，也用于"默认降级落点是否落在面板里"的断言）。

    ★ 刻意放在本模块里、且**不 import 任何 Windows API** —— reconnect.py 的定位是
      "纯算法 + 由主程序注入取帧/点击"，它只允许 import json/os/random/threading/time/cv2/numpy
      （自检 `_selfcheck_reconnect.py` 会钉住这一点）。
    """
    try:
        x0, y0, x1, y1 = rect
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        return (lo_x <= int(x) <= hi_x) and (lo_y <= int(y) <= hi_y)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 重连步骤机
# ---------------------------------------------------------------------------
def server_image_dict():
    """区服序号 -> 模板文件名的副本（界面下拉框用它）。"""
    return dict(SERVER_IMAGES)


def server_img_for_index(index, default=DEFAULT_SERVER_IMG):
    """把 1~5 的区服序号换成模板文件名；非法值回退默认（绝不抛异常）。"""
    try:
        i = int(index)
    except Exception:
        return default
    return SERVER_IMAGES.get(i, default)


def _norm_blind_clicks(blind_clicks):
    """规范化盲点坐标表：{"步骤名": (x, y)}，非法项直接丢掉（绝不抛异常）。

    允许的写法（都归一成 (int x, int y)）：
        {"连接": (864, 418)}       /  {"连接": [864, 418]}
        {"连接": {"x": 864, "y": 418}}
    """
    out = {}
    if not isinstance(blind_clicks, dict):
        return out
    for k, v in blind_clicks.items():
        try:
            label = str(k)
            if not label:
                continue
            if isinstance(v, dict):
                x, y = v.get("x"), v.get("y")
            elif isinstance(v, (list, tuple)) and len(v) >= 2:
                x, y = v[0], v[1]
            else:
                continue
            xi, yi = int(round(float(x))), int(round(float(y)))
            if xi < 0 or yi < 0:
                continue
            out[label] = (xi, yi)
        except Exception:
            continue
    return out


def merge_blind_clicks(custom=None):
    """默认盲点表 + 用户 config 里的覆盖（用户填的优先，缺的用默认）。"""
    merged = dict(BLIND_CLICKS)
    merged.update(_norm_blind_clicks(custom))
    return merged


def _norm_server_img(server_img):
    """规范化服务器模板名。

    允许传：模板文件名（'server_5.png'）/ 区服序号（5）/ 数字字符串（'5'）/ None（用默认）。
    兼容 BL 老名字 '4.png' -> 'server_4.png'（4.png 就是漂漂猪那张，保留但不再默认使用）。
    认不出来的名字直接回退默认，避免"传错名字 -> 每轮都重试到上限"。
    """
    if server_img is None or isinstance(server_img, bool):
        return DEFAULT_SERVER_IMG
    if isinstance(server_img, int):
        return server_img_for_index(server_img)
    s = str(server_img).strip()
    if not s:
        return DEFAULT_SERVER_IMG
    if s.isdigit():
        return server_img_for_index(int(s))
    low = s.lower()
    if not low.endswith(".png"):
        low += ".png"
    # BL 老名字：4.png 与 server_4.png 是同一张图（实测 1.000）
    if low == "4.png":
        return "server_4.png"
    if low in SERVER_IMAGES.values():
        return low
    if low in ("1.png", "2.png", "3.png", "5.png", "6.png", "7.png"):
        # 这些是"确定/连接/频道/世界/开始游戏"用的模板，拿来当服务器模板一定是传错了
        return DEFAULT_SERVER_IMG
    return DEFAULT_SERVER_IMG


def _norm_channel(channel, default=DEFAULT_CHANNEL):
    """把「重连频道」规范成 1~CHANNEL_GRID_CELLS 的整数；非法值回退默认（绝不抛异常）。

    允许：19 / "19" / 19.0 / None（用默认）。越界（<1 或 >20）也回退默认，
    免得界面/配置文件写坏一个数就让整轮重连卡在"这一步永远失败"。
    """
    try:
        if channel is None or isinstance(channel, bool):
            return int(default)
        ch = int(round(float(channel)))
    except Exception:
        return int(default)
    if ch < 1 or ch > CHANNEL_GRID_CELLS:
        return int(default)
    return ch


def _resolve_step_order(server_img, step_order=None):
    """生成实际步骤表：把步骤表里的「服务器」占位（模板位 None）替换成 server_img。

    ★ 只替换**服务器**那一步。「频道」这一步的模板位也是 None，但它是"坐标法"的
      标记（由 _try_step 专门处理），**绝不能**被换成 server_img —— 否则就会退回
      "拿一张区服按钮去认频道"，那是我们已经证伪的做法。
    """
    base = step_order if step_order is not None else BASE_STEP_ORDER
    out = []
    for entry in base:
        try:
            name, label = entry[0], entry[1]
        except Exception:
            continue
        if name is None and str(label) != "频道":
            name = server_img
        out.append((name, label))
    return tuple(out)


class Reconnector:
    """掉线重连步骤机。

    参数全部由主程序注入：
        grab()            -> 一帧 BGR ndarray 或 None（主程序的取帧，本模块不自己截图）
        click(x, y)       -> 主程序的点击（必须走主程序输入后端，双机才有效）
        log(msg)          -> 日志回调（已带 "[重连]" 前缀，主程序可再加 emoji/时间戳）
        should_stop()     -> 返回 True 时立刻中止
        sleep(sec)        -> 注入 sleep，方便自测把 90 秒压成 0 秒
        server_img        -> 「服务器」这一步用哪张模板（默认 server_5.png = 5.小白兔）
        step_order        -> 覆盖步骤顺序（默认 BASE_STEP_ORDER，服务器步骤用 server_img）
        threshold         -> 模板匹配阈值（默认 0.7）
        play_path_fn      -> 重登路径兜底用的回放函数（签名见 play_path）；
                             传 None 表示不做兜底
        path_io           -> 兜底回放要用的按键接口 {"key_down": fn, "key_up": fn}
                             （必须由主程序注入，走主程序输入后端）
        blind_clicks      -> 每步盲点坐标表 {"连接": (x, y)}；与默认表合并，用户填的优先。
                             ★ 盲点只是**保险**（模板真匹配不上时才用），坐标是绝对客户区
                               像素，换分辨率/窗口尺寸要重新校准，见 BLIND_CLICKS 注释。
        channel           -> 「频道」这一步要进第几个频道（1~20，界面「重连频道」下拉框）。
                             默认 DEFAULT_CHANNEL=19（= BL 的 5.png 打的那一格）。
                             这一步走**坐标法**（find_channel_grid 定位网格 + 算格中心），
                             不做模板匹配、不做盲点；网格没检测全就跳过并记日志。
        auto_entry        -> True 时，run() 先在当前帧上判断"画面已经处在哪一步"，
                             然后**从那一步开始**，跳过它之前的所有步骤。
                             判定顺序 = 从最后一步往前找，第一个命中的就是当前所在步骤；
                             一个都没命中 -> 保持原行为（从第 1 步掉线弹窗开始）并记日志。
                             ★ 用途：「测试重连一次」在**没真掉线**时也能把后面几步
                               （连接/服务器/频道/到选择的世界去/开始游戏）真跑一遍 ——
                               掉线弹窗只有真掉线才弹、极难复现，而连接页/频道页每次开游戏都在。
                             ★ 正式流程也开着它：真掉线时弹窗还在，仍然从第 1 步开始（行为不变）；
                               弹窗已被点掉/没弹出来时会自动从后面的步骤接上，比原来更稳。
    """
    # 自动识别入口用的"探针"： (探针, 步骤表里的标签)。
    #   "__grid__"   = 频道页（负载条网格能完整定位，坐标法）
    #   "__server__" = 服务器页（能看到任意一个区服按钮）
    #   "1.png"      = 掉线弹窗（它代表"还没有任何按钮可点，必须从第 1 步开始翻页"，
    #                  所以命中它时**不跳过任何步骤**）
    # run() 会**从步骤表最后一步往前**逐个检查，第一个命中的就是当前所在步骤。
    AUTO_ENTRY_PROBES = (
        ("7.png", "开始游戏"),
        ("6.png", "到选择的世界去"),
        ("__grid__", "频道"),
        ("__server__", "服务器"),
        ("3.png", "连接"),
        ("1.png", "确定"),
    )

    def __init__(self, grab, click, log=None, should_stop=None, sleep=time.sleep,
                 server_img=None, step_order=None, threshold=MATCH_THRESHOLD,
                 play_path_fn=None, path_io=None, blind_clicks=None,
                 max_step_retries=MAX_STEP_RETRIES, log_cooldown=15.0,
                 channel=DEFAULT_CHANNEL, auto_entry=False,
                 channel_default_click=False, verify_clicks=0,
                 auto_entry_best=False,
                 verify_thr=HOVER_VERIFY_THR, remember_click=True, move=None,
                 key=None):
        self._grab = grab
        self._click_raw = click
        # ★ 2026-10-12：可选的"鼠标只移动"通道（匹配前把光标挪到最右下角用）。
        #   没注入就退化成老行为（不挪），对已有调用方/回归测试零影响。
        self._move_rel = move
        # ★★★ 2026-10-13（用户要求）：可选的"按键"通道，给"找不到模板时的兜底"用
        #   （ESC -> 等 0.8 秒 -> 回车 = 回到登录/连接界面）。没注入就跳过兜底。
        self._key_raw = key
        self._fallback_used = 0
        self._last_park_t = 0.0
        # ★ 2026-10-04：核对循环（默认 0 = 老行为，回归测试不受影响）
        try:
            self._verify_clicks = max(0, int(verify_clicks))
        except Exception:
            self._verify_clicks = 0
        try:
            self._verify_thr = float(verify_thr)
        except Exception:
            self._verify_thr = HOVER_VERIFY_THR
        self._remember_click = bool(remember_click)
        self._last_hit = {}      # {标签: (cx, cy, 分数, 时间)} 供模板失配时复用坐标
        self._log_cb = log
        self._should_stop = should_stop
        self._sleep = sleep if sleep is not None else time.sleep
        self.server_img = _norm_server_img(server_img)
        self.channel = _norm_channel(channel)
        self.auto_entry = bool(auto_entry)
        # ★★★ 2026-10-13（用户要求·测试重连专用）：先取模板得分**最高**的那一步当"当前步骤"，
        #   然后从**它的下一步**开始跑（不看阈值）。
        self.auto_entry_best = bool(auto_entry_best)
        # ★ 2026-10-01（用户要求：选频道要可靠、不要瞎点）：
        #   第 3 级兜底 = 连 5.png 都没命中时也按实测坐标点一下 —— 任何画面都会点，
        #   实测在登录页上正好点在 (753,527)。BL 原版没有这一级（只在 5.png 命中时点）。
        #   默认关掉：不点、跳过这一步并在日志里说清楚。
        self.channel_default_click = bool(channel_default_click)
        self.entry_label = ""         # 本次 run() 自动识别到的入口步骤名（没识别到则空）
        try:
            self.threshold = float(threshold)
        except Exception:
            self.threshold = MATCH_THRESHOLD
        try:
            self.max_step_retries = max(1, int(max_step_retries))
        except Exception:
            self.max_step_retries = MAX_STEP_RETRIES
        self._play_path_fn = play_path_fn
        self.path_io = dict(path_io) if isinstance(path_io, dict) else None
        self.blind_clicks = merge_blind_clicks(blind_clicks)
        self.blind_used = []          # 本次 run() 盲点过的步骤名（便于自测/排查）
        self._log_cooldown = float(log_cooldown or 15.0)
        self._step_order_override = step_order
        self.step_order = _resolve_step_order(self.server_img, step_order)
        self.last_click_seq = []      # 本次 run() 里点过的坐标，便于自测/排查
        self.last_reason = ""         # 上次失败原因（中文）
        self.last_used_path_fallback = False   # 本次 run() 有没有用过重登路径兜底
        self._log_times = {}          # 同一原因 15 秒内只记一次

    def set_server_img(self, server_img):
        """换区服模板（界面上改了下拉框就调它，立即生效，不用重启）。"""
        self.server_img = _norm_server_img(server_img)
        base = self._step_order_override if self._step_order_override is not None else BASE_STEP_ORDER
        self.step_order = _resolve_step_order(self.server_img, base)
        return self.server_img

    def set_threshold(self, threshold):
        try:
            self.threshold = float(threshold)
        except Exception:
            pass
        return self.threshold

    def threshold_for(self, label):
        """这一步用哪个阈值。

        ★「服务器」单独提到 0.85：5 个区服按钮**同屏同时可见**，而
          server_4.png 与 server_5.png 互匹配能到 0.7398 —— 用 0.7 有跨区服误点的风险。
          其它步骤保持 0.7（6.png 实测只有 0.832，全局提到 0.85 会漏匹配）。
        """
        try:
            if str(label) == "服务器":
                return max(float(self.threshold), SERVER_MATCH_THRESHOLD)
        except Exception:
            pass
        return self.threshold

    def _note_bad_scale(self, scale=None):
        """尺度离谱（画面来源尺寸异常）时只警告一次。"""
        self._log_once("bad_scale",
                       "⚠️ 画面尺寸异常（匹配尺度 %s 超出 %.1f~%.1f），本次跳过模板匹配；"
                       "请检查画面来源的分辨率设置"
                       % (("%.2f" % scale) if scale else "未知",
                          MIN_MATCH_SCALE, MAX_MATCH_SCALE),
                       self._log_cooldown)

    # ---------------- 基础工具 ----------------
    def _log(self, msg):
        """统一日志出口：自动补 "[重连]" 前缀（步骤级日志由 self.log() 再补一次）。"""
        if self._log_cb is None:
            return
        try:
            s = str(msg)
            if not s.startswith("[重连]"):
                s = "[重连] " + s
            self._log_cb(s)
        except Exception:
            pass

    @staticmethod
    def log(msg):
        """步骤级日志（中文，前缀 [重连]）—— Reconnector.run 内部用。"""
        try:
            print(str(msg))
        except Exception:
            pass

    def _stop_requested(self):
        if self._should_stop is None:
            return False
        try:
            return bool(self._should_stop())
        except Exception:
            return False

    def _nap(self, lo, hi=None):
        """区间随机 sleep（注入的 sleep，自测时可替换成空操作）。"""
        try:
            if hi is None:
                sec = float(lo)
            else:
                sec = random.uniform(float(lo), float(hi))
        except Exception:
            sec = 0.0
        if sec <= 0:
            return
        try:
            self._sleep(sec)
        except Exception:
            pass

    def _log_once(self, key, msg, cooldown=None):
        """同一原因在 cooldown 秒内只记一次（默认 15 秒），避免刷屏。"""
        cd = self._log_cooldown if cooldown is None else float(cooldown)
        now = time.monotonic()
        try:
            last = self._log_times.get(key)
            if last is not None and (now - last) < cd:
                return
            if len(self._log_times) > 200:
                for k in [k for k, v in self._log_times.items() if now - v > 300.0]:
                    self._log_times.pop(k, None)
            self._log_times[key] = now
        except Exception:
            pass
        self._log(msg)

    @staticmethod
    def frame_looks_blank(frame):
        """这一帧是不是"全黑 / 纯色"（登录页防截屏的典型特征）。

        判据（任一成立就算）：
          · 平均亮度 < 8   —— 几乎全黑
          · 灰度标准差 < 2.5 —— 纯色（全黑/全白/单色块都算）
        """
        if frame is None or np is None or cv2 is None:
            return False
        try:
            if getattr(frame, "ndim", 0) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            mean = float(gray.mean())
            std = float(gray.std())
            return (mean < 8.0) or (std < 2.5)
        except Exception:
            return False

    def _note_blank_frame(self):
        """抓帧后检查是否全黑，只记一条警告（15 秒冷却），不影响重试/回退流程。

        ★ 旧文案写的是"可能是登录页防截屏"——**已被真机实测证伪**（「连接」页 1:1 匹配
          分数 1.0000，没有任何防截屏）。全黑帧的真实原因按可能性排：
          窗口不在前台 / 被别的窗口遮挡 / 取帧通道异常 / 客户端还没渲染完。
        """
        self._log_once(
            "blank_frame",
            "⚠️ 当前画面全黑/纯色（多半是游戏窗口不在前台、被其它窗口遮挡或取帧通道异常），"
            "模板匹配不可靠，继续按重试/回退流程走；如多次失败可依赖重登路径兜底",
            self._log_cooldown)

    def _park_mouse(self, force=False):
        """把鼠标挪到屏幕最右下角 —— 免得光标压住按钮、hover 让按钮变形导致模板失配。

        ★ 2026-10-12（用户实测问题）：这是"点了没点动、然后一直匹配不到"的根因。
          每次抓帧匹配前都挪一次（有 PARK_MIN_INTERVAL 节流，不会太频繁）。
          没注入 move 回调时什么都不做（老行为）。
        """
        if self._move_rel is None:
            return
        now = time.monotonic()
        if not force and (now - float(getattr(self, "_last_park_t", 0.0))) < PARK_MIN_INTERVAL:
            return
        self._last_park_t = now
        try:
            self._move_rel(int(PARK_DX), int(PARK_DY))
        except Exception:
            return
        self._nap(PARK_SETTLE)

    def _grab_frame(self):
        # ★ 匹配前先挪开鼠标（见 _park_mouse 注释）；抓帧/匹配一律走这里，覆盖全部判据
        try:
            self._park_mouse()
        except Exception:
            pass
        try:
            f = self._grab()
        except Exception:
            return None
        return f

    def _find_frame(self, name, thr=None, label=None):
        """取一帧并在整帧里匹配模板。返回 (result, frame)。

        返回的坐标已经是**原生客户区坐标**（见 find_in_image）。
        匹配是"多尺度取最优"（至少试 1.0 与 帧宽/1920 两个候选），
        胜出尺度与分数会经 log 回调打出来，方便排查。
        """
        frame = self._grab_frame()
        if frame is None:
            return None, None
        if self.frame_looks_blank(frame):
            self._note_blank_frame()
        if thr is None and label is not None:
            thr = self.threshold_for(label)
        if thr is None:
            thr = self.threshold
        # 尺度离谱（画面来源尺寸异常）就别硬匹配了，只警告一次
        if not candidate_match_scales(frame):
            try:
                _s = int(frame.shape[1]) / float(RECONNECT_TEMPLATE_NATIVE_W)
            except Exception:
                _s = None
            self._note_bad_scale(_s)
            return None, frame
        return find_on_frame(frame, name, thr, log=self._log), frame

    def _click_at(self, x, y, delay_lo, delay_hi):
        """点击 + 点击后等待。坐标是原生客户区坐标，主程序输入后端直接吃。"""
        try:
            self._click_raw(int(x), int(y))
        except Exception as e:
            self._log("⚠️ 点击(%s,%s)失败: %r" % (int(x), int(y), e))
        try:
            self.last_click_seq.append((int(x), int(y)))
        except Exception:
            pass
        self._nap(delay_lo, delay_hi)

    # ---------------- 单步 ----------------
    def _enter_step(self, idx):
        self._log("第 %d/%d 步：查找 [%s]（阈值 %.2f）"
                  % (idx + 1, len(self.step_order), self.step_order[idx][1],
                     self.threshold_for(self.step_order[idx][1])))

    # ---------------- 「频道」这一步：坐标法 + 登录优先的降级 ----------------
    def _anchor_xy_from_frame(self, frame):
        """尽力拿一个面板锚点（6.png「到选择的世界去」的中心），拿不到返回 None。

        ★ 注意：6.png 在这一步**只是几何锚点**（它就在频道面板正上方），
          不是"用来认频道"的模板 —— 认频道永远是算出来的。
        """
        try:
            r = find_on_frame(frame, CHANNEL_ANCHOR_IMG, self.threshold)
            if r is not None:
                return int(r[0]), int(r[1])
        except Exception:
            pass
        return None

    def _do_channel_step(self, idx, label):
        """「频道」步骤：三级降级定位 -> 点击。

        ★★ 产品取舍（用户明确要求，**登录优先**）★★
           "哪怕乱进一个频道也要登录上去" —— 进错频道可以接受，卡在登录界面不可接受。
           所以本函数**永不返回 False**：三级全部失败/异常也照样返回 True，
           让 run() 继续走下一步（6.png 到选择的世界去 → 7.png 开始游戏）。

        三级（前一级做不到就退下一级）：
          第 1 级：检测到完整频道网格 -> 按 reconnect_channel 算格中心，**精确**点击。
          第 2 级：网格检测失败 -> 用 5.png（= 频道19 的整格模板）模板匹配，>=0.7 就点它的中心。
                   ★ 5.png 对"认出是几号频道"不可靠（实测 12 处 >=0.85），
                     但用来定位"频道19 在哪一格"的 top-1 是对的（实测 0.9558 @ (747,511)）。
          第 3 级：连 5.png 也匹配不到 -> 点实测的频道19 默认坐标，
                   并按客户区尺寸做**居中补偿**：x = 752+(帧宽-1366)/2，y = 511+(帧高-768)/2。
        """
        frame = None
        try:
            frame = self._grab_frame()
        except Exception:
            frame = None
        if frame is None:
            self._log("⚠️ [%s] 取不到画面：三级定位都无法进行；按「登录优先」直接进入下一步"
                      % label)
            return True

        # ---------- 第 1 级：几何网格 ----------
        grid = None
        try:
            grid = find_channel_grid(frame)
        except Exception as e:
            self._log("⚠️ [%s] 频道网格检测异常：%r（降级到第 2 级）" % (label, e))
            grid = None

        if grid and int(grid.get("cols") or 0) >= CHANNEL_GRID_COLS \
                and int(grid.get("rows") or 0) >= 3:
            # ★ 2026-10-01：不再强制 20 格完整 —— 真机上光标常压住一根负载条（19/20），
            #   强制完整会让选频道直接失效。缺的格子由 channel_slot_center 按规整间距补出。
            pos, rc_idx = channel_slot_center(grid, self.channel)
            if pos is not None:
                x, y = pos
                self._log("第 %d/%d 步 [%s]：检测到频道网格 %dx%d（共 %d 格，最弱峰 %.3f），"
                          "目标频道%d -> 第%d行第%d列 -> 原生客户区 (%d,%d) → 点击"
                          % (idx + 1, len(self.step_order), label,
                             grid["cols"], grid["rows"], grid["cells"],
                             grid["score_min"], self.channel,
                             rc_idx[0] + 1, rc_idx[1] + 1, x, y))
                self._click_at(x, y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
                return True
            self._log("⚠️ [%s] 网格检测到了（%dx%d、%d 格）但算不出频道%d的格子"
                      "（该频道号超出实际格数）；降级到第 2 级"
                      % (label, grid["cols"], grid["rows"], grid["cells"], self.channel))
        else:
            why = (grid or {}).get("reason") or "未检测到负载条网格"
            self._log("⚠️ [%s] 未检测到完整频道网格（%s）；降级到第 2 级" % (label, why))

        # ---------- 第 2 级：5.png（频道19 整格）模板定位 ----------
        try:
            r5 = find_on_frame(frame, CHANNEL_IMG, MATCH_THRESHOLD)
        except Exception as e:
            self._log("⚠️ [%s] 频道19 模板匹配异常：%r（降级到第 3 级）" % (label, e))
            r5 = None
        if r5 is not None:
            # ★★★ 2026-10-13（用户实测 bug：选了 10 频道却连到 19 频道）：
            #   5.png 是**频道19 那一格**的整格模板 —— 它匹配到的位置天生就是"19 在哪"。
            #   原来直接点它 = **永远进 19 频道，跟你选几号无关**。
            #   现在：拿它当**锚点**，按同一个面板几何（4 列 x 5 行、列距 93、行距 31）
            #   平移到**目标频道**的格中心再点；目标就是 19 时偏移为 0，行为不变。
            _i19 = max(0, 19 - 1)
            _c19, _r19 = _i19 % max(1, CHANNEL_GRID_COLS), _i19 // max(1, CHANNEL_GRID_COLS)
            _it = max(0, _norm_channel(self.channel) - 1)
            _ct, _rt = _it % max(1, CHANNEL_GRID_COLS), _it // max(1, CHANNEL_GRID_COLS)
            x = int(round(r5[0] + (_ct - _c19) * CHANNEL_DEFAULT_COL_STEP))
            y = int(round(r5[1] + (_rt - _r19) * CHANNEL_DEFAULT_ROW_STEP))
            self._log("⚠️ [%s] 未检测到频道网格，用「频道19」模板定位（分数=%.4f），"
                      "再按面板几何平移到**目标频道%d** -> (%d,%d) 点击"
                      % (label, r5[2], _norm_channel(self.channel), x, y))
            self._click_at(x, y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
            return True

        # ---------- 第 3 级：实测频道19 默认坐标 + 居中补偿 ----------
        return self._do_channel_fallback(label, frame, grid)

    def _do_channel_fallback(self, label, frame, grid=None):
        """第 3 级降级：连 5.png 都匹配不到时，按**实测的频道19默认坐标**点一次。

        坐标来源（真机实测，客户区 1366x768）：
          频道19 = 第 4 行第 2 列 -> 负载条中心 (752, 519) -> 格中心 (752, 511)。
        居中补偿的依据（已实测复核）：
          这个客户端把 1920x1080 的 UI **原样 1:1、且整体居中**渲染进客户区 ——
          本帧（1366x768）实测频道网格水平中心 x ≈ 705.5，而帧中心 x = 683，
          即"网格中心 ≈ 帧中心"成立；垂直方向网格中心 y ≈ 457 也不随窗口高度漂移。
          所以客户区尺寸变了就按 x += (帧宽-1366)/2、y += (帧高-768)/2 平移即可。
          （★ 如果以后发现不是居中而是别的锚定方式，按实测改这两个数。）
        兜底兜底：连帧尺寸都不可用时，仍然要在网格区域里点一次；实在不行就点帧中下部。
        返回 True（已推进）。
        """
        if not bool(getattr(self, "channel_default_click", False)):
            self._log("⚠️ [%s] 频道网格与「频道19」模板都没命中 —— 无法确认这是频道页，"
                      "本次**不点击**并跳过（避免瞎点）；要恢复默认坐标兜底："
                      "config.json 设 channel_default_click=true" % label)
            return True

        x = y = None
        try:
            fh, fw = int(frame.shape[0]), int(frame.shape[1])
        except Exception:
            fh = fw = 0
        if fw > 100 and fh > 100:
            # ★★★ 2026-10-13（同一个 bug 的第 3 级）：原来写死 CHANNEL_19_DEFAULT_XY，
            #   等于"兜底也永远进 19 频道"。现在按面板几何算**目标频道**的格中心，
            #   再做居中补偿（这个客户端把 UI 1:1 居中渲染，已实测复核）。
            _bx, _by = channel_cell_center(self.channel, CHANNEL_DEFAULT_GRID_ORIGIN)
            x = int(round(_bx + (fw - CHANNEL_19_REF_W) / 2.0))
            y = int(round(_by + (fh - CHANNEL_19_REF_H) / 2.0))
            # 保证落在网格区域内（正常情况本来就在里面，这是防呆）
            try:
                anchor = self._anchor_xy_from_frame(frame)
                rect = channel_grid_rect(grid=grid, frame=frame, anchor_xy=anchor)
                if rect is not None:
                    lo_x, hi_x = min(rect[0], rect[2]), max(rect[0], rect[2])
                    lo_y, hi_y = min(rect[1], rect[3]), max(rect[1], rect[3])
                    x = min(max(x, lo_x + 1), hi_x - 1)
                    y = min(max(y, lo_y + 1), hi_y - 1)
            except Exception:
                pass
            self._log("⚠️ [%s] 连频道19模板也没匹配到，按面板几何算**目标频道%d**的格中心"
                      "点一次 (%d,%d)（帧 %dx%d，已按居中补偿 x+(%d-1366)/2、y+(%d-768)/2）"
                      % (label, _norm_channel(self.channel), x, y, fw, fh, fw, fh))
        if x is None or y is None:
            if fw > 100 and fh > 100:
                x, y = int(fw * 0.55), int(fh * 0.665)
                self._log("⚠️ [%s] 帧尺寸异常，按帧比例尽力点一次 (%d,%d)"
                          "（登录优先，可能进错频道）" % (label, x, y))
            else:
                self._log("⚠️ [%s] 帧尺寸不可用，这一步无法点击；按「登录优先」继续下一步"
                          % label)
                return True
        self._click_at(int(x), int(y), CLICK_WAIT_MIN, CLICK_WAIT_MAX)
        return True

    # ---------------- 页面核对 / 识别（2026-10-04 新增） ----------------
    def page_verify_templates(self, label):
        """这一步所在页面的"核对模板"（大模板，抗鼠标 hover）。"""
        try:
            return tuple(PAGE_VERIFY.get(str(label), ()) or ())
        except Exception:
            return ()

    def page_still_there(self, label, frame=None):
        """当前画面是否还停在这一步所在的页面。返回 (bool, 最高分, 命中模板名)。"""
        names = self.page_verify_templates(label)
        if not names:
            return (False, 0.0, None)
        if frame is None:
            frame = self._grab_frame()
        if frame is None:
            return (False, 0.0, None)
        best_v, best_n = 0.0, None
        for n in names:
            if load_template(n) is None:
                continue
            try:
                # ★ 用 thr=0 取**最佳分数**（不被点击阈值抹成 0）：这样日志里能看到真实数值，
                #   由本函数自己拿 _verify_thr 判定"还在不在这一页"。
                r = find_on_frame(frame, n, 0.0)
            except Exception:
                r = None
            if r is not None:
                v = float(r[2])
                if v > best_v:
                    best_v, best_n = v, n
        return (best_v >= self._verify_thr, best_v, best_n)

    def identify_page(self, frame=None):
        """扫描**所有**已知模板，回答"现在处于哪一步"。

        返回 (label, 模板名, 分数, 全部分数)。label 为 None 表示都不像（过场/黑屏）。
        """
        if frame is None:
            frame = self._grab_frame()
        if frame is None:
            return (None, None, 0.0, {})
        cands = []
        for n, lb in self.step_order:
            if n:
                cands.append((n, lb))
        for n, lb in ((POPUP_IMG, "掉线弹窗"), (INGAME_IMG, "游戏内")):
            if all(x[0] != n for x in cands):
                cands.append((n, lb))
        best_lb, best_n, best_v, scores = None, None, 0.0, {}
        for n, lb in cands:
            if load_template(n) is None:
                continue
            try:
                r = find_on_frame(frame, n, 0.0)      # 取真实分数（见 page_still_there 注释）
            except Exception:
                r = None
            v = float(r[2]) if r is not None else 0.0
            scores[lb] = v
            if v > best_v:
                best_lb, best_n, best_v = lb, n, v
        return (best_lb, best_n, best_v, scores)

    def _identify_step_index(self, frame=None):
        """全模板扫描 -> (当前步骤下标 或 None, 全部分数表)。

        ★★ 2026-10-12（用户实测"卡在服务器、其实画面还停在掉线弹窗"）：
          旧实现有两个硬伤：
            ① 只认 step_order 里的标签，而**掉线弹窗（1.png）根本不在 step_order 里**
               （步骤标签是 确定/连接/服务器/频道/到选择的世界去/开始游戏），
               所以弹窗还在时这里恒返回 None -> 明明在弹窗上，却死磕当前步骤到中止；
            ② 调用方只允许"往前跳"（_jid > idx），往后跳（服务器 -> 弹窗）永远救不回来。
          现在：掉线弹窗 -> 第 0 步（先点「确定」），游戏内 -> 全部完成，其余按标签映射；
          同时把**全部模板分数**返回给调用方打日志（用户要求"全模板匹配，看卡在哪一步"）。
        """
        scores = {}
        # ★ 先把帧拿到手（后面除了识别，还要用它判断"画面上有没有频道网格"这个安全阀）
        if frame is None:
            try:
                frame = self._grab_frame()
            except Exception:
                frame = None
        try:
            lb, _n, v, scores = self.identify_page(frame)
            if not isinstance(scores, dict):
                scores = {}
        except Exception:
            return None, scores
        try:
            self._last_scores = dict(scores)
        except Exception:
            pass
        if lb is None or v < self._verify_thr:
            return None, scores
        if lb == "游戏内":
            return len(self.step_order), scores      # 已经进游戏 = 全部步骤都算完成
        if lb == "掉线弹窗":
            return 0, scores                          # 弹窗还在 -> 必须从第 1 步「确定」开始
        # ★ 安全阀（沿用 detect_entry 的实测结论）：区服那排大按钮在**服务器页之后的
        #   每一页**都还看得见（频道页上 server_* 甚至 1.0000 > 5.png 的 0.9558），
        #   所以"最高分 = 服务器"但画面上已经有频道网格时，真实所在是「频道」——
        #   否则会跑去再点一次区服按钮（轻则白点一下，重则有换区风险）。
        if lb == "服务器":
            try:
                _g = find_channel_grid(frame)
                if (_g and int(_g.get("cols") or 0) >= CHANNEL_GRID_COLS
                        and int(_g.get("rows") or 0) >= 3):
                    lb = "频道"
            except Exception:
                pass
        for i, (_n2, lb2) in enumerate(self.step_order):
            if lb2 == lb:
                return i, scores
        return None, scores

    def _log_scores(self, scores, note=""):
        """把"全模板扫描"的分数打出来（用户要求：看看到底卡在哪一步）。"""
        try:
            items = sorted(scores.items(), key=lambda kv: -float(kv[1]))
            txt = "  ".join("%s=%.2f" % (k, float(v)) for k, v in items)
        except Exception:
            return
        self._log_once("fullscan", "🔎 全模板扫描%s：%s" % (note, txt), 6.0)

    def _remember_hit(self, label, cx, cy, score):
        """记下这一刻按钮在哪 —— 鼠标压上去后模板会失配，但按钮位置不变。"""
        if not self._remember_click:
            return
        try:
            self._last_hit[str(label)] = (int(cx), int(cy), float(score), time.monotonic())
        except Exception:
            pass

    def _recall_hit(self, label):
        """取回上次记住的按钮坐标；过期/没有则返回 None。"""
        try:
            v = self._last_hit.get(str(label))
        except Exception:
            return None
        if not v:
            return None
        cx, cy, score, t = v
        try:
            if time.monotonic() - float(t) > REMEMBER_HIT_TTL:
                return None
        except Exception:
            return None
        return (int(cx), int(cy), float(score))

    def _verify_step_done(self, idx, name, label):
        """点击之后核对：这一步所在页面**是否已经离开**。True = 点动了。"""
        still, v, n = self.page_still_there(label)
        if still:
            self._log("🔍 [%s] 核对：画面仍停在『%s』页（%s=%.2f >= %.2f）→ 判定没有点动"
                      % (label, label, n, v, self._verify_thr))
            return False
        self._log("✅ [%s] 核对：已离开『%s』页（%s=%.2f < %.2f）→ 这一步真的完成了"
                  % (label, label, (n or "-"), v, self._verify_thr))
        return True

    def _click_remembered(self, label):
        """用上次记住的坐标点一次（模板失配时的补救）。返回 True 表示点了。"""
        hit = self._recall_hit(label)
        if hit is None:
            return False
        cx, cy, score = hit
        self._log("🎯 [%s] 模板失配（鼠标压上去按钮变样），改用**上次记住的按钮位置** (%d,%d) 再点一次"
                  % (label, cx, cy))
        self._click_at(cx, cy, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
        return True

    def _try_step(self, idx):
        """尝试执行第 idx 步。返回 True=已点中并推进，False=没找到。

        ★ 「频道」这一步是特例：它没有模板（step_order 里模板位是 None），
          由 _do_channel_step 走坐标法；那一步**永远返回 True**（登录优先，
          检测不到网格也会在网格区域尽力点一次然后往下走），见该函数注释。
        """
        name, label = self.step_order[idx]
        if name is None and str(label) == "频道":
            return self._do_channel_step(idx, label)
        # ★★★ 2026-10-13（用户方案·更聪明，也治住了客户那个死循环）：
        #   **「确定」这一步直接点固定坐标**，不再去找"确定"按钮的模板。
        #   为什么必须这样：按钮模板会因为**鼠标压上去变成 hover 样式**而失配
        #   （客户日志原话：模板失配（鼠标压上去按钮变样）），于是变成
        #   "弹窗匹配到了、点击也发了、核对却说没点动"的死循环，90 秒耗尽。
        #   而掉线弹窗的位置是固定的（登录 UI 固定像素 1:1 渲染，客户区坐标不变），
        #   所以只要**弹窗命中**（PAGE_VERIFY["确定"] = 1.png/8.png），就直接点固定坐标。
        if str(label) == "确定":
            _bx = self.blind_xy("确定")
            if _bx is not None:
                try:
                    # 与 _verify_step_done 同一调用方式（不传帧，函数自己抓一帧）
                    _st, _v, _n = self.page_still_there(label)
                except Exception:
                    _st, _v, _n = (False, 0.0, None)
                if _st:
                    _x, _y = int(_bx[0]), int(_bx[1])
                    self._log("✅ [%s] 掉线弹窗已命中（%s=%.2f >= %.2f）→ **直接点「确定」"
                              "固定坐标** (%d,%d)，不找按钮模板"
                              % (label, _n, _v, self._verify_thr, _x, _y))
                    self._click_at(_x, _y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
                    if self._verify_clicks > 0:
                        for _try in range(self._verify_clicks):
                            if self._verify_step_done(idx, name, label):
                                return True
                            self._log("🔁 [%s] 第 %d 次没点动，再点一次固定坐标 (%d,%d)"
                                      % (label, _try + 1, _x, _y))
                            self._click_at(_x, _y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
                        _st2, _v2, _n2 = self.page_still_there(label)
                        if _st2:
                            self._log("⚠️ [%s] 固定坐标点了 %d 次，画面仍停在『%s』页"
                                      "（%s=%.2f）→ 判定没点动，原地重试这一步"
                                      % (label, self._verify_clicks, label, _n2, _v2))
                            return False
                    return True
        thr = self.threshold_for(label)
        res, frame = self._find_frame(name, thr=thr, label=label)
        # ★★ 2026-10-04（用户实测问题②）：模板失配但**画面还停在这一页**时，
        #   说明按钮还在、只是被鼠标 hover 改了样 -> 用记住的坐标点它，而不是干等重试。
        if res is None and self._verify_clicks > 0:
            try:
                still, pv, pn = self.page_still_there(label, frame)
            except Exception:
                still, pv, pn = (False, 0.0, None)
            if still and self._click_remembered(label):
                self._log("✅ [%s] 用记住的位置点击完成（本页仍在：%s=%.2f）" % (label, pn, pv))
                _done = (self._verify_clicks <= 0)
                if self._verify_clicks > 0:
                    for _try in range(self._verify_clicks):
                        if self._verify_step_done(idx, name, label):
                            _done = True
                            break
                        if not self._click_remembered(label):
                            break
                # ★★★ 2026-10-13（用户要求：点了"确定"游戏没变化时要**继续点**，
                #   直到离开这一页或超时，不能假装成功往下走）：核对没过就不算完成。
                if not _done:
                    _st, _v, _n = self.page_still_there(label)
                    if _st:
                        self._log("⚠️ [%s] 用记住的位置点了 %d 次，画面仍停在『%s』页"
                                  "（%s=%.2f）→ 判定没点动，**原地重试这一步**"
                                  "（一直点到离开本页或超时）"
                                  % (label, self._verify_clicks, label, _n, _v))
                        return False
                return True
        if res is None:
            if frame is None:
                self._log("⚠️ 取不到画面（[%s] 步骤拿不到帧）" % label)
            elif all(load_template(_x) is None
                     for _x in (name if isinstance(name, (tuple, list)) else (name,))):
                # ★ 2026-10-13：name 现在可能是"一组候选模板"，全都没有才算缺失
                _nm = "/".join(str(_x) for _x in
                               (name if isinstance(name, (tuple, list)) else (name,)))
                self._log("❌ 模板缺失：reconnect_imgs\\%s（[%s] 步骤无法匹配）" % (_nm, label))
            else:
                self._log("未找到 [%s]（本帧里没有该按钮/文字，阈值 %.2f）" % (label, thr))
            return False
        cx, cy, score = res
        self._remember_hit(label, cx, cy, score)      # ★ 记住按钮位置，供 hover 失配时复用
        self._log("第 %d/%d 步 [%s]：找到，原生客户区位置=(%d,%d) 置信度=%.3f → 点击"
                  "（随后等 %.1f~%.1f 秒）"
                  % (idx + 1, len(self.step_order), label, cx, cy, score,
                     CLICK_WAIT_MIN, CLICK_WAIT_MAX))
        # ★ 跨区服按钮之间分数不低（实测 server_4/server_5 互相 0.7398），
        #   所以分数落在"刚过阈值"这一段时要显式提示，方便用户决定要不要再调阈值。
        if score < LOW_SCORE_WARN:
            self._log("⚠️ [%s] 置信度偏低（%.3f，阈值 %.2f）：已按最高分点击，"
                      "如发现点错，请把阈值调高或重新截图模板"
                      % (label, score, thr))
        self._click_at(cx, cy, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
        # ★★ 2026-10-04 核对循环（用户要求）：点完确认是不是真点到了。
        #   还在同一页 -> 用记住的坐标再点，最多 verify_clicks 次。
        if self._verify_clicks > 0:
            for _try in range(self._verify_clicks):
                if self._verify_step_done(idx, name, label):
                    break
                if _try == 0:
                    self._log("🔁 [%s] 第 %d 次没点动，重试（最多 %d 次）"
                              % (label, _try + 1, self._verify_clicks))
                if not self._click_remembered(label):
                    self._click_at(cx, cy, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
            else:
                # ★★★ 2026-10-13（用户要求）：全部核对都没离开本页 -> **判定没点动**，
                #   返回 False 让 run() 原地重试这一步（会重新找模板并再点一次）——
                #   也就是"点了确定游戏没变化就继续点"，一直到离开本页（比如出现连接页
                #   就继续后面的流程）或者走到超时/失败上限。
                #   以前的写法是照样 return True（假装成功），要靠"弹窗还在就从第 1 步
                #   重来"的跳转机制绕回来，白走一步、日志也误导。
                still, v, n = self.page_still_there(label)
                if still:
                    self._log("⚠️ [%s] 连续核对 %d 次都没离开『%s』页（%s=%.2f）→ "
                              "判定没点动，原地重试这一步（继续点，直到离开本页或超时）"
                              % (label, self._verify_clicks, label, n, v))
                    return False
        return True

    # ---------------- 盲点 ----------------
    def blind_xy(self, label):
        """这一步有没有盲点坐标。有就返回 (x, y)，没有返回 None。"""
        try:
            v = self.blind_clicks.get(str(label))
        except Exception:
            return None
        if not v:
            return None
        try:
            return int(v[0]), int(v[1])
        except Exception:
            return None

    def do_blind_click(self, label):
        """按固定坐标盲点一次。返回 True=点过了，False=这一步没有盲点坐标。

        ★ 盲点只是**保险**：正常情况模板匹配（多尺度取最优）就能命中，
          真机实测「连接」页 1:1 匹配分数 1.0000，根本没有防截屏。
          走到这里说明这一帧模板确实没匹配上（画面异常 / 客户端改版 / 窗口被遮挡）。
        """
        xy = self.blind_xy(label)
        if xy is None:
            return False
        x, y = xy
        self._log("⚠️ [%s] 模板未匹配，使用盲点坐标 (%d,%d)" % (label, x, y))
        self._log_once("blind_calib_%s" % label,
                       "   ↳ 盲点坐标是**绝对客户区坐标**，换分辨率/窗口尺寸/客户端版本就会偏；"
                       "校准方法见 reconnect.py 的 BLIND_CLICKS 注释"
                       "（或直接看下一步日志里模板匹配打出的准确坐标）",
                       self._log_cooldown)
        self._click_at(x, y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
        try:
            self.blind_used.append(str(label))
        except Exception:
            pass
        return True

    def any_server_visible(self, thr=None):
        """画面里能看到任意一个区服按钮吗？（= 已经进到「选择频道/服务器列表」）"""
        try:
            frame = self._grab_frame()
        except Exception:
            return False
        if frame is None:
            return False
        if self.frame_looks_blank(frame):
            self._note_blank_frame()
        if not candidate_match_scales(frame):
            return False
        t = self.threshold_for("服务器") if thr is None else thr
        for name in sorted(SERVER_IMAGES.values()):
            try:
                if find_on_frame(frame, name, t, log=self._log) is not None:
                    return True
            except Exception:
                continue
        return False

    def _note_login_stuck(self):
        """盲点「连接」之后仍然没进服务器列表 —— 只提示，**绝不去输入任何东西**。

        本模块没有任何"输入文本"的能力（键名白名单里没有字母组合/符号映射），
        也永远不会去碰玩家的登录信息：这里只把"该开自动登录"这件事告诉用户，
        然后照常结束本次重连，等下一轮检测。
        """
        self._log("⚠️ [重连] 已点「连接」但未进入服务器列表："
                  "请确认客户端已开启「自动登录/记住登录」")

    # ---------------- 自动识别入口步骤（auto_entry） ----------------
    def _probe_hit(self, frame, probe):
        """当前帧命中这个探针吗？命中返回一句中文说明，没命中返回 None。

        "__grid__"   -> 频道页：负载条网格能**完整**定位（4x5、20 格）
        "__server__" -> 服务器页：任意一个 server_N.png 能匹配上
        其它         -> 直接当模板名做多尺度匹配（find_on_frame）
        任何异常都当作"没命中"（绝不让识别把 run() 弄崩）。
        """
        try:
            if probe == "__grid__":
                g = find_channel_grid(frame)
                if g and g.get("complete"):
                    return ("频道面板网格 %dx%d（共 %d 格）"
                            % (g["cols"], g["rows"], g["cells"]))
                return None
            if probe == "__server__":
                for nm in sorted(SERVER_IMAGES.values()):
                    r = find_on_frame(frame, nm, self.threshold_for("服务器"))
                    if r is not None:
                        return "区服按钮 %s（分数 %.3f）" % (nm, r[2])
                return None
            r = find_on_frame(frame, probe, self.threshold)
            if r is not None:
                return "模板 %s（分数 %.3f）" % (probe, r[2])
            return None
        except Exception:
            return None

    def detect_entry(self, frame=None):
        """判断"当前画面处于哪一步"。返回 (步骤下标, 步骤名) 或 (None, "")。

        规则：**取"最早"命中的那一步**（不是最后一步，也不是步骤表里的顺序）。
          按 AUTO_ENTRY_FLOW_ORDER（真实游戏流程：连接→服务器→频道→到选择的世界去→
          开始游戏→掉线弹窗）从早到晚问一遍，第一个命中的就是当前所在步骤。
          真机实测依据（素材在 E:\\deepseek\\_rc_diag\\frames\\，每一步都抓帧校验过）：
            · 频道页 step2_channel.png：`5.png`(0.9558) 与 `6.png`(0.8475) **同屏**
              —— 频道面板上本身就有「到选择的世界去」按钮；
            · 服务器页之后**每一页**都还能看到 `server_*.png`（各 1.0000）
              与 `5.png`(0.9558)、`6.png`(0.8475) **同屏**。
          如果按"最后一步"取，频道页会被判成「到选择的世界去」-> **跳过选频道**，
          用户设的 reconnect_channel 就不生效了。
          按"最早命中"取则：连接页 -> 「连接」、服务器页 -> 「服务器」、
          频道页 -> 「频道」（先选频道再往下走，正确）、角色页 -> 「开始游戏」、
          掉线弹窗在 -> 掉线弹窗那一步（不跳过任何步骤）。
        一个都没命中 -> (None, "")，调用方回退成"从第 1 步开始"。
        """
        if frame is None:
            try:
                frame = self._grab_frame()
            except Exception:
                frame = None
        if frame is None:
            return None, ""
        labels = [lb for _n, lb in self.step_order]
        # ★ "已经到了选择频道面板及之后"的信号。
        #   用**宽松**判据（4 列、>=3 行）表示"这就是频道那一页"，
        #   而不是用"完整 20 格"—— 因为真机上鼠标光标会压在某一根负载条上
        #   （实测 step1_server.png 里光标正好盖住频道8那根条，条数从 20 掉到 19），
        #   用严格判据会把页面认错。**严格判据只用于"能不能精确点频道"**（见 _do_channel_step）。
        grid_here = False
        grid_cells = 0
        try:
            _g = find_channel_grid(frame)
            if _g is not None:
                grid_cells = int(_g.get("cells") or 0)
                grid_here = (int(_g.get("cols") or 0) >= CHANNEL_GRID_COLS
                             and int(_g.get("rows") or 0) >= 3)
        except Exception:
            grid_here = False
        # 按**真实流程**排序（不是步骤表顺序：步骤表里"服务器"就在"频道"前面，
        # 但那两个不能直接拿来当流水号用 —— 必须用 AUTO_ENTRY_FLOW_ORDER 的序号）
        def _rank(lb):
            for i, x in enumerate(AUTO_ENTRY_FLOW_ORDER):
                if str(x) == str(lb):
                    return i
            return len(AUTO_ENTRY_FLOW_ORDER)
        for idx in sorted(range(len(labels)), key=lambda i: _rank(labels[i])):
            lb = labels[idx]
            for probe, probe_label in self.AUTO_ENTRY_PROBES:
                if str(probe_label) != str(lb):
                    continue
                # 掉线弹窗（1.png）代表"当前还在弹窗那一屏"：命中它**不能跳过**任何步骤
                # （弹窗还在就必须先点「确定」），所以直接返回 0 = 从第 1 步开始。
                if str(probe) == POPUP_IMG:
                    if self._probe_hit(frame, probe) is not None:
                        return 0, str(lb)
                    continue
                # ★ 「服务器」：那排大区按钮在**服务器页之后的每一页**都还看得见
                #   （实测 step2_channel / step3_world 上 server_1..4 仍是 1.0000），
                #   所以只有当"频道面板还没出现"时才能把它当入口；否则会抢在「频道」
                #   前面把入口判成「服务器」，害得选频道那一步被跳过。
                if str(probe) == "__server__" and grid_here:
                    continue
                # ★ 「到选择的世界去」(6.png) 在频道面板上就有，是**歧义探针**：
                #   · 面板完整（>=20 格）-> 站在频道页，入口应该是「频道」（先选频道再走）；
                #   · 面板不完整     -> 说明已经点掉一个频道、走到"世界选择"那一屏，
                #                       入口就是「到选择的世界去」。
                #   ★ 已知边界：step1_server.png（刚点完「连接」、世界下拉还开着）与
                #     step3_world.png（已选好频道）在画面上几乎完全相同，两者都落在
                #     "不完整"这一支，所以都会被判成「到选择的世界去」。这是可以接受的：
                #     用户原话"哪怕乱进一个频道也要登录上去"，而"到选择的世界去"本来
                #     就是紧跟其后的那一步，不会把人卡在登录界面。
                if str(probe) == CHANNEL_ANCHOR_IMG:
                    if grid_here and grid_cells >= CHANNEL_GRID_CELLS:
                        if str(lb) == "频道":
                            return idx, str(lb)
                        continue
                    if grid_here:
                        if str(lb) == "到选择的世界去":
                            return idx, str(lb)
                        continue
                if self._probe_hit(frame, probe) is not None:
                    return idx, str(lb)
        return None, ""

    def _preselect_channel_if_visible(self):
        """入口在「频道」之后时，只要画面上能看到频道网格，就先把目标频道点掉。

        ★ 为什么需要（2026-10-01，用户要求"选频道必须生效"）：
          "服务器页"和"到选择的世界去页"的模板分数**完全一样**（真实帧实测都是
          server=1.00 / 6.png=0.85），入口识别分不出它们，从服务器页进来会被判成
          「到选择的世界去」，于是选频道那一步被跳过。
          但服务器页上频道面板**已经出现**（负载条 19/20，真机帧实测），
          所以这里补一次"能看到网格就先选频道"，保证 reconnect_channel 一定生效。
        返回 True 表示点过了（或本来就不需要）。
        """
        try:
            if not getattr(self, "auto_entry", False):
                return False
            labels = [lb for _n, lb in self.step_order]
            if "频道" not in labels:
                return False
            frame = self._grab_frame()
            if frame is None:
                return False
            g = find_channel_grid(frame)
            if not g:
                self._log("ℹ️ [重连] 进入前补选频道：画面上看不到频道网格，跳过（不影响后续步骤）")
                return False
            cols = int(g.get("cols") or 0)
            rows = int(g.get("rows") or 0)
            cells = int(g.get("cells") or 0)
            if cols < CHANNEL_GRID_COLS or rows < 3:
                self._log("ℹ️ [重连] 进入前补选频道：网格不完整（%dx%d、%d 格），跳过"
                          % (cols, rows, cells))
                return False
            pos, rc_idx = channel_slot_center(g, self.channel)
            if pos is None:
                self._log("⚠️ [重连] 进入前补选频道：算不出频道%d的格子（网格 %dx%d），跳过"
                          % (self.channel, cols, rows))
                return False
            x, y = int(pos[0]), int(pos[1])
            self._log("🎯 [重连] 进入前补选频道：检测到频道网格 %dx%d（%d 格），"
                      "目标频道%d -> 第%d行第%d列 -> 原生客户区 (%d,%d) → 点击"
                      % (cols, rows, cells, self.channel,
                         rc_idx[0] + 1, rc_idx[1] + 1, x, y))
            self._click_at(x, y, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
            return True
        except Exception as e:
            self._log("⚠️ [重连] 进入前补选频道异常：%r" % (e,))
            return False

    def _resolve_auto_entry(self):
        """run() 开头调用：把"从哪一步开始"定下来并打日志。返回起始下标。"""
        # ★★★ 2026-10-13（用户要求）：**测试重连**先判断"当前画面在哪一步" ——
        #   取模板得分**最高**的那一步（在步骤表里的标签之间比），然后**从下一步**开始。
        #   用户原话："测试重连一遍要先确认当前处于哪一步，再开始，模板哪个最高肯定就处于
        #   哪一步，直接进行对应的下一步就行了。"
        if self.auto_entry_best:
            try:
                _bi, _sc = self._identify_step_index()
                _labels = []
                for _it in self.step_order:
                    try:
                        _labels.append((_it[1], _it))
                    except Exception:
                        pass
                if _sc and _labels:
                    _best, _bs, _bidx = None, -1.0, None
                    for _i, (_lb, _it) in enumerate(_labels):
                        _v = float(_sc.get(_lb) or 0.0)
                        if _v > _bs:
                            _best, _bs, _bidx = _lb, _v, _i
                    self._log_scores(_sc, "（测试重连：判断当前在哪一步）")
                    if _best is not None:
                        _nxt = min(int(_bidx) + 1, len(self.step_order) - 1)
                        self.entry_label = str(self.step_order[_nxt][1])
                        self._log("🔁 [重连·测试] 当前画面最像『%s』(%.3f)，"
                                  "从它的**下一步**『%s』开始（第 %d 步）"
                                  % (_best, _bs, self.entry_label, _nxt + 1))
                        return _nxt
            except Exception as e:
                self._log("⚠️ [重连·测试] 判断当前步骤失败：%r（按完整流程从头走）" % (e,))
        if not self.auto_entry:
            self.entry_label = ""
            return 0
        try:
            idx, label = self.detect_entry()
        except Exception as e:
            self._log("⚠️ [重连] 自动识别入口异常：%r；按完整流程从掉线检测开始" % (e,))
            self.entry_label = ""
            return 0
        if idx is None or idx <= 0:
            if idx == 0:
                self.entry_label = label
                self._log("🔁 [重连] 当前画面命中『%s』（第 1 步），按完整流程从掉线检测开始"
                          % label)
                return 0
            self.entry_label = ""
            self._log("🔁 [重连] 未识别到已在某一步，按完整流程从掉线检测开始"
                      "（会先等掉线弹窗 %s）" % POPUP_IMG)
            return 0
        self.entry_label = label
        self._log("🔁 [重连] 当前画面命中『%s』，从这一步开始（跳过它前面的 %d 步，"
                  "含掉线弹窗检测）" % (label, idx))
        return idx

    # ---------------- 重登路径兜底 ----------------
    def _path_fallback_steps(self):
        """能不能用重登路径兜底：注入了回放接口 + 路径文件里有可用步骤。"""
        if self._play_path_fn is None:
            return None
        try:
            steps = load_path()
        except Exception:
            return None
        return steps or None

    def _run_path_fallback(self, label, steps):
        """某一步连续失败到一半时，用重登路径兜底播一次。

        返回 True  = 兜底播放完成，而且**画面已经不是掉线/登录界面**了
                     （第一步「确定」的模板已找不到）—— 判断路径很可能已经把人带回游戏，
                     调用方直接收工，让主程序去等"回到游戏"。
        返回 False = 兜底没成功（或播完还在登录界面）—— 调用方继续跑步骤机。
        """
        self.last_used_path_fallback = True
        self._log("⚠️ [%s] 连续失败，改用重登路径兜底（共 %d 步；本次重连只兜底一次）"
                  % (label, len(steps)))

        def _click(x, y):
            try:
                self._click_raw(int(x), int(y))
            except Exception as e:
                self._log("⚠️ 兜底点击(%s,%s)失败: %r" % (int(x), int(y), e))
            try:
                self.last_click_seq.append((int(x), int(y)))
            except Exception:
                pass

        pb = getattr(self, "path_io", None)
        kd = ku = None
        if isinstance(pb, dict):
            kd = pb.get("key_down")
            ku = pb.get("key_up")
        try:
            self._play_path_fn(click=_click,
                               key_down=kd or (lambda k: None),
                               key_up=ku or (lambda k: None),
                               log=self._log_cb, should_stop=self._should_stop,
                               steps=steps)
        except Exception as e:
            self._log("❌ 重登路径兜底异常：%r" % (e,))
            return False

        # 兜底完再确认一下：第一步的模板还在不在？
        #   还在   -> 人还停在掉线/登录界面，继续跑步骤机
        #   不在了 -> 很可能已经进游戏，直接交给主程序去等"回到游戏"
        name0, label0 = self.step_order[0]
        res, _f = self._find_frame(name0, label=label0)
        if res is None:
            self._log("✅ 重登路径兜底后已看不到掉线/登录界面，判断已回到游戏")
            return True
        self._log("⚠️ 重登路径兜底后仍在掉线/登录界面，继续跑重连步骤机")
        return False

    # ★★★ 2026-10-13（用户要求）：找不到模板时的兜底 —— 回连接界面重跑
    FALLBACK_MAX = 2          # 一次重连里最多兜底几次（防止死循环）

    def _fallback_to_connect(self):
        """兜底：按一次 ESC -> 等 0.8 秒 -> 按一次回车，回到"连接"界面。

        用户原话："如果找不到模板，加一个兜底机制，启动返回连接界面流程，
        按一次 ESC，延时 0.8，按一次回车，就会回到点连接那一个界面，
        然后开始找连接按钮，从连接按钮这一步重新开始流程。"
        返回 True 表示兜底动作已发出（调用方随后把步骤跳回「连接」）。
        """
        if self._key_raw is None:
            self._log("⚠️ 兜底：没有按键通道，跳过 ESC/回车 返回连接界面")
            return False
        try:
            self._log("🛟 兜底：找不到模板 -> 按 ESC 返回，0.8 秒后按回车，回到连接界面重跑")
            self._key_raw("esc")
            self._nap(0.8, 0.8)
            self._key_raw("enter")
            self._nap(0.8, 1.2)
            return True
        except Exception as e:
            self._log("⚠️ 兜底返回连接界面失败：%r" % (e,))
            return False

    def _index_of_label(self, label):
        """步骤表里某个标签的下标（找不到返回 0 = 从头开始）。"""
        for _i, _it in enumerate(self.step_order):
            try:
                if str(_it[1]) == str(label):
                    return _i
            except Exception:
                continue
        return 0

    def run(self):
        """执行一次完整重连。成功 True；失败/被中止 False。"""
        self.last_click_seq = []
        self.last_reason = ""
        self.last_used_path_fallback = False
        self.blind_used = []
        self._log_times = {}
        if cv2 is None:
            self.last_reason = "缺少 opencv(cv2)，无法做模板匹配"
            self._log("❌ " + self.last_reason)
            return False
        if load_template(POPUP_IMG) is None:
            self._log("⚠️ 提示：reconnect_imgs\\%s 读不到，只影响「是否掉线」的自动判断" % POPUP_IMG)
        # ★ 模板缺失检查：跳过"模板位为 None"的步骤（「频道」那一步是坐标法，本来就没有模板）
        missing = []
        for _n, _l in self.step_order:
            if _n is None:
                continue
            _names = _n if isinstance(_n, (tuple, list)) else (_n,)
            if all(load_template(_x) is None for _x in _names):
                missing.append(_l)
        if missing:
            self._log("❌ 模板缺失：%s（这些步骤会一直找不到并重试到上限）" % (", ".join(missing),))
        self._log("🔁 开始掉线重连流程（共 %d 步，服务器模板=%s，阈值 %.2f，"
                  "单步上限 %d 次，总时长上限 %.0f 秒，盲点表=%s，重登路径兜底=%s）"
                  % (len(self.step_order), self.server_img, self.threshold,
                     self.max_step_retries, MAX_TOTAL_SECONDS,
                     ("有:" + ",".join(sorted(self.blind_clicks.keys())))
                     if self.blind_clicks else "无",
                     "有" if self._path_fallback_steps() else "无"))

        deadline = time.monotonic() + float(MAX_TOTAL_SECONDS)
        retries = [0] * len(self.step_order)
        # ★ 自动识别入口（auto_entry）：先看当前画面已经处在哪一步，从那里开始
        #   （没开 auto_entry 时恒为 0 = 从掉线弹窗那一步开始，与老行为完全一致）
        idx = self._resolve_auto_entry()
        # ★ 2026-10-12：失败时"全模板扫描 -> 跳到正确步骤"的预算与防打摆子记录
        #   （允许往前也允许往后跳；跳转次数有限，且不允许连续两次跳进同一步）
        self._jump_budget = max(4, len(self.step_order))
        self._last_jump_to = None
        # ★ 2026-10-01（用户明确要求：选频道必须生效）：
        #   入口识别在"服务器页"和"到选择的世界去页"之间**无法区分**（两页模板分数完全一样，
        #   真实帧实测：server=1.00、6.png=0.85 两页都相同）。从服务器页进来时会被判成
        #   「到选择的世界去」，于是选频道那一步被跳过 —— 用户设的频道就不生效了。
        #   但实测发现：**服务器页上频道面板已经出现**（负载条 19/20）。所以这里加一步：
        #   只要当前画面能看到接近完整的频道网格，就先把目标频道点掉，再继续后面的步骤。
        #   网格看不见（比如直接进了游戏、或画面异常）就什么都不做。
        try:
            self._preselect_channel_if_visible()
        except Exception as e:
            self._log("⚠️ [重连] 进入前补选频道异常：%r（忽略，继续常规流程）" % (e,))
        fallback_used = False
        fail_budget = self.max_step_retries * len(self.step_order)   # 硬上限，防无限循环
        while idx < len(self.step_order):
            if self._stop_requested():
                self.last_reason = "收到停止信号"
                self._log("⏹️ 收到停止信号，中止本次重连")
                return False
            if time.monotonic() >= deadline:
                self.last_reason = "超过总时长上限 %.0f 秒" % MAX_TOTAL_SECONDS
                self._log("❌ " + self.last_reason + "，本次重连中止（稍后仍会重新检测）")
                return False
            if fail_budget <= 0:
                self.last_reason = "重试次数用尽"
                self._log("❌ " + self.last_reason + "，本次重连中止")
                return False

            label = self.step_order[idx][1]
            self._enter_step(idx)
            if self._try_step(idx):
                self._last_jump_to = None     # ★ 成功推进 -> 解除"不许连跳同一步"的限制
                idx += 1
                if idx < len(self.step_order):
                    self._nap(INTER_STEP_MIN, INTER_STEP_MAX)
                continue

            # --- 没找到：模板失败的处理阶梯 ---
            #   1~blind_after 次：只走模板 + BL 的回退逻辑（回退点一下上一步）
            #   第 blind_after 次起：有盲点坐标就盲点一次，点完继续下一步
            #   第 fb_after 次起（盲点也没解决）：改用重登路径兜底一次
            #   都没有 -> 继续重试到 max_step_retries 才中止
            #   （阈值按 max_step_retries 收缩，保证"上限被调小"时阶梯仍然走得完）
            fail_budget -= 1
            retries[idx] += 1
            r = retries[idx]
            half = max(1, self.max_step_retries // 2)
            blind_after = min(BLIND_CLICK_AFTER, max(1, self.max_step_retries - 1))
            fb_after = min(PATH_FALLBACK_AFTER, max(2, self.max_step_retries - 1))

            if r in (1, half, self.max_step_retries - 1):
                self._log("未找到 [%s]（第 %d/%d 次），尝试回退上一步"
                          % (label, r, self.max_step_retries))

            # ★★ 2026-10-12（用户实测问题）：失败时**全模板扫描当前到底在哪一步**，
            #   然后**不管往前还是往后**都跳过去。
            #   旧实现只允许往前跳（_jid > idx）+ 只认 step_order 标签，于是
            #   "卡在服务器、画面其实还停在掉线弹窗"这种要**往后跳**的情况永远救不回来，
            #   只能死磕当前步骤到重试上限然后中止（用户日志里那 12 次就是这样来的）。
            #   防打摆子：跳转有总预算；不允许连续两次跳进同一步。
            try:
                _jid, _scores = self._identify_step_index()
            except Exception:
                _jid, _scores = None, None
            if _scores:
                self._log_scores(_scores, "（第 %d 步 [%s] 没找到）" % (idx + 1, label))
            _can_jump = (_jid is not None
                         and _jid != idx
                         and int(getattr(self, "_jump_budget", 0)) > 0
                         and _jid != getattr(self, "_last_jump_to", None))
            if _can_jump:
                self._log("🧭 [%s] 没找到，但全模板扫描显示当前画面在『%s』→ 从这一步重新开始"
                          "（第 %d 步；跳转余量 %d 次）"
                          % (label,
                             ("已进入游戏" if _jid >= len(self.step_order)
                              else self.step_order[_jid][1]),
                             _jid + 1,
                             int(getattr(self, "_jump_budget", 0)) - 1))
                self._jump_budget = int(getattr(self, "_jump_budget", 1)) - 1
                self._last_jump_to = _jid
                retries = [0] * len(self.step_order)
                idx = _jid
                continue

            # --- 盲点（优先级高于重登路径兜底）---
            if r >= blind_after and self.blind_xy(label) is not None:
                if self.do_blind_click(label):
                    # 「连接」盲点之后如果还没进服务器列表，只提示"去开自动登录"，
                    # 绝不去输入任何内容 —— 本模块没有"输入文本"这个能力。
                    if label == "连接" and not self.any_server_visible():
                        self._note_login_stuck()
                    idx += 1                       # 盲点完直接进入下一步
                    if idx < len(self.step_order):
                        self._nap(INTER_STEP_MIN, INTER_STEP_MAX)
                    continue

            # --- 重登路径兜底（整次重连只兜一次）---
            if (not fallback_used) and r >= fb_after:
                fallback_used = True
                steps = self._path_fallback_steps()
                if steps:
                    if self._run_path_fallback(label, steps):
                        self.last_reason = ""
                        self._log("✅ 重连完成（重登路径兜底成功，共点击 %d 次）"
                                  % len(self.last_click_seq))
                        return True
                    # 兜底没成功（或还在登录界面）：清零重试计数，继续跑步骤机
                    retries = [0] * len(self.step_order)
                elif self._play_path_fn is not None:
                    self._log_once("fb_empty",
                                   "⚠️ [%s] 连续失败，但 _data\\relogin_path.json 没有可用步骤，"
                                   "无法用重登路径兜底" % label)
                else:
                    self._log_once("fb_none",
                                   "⚠️ [%s] 连续失败，但主程序没注入重登路径回放接口，继续重试"
                                   % label)

            if r >= self.max_step_retries:
                # ★★★ 2026-10-13（用户要求）：这一步重试到上限还没找到时**不要直接放弃** ——
                #   先兜底：ESC -> 等 0.8 秒 -> 回车 = 回到"连接"界面，
                #   然后从「连接」这一步重新开始流程（最多兜底 FALLBACK_MAX 次，防死循环）。
                #   用户实测的失败日志就是"步骤 12 连续重试 12 次后放弃"，
                #   有了这一段就会自己回到连接页重跑，而不是整次重连失败。
                if int(getattr(self, "_fallback_used", 0)) < int(self.FALLBACK_MAX):
                    if self._fallback_to_connect():
                        self._fallback_used = int(getattr(self, "_fallback_used", 0)) + 1
                        _ci = self._index_of_label("连接")
                        self._log("🛟 兜底：回到连接界面，从第 %d 步 [连接] 重新开始流程"
                                  % (_ci + 1))
                        idx = _ci
                        retries = [0] * len(self.step_order)
                        fail_budget = max(
                            fail_budget,
                            self.max_step_retries * max(1, len(self.step_order) - _ci))
                        self._last_jump_to = None
                        self._nap(INTER_STEP_MIN, INTER_STEP_MAX)
                        continue
                # 到上限：把"到底为什么失败"一次说清楚，方便用户判断要不要加盲点/调阈值
                why = []
                if self.blind_xy(label) is None:
                    why.append("这一步没有盲点坐标")
                if not fallback_used:
                    why.append("重登路径兜底未启用")
                self.last_reason = ("步骤[%s]连续重试 %d 次仍失败%s"
                                    % (label, self.max_step_retries,
                                       ("（" + "；".join(why) + "）") if why else ""))
                self._log("❌ " + self.last_reason + "，本次重连中止")
                return False

            if idx > 0:
                prev_name, prev_label = self.step_order[idx - 1]
                pres, _pf = self._find_frame(prev_name, label=prev_label)
                if pres is not None:
                    pcx, pcy, pscore = pres
                    self._log("回退执行上一步 [%s] 位置=(%d,%d) 置信度=%.3f → 点击"
                              % (prev_label, pcx, pcy, pscore))
                    self._click_at(pcx, pcy, CLICK_WAIT_MIN, CLICK_WAIT_MAX)
                    # 回退点击后，如果被回退的那步确实还在，说明状态真的回退了 —— 计数清零重来
                    if not self._stop_requested():
                        retries[idx - 1] = 0
                else:
                    pass  # 上一步也找不到：继续重试当前步骤（正常现象，不刷日志）
            self._nap(RETRY_WAIT_MIN, RETRY_WAIT_MAX)

        self._log("✅ 重连步骤全部完成（共点击 %d 次），等待游戏加载……"
                  % len(self.last_click_seq))
        return True


# ---------------------------------------------------------------------------
# 重登路径（按键精灵式录制出来的操作序列）
# ---------------------------------------------------------------------------
_ALLOWED_NAMED_KEYS = {
    "up", "down", "left", "right", "space", "alt", "ctrl", "shift",
    "enter", "esc", "tab", "backspace", "delete", "home", "end",
}
_VALID_KEYS = _ALLOWED_NAMED_KEYS | set("abcdefghijklmnopqrstuvwxyz0123456789")

MAX_STEP_DELAY = 60.0     # 单个 delay 上限，防止坏文件把回放卡死
MAX_KEY_HOLD = 10.0       # 单个按键按住时长上限


def normalize_key(key):
    """把录制文件里的键名规范成小写；不认识/非法的返回 None。"""
    try:
        k = str(key or "").strip().lower()
    except Exception:
        return None
    if not k:
        return None
    if k in _VALID_KEYS:
        return k
    # 兼容按键精灵常见的写法
    _alias = {" ": "space", "spc": "space", "lbutton": None, "return": "enter",
              "escape": "esc", "control": "ctrl", "menu": "alt", "option": "alt"}
    return _alias.get(k, None)


def _clean_steps(steps, warn=None):
    """逐条校验并清洗录制步骤：坏步骤直接跳过（绝不抛异常）。

    warn(msg) 可选：遇到不认识的键名时回调一次，便于 play_path 打出警告。
    ★ 本模块**只认最小字符集**：up/down/left/right/space/alt/ctrl/shift/enter/esc
      + 单个小写字母/数字。不实现 Shift/大写/符号组合映射 —— 换句话说，
      **任何"输入文本"的能力都不存在**。
    """
    clean = []
    if not isinstance(steps, (list, tuple)):
        return clean
    for raw in steps:
        try:
            if not isinstance(raw, dict):
                continue
            typ = str(raw.get("type", "") or "").strip().lower()
            try:
                delay = float(raw.get("delay", 0.0) or 0.0)
            except Exception:
                delay = 0.0
            if delay < 0:
                delay = 0.0
            if delay > MAX_STEP_DELAY:
                delay = MAX_STEP_DELAY
            if typ == "click":
                try:
                    x = int(round(float(raw.get("x"))))
                    y = int(round(float(raw.get("y"))))
                except Exception:
                    continue                      # x/y 缺失或非法 -> 跳过
                clean.append({"type": "click", "x": x, "y": y, "delay": delay})
            elif typ == "key":
                k = normalize_key(raw.get("key"))
                if k is None:
                    if warn is not None:
                        try:
                            warn("⚠️ 重登路径里有不认识的键名 %r，已跳过该步（只支持 "
                                 "up/down/left/right/space/alt/ctrl/shift/enter/esc "
                                 "和单个字母/数字）" % (raw.get("key"),))
                        except Exception:
                            pass
                    continue                      # 键名非法 -> 跳过
                try:
                    down = float(raw.get("down", 0.05) or 0.0)
                except Exception:
                    down = 0.05
                if down < 0:
                    down = 0.0
                if down > MAX_KEY_HOLD:
                    down = MAX_KEY_HOLD
                clean.append({"type": "key", "key": k, "down": down, "delay": delay})
            else:
                continue                          # 未知 type -> 跳过
        except Exception:
            continue
    return clean


def load_path(path=None):
    """读取重登路径。文件不存在/损坏/字段缺失都返回可用的列表（坏步骤跳过，不崩）。

    ★ 只认 PATH_FILE（调用时读模块全局）：这样自检/调用方把 PATH_FILE 换成临时文件时
      能真正生效（试过"多候选兜底"，会绕过这种注入替换，3 条自检因此失败）。

    ★★ 坐标口径（评审 M-5，务必先读再改）：
      这里存的 click 坐标是**全屏屏幕坐标**（录制时用 GetCursorPos 得到的那一套）。
      回放链路是 click -> KeyCtrl.click -> InputManager.click -> 后端 click，
      其中后端在 hwnd 非空时会再做一次 ClientToScreen 换算 —— 也就是说
      **只有当游戏窗口的客户区左上角就在 (0,0) 时（全屏 1920x1080），两套坐标才等价**，
      窗口化/非全屏下会有偏移，表现为"点不准"。
      这也是为什么本项目一直按"全屏运行"验收。要支持窗口化，得把录制统一改成客户区坐标
      并做一次老文件迁移 —— 属于独立改动，风险高，本次**只做标注与校验、不做换算**。
    """
    p = path or PATH_FILE
    try:
        if not p or not os.path.exists(p):
            return []
    except Exception:
        return []
    data = None
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(p, "r", encoding=enc) as f:
                data = json.load(f)
            break
        except Exception:
            data = None
            continue
    if not isinstance(data, dict):
        return []
    return _clean_steps(data.get("steps"))


def save_path(steps, path=None):
    """把步骤写进 relogin_path.json（先清洗再落盘，写坏时不覆盖原文件）。"""
    p = path or PATH_FILE
    clean = _clean_steps(steps)
    payload = {
        "version": 1,
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "steps": clean,
    }
    try:
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        try:
            os.replace(tmp, p)
        except Exception:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            try:
                os.remove(tmp)
            except Exception:
                pass
    except Exception:
        return False
    return True


def _step_delay(step):
    """取一步的 delay（秒，负数/非法归 0）—— 时间轴契约用。"""
    try:
        d = float(step.get("delay", 0.0) or 0.0)
    except Exception:
        return 0.0
    return d if d > 0 else 0.0


def play_path(click, key_down, key_up, log=None, should_stop=None, steps=None):
    """按 delay 顺序回放一次重登路径。

    click(x, y) / key_down(k) / key_up(k) 全部由主程序注入（走主程序输入后端）。
    delay = 相对上一步**开始**的等待秒数：内部换算成时间轴，逐步对齐。
    try/finally 保证异常/中断时把所有按下的键都释放。
    """
    def _log(msg):
        if log is None:
            return
        try:
            log(str(msg))
        except Exception:
            pass

    def _stop():
        if should_stop is None:
            return False
        try:
            return bool(should_stop())
        except Exception:
            return False

    held = set()
    done = 0
    skipped = [0]
    # 每步的"开始时刻"（相对路径起点，秒）。录制器的接口约定就是
    #     step_start[0] = 0
    #     step_start[i] = step_start[i-1] + delay[i]      # 只累加 delay
    # 这里如实记下来，既方便调用方/自测核对，也方便以后排查"回放比录制慢"这类问题。
    step_start = []

    def _count_skip(msg):
        skipped[0] += 1
        _log(msg)

    if isinstance(steps, (list, tuple)):
        seq = _clean_steps(steps, warn=_count_skip)
    else:
        seq = []
    if not seq:
        _log("⚠️ 重登路径为空（_data\\relogin_path.json），跳过回放")
        return False
    if skipped[0]:
        _log("⚠️ 重登路径里有 %d 步被跳过（键名或坐标不合法），已按剩余 %d 步回放"
             % (skipped[0], len(seq)))
    _log("🎬 开始播放重登路径（%d 步）" % len(seq))
    t_origin = time.monotonic()
    # ★ 时间轴契约（与录制器对齐，务必照这个来）：
    #     step_start[0] = 0
    #     step_start[i] = step_start[i-1] + delay[i]        # 只累加 delay
    #   · key 步骤：在 step_start[i] **按下** → 保持 down 秒 → 松开；
    #     松开的等待**不顺延**下一步起点（下一步可以在本步还没松开时就到点）。
    #   · click 步骤：在 step_start[i] 点击。
    #   · 总时长 ≈ Σdelay + 最后一步自身时长。
    #   实现上就是每次进入下一步之前，按"上一步实际开始时刻 + 本步 delay"这个
    #   **绝对目标时刻**补一次等待；如果上一步自己的动作已经把它拖过点了，就直接接着执行、
    #   不额外补等 —— 这样误差不会累积（上一步按住 0.35 秒，整条路径不会整体慢 0.35 秒）。
    step_start = []          # 每步"计划开始时刻"（相对起点，秒）
    step_actual = []         # 每步"实际进入时刻"（相对起点，秒）
    step_abs = []            # 每步实际开始时的绝对时刻（用于算下一步的目标时刻）
    try:
        for i, st in enumerate(seq):
            if _stop():
                _log("⏹️ 收到停止信号，中止重登路径回放（第 %d/%d 步）" % (i + 1, len(seq)))
                return False
            try:
                delay = float(st.get("delay", 0.0) or 0.0)
            except Exception:
                delay = 0.0
            if delay < 0:
                delay = 0.0
            if i == 0:
                planned = 0.0          # 第 1 步：它的 delay 只用来定第 2 步的起点
            else:
                prev_delay = _step_delay(seq[i - 1])
                target = step_abs[i - 1] + prev_delay
                while True:
                    if _stop():
                        _log("⏹️ 收到停止信号，中止重登路径回放（第 %d/%d 步）" % (i + 1, len(seq)))
                        return False
                    remain = target - time.monotonic()
                    if remain <= 0:
                        break
                    time.sleep(min(0.2, remain))
                planned = step_start[i - 1] + prev_delay
            # ★ 现在正式执行本步 —— 这一瞬间就是录制约定里的"本步开始时刻"。
            #   它只由"上一步开始时刻 + 上一步的 delay"决定，不受上一步按住多久影响。
            now_abs = time.monotonic()
            step_start.append(planned)
            step_actual.append(now_abs - t_origin)
            step_abs.append(now_abs)
            typ = st.get("type")
            if typ == "click":
                x, y = int(st["x"]), int(st["y"])
                _log("重登路径 第%d步 点击(%d,%d)" % (i + 1, x, y))
                click(x, y)
            elif typ == "key":
                k = st["key"]
                try:
                    down = float(st.get("down", 0.05) or 0.0)
                except Exception:
                    down = 0.05
                if k in held:
                    # 同一个键连按：先抬起再按下，保证游戏确实收到两次按键事件
                    key_up(k)
                    held.discard(k)
                _log("重登路径 第%d步 按键[%s] 按住%.2fs" % (i + 1, k, down))
                key_down(k)
                held.add(k)
                if down > 0:
                    time.sleep(down)
                key_up(k)
                held.discard(k)
            done += 1
        _log("✅ 重登路径播放完成（%d/%d 步）" % (done, len(seq)))
        _log("   各步开始时刻(秒): %s"
             % (", ".join("%.2f" % (v - step_actual[0]) for v in step_actual)
                if step_actual else "-"))
        return True
    except Exception as e:
        _log("❌ 重登路径回放异常：%r（已释放所有按键）" % (e,))
        return False
    finally:
        for k in list(held):
            try:
                key_up(k)
            except Exception:
                pass
        held.clear()
        try:
            # 把实际"各步开始时刻"挂出去：自测/排查用（相对第 1 步开始 = 0）。
            # 契约：各步开始时刻的相对差 == 前缀和(Σdelay)，与上一步按住多久无关。
            if step_actual:
                base = step_actual[0]
                play_path.last_step_starts = [v - base for v in step_actual]
            else:
                play_path.last_step_starts = []
            play_path.last_step_planned = list(step_start)
        except Exception:
            pass
