# -*- coding: utf-8 -*-
"""游戏画面窗口 —— 在脚本机上把"游戏机那一整帧"显示出来。

为什么要有它：
    现在的预览窗口只显示"玩家附近的 ROI"（为了省性能、看识别框）。但双机时
    用户想要的是"游戏机那个窗口，原样搬到我这边来" —— 看得见全屏、能对着点。
    这个窗口就是干这个的：拿一帧整图，等比缩放到窗口里显示，标题显示分辨率与帧率。

两种用法：
    1. 采集卡：画面本来就是游戏机整屏，窗口里就是"那台电脑的屏幕"。
    2. 网络/中继：画面来自帧源，同样是整帧。

它**只做显示**：
    · 不参与识别（识别仍然走 VisionPanel 的 ROI 预览）；
    · 默认不转发点击（要转发得显式打开 click_enabled，避免误点）；
    · 取帧失败不会崩，只在标题里写"无画面"。
"""
import time
from dataclasses import dataclass, replace
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk


PREDICTED_FEET = "PREDICTED FEET"
MINIMAP_DOT = "MINIMAP"
COMBAT_PREVIEW_HOLD = .34


def overlay_label_anchor(label, left, top, right, bottom):
    if label == "NAMEPLATE":
        return left, bottom + 3, "nw"
    if label in ("FEATURE", "FEATURE LOCATED", PREDICTED_FEET, MINIMAP_DOT):
        return right + 4, top, "nw"
    return left, top - 2, "sw"


@dataclass(frozen=True)
class PreviewGuides:
    """Source pixels only. The destination can be absent even with a confirmed player."""
    player: tuple
    band: tuple
    target: tuple | None = None
    outside: tuple = ()
    nameplate: tuple | None = None


@dataclass
class _PaintTrack:
    box: tuple
    seen: float
    label_at: float
    confirmed: bool = False


class PreviewContinuity:
    """One capture stream's drawing history. No frames, detector or control objects."""

    def __init__(self):
        self._reset()

    def _reset(self):
        self.scope = None
        self.stamp = None
        self.monsters = []
        self.details = {}
        self.actor = None
        self.facing_at = self.range_at = float("-inf")
        self.range_color = None
        self.guide = None

    @staticmethod
    def _distance(a, b):
        return max(abs(a[0] + a[2] / 2 - b[0] - b[2] / 2),
                   abs(a[1] + a[3] / 2 - b[1] - b[3] / 2))

    @staticmethod
    def _steady(old, new):
        # Ignore subpixel noise at preview scale. Follow real motion immediately.
        def edge(a, b):
            d = abs(a - b)
            return a if d <= 2 else round(.35 * a + .65 * b) if d <= 8 else b
        return (*map(edge, old[:4], new[:4]), *new[4:])

    def _monsters(self, rows, now, gone, combat, support):
        def removed(box):
            return any(self._distance(box, dead) <= max(10, min(box[2], dead[2]) * .48)
                       for dead in gone)

        lifetime = .21 if combat else .14
        old = [t for t in self.monsters if now - t.seen <= lifetime and not removed(t.box)]
        remaining = set(range(len(old)))
        paired, newcomers = {}, []
        for box in sorted(rows, key=lambda b: b[-1] == "PRED"):
            if removed(box):
                continue
            dist, idx = min(((self._distance(old[i].box, box), i) for i in remaining),
                            default=(float("inf"), -1))
            if dist > max(12, min(38, box[2] * .6)):
                newcomers.append(_PaintTrack(box, now, now))
                continue
            remaining.remove(idx)
            track = old[idx]
            smooth = self._steady(track.box, box)
            if box[-1] == "PRED":
                # A predicted row may be drawn but can never extend the previous measurement.
                paired[idx] = _PaintTrack((*smooth[:4], track.box[4], "PRED"), track.seen, now)
                continue
            stable_label = track.box[-1] != "PRED" and now - track.label_at < .14
            if stable_label:
                smooth = (*smooth[:4], *track.box[4:])
            paired[idx] = _PaintTrack(smooth, now, track.label_at if stable_label else now,
                                      track.box[-1] != "PRED" and now > track.seen)
        # A missing actor can suppress the filtered rows despite a fresh full-frame hit.
        # Only bridge known tracks, one-to-one. Never introduce an unmatched detection.
        if combat and remaining:
            for box in support:
                if (box[-1] == "PRED" or removed(box)
                        or any(self._distance(box, b) < box[2] * .5 for b in rows)):
                    continue
                dist, idx = min(((self._distance(old[i].box, box), i) for i in remaining
                                 if old[i].confirmed), default=(float("inf"), -1))
                if dist <= min(22, box[2] * .45):
                    remaining.remove(idx)
                    track = old[idx]
                    smooth = self._steady(track.box, box)
                    paired[idx] = _PaintTrack((*smooth[:4], *track.box[4:]), now, track.label_at, True)
        # Stable ordering keeps overlapping labels from swapping whenever confidence ranks change.
        keep = []
        for i, track in enumerate(old):
            if i in paired:
                keep.append(paired[i])
            elif track.confirmed and not any(self._distance(track.box, b) < track.box[2] * .65 for b in rows):
                keep.append(track)
        self.monsters = keep + newcomers
        return [t.box for t in self.monsters]

    def update(self, scope, now, boxes, guides, gone=(), *, combat=False, support=()):
        detail_hold = COMBAT_PREVIEW_HOLD if combat else .18
        line_hold = COMBAT_PREVIEW_HOLD if combat else .14
        if scope != self.scope or self.stamp is None or not 0 < now - self.stamp <= .25:
            self._reset()
        self.scope, self.stamp = scope, now
        actor = next((b for b in boxes if b[-1].startswith("PLAYER")), None)
        original = actor
        if actor and self.actor:
            if self._distance(actor, self.actor) > max(75, actor[2] * 2):
                self.details.clear()
                self.monsters.clear()
                self.guide = None
            else:
                actor = self._steady(self.actor, actor)
                if actor[-1] == "PLAYER" and now - self.facing_at <= .14:
                    actor = (*actor[:5], self.actor[-1])
        if original and original[-1] != "PLAYER":
            self.facing_at = now
        self.actor = actor
        fixed, subjects, rows = [], [], []
        for b in boxes:
            label = b[-1]
            if label.startswith("MON") or label == "PRED":
                rows.append(b)
            elif label.startswith("PLAYER"):
                subjects.append(actor)
            elif label.startswith("RANGE") and actor:
                # Count remains exact. Debounce only the tint when a detection blinks.
                if combat:
                    self.range_color, self.range_at = "#ff565b", now
                elif label != "RANGE  0" or now - self.range_at > .14 or gone:
                    self.range_color, self.range_at = b[4], now
                fixed.append((b[0] + actor[0] - original[0], b[1] + actor[1] - original[1],
                              b[2], b[3], self.range_color, label))
            elif label == MINIMAP_DOT or label == "NAMEPLATE" or label.startswith("FEATURE"):
                kind = label.split()[0]
                rect = b if label == MINIMAP_DOT or not actor else (b[0]-original[0], b[1]-original[1], *b[2:])
                previous = self.details.get(kind)
                if previous and now - previous.seen <= detail_hold and label != MINIMAP_DOT:
                    rect = self._steady(previous.box, rect)
                    if now - previous.label_at < .14:
                        self.details[kind] = _PaintTrack((*rect[:4], *previous.box[4:]), now, previous.label_at)
                        continue
                self.details[kind] = _PaintTrack(rect, now, now)
            elif not (combat and actor and label in ("SEARCH ROI", PREDICTED_FEET)):
                fixed.append(b)
        tag = None
        for key, track in tuple(self.details.items()):
            if now - track.seen > detail_hold or (key != MINIMAP_DOT and not actor):
                del self.details[key]
                continue
            detail = track.box
            if key != MINIMAP_DOT:
                detail = (actor[0]+detail[0], actor[1]+detail[1], *detail[2:])
            if key == "NAMEPLATE":
                tag = detail[:4]
            subjects.append(detail)
        if guides:
            rows.extend(guides.outside)
        monsters = self._monsters(rows, now, gone, combat, support)
        if not actor:
            self.guide = None
        elif guides:
            offset = actor[1] - original[1]
            guides = replace(guides, player=actor[:4], nameplate=tag, outside=(),
                             band=tuple(y + offset for y in guides.band))
            if guides.target or gone or not self.guide or now - self.guide[0] > line_hold:
                self.guide = now, guides
            else:
                guides = replace(guides, target=self.guide[1].target)
        elif self.guide and now - self.guide[0] <= line_hold:
            last = self.guide[1]
            guides = replace(last, player=actor[:4], nameplate=tag,
                             band=tuple(y + actor[1] - last.player[1] for y in last.band))
        if gone and not guides:
            self.guide = None
        if guides and guides.target:
            tx, ty = guides.target
            nearest = min(monsters, key=lambda b: self._distance(b, (tx, ty, 0, 0)), default=None)
            if nearest and self._distance(nearest, (tx, ty, 0, 0)) <= (20 if combat else 10):
                guides = replace(guides, target=(nearest[0]+nearest[2]/2, nearest[1]+nearest[3]/2))
            else:
                guides = replace(guides, target=None)
        return (*fixed, *monsters, *subjects), guides


class PreviewFrame(tuple):
    """Keep the existing (frame, boxes) unpacking and attach that frame's guides."""
    def __new__(cls, frame, boxes, debug_guides, paint=None):
        pair = super().__new__(cls, (frame, boxes))
        pair.debug_guides = debug_guides
        pair.paint = paint
        return pair


def _draw_guides(image, guides, ox, oy, sx, sy):
    ih, iw = image.shape[:2]
    x, y, w, h = guides.player
    px, py = x + w / 2, y + h / 2
    cx, cy = round((px - ox) * sx), round((py - oy) * sy)
    if not (0 <= cx < iw and 0 <= cy < ih):
        return None
    for edge in guides.band:
        row = round((edge - oy) * sy)
        if 0 <= row < ih:
            cv2.line(image, (0, row), (iw - 1, row), (204, 171, 82), 1)
    if guides.target is None:
        return None

    tx, ty = guides.target
    from_name = False
    if guides.nameplate is not None:
        nx, ny, nw, nh = guides.nameplate
        ax, ay = nx + nw / 2, ny + nh / 2
        if nw > 0 and nh > 0 and ox <= ax < ox + iw / sx and oy <= ay < oy + ih / sy:
            px, py = ax, ay
            cx, cy = round((px - ox) * sx), round((py - oy) * sy)
            from_name = True
    dx, dy = tx - px, ty - py
    vx, vy = dx * sx, dy * sy
    # Connect the nameplate center directly. Without a tag, keep the face clear.
    length = (vx * vx + vy * vy) ** .5
    if length:
        ux, uy = vx / length, vy / length
        start = 0 if from_name else min((w * sx / 2 + 3) / abs(ux) if ux else float("inf"),
                    (h * sy / 2 + 3) / abs(uy) if uy else float("inf"))
        for d in range(round(start), min(round(length), iw + ih), 11):
            end = min(length, d + 6)
            a = round(cx + ux * d), round(cy + uy * d)
            b = round(cx + ux * end), round(cy + uy * end)
            cv2.line(image, a, b, (39, 31, 15), 2, cv2.LINE_AA)
            cv2.line(image, a, b, _GUIDE_INK, 1, cv2.LINE_AA)
    return f"dx:{round(dx)} dy:{round(dy)}", round(cx + vx / 2), round(cy + vy / 2)


_GUIDE_INK = (255, 246, 85)


def draw_preview(image, boxes, source_rect, debug_guides=None):
    """Both previews paint into a private resized image, never into a capture frame."""
    ox, oy, width, height = source_rect
    ih, iw = image.shape[:2]
    sx, sy = iw / width, ih / height
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = min(.47, max(.31, iw / 2200))
    labels = []
    guide = _draw_guides(image, debug_guides, ox, oy, sx, sy) if debug_guides is not None else None
    if debug_guides is not None and debug_guides.outside:
        boxes = (*boxes, *debug_guides.outside)
    for x, y, w, h, color, label in boxes:
        x1, y1 = round((x - ox) * sx), round((y - oy) * sy)
        x2, y2 = round((x + w - ox) * sx), round((y + h - oy) * sy)
        if x2 < 0 or y2 < 0 or x1 >= iw or y1 >= ih or x2 <= x1 or y2 <= y1:
            continue
        ink = tuple(bytes.fromhex(color[1:]))[::-1]
        if label == MINIMAP_DOT:
            # Keep the original yellow pixel visible and the marker legible even at 1/3 scale.
            cx, cy = round((x + w / 2 - ox) * sx), round((y + h / 2 - oy) * sy)
            if 0 <= cx < iw and 0 <= cy < ih:
                radius = max(5, round(7 * sx))
                cv2.circle(image, (cx, cy), radius, (16, 26, 17), 4, cv2.LINE_AA)
                cv2.circle(image, (cx, cy), radius, ink, 2, cv2.LINE_AA)
                labels.append((label, ink, cx - radius, cy - radius, cx + radius, cy + radius))
            continue
        if label == PREDICTED_FEET:
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.circle(image, center, max(3, (x2 - x1) // 2), ink, 1)
            cv2.drawMarker(image, center, ink, markerSize=max(6, x2 - x1), thickness=1)
            continue
        if label.startswith('RANGE'):
            patch = image[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
            cv2.addWeighted(patch, .93, np.full_like(patch, ink), .07, 0, dst=patch)
        # Thin edges keep sprites visible. Strong corners are reserved for subjects.
        edge = (40, 40, 230) if label.startswith("RANGE") else ink
        cv2.rectangle(image, (x1, y1), (x2, y2), edge, 1)
        if label == 'NAMEPLATE':
            continue
        if label and label != 'SEARCH ROI':
            arm = min(9, max(2, min(x2 - x1, y2 - y1) // 4))
            for a, dx in ((x1, arm), (x2, -arm)):
                for b, dy in ((y1, arm), (y2, -arm)):
                    cv2.line(image, (a, b), (a + dx, b), ink, 2)
                    cv2.line(image, (a, b), (a, b + dy), ink, 2)
            labels.append((label, ink, x1, y1, x2, y2))

    # Prefer the player's label over a nearby score. Never cover the player's face.
    actor_bounds = [(x1, y1, x2, y2) for label, _, x1, y1, x2, y2 in labels
                    if label.startswith(('PLAYER', 'ESTIMATED'))]
    occupied = actor_bounds.copy()

    def priority(item):
        if item[0].startswith('PLAYER'):
            return 0
        return 1 if item[0].startswith('FEATURE') else 2

    ordered = sorted(labels, key=priority)
    if guide is not None:
        text, mx, my = guide
        ordered.append((text, _GUIDE_INK, mx, my, mx, my))
    for label, ink, x1, y1, x2, y2 in ordered:
        is_distance = guide is not None and label == guide[0]
        if is_distance:
            # Place last so existing labels stay put, even in a crowded battle.
            occupied.extend(item[2:] for item in labels if item[0].startswith(("MON", "PRED")))
            if debug_guides.nameplate is not None:
                nx, ny, nw, nh = debug_guides.nameplate
                occupied.append(((nx - ox) * sx, (ny - oy) * sy, (nx + nw - ox) * sx, (ny + nh - oy) * sy))
            size = max(.36, size)
        (tw, th), desc = cv2.getTextSize(label, font, size, 1)
        bw, bh = tw + 9, th + desc + 4
        if bw > iw or bh > ih:
            continue
        if is_distance:
            positions = [(x1 - bw // 2 + shift, row)
                         for step in range(5)
                         for row in (y1 - bh - 5 - step * (bh + 2), y1 + 5 + step * (bh + 2))
                         for shift in (0, -bw // 2, bw // 2)]
        elif label.startswith('FEATURE'):
            # The hat is inside PLAYER. Leave both the avatar and its name unobscured.
            left, top, right, bottom = next(
                (bounds for bounds in actor_bounds
                 if bounds[0] <= (x1 + x2) // 2 <= bounds[2] and bounds[1] <= (y1 + y2) // 2 <= bounds[3]),
                (x1, y1, x2, y2))
            positions = [(a, b) for a in (max(right, x2) + 5, min(left, x1) - bw - 5)
                         if 0 <= a <= iw - bw
                         for b in (y1, (y1 + y2 - bh) // 2, y2 - bh)]
            positions.extend(((left, top - 2 * bh - 5), (left, bottom + bh + 5)))
        elif label == MINIMAP_DOT:
            mid_y = (y1 + y2 - bh) // 2
            positions = [(a, mid_y) for a in (x2 + 4, x1 - bw - 4) if 0 <= a <= iw - bw]
            positions.extend(((x1, y1 - bh - 4), (x1, y2 + 4)))
        else:
            positions = [(x1, y1 - bh - 2), (x1, y2 + 3), (x2 - bw, y1 - bh - 2),
                         (x2 - bw, y2 + 3), (x1, y1 + 2)]
        for a, b in positions:
            if b < 0 or b + bh > ih:
                continue
            a = min(iw - bw, max(0, a))
            if any(a < r and a + bw > l and b < d and b + bh > t for l, t, r, d in occupied):
                continue
            occupied.append((a, b, a + bw, b + bh))
            cv2.rectangle(image, (a, b), (a + bw - 1, b + bh - 1), (31, 23, 14), -1)
            cv2.rectangle(image, (a, b), (a + 1, b + bh - 1), ink, -1)
            cv2.putText(image, label, (a + 5, b + th + 2), font, size, ink, 1, cv2.LINE_AA)
            break


class GameViewWindow:
    """全帧显示窗口。get_frame() 返回只读 BGR 帧或 None。"""

    def __init__(self, parent, get_frame, title="游戏画面（脚本机）",
                 fps=20, on_click=None, log=None, click_enabled=False,
                 as_game_window=False, game_title="冒险岛怀旧服",
                 client_size=(1366, 768), *, embedded=False, get_overlay=None, get_player_status=None,
                 get_nameplate_crop=None, get_detection_frame=None, raster_preview=False):
        self.parent = parent
        self.get_frame = get_frame
        self.get_overlay = get_overlay
        self.get_detection_frame = get_detection_frame
        self.raster_preview = raster_preview
        self._rendered_boxes = ()
        self.get_player_status = get_player_status
        self.get_nameplate_crop = get_nameplate_crop
        self.on_click = on_click
        self.log = log or (lambda s: None)
        self.click_enabled = bool(click_enabled)
        self.embedded = bool(embedded)
        # ★★ 2026-10-19（用户要求）：双机时这个窗口要**冒充游戏窗口** ——
        #   标题就叫「冒险岛怀旧服」、客户区正好 1366x768、画面 1:1 不缩放。
        #   这样地图编辑器 / 过测谎这些"按窗口标题找游戏"的模块，
        #   在脚本机上会直接找到这个窗口，拿到的就是游戏机传过来的画面，
        #   体验上等于"在脚本机打开了游戏"。
        self.as_game_window = bool(as_game_window)
        self.game_title = str(game_title or "冒险岛怀旧服")
        self.client_size = (int(client_size[0]), int(client_size[1]))
        self._win_title = self.game_title if self.as_game_window else title

        if self.embedded:
            self.window = tk.Frame(parent, bg="#10151D")
            self.window.pack(fill="both", expand=True)
        else:
            self.window = tk.Toplevel(parent, bg="#10151D")
            self.window.title(self._win_title)
            if self.as_game_window:
                self.window.geometry("%dx%d+40+40" % self.client_size)
                self.window.minsize(640, 480)
            else:
                self.window.geometry("1000x620+120+80")
                self.window.minsize(320, 240)
            self.window.protocol("WM_DELETE_WINDOW", self.hide)

        self.canvas = tk.Canvas(self.window, bg="#10151D", highlightthickness=0, bd=0)
        # 冒充游戏窗口时**不要底部状态栏**：客户区必须正好是 1366x768，
        # 多一条 20px 的栏就变成 1366x788，其它按标题找窗口的模块坐标就全偏了。
        self.bar = None
        self._nameplate_label = None
        if not self.as_game_window or self.embedded:
            status_bar = tk.Frame(self.window, bg="#202B3A")
            status_bar.pack(side="bottom", fill="x")
            self.bar = tk.Label(status_bar, text="等待采集卡画面", bg="#202B3A", fg="#C0CDDF",
                                font=("Microsoft YaHei UI", 9), anchor="w", padx=10, pady=4)
            self.bar.pack(side="left", fill="x", expand=True)
            if get_nameplate_crop is not None:
                self._nameplate_label = tk.Label(status_bar, bg="#202B3A", fg="#C0CDDF",
                                                 font=("Microsoft YaHei UI", 9), compound="right", padx=8, pady=2)
        self.canvas.pack(fill="both", expand=True)

        self._photo = None
        self._item = None
        self._tick_id = None
        self._next_due = 0.0
        self._fps_n = 0
        self._fps_t = None
        self._last_frame = None
        self._last_canvas_size = None
        self._overlay_key = None
        self._bar_text = None
        self._nameplate_due = 0.0
        self._nameplate_photo = None
        self._nameplate_sample = None
        self._status_title = None
        self._last_wh = None
        self._size = (0, 0)          # 当前显示区域里图像实际占的像素
        self._frame_size = (0, 0)
        self._origin = (0, 0)        # 图像左上角在画布上的位置
        self.visible = True
        self._target_fps = min(60.0, max(5.0, float(fps or 20)))
        self._fps = None

        self.canvas.bind("<Button-1>", self._on_click)
        self._schedule(0)

    # ---------------- 生命周期 ----------------
    def show(self):
        if self.visible:
            return
        self.visible = True
        self._next_due = 0.0
        self._fps_n = 0
        self._fps_t = None
        self._fps = None
        try:
            if self.embedded:
                self.window.pack(fill="both", expand=True)
            else:
                self.window.deiconify()
                self.window.lift()
        except Exception:
            pass
        self._schedule(0)

    def hide(self):
        self.visible = False
        try:
            if self.embedded:
                self.window.pack_forget()
            else:
                self.window.withdraw()
        except Exception:
            pass
        try:
            if self._tick_id:
                self.window.after_cancel(self._tick_id)
        except Exception:
            pass
        self._tick_id = None

    def toggle(self):
        if self.visible:
            self.hide()
        else:
            self.show()
        return self.visible

    def destroy(self):
        self.visible = False
        try:
            if self._tick_id:
                self.window.after_cancel(self._tick_id)
        except Exception:
            pass
        self._tick_id = None
        try:
            self.window.destroy()
        except Exception:
            pass

    # ---------------- 节拍（绝对时间排程，和预览窗口同一套） ----------------
    def _schedule(self, delay_ms):
        try:
            self._tick_id = self.window.after(max(1, int(delay_ms)), self._tick)
        except Exception:
            self._tick_id = None

    def _tick(self):
        self._tick_id = None
        if not self.visible:
            return
        if not self.window.winfo_viewable() or self.window.winfo_toplevel().state() == "iconic":
            self._fps_n = 0
            self._fps_t = None
            self._next_due = 0.0
            self._schedule(150)
            return
        started = time.perf_counter()
        if self._fps_t is None:
            self._fps_t = started
        waiting_text = "等待采集卡画面"
        has_frame = False
        get_detection_frame = getattr(self, "get_detection_frame", None)
        raster = getattr(self, "raster_preview", False) and get_detection_frame is not None
        overlay = ()
        try:
            frame = None
            try:
                detected = get_detection_frame() if get_detection_frame is not None else None
                if detected is None:
                    frame = self.get_frame()
                else:
                    frame, overlay = detected
            except Exception as e:
                waiting_text = "取帧失败：%s" % str(e)[:60]
            if frame is not None and getattr(frame, "size", 0):
                if raster:
                    paint = getattr(detected, "paint", None)
                    rects, guides = paint if paint is not None else (overlay, getattr(detected, "debug_guides", None))
                    changed = self._render(frame, rects, guides)
                else:
                    changed = self._render(frame)
                if changed:
                    self._fps_n += 1
                has_frame = True
            else:
                if self._photo is not None:
                    self.canvas.delete("game_frame")
                    self._photo = None
                    self._last_frame = None
                    self._size = (0, 0)
        except Exception as e:
            waiting_text = "显示异常：%s" % str(e)[:80]
        now = time.perf_counter()
        if now - self._fps_t >= 1.0:
            self._fps = self._fps_n / (now - self._fps_t)
            self._fps_n = 0
            self._fps_t = now
        if has_frame:
            if get_detection_frame is not None and not raster:
                self._update_overlay(overlay)
            elif get_detection_frame is None and self.get_overlay is not None:
                self._update_overlay()
            self._update_display_status()
        else:
            self._clear_overlay()
            self._set_bar(waiting_text)
        if getattr(self, "get_nameplate_crop", None) is not None:
            self._update_nameplate_thumbnail(now, has_frame)
        now = time.perf_counter()
        deadline = (self._next_due or started) + 1.0 / self._target_fps
        self._next_due = max(now, deadline)
        self._schedule(round((self._next_due - now) * 1000))

    # ---------------- 画 ----------------
    def _render(self, frame, boxes=(), debug_guides=None):
        try:
            cw = max(1, int(self.canvas.winfo_width()))
            ch = max(1, int(self.canvas.winfo_height()))
        except Exception:
            cw, ch = 1000, 560
        new_frame = frame is not self._last_frame
        if (not new_frame and (cw, ch) == self._last_canvas_size
                and boxes == self._rendered_boxes
                and debug_guides == getattr(self, "_rendered_guides", None)):
            return False
        H, W = frame.shape[:2]
        s = min(cw / max(1, W), ch / max(1, H))
        nw, nh = max(1, int(W * s)), max(1, int(H * s))
        if nw == W and nh == H and cw >= W and ch >= H:
            # 客户区够大：**1:1 原样显示**（冒充游戏窗口就是要这个效果）
            small = frame.copy() if boxes or debug_guides is not None else frame
            nw, nh = W, H
        else:
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_NEAREST
            small = cv2.resize(frame, (nw, nh), interpolation=interp)
        if boxes or debug_guides is not None:
            draw_preview(small, boxes, (0, 0, W, H), debug_guides)
        pil = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        x0, y0 = (cw - nw) // 2, (ch - nh) // 2
        origin_changed = self._origin != (x0, y0)
        self._size = (nw, nh)
        self._frame_size = (W, H)
        self._origin = (x0, y0)
        if self._last_wh == (nw, nh) and self._photo is not None:
            try:
                self._photo.paste(pil)
            except Exception:
                self._photo = ImageTk.PhotoImage(pil)
                self._redraw_item(cw, ch)
            else:
                if origin_changed:
                    self._redraw_item(cw, ch)
        else:
            self._photo = ImageTk.PhotoImage(pil)
            self._last_wh = (nw, nh)
            self._redraw_item(cw, ch)
        self._last_frame = frame
        self._rendered_boxes = boxes
        self._rendered_guides = debug_guides
        self._last_canvas_size = (cw, ch)
        return new_frame

    def _update_display_status(self):
        width, height = self._frame_size
        fps = f"  ·  {self._fps:.0f} 帧/秒" if self._fps is not None else ""
        forwarding = "  ·  点击已转发" if self.click_enabled else ""
        status = f"{width} × {height}{fps}"
        self._set_bar(f"预览   {status}{forwarding}")
        if not self.as_game_window and not self.embedded:
            title = f"{self._win_title}  ·  {status}"
            if title == self._status_title:
                return
            try:
                self.window.title(title)
                self._status_title = title
            except Exception:
                pass

    def _redraw_item(self, cw, ch):
        try:
            nw, nh = self._size
            x0, y0 = self._origin
            self.canvas.delete("game_frame")
            self._item = self.canvas.create_image(x0, y0, anchor="nw", image=self._photo,
                                                  tags=("game_frame",))
            # 边缘留一条细框，黑色背景上能看出画面范围
            self.canvas.create_rectangle(x0, y0, x0 + nw, y0 + nh, outline="#1b2a3a",
                                         tags=("game_frame",))
            self.canvas.tag_raise(self._item)
            self.canvas.tag_lower("game_frame")
        except Exception:
            self._item = None

    def _clear_overlay(self):
        if self._overlay_key is not None:
            self.canvas.delete("vision_overlay")
            self._overlay_key = None

    def _update_overlay(self, overlay=None):
        """叠层使用源帧坐标，画面刷新与检测框刷新分别计算。"""
        if overlay is None:
            try:
                overlay = self.get_overlay()
            except Exception:
                overlay = None
        if not overlay:
            self._clear_overlay()
            return
        key = (overlay, self._frame_size, self._size, self._origin)
        if key == self._overlay_key:
            return
        self.canvas.delete("vision_overlay")
        self._overlay_key = key
        source_w, source_h = self._frame_size
        width, height = self._size
        origin_x, origin_y = self._origin
        scale_x, scale_y = width / source_w, height / source_h
        stroke = min(3, max(1, round(2 * min(scale_x, scale_y))))
        margin = stroke // 2
        image_right = origin_x + width - 1
        image_bottom = origin_y + height - 1
        for box in overlay:
            try:
                x, y, w, h, color, label = box
                if w <= 0 or h <= 0:
                    continue
                left = max(origin_x + margin, origin_x + round(x * scale_x))
                top = max(origin_y + margin, origin_y + round(y * scale_y))
                right = min(image_right - margin, origin_x + round((x + w) * scale_x))
                bottom = min(image_bottom - margin, origin_y + round((y + h) * scale_y))
                if left >= right or top >= bottom:
                    continue
                if label in (PREDICTED_FEET, MINIMAP_DOT):
                    self.canvas.create_oval(left, top, right, bottom, outline=color, width=stroke,
                                            tags=("vision_overlay",))
                    if label == PREDICTED_FEET:
                        cx, cy = (left + right) / 2, (top + bottom) / 2
                        self.canvas.create_line(left, cy, right, cy, fill=color, width=stroke,
                                                tags=("vision_overlay",))
                        self.canvas.create_line(cx, top, cx, bottom, fill=color, width=stroke,
                                                tags=("vision_overlay",))
                else:
                    self.canvas.create_rectangle(left, top, right, bottom, outline=color,
                                                 width=stroke, tags=("vision_overlay",))
                if label:
                    tx, ty, anchor = overlay_label_anchor(label, left, top, right, bottom)
                    label_item = self.canvas.create_text(
                        tx, ty, text=label, fill=color, anchor=anchor,
                        font=("Consolas", 8, "bold"),
                        tags=("vision_overlay", "vision_overlay_label"))
                    self._fit_overlay_label(label_item, origin_x, origin_y, image_right, image_bottom)
                    bounds = self.canvas.bbox(label_item)
                    if bounds is not None:
                        backdrop = self.canvas.create_rectangle(*bounds, fill="#111722", outline="",
                                                                tags=("vision_overlay", "vision_overlay_label"))
                        self.canvas.tag_lower(backdrop, label_item)
            except (ValueError, TypeError, OverflowError, tk.TclError):
                continue
        self.canvas.tag_raise("vision_overlay_label")

    def _fit_overlay_label(self, item, left, top, right, bottom):
        bounds = self.canvas.bbox(item)
        if bounds is None:
            return
        x1, y1, x2, y2 = bounds
        if x2 - x1 > right - left or y2 - y1 > bottom - top:
            self.canvas.delete(item)
            return
        dx = min(max(0, left - x1), right - x2)
        dy = min(max(0, top - y1), bottom - y2)
        if dx or dy:
            self.canvas.move(item, dx, dy)

    def _set_bar(self, text):
        if self.bar is None:
            return
        player = self.get_player_status() if self.get_player_status is not None else ""
        if player:
            text = f"{text}  ·  {player}"
        if text == self._bar_text:
            return
        try:
            self.bar.config(text=text)
            self._bar_text = text
        except Exception:
            pass

    def _update_nameplate_thumbnail(self, now, has_frame):
        label = self._nameplate_label
        if label is None or (has_frame and now < self._nameplate_due):
            return
        self._nameplate_due = now + .125
        sample = self.get_nameplate_crop() if has_frame else None
        if sample is None:
            if self._nameplate_sample is not None:
                label.pack_forget()
                label.configure(image="")
                self._nameplate_photo = self._nameplate_sample = None
            return
        caption, crop = sample
        previous = self._nameplate_sample
        if previous is not None and caption == previous[0] and np.array_equal(crop, previous[1]):
            return
        height, width = crop.shape[:2]
        scale = min(2.5, 120 / width, 20 / height)
        pixels = cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        self._nameplate_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)),
                                                  master=label)
        label.configure(text=f"{caption}  ", image=self._nameplate_photo)
        if previous is None:
            label.pack(side="right", before=self.bar)
        self._nameplate_sample = sample

    @property
    def hwnd(self):
        """这个窗口的**顶层** HWND（和 win32gui.FindWindow 拿到的同一个）。

        Tk 的 winfo_id() 是**客户区子窗口**（标题为空），顶层框是它的 parent
        （class=TkTopLevel，标题才是我们设的那个）。刚创建时 parent 可能还没建出来，
        所以这里：① 先 update_idletasks；② 父窗口标题对不上就按"本进程 + 标题"枚举兜底。
        """
        if self.embedded:
            return 0
        try:
            import ctypes
            u = ctypes.WinDLL("user32", use_last_error=True)
            try:
                self.window.update_idletasks()
            except Exception:
                pass
            h = int(self.window.winfo_id())
            p = int(u.GetParent(ctypes.c_void_p(h)) or 0)
            target = p or h
            if self._win_title:
                buf = ctypes.create_unicode_buffer(256)
                u.GetWindowTextW(ctypes.c_void_p(target), buf, 256)
                if buf.value != self._win_title:
                    cand = self._find_top_by_title(self._win_title)
                    if cand:
                        target = cand
            return target
        except Exception:
            return 0

    @staticmethod
    def _find_top_by_title(title):
        """在**本进程**的顶层窗口里按标题找一个（Tk 的 parent 还没建好时的兜底）。"""
        try:
            import ctypes, os
            u = ctypes.WinDLL("user32", use_last_error=True)
            CB = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            my = os.getpid()
            out = []

            def _cb(hwnd, _lp):
                try:
                    pid = ctypes.c_ulong(0)
                    u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
                    if int(pid.value) != my:
                        return True
                    buf = ctypes.create_unicode_buffer(256)
                    u.GetWindowTextW(ctypes.c_void_p(hwnd), buf, 256)
                    if buf.value == title:
                        out.append(int(hwnd))
                except Exception:
                    pass
                return True

            u.EnumWindows(CB(_cb), 0)
            return out[0] if out else 0
        except Exception:
            return 0

    # ---------------- 点击转发 ----------------
    def _on_click(self, e):
        if not self.click_enabled or not callable(self.on_click):
            return
        nw, nh = self._size
        if nw <= 0 or nh <= 0:
            return
        x0, y0 = self._origin
        fx, fy = e.x - x0, e.y - y0
        if fx < 0 or fy < 0 or fx >= nw or fy >= nh:
            return
        # 画面像素 -> 帧坐标（帧源已归一化到参考分辨率）
        W, H = self._frame_size
        px = min(W - 1, fx * W // nw)
        py = min(H - 1, fy * H // nh)
        try:
            self.on_click(px, py)
        except Exception as e:
            self.log("游戏画面窗口点击转发失败：%r" % (e,))
