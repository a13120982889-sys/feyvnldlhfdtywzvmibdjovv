"""Frozen-frame selections for Maple_xfeat character calibration."""

import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


STEPS = (
    ("名牌", "拖动框住自己脚下的名字，留开宠物和其他角色的名字。"),
    ("脚底", "点击角色脚底中央，通常在两脚之间的落地点。"),
    ("身体", "从头顶到脚底框住角色全身，框底对齐刚才选的脚底。"),
    ("特征和朝向", "沿帽子、头发或稳定的服饰轮廓逐点点击，再选择截图中角色的朝向。"),
)


class MapleCalibrationDialog(tk.Toplevel):
    def __init__(self, parent, frame, on_save, theme):
        super().__init__(parent)
        self.title("Maple_xfeat 角色标定")
        self.transient(parent)
        self.configure(bg=theme.BG)
        self.theme = theme
        self.frame = frame.copy()
        self.image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        self.on_save = on_save
        self.step = 0
        self.nameplate = self.feet = self.body = None
        self.polygon = []
        self.closed = False
        self.facing = tk.StringVar(value="")
        self.zoom = 1.0
        self.center = None
        self.drag_from = None
        self.drag_to = None
        self._image_region = None
        self._display_region = None

        top = tk.Frame(self, bg=theme.BG)
        top.pack(fill="x", padx=14, pady=(10, 6))
        self.title_label = tk.Label(top, bg=theme.BG, fg=theme.TEXT, anchor="w",
                                    font=("Microsoft YaHei UI", 13, "bold"))
        self.title_label.pack(fill="x")
        self.hint = tk.Label(top, bg=theme.BG, fg=theme.TEXT2, anchor="w", justify="left",
                             font=("Microsoft YaHei UI", 10))
        self.hint.pack(fill="x", pady=(2, 0))

        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        image_w, image_h = self.image.size
        ratio = min(1.0, max(250, screen_w - 115) / image_w, max(180, screen_h - 260) / image_h)
        self.canvas = tk.Canvas(self, bg=theme.INSET, width=round(image_w * ratio),
                                height=round(image_h * ratio), cursor="crosshair", takefocus=True,
                                highlightthickness=1, highlightbackground=theme.BORDER,
                                highlightcolor=theme.ACCENT)
        self.canvas.pack(fill="both", expand=True, padx=14)
        self.canvas.bind("<Configure>", self._render)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<ButtonRelease-3>", self._close_polygon)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Return>", lambda event: self._advance())
        self.canvas.bind("<BackSpace>", self._undo_polygon)

        tools = tk.Frame(self, bg=theme.BG)
        tools.pack(fill="x", padx=14, pady=(5, 0))
        self.zoom_button = self._button(tools, "恢复全图", self._reset_zoom)
        self.zoom_button.pack(side="left")
        tk.Label(tools, text="滚轮缩放画面", bg=theme.BG, fg=theme.TEXT2,
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=8)
        self.facing_controls = tk.Frame(tools, bg=theme.BG)
        tk.Label(self.facing_controls, text="人物朝向", bg=theme.BG, fg=theme.TEXT,
                 font=("Microsoft YaHei UI", 10)).pack(side="left", padx=(0, 5))
        for value, label in (("left", "面向左"), ("right", "面向右")):
            tk.Radiobutton(self.facing_controls, text=label, value=value, variable=self.facing,
                           bg=theme.BG, fg=theme.TEXT, selectcolor=theme.INSET,
                           activebackground=theme.BG, activeforeground=theme.ACCENT,
                           highlightcolor=theme.ACCENT).pack(side="left", padx=3)
        self.facing.trace_add("write", lambda *_: self._update_buttons())

        bar = tk.Frame(self, bg=theme.BG)
        bar.pack(fill="x", padx=14, pady=(8, 12))
        self.back_button = self._button(bar, "上一步", self._back)
        self.back_button.pack(side="left")
        self._button(bar, "重选当前", self._reset_current).pack(side="left", padx=6)
        self.next_button = self._button(bar, "下一步", self._advance, primary=True)
        self.next_button.pack(side="right")
        self._button(bar, "取消", self.destroy).pack(side="right", padx=6)
        self.bind("<Escape>", lambda event: self.destroy())
        self.minsize(min(round(image_w * ratio) + 28, 650), 350)
        self._show_step()
        self.canvas.focus_set()
        self.grab_set()

    def _button(self, parent, text, action, primary=False):
        theme = self.theme
        return tk.Button(parent, text=text, command=action, padx=12, pady=4,
                         bg=theme.ACCENT if primary else theme.SURFACE,
                         fg=theme.BG if primary else theme.TEXT,
                         activebackground=theme.ACCENT, activeforeground=theme.BG,
                         disabledforeground=theme.TEXT2, highlightcolor=theme.ACCENT,
                         font=("Microsoft YaHei UI", 10), relief="flat", bd=0)

    def _show_step(self):
        name, hint = STEPS[self.step]
        self.title_label.configure(text=f"{self.step + 1} / {len(STEPS)}   {name}")
        self.hint.configure(text=hint, fg=self.theme.TEXT2)
        if self.step == 3:
            self.facing_controls.pack(side="right")
        else:
            self.facing_controls.pack_forget()
        self._update_buttons()
        self._draw_annotations()
        self.canvas.focus_set()

    def _ready(self):
        if self.step < 3:
            return (self.nameplate, self.feet, self.body)[self.step] is not None
        return self._valid_polygon() and bool(self.facing.get())

    def _update_buttons(self):
        self.back_button.configure(state="normal" if self.step else "disabled")
        self.next_button.configure(text="保存标定" if self.step == 3 else "下一步",
                                   state="normal" if self._ready() else "disabled")
        self.zoom_button.configure(state="normal" if self.zoom > 1 else "disabled")

    def _advance(self):
        if not self._ready():
            return
        if self.step < 3:
            self.step += 1
            self._show_step()
            return
        try:
            if not self.on_save(self.frame, self.nameplate, self.feet, self.body,
                                tuple(self.polygon), self.facing.get()):
                raise ValueError("标定未保存，请检查选框和特征区域。")
        except Exception as error:
            messagebox.showerror("标定保存失败", str(error), parent=self)
            return
        self.destroy()

    def _back(self):
        if self.step:
            self.step -= 1
            self._show_step()

    def _reset_current(self):
        if self.step == 0:
            self.nameplate = None
        elif self.step == 1:
            self.feet = None
        elif self.step == 2:
            self.body = None
        else:
            self.polygon.clear()
            self.closed = False
        self.drag_from = self.drag_to = None
        self._show_step()

    def _render(self, event=None):
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if canvas_w < 5 or canvas_h < 5:
            return
        image_w, image_h = self.image.size
        crop_w, crop_h = round(image_w / self.zoom), round(image_h / self.zoom)
        cx, cy = self.center or (image_w / 2, image_h / 2)
        left = round(max(0, min(cx - crop_w / 2, image_w - crop_w)))
        top = round(max(0, min(cy - crop_h / 2, image_h - crop_h)))
        fit = min(canvas_w / crop_w, canvas_h / crop_h)
        width, height = max(1, round(crop_w * fit)), max(1, round(crop_h * fit))
        x, y = (canvas_w - width) // 2, (canvas_h - height) // 2
        self._image_region = (left, top, crop_w, crop_h)
        self._display_region = (x, y, width, height)
        view = self.image.crop((left, top, left + crop_w, top + crop_h))
        self.photo = ImageTk.PhotoImage(view.resize((width, height), Image.Resampling.BILINEAR),
                                       master=self)
        self.canvas.delete("capture")
        self.canvas.create_image(x, y, image=self.photo, anchor="nw", tags="capture")
        self.canvas.tag_lower("capture")
        self._draw_annotations()

    def _image_point(self, event, *, clamp=False):
        if self._display_region is None:
            return None
        x, y, width, height = self._display_region
        if not clamp and not (x <= event.x < x + width and y <= event.y < y + height):
            return None
        left, top, crop_w, crop_h = self._image_region
        local_x = min(crop_w - 1, max(0, round((event.x - x) * crop_w / width)))
        local_y = min(crop_h - 1, max(0, round((event.y - y) * crop_h / height)))
        return left + local_x, top + local_y

    def _display_point(self, point):
        left, top, crop_w, crop_h = self._image_region
        x, y, width, height = self._display_region
        return x + (point[0] - left) * width / crop_w, y + (point[1] - top) * height / crop_h

    def _wheel(self, event):
        anchor = self._image_point(event)
        if anchor is None or not event.delta:
            return
        self.zoom = max(1.0, min(5.0, self.zoom * (1.4 if event.delta > 0 else 1 / 1.4)))
        self.center = anchor
        self._render()
        self._update_buttons()

    def _reset_zoom(self):
        self.zoom, self.center = 1.0, None
        self._render()
        self._update_buttons()

    def _press(self, event):
        point = self._image_point(event)
        if point is None:
            return
        self.canvas.focus_set()
        if self.step in (0, 2):
            self.drag_from = self.drag_to = point
        elif self.step == 1:
            self.feet = point
        elif not self.closed:
            x, y, w, h = self.body
            if not (x <= point[0] < x + w and y <= point[1] < y + h):
                self.hint.configure(text="特征轮廓请画在身体框内。", fg=self.theme.WARN)
                return
            if point not in self.polygon:
                self.polygon.append(point)
        self._draw_annotations()
        self._update_buttons()

    def _drag(self, event):
        if self.drag_from is not None:
            self.drag_to = self._image_point(event, clamp=True)
            self._draw_annotations()

    def _release(self, event):
        if self.drag_from is None:
            return
        self._drag(event)
        x0, y0 = self.drag_from
        x1, y1 = self.drag_to
        self.drag_from = self.drag_to = None
        width, height = abs(x1 - x0), abs(y1 - y0)
        min_w, min_h = (15, 8) if self.step == 0 else (12, 18)
        if width < min_w or height < min_h:
            self.hint.configure(text="选框太小，请放大画面后重选。", fg=self.theme.WARN)
        else:
            rect = (min(x0, x1), min(y0, y1), width, height)
            if self.step == 0:
                if self.nameplate and self.nameplate != rect:
                    self.feet = self.body = None
                    self.polygon.clear()
                    self.closed = False
                    self.facing.set("")
                self.nameplate = rect
            else:
                if self.body != rect:
                    self.polygon.clear()
                    self.closed = False
                self.body = rect
            self.hint.configure(text=STEPS[self.step][1], fg=self.theme.TEXT2)
        self._draw_annotations()
        self._update_buttons()

    def _valid_polygon(self):
        if self.body is None or len(self.polygon) < 3:
            return False
        x, y, w, h = self.body
        native = np.asarray(self.polygon, np.int32) - np.asarray((x, y), np.int32)
        if (native < 0).any() or (native >= (w, h)).any():
            return False
        if min(cv2.boundingRect(native)[2:]) < 8:
            return False
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [native], 1)
        return cv2.countNonZero(mask) >= 80

    def _close_polygon(self, event=None):
        if self.step == 3 and self._valid_polygon():
            self.closed = True
            self._draw_annotations()

    def _undo_polygon(self, event=None):
        if self.step == 3 and self.polygon:
            self.polygon.pop()
            self.closed = False
            self._draw_annotations()
            self._update_buttons()

    def _draw_annotations(self):
        if self._display_region is None:
            return
        self.canvas.delete("selection")
        for rect, color in ((self.nameplate, self.theme.ORANGE), (self.body, self.theme.ACCENT)):
            if rect is not None:
                x, y, w, h = rect
                self.canvas.create_rectangle(*self._display_point((x, y)),
                                             *self._display_point((x + w, y + h)),
                                             outline=color, width=2, tags="selection")
        if self.feet is not None:
            x, y = self._display_point(self.feet)
            for dx, dy in ((7, 0), (0, 7)):
                self.canvas.create_line(x - dx, y - dy, x + dx, y + dy,
                                        fill=self.theme.ORANGE, width=2, tags="selection")
        if self.drag_from is not None:
            self.canvas.create_rectangle(*self._display_point(self.drag_from),
                                         *self._display_point(self.drag_to), dash=(4, 3),
                                         outline=self.theme.GOOD, width=2, tags="selection")
        if self.polygon:
            points = [self._display_point(p) for p in self.polygon]
            for x, y in points:
                self.canvas.create_oval(x - 2, y - 2, x + 2, y + 2,
                                       fill=self.theme.GOOD, outline="", tags="selection")
            if self.closed:
                points.append(points[0])
            if len(points) >= 2:
                self.canvas.create_line(*[v for pt in points for v in pt], fill=self.theme.GOOD,
                                        width=2, tags="selection")
