# -*- coding: utf-8 -*-
"""Capture and preview observations from the standalone role and monster detectors."""
import json, math, os, time, threading
from itertools import islice
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk, messagebox
import cv2, numpy as np
from PIL import Image, ImageTk
from mss import MSS
import win32gui

if __package__:
    from .fairy_sprite_proof import FairyOwnerCalibration
    from .game_view import COMBAT_PREVIEW_HOLD, MINIMAP_DOT, PREDICTED_FEET, PreviewContinuity, PreviewFrame, PreviewGuides, draw_preview, overlay_label_anchor
    from .hybrid_preview import HybridMonsterPreview
    from .nearby_mob_detector import (NearbyMobDetector, PERION_MAPS, REGIONAL_OVERLAP_MAPS, TOMB_III,
                                      filter_avatar_copies)
    from .standalone_role import (STATIONARY_WORLD_ESTIMATE_MAX_AGE, RoleEstimateDiagnostic,
                                  StandaloneRoleTracker)
    from .standalone_role_assets import StandaloneRoleAssets
    from .standalone_role_geometry import StandaloneRoleGeometry
    from .raffle_pose_gate import PRIMEVAL_FOREST_III, RafflePoseGate
    from .roi_manager import attack_box_bounds
    from .tomb_scenery import TOMB_I, filter_tomb_group_duplicates, filter_tomb_scenery
    from .tomb_health_bar import has_monster_health_bar
    from .monster_tracker import CloseTargetTracker
else:
    from fairy_sprite_proof import FairyOwnerCalibration
    from game_view import COMBAT_PREVIEW_HOLD, MINIMAP_DOT, PREDICTED_FEET, PreviewContinuity, PreviewFrame, PreviewGuides, draw_preview, overlay_label_anchor
    from vision_module.hybrid_preview import HybridMonsterPreview
    from nearby_mob_detector import (NearbyMobDetector, PERION_MAPS, REGIONAL_OVERLAP_MAPS, TOMB_III,
                                     filter_avatar_copies)
    from vision_module.standalone_role import (STATIONARY_WORLD_ESTIMATE_MAX_AGE, RoleEstimateDiagnostic,
                                              StandaloneRoleTracker)
    from vision_module.standalone_role_assets import StandaloneRoleAssets
    from vision_module.standalone_role_geometry import StandaloneRoleGeometry
    from raffle_pose_gate import PRIMEVAL_FOREST_III, RafflePoseGate
    from roi_manager import attack_box_bounds
    from tomb_scenery import TOMB_I, filter_tomb_group_duplicates, filter_tomb_scenery
    from tomb_health_bar import has_monster_health_bar
    from monster_tracker import CloseTargetTracker

BASE_DIR = Path(__file__).resolve().parent
ASSET_ROOT = BASE_DIR / "vision_assets"
ASSET_DIR = ASSET_ROOT / "assets"
MONSTERS_JSON = ASSET_ROOT / "monsters.json"
_PREVIEW_HANDOFF_SECONDS = .075
_GROUP_DIAGNOSTIC_BOX_LIMIT = 8
_PATROL_STOP_FRAME_MAX_AGE = .25


class _GroupCandidateTrace:
    """Keep one frame's bounded candidate and recovery evidence out of attack decisions."""

    def __init__(self, raw, confirmed, reference_frame):
        self.raw_count = len(raw or ())
        self.raw_boxes = self._sample_boxes(raw)
        self.detailed = not confirmed
        self.reference_frame = reference_frame
        self._previous_boxes = self.raw_boxes
        self.stages = []
        status = "skipped_model_gate" if confirmed else "skipped_unconfirmed"
        self.recoveries = {
            name: {"status": status, "count": 0, "boxes": ()}
            for name in ("nearby_update", "group_preview")
        }

    @staticmethod
    def _box(mob):
        try:
            x, y, width, height = map(int, mob[1:5])
        except (IndexError, OverflowError, TypeError, ValueError):
            return None
        return x, y, width, height

    @classmethod
    def _sample_boxes(cls, mobs):
        return tuple(dict.fromkeys(
            box for mob in islice(mobs or (), _GROUP_DIAGNOSTIC_BOX_LIMIT)
            if (box := cls._box(mob)) is not None
        ))

    def stage(self, name, mobs):
        if not self.detailed:
            return
        removed = set(self._previous_boxes)
        for mob in mobs or ():
            if not removed:
                break
            removed.discard(self._box(mob))
        self.stages.append({
            "name": name,
            "count": len(mobs or ()),
            "removed_boxes": tuple(box for box in self._previous_boxes if box in removed),
        })
        self._previous_boxes = self._sample_boxes(mobs)

    def recovery(self, name, mobs):
        self.recoveries[name] = {
            "status": "returned_candidates" if mobs else "called_no_current_candidate",
            "count": len(mobs or ()),
            "boxes": self._sample_boxes(mobs),
        }

    @staticmethod
    def _center_in(box, bounds):
        if bounds is None:
            return None
        x, y, width, height = box
        left, top, right, bottom = bounds
        return left <= x + width * .5 <= right and top <= y + height * .5 <= bottom

    def finish(self, owner, bounds, reference, reference_bounds, projection, projection_bounds, live):
        self.stage("attack_box_center", live)
        return {
            "owner_bbox": tuple(owner) if owner is not None else None,
            "attack_bounds": bounds,
            "last_confirmed_bbox": tuple(reference) if reference is not None else None,
            "last_confirmed_bounds": reference_bounds,
            "last_confirmed_frame": self.reference_frame if reference is not None else None,
            "projected_bbox": projection,
            "projected_bounds": projection_bounds,
            "raw_count": self.raw_count,
            "raw_boxes": self.raw_boxes,
            "final_count": len(live),
            "final_boxes": self._sample_boxes(live),
            "raw_box_votes": tuple(
                {"box": box, "in_actual": self._center_in(box, bounds),
                 "in_last_confirmed": self._center_in(box, reference_bounds),
                 "in_projection": self._center_in(box, projection_bounds)}
                for box in self.raw_boxes
            ) if self.detailed else (),
            "stages": tuple(self.stages),
            "recoveries": self.recoveries,
        }


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """Unicode 安全读图：Windows 下 cv2.imread 遇到中文/非 ASCII 路径会返回 None，
    改用 np.fromfile + cv2.imdecode，保证打包后放在中文目录也能读到视觉素材。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data is None or data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


DEFAULT_CONFIG = {
    "hybrid_monster_preview": True,
    "selected_monsters": [],
    "bottom_ui_px": 60,   # 2026-10-08(用户实测图): 135 切太多 -> 角色站最底下锁不到; 真实 UI 条约 60px
    "roi_left": 300, "roi_right": 300, "roi_top": 150, "roi_bottom": 110,
    "perf_debug": False,
    # ★ 2026-10-14（用户要求）：关预览**不再降速**，这个键已废弃（保留只为兼容旧配置）
    "worker_fps_hidden": 30.0,
    # ★ 2026-10-01：模型输入方式（用户方案）。
    #   crop640  = 以玩家紫框为中心裁 640x640 原样送模型（缩放 1.000，零重采样；默认）
    #   fullframe= 旧行为：整帧 letterbox 到 640（缩放 0.468）
    "yolo_input_mode": "fullframe",
    "monster_interval": 3,              # 每几帧跑一次 YOLO（中间复用上次结果）
    # ===== 立即锁定 + 短锁定期 + 定向复检 =====
    "track_new_lock_sec": 0.5,          # 模型一报出来就先锁这么久（期间没再报也补框）
    "track_verify_every": 4,            # 每几帧对"待确认"目标做一次定向复检
    "track_verify_tries": 4,            # 复检几次都没命中 -> 判为假目标
    "track_verify_hits": 1,             # 命中几次算确认
    "track_verify_pad": 0.6,            # 复检时把框往外扩多少（按框宽高的比例）
    "track_pred_decay": 0.88,           # 补框时速度逐帧衰减（防止框一路飘走）
    "track_pred_max_drift": 70.0,       # 补框累计漂移上限(px)          # 预览隐藏时的识别帧率（原来 8，跟不上的主因）
    "monster_threshold": 0.58,
    "monster_raw_threshold": 0.58,
    "monster_candidate_threshold": 0.66,
    "monster_confirm_threshold": 0.66,
    # 尺寸过滤：比这还小的框直接丢掉。实测 1035 个真实怪物框，最小高 21px，
    # 所以卡在 40/14：比玩家宠物还小的目标一律不识别（以宠物框高 40px 为基准线），专门挡金币/掉落物这种小块。
    "monster_min_h": 16,
    "monster_min_w": 8,
    # 跟宠过滤：宠物贴着玩家、和玩家完全同步移动；真怪不会和玩家保持固定偏移
    "pet_filter": True,           # 跟宠过滤：宠物相对玩家偏移固定 -> 判为宠物（960 模型会看见宠物，必须开着）
    "pet_radius": 110,        # 只看离玩家这么近的目标
    "pet_jitter": 7.0,        # 相对玩家的偏移抖动量小于这个算"完全同步"
    "pet_player_move": 25.0,  # 玩家这段窗口里至少要移动这么多才判得出来
    "pet_frames": 8,          # 观察多少帧
    "monster_strong_threshold": 0.8,
    "monster_motion_threshold": 22,
    "monster_diff_persistence": 2,
    "monster_track_missed": 7,
    "monster_max_tracks": 12,
    "monster_min_area": 120,
    "monster_max_area": 7000,
    "monster_min_size": 14,
    "monster_max_w": 180,
    "monster_max_h": 180,
    "monster_camera_max_shift": 120,
    "monster_search_pad": 28,
    "monster_scale_lo": 0.82,
    "monster_scale_hi": 1.18,
    "monster_vote_min_templates": 2,
    "monster_platform_y_tol": 90,
    "detector_backend": "yolo",
    "yolo_model_path": "best_640.onnx",
    # 可选 CW ONNX 文件（绝对路径或相对 vision_assets）。留空时沿用原模型选择。
    "yolo_cw_model": "",
    "yolo_conf": 0.85,
    "yolo_imgsz": 640,
    "yolo_max_det": 20,
    "yolo_self_lock_conf": 0.5,
    "yolo_level_filter": True,
    "yolo_height_attack_max": 80,
    "yolo_threads": 0,
    # ===== 怪物轨迹跟踪（稳定框 / 抗短暂遮挡 / 真死亡才移除）=====
    "track_enable": False,
    "track_iou": 0.20,
    "track_max_dist": 90,
    "track_max_miss": 8,
    "track_max_vx": 30.0,
    "track_smooth": 0.45,
    "track_min_pred_hits": 4,
    "track_pred_min_score": 0.45,
    "track_pred_min_ratio": 0.4,
    # ★★★ 2026-10-14（用户要求）：**预览和识别分开** ——
    #   preview_fps 只管"预览窗口画多少帧"（默认 20）；识别/模型走 recog_fps（默认 30）。
    #   以前两者共用 preview_fps，一降预览就把识别也降了。
    "preview_fps": 20,
    "recog_fps": 30,
    "preview_width": 540,
    "preview_height": 250,
    "preview_deadzone_x": 70,
    "preview_deadzone_y": 50,
}


def load_json(path, default):
    # 用 utf-8-sig 兜住 BOM：PowerShell 5.1 的 Set-Content -Encoding UTF8 会写 BOM，
    # 用 utf-8 读会抛异常并静默回退默认值（实测因此丢过用户配置）
    try:
        if path.exists():
            v = None
            for enc in ("utf-8-sig", "utf-8", "gbk"):
                try:
                    with path.open("r", encoding=enc) as f:
                        v = json.load(f)
                    break
                except Exception:
                    continue
            out = dict(default)
            if isinstance(v, dict): out.update(v)
            return out
    except Exception:
        pass
    return dict(default)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    # 写前留一份上一版
    try:
        if path.exists():
            import shutil as _sh
            pass   # 不再生成 .bak（保持目录干净）
    except Exception:
        pass
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def si(v, d):
    try: return int(v)
    except Exception: return d



def vision_cfg_path(config_dir):
    """vision_config.json 的存放位置：放在 _data 子目录里，保持程序根目录干净。
    目录不存在会自动创建。"""
    d = Path(config_dir) / "_data"
    try:
        d.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(str(d), 0x02)   # FILE_ATTRIBUTE_HIDDEN
    except Exception:
        pass
    return d / "vision_config.json"


class GameCapture:
    """取帧入口。默认 mss 抓游戏窗口。

    ★ 传了 source 就改用「画面来源」（采集卡 / 局域网推流 / 录像）——
      上层（识别、预览）一行都不用改，因为 grab() 的语义完全一样：
      返回一张已归一化到 1366x768 的 BGR 图。

    注意：source 由创建者持有（App），这里**不负责关闭它**，
    否则主线程和 worker 共用同一个 source 时会互相把对方的连接关掉。
    """

    def __init__(self, hwnd, source=None):
        self.hwnd = int(hwnd) if hwnd else 0
        self.source = source
        # ★ 2026-10-14：mss 改成**懒加载**（下面 grab 里会按需创建）——
        #   DXGI 可用时就不必再持有 GDI 的桌面 DC；不可用时照旧自动建 mss。
        self.sct = None
        self.cap_kind = None      # ★ 采集方式（dxgi / mss），首次成功抓帧后由主程序读取

    def geometry(self):
        if self.source is not None:
            sz = self.source.raw_size()
            return (0, 0, int(sz[0]), int(sz[1])) if sz else None
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            return None
        x, y = win32gui.ClientToScreen(self.hwnd, (0, 0))
        r = win32gui.GetClientRect(self.hwnd)
        return int(x), int(y), int(r[2]), int(r[3])

    def grab(self):
        if self.source is not None:
            return self.source.grab()
        g = self.geometry()
        if not g: return None
        x, y, w, h = g
        if w <= 0 or h <= 0: return None
        # ★★★ 2026-10-14（用户要求）：**DXGI 优先**（N 卡/本机会话上快数倍，
        #   而且直接给 BGR，省掉一次 BGRA->BGR 转换）。规则和过测谎 runner 一致：
        #   本机不支持 / 拿不到帧 -> **自动回退 mss**，绝不影响可用性。
        _dx = self._grab_dxcam(x, y, w, h)
        if _dx is not None:
            self.cap_kind = "dxgi"      # ★ 供主程序"连接后报一条采集方式"用
            return _dx
        self.cap_kind = "mss"
        # ★★ 2026-10-11（用户实测：挂机几小时后日志被 BitBlt 刷爆）：
        #   mss 的桌面 DC 是建对象时缓存的 ——
        #   锁屏 / 显示器休眠 / 远程桌面断开会话 / 分辨率或显卡驱动被重置之后，
        #   这个 DC 会失效，于是 BitBlt 每一帧都失败，**不重建就永远不会自愈**。
        #   这里连续失败到阈值就把旧 mss 关掉重建一个；
        #   重建做 3 秒节流，避免失败时疯狂新建 mss 反而漏 GDI。
        if self.sct is None:
            try:
                self.sct = MSS()
            except Exception:
                return None
        try:
            raw = np.asarray(self.sct.grab({"left": x, "top": y, "width": w, "height": h}))
        except Exception as e:
            self._grab_fails = getattr(self, "_grab_fails", 0) + 1
            self._last_grab_err = e
            if (self._grab_fails >= 3
                    and (time.time() - getattr(self, "_last_sct_rebuild", 0.0)) >= 3.0):
                self._last_sct_rebuild = time.time()
                self._rebuild_sct()
            raise
        self._grab_fails = 0
        self._last_grab_err = None
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    def _init_dxcam(self):
        """懒加载 dxcam（**只尝试一次**）。成功返回 True。

        有些环境 create() 能成功但 grab() 永远返回 None（远程桌面/虚拟显示），
        所以这里会试抓几帧确认真能出图 —— 不行就永久回退 mss，不再反复尝试。
        """
        if getattr(self, "_dx_tried", False):
            return getattr(self, "_dx", None) is not None
        self._dx_tried = True
        self._dx = None
        try:
            import dxcam
            _c = dxcam.create(output_color="BGR")
            for _ in range(5):
                if _c.grab(region=(0, 0, 64, 64)) is not None:
                    self._dx = _c
                    break
                time.sleep(0.02)
        except Exception:
            self._dx = None
        return self._dx is not None

    def _grab_dxcam(self, x, y, w, h):
        """用 DXGI 抓一帧（已是 BGR）；不可用/失败返回 None（调用方回退 mss）。"""
        try:
            if not self._init_dxcam():
                return None
            fr = self._dx.grab(region=(int(x), int(y), int(x + w), int(y + h)))
            if fr is None:
                return None
            return fr
        except Exception:
            return None

    def _rebuild_sct(self):
        """抓屏失败后重建 mss 实例。

        DC 失效（锁屏/休眠/远程桌面/分辨率切换）后，这是唯一能自愈的办法。
        """
        try:
            if self.sct is not None:
                self.sct.close()
        except Exception:
            pass
        try:
            self.sct = MSS()
            self._grab_fails = 0
        except Exception:
            self.sct = None

    def close(self):
        # 只关自己创建的 mss；source 归 App 所有，由 App 关
        try:
            if self.sct is not None:
                self.sct.close()
        except Exception:
            pass

class _PipelineCapture:
    """★ 2026-10-17（用户要求）：抓屏与推理并行（流水线）。接口和 GameCapture 一致。

    为什么要它：worker 原来的节奏是「抓屏 + 推理」**串行** ——
    本机实测 mss 抓整帧 1366x768 要 20.7ms、DML 推理 18.9ms，加起来 ≈40ms/帧，
    也就是 **25fps 封顶**，档位设多少都上不去。

    抓屏（mss / dxcam，都是 C 扩展）和推理（onnxruntime 的 C++）执行时都会
    **释放 GIL**，所以完全可以重叠：后台线程一直抓最新帧，worker 直接拿现成的帧
    去推理，省掉每帧的抓屏等待。

    代价（都不大）：
      · 推理用的是"最新那一帧"，结果比串行版晚约一帧（~20ms）—— 对脚本无感；
      · 抓屏线程会多占一点 CPU，但抓屏的**总开销不变**，只是藏到了推理后面；
      · 连续抓帧可能重复抓到同一帧（游戏画面还没更新）—— 对识别无影响；
      · 每个线程各持**独立**采集器（mss 实例不能跨线程共用，与后端既有约定一致）。

    max_fps 是给抓屏线程封顶用的：抓得比消费者快只会白造垃圾（每帧一个几 MB 的
    数组），所以按"目标帧率 × 1.25"限速，不给 GC 添乱。
    """

    def __init__(self, hwnd, source=None, max_fps=45.0):
        self._cap = GameCapture(hwnd, source=source)
        self._lock = threading.Lock()
        self._frame = None
        self._frame_t = 0.0        # ★ 帧的时间戳：用来判断"帧是不是太旧了"
        self._stop = threading.Event()
        try:
            _f = float(max_fps)
        except Exception:
            _f = 45.0
        self._period = 1.0 / max(8.0, min(240.0, _f))
        self._th = threading.Thread(target=self._run, name="VisionCapture", daemon=True)
        self._th.start()

    @property
    def source(self):
        return getattr(self._cap, "source", None)

    @property
    def cap_kind(self):
        return getattr(self._cap, "cap_kind", None)

    def _run(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                f = self._cap.grab()
            except Exception:
                f = None
            if f is not None:
                with self._lock:
                    self._frame = f
                    self._frame_t = time.time()
            _dt = self._period - (time.time() - t0)
            if _dt > 0:
                self._stop.wait(_dt)

    # 帧"新鲜度"阈值：超过这个时间没有新帧，就认为抓屏在持续失败。
    #   ★ 必须有这一条：否则锁屏/休眠/游戏最小化之后，抓屏线程一直抛异常，
    #     而 grab() 还会把**最后一帧好帧**一直交出去，上层就永远检测不到
     #     "抓屏失败"，预览画面冻住却显示一切正常。
    STALE_SEC = 1.0

    def _fresh(self, now):
        with self._lock:
            f, t = self._frame, self._frame_t
        if f is not None and (now - t) <= self.STALE_SEC:
            return f
        return None

    def grab(self):
        """取最新一帧；没有新鲜帧时短等一下，仍没有就返回 None。

        返回 None 会让上层走**既有的**"抓屏失败"分支（节流日志 + 退避 + 状态显示），
        语义和串行版完全一致；刚启动那一下也靠这个短等来避免误判。
        """
        f = self._fresh(time.time())
        if f is not None:
            return f
        _deadline = time.time() + 0.5
        while time.time() < _deadline and not self._stop.is_set():
            time.sleep(0.005)
            f = self._fresh(time.time())
            if f is not None:
                return f
        return None

    def close(self):
        try:
            self._stop.set()
        except Exception:
            pass
        try:
            if self._th is not None and self._th.is_alive():
                self._th.join(timeout=1.0)
        except Exception:
            pass
        try:
            self._cap.close()
        except Exception:
            pass

def _iou4(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1.0, aw * ah + bw * bh - inter)


class PetFilter:
    """跟宠过滤：宠物始终贴着玩家、和玩家**完全同步**地移动。

    判据（只看"相对玩家的屏幕偏移"，不看绝对坐标）：
      · 某个"怪"相对玩家的偏移，最近 N 帧里几乎不变（抖动 < jitter）
      · 且这段窗口里玩家自己确实移动了（> min_move）
        -> 它跟着玩家一起走，是宠物，不是怪

    为什么这样判：
      · 真怪自己走，不会和玩家保持固定偏移
      · 地图纹理是世界静止的，玩家一走它的屏幕偏移就变 -> 不会被误杀
    注意：这条只认"我们自己的宠物"。别人的宠物跟着别人走，判不出来（那要靠负样本）。
    """

    def __init__(self, cfg=None, log=None):
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get("pet_filter", True))
        self.radius = float(cfg.get("pet_radius", 110))
        self.jitter = float(cfg.get("pet_jitter", 7.0))
        self.min_move = float(cfg.get("pet_player_move", 25.0))
        self.need = max(4, int(cfg.get("pet_frames", 8)))
        self.log = log or (lambda s: None)
        self.hist = []          # 每帧 (玩家中心x, 玩家中心y, [(dx,dy)...])
        self.killed = 0

    def reset(self):
        self.hist = []

    def update(self, st, mobs):
        if not self.enabled or st is None or getattr(st, "bbox", None) is None:
            return mobs
        try:
            pb = st.bbox
            pcx = float(pb[0]) + float(pb[2]) * 0.5
            pcy = float(pb[1]) + float(pb[3]) * 0.5
            offs = []
            for m in mobs:
                mx = float(m[1]) + float(m[3]) * 0.5
                my = float(m[2]) + float(m[4]) * 0.5
                offs.append((mx - pcx, my - pcy))
            self.hist.append((pcx, pcy, offs))
            if len(self.hist) > self.need:
                self.hist = self.hist[-self.need:]
            if len(self.hist) < self.need:
                return mobs
            px0, py0 = self.hist[0][0], self.hist[0][1]
            moved = math.hypot(pcx - px0, pcy - py0)
            if moved < self.min_move:
                return mobs                      # 玩家没怎么动 -> 判不出来，先放过
            out = []
            for m, (ox, oy) in zip(mobs, offs):
                if math.hypot(ox, oy) > self.radius:
                    out.append(m); continue      # 离玩家太远 -> 不可能是跟宠
                cnt = 0
                for (_x, _y, o) in self.hist[:-1]:
                    if any(abs(ox - a) <= self.jitter and abs(oy - b) <= self.jitter
                           for a, b in o):
                        cnt += 1
                if cnt >= self.need - 2:         # 几乎每一帧都在同一偏移 -> 跟宠
                    self.killed += 1
                    continue
                out.append(m)
            return out
        except Exception:
            return mobs



@dataclass
class PlayerState:
    bbox: object = None
    score: float = 0.0
    locked: bool = False
    predicted: bool = False
    search_mode: str = "初始化"
    face: str = ""
    face_score: float = 0.0       # 胜出那一侧的相似度
    face_margin: float = 0.0      # 左分 - 右分的绝对值，越大越可信
    nameplate_status: str = ""
    nameplate_center_x: float | None = None
    nameplate_body_bbox: tuple | None = None
    role_identity: str | None = None
    nameplate_tag_box: tuple | None = None
    nameplate_template: np.ndarray | None = field(default=None, repr=False, compare=False)
    last_confirmed_bbox: tuple | None = None
    feet_point: tuple | None = None
    yellow_status: str = ""
    feature_bbox: tuple | None = None
    search_bbox: tuple | None = None
    predicted_feet: tuple | None = None
    minimap_dot: tuple | None = None
    minimap_world_sample: tuple[float, float, float] | None = None
    prediction_source: str = ""
    world_prediction_age_s: float | None = None
    extended_world_estimate: bool = False
    directional_stationary_estimate: bool = False
    certified_stationary_world: bool = False
    patrol_stop_feet: tuple[float, float] | None = None
    estimate_diagnostic: RoleEstimateDiagnostic | None = None
    lost_stationary_owner: tuple[tuple, float] | None = None
    world_prediction_limit_s: float = STATIONARY_WORLD_ESTIMATE_MAX_AGE
    pose_status: str = ""
    feature_score: float | None = None

    def foot(self):
        if self.feet_point is not None:
            return self.feet_point
        if self.bbox is None: return None
        x, y, w, h = self.bbox
        return int(x + w * 0.5), int(y + h * 0.96)


@dataclass
class MonsterTrack:
    bbox: tuple
    score: float
    age: int = 1
    missed: int = 0
    confirmed: bool = False

    def center(self):
        x,y,w,h=self.bbox; return x+w*.5,y+h*.5


class MonsterDetector:
    """通用怪物检测 v11。

    关键设计：
    1. 怪物候选必须来自真实怪物精灵模板，不再允许“帧差运动前景”单独产生怪物。
    2. 使用同一种怪物的多帧精灵做“投票”：同一个位置如果得到多个独立动画帧支持，才认为是真目标。
    3. 尺寸以“每个参考精灵自身尺寸”为基准，而不是把所有怪物混成一个全局尺寸下限。
    4. 采用 CCOEFF 外观、边缘、前景像素、颜色直方图、轮廓形状的联合评分。
    5. 相机移动只参与运动/跟踪诊断，不直接制造候选，从根上避免镜头滚动把树纹理当怪物。
    6. 已确认目标使用短期轨迹记忆，避免一帧抖动造成框闪烁。
    """
    def __init__(self, config_dir, log):
        self.config_dir=Path(config_dir)
        self.cfg_path=vision_cfg_path(self.config_dir)
        self.cfg=load_json(self.cfg_path,DEFAULT_CONFIG)
        self.log=log
        self.monsters=[]
        self.by_id={}
        self.frame_id=0
        self.prev_gray=None
        self.last_camera_shift=(0.0,0.0)
        self.motion_mask=None
        self.tracks=[]
        self.stats={"raw":0,"size_reject":0,"appearance_reject":0,"vote_reject":0,"confirmed":0}
        self.reload()

    def meta(self):
        try:
            with MONSTERS_JSON.open("r",encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    @staticmethod
    def _iou(a,b):
        ax,ay,aw,ah=a; bx,by,bw,bh=b
        ix=max(0,min(ax+aw,bx+bw)-max(ax,bx)); iy=max(0,min(ay+ah,by+bh)-max(ay,by))
        inter=ix*iy
        return inter/max(1,aw*ah+bw*bh-inter)

    @staticmethod
    def _hist_score(a,b):
        if a is None or b is None:return 0.0
        try:return max(0.0,float(cv2.compareHist(a,b,cv2.HISTCMP_CORREL)))
        except Exception:return 0.0

    @staticmethod
    def _mask_iou(a,b):
        if a is None or b is None:return 0.0
        aa=cv2.resize((a>0).astype(np.uint8),(40,40),interpolation=cv2.INTER_NEAREST)>0
        bb=cv2.resize((b>0).astype(np.uint8),(40,40),interpolation=cv2.INTER_NEAREST)>0
        inter=np.logical_and(aa,bb).sum(); uni=np.logical_or(aa,bb).sum()
        return float(inter/max(1,uni))

    def reload(self):
        self.monsters=[]; self.by_id={}
        md={str(x["id"]):x for x in self.meta() if isinstance(x,dict) and "id" in x}
        chosen=[str(x) for x in self.cfg.get("selected_monsters",[])][:3]
        wanted_prefix=("stand.","move.","jump.","hit1.","hit.","fly.")
        for mid in chosen:
            m=md.get(mid)
            d=ASSET_DIR/str(m.get("dir",mid)) if m else None
            if not m or not d or not d.exists():
                continue
            files=[]
            all_png=sorted(d.glob("*.png"))
            for pref in wanted_prefix:
                files.extend([p for p in all_png if p.name.startswith(pref)])
            seen=[]
            for p in files:
                if p not in seen: seen.append(p)
            group=[]
            # 性能：每只参考怪只取前若干个常态/运动帧参与“粗扫描”即可（多帧投票只需≥2帧支持），
            # 过多动画帧会让每帧 matchTemplate 次数线性膨胀；已按 stand/move/... 优先级排序，取前6帧。
            for path in seen[:6]:
                t=MonsterTemplate(mid,m.get("name",mid),path)
                if t.load():
                    t.precompute()
                    self.monsters.append(t); group.append(t)
            if group:self.by_id[mid]=group
        self._shape_prototypes=[t.silhouette32 for t in self.monsters][:96]
        self._min_template_dim=min((min(t.w,t.h) for t in self.monsters),default=18)

    def _size_ok(self,t,w,h):
        # 同一参考精灵的实际尺寸作为硬约束，允许小幅客户端缩放差异。
        scx=float(w)/max(1,t.w); scy=float(h)/max(1,t.h)
        sc=(scx+scy)*0.5
        ar=abs(scx-scy)
        lo=float(self.cfg.get("monster_scale_lo",0.82)); hi=float(self.cfg.get("monster_scale_hi",1.18))
        if sc<lo or sc>hi or ar>0.16:return False
        if w<max(14,int(t.w*lo)) or h<max(14,int(t.h*lo)):return False
        return True

    def _candidate_scores(self, frame, bbox, t, gray_frame, edge_frame):
        x,y,w,h=map(int,bbox); H,W=frame.shape[:2]
        if x<0 or y<0 or x+w>W or y+h>H:return None
        patch=frame[y:y+h,x:x+w]
        if patch.size==0:return None
        tm=cv2.resize(t.mask,(w,h),interpolation=cv2.INTER_NEAREST)
        fg=tm>20
        if int(fg.sum())<30:return None
        # 关键：彩色精灵匹配，而不是灰度匹配。
        # MapleStory 的怪物颜色/轮廓对背景纹理具有更强的区分度。
        tbgr=cv2.resize(t.bgr,(w,h),interpolation=cv2.INTER_AREA if w<=t.w else cv2.INTER_CUBIC)
        raw=float(cv2.matchTemplate(patch,tbgr,cv2.TM_CCOEFF_NORMED)[0,0])
        grayp=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        tg=cv2.resize(t.gray,(w,h),interpolation=cv2.INTER_AREA if w<=t.w else cv2.INTER_CUBIC)
        ep=cv2.Canny(grayp,60,160); te=cv2.resize(t.edge,(w,h),interpolation=cv2.INTER_AREA)
        eraw=float(cv2.matchTemplate(ep,te,cv2.TM_CCOEFF_NORMED)[0,0])
        # 前景区域逐像素相似度，改用 Lab，减少整体亮度变化造成的假高分。
        labp=cv2.cvtColor(patch,cv2.COLOR_BGR2LAB).astype(np.float32)
        labt=cv2.cvtColor(tbgr,cv2.COLOR_BGR2LAB).astype(np.float32)
        diff=np.mean(np.abs(labp[fg]-labt[fg]),axis=1)
        lab_score=max(0.0,1.0-float(np.mean(diff))/75.0)
        # HSV统计：对“绿水灵 vs 灰白蘑菇/树木”这种颜色差异尤其有效。
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        thsv=cv2.cvtColor(tbgr,cv2.COLOR_BGR2HSV)
        pv=hsv[fg].astype(np.float32); tv=thsv[fg].astype(np.float32)
        dh=np.minimum(np.abs(pv[:,0]-tv[:,0]),180-np.abs(pv[:,0]-tv[:,0]))/90.0
        ds=np.abs(pv[:,1]-tv[:,1])/255.0; dv=np.abs(pv[:,2]-tv[:,2])/255.0
        color_stat=max(0.0,1.0-float(0.50*np.mean(dh)+0.32*np.mean(ds)+0.18*np.mean(dv)))
        # 边缘覆盖率：比较的是候选图像真实边缘与精灵边缘，不再比较模板 mask 自身。
        real_edge=(ep>20); tmpl_edge=(te>20)
        inter=np.logical_and(real_edge,tmpl_edge).sum(); union=np.logical_or(real_edge,tmpl_edge).sum()
        edge_iou=float(inter/max(1,union))
        # 背景排斥：如果候选框外一圈比框内同样杂乱/连续，扣少量分。
        pad=max(4,int(min(w,h)*0.16));x1=max(0,x-pad);y1=max(0,y-pad);x2=min(W,x+w+pad);y2=min(H,y+h+pad)
        ring_edge=np.zeros((y2-y1,x2-x1),np.uint8);ring_edge[:]=real_edge[max(0,y1-y):max(0,y1-y)+(y2-y1),max(0,x1-x):max(0,x1-x)+(x2-x1)] if False else 0
        # 用原画面 ring 的 Canny 密度做弱负证据。整帧边缘由 detect() 每帧算一次后传入复用；
        # 仅在缺省时才兜底现算（避免每个候选都重做一次整帧 Canny）。
        if edge_frame is not None:
            full_edge=edge_frame
        else:
            full_edge=cv2.Canny(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),60,160)
        ring=np.ones((y2-y1,x2-x1),bool); ix1=x-x1;iy1=y-y1;ix2=ix1+w;iy2=iy1+h;ring[iy1:iy2,ix1:ix2]=False
        outer_density=float((full_edge[y1:y2,x1:x2][ring]>20).mean()) if ring.any() else 0.0
        inner_density=float((real_edge & fg).mean()) if real_edge.shape==fg.shape else float(real_edge.mean())
        bg_penalty=0.04 if outer_density>0.28 and inner_density<0.10 else 0.0
        return raw,eraw,lab_score,color_stat,edge_iou,bg_penalty

    def _estimate_camera_shift(self, prev, cur, usable_h):
        if prev is None or cur is None:return (0.0,0.0,0.0)
        p=prev[:usable_h]; c=cur[:usable_h]
        scale=0.5
        p=cv2.resize(p,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        c=cv2.resize(c,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        p=cv2.GaussianBlur(p,(0,0),2); c=cv2.GaussianBlur(c,(0,0),2)
        try:
            shift,resp=cv2.phaseCorrelate(np.float32(p),np.float32(c))
            sx,sy=shift[0]/scale,shift[1]/scale
        except cv2.error:
            return (0.0,0.0,0.0)
        lim=float(self.cfg.get("monster_camera_max_shift",120))
        if resp<0.08 or abs(sx)>lim or abs(sy)>lim:return (0.0,0.0,float(resp))
        return float(sx),float(sy),float(resp)

    def _rank_template_hits(self, frame, roi, full_edge=None):
        if not self.monsters:return []
        x1,y1,x2,y2=roi; crop=frame[y1:y2,x1:x2]
        gray_crop=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)  # ROI灰度只算一次（原先在模板×尺度循环里重复算）
        # 性能：候选“粗生成”在半分辨率ROI上做（matchTemplate 开销随像素数成倍下降，提速4倍以上），
        # 命中位置映射回原分辨率后，仍走下面原分辨率 _candidate_scores 细评分与多帧投票，识别判定不变。
        SS=0.5
        scan_crop=cv2.resize(crop,None,fx=SS,fy=SS,interpolation=cv2.INTER_AREA)
        raw_hits=[]; top_k=6
        # 粗生成只需覆盖客户端缩放区间即可，4档足够（细评分仍按 0.82~1.18 容差复核），减少固定匹配次数
        scales=(0.88,0.96,1.04,1.12)
        base_threshold=float(self.cfg.get("monster_raw_threshold",0.58))
        usable_y=frame.shape[0]-si(self.cfg.get("bottom_ui_px",135),135)
        inv=1.0/SS
        for t in self.monsters:
            for sc in scales:
                tw=max(14,int(round(t.w*sc))); th=max(14,int(round(t.h*sc)))
                if tw>crop.shape[1]-2 or th>crop.shape[0]-2:continue
                # 粗匹配模板尺寸（半分辨率）
                stw=max(8,int(round(tw*SS))); sth=max(8,int(round(th*SS)))
                if stw>scan_crop.shape[1]-2 or sth>scan_crop.shape[0]-2:continue
                tg=cv2.resize(t.bgr,(stw,sth),interpolation=cv2.INTER_AREA)
                # 彩色 CCOEFF 是第一候选产生器（在半分辨率上做）。
                res=cv2.matchTemplate(scan_crop,tg,cv2.TM_CCOEFF_NORMED)
                work=res.copy()
                for _ in range(top_k):
                    _,v,_,loc=cv2.minMaxLoc(work)
                    if float(v)<base_threshold:break
                    # 粗匹配位置映射回原分辨率坐标，bbox 仍用原分辨率 tw/th，下游评分完全不变
                    bx=x1+int(round(loc[0]*inv));by=y1+int(round(loc[1]*inv));bbox=(int(bx),int(by),int(tw),int(th))
                    if by+th<=usable_y and self._size_ok(t,tw,th):
                        # 重新用 alpha mask 裁出的原模板做细评估（整帧边缘复用，不再每个候选重算）。
                        scores=self._candidate_scores(frame,bbox,t,gray_crop,full_edge)
                        if scores is not None:
                            raw,eraw,lab,color,edge_iou,bg_penalty=scores
                            # 真正怪物的多个维度至少要过基础门。
                            if raw>=base_threshold*0.96:
                                raw_hits.append({"bbox":bbox,"raw":raw,"edge":eraw,"lab":lab,"color":color,"shape":edge_iou,"bg_penalty":bg_penalty,"template":t,"template_key":str(t.path)})
                    else:self.stats["size_reject"]+=1
                    # 抑制框在“粗匹配工作图”坐标内，用半分辨率步长
                    pad_x=max(6,stw//2);pad_y=max(6,sth//2)
                    cv2.rectangle(work,(max(0,loc[0]-pad_x),max(0,loc[1]-pad_y)),(min(work.shape[1]-1,loc[0]+pad_x),min(work.shape[0]-1,loc[1]+pad_y)),-1,0)
        # 同一位置必须得到多个动画帧/精灵原型支持，避免树纹理碰巧长得像一张图。
        clusters=[]
        for c in sorted(raw_hits,key=lambda z:z["raw"],reverse=True):
            cx=c["bbox"][0]+c["bbox"][2]*0.5;cy=c["bbox"][1]+c["bbox"][3]*0.5
            placed=False
            for g in clusters:
                gx,gy,gw,gh=g[0],g[1],g[2],g[3]
                if math.hypot(cx-gx,cy-gy)<=max(12,0.38*max(c["bbox"][2],c["bbox"][3],gw,gh)):
                    g[4].append(c);g[0]=(gx+cx)/2.0;g[1]=(gy+cy)/2.0;g[2]=max(gw,c["bbox"][2]);g[3]=max(gh,c["bbox"][3]);placed=True;break
            if not placed:clusters.append([cx,cy,c["bbox"][2],c["bbox"][3],[c]])
        self.stats["raw"]=len(raw_hits); final=[]
        vote_min=int(self.cfg.get("monster_vote_min_templates",2))
        for g in clusters:
            members=g[4];best=max(members,key=lambda z:z["raw"])
            keys=set(m["template_key"] for m in members);types=set(m["template"].id for m in members)
            support=len(keys)
            raw=max(m["raw"] for m in members);lab=max(m["lab"] for m in members);color=max(m["color"] for m in members);edge=max(m["shape"] for m in members);edge_raw=max(m["edge"] for m in members)
            score=(0.48*raw+0.18*lab+0.16*color+0.10*edge+0.08*max(0.0,edge_raw))
            score=max(0.0,min(1.0,score-float(best["bg_penalty"])))
            # 两张不同动画帧支持；单帧只有“非常强”才准许。
            if support<vote_min and score<float(self.cfg.get("monster_strong_threshold",0.80)):
                self.stats["vote_reject"]+=1;continue
            if score<float(self.cfg.get("monster_candidate_threshold",0.66)):
                self.stats["appearance_reject"]+=1;continue
            final.append({"bbox":best["bbox"],"score":score,"support":support,"type_support":len(types),"members":members})
        return final

    @staticmethod
    def _nms(cands,thr=0.30):
        out=[]
        for c in sorted(cands,key=lambda z:(z["support"],z["score"]),reverse=True):
            if all(MonsterDetector._iou(c["bbox"],q["bbox"])<thr for q in out):out.append(c)
        return out

    def _update_tracks(self,cands):
        for tr in self.tracks:tr.missed+=1
        used=set()
        for c in sorted(cands,key=lambda z:(z["support"],z["score"]),reverse=True):
            cx=c["bbox"][0]+c["bbox"][2]*.5; cy=c["bbox"][1]+c["bbox"][3]*.5
            best_i=None; best_d=1e9
            for i,tr in enumerate(self.tracks):
                if i in used:continue
                tx,ty=tr.center(); d=math.hypot(cx-tx,cy-ty)
                maxd=max(42,0.95*max(c["bbox"][2],c["bbox"][3])+28)
                if d<maxd and d<best_d:best_i=i;best_d=d
            if best_i is None:
                if len(self.tracks)>=si(self.cfg.get("monster_max_tracks",12),12):continue
                self.tracks.append(MonsterTrack(c["bbox"],float(c["score"]),age=1,missed=0,confirmed=(c["support"]>=int(self.cfg.get("monster_vote_min_templates",2)) or c["score"]>=float(self.cfg.get("monster_strong_threshold",0.78)))))
            else:
                tr=self.tracks[best_i];used.add(best_i);tr.bbox=c["bbox"];tr.missed=0;tr.age+=1
                tr.score=.50*tr.score+.50*float(c["score"])
                if tr.age>=2 and (c["support"]>=int(self.cfg.get("monster_vote_min_templates",2)) or tr.score>=float(self.cfg.get("monster_confirm_threshold",0.66))):tr.confirmed=True
        self.tracks=[t for t in self.tracks if t.missed<=si(self.cfg.get("monster_track_missed",4),4)]

    def detect(self,frame,state, *, attack_box=None):
        self.frame_id+=1
        self.stats={"raw":0,"size_reject":0,"appearance_reject":0,"vote_reject":0,"confirmed":0}
        foot=state.foot()
        if frame is None or not foot:return []
        H,W=frame.shape[:2]; bottom=si(self.cfg.get("bottom_ui_px",135),135); usable=max(1,H-bottom)
        fx,fy=foot; L=si(self.cfg.get("roi_left",300),300); R=si(self.cfg.get("roi_right",300),300); T=si(self.cfg.get("roi_top",190),190); B=si(self.cfg.get("roi_bottom",130),130)
        x1, y1, x2, y2 = fx - L, fy - T, fx + R, fy + B
        if attack_box is not None:
            left, top, right, bottom = attack_box_bounds(state.bbox, *attack_box)
            x1, y1, x2, y2 = min(x1, left), min(y1, top), max(x2, right), max(y2, bottom)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(usable, y2)
        if x2<=x1 or y2<=y1:return []
        # 性能：整帧灰度/边缘每帧只计算一次，向下传递复用。
        # 原先 _candidate_scores 对“每一个候选命中”都重做一次整帧 BGR2GRAY+Canny，
        # 嵌套在模板×尺度×命中循环里，一帧重复几十次整帧运算，是稳态数秒/帧的卡顿主因。
        full_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        cur_gray=full_gray[:usable]
        sx,sy,resp=self._estimate_camera_shift(self.prev_gray,cur_gray,usable)
        self.last_camera_shift=(sx,sy);self.prev_gray=cur_gray.copy()
        full_edge=cv2.Canny(full_gray,60,160)
        cands=self._rank_template_hits(frame,(x1,y1,x2,y2),full_edge)
        cands=self._nms(cands,0.28)
        self._update_tracks(cands)
        ytol=0 if attack_box is not None else si(self.cfg.get("monster_platform_y_tol",90),90)
        out=[]
        for tr in self.tracks:
            if not tr.confirmed or tr.missed>0:continue
            x,y,w,h=tr.bbox
            if w<14 or h<14 or y+h>usable:continue
            # 平台Y过滤：怪物中心Y需靠近玩家脚底Y，过滤远处/高层背景（可配置关闭）
            cy=y+h*0.5
            if ytol>0 and abs(cy-fy)>ytol:continue
            out.append((float(max(0.0,min(1.0,tr.score))),int(x),int(y),int(w),int(h)))
        self.stats["confirmed"]=len(out)
        return out


class MonsterTemplate:
    def __init__(self,mid,name,path):
        self.id,self.name,self.path=str(mid),name,Path(path)
        self.loaded=False
        self.hist=None; self.edge=None; self.silhouette32=None; self.area=0
    def load(self):
        im=imread_u(self.path,cv2.IMREAD_UNCHANGED)
        if im is None:return False
        if im.ndim==3 and im.shape[2]==4:
            bgr,alpha=im[:,:,:3],im[:,:,3]; mask=alpha>20
        else:
            bgr,mask=im,np.ones(im.shape[:2],np.bool_)
        ys,xs=np.where(mask)
        if len(xs)>10:
            x1,x2=max(0,int(xs.min())-1),min(im.shape[1],int(xs.max())+2)
            y1,y2=max(0,int(ys.min())-1),min(im.shape[0],int(ys.max())+2)
            bgr=bgr[y1:y2,x1:x2]; mask=mask[y1:y2,x1:x2]
        self.bgr=bgr.copy()
        self.gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        self.mask=mask.astype(np.uint8)*255
        self.h,self.w=self.gray.shape
        self.area=int((self.mask>0).sum())
        self.loaded=min(self.w,self.h)>=8 and self.area>=40
        return self.loaded
    def precompute(self):
        hsv=cv2.cvtColor(self.bgr,cv2.COLOR_BGR2HSV)
        hh=cv2.calcHist([hsv],[0,1],self.mask,[18,8],[0,180,0,256]); cv2.normalize(hh,hh)
        self.hist=hh
        self.edge=cv2.Canny(self.gray,60,160)
        self.silhouette32=cv2.resize((self.mask>0).astype(np.uint8),(32,32),interpolation=cv2.INTER_NEAREST)


class MonsterDialog(tk.Toplevel):
    """固定卡片绘制版选择器。

    不再在滚动区域内创建 114 个 Tk 子控件；所有卡片一次性绘制到 Canvas，滚轮只移动画布，
    从而避免图片重叠、抖动和滚动卡顿。
    """
    COLS=6; CARD_W=142; CARD_H=128; GAP=6; IMG_W=88; IMG_H=70
    def __init__(self,parent,detector,on_done):
        super().__init__(parent)
        self.title("选择参考怪物（最多3种）")
        self.geometry("925x680"); self.minsize(760,560)
        self.configure(bg="#1a1a2e"); self.detector=detector; self.on_done=on_done
        self.meta=detector.meta(); self.current={str(x) for x in detector.cfg.get("selected_monsters",[])[:3]}
        self.photos=[]; self.item_ids=[]; self.hitboxes={}; self.scroll_y=0
        top=tk.Frame(self,bg="#1a1a2e"); top.pack(fill="x",padx=10,pady=(9,5))
        self.count=tk.Label(top,text=f"已选 {len(self.current)}/3",fg="#00E5FF",bg="#1a1a2e",font=("Microsoft YaHei",10,"bold"));self.count.pack(side="left")
        tk.Label(top,text="选择的怪物用于提供真实精灵尺寸/形态样本；运行时不强制区分品种",fg="#8899aa",bg="#1a1a2e",font=("Microsoft YaHei",9)).pack(side="left",padx=14)
        body=tk.Frame(self,bg="#1a1a2e");body.pack(fill="both",expand=True,padx=10)
        self.canvas=tk.Canvas(body,bg="#111122",highlightthickness=1,highlightbackground="#00E5FF")
        self.sb=ttk.Scrollbar(body,orient="vertical",command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.canvas.pack(side="left",fill="both",expand=True);self.sb.pack(side="right",fill="y")
        self.canvas.bind("<Button-1>",self._click)
        self.canvas.bind("<MouseWheel>",self._wheel)
        self.canvas.bind("<Button-4>",lambda e:self._scroll_steps(-3))
        self.canvas.bind("<Button-5>",lambda e:self._scroll_steps(3))
        self.bind("<MouseWheel>",self._wheel)
        bf=tk.Frame(self,bg="#1a1a2e");bf.pack(fill="x",padx=10,pady=9)
        tk.Button(bf,text="全选前3个",command=self._select_first3,bg="#00BCD4",fg="white",bd=0,padx=12,pady=5).pack(side="left")
        tk.Button(bf,text="全不选",command=self._clear,bg="#252540",fg="white",bd=0,padx=12,pady=5).pack(side="left",padx=7)
        tk.Button(bf,text="保存",command=self.save,bg="#00E676",fg="white",bd=0,padx=18,pady=5).pack(side="right")
        tk.Button(bf,text="取消",command=self.destroy,bg="#252540",fg="white",bd=0,padx=18,pady=5).pack(side="right",padx=7)
        self._render()

    def _wheel(self,e):
        steps=-int(e.delta/120) if getattr(e,'delta',0) else 3
        self._scroll_steps(steps)
        return "break"

    def _scroll_steps(self,steps):
        self.canvas.yview_scroll(steps,"units")

    def _make_photo(self,path):
        try:
            im=Image.open(path).convert("RGBA")
            im.thumbnail((self.IMG_W,self.IMG_H),Image.LANCZOS)
            bg=Image.new("RGBA",(self.IMG_W,self.IMG_H),(20,20,30,255))
            x=(self.IMG_W-im.width)//2;y=(self.IMG_H-im.height)//2;bg.alpha_composite(im,(x,y))
            p=ImageTk.PhotoImage(bg);self.photos.append(p);return p
        except Exception:return None

    def _render(self):
        self.canvas.delete("all");self.item_ids=[];self.hitboxes={};self.photos=[]
        rows=(len(self.meta)+self.COLS-1)//self.COLS
        total_h=rows*(self.CARD_H+self.GAP)+self.GAP
        self.canvas.configure(scrollregion=(0,0,self.COLS*(self.CARD_W+self.GAP)+self.GAP,total_h))
        for i,m in enumerate(self.meta):
            r=i//self.COLS;c=i%self.COLS;x=self.GAP+c*(self.CARD_W+self.GAP);y=self.GAP+r*(self.CARD_H+self.GAP)
            mid=str(m.get("id"));selected=mid in self.current
            fill="#163b3f" if selected else "#252540";outline="#00E5FF" if selected else "#353550"
            self.canvas.create_rectangle(x,y,x+self.CARD_W,y+self.CARD_H,fill=fill,outline=outline,width=2 if selected else 1)
            p=ASSET_DIR/str(m.get("dir",mid))/"stand.0.png";photo=self._make_photo(p) if p.exists() else None
            if photo:
                self.canvas.create_image(x+self.CARD_W/2,y+4,anchor="n",image=photo)
            else:
                self.canvas.create_text(x+self.CARD_W/2,y+35,text="无图",fill="#8899aa",font=("Microsoft YaHei",9))
            name=str(m.get("name",mid));
            self.canvas.create_text(x+self.CARD_W/2,y+79,text=name,fill="#e8e8f0",font=("Microsoft YaHei",9),width=self.CARD_W-14)
            self.canvas.create_text(x+self.CARD_W/2,y+103,text=("✓ 已选" if selected else "点击选择"),fill=("#00E676" if selected else "#8899aa"),font=("Microsoft YaHei",8,"bold"))
            self.hitboxes[(x,y,x+self.CARD_W,y+self.CARD_H)]=mid

    def _click(self,e):
        x=self.canvas.canvasx(e.x);y=self.canvas.canvasy(e.y)
        for (x1,y1,x2,y2),mid in self.hitboxes.items():
            if x1<=x<=x2 and y1<=y<=y2:
                if mid in self.current:self.current.remove(mid)
                elif len(self.current)<3:self.current.add(mid)
                else:messagebox.showwarning("提示","最多选择3种怪物",parent=self);return
                self.count.config(text=f"已选 {len(self.current)}/3");self._render();return

    def _select_first3(self):
        self.current={str(m.get("id")) for m in self.meta[:3]};self.count.config(text="已选 3/3");self._render()
    def _clear(self):self.current=set();self.count.config(text="已选 0/3");self._render()
    def save(self):
        ids=list(self.current)[:3]
        self.detector.cfg["selected_monsters"]=ids
        # 只写配置；模板重载统一走 on_done(panel.reload)：后台运行时由 worker 线程加载，避免与 detect 并发竞争
        save_json(self.detector.cfg_path,self.detector.cfg);self.on_done();self.destroy()


_PREVIEW_HOLD_SECONDS = .20


class VisionPanel:
    """独立顶层预览窗口；隐藏窗口不停止识别。"""

    _published_frame_observer = None

    def __init__(self,parent,hwnd,config_dir,log=None,frame_source=None):
        self.parent=parent;self.hwnd=int(hwnd) if hwnd else 0;self.config_dir=Path(config_dir);self.log_cb=log or (lambda s:None)
        # 画面来源（None = 本机 mss 抓窗口）。采集卡 / 局域网推流都从这里进。
        self.frame_source=frame_source
        self.cap=GameCapture(self.hwnd, source=frame_source)
        self.cfg=load_json(vision_cfg_path(self.config_dir),DEFAULT_CONFIG);self.running=False;self.tick_id=None;self.preview=None;self.minimap_img=None;self.visible=False
        self.monster=MonsterDetector(self.config_dir,self._log)
        self.last_state=None; self.last_monsters=[]; self.last_frame_ts=0.0
        self._group_attack = self._result_group_attack = False
        self._monster_attack = None
        self._close_attack = self._result_close_contact = None
        self._result_group_review_pending = False
        self._result_group_hold_mobs = ()
        self._result_group_observation = None
        self._result_group_observation_required = False
        self._group_observations = ()
        self._group_observation_generation = 0
        self._last_capture_ts = 0.0
        self._last_capture_sample = None
        self._result_timing = None
        self._hybrid_monster_preview = None
        self._last_minimap_box = None
        self._result_source = None
        self._nearby_map = (None,)
        self._result_map = self._nearby_map
        self._preview_overlap_map = None
        regional_model = ASSET_ROOT / "cw_forgotten_excavation_overlap_640.onnx"
        skeleton_model = ASSET_ROOT / "cw_excavation_skeletons_640.onnx"
        tomb_group_model = ASSET_ROOT / "cw_full364_104_640.onnx"
        regional_gpu = None if self.cfg.get("yolo_force_cpu") else str(self.cfg.get("yolo_gpu_device") or "auto")
        self._nearby_mob = NearbyMobDetector(ASSET_ROOT / "cw_perion_overlap_640.onnx", self._log,
                                            regional_model_path=regional_model if regional_model.is_file() else None,
                                            regional_gpu_device=regional_gpu,
                                             skeleton_model_path=skeleton_model if skeleton_model.is_file() else None,
                                             tomb_group_model_path=tomb_group_model if tomb_group_model.is_file() else None)
        self._maple_role = None
        self.role_direction = None
        self.role_movement_active = None
        self.role_teleport_at = None
        self._stationary_symmetric_combat_lease = None
        self._stationary_directional_combat_lease = None
        self._raffle_gate = RafflePoseGate(self._log)
        # 预览/怪物识别共用的锚点。死区相机：玩家小幅抖动（放技能挥手、受击）不动镜头，
        # 只有玩家快走到框边才推镜头；这样预览不会抖，也不会把怪挤出识别区。
        self._anchor=None
        # 攻击范围（红框）：横向半宽 = 脚本里的 attack_range_px，高度 78（按用户实测）
        self.attack_range_px=90
        self.attack_box_h=78
        # 视觉识别总开关：关掉后不做任何识别，预览窗口直接显示"视觉识别已关闭"
        self.vision_on=True
        self._crop_bad_logged=False     # 「识别区域无效」只提示一次，不刷屏
        # ===== YOLO 检测后端（可选；不可用时自动回退模板识别，绝不崩溃） =====
        self.yolo=None; self._yolo_fallback_logged=False
        try:
            from .yolo_detector import YoloDetector
        except Exception:
            try:
                from yolo_detector import YoloDetector
            except Exception:
                YoloDetector=None
        if YoloDetector is not None:
            try:
                self.yolo=YoloDetector(self._resolve_yolo_model_path(),log=self._log,
                                config=self._yolo_cfg(),
                                # ★ 2026-10-01：vision_cfg_path 是**模块级函数**，
                                #   不是方法（以前写成 self._vision_cfg_path() 会让
                                #   YOLO 初始化直接失败）。
                                cfg_path=vision_cfg_path(self.config_dir))
            except Exception as e:
                self._log(f"YOLO 初始化失败：{e}")
                self.yolo=None
        # ===== 怪物轨迹跟踪器（稳定框、抗短暂遮挡）=====
        self.tracker=None
        try:
            from .monster_tracker import MonsterTracker
        except Exception:
            try:
                from monster_tracker import MonsterTracker
            except Exception:
                MonsterTracker=None
        if MonsterTracker is not None:
            self.tracker=MonsterTracker(dict(self.cfg),log=self._log)
        try:
            self.petf=PetFilter(dict(self.cfg),log=self._log)
        except Exception:
            self.petf=None
        self._yolo_hit=True
        self._last_mobs=None
        self._last_yolo_mobs=None
        self._last_yolo_preview_mobs = None
        self._last_overlay = ()
        self._preview_boxes = ()
        self._preview_guides = None
        self._preview_confirmed = None
        # The embedded panel receives App.log. Read hints only, without invoking bot methods.
        self._preview_bot = getattr(getattr(log, "__self__", None), "bot", None)
        self._last_annot_frame = None
        self._last_annot_ts = 0.0
        self._last_frame=None
        self._last_roi=None                       # 最近一帧的识别区(全帧坐标)，给智能打怪判"怪快出预览窗口"
        # ===== 性能重构：截屏+识别放后台线程，Tk 主线程只负责绘制，避免预览一开就把UI卡死 =====
        self._res_lock=threading.Lock()          # 保护识别结果 / 待应用的小地图先验 / 模板热加载
        self.yolo_frame_count = 0
        self._worker=None                         # 后台识别线程（单线程串行调用 detect，天然无自竞争）
        self._worker_stop=threading.Event()
        # ★ 2026-10-17（文档 10.9 ①）：_latest_pkg 现在是「预览包」dict：
        #   worker 出结果时顺手把显示用的 PIL 图（裁 ROI/缩放/画框/cvtColor）做好放这里，
        #   主线程只做 ImageTk.PhotoImage + 挪画布项 —— 预览再重也不会卡住状态机与手感。
        #   None 表示还没有可画的东西。
        self._latest_pkg=None
        self._drawn_seq=-1                        # 已绘制到的帧序号，避免重复绘制同一帧
        # 预览画布尺寸（像素）。canvas 只有主线程能问得到，worker 读这个值算缩放比；
        # 画布 resize 后的一两帧会用旧比例，下一帧自愈（肉眼看不出来）。
        self._canvas_wh=(420, 260)
        self._frame_seq=0
        self._reload_pending=False                # 主线程请求热加载模板，由 worker 在检测间隙单线程应用
        self._role_reset_pending = False
        self._role_refresh_pending = False
        self._role_refresh_on_next_frame = False
        self._build(); self._place_window()

    def _log(self,s):self.log_cb(s)

    # ---------- YOLO 后端辅助 ----------
    def _resolve_yolo_model_path(self):
        """解析模型路径：相对路径依次在 vision_assets / 配置目录 / 模块目录查找。"""
        raw=str(self.cfg.get("yolo_model_path","best_640.onnx") or "best_640.onnx")
        p=Path(raw)
        if p.is_absolute():return str(p)
        for c in (ASSET_ROOT/raw, self.config_dir/raw, BASE_DIR/raw):
            if c.exists():return str(c)
        return str(ASSET_ROOT/raw)

    def _yolo_cfg(self):
        c=dict(self.cfg)
        c["_resolved_model_path"]=self._resolve_yolo_model_path()
        return c

    def _cw_yolo_selected(self):
        raw = self.cfg.get("yolo_cw_model")
        backend = str(self.cfg.get("detector_backend", "template")).lower()
        return isinstance(raw, str) and bool(raw.strip()) and backend in ("yolo", "auto")

    def _use_yolo(self):
        """是否使用 YOLO：template=不用；yolo=强制尝试；auto=可用才用。"""
        backend=str(self.cfg.get("detector_backend","template")).lower()
        if backend not in ("yolo","auto"):return False
        if self.yolo is None:return False
        if backend=="yolo" or self._cw_yolo_selected():return True
        return bool(self.yolo.available)

    # ---------- 预览窗口 / 怪物识别 共用的「玩家附近」矩形 ----------
    def report_monster_attack(self, attack, contact=None):
        self._monster_attack = attack
        self._close_attack = contact

    def _observe_close_target(self, tracker, frame, state, sample, map_id, group, packet, rows, current):
        attack = getattr(self, "_close_attack", None)
        if (attack is None or sample is None or not current
                or (map_id, sample.epoch, group, getattr(state, "role_identity", None)) != attack.scope
                or not getattr(state, "locked", False) or getattr(state, "predicted", False)
                or not getattr(state, "bbox", None) or not 0 <= time.monotonic() - sample.captured_mono <= .25):
            return None
        if packet is not None:
            if (packet.get("owner_state" if group else "position_source") != "confirmed"
                    or packet.get("capture_sequence") != sample.sequence
                    or packet.get("captured_mono") != sample.captured_mono
                    or packet.get("capture_epoch") != sample.epoch or packet.get("map_id") != map_id
                    or packet.get("owner_bbox") != tuple(state.bbox)):
                return None
            rows = packet["live_mobs"]
        bounds = attack_box_bounds(state.bbox, self.attack_range_px, self.attack_box_h)
        return tracker.observe(attack, frame, sample.captured_mono, state.bbox, bounds, rows or (),
                               (packet or {}).get("dying_mobs", ()))

    def set_group_attack(self, enabled):
        with self._res_lock:
            enabled = bool(enabled)
            if enabled != self._group_attack:
                self._stationary_symmetric_combat_lease = None
                self._stationary_directional_combat_lease = None
                VisionPanel._clear_group_observations(self)
            self._group_attack = enabled

    def set_stationary_symmetric_combat(self, active: bool):
        """Refresh the role worker's short-lived permission for a stationary world estimate."""
        with self._res_lock:
            if not active or not self._group_attack:
                self._stationary_symmetric_combat_lease = None
                return
            now = time.monotonic()
            previous = getattr(self, "_stationary_symmetric_combat_lease", None)
            started = previous[0] if previous is not None and now < previous[1] else now
            self._stationary_symmetric_combat_lease = started, now + .25

    def set_stationary_directional_combat(self, active: bool, *, expires_at=None):
        """Grant a short positional lease bounded by the last confirmed attack."""
        with self._res_lock:
            context = getattr(self, "_nearby_map", (None,))
            source = getattr(self, "frame_source", None)
            if not active or self._group_attack or not context[0] or source is None:
                self._stationary_directional_combat_lease = None
                return
            now = time.monotonic()
            deadline = now + .25 if expires_at is None else min(expires_at, now + .25)
            if not now < deadline:
                self._stationary_directional_combat_lease = None
                return
            previous = getattr(self, "_stationary_directional_combat_lease", None)
            started = (previous[0] if previous is not None and now < previous[1]
                       and previous[2] is context and previous[3] is source else now)
            self._stationary_directional_combat_lease = started, deadline, context, source

    @staticmethod
    def _directional_stationary_lease_active(panel, captured_mono):
        lease = getattr(panel, "_stationary_directional_combat_lease", None)
        movement = getattr(panel, "role_movement_active", None)
        if (lease is None or captured_mono is None or not callable(movement)
                or getattr(panel, "_group_attack", False)
                or lease[2] is not getattr(panel, "_nearby_map", None)
                or lease[3] is not getattr(panel, "frame_source", None)
                or not lease[0] <= captured_mono <= time.monotonic() < lease[1]):
            return False
        return movement() is False

    def set_attack_range(self, px, box_h=None):
        """脚本里改了攻击距离就调这里，预览窗口的红框会跟着变长变短。

        ★ 2026-10-12（用户要求）：新增 box_h = 红框**高度（Y 轴）**，None = 不改动。
          以前高度写死 78，现在由主程序「自定义红框」的 Y 决定。
        """
        try:
            self.attack_range_px = max(1, int(px))
        except Exception:
            return
        if box_h is not None:
            try:
                self.attack_box_h = max(1, int(box_h))
            except Exception:
                pass
        # 红框宽度变了，原来的锚点可能不够用，重新按玩家定位一次
        if self.last_state is not None and getattr(self.last_state,"bbox",None):
            f=self.last_state.foot()
            if f: self._anchor=[float(f[0]),float(f[1])]

    def _update_anchor(self,cx,cy):
        """镜头跟随：玩家尽量保持在正中，同时把"放技能挥手/受击"造成的识别抖动抹掉。

        做法：对玩家位置做指数平滑。识别框每帧跳几像素（挥手时更明显）会被滤成
        1~2px 的微小移动，肉眼看不出来；玩家真的走动时会稳稳跟着（只落后十几像素，
        相对 600px 宽的画面基本还是居中）。位移特别大（传送/换图/识别跳飞）直接吸附。
        """
        if self._anchor is None:
            self._anchor=[float(cx),float(cy)]
            return self._anchor
        ax,ay=self._anchor
        dx=float(cx)-ax; dy=float(cy)-ay
        # 大跳：传送/换地图/识别跳飞 -> 直接吸附，别让镜头长时间追不上
        if abs(dx)>320 or abs(dy)>260:
            self._anchor=[float(cx),float(cy)]
            return self._anchor
        a=float(self.cfg.get("camera_smooth",0.25))
        a=max(0.05,min(1.0,a))
        self._anchor=[ax+dx*a, ay+dy*a]
        return self._anchor

    def _gpu_active(self):
        """当前推理是不是真的跑在显卡上（DirectML / CUDA / TensorRT）。

        用途：决定"要不要隔帧跑 YOLO"。GPU 上不隔帧（循环自己会按 worker_fps 节流，
        隔帧只会白白砍掉一半识别率）；CPU 上保留隔帧，少占几个核给游戏和预览。
        """
        try:
            prov = str(getattr(self.yolo, "provider_used", "") or "")
            if not prov or prov == "?":
                return False
            return prov != "CPUExecutionProvider"
        except Exception:
            return False

    def _yolo_profile(self):
        """统一返回当前 YOLO 性能档位。

        由 YoloDetector 的 CUDA/DirectML/CPU 能力自动选档；面板本身不重复探测 GPU。
        没有 YOLO 后端时仍返回静态兜底值，避免 worker 因配置/依赖异常直接退出。
        """
        try:
            if self.yolo is not None and hasattr(self.yolo, "profile_config"):
                return self.yolo.profile_config()
        except Exception:
            pass
        # ★ 默认档位 = 中性能电脑（用户 2026-09-30 拍板：客户普遍是 10 系显卡，
        #   中档刚好；显卡好的自己调高、卡的自己调低）。
        # ★★★ 2026-10-17（用户要求）：档位只保留两个 ——
        #     default   : 预览 20 帧 / 识别 30 帧（默认）
        #     unlimited : 预览 30 帧 / 识别不限（recog_fps = 0）
        #   老的 high / medium / low / auto 一律归到 default（旧配置不会失效）。
        #   ★ 兜底表必须和 yolo_detector.YOLO_PROFILES 保持一致。
        p = str(self.cfg.get("yolo_performance_profile", "default") or "default").lower()
        if p not in ("default", "unlimited"):
            p = "default"
        table = {
            "default":   {"imgsz": 640, "interval": 1, "roi": (1366, 768), "full_scan_sec": 6.0,
                          "worker_fps": 30.0, "preview_fps": 20, "recog_fps": 30},
            "unlimited": {"imgsz": 640, "interval": 1, "roi": (1366, 768), "full_scan_sec": 6.0,
                          "worker_fps": 0.0, "preview_fps": 30, "recog_fps": 0},
        }
        return dict(table[p], name=p)

    def _yolo_windows_1to1(self, f, cx, cy, roi=None, far=False, size=640):
        """算出要送模型的 **1:1 窗口**列表 [(x, y, w, h)]。

        规则（用户 2026-10-01 方案）：
          · 第一个窗口 **以玩家（紫框）为中心**，尺寸就是模型输入尺寸（640x640）；
            窗口不会超过这个尺寸 —— 交给 letterbox 时缩放比正好 **1.0**（只补灰边），
            模型看到的是游戏原始像素，没有任何放大/缩小重采样。
          · 窗口贴边：靠地图边缘时自动内缩，保证窗口仍是 640x640（而不是被切小）。
          · `far=True`（整图校准周期）时追加覆盖 ROI 的瓦片 —— 仍然是 640x640 的 1:1 窗口，
            连瓦片也只做"平移"不做缩放，所以**任何一次推理的尺度都完全一致**。
          · 玩家丢了也没关系：紫框此时在画面中央，传进来的 cx/cy 就是中心的坐标。
        """
        H, W = f.shape[:2]
        S = int(size)

        def _win(x, y):
            x = int(round(x)); y = int(round(y))
            # 先内缩到画面内，再保证尺寸 = min(S, 画面边长)
            w = min(S, W); h = min(S, H)
            x = max(0, min(x, W - w)); y = max(0, min(y, H - h))
            return (x, y, w, h)

        wins = [_win(cx - S / 2.0, cy - S / 2.0)]
        if far and roi is not None:
            try:
                rx1, ry1, rx2, ry2 = [int(v) for v in roi]
                # ROI 四角各放一个窗口（ROI 比 640 小的话自然会去重成 1~2 个）
                for _x, _y in ((rx1, ry1), (rx2 - S, ry1), (rx1, ry2 - S), (rx2 - S, ry2 - S)):
                    wins.append(_win(_x, _y))
            except Exception:
                pass
        # 去重（同一个窗口只跑一次）
        out = []
        for w0 in wins:
            if w0 not in out:
                out.append(w0)
        return out

    def _yolo_detect_windows(self, f, cx, cy, roi=None, far=False, *, all_levels=False):
        """按 1:1 窗口检测怪物，返回还原成全帧坐标的结果。

        说明：多个窗口的检测结果会按 IoU 去重（相邻瓦片有重叠区，同一个怪会被认两次）。
        """
        wins = self._yolo_windows_1to1(f, cx, cy, roi=roi, far=far)
        mobs_out = []
        for (wx, wy, ww, wh) in wins:
            sub = f[wy:wy + wh, wx:wx + ww]
            if sub.size == 0:
                continue
            try:
                _, raw = self.yolo.detect(sub, all_levels=all_levels)
            except Exception as e:
                self._log("YOLO 窗口检测异常：%s" % str(e)[:80])
                continue
            for m in list(raw or []):
                try:
                    mobs_out.append((m[0], int(m[1]) + wx, int(m[2]) + wy, int(m[3]), int(m[4])))
                except Exception:
                    continue
            if len(wins) == 1:
                break
        # 相邻瓦片重叠区去重（同一个怪只留分数最高的那个）
        if len(mobs_out) > 1:
            try:
                keep = []
                for m in sorted(mobs_out, key=lambda t: -float(t[0])):
                    dup = False
                    for k in keep:
                        ix = max(0, min(m[1] + m[3], k[1] + k[3]) - max(m[1], k[1]))
                        iy = max(0, min(m[2] + m[4], k[2] + k[4]) - max(m[2], k[2]))
                        inter = ix * iy
                        if inter <= 0:
                            continue
                        u = m[3] * m[4] + k[3] * k[4] - inter
                        if u > 0 and inter / u > 0.55:
                            dup = True
                            break
                    if not dup:
                        keep.append(m)
                mobs_out = keep
            except Exception:
                pass
        return mobs_out

    def _yolo_rect(self, cx, cy, W, H):
        """按性能档位计算 YOLO 输入 ROI；中/低档不做主动放大，高档覆盖整张地图区。"""
        prof = self._yolo_profile()
        rw, rh = [int(v) for v in prof.get("roi", (1366, 768))]
        bottom = si(self.cfg.get("bottom_ui_px", 135), 135)
        usable = max(1, H - bottom)
        if rw >= W and rh >= usable:
            return 0, 0, int(W), int(usable)
        ccx = max(0, min(int(W) - 1, int(cx)))
        ccy = max(0, min(usable - 1, int(cy)))
        xrad = max(20, rw // 2)
        yrad_top = max(20, rh // 2)
        yrad_bottom = max(20, rh - yrad_top)
        x1 = max(0, ccx - xrad); x2 = min(int(W), ccx + xrad)
        y1 = max(0, ccy - yrad_top); y2 = min(usable, ccy + yrad_bottom)
        if x2 - x1 < 40:
            x1 = max(0, min(int(W) - 40, ccx - 20)); x2 = min(int(W), x1 + 40)
        if y2 - y1 < 40:
            y1 = max(0, min(usable - 40, ccy - 20)); y2 = min(usable, y1 + 40)
        return x1, y1, x2, y2

    def _extend_roi_to_attack_box(self, roi, bbox, shape):
        height, width = shape[:2]
        usable_height = max(1, height - si(self.cfg.get("bottom_ui_px", 135), 135))
        left, top, right, bottom = attack_box_bounds(bbox, self.attack_range_px, self.attack_box_h)
        x1, y1, x2, y2 = roi
        return (max(0, min(x1, left)), max(0, min(y1, top)),
                min(width, max(x2, right)), min(usable_height, max(y2, bottom)))

    def _local_rect(self,cx,cy,W,H):
        """以 (cx,cy) 为中心的预览/攻击范围矩形（全帧坐标）。

        这里继续使用用户原来的 roi_* 配置；YOLO 性能档位只影响 _yolo_rect，
        不改变预览窗口的取景，避免“切换性能档位后预览突然变大/变小”。
        """
        bottom=si(self.cfg.get("bottom_ui_px",135),135); usable=max(1,H-bottom)
        L=si(self.cfg.get("roi_left",300),300); R=si(self.cfg.get("roi_right",300),300)
        T=si(self.cfg.get("roi_top",190),190); B=si(self.cfg.get("roi_bottom",130),130)
        ccx=max(0,min(int(W)-1,int(cx)))
        ccy=max(0,min(usable-1,int(cy)))
        x1=max(0,ccx-L); x2=min(int(W),ccx+R)
        y1=max(0,ccy-T); y2=min(usable,ccy+B)
        if x2-x1<40:
            x1=max(0,min(int(W)-40,ccx-20)); x2=min(int(W),x1+40)
        if y2-y1<40:
            y1=max(0,min(usable-40,ccy-20)); y2=min(usable,y1+40)
        if x2<=x1: x2=min(int(W),x1+40)
        if y2<=y1: y2=min(usable,y1+40)
        return x1,y1,x2,y2

    def _place_window(self):
        w=si(self.cfg.get("preview_width",420),420);h=si(self.cfg.get("preview_height",280),280)
        try:
            self.parent.update_idletasks()
            sw=self.parent.winfo_screenwidth(); sh=self.parent.winfo_screenheight()
            # 默认弹在屏幕左上角
            x=int(self.cfg.get("preview_pos_x",8)); y=int(self.cfg.get("preview_pos_y",8))
            x=max(0,min(x,max(0,sw-w-10))); y=max(0,min(y,max(0,sh-h-60)))
            self.window.geometry(f"{w}x{h}+{x}+{y}")
        except Exception: self.window.geometry(f"{w}x{h}")

    def _build(self):
        self.window=tk.Toplevel(self.parent);self.window.title("冒险岛怀旧服智能怪物识别");self.window.configure(bg="#050509");self.window.resizable(True,True)
        self.window.withdraw()
        self.window.protocol("WM_DELETE_WINDOW",self.hide)
        head=tk.Frame(self.window,bg="#111122");head.pack(fill="x",padx=6,pady=6)
        self.title=tk.Label(head,text="智能视觉识别 · 玩家 + 通用怪物",bg="#111122",fg="#00E5FF",font=("Microsoft YaHei",11,"bold"));self.title.pack(side="left")
        # ★ 2026-10-14（用户要求）：提示放回预览窗口（主界面没空间显示），文字精简为 14 字。
        try:
            self._perf_hint=tk.Label(head,text="脚本反应慢，可以关预览窗口省性能",
                                     bg="#111122",fg="#FFB300",font=("Microsoft YaHei",8))
            self._perf_hint.pack(side="left",padx=(8,0))
        except Exception:
            pass
        self.state_lbl=tk.Label(head,text="待机",bg="#111122",fg="#8899aa",font=("Consolas",9,"bold"));self.state_lbl.pack(side="right")
        body=tk.Frame(self.window,bg="#050509");body.pack(fill="both",expand=True,padx=6,pady=(0,2));self.canvas=tk.Canvas(body,bg="#050509",highlightthickness=0);self.canvas.pack(fill="both",expand=True)
        bottom=tk.Frame(self.window,bg="#111122");bottom.pack(fill="x",padx=6,pady=6)
        self.info=tk.Label(bottom,text="",justify="left",anchor="w",bg="#111122",fg="#e8e8f0",font=("Consolas",9));self.info.pack(fill="x",padx=6,pady=4)
        self.note=tk.Label(bottom,text="怪物=真实精灵外观 + 尺寸硬门 + 多动画帧投票 + 轨迹；镜头运动不会单独生成怪物框。",justify="left",anchor="w",bg="#111122",fg="#8899aa",font=("Microsoft YaHei",8));self.note.pack(fill="x",padx=6,pady=(0,4))
        # 「视觉识别已关闭」的盖层（用 Tk 标签画，中文才不会变成方块）
        self._off_lbl=tk.Label(self.canvas,text="视觉识别已关闭\n\n请在「操作 → 识别」开启视觉识别",
                               bg="#0a0a14",fg="#FF1744",font=("Microsoft YaHei",12,"bold"),
                               justify="center")

    def set_vision_on(self,on):
        """视觉识别总开关：关掉后停止一切识别，预览窗口直接提示已关闭。"""
        on=bool(on)
        if on==getattr(self,"vision_on",True):return
        self.vision_on=on
        try:
            if on:
                self._off_lbl.place_forget()
                self._drawn_seq=-1          # 让下一帧立刻重绘
            else:
                self.canvas.delete("all")
                self._off_lbl.place(relx=0.5,rely=0.5,anchor="center")
        except Exception:
            pass
        self._log("👁️ 视觉识别已开启" if on else
                  "🛑 视觉识别已关闭：怪物识别 / 智能打怪 / 预览全部停用")

    def enabled(self):return self.running
    def set_enabled(self, on=True, *, show_preview=True):
        if on==self.running:return
        self.running=bool(on)
        if self.running:
            self._log("👁️ 视觉识别已启动")
            self._start_worker()                                   # 重活(截屏+识别)在后台线程
            if self.tick_id is None:self.tick_id=self.parent.after(0,self._render_tick)  # 主线程只绘制
            if show_preview:
                self.show()
        else:
            self._stop_worker()
            try:self.state_lbl.config(text="暂停",fg="#FF9100")
            except Exception:pass

    # ---------- 后台识别线程 ----------
    def _start_worker(self):
        # ★ 修复(评审MAJOR-1)：旧 worker 还活着就绝不新建，避免双线程并发抓屏
        if self._worker is not None and self._worker.is_alive():
            try:
                self._log("⚠️ 上一个视觉worker还在退出中，本次不重启（避免双线程）")
            except Exception:
                pass
            return
        self._worker_stop.clear()
        self.worker_stuck = False
        self._worker = threading.Thread(target=self._worker_loop, name="VisionWorker", daemon=True)
        self._worker.start()

    def _stop_worker(self):
        """★ 修复(评审MAJOR-1)：join 超时不能无条件把引用清成 None。

        原来超时也置 None，下次 _start_worker 看到 None 就新建线程，
        而旧线程可能还卡在截图/推理里没退出 —— 结果两个 worker 同屏并发，
        各自 wcap.grab() 互相覆盖，旧线程的 wcap 句柄还会因引用丢失而泄漏。
        现在：超时就把引用留着，_start_worker 看到它还活着会拒绝重启。
        """
        self._worker_stop.set()
        w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout=1.2)  # 单帧最坏约0.4s，给一帧时间让其自行退出
            if w.is_alive():
                # 旧线程还没退出 -> 保留引用（不要置 None），等它自然结束
                self._worker = w
                # ★ 评审 M-3：把"卡住"变成**可见状态**，而不是只有一行日志。
                #   旧线程一旦自然退出，_start_worker 就会成功重启（用户把视觉开关
                #   关掉再打开即可重试，不需要重启程序）。
                self.worker_stuck = True
                try:
                    self._log("⚠️ 视觉worker未在1.2秒内退出，保留引用并暂停重启"
                              "（视觉可能暂时不刷新；把视觉开关关掉再打开即可重试）")
                except Exception:
                    pass
                return
        self._worker = None
        self.worker_stuck = False

    def _worker_loop(self):
        # mss/GDI 采集对象应在创建线程使用，因此后台线程持有独立采集器。
        # ★ 2026-10-01：把本进程的 Windows 定时器精度提到 1ms。
        #   默认 15.6ms 的粒度会让 `Event.wait(1/30=33ms)` 抖动到 31~47ms、
        #   预览帧率忽高忽低 —— 这是"预览不稳定"的主要来源（推流端修这个后 36→52fps）。
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
        # ★ 2026-10-17（用户要求）：抓屏与推理**并行** —— 后台线程持续抓最新帧，
        #   worker 直接取用，省掉每帧约 20ms 的抓屏等待（见 _PipelineCapture 注释）。
        #   抓屏线程按"目标帧率 × 1.25"封顶，避免白造垃圾数组。
        try:
            _pf = self._yolo_profile()
            _rf = float(_pf.get("recog_fps", 30) or 0) or 60.0   # 0 = 不限，按 60 封顶
            _pvf = float(_pf.get("preview_fps", 20) or 20)
            self._cap_fps = max(30.0, min(120.0, max(_rf, _pvf) * 1.25))
        except Exception:
            self._cap_fps = 45.0
        wcap = self._worker_capture()
        hybrid_preview = HybridMonsterPreview(coast_seconds=.24, display_hz=30)
        self._hybrid_monster_preview = hybrid_preview
        try:
            self._worker_run(wcap)
        finally:
            hybrid_preview.close()
            self._hybrid_monster_preview = None
            self._close_maple_role()
            try:wcap.close()
            except Exception:pass

    def _worker_capture(self):
        source = self.frame_source
        if callable(getattr(source, "wait_for_new_frame", None)):
            return GameCapture(self.hwnd, source=source)
        return _PipelineCapture(self.hwnd, source=source, max_fps=getattr(self, "_cap_fps", 45.0))

    @property
    def standalone_role_assets(self):
        return StandaloneRoleAssets(self.config_dir)

    def _close_maple_role(self):
        tracker = getattr(self, "_maple_role", None)
        if tracker is not None:
            tracker.close()
            self._maple_role = None

    @staticmethod
    def _is_provisional_role_frame(diagnostic):
        return (
            getattr(diagnostic, "reason", "") in (
                "capture_not_new", "stationary_anchor_hold", "minimap_excursion_pending",
                "moving_world_observation", "world_settling_hold", "actor_flow_hold",
                "world_projection_drift_pending",
            )
            or getattr(diagnostic, "stationary_blocker", "") == "minimap_outlier_pending"
        )

    def _track_nameplate_player(self, frame, detected, now, *, stream_epoch=None):
        if self._maple_role is None:
            self._maple_role = StandaloneRoleTracker(
                self.standalone_role_assets, StandaloneRoleGeometry(), logger=self._log,
                refresh_appearance=self._role_refresh_on_next_frame)
            self._role_refresh_on_next_frame = False
        self._maple_role.collecting_poses = getattr(self, "_collecting_poses", False)
        lease = getattr(self, "_stationary_symmetric_combat_lease", None)
        stationary_combat = lease is not None and lease[0] <= now and time.monotonic() < lease[1]
        movement = getattr(self, "role_movement_active", None)
        teleport = getattr(self, "role_teleport_at", None)
        tracked = self._maple_role.update(
            frame, now, map_id=self._preview_overlap_map_id(getattr(self, "frame_source", None)),
            minimap_box=self.yolo.minimap_box if detected is not None else None,
            stationary_symmetric_combat=stationary_combat,
            stationary_directional_combat=VisionPanel._directional_stationary_lease_active(self, now),
            confirmed_map_id=self._nearby_map[0], stream_epoch=stream_epoch,
            movement_active=callable(movement) and bool(movement()),
            **({"teleport_at": teleport()} if callable(teleport) else {}),
            **({"direction": self.role_direction()} if callable(getattr(self, "role_direction", None)) else {}),
        )
        estimate_diagnostic = getattr(tracked, "estimate_diagnostic", None)
        if tracked.calibration_size is not None:
            height, width = tracked.calibration_size
            return PlayerState(search_mode="标定分辨率已变",
                               nameplate_status=f"请重新标定角色（原 {width} × {height}）")
        if not tracked.calibrated:
            message = tracked.calibration_message or "正在自动识别本人"
            return PlayerState(search_mode="自动识别本人", nameplate_status=message,
                               estimate_diagnostic=estimate_diagnostic)
        if tracked.bbox is None:
            search_only = getattr(estimate_diagnostic, "reason", "") == "actor_flow_hold"
            return PlayerState(
                locked=search_only or tracked.last_bbox is not None, predicted=True,
                last_confirmed_bbox=tracked.last_bbox, role_identity=tracked.identity,
                face=tracked.facing, prediction_source=getattr(tracked, "prediction_source", ""),
                search_mode=("名牌已锁，短时遮挡"
                             if tracked.last_bbox and now - self._maple_role.last_named <= .55
                             else "名牌已锁，等待位置" if tracked.last_bbox else "寻找已标定角色"),
                nameplate_status=tracked.calibration_message or ("人物已锁定" if tracked.last_bbox else "正在寻找本人"),
                nameplate_template=tracked.nameplate_template, yellow_status=tracked.yellow_status,
                search_bbox=tracked.search_bbox, predicted_feet=tracked.predicted_feet,
                minimap_dot=tracked.minimap_dot,
                minimap_world_sample=getattr(tracked, "minimap_world_sample", None),
                world_prediction_age_s=getattr(tracked, "world_prediction_age_s", None),
                world_prediction_limit_s=getattr(tracked, "world_prediction_limit_s", STATIONARY_WORLD_ESTIMATE_MAX_AGE),
                extended_world_estimate=getattr(tracked, "extended_world_estimate", False),
                directional_stationary_estimate=getattr(tracked, "directional_stationary_estimate", False),
                certified_stationary_world=getattr(tracked, "certified_stationary_world", False),
                patrol_stop_feet=getattr(tracked, "patrol_stop_feet", None),
                estimate_diagnostic=estimate_diagnostic,
                lost_stationary_owner=getattr(tracked, "lost_stationary_owner", None),
            )
        return PlayerState(
            bbox=tracked.bbox, feet_point=tracked.feet, score=tracked.score, locked=True,
            face=tracked.facing, role_identity=tracked.identity,
            face_score=getattr(tracked, "face_score", 0.), face_margin=getattr(tracked, "face_margin", 0.),
            pose_status=getattr(tracked, "pose_status", ""),
            search_mode="名牌跟踪" if tracked.nameplate_box else "人物框续接",
            nameplate_status=tracked.calibration_message or "人物已锁定", nameplate_tag_box=tracked.nameplate_box,
            nameplate_template=tracked.nameplate_template,
            nameplate_center_x=tracked.feet[0] if tracked.nameplate_box else None,
            nameplate_body_bbox=tracked.bbox if tracked.nameplate_box else None,
            yellow_status=tracked.yellow_status,
            feature_bbox=tracked.feature_bbox, search_bbox=tracked.search_bbox,
            feature_score=getattr(tracked, "feature_score", None),
            predicted_feet=tracked.predicted_feet,
            minimap_dot=tracked.minimap_dot,
            minimap_world_sample=getattr(tracked, "minimap_world_sample", None),
        )

    def _worker_run(self,cap):
        self._nearby_mob.reset()
        hybrid_preview = getattr(self, "_hybrid_monster_preview", None)
        raffle_gate = getattr(self, "_raffle_gate", None)
        if raffle_gate is not None:
            raffle_gate.reset()
        if self.yolo is not None:
            self.yolo.reset_overlap()
        previous_frame = None
        previous_sample_seq = None
        previous_sample_epoch = None
        last_reviewed_attack = getattr(self, "_monster_attack", None)
        close_tracker = CloseTargetTracker()
        continuity = PreviewContinuity()
        player_hint = None
        player_reference = None
        player_seen_at = 0.0
        fairy_owner_calibration = FairyOwnerCalibration()
        group_reference = None
        group_preview_scope = None
        group_preview_owner_at = float("-inf")
        while not self._worker_stop.is_set():
            t0=time.time()
            use_yolo = False
            # ★ 画面来源可能被换掉（用户在「+」号里切换，或点开始时重建）。
            #   本线程是在启动时把 source **绑死**在 cap 里的 ——
            #   一旦外面换了源，这里还抱着旧连接，于是：
            #       · 本线程（预览）用旧连接，看着一切正常
            #       · Capture（小地图/血蓝/击杀）用新连接
            #   而被控端画面端口一次只服务一个订阅者 -> 后来那个被饿死，
            #   表现就是"预览很快，但坐标/血蓝全是 --、点开始角色不动"。
            #   所以每轮都核对一次，变了就跟着换。
            try:
                if getattr(cap, "source", None) is not getattr(self, "frame_source", None):
                    try:
                        cap.close()
                    except Exception:
                        pass
                    # 换源时同样走流水线（fps 上限沿用启动时算出的那个）
                    cap = self._worker_capture()
                    previous_frame = None
                    previous_sample_seq = None
                    previous_sample_epoch = None
                    last_reviewed_attack = getattr(self, "_monster_attack", None)
                    player_hint = None
                    player_reference = None
                    player_seen_at = 0.0
                    self._nearby_mob.reset()
                    VisionPanel._close_maple_role(self)
                    fairy_owner_calibration = FairyOwnerCalibration()
                    if self.yolo is not None:
                        self.yolo.reset_overlap()
                    # 把属性也同步过去，方便外面观察/排查（worker 用的是局部 cap）
                    try:
                        self.cap = cap
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                with self._res_lock:
                    reset_role = self._role_reset_pending
                    self._role_reset_pending = False
                    if reset_role:
                        self._role_refresh_on_next_frame = self._role_refresh_pending
                        self._role_refresh_pending = False
                    do_reload = self._reload_pending
                    self._reload_pending = False
                    if reset_role or do_reload:
                        continuity = PreviewContinuity()
                        self._close_attack = None
                        self._preview_confirmed = None
                        VisionPanel._clear_group_observations(self)
                    group_generation = getattr(self, "_group_observation_generation", 0)
                if reset_role:
                    if hybrid_preview is not None:
                        hybrid_preview.clear()
                    VisionPanel._close_maple_role(self)
                    player_hint = player_reference = None
                    player_seen_at = 0.0
                    fairy_owner_calibration = FairyOwnerCalibration()
                if not self.vision_on:
                    if hybrid_preview is not None:
                        hybrid_preview.clear()
                    self._worker_stop.wait(0.2)
                    continue
                if do_reload:
                    self._apply_reload()
                    player_reference = None
                context = self._nearby_map
                source = cap.source
                await_sample = getattr(source, "wait_for_new_sample", None)
                sample = None
                sample_problem = ""
                try:
                    if callable(await_sample):
                        sample = await_sample(previous_sample_seq)
                        if sample is not None:
                            previous_sample_seq = sample.sequence
                            sample_problem = source.sample_issue(sample)
                            if previous_sample_epoch != sample.epoch:
                                if previous_sample_epoch is not None:
                                    self._nearby_mob.reset()
                                    with self._res_lock:
                                        self._stationary_directional_combat_lease = None
                                previous_sample_epoch = sample.epoch
                                VisionPanel._close_maple_role(self)
                                player_hint = player_reference = None
                                player_seen_at = 0.0
                                fairy_owner_calibration = FairyOwnerCalibration()
                        f = sample.frame if sample is not None and not sample_problem else None
                    else:
                        await_frame = getattr(source, "wait_for_new_frame", None)
                        f = await_frame(previous_frame) if callable(await_frame) else cap.grab()
                    if f is not None:
                        previous_frame = f
                        capture_ts = sample.captured_at if sample is not None else time.time()
                        capture_mono = sample.captured_mono if sample is not None else time.monotonic()
                    self._cap_err=None
                except Exception as _ce:
                    f=None; self._cap_err=_ce
                if context is not self._nearby_map or source is not self.frame_source:
                    continue
                if f is None:
                    player_reference = None
                    if not getattr(self, "_cap_failed", False):
                        if hybrid_preview is not None:
                            hybrid_preview.clear()
                        if raffle_gate is not None:
                            raffle_gate.reset()
                        self._nearby_mob.reset()
                        if self.yolo is not None:
                            self.yolo.reset_overlap()
                        with self._res_lock:
                            self._cap_failed = True
                            VisionPanel._clear_group_observations(self)
                            self._last_capture_sample = None
                            self._last_frame = None
                            self._last_overlay = ()
                            self._preview_boxes = ()
                            self._preview_guides = self._paint_preview = None
                            continuity = PreviewContinuity()
                            self._preview_confirmed = None
                            self._latest_pkg = None
                    if sample_problem in ("no_signal", "blank", "hdcp"):
                        self._worker_stop.wait(0.12)
                        continue
                    _streak=getattr(self,"_cap_fail_streak",0)+1
                    self._cap_fail_streak=_streak
                    _now=time.time()
                    if _streak==1 or (_now-getattr(self,"_cap_last_log",0.0))>=10.0:
                        self._cap_last_log=_now
                        _err=str(getattr(self,"_cap_err","") or "")
                        _hint=("：多半是锁屏 / 显示器休眠 / 远程桌面断开会话 / 游戏窗口被最小化，"
                               "恢复显示后会自动继续") if "BitBlt" in _err else ""
                        self._log("⚠️ 抓不到画面（连续 %d 次）%s%s"
                                  % (_streak, _hint,
                                     ("；%s" % _err[:80]) if (_err and "BitBlt" not in _err) else ""))
                    if not callable(await_sample):
                        self._worker_stop.wait(min(1.0, 0.15*_streak))
                else:
                    recognition_started_ns = time.perf_counter_ns()
                    yolo_started_ns = yolo_ready_ns = None
                    failed_reads = getattr(self, "_cap_fail_streak", 0)
                    self._cap_err=None
                    st=None; mobs=None
                    template_ran = False
                    airborne_preview = ()
                    held_tomb_preview = ()
                    minimap_box = None
                    cw_yolo = self._cw_yolo_selected()
                    use_yolo = self._use_yolo()
                    group_attack = getattr(self, "_group_attack", False)
                    group_hold_mobs = ()
                    group_hold_owner = None
                    group_trace = None
                    directional_candidates = ()
                    patrol_stop_observation = None
                    recover_world_group = False
                    group_scope = ((id(source), id(context), sample.epoch, group_generation)
                                   if group_attack and sample is not None else None)
                    runs_before = getattr(self.yolo, "inference_count", 0)
                    input_mode = str(self.cfg.get("yolo_input_mode", "fullframe") or "fullframe").lower()
                    full_frame = input_mode.startswith("full") or input_mode in ("frame", "整帧")
                    if use_yolo and cw_yolo and full_frame and not self.yolo.loaded:
                        self.yolo._ensure_loaded()
                    use_full_frame_candidates = use_yolo and full_frame and (cw_yolo or self.yolo.has_self)
                    preview_scope = ((group_scope, self.attack_range_px, self.attack_box_h)
                                     if group_scope is not None and cw_yolo and use_full_frame_candidates
                                     and context[0] == TOMB_I else None)
                    if preview_scope != group_preview_scope:
                        self._nearby_mob.reset()
                        group_preview_scope = preview_scope
                        group_preview_owner_at = float("-inf")
                        group_reference = None
                    check_level = use_yolo and not group_attack and self.yolo.cfg.get("yolo_level_filter", True)
                    if use_full_frame_candidates:
                        now = time.monotonic()
                        hint_age = now - player_seen_at
                        hint = (player_hint if player_reference is not None
                                and player_reference[0] is context and hint_age <= .55 else None)
                        yolo_started_ns = time.perf_counter_ns()
                        detected, candidates = self.yolo.detect(
                            f, player_hint=hint, recover_overlap=True, probe_weak_players=False,
                            reject_dying_overlap=cw_yolo and context[0] in REGIONAL_OVERLAP_MAPS,
                            all_levels=True,
                            collect_dying=cw_yolo and sample is not None,
                        )
                        yolo_ready_ns = time.perf_counter_ns()
                        if (context is not self._nearby_map or source is not self.frame_source
                                or self._role_reset_pending
                                or sample is not None and source.sample_issue(sample)):
                            continue
                        minimap_box = self.yolo.minimap_box
                        st = self._track_nameplate_player(
                            f, detected, capture_mono, stream_epoch=sample.epoch if sample is not None else None)
                        provisional_role_frame = VisionPanel._is_provisional_role_frame(
                            getattr(st, "estimate_diagnostic", None))
                        if (cw_yolo and sample is not None and self.yolo.inference_count > runs_before
                                and getattr(st, "patrol_stop_feet", None) is not None):
                            patrol_stop_observation = VisionPanel._patrol_stop_observation(
                                self, sample, st, context[0], candidates)
                        if (not provisional_role_frame and group_attack and cw_yolo
                                and context[0] == TOMB_I and sample is not None
                                and self.yolo.inference_count > runs_before):
                            confirmed = bool(st.bbox is not None and st.locked and not st.predicted)
                            if not confirmed:
                                recover_world_group = self._world_group_recovery_allowed(st, sample)
                            reference_frame = sample.sequence if confirmed else None
                            if (not confirmed and player_reference is not None
                                    and player_reference[0] is context
                                    and 0 <= capture_mono - player_reference[2] <= .95
                                    and (st.last_confirmed_bbox is None or st.last_confirmed_bbox == player_hint)):
                                reference_frame = player_reference[3]
                            group_trace = _GroupCandidateTrace(candidates, confirmed, reference_frame)
                        if not group_attack:
                            directional_candidates = tuple(candidates or ())
                            candidates = list(self.yolo.preview_monsters or candidates)
                        if st.bbox and not st.predicted and check_level:
                            candidates = self.yolo._filter_same_level(st.bbox, candidates)
                        self._yolo_hit = True
                        self._last_yolo_mobs = []
                        self._last_yolo_preview_mobs = self.yolo.preview_monsters
                        self._last_roi = None
                        mobs = []
                        soldier_crops = {} if cw_yolo and context[0] == TOMB_III else None
                        if st.bbox and st.locked and not st.predicted:
                            actors = self.yolo.player_candidates
                            regional = cw_yolo and context[0] in REGIONAL_OVERLAP_MAPS
                            if cw_yolo and self.yolo.separates_pets and (regional or context[0] in PERION_MAPS):
                                recent = (hint is not None and hint_age <= .20 and player_reference is not None
                                          and player_reference[0] is context)
                                avatar_frame, avatar_box = (player_reference[1], hint) if recent else (f, st.bbox)
                                candidates, copies = filter_avatar_copies(f, st.bbox, avatar_frame, avatar_box, candidates)
                                if copies:
                                    actors = (*actors, *copies)
                                    self._last_yolo_preview_mobs = tuple(
                                        mob for mob in self._last_yolo_preview_mobs or () if mob[1:5] not in copies)
                            player_hint = tuple(st.bbox)
                            player_seen_at = now
                            player_reference = (context, f, capture_mono,
                                                sample.sequence if sample is not None else None,
                                                getattr(st, "minimap_world_sample", None))
                            ax, ay = self._update_anchor(*st.foot())
                            roi = self._yolo_rect(ax, ay, f.shape[1], f.shape[0])
                            if group_attack:
                                roi = self._extend_roi_to_attack_box(roi, st.bbox, f.shape)
                            x1, y1, x2, y2 = roi
                            self._last_roi = (int(x1), int(y1), int(x2), int(y2))
                            recovered = None
                            if regional and check_level:
                                candidates = self._filter_regional_level(st.bbox, candidates, f.shape[0])
                            if cw_yolo and self.yolo.separates_pets:
                                if regional:
                                    fairy_mask = fairy_owner_calibration.observe(
                                        context, st.bbox, st.nameplate_body_bbox)
                                    if fairy_mask is not None:
                                        self._nearby_mob.set_fairy_owner_mask(f, fairy_mask)
                                recovered = self._nearby_mob.update(
                                    f, context, st.bbox, candidates, actors, skeleton_recovery_x=self.attack_range_px,
                                    crop_cache=soldier_crops)
                                if group_trace is not None:
                                    group_trace.recovery("nearby_update", (recovered,) if recovered is not None else ())
                                if context is self._nearby_map and self._nearby_mob.tomb_hops:
                                    shown = self._last_yolo_preview_mobs or ()
                                    airborne_preview = tuple(
                                        hop for hop in self._nearby_mob.tomb_hops
                                        if not any(_iou4(hop[1:5], other[1:5]) >= .35 for other in shown))
                                    if airborne_preview:
                                        self._last_yolo_preview_mobs = (*shown, *airborne_preview)
                            if recovered is not None and context is self._nearby_map:
                                extra = [recovered]
                                if check_level:
                                    extra = self.yolo._filter_same_level(st.bbox, extra)
                                    if regional:
                                        extra = self._filter_regional_level(st.bbox, extra, f.shape[0])
                                if extra:
                                    candidates = [*candidates, *extra]
                                    self._last_yolo_preview_mobs = (*(self._last_yolo_preview_mobs or ()), *extra)
                            if soldier_crops is not None:
                                shown = self._last_yolo_preview_mobs or ()
                                soldiers = self._nearby_mob.recover_tomb_soldiers(
                                    f, st.bbox, shown, actors, crop_cache=soldier_crops)
                                self._last_yolo_preview_mobs = self._nearby_mob.merge_tomb_soldiers(shown, soldiers)
                                if check_level:
                                    soldiers = self.yolo._filter_same_level(st.bbox, soldiers)
                                    soldiers = self._filter_regional_level(st.bbox, soldiers, f.shape[0])
                                candidates = self._nearby_mob.merge_tomb_soldiers(candidates, soldiers)
                            self._last_yolo_mobs = candidates
                            mobs = self._filter_yolo_roi(candidates, x1, y1, x2, y2, f.shape[1], f.shape[0])
                        else:
                            recent_tomb_player = (not provisional_role_frame and soldier_crops is not None and st.locked
                                                  and player_hint is not None and st.last_confirmed_bbox == player_hint
                                                  and player_reference is not None and player_reference[0] is context
                                                  and 0 <= capture_mono - player_reference[2] <= .65)
                            if recent_tomb_player:
                                # The last role box only centers the crop. Held poses cannot steer combat.
                                shown = self._last_yolo_preview_mobs or ()
                                held_tomb_preview = self._nearby_mob.recover_tomb_soldiers(
                                    f, player_hint, shown, self.yolo.player_candidates, crop_cache=soldier_crops)
                                self._last_yolo_preview_mobs = self._nearby_mob.merge_tomb_soldiers(
                                    shown, held_tomb_preview)
                            if (not provisional_role_frame and group_attack
                                    and player_hint is not None and player_reference is not None
                                    and player_reference[0] is context and 0 <= hint_age <= .95
                                    and self.yolo.inference_count > runs_before):
                                bounds = attack_box_bounds(player_hint, self.attack_range_px, self.attack_box_h)
                                recent_mobs = self._filter_yolo_roi(candidates, *bounds, f.shape[1], f.shape[0])
                                if context[0] == TOMB_I:
                                    recent_mobs = filter_tomb_scenery(f, recent_mobs)
                                group_hold_mobs = tuple(recent_mobs)
                                owner_age = capture_mono - player_reference[2]
                                if 0 <= owner_age <= .95:
                                    group_hold_owner = (player_hint, owner_age)
                                if recent_tomb_player:
                                    held_tomb_preview = self._nearby_mob.merge_tomb_soldiers(
                                        group_hold_mobs, held_tomb_preview)
                        if preview_scope is not None and (recover_world_group or
                                st is not None and st.locked and not st.predicted and st.bbox is not None):
                            group_preview_owner_at = capture_mono
                        if st is None or not st.locked or st.predicted:
                            # A short proof gap can outlast a preview job. Retention alone does
                            # not let an unproven frame use its result.
                            keep_preview = (preview_scope is not None
                                            and 0 <= capture_mono - group_preview_owner_at <= .20)
                            if preview_scope is not None or st is None or st.predicted:
                                self._nearby_mob.reset(preserve_preview=keep_preview)
                            if preview_scope is not None and (st is None or not st.locked):
                                group_reference = None
                    elif use_yolo:
                        st = self._track_nameplate_player(
                            f, None, capture_mono, stream_epoch=sample.epoch if sample is not None else None)
                        provisional_role_frame = VisionPanel._is_provisional_role_frame(
                            getattr(st, "estimate_diagnostic", None))
                        if self._worker_stop.is_set():
                            break

                        # 2) 计算“玩家附近识别区”，但这里只用于过滤 YOLO 的结果，绝不再把图像裁小后送进模型。
                        #    这样模型看到的输入分布和独立测试保持一致，避免“小 ROI -> 放大到 640/960”导致类别漂移。
                        foot=st.foot() if (st is not None and getattr(st,"bbox",None)) else None
                        if foot is None and self.last_state is not None and getattr(self.last_state,"bbox",None):
                            foot=self.last_state.foot()      # 玩家暂时丢了就用上一帧位置
                        if foot is None:
                            foot=(f.shape[1]//2, f.shape[0]//2)   # 兜底：画面中央
                        if provisional_role_frame:
                            ax, ay = self._anchor or foot
                        else:
                            ax, ay = self._update_anchor(*foot)
                        roi = self._yolo_rect(ax,ay,f.shape[1],f.shape[0])
                        if group_attack and st is not None and st.bbox is not None:
                            roi = self._extend_roi_to_attack_box(roi, st.bbox, f.shape)
                        x1, y1, x2, y2 = roi
                        self._last_roi=(int(x1),int(y1),int(x2),int(y2))

                        cmobs = None
                        try:
                            prof=self._yolo_profile()
                            now = time.monotonic()
                            full_every = float(self.cfg.get("yolo_full_scan_sec", 0) or prof.get("full_scan_sec", 3.0))
                            need_full = full_every > 0 and now - getattr(self, "_last_yolo_full_t", 0.0) >= full_every
                            yolo_started_ns = time.perf_counter_ns()
                            if full_frame:
                                _, raw = self.yolo.detect(f, all_levels=group_attack)
                                self._last_yolo_preview_mobs = self.yolo.preview_monsters
                            else:
                                self._last_yolo_preview_mobs = None
                                raw = self._yolo_detect_windows(
                                    f, foot[0], foot[1], self._last_roi, far=need_full, all_levels=group_attack)
                            yolo_ready_ns = time.perf_counter_ns()
                            raw = list(raw or [])
                            self._last_yolo_mobs = raw
                            cmobs = list(raw)
                            self._yolo_hit = True
                            self._last_yolo_full_t = now
                        except Exception as e:
                            self._last_yolo_preview_mobs = None
                            self._log(f"YOLO 检测异常：{e}")
                            self._yolo_hit=False

                        # 3) YOLO 已经返回全帧坐标；这里只按玩家附近矩形过滤，保持原脚本的追怪范围。
                        if not group_attack and (not getattr(self, "_yolo_hit", True)) and self._last_mobs is not None:
                            mobs = list(self._last_mobs)
                        elif cmobs is not None:
                            mobs = list(cmobs)
                        else:
                            mobs=[]
                        mobs=self._filter_yolo_roi(mobs, x1,y1,x2,y2, f.shape[1], f.shape[0])

                        if not self.yolo.available:
                            if not self._yolo_fallback_logged:
                                self._yolo_fallback_logged=True
                                if cw_yolo:
                                    self._log(f"⚠️ CW YOLO 不可用（{self.yolo.load_error}），暂停怪物识别")
                                else:
                                    self._log(f"⚠️ YOLO 不可用（{self.yolo.load_error}），已回退模板识别")
                            if cw_yolo:
                                mobs=[]
                            else:
                                attack_box = (self.attack_range_px, self.attack_box_h) if group_attack else None
                                mobs = self.monster.detect(f, st, attack_box=attack_box)
                                template_ran = True
                    else:
                        st = self._track_nameplate_player(
                            f, None, capture_mono, stream_epoch=sample.epoch if sample is not None else None)
                        provisional_role_frame = VisionPanel._is_provisional_role_frame(
                            getattr(st, "estimate_diagnostic", None))
                        if not cw_yolo:
                            attack_box = (self.attack_range_px, self.attack_box_h) if group_attack else None
                            mobs = self.monster.detect(f, st, attack_box=attack_box)
                            template_ran = True
                    yolo_ran = getattr(self.yolo, "inference_count", 0) > runs_before
                    if yolo_ran:
                        self.yolo_frame_count += 1
                    if cw_yolo and mobs is None:
                        mobs=[]
                    if cw_yolo and context[0] == TOMB_I:
                        mobs = filter_tomb_scenery(f, mobs or ())
                        if group_attack and st is not None and st.locked and not st.predicted and st.bbox:
                            mobs = self._remove_group_avatar(f, st.bbox, mobs)
                            mobs = filter_tomb_group_duplicates(f, mobs)
                        if not group_attack and self._last_yolo_preview_mobs is not None:
                            self._last_yolo_preview_mobs = filter_tomb_scenery(f, self._last_yolo_preview_mobs)
                    preview_extra = ()
                    group_review_pending = False
                    show_monsters = getattr(self, "merge_to_game_view", False) or getattr(self, "visible", False)
                    if not provisional_role_frame and use_yolo and cw_yolo and (group_attack or show_monsters):
                        player_box = st.bbox if st is not None and st.locked and not st.predicted else None
                        if group_attack and player_box is not None:
                            recovered = self._nearby_mob.preview_skeletons(
                                f, context[0], mobs or (), player=player_box,
                                player_candidates=self.yolo.player_candidates, for_group=True,
                                group_attack_box=(self.attack_range_px, self.attack_box_h))
                            group_review_pending = self._nearby_mob.group_review_pending
                            if group_trace is not None:
                                group_trace.recovery("group_preview", recovered)
                            if recovered:
                                mobs = [*(mobs or ()), *recovered]
                        elif not group_attack and (preview_map := self._preview_overlap_map_id(source, context)) is not None:
                            shown = self._last_yolo_preview_mobs
                            primary = shown if shown is not None else mobs
                            preview_extra = self._nearby_mob.preview_skeletons(
                                f, preview_map, primary, player=player_box, player_candidates=self.yolo.player_candidates)
                            if preview_extra:
                                self._last_yolo_preview_mobs = (*primary, *preview_extra)
                    if raffle_gate is not None:
                        if (cw_yolo and context[0] == PRIMEVAL_FOREST_III and st is not None
                                and st.bbox is not None and st.locked and not st.predicted):
                            stamp = sample.captured_mono if sample is not None else time.monotonic()
                            scope = (source, sample.epoch if sample is not None else 0, context)
                            mobs = raffle_gate.filter(f, mobs or (), stamp, scope)
                        else:
                            raffle_gate.reset()
                    # 轨迹跟踪：稳定框、抗短暂遮挡（被特效/伤害数字挡住不会误判消失）
                    if not provisional_role_frame and self.tracker is not None and mobs is not None:
                        try:
                            mobs=self.tracker.update(mobs)
                        except Exception as e:
                            self._log(f"轨迹跟踪异常：{e}")
                    # 尺寸过滤 + 跟宠过滤（两个后端都走这里）
                    if not provisional_role_frame and mobs is not None:
                        classified = use_yolo and self.yolo.available and self.yolo.separates_pets
                        mobs = self._filter_monsters(st, mobs, classified_mobs=classified)
                    observation = None
                    observation_required = group_scope is not None and use_full_frame_candidates and cw_yolo
                    if observation_required and yolo_ran and not provisional_role_frame:
                        observation = VisionPanel._make_group_observation(
                            self, group_scope, context[0], sample, st, mobs,
                            group_hold_owner, group_hold_mobs, world_candidates=candidates,
                            group_trace=group_trace, recover_world_group=recover_world_group,
                            confirmed_reference=group_reference)
                    directional_observation = None
                    if (not provisional_role_frame and not group_attack and cw_yolo and use_full_frame_candidates
                            and sample is not None and yolo_ran):
                        confirmed_world = (player_reference[4] if player_reference is not None
                                           and player_reference[0] is context
                                           and getattr(st, "last_confirmed_bbox", None) == player_hint else None)
                        directional_observation = VisionPanel._directional_observation(
                            self, sample, st, context[0], directional_candidates, check_level=check_level,
                            confirmed_mobs=mobs, confirmed_world=confirmed_world)
                    close_contact = VisionPanel._observe_close_target(
                        self, close_tracker, f, st, sample, context[0], group_attack,
                        observation if group_attack else directional_observation, mobs,
                        not provisional_role_frame and (template_ran or yolo_ran)
                        and (not observation_required or observation is not None))
                    self._last_frame = f
                    # 每隔几帧用当前检测结果复核待确认目标。
                    if not provisional_role_frame:
                        attack = getattr(self, "_monster_attack", None)
                        if (self.tracker is not None and attack is not None
                                and attack is not last_reviewed_attack and 0 <= time.monotonic() - attack[0] <= .5):
                            last_reviewed_attack = attack
                            self.tracker.mark_attack(attack[1])
                            self._verify_pending()
                        elif self._frame_seq % max(1, int(self.cfg.get("track_verify_every", 4))) == 0:
                            self._verify_pending()
                    self._frame_seq+=1
                    seq=self._frame_seq; ts=time.time()
                    merged = bool(getattr(self, "merge_to_game_view", False))
                    preview_mobs = (VisionPanel._preview_monster_rows(
                                        self, f, context[0], st, mobs, held_tomb_preview, group_attack,
                                        self._last_yolo_preview_mobs if use_yolo else None)
                                    if show_monsters else ())
                    # ★★★ 2026-10-17（交接文档 10.9 ①）：**预览图像在 worker 里做好**。
                    #   以前 draw() 在 Tk 主线程做"裁 ROI -> cv2.resize -> 逐个画框 ->
                    #   cvtColor -> PIL"，和状态机、_refresh_* 轮询、按键/点击入队同在主线程，
                    #   所以预览一卡，操作手感就跟着抖（用户明确要求解决的点）。
                    #   现在：这里顺手把显示用的 PIL 图做出来，主线程只 ImageTk.PhotoImage + 摆图。
                    #   只在**预览可见**且**上一张已经被画掉**时才准备 —— 预览 20 帧 / 识别 30 帧
                    #   的时候不会白做 1/3 的图，同一张图也不会被反复重画。
                    # Publish the same rows even if the small preview window is hidden.
                    shown = preview_mobs
                    if show_monsters and not group_attack:
                        shown = (*(mobs or ()), *held_tomb_preview, *airborne_preview, *preview_extra)
                    if show_monsters and close_contact is not None:
                        # Paint the bounded hold separately, never in live_mobs or patrol_mobs.
                        shown = tuple(m for m in shown if len(m) < 6 or m[5] != "pred")
                        if close_contact["pred"] is not None:
                            shown = (*shown, close_contact["pred"])
                    # Stabilize only the raster overlay. Keep raw scores, hybrid inputs and
                    # combat observations paired with their original measurement frame.
                    display, guides, paint, _pv = st, None, None, None
                    role_overlay = overlay = preview_boxes = ()
                    try:
                        if show_monsters:
                            combat = VisionPanel._combat_preview_active(self, capture_mono)
                            display = VisionPanel._preview_role(self, f.shape, st, capture_mono, sample, combat=combat)
                            packet = observation if group_attack else directional_observation
                            if not provisional_role_frame and (yolo_ran or template_ran):
                                guides = VisionPanel._debug_guides(
                                    self, st, shown, packet,
                                    full_mobs=preview_mobs if use_full_frame_candidates and yolo_ran else ())
                            ranges, matches = VisionPanel._role_overlay_boxes(self, f.shape, display)
                            preview_boxes = VisionPanel._scored_preview_boxes(display, shown, ranges, matches)
                            if merged:
                                role_overlay = (*ranges, *matches)
                                overlay = (*VisionPanel._monster_overlay_boxes(preview_mobs), *role_overlay)
                            gone = [m[1:5] for m in (packet or {}).get("dying_mobs", ())]
                            if close_contact and close_contact["status"] not in ("held", "visible"):
                                gone.append(close_tracker.box)
                            scope = (id(source), id(context), getattr(sample, "epoch", None), group_attack,
                                     f.shape[:2], getattr(display, "role_identity", None))
                            if getattr(st, "black_screen", False):
                                continuity = PreviewContinuity()
                            else:
                                support = ()
                                if combat and yolo_ran and use_full_frame_candidates:
                                    if not packet:
                                        gone.extend(m[1:5] for m in getattr(self.yolo, "dying_detections", ()) or ())
                                    if not group_attack and (display is not st or provisional_role_frame):
                                        support = VisionPanel._monster_overlay_boxes(preview_mobs, scored=True)
                                paint = continuity.update(scope, capture_mono, preview_boxes, guides, gone,
                                                          combat=combat, support=support)
                        if bool(getattr(self, "visible", False)) and self._preview_needed():
                            if provisional_role_frame and display is st and not continuity.actor:
                                _pv = self._prepare_preview(f, st, shown)
                            else:
                                _pv = self._prepare_preview(f, st, shown, preview=(display, guides, paint))
                    except Exception as _pe:
                        _pv=None
                        try:self._log(f"预览图像准备异常：{_pe}")
                        except Exception:pass
                    with self._res_lock:
                        if (self._role_reset_pending or source is not self.frame_source
                                or context is not self._nearby_map
                                or sample is not None and source.sample_issue(sample)):
                            continue
                        if (getattr(st, "directional_stationary_estimate", False)
                                and not getattr(st, "certified_stationary_world", False)
                                and not VisionPanel._directional_stationary_lease_active(self, capture_mono)):
                            continue
                        self._cap_failed = False
                        self._cap_fail_streak = 0
                        self._result_source = source
                        self._result_map = context
                        self._last_capture_sample = sample
                        if getattr(self, "_collecting_poses", False):
                            self._pose_frame = (capture_mono, sample.epoch if sample is not None else None,
                                                f, minimap_box)
                        self._last_minimap_box = minimap_box
                        self._last_overlay = overlay
                        self._preview_boxes = preview_boxes
                        self._preview_guides = guides
                        self._paint_preview = paint if merged else None
                        self._last_annot_frame = f if merged else None
                        self._last_annot_ts = ts if merged else 0.0
                        self._result_close_contact = close_contact
                        self._result_frame_height = f.shape[0]
                        self.last_state=st; self.last_monsters=mobs; self.last_frame_ts=ts
                        self._result_group_attack = group_attack
                        self._result_group_review_pending = group_review_pending
                        self._result_group_hold_mobs = group_hold_mobs
                        self._result_group_observation_required = observation_required
                        self._result_regular_monsters_current = (
                            not provisional_role_frame and not observation_required and mobs is not None
                            and (template_ran or (yolo_ran and getattr(self, "_yolo_hit", True)))
                            and not (cw_yolo and use_full_frame_candidates
                                     and getattr(self.yolo, "supports_dying_observation", False)))
                        if group_generation == getattr(self, "_group_observation_generation", 0):
                            self._result_directional_observation = directional_observation
                            self._result_patrol_stop_observation = patrol_stop_observation
                        VisionPanel._publish_group_observation(self, group_scope, observation)
                        if (preview_scope is not None and observation is not None
                                and observation["owner_state"] == "confirmed"):
                            group_reference = (observation, f) if observation["live_mobs"] else None
                        self._last_capture_ts = capture_ts
                        if not provisional_role_frame and getattr(self, "_yolo_hit", True):
                            self._last_mobs = list(mobs) if mobs else []
                        # 预览包只在新图做好时替换（否则主线程会把同一张图重画一遍，
                        # 帧数统计也跟着虚高）
                        if _pv is not None:
                            _pv["seq"]=seq; _pv["ts"]=ts
                            self._latest_pkg=_pv
                        self._result_timing = {
                            "capture_sequence": sample.sequence if sample is not None else None,
                            "capture_epoch": sample.epoch if sample is not None else None,
                            "captured_mono": capture_mono,
                            "captured_ns": getattr(sample, "captured_perf_ns", None),
                            "recognition_started_ns": recognition_started_ns,
                            "yolo_started_ns": yolo_started_ns if yolo_ran and yolo_ready_ns is not None else None,
                            "yolo_ready_ns": yolo_ready_ns if yolo_ran else None,
                            "published_ns": time.perf_counter_ns(),
                        }
                    if hybrid_preview is not None:
                        if (merged and cw_yolo and yolo_ran and sample is not None
                                and callable(await_sample) and self.cfg.get("hybrid_monster_preview", True)):
                            scope = VisionPanel._hybrid_preview_scope(source, context, sample, group_attack)
                            observed_mobs = tuple(mob[:5] for mob in preview_mobs
                                                  if isinstance(mob, (tuple, list)) and len(mob) >= 5
                                                  and (len(mob) == 5 or mob[5] != "pred"))
                            actor_box = st.bbox if st is not None and st.locked and not st.predicted else None
                            hybrid_preview.offer(source, scope, sample, observed_mobs, actor_box, role_overlay)
                        elif not merged or not cw_yolo or not self.cfg.get("hybrid_monster_preview", True):
                            hybrid_preview.clear()
                    observer = getattr(self, "_published_frame_observer", None)
                    if observer is not None:
                        inference_number = getattr(self.yolo, "inference_count", 0)
                        observer(self, sample, st, inference_number if inference_number > runs_before else None)
                    if failed_reads:
                        self._log("✅ 画面已恢复，继续识别（刚才连续失败 %d 次）" % failed_reads)
            except Exception as e:
                try:self._log(f"视觉识别线程异常：{e}")
                except Exception:pass
            if not use_yolo:
                try:
                    rate = float(self.cfg.get("recog_fps", 30) or 30)
                except (TypeError, ValueError):
                    rate = 30.0
                if rate > 0:
                    self._worker_stop.wait(max(0.0, min(0.25, 1.0 / rate - (time.time() - t0))))

    def _clear_group_observations(self):
        """Invalidate the published history under the result lock."""
        self._group_observation_generation = getattr(self, "_group_observation_generation", 0) + 1
        self._result_group_observation = None
        self._result_directional_observation = None
        self._result_patrol_stop_observation = None
        self._group_observations = ()

    def _publish_group_observation(self, scope, observation):
        if scope is None:
            self._result_group_observation = None
            self._group_observations = ()
            return
        if scope[-1] != getattr(self, "_group_observation_generation", 0):
            return
        history = getattr(self, "_group_observations", ())
        if history and scope != history[-1]["scope"]:
            history = ()
        if observation is not None:
            if not history or observation["capture_sequence"] > history[-1]["capture_sequence"]:
                history = (*history[-15:], observation)
            else:
                observation = None
        self._group_observations = history
        self._result_group_observation = observation

    @staticmethod
    def _certified_world_owner(state, sample, max_frame_age):
        diagnostic = getattr(state, "estimate_diagnostic", None)
        trace = getattr(diagnostic, "stationarity_trace", None) or {}
        if (sample is None or not getattr(state, "certified_stationary_world", False)
                or not state.locked or not state.predicted or state.prediction_source != "world"
                or getattr(diagnostic, "reason", "") != "certified_stationary_world"
                or diagnostic.world_blocker or trace.get("direction") != 0
                or trace.get("horizontal_moving") is not False):
            return None
        world = state.minimap_world_sample
        age = state.world_prediction_age_s
        limit = state.world_prediction_limit_s
        elapsed = time.monotonic() - sample.captured_mono
        if (world is None or world[0] != sample.captured_mono
                or not all(math.isfinite(value) for value in world[1:])
                or age is None or age != diagnostic.lock_age_s or limit != diagnostic.limit_s
                or not 0 < age <= age + elapsed <= limit <= 1.
                or not 0 <= elapsed <= max_frame_age):
            return None
        feet = state.predicted_feet
        height, width = sample.frame.shape[:2]
        if feet is None or not (0 <= feet[0] <= width and 0 <= feet[1] <= height):
            return None
        owner = VisionPanel._group_projected_bbox(state.last_confirmed_bbox, feet)
        return (owner, age) if owner is not None else None

    @staticmethod
    def _certified_group_lease_active(panel, sample):
        lease = getattr(panel, "_stationary_symmetric_combat_lease", None)
        movement = getattr(panel, "role_movement_active", None)
        return (sample is not None and lease is not None and getattr(panel, "_group_attack", False)
                and lease[0] <= sample.captured_mono <= time.monotonic() < lease[1]
                and callable(movement) and movement() is False)

    def _directional_observation(self, sample, state, map_id, candidates, *, check_level,
                                 confirmed_mobs=(), confirmed_world=None):
        """同一采集帧内发布人物依据、活怪框与死亡框。"""
        if state is None or not state.locked or not getattr(self.yolo, "supports_dying_observation", False):
            return None
        diagnostic = getattr(state, "estimate_diagnostic", None)
        if VisionPanel._is_provisional_role_frame(diagnostic):
            return None
        certified = getattr(state, "certified_stationary_world", False)
        if certified and (not state.predicted or state.bbox is not None):
            return None
        if not state.predicted and state.bbox is not None:
            owner, lock_age, position = state.bbox, 0., "confirmed"
            candidates = confirmed_mobs or ()
        else:
            position = state.prediction_source
            if diagnostic is None or position not in ("world", "held") or (state.extended_world_estimate and not certified):
                return None
            lock_age = diagnostic.lock_age_s
            trace = diagnostic.stationarity_trace or {}
            feet = state.predicted_feet
            reference_feet = trace.get("confirmed_feet")
            if (trace.get("direction") != 0 or trace.get("horizontal_moving") is not False
                    or not reference_feet or not feet or abs(feet[1] - reference_feet[1]) > 14):
                return None
            if certified:
                certified_owner = VisionPanel._certified_world_owner(state, sample, .20)
                if (certified_owner is None
                        or not VisionPanel._directional_stationary_lease_active(self, sample.captured_mono)):
                    return None
                owner, lock_age = certified_owner
            elif lock_age is None or not 0 < lock_age <= .20:
                return None
            elif position == "world":
                anchor_age, shift = diagnostic.anchor_age_s, diagnostic.projection_delta_px
                if (diagnostic.reason != "world_prediction" or diagnostic.world_blocker
                        or anchor_age is None or not 0 <= anchor_age <= .20 or shift is None or not 0 <= shift <= 24):
                    return None
            else:
                # 沿用画面脚底需要独立小地图证明角色仍在最后确认的位置。
                current_world = state.minimap_world_sample
                if (diagnostic.reason != "flash_hold" or current_world is None or confirmed_world is None
                        or current_world[0] != sample.captured_mono
                        or abs(current_world[0] - confirmed_world[0] - lock_age) > .05
                        or not 0 < current_world[0] - confirmed_world[0] <= .20
                        or not abs(current_world[1] - confirmed_world[1]) <= 8
                        or not abs(current_world[2] - confirmed_world[2]) <= 6
                        or tuple(feet) != tuple(reference_feet)):
                    return None
            if not certified:
                owner = self._group_projected_bbox(state.last_confirmed_bbox, feet)
            if owner is None:
                return None
            if check_level:
                candidates = self.yolo._filter_same_level(owner, candidates)
                if map_id in REGIONAL_OVERLAP_MAPS:
                    candidates = self._filter_regional_level(owner, candidates, sample.frame.shape[0])
            if map_id == TOMB_I:
                candidates = filter_tomb_scenery(sample.frame, candidates)
                candidates = self._remove_group_avatar(sample.frame, owner, candidates)
                candidates = filter_tomb_group_duplicates(sample.frame, candidates)
            candidates = self._filter_monster_size(candidates)
        return {
            "map_id": map_id, "capture_epoch": sample.epoch, "capture_sequence": sample.sequence,
            "capture_ts": sample.captured_at, "captured_mono": sample.captured_mono,
            "owner_bbox": tuple(owner), "owner_age_s": lock_age, "position_source": position,
            "live_mobs": tuple(candidates),
            "dying_mobs": tuple(self.yolo.dying_detections), "dying_supported": True,
            **({"certified_stationary_world": True, "owner_limit_s": state.world_prediction_limit_s} if certified else {}),
        }

    def _patrol_stop_observation(self, sample, state, map_id, candidates):
        """Pair a validated current position with this frame's monsters for a patrol pause."""
        if (not map_id or not state.locked or not state.predicted or state.bbox is not None
                or not getattr(self.yolo, "supports_dying_observation", False)
                or not 0 <= time.monotonic() - sample.captured_mono <= _PATROL_STOP_FRAME_MAX_AGE):
            return None
        diagnostic = state.estimate_diagnostic
        position = state.prediction_source
        feet = state.patrol_stop_feet
        age = getattr(diagnostic, "lock_age_s", None)
        limit = getattr(diagnostic, "limit_s", None)
        reason = getattr(diagnostic, "reason", "")
        if (position not in ("world", "held", "flow") or feet is None or feet != state.predicted_feet
                or age is None or limit is None or not 0 < age <= limit <= 2.5
                or reason not in (
                    "world_prediction", "moving_world_observation", "world_settling_hold",
                    "certified_stationary_world", "flash_hold", "optical_flow",
                )):
            return None
        if reason == "certified_stationary_world" and VisionPanel._certified_world_owner(
                state, sample, _PATROL_STOP_FRAME_MAX_AGE) is None:
            return None
        owner = VisionPanel._group_projected_bbox(state.last_confirmed_bbox, feet)
        if owner is None:
            return None
        x, y, width, height = owner
        frame_height, frame_width = sample.frame.shape[:2]
        if not (0 <= x < x + width <= frame_width and 0 <= y < y + height <= frame_height):
            return None
        left, _, right, _ = attack_box_bounds(owner, self.attack_range_px, self.attack_box_h)
        dying = tuple(self.yolo.dying_detections)
        live = [mob for mob in candidates or () if len(mob) == 5 and mob[3] > 0 and mob[4] > 0
                and left <= mob[1] + mob[3] * .5 <= right
                and not any(_iou4(mob[1:5], dead[1:5]) >= .35 for dead in dying)]
        live = VisionPanel._filter_regional_level(owner, live, frame_height)
        if map_id == TOMB_I:
            live = filter_tomb_scenery(sample.frame, live)
            live = VisionPanel._remove_group_avatar(self, sample.frame, owner, live)
            live = filter_tomb_group_duplicates(sample.frame, live)
        live = VisionPanel._filter_monster_size(self, live)
        if not live:
            return None
        return {
            "map_id": map_id, "capture_epoch": sample.epoch, "capture_sequence": sample.sequence,
            "capture_ts": sample.captured_at, "captured_mono": sample.captured_mono,
            "owner_bbox": owner, "owner_age_s": 0., "visual_lock_age_s": age, "position_source": position,
            "live_mobs": tuple(live), "dying_mobs": dying, "dying_supported": True,
        }

    @staticmethod
    def _group_world_owner(state):
        age = getattr(state, "world_prediction_age_s", None)
        feet = getattr(state, "predicted_feet", None)
        previous = getattr(state, "last_confirmed_bbox", None)
        limit = getattr(state, "world_prediction_limit_s", STATIONARY_WORLD_ESTIMATE_MAX_AGE)
        if (age is None or not 0 < age <= limit or feet is None or previous is None
                or not state.locked or not state.predicted or state.prediction_source != "world"
                or getattr(state, "certified_stationary_world", False)
                or VisionPanel._is_provisional_role_frame(getattr(state, "estimate_diagnostic", None))):
            return None
        box = VisionPanel._group_projected_bbox(previous, feet)
        return (box, age) if box is not None else None

    @staticmethod
    def _group_projected_bbox(previous, feet):
        if previous is None or feet is None:
            return None
        x, y = feet
        _, _, width, height = previous
        if not (math.isfinite(x) and math.isfinite(y) and width > 0 and height > 0):
            return None
        return round(x - width / 2), round(y - height), width, height

    def _world_group_recovery_allowed(self, state, sample):
        owner = VisionPanel._group_world_owner(state)
        lease = getattr(self, "_stationary_symmetric_combat_lease", None)
        if owner is None or lease is None:
            return False
        now = time.monotonic()
        captured = sample.captured_mono
        elapsed = now - captured
        return (lease[0] <= captured <= now < lease[1] and elapsed <= .25
                and owner[1] + elapsed <= getattr(state, "world_prediction_limit_s",
                                                 STATIONARY_WORLD_ESTIMATE_MAX_AGE))

    def _world_group_reference(self, scope, sample, state, owner_box, confirmed_reference):
        if confirmed_reference is None:
            return (), None
        previous, previous_frame = confirmed_reference
        delta = getattr(getattr(state, "estimate_diagnostic", None), "minimap_delta_px", None)
        if (previous["scope"] != scope or previous["capture_sequence"] >= sample.sequence
                or previous["owner_bbox"] != state.last_confirmed_bbox
                or not previous["dying_supported"] or previous["dying_mobs"]
                or previous_frame is sample.frame or delta is None or not math.hypot(*delta) <= 1.5
                or not 0 < sample.captured_mono - previous["captured_mono"]
                <= time.monotonic() - previous["captured_mono"] <= .18):
            return (), None
        x, y, w, h = owner_box
        px, py, pw, ph = previous["owner_bbox"]
        if abs(x + w / 2 - px - pw / 2) > 8 or abs(y + h - py - ph) > 4:
            return (), None
        bounds = attack_box_bounds(owner_box, self.attack_range_px, self.attack_box_h)
        references = tuple(mob for mob in previous["live_mobs"] if _GroupCandidateTrace._center_in(mob[1:5], bounds))
        return (references, previous_frame) if references else ((), None)

    def _recheck_world_group(self, sample, owner_box, candidates, references, previous_frame):
        bounds = attack_box_bounds(owner_box, self.attack_range_px, self.attack_box_h)
        known = tuple(candidates)
        current = []
        for mob in references:
            rect = mob[1:5]
            if mob[0] < .55 or any(_iou4(rect, other[1:5]) >= .35 for other in (*known, *current)):
                continue
            x, y, width, height = rect
            patch = previous_frame[y:y + height, x:x + width]
            if patch.size == 0 or cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() < 10:
                continue
            matched = NearbyMobDetector._match(sample.frame, rect, previous_frame, rect, mob)
            if (matched is None or _iou4(matched[1:5], rect) < .65
                    or not _GroupCandidateTrace._center_in(matched[1:5], bounds)
                    or any(_iou4(matched[1:5], other[1:5]) >= .35 for other in (*known, *current))):
                continue
            current.append(matched)
        return tuple(current)

    def _make_group_observation(self, scope, map_id, sample, state, current_mobs, held_owner, held_mobs, *,
                                world_candidates=(), group_trace=None, recover_world_group=False,
                                confirmed_reference=None):
        if VisionPanel._is_provisional_role_frame(getattr(state, "estimate_diagnostic", None)):
            return None
        owner_box = getattr(state, "bbox", None)
        predicted = getattr(state, "predicted", False)
        locked = getattr(state, "locked", False)
        if locked and predicted:
            player_status = "estimated"
        elif locked and owner_box is not None:
            player_status = "confirmed"
        else:
            player_status = "lost"
        certified = getattr(state, "certified_stationary_world", False)
        if certified:
            world_owner = VisionPanel._certified_world_owner(state, sample, .25)
            if (world_owner is None or not VisionPanel._certified_group_lease_active(self, sample)
                    or not getattr(self.yolo, "supports_dying_observation", False)):
                return None
        else:
            world_owner = VisionPanel._group_world_owner(state)
        lost_owner = getattr(state, "lost_stationary_owner", None) if player_status == "lost" else None
        if player_status == "confirmed":
            owner_state, owner_age = "confirmed", 0.0
            candidates = current_mobs
        elif world_owner is not None or lost_owner is not None:
            owner_state = "world" if world_owner is not None else "lost_stationary"
            owner_box, owner_age = world_owner or lost_owner
            bounds = attack_box_bounds(owner_box, self.attack_range_px, self.attack_box_h)
            height, width = sample.frame.shape[:2]
            candidates = VisionPanel._filter_yolo_roi(self, world_candidates, *bounds, width, height)
            if group_trace is not None:
                group_trace.stage("projected_roi", candidates)
            if map_id == TOMB_I:
                candidates = filter_tomb_scenery(sample.frame, candidates)
                if group_trace is not None:
                    group_trace.stage("scenery", candidates)
        elif held_owner is not None:
            owner_state = "held"
            owner_box, owner_age = held_owner
            candidates = held_mobs
            if group_trace is not None:
                group_trace.stage("held_roi_and_scenery", candidates)
        else:
            owner_state, owner_box, owner_age, candidates = "missing", None, None, ()
        if owner_state in ("held", "world", "lost_stationary"):
            if map_id == TOMB_I:
                candidates = self._remove_group_avatar(sample.frame, owner_box, candidates)
                if group_trace is not None:
                    group_trace.stage("avatar", candidates)
                candidates = filter_tomb_group_duplicates(sample.frame, candidates)
                if group_trace is not None:
                    group_trace.stage("duplicates", candidates)
            candidates = VisionPanel._filter_monster_size(self, candidates)
            if group_trace is not None:
                group_trace.stage("minimum_size", candidates)
        dying = tuple(getattr(self.yolo, "dying_detections", ()))
        dying_supported = bool(getattr(self.yolo, "supports_dying_observation", False))
        confirmed_hints = ()
        rematched_boxes = set()
        if (recover_world_group and owner_state == "world" and map_id == TOMB_I
                and self._world_group_recovery_allowed(state, sample)):
            if dying_supported and not dying:
                confirmed_hints, _ = VisionPanel._world_group_reference(
                    self, scope, sample, state, owner_box, confirmed_reference)
            recovered = self._nearby_mob.preview_skeletons(
                sample.frame, map_id, candidates, player=owner_box,
                player_candidates=self.yolo.player_candidates, for_group=True,
                group_attack_box=(self.attack_range_px, self.attack_box_h),
                world_frame=True, world_confirmed=confirmed_hints,
                world_dying=dying if dying_supported else None,
            )
            if group_trace is not None:
                group_trace.recovery("group_preview", recovered)
                detail = getattr(self._nearby_mob, "group_preview_status", None)
                if isinstance(detail, (str, dict)):
                    group_trace.recoveries["group_preview"]["detail"] = detail
            if self._world_group_recovery_allowed(state, sample):
                if confirmed_hints:
                    confirmed_hints, previous_frame = VisionPanel._world_group_reference(
                        self, scope, sample, state, owner_box, confirmed_reference)
                    if not confirmed_hints:
                        recovered = ()
                if recovered:
                    if group_trace is not None:
                        group_trace.stage("world_group_preview", (*candidates, *recovered))
                    recovered = filter_tomb_scenery(sample.frame, recovered)
                    recovered = self._remove_group_avatar(sample.frame, owner_box, recovered)
                    recovered = VisionPanel._filter_monster_size(self, recovered)
                    single_hint = len(confirmed_hints) == 1
                    if single_hint:
                        unique = []
                        for mob in recovered:
                            if not any(_iou4(mob[1:5], known[1:5]) >= .35 for known in (*candidates, *unique)):
                                unique.append(mob)
                        recovered = unique
                    recovered_group = filter_tomb_group_duplicates(sample.frame, (*candidates, *recovered))
                    # A single hint can corroborate a current pair, but cannot supply a lone vote.
                    if not single_hint or sum(
                        _GroupCandidateTrace._center_in(mob[1:5], bounds) for mob in recovered_group
                        if len(mob) == 5 or mob[5] != "pred"
                    ) >= 2:
                        candidates = recovered_group
                    if group_trace is not None:
                        group_trace.stage("world_recovery_filtered", candidates)
                if confirmed_hints and len(candidates) < 2:
                    rechecked = VisionPanel._recheck_world_group(
                        self, sample, owner_box, candidates, confirmed_hints, previous_frame)
                    if rechecked:
                        rechecked = filter_tomb_scenery(sample.frame, rechecked)
                        rechecked = self._remove_group_avatar(sample.frame, owner_box, rechecked)
                        rechecked = VisionPanel._filter_monster_size(self, rechecked)
                    if (rechecked and self._world_group_recovery_allowed(state, sample)
                            and VisionPanel._world_group_reference(
                                self, scope, sample, state, owner_box, confirmed_reference)[0]):
                        # Each rechecked target visibly matches its prior confirmed sprite.
                        # A single match is useful even when a second target is absent.
                        candidates = filter_tomb_group_duplicates(sample.frame, (*candidates, *rechecked))
                        rematched_boxes.update(mob[1:5] for mob in rechecked)
                        if group_trace is not None:
                            group_trace.recovery("confirmed_rematch", rechecked)
            else:
                confirmed_hints = ()
        live = []
        patrol_mobs = []
        attack_bounds = None
        if owner_box is not None:
            attack_bounds = attack_box_bounds(owner_box, self.attack_range_px, self.attack_box_h)
            left, top, right, bottom = attack_bounds
            for mob in candidates or ():
                if len(mob) < 5 or (len(mob) > 5 and mob[5] == "pred"):
                    continue
                score, x, y, width, height = mob[:5]
                if owner_state == "confirmed" and width > 0 and height > 0:
                    patrol_mobs.append(tuple(mob[:5]))
                if (width > 0 and height > 0 and left <= x + width * .5 <= right
                        and top <= y + height * .5 <= bottom):
                    live.append((float(score), int(x), int(y), int(width), int(height)))
        packet = {
            "scope": scope, "map_id": map_id, "capture_epoch": sample.epoch,
            "capture_sequence": sample.sequence, "capture_ts": sample.captured_at,
            "captured_mono": sample.captured_mono,
            "player_status": player_status,
            "owner_state": owner_state, "owner_bbox": tuple(owner_box) if owner_box is not None else None,
            "owner_age_s": owner_age, "live_mobs": tuple(live), "live_count": len(live),
            # Wider, same-frame candidates for walking only. Never inflate live_count.
            "patrol_mobs": tuple(patrol_mobs),
            "dying_mobs": dying, "dying_supported": dying_supported,
            **({"certified_stationary_world": True} if certified else {}),
            "continuity_count": len(confirmed_hints),
            "continuity_ts": confirmed_reference[0]["capture_ts"] if confirmed_hints else None,
            "world_rematched_mobs": tuple(mob for mob in live if mob[1:5] in rematched_boxes),
        }
        if group_trace is not None:
            reference = (owner_box if player_status == "confirmed" else
                         getattr(state, "last_confirmed_bbox", None) or (held_owner[0] if held_owner else None))
            reference_bounds = (attack_box_bounds(reference, self.attack_range_px, self.attack_box_h)
                                if reference is not None else None)
            projection = (VisionPanel._group_projected_bbox(reference, getattr(state, "predicted_feet", None))
                          if getattr(state, "prediction_source", None) == "world" else None)
            projection_bounds = (attack_box_bounds(projection, self.attack_range_px, self.attack_box_h)
                                 if projection is not None else None)
            packet["group_diagnostic"] = group_trace.finish(
                owner_box, attack_bounds, reference, reference_bounds, projection, projection_bounds, live)
            packet["group_diagnostic"]["continuity_count"] = len(confirmed_hints)
        return packet

    # ---------- YOLO 结果的空间过滤 ----------
    def _filter_yolo_roi(self, mobs, x1, y1, x2, y2, W, H):
        """YOLO 主检测使用“大 ROI + 不放大”；这里负责把结果限制在玩家附近。

        低/中/高性能档位都使用同一套坐标过滤，避免改变追怪逻辑。

        保留规则：
          1) 框中心落在 ROI 内；或
          2) 框与 ROI 有明显面积交集（边缘目标也能保留）。
        同时屏蔽底部 UI 区域。
        """
        if not mobs:
            return []
        try:
            x1=max(0,int(x1)); y1=max(0,int(y1))
            x2=min(int(W),int(x2)); y2=min(int(H),int(y2))
            usable_h=max(1,int(H)-si(self.cfg.get("bottom_ui_px",135),135))
            y2=min(y2,usable_h)
            if x2<=x1 or y2<=y1:
                return []
            out=[]
            roi_area=float(max(1,(x2-x1)*(y2-y1)))
            for m in mobs:
                try:
                    sx,sy,sw,sh=int(m[1]),int(m[2]),int(m[3]),int(m[4])
                    if sw<=0 or sh<=0:
                        continue
                    ex=sx+sw; ey=sy+sh
                    ix=max(0,min(ex,x2)-max(sx,x1))
                    iy=max(0,min(ey,y2)-max(sy,y1))
                    inter=ix*iy
                    cx=sx+sw*0.5; cy=sy+sh*0.5
                    center_inside=(x1<=cx<=x2 and y1<=cy<=y2)
                    # 目标很小的时候用交集比例即可；大框只要中心在 ROI 内就保留。
                    overlap_ratio=inter/max(1.0,sw*sh)
                    roi_ratio=inter/roi_area
                    if center_inside or overlap_ratio>=0.18 or roi_ratio>=0.01:
                        out.append(m)
                except Exception:
                    continue
            return out
        except Exception:
            return list(mobs)

    @staticmethod
    def _filter_regional_level(player, monsters, frame_height):
        px, py, pw, ph = player
        scale = frame_height / 768
        player_x, feet = px + pw / 2, py + ph
        kept = []
        for monster in monsters:
            score, x, y, width, height, *_ = monster
            distance = abs(x + width / 2 - player_x)
            # Nearby ledges can overlap a player's head without being on their floor.
            tolerance = min(46 * scale, max(28 * scale, ph * .46 + distance * .08))
            foot_delta = y + height - feet
            above = tolerance - 5 * scale if score < .40 else tolerance
            if -above <= foot_delta <= tolerance:
                kept.append(monster)
        return kept

    # ---------- 怪物过滤（尺寸 / 跟宠）----------
    def _remove_group_avatar(self, frame, player, mobs):
        if not any(_iou4(player, actor) >= .80 for actor in self.yolo.player_candidates):
            return mobs
        px, py, pw, ph = player
        kept = []
        for mob in mobs:
            score, x, y, width, height, *_ = mob
            looks_like_avatar = (score <= .60 and abs(x + width / 2 - px - pw / 2) <= 4
                                 and abs(y + height - py - ph) <= 6 and _iou4(mob[1:5], player) >= .77)
            if not looks_like_avatar or has_monster_health_bar(frame, mob[1:5]):
                kept.append(mob)
        return kept

    def _filter_monster_size(self, mobs):
        if not mobs:
            return mobs
        # ① 尺寸：太小的直接丢（金币/掉落物）
        try:
            min_h = si(self.cfg.get("monster_min_h", 40), 40)
            min_w = si(self.cfg.get("monster_min_w", 14), 14)
            if min_h > 0 or min_w > 0:
                return [m for m in mobs if int(m[4]) >= min_h and int(m[3]) >= min_w]
        except Exception:
            pass
        return mobs

    def _filter_monsters(self, st, mobs, *, classified_mobs=False):
        if not mobs:
            return mobs
        mobs = VisionPanel._filter_monster_size(self, mobs)
        # ② 大半压在玩家身上的"怪物"框丢掉（★ 默认关闭，见下方说明）
        #    模型有时会把玩家自己（或紧贴玩家的宠物）报成怪；玩家站的地方不可能同时站着怪。
        #
        #    ★ 但实测这条非常危险：玩家框一旦异常大（识别抖动、锁到别的东西），
        #      所有怪框都会"压在玩家身上"而被全部丢掉 —— 表现为「完全不识别怪物」。
        #      实测：正常玩家框 11→11 ✓ / 异常大玩家框 11→0 ✗
        #      所以默认关闭；真要开就设 yolo_player_overlap_filter=true。
        try:
            _do_overlap = bool(self.cfg.get("yolo_player_overlap_filter", False))
            pb = getattr(st, "bbox", None)
            if _do_overlap and pb:
                px1, py1, pw, ph = [int(v) for v in pb]
                # 自保：玩家框面积大得离谱 -> 明显是框坏了，不能拿它杀怪物
                try:
                    _fw = float(self.cfg.get("_frame_w", 0) or 0)
                    _fh = float(self.cfg.get("_frame_h", 0) or 0)
                except Exception:
                    _fw = _fh = 0.0
                oversized = _fw > 0 and _fh > 0 and pw * ph > 0.15 * _fw * _fh
                if not oversized:
                    px2, py2 = px1 + pw, py1 + ph
                    keep = []
                    for m in mobs:
                        mx1, my1, mw, mh = map(int, m[1:5])
                        ix = max(0, min(mx1 + mw, px2) - max(mx1, px1))
                        iy = max(0, min(my1 + mh, py2) - max(my1, py1))
                        if ix * iy < 0.5 * max(1, mw * mh):
                            keep.append(m)
                    mobs = keep
        except Exception:
            pass
        # ③ 跟宠：贴着玩家、和玩家完全同步移动的 -> 不是怪
        if getattr(self, "petf", None) is not None:
            try:
                if classified_mobs:
                    if self.petf.hist:
                        self.petf.reset()
                else:
                    mobs = self.petf.update(st, mobs)
            except Exception:
                pass
        return mobs


    def _verify_pending(self):
        tracker = self.tracker
        if tracker is None or self.yolo is None or not self.yolo.available:
            return
        try:
            pend = tracker.pending_verify(limit=1)
            raw = self._last_yolo_mobs or []

            for idx, box, *rest in pend:
                x,y,w,h=[int(v) for v in box]
                hit=False
                for m in raw:
                    mb=(int(m[1]),int(m[2]),int(m[3]),int(m[4]))
                    # 优先 IoU；目标被轻微移动/缩放时再用中心距离兜底。
                    if _iou4(mb,(x,y,w,h))>=0.18:
                        hit=True; break
                    mcx=m[1]+m[3]*0.5; mcy=m[2]+m[4]*0.5
                    tcx=x+w*0.5; tcy=y+h*0.5
                    if abs(mcx-tcx)<=max(18.0,w*0.55) and abs(mcy-tcy)<=max(18.0,h*0.75):
                        hit=True; break
                tracker.verify(idx, hit)
        except Exception:
            pass


    # ---------- 主线程绘制循环（轻量，绝不做截屏/识别） ----------
    def _render_tick(self):
        self.tick_id=None
        if not self.running:return
        try:
            if self.visible:
                if not getattr(self,"vision_on",True):
                    # 已关闭：只保证盖层在中间，不做任何绘制
                    try:
                        if not self._off_lbl.winfo_ismapped():
                            self.canvas.delete("all")
                            self._off_lbl.place(relx=0.5,rely=0.5,anchor="center")
                    except Exception:
                        pass
                    self.tick_id=self.parent.after(300,self._render_tick)
                    return
                # ★ 2026-10-17（文档 10.9 ①）：画布尺寸只有主线程问得到 —— 每 tick 记一份，
                #   worker 的 _prepare_preview 按它算缩放比（winfo_* 很便宜，也不做 update_idletasks）
                try:
                    self._canvas_wh=(max(250,int(self.canvas.winfo_width())),
                                     max(250,int(self.canvas.winfo_height())))
                except Exception:
                    pass
                pkg=None
                with self._res_lock:
                    if (isinstance(self._latest_pkg,dict)
                            and self._latest_pkg.get("seq")!=self._drawn_seq):
                        pkg=self._latest_pkg; self._drawn_seq=pkg.get("seq")
                if pkg is not None:
                    # 主线程只剩"把 worker 做好的 PIL 摆上画布"这一件必须留在主线程的事
                    self._paint_preview(pkg)
                elif getattr(self,"_cap_failed",False):
                    self.state_lbl.config(text="游戏窗口不可用",fg="#FF1744")
            # ★ 2026-10-17（用户实测：预览到不了 20 帧）：绘制节拍按档位，且**按绝对时间排程**。
            #   以前是"画完再 after(50ms)" —— 实际周期 = 绘制耗时 + 50ms ≈ 65~70ms，
            #   实测只有 14~15 帧，怎么调档位都上不去。
            #   现在维护一个"下一帧到点时刻"，after(剩余毫秒)；落后超过一整帧就重排（不追帧、
            #   避免积压），这样画得再慢也能稳定在设定帧率。
            try:
                _pvf=float(self._yolo_profile().get("preview_fps",
                                                     self.cfg.get("preview_fps",20)) or 20)
            except Exception:
                _pvf=float(self.cfg.get("preview_fps",20) or 20)
            _period = 1.0 / max(8.0, _pvf)
            _now = time.time()
            _due = getattr(self, "_next_due", 0.0) or 0.0
            if _due <= 0.0 or _now > _due + _period:
                self._next_due = _now + _period      # 首次 / 落后太多：直接重排
            else:
                self._next_due = _due + _period      # 正常：按节拍推进
            _delay = int(round((self._next_due - time.time()) * 1000.0))
            if _delay < 1:
                _delay = 1
            # ★ 实时帧数显示：每满 1 秒刷新一次**窗口标题**（不占版面、绝不影响绘制本身）
            try:
                self._fps_n = int(getattr(self, "_fps_n", 0)) + 1
                _t0 = float(getattr(self, "_fps_t", 0.0) or 0.0)
                if _t0 <= 0.0:
                    self._fps_t = _now
                elif (_now - _t0) >= 1.0:
                    _fps = self._fps_n / max(0.001, (_now - _t0))
                    self._fps_n = 0
                    self._fps_t = _now
                    self._fps_last = _fps
                    if not getattr(self, "_title_base", None):
                        try:
                            self._title_base = str(self.window.title())
                        except Exception:
                            self._title_base = "视觉识别预览"
                    try:
                        self.window.title("%s   ·   预览 %.1f fps（目标 %.0f）"
                                          % (self._title_base, _fps, _pvf))
                    except Exception:
                        pass
            except Exception:
                pass
            self.tick_id=self.parent.after(_delay,self._render_tick)
        except Exception as e:
            self._log(f"视觉绘制异常：{e}");self.tick_id=self.parent.after(200,self._render_tick)

    def show(self):
        self.visible=True
        try:self.window.deiconify();self.window.lift()
        except Exception:pass

    def hide(self):
        self.visible=False
        try:self.window.withdraw()
        except Exception:pass
        self._log("👁️ 识别预览已隐藏；后台识别继续运行")

    def toggle_visible(self):
        if self.visible:self.hide()
        else:self.show()
        return self.visible

    def latest(self):
        """供主脚本读取最近一帧识别结果。
        返回 {'player': PlayerState, 'monsters': [(score,x,y,w,h),...], 'frame_ts': float,
              'roi': (x1,y1,x2,y2) 预览/识别区, 'timing': 当前帧的时间戳（ns 字段用 perf_counter_ns）}"""
        with self._res_lock:
            result_current = self._result_is_current()
            current = (result_current
                       and getattr(self, "_group_attack", False) == getattr(self, "_result_group_attack", False))
            role_result = "" if current else ("group_mode_changed" if result_current else "vision_result_invalid")
            timing = getattr(self, "_result_timing", None) if current else None
            map_context = getattr(self, "_result_map", None) if current else None
            observation = getattr(self, "_result_group_observation", None) if current else None
            directional = getattr(self, "_result_directional_observation", None) if current else None
            patrol_stop = getattr(self, "_result_patrol_stop_observation", None) if current else None
            if (patrol_stop is not None
                    and not 0 <= time.monotonic() - patrol_stop["captured_mono"] <= _PATROL_STOP_FRAME_MAX_AGE):
                patrol_stop = None
            observations = getattr(self, "_group_observations", ()) if current else ()
            player = self.last_state if current else None
            estimate_diagnostic = getattr(player, "estimate_diagnostic", None)
            provisional_role_frame = (
                estimate_diagnostic is not None and VisionPanel._is_provisional_role_frame(estimate_diagnostic)
            )
            if provisional_role_frame:
                observation = directional = None
                observations = ()
                if (player.minimap_world_sample is not None or player.world_prediction_age_s is not None
                        or player.lost_stationary_owner is not None):
                    player = replace(player, minimap_world_sample=None, world_prediction_age_s=None,
                                     lost_stationary_owner=None)
            certified = getattr(player, "certified_stationary_world", False)
            if certified:
                sample = getattr(self, "_last_capture_sample", None)
                if VisionPanel._certified_world_owner(player, sample, .25) is None:
                    player = None
                    role_result = "certified_stationary_world_expired"
                if (player is None or not VisionPanel._certified_group_lease_active(self, sample)):
                    observation = None
                if (player is None
                        or VisionPanel._certified_world_owner(player, sample, .20) is None
                        or not VisionPanel._directional_stationary_lease_active(self, sample.captured_mono)):
                    directional = None
            if (not certified and getattr(player, "directional_stationary_estimate", False)
                    and not VisionPanel._directional_stationary_lease_active(
                        self, (timing or {}).get("captured_mono", 0.))):
                player = None
                role_result = "directional_stationary_lease_revoked"
            lease = getattr(self, "_stationary_symmetric_combat_lease", None)
            active_since = lease[0] if lease is not None and time.monotonic() < lease[1] else float("inf")
            if (not certified and getattr(player, "world_prediction_age_s", None) is not None
                    and (timing or {}).get("captured_mono", 0.) < active_since):
                if getattr(player, "extended_world_estimate", False):
                    role_result = "stationary_lease_revoked"
                    player = None
                else:
                    player = replace(player, world_prediction_age_s=None)
                    role_result = "world_proof_revoked"
            stationary_owner_states = ("world", "lost_stationary")
            if (getattr(player, "lost_stationary_owner", None) is not None
                    and (timing or {}).get("captured_mono", 0.) < active_since):
                player = replace(player, lost_stationary_owner=None)
                role_result = "stationary_lease_revoked"
            if (observation is not None and observation.get("owner_state") in stationary_owner_states
                    and observation["captured_mono"] < active_since):
                observation = None
            observations = tuple(row for row in observations if (row.get("owner_state") not in stationary_owner_states
                                 or row["captured_mono"] >= active_since)
                                 and (not row.get("certified_stationary_world") or row is observation))
            return {"player": player,
                    "role_estimate_diagnostic": estimate_diagnostic, "role_estimate_result": role_result,
                    "provisional_role_frame": provisional_role_frame,
                    "monsters": list(self.last_monsters) if current and not provisional_role_frame and not certified else [],
                    "frame_height": getattr(self, "_result_frame_height", 768),
                    "close_contact": (getattr(self, "_result_close_contact", None)
                                      if current and not provisional_role_frame else None),
                    "regular_monsters_current": (current and not provisional_role_frame and not certified
                                                 and getattr(self, "_result_regular_monsters_current", False)),
                    "frame_ts": self.last_frame_ts, "capture_ts": self._last_capture_ts,
                    "map_id": map_context[0] if map_context else None,
                    "minimap_world_sample": getattr(player, "minimap_world_sample", None),
                    "timing": dict(timing) if timing is not None else None,
                    "group_review_pending": current and not provisional_role_frame and not certified
                    and getattr(self, "_result_group_review_pending", False),
                    "group_hold_mobs": getattr(self, "_result_group_hold_mobs", ())
                    if current and not provisional_role_frame and not certified else (),
                    "group_observation_required": getattr(self, "_result_group_observation_required", False),
                    "group_observation": dict(observation) if observation is not None else None,
                    "group_observations": tuple(map(dict, observations)),
                    "directional_observation": dict(directional) if directional is not None else None,
                    "patrol_stop_observation": dict(patrol_stop) if patrol_stop is not None else None,
                    "roi": getattr(self, "_last_roi", None)}

    def latest_minimap_frame(self, source):
        with self._res_lock:
            if (self._result_source is not source or self._last_capture_sample is None
                    or self._last_minimap_box is None or not self._result_is_current()):
                return None
            return self._last_capture_sample.frame, self._last_minimap_box

    def _result_is_current(self):
        source = getattr(self, "frame_source", None)
        context = getattr(self, "_nearby_map", None)
        if (not self.vision_on or getattr(self, "_cap_failed", False)
                or getattr(self, "_role_reset_pending", False)
                or getattr(self, "_result_source", source) is not source
                or getattr(self, "_result_map", context) is not context):
            return False
        sample_issue = getattr(source, "sample_issue", None)
        return (not sample_issue(self._last_capture_sample) and not source.capture_issue()
                if callable(sample_issue) else True)

    def latest_nameplate_status(self):
        with self._res_lock:
            return getattr(self.last_state, "nameplate_status", "") if self._result_is_current() else ""

    def latest_nameplate_crop(self):
        with self._res_lock:
            state, sample = self.last_state, self._last_capture_sample
            if state is None or state.nameplate_template is None or not self._result_is_current():
                return None
            if state.nameplate_tag_box is None or sample is None:
                return "锁定样本", state.nameplate_template
            x, y, width, height = state.nameplate_tag_box
            return "当前名牌", sample.frame[y:y + height, x:x + width].copy()

    def update_minimap_hint(self, position, confidence=0.0, image=None):
        self.minimap_img = image

    def reload_role_templates(self, *, refresh_appearance=False):
        with self._res_lock:
            self._role_refresh_pending = refresh_appearance
            self._role_reset_pending = True
            self._stationary_directional_combat_lease = None
            self._result_source = None

    def select_monsters(self):MonsterDialog(self.parent,self.monster,self.reload)
    def reload(self):
        # 后台运行中：只置请求标记，由 worker 在两次检测之间应用，避免与 detect 并发、也绝不阻塞 UI；
        # 后台未运行（无识别线程）时：安全地同步加载，保持“没开预览也立即生效”。
        if self._worker is not None and self._worker.is_alive():
            with self._res_lock:self._reload_pending=True
        else:
            self._apply_reload()
        self._log("🔄 视觉模板与怪物形态先验已重新加载")

    def set_overlap_map(self, map_id):
        context = (str(map_id),) if map_id is not None else (None,)
        with self._res_lock:
            if context != self._nearby_map:
                self._stationary_directional_combat_lease = None
                self._nearby_map = context

    def set_preview_overlap_map(self, context):
        self._preview_overlap_map = context

    def _preview_overlap_map_id(self, source, context=None):
        context = self._nearby_map if context is None else context
        if context[0] is not None:
            return context[0]
        tentative = getattr(self, "_preview_overlap_map", None)
        if tentative is not None:
            map_id, map_source, epoch, captured_at = tentative
            current_epoch = getattr(getattr(source, "inner", source), "stream_epoch", None)
            if source is map_source and epoch == current_epoch and time.monotonic() - captured_at <= 6.0:
                return map_id
        return None

    def _apply_reload(self):
        # 仅在后台 worker 线程调用（与 detect 同线程，无并发）
        self.cfg=load_json(vision_cfg_path(self.config_dir),DEFAULT_CONFIG)
        self.monster.cfg=self.cfg
        self.monster.reload()
        self._nearby_mob.reset()
        self._last_mobs = None
        self._last_yolo_mobs = None
        self._last_yolo_preview_mobs = None
        if self.yolo is not None:
            try:
                self.yolo.reload(self._yolo_cfg())
                self._yolo_fallback_logged=False
            except Exception as e:
                self._log(f"YOLO 重载失败：{e}")
        if self.tracker is not None:
            try:
                from .monster_tracker import MonsterTracker as _MT
            except Exception:
                _MT=None
            if _MT is not None:
                self.tracker=_MT(dict(self.cfg),log=self._log)
            try:
                self.petf=PetFilter(dict(self.cfg),log=self._log)
            except Exception:
                pass

    def _draw_minimap_inset(self,img):
        if self.minimap_img is None:return
        mm=self.minimap_img.copy();maxw,maxh=190,135;s=min(maxw/mm.shape[1],maxh/mm.shape[0],1.0);nw,nh=max(1,int(mm.shape[1]*s)),max(1,int(mm.shape[0]*s));mm=cv2.resize(mm,(nw,nh),interpolation=cv2.INTER_NEAREST);x=img.shape[1]-nw-14;y=14
        roi=img[y:y+nh,x:x+nw]
        if roi.shape[:2]==mm.shape[:2]:img[y:y+nh,x:x+nw]=cv2.addWeighted(roi,.30,mm,.70,0);cv2.rectangle(img,(x,y),(x+nw,y+nh),(0,229,255),1);cv2.putText(img,"MINIMAP / motion hint",(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,229,255),1,cv2.LINE_AA)

    # ---------- 预览：worker 做图（重活） / 主线程摆图（Tk 对象只能主线程建） ----------
    def _preview_needed(self):
        """该不该准备下一张预览图。

        ★ 2026-10-17（交接文档 10.9 ①）：只在"上一张已经被主线程画掉"时才准备 ——
          预览 20 帧而识别 30 帧时不会白做 1/3 的图；同一张图也不会被反复重画
          （否则预览帧数统计会虚高）。
        """
        try:
            pkg=self._latest_pkg
            if pkg is None:
                return True
            return int(pkg.get("seq",-1))==int(self._drawn_seq)
        except Exception:
            return True

    def _combat_preview_active(self, stamp):
        attack = getattr(self, "_monster_attack", None)
        bot = getattr(self, "_preview_bot", None)
        return bool((attack and -.10 <= stamp - attack[0] <= .80) or
                    (getattr(bot, "run", False) and getattr(bot, "_smart_active", False)))

    def _preview_role(self, shape, state, stamp, sample=None, *, combat=False):
        """Hold only drawing geometry and the last confirmed facing, never a PlayerState."""
        scope = (id(getattr(self, "frame_source", None)), id(getattr(self, "_nearby_map", None)),
                 getattr(sample, "epoch", None), shape[:2], getattr(state, "role_identity", None))
        box = getattr(state, "bbox", None)
        if getattr(state, "black_screen", False):
            self._preview_confirmed = None
            return state
        if box and getattr(state, "locked", False) and not getattr(state, "predicted", False):
            facing = tuple(getattr(state, key, None) for key in ("face", "face_score", "face_margin"))
            self._preview_confirmed = scope, stamp, tuple(box), facing
            return state
        last = getattr(self, "_preview_confirmed", None)
        if last is None:
            return state
        previous, confirmed_at, (x, y, w, h), facing = last
        hold = COMBAT_PREVIEW_HOLD if combat else _PREVIEW_HOLD_SECONDS
        if (previous[:-1] != scope[:-1] or scope[-1] and previous[-1] and scope[-1] != previous[-1]
                or not 0 <= stamp - confirmed_at <= hold):
            self._preview_confirmed = None
            return state
        feet = getattr(state, "predicted_feet", None)
        if feet and 0 <= feet[0] < shape[1] and 0 <= feet[1] < shape[0]:
            dx, dy = feet[0] - x - w / 2, feet[1] - y - h
            if abs(dx) <= 2 * w and abs(dy) <= h:
                x, y = round(x + dx * .7), round(y + dy * .7)
        # Preserve the display scope across a short loss without making a new observation.
        return SimpleNamespace(bbox=(x, y, w, h), role_identity=previous[-1],
                               face=facing[0], face_score=facing[1],
                               face_margin=facing[2], minimap_dot=getattr(state, "minimap_dot", None),
                               search_bbox=getattr(state, "search_bbox", None))

    def _role_overlay_boxes(self, shape, state):
        height, width = shape[:2]
        ranges, matches = [], []
        search_box = getattr(state, "search_bbox", None)
        if search_box:
            ranges.append((*search_box, "#52d9ff", "SEARCH ROI"))
        feet = getattr(state, "predicted_feet", None)
        if feet is not None and not (0 <= feet[0] < width and 0 <= feet[1] < height):
            feet = None
        player_box = getattr(state, "bbox", None) or getattr(state, "last_confirmed_bbox", None)
        if player_box:
            x, y, w, h = (int(value) for value in player_box)
            predicted = (getattr(state, "predicted", False) or not getattr(state, "bbox", None)
                         or not getattr(state, "locked", True))
            if predicted:
                if feet is None:
                    matches.append((x, y, w, h, "#929ca9", ""))
                else:
                    matches.append((round(feet[0] - w / 2), round(feet[1] - h), w, h, "#52d9ff", "ESTIMATED"))
            else:
                left, top, right, bottom = attack_box_bounds((x, y, w, h), self.attack_range_px, self.attack_box_h)
                left, top = max(0, left), max(0, top)
                right, bottom = min(width - 1, right), min(height - 1, bottom)
                ranges.append((left, top, right - left, bottom - top, "#e62828", ""))
                tag = getattr(state, "nameplate_tag_box", None)
                matches.append((x, y, w, h, "#e6dc28", "NAME MATCH" if tag else "FEATURE MATCH"))
                if tag:
                    matches.append((*tag, "#e6dc28", "NAMEPLATE"))
                feature = getattr(state, "feature_bbox", None)
                if feature:
                    color, label = ("#72f04c", "FEATURE LOCATED") if tag is None else ("#e577ef", "FEATURE")
                    matches.append((*feature, color, label))
        if feet is not None:
            x, y = map(round, feet)
            matches.append((x - 6, y - 6, 12, 12, "#e577ef", PREDICTED_FEET))
        dot = getattr(state, "minimap_dot", None)
        if dot is not None and 0 <= dot[0] < width and 0 <= dot[1] < height:
            x, y = map(round, dot)
            matches.append((x - 5, y - 5, 10, 10, "#72f04c", MINIMAP_DOT))
        return ranges, matches

    def _preview_monster_rows(self, frame, map_id, state, attack_mobs, held, group_attack, full_mobs):
        local = (*(attack_mobs or ()), *held)
        if full_mobs is None:
            return local
        if not group_attack:
            return full_mobs
        if map_id == TOMB_I:
            full_mobs = filter_tomb_scenery(frame, full_mobs)
            if state is not None and state.bbox and state.locked and not state.predicted:
                full_mobs = self._remove_group_avatar(frame, state.bbox, full_mobs)
                full_mobs = filter_tomb_group_duplicates(frame, full_mobs)
        # Full-frame detections go straight to the preview. Retain local recoveries
        # when their boxes are not already represented in the full-frame list.
        return (*full_mobs, *(mob for mob in local
                              if not any(_iou4(mob[1:5], full[1:5]) >= .50 for full in full_mobs)))

    @staticmethod
    def _monster_overlay_boxes(mobs, *, scored=False):
        rectangles = []
        for monster in mobs or ():
            try:
                color = "#3cdc3c"
                if isinstance(monster, (tuple, list)):
                    bbox = monster[1:5]
                    if len(monster) > 5 and monster[5] == "pred":
                        color = "#ffb400"
                else:
                    bbox = getattr(monster, "bbox", None)
                    if bbox is None or len(bbox) < 4:
                        bbox = getattr(monster, "box", None)
                if bbox is None or len(bbox) < 4:
                    continue
                x, y, w, h = (int(value) for value in bbox[:4])
                if w > 0 and h > 0:
                    label = ""
                    if scored:
                        if color == "#ffb400":
                            label = "PRED"
                        else:
                            color = "#56ff83"
                            score = monster[0] if isinstance(monster, (tuple, list)) else getattr(monster, "score", None)
                            label = f"MON {float(score):.2f}" if score is not None and 0 <= float(score) <= 1 else "MON"
                    rectangles.append((x, y, w, h, color, label))
            except (TypeError, ValueError, OverflowError):
                continue
        return rectangles

    def _debug_guides(self, state, mobs, packet=None, *, full_mobs=()):
        """A display-only snapshot. Never feed a preview candidate back to combat."""
        if (not getattr(self, "cfg", {}).get("preview_debug_guides", True)
                or not getattr(state, "locked", False) or getattr(state, "predicted", False)
                or not getattr(state, "bbox", None)):
            return None
        x, y, w, h = player = tuple(map(int, state.bbox))
        if w <= 0 or h <= 0:
            return None
        px, py = x + w / 2, y + h / 2
        bot = getattr(self, "_preview_bot", None)
        margin = getattr(bot, "SAME_LAYER_MARGIN", 14)
        low, high = y - margin, y + h + margin
        band = low, high
        check_center = getattr(self, "_group_attack", False) or getattr(bot, "attack_box_y_custom", False)
        if check_center:
            _, top, _, bottom = attack_box_bounds(player, self.attack_range_px, self.attack_box_h)
            band = top, bottom

        # A chase stores minimap X. Reproject its delta with the scale from that chase.
        now = time.monotonic()
        hint = None
        chase = getattr(bot, "_smart_chase", None)
        point = getattr(bot, "_patrol_point", None)
        if chase is not None and point and 0 <= now - chase.seen_at <= .25:
            map_id, epoch, _, step = chase.scope
            if not packet or (map_id, epoch) == (packet.get("map_id"), packet.get("capture_epoch")):
                hint = px + (chase.target_x - point[0]) * step
        elif getattr(bot, "_smart_active", False) and 0 <= now - bot._smart_seen_t <= .25:
            hint = getattr(bot, "_smart_target_x", None)
        elif bot is None:
            attack = getattr(self, "_monster_attack", None)
            if attack and 0 <= now - attack[0] <= .25:
                hint = attack[1]

        packet = packet or {}
        # live_mobs may be clipped to RANGE. Use current measured boxes beyond it
        # for drawing only, including full-frame detections outside the local ROI.
        rows = packet.get("patrol_mobs", packet.get("live_mobs", mobs))
        shown = VisionPanel._monster_overlay_boxes(mobs, scored=True)
        measured = shown if rows is mobs else VisionPanel._monster_overlay_boxes(rows, scored=True)
        full = () if full_mobs is mobs else VisionPanel._monster_overlay_boxes(full_mobs, scored=True)
        outside = []
        dying = packet.get("dying_mobs", ())
        fake = tuple(getattr(bot, "_smart_fake", ())) if getattr(bot, "SMART_FAKE_ON", False) else ()
        candidates = []
        for row in (*measured, *(() if rows is mobs else shown), *full):
            mx, my, mw, mh, _, label = row
            cx, cy = mx + mw / 2, my + mh / 2
            if (label == "PRED" or my > high or my + mh < low
                    or check_center and not band[0] <= cy <= band[1]):
                continue
            if any(abs(cx - dx - dw / 2) <= max(mw, dw) / 2
                   and abs(cy - dy - dh / 2) <= max(mh, dh) / 2
                   for _, dx, dy, dw, dh, *_ in dying):
                continue
            if any(now - stamp < bot.SMART_FAKE_TTL
                   and max(abs(cx - fx), abs(cy - fy)) <= bot.SMART_FAKE_RADIUS
                   for fx, fy, stamp in fake):
                continue
            if row not in measured and abs(cx - px) <= self.attack_range_px:
                continue
            if (abs(cx - px) > self.attack_range_px and row not in shown
                    and not any(_iou4(row[:4], old[:4]) >= .50 for old in (*shown, *outside))):
                outside.append(row)
            # Only associate a recent hint with a nearby current detection.
            delta = abs(cx - hint) if hint is not None else math.inf
            match = delta if delta <= max(24, mw / 2) else math.inf
            candidates.append((match, abs(cx - px), abs(cy - py), (cx, cy)))
        return PreviewGuides(player, band, min(candidates)[-1] if candidates else None, tuple(outside),
                             getattr(state, "nameplate_tag_box", None))

    @staticmethod
    def _scored_preview_boxes(state, mobs, ranges, matches):
        """Immutable display metadata only. No changes to detection or combat evidence."""
        monsters = VisionPanel._monster_overlay_boxes(mobs, scored=True)
        boxes = []
        for x, y, w, h, color, label in ranges:
            if color == "#e62828" and not label:
                count = sum(1 for mx, my, mw, mh, _, title in monsters
                            if title != "PRED" and x <= mx + mw / 2 <= x + w
                            and y <= my + mh / 2 <= y + h)
                label = f"RANGE  {count}"
                if count:
                    color = "#ff565b"
                else:
                    color = "#ffbc49"
            boxes.append((x, y, w, h, color, label))
        boxes.extend(monsters)
        for x, y, w, h, color, label in matches:
            if label in ("NAME MATCH", "FEATURE MATCH"):
                side = getattr(state, "face", None)
                strong = (side in ("left", "right") and (getattr(state, "face_score", 0) or 0) >= .45
                          and (getattr(state, "face_margin", 0) or 0) >= .12)
                label = "PLAYER " + side.upper() if strong else "PLAYER"
                color = "#ffe54b"
            elif label in ("FEATURE", "FEATURE LOCATED"):
                # A head/hat match is independent of the nameplate and facing scores.
                color, label = "#e577ef", "FEATURE"
                score = getattr(state, "feature_score", None)
                if score is not None and math.isfinite(score) and 0 <= score <= 1:
                    label += f" {score:.2f}"
            boxes.append((x, y, w, h, color, label))
        return tuple(boxes)

    def _overlay_rectangles(self, shape, state, mobs):
        ranges, matches = VisionPanel._role_overlay_boxes(self, shape, state)
        return (*ranges, *VisionPanel._monster_overlay_boxes(mobs), *matches)

    @staticmethod
    def _paint_full_overlay(frame, rectangles):
        image = frame.copy()
        for x, y, w, h, color, label in rectangles:
            VisionPanel._paint_overlay_box(image, (x, y, x + w, y + h), color, label)
        return image

    @staticmethod
    def _paint_overlay_box(image, bounds, color, label):
        x, y, right, bottom = bounds
        if right <= 0 or bottom <= 0 or x >= image.shape[1] or y >= image.shape[0]:
            return
        bgr = tuple(bytes.fromhex(color[1:]))[::-1]
        if label in (PREDICTED_FEET, MINIMAP_DOT):
            center = ((x + right) // 2, (y + bottom) // 2)
            cv2.circle(image, center, max(1, (right - x) // 2), bgr, 2)
            if label == PREDICTED_FEET:
                cv2.drawMarker(image, center, bgr, markerSize=max(2, right - x), thickness=1)
        else:
            cv2.rectangle(image, (x, y), (right, bottom), bgr, 2)
        if label:
            tx, ty, anchor = overlay_label_anchor(label, x, y, right, bottom)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .36, 1)
            tx = max(0, min(tx, image.shape[1] - tw - 2))
            ty = ty + th if anchor == "nw" else ty - baseline
            ty = max(th, min(ty, image.shape[0] - baseline - 1))
            cv2.rectangle(image, (tx, ty - th), (tx + tw, ty + baseline), (34, 23, 17), -1)
            cv2.putText(image, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .36, bgr, 1, cv2.LINE_AA)

    def _annotate_full(self, frame, state, mobs):
        if frame is None:
            return None
        return self._paint_full_overlay(frame, self._overlay_rectangles(frame.shape, state, mobs))

    def latest_overlay(self, max_age=0.6):
        with self._res_lock:
            if not self._result_is_current() or time.time() - self._last_annot_ts > max_age:
                return ()
            return self._last_overlay

    @staticmethod
    def _hybrid_preview_scope(source, context, sample, group_attack):
        return id(source), id(context), sample.epoch, bool(group_attack)

    @staticmethod
    def _hybrid_role_overlay(packet):
        if packet.sample.sequence == packet.origin_sample.sequence:
            return packet.role_overlay
        fixed_labels = (MINIMAP_DOT, "SEARCH ROI")
        actor, origin = packet.actor_box, packet.origin_actor_box
        elapsed = packet.sample.captured_mono - packet.origin_sample.captured_mono
        if actor is None and packet.held_actor_box is not None and 0 <= elapsed <= _PREVIEW_HOLD_SECONDS:
            actor = packet.held_actor_box
            # A held display can be attached to a negative keyframe. Its tracker input stays None.
            if origin is None:
                origin = next((r[:4] for r in packet.role_overlay
                               if r[-1] in ("NAME MATCH", "FEATURE MATCH") or r[-1].startswith("PLAYER")), None)
        if actor is not None and origin is not None:
            dx = actor[0] - origin[0]
            dy = actor[1] - origin[1]
            return tuple((x, y, w, h, color, label) if label in fixed_labels
                         else (x + dx, y + dy, w, h, color, label)
                         for x, y, w, h, color, label in packet.role_overlay)
        fixed = tuple(rect for rect in packet.role_overlay if rect[-1] in fixed_labels)
        if packet.held_actor_box is None:
            return (*fixed, *(rect for rect in packet.role_overlay if rect[-1] in ("ESTIMATED", PREDICTED_FEET)))
        return (*fixed, (*packet.held_actor_box, "#52d9ff", "ESTIMATED"))

    def collect_role_poses(self, enabled):
        with self._res_lock:
            self._collecting_poses = enabled
            self._pose_frame = None

    def role_pose_frame(self):
        with self._res_lock:
            if self._result_is_current():
                return getattr(self, "_pose_frame", None)

    def latest_preview_frame(self, max_age=0.5):
        """Pair the image with its scores, independently of inter-frame CV tracks."""
        with self._res_lock:
            if (self._last_annot_frame is None or not self._result_is_current()
                    or not 0 <= time.time() - self._last_annot_ts <= max_age
                    or getattr(self, "_group_attack", False) != getattr(self, "_result_group_attack", False)):
                return None
            return PreviewFrame(self._last_annot_frame, self._preview_boxes,
                                getattr(self, "_preview_guides", None), getattr(self, "_paint_preview", None))

    def latest_detection_frame(self, max_age=0.5):
        with self._res_lock:
            if (self._last_annot_frame is None
                    or not self._result_is_current() or time.time() - self._last_annot_ts > max_age):
                return None
            frame, overlay = self._last_annot_frame, self._last_overlay
            preview = getattr(self, "_hybrid_monster_preview", None)
            sample = self._last_capture_sample
            group_attack = getattr(self, "_group_attack", False)
            if group_attack != getattr(self, "_result_group_attack", False):
                return None
            if preview is None or sample is None:
                return frame, overlay
            source = self._result_source
            scope = VisionPanel._hybrid_preview_scope(source, self._result_map, sample, group_attack)
            packet = preview.latest(scope)
            last_scope, last_sample, last_overlay = getattr(self, "_preview_snapshot", (None, None, ()))
            previous = last_sample if last_scope == scope else None
            if (packet is not None and packet.origin_sample.epoch == sample.epoch
                    and packet.origin_sample.sequence <= sample.sequence
                    and packet.sample.captured_mono >= sample.captured_mono - _PREVIEW_HANDOFF_SECONDS
                    and (previous is None or packet.sample.sequence >= previous.sequence)
                    and not source.sample_issue(packet.sample)):
                # The image, monster tracks and projected role belong to the same packet.
                sample, frame = packet.sample, packet.sample.frame
                overlay = (*VisionPanel._monster_overlay_boxes(packet.tracks), *VisionPanel._hybrid_role_overlay(packet))
            elif (previous is not None and previous.sequence > sample.sequence
                  and 0 <= time.monotonic() - previous.captured_mono <= _PREVIEW_HANDOFF_SECONDS
                  and not source.sample_issue(previous)):
                return previous.frame, last_overlay
            self._preview_snapshot = scope, sample, overlay
            return frame, overlay

    def latest_annotated(self, max_age=0.5):
        with self._res_lock:
            if not self._result_is_current() or time.time() - self._last_annot_ts > max_age:
                return None
            frame, overlay = self._last_annot_frame, self._last_overlay
        return self._paint_full_overlay(frame, overlay) if frame is not None else None

    def _prepare_preview(self,frame,state,mobs, *, preview=None):
        """把"预览窗口要显示的那张图"做好（在 worker 线程里跑，**绝不碰任何 Tk 对象**）。

        ★★★ 2026-10-17（交接文档 10.9 ①）：这一整段原来是 draw() 的正文，跑在 Tk 主线程 ——
          裁 ROI -> cv2.resize -> 逐个画框 -> cvtColor -> PIL，和状态机、_refresh_* 轮询、
          按键/点击入队同在主线程，所以**预览一卡，操作手感就跟着抖**（用户明确要求解决的点）。
        现在重活全在 worker；主线程只剩 ImageTk.PhotoImage + 摆画布项（Tk 不允许跨线程建对象）。
        worker 问不到画布尺寸，读主线程写进 self._canvas_wh 的值；画布 resize 后的一两帧
        用旧比例，下一帧自愈（肉眼看不出来）。

        返回 dict（预览包）：pil / wh / cw / chh / roi / nmob / score / mode / mode_fg / info。
        返回 None 表示这一帧没有可显示的画面（画布/ROI 尺寸异常）。
        """
        H,W=frame.shape[:2]; bottom=si(self.cfg.get("bottom_ui_px",135),135); usable=max(1,H-bottom)
        # 先把会变的状态**快照**下来：state 是 worker 每帧复用的活对象，
        # 主线程晚一点再去读就会读到下一帧的值（错位一帧），这里提前取出来。
        paint = None
        if preview is None:
            display = self._preview_role(frame.shape, state, time.monotonic())
            debug_guides = self._debug_guides(state, mobs)
        else:
            display, debug_guides, paint = preview
        display_box = getattr(display, "bbox", None) or getattr(display, "last_confirmed_bbox", None)
        _bbox=tuple(int(v) for v in display_box) if display_box else None
        _locked=bool(getattr(state,"locked",False)); _predicted=bool(getattr(state,"predicted",False))
        _nameplate = getattr(state, "nameplate_status", "")
        _black=bool(getattr(state,"black_screen",False)); _score=float(getattr(state,"score",0.0) or 0.0)
        _nmob=len(mobs or ())
        # ROI 中心：玩家脚底；找不到玩家时用画面中央可用区。锚点走死区相机，和识别用的是同一块。
        if _bbox:
            x, y, width, height = _bbox
            cx, cy = int(x + width * .5), int(y + height * .96)
        else:
            cx,cy=W//2,usable//2
        ax,ay=self._update_anchor(cx,cy)
        # ★★ 2026-10-19（用户要求："预览窗口直接像游戏窗口那样"）：
        #   preview_full=True（默认）时，预览显示**整个游戏画面**（等比缩放、带识别框），
        #   看起来就和本机打开的游戏窗口一样；设成 false 才回到"只显示攻击范围 ROI"。
        _full = bool(self.cfg.get("preview_full", True))
        if _full:
            # 整帧（含底部 UI 那 135px）—— 这才和"游戏窗口"的比例/内容完全一致
            x1, y1, x2, y2 = 0, 0, int(W), int(H)
        else:
            x1,y1,x2,y2=self._local_rect(ax,ay,W,H)
        # ★★ 2026-10-19（用户实测："采集卡预览窗口是畸形的、被拉长了"）：
        #   预览只裁攻击范围 ROI（600x320），再被画面边缘一夹就变成 573x260 ≈ 2.2:1，
        #   看起来像被压扁的长条。这里**只调预览取景**（不动识别用的 ROI）：
        #   把裁切框补成 16:9（游戏画面的比例），显示出来就和游戏窗口一样。
        try:
            if _full:
                raise StopIteration          # 整帧就是游戏比例，不用再补 16:9
            _want = 16.0 / 9.0
            # 后面还会"上下各裁 6%"（省性能），这里必须把它算进来 ——
            # 否则补完 16:9 又被裁成 2.0:1（这就是第一次改完还是"被拉长"的原因）。
            _after = 0.88
            _w0, _h0 = x2 - x1, y2 - y1
            if _w0 > 20 and _h0 > 20:
                if _w0 / float(_h0 * _after) > _want:      # 太宽 -> 增加高度
                    _need = int(round(_w0 / (_want * _after)))
                    if _need > _h0:
                        _extra = _need - _h0
                        y1 = max(0, y1 - _extra // 2)
                        y2 = min(usable, y1 + _need)
                        y1 = max(0, y2 - _need)
                else:                                      # 太窄 -> 增加宽度
                    _need = int(round(_h0 * _after * _want))
                    if _need > _w0:
                        _extra = _need - _w0
                        x1 = max(0, x1 - _extra // 2)
                        x2 = min(int(W), x1 + _need)
                        x1 = max(0, x2 - _need)
        except Exception:
            pass
        # 只显示攻击范围 ROI，不显示整个游戏画面（帧率更高、更流畅）
        # ★ 2026-10-17（文档 10.9 ③的低风险替代）：这里原来 .copy() 一次 2~3MB 的 ROI 副本，
        #   下游只读（cv2.resize 会重新开一块输出），直接切片当视图就够 —— 省一次整块拷贝。
        img=frame[y1:y2, x1:x2]
        if img.size==0:
            return None
        # ★★★ 2026-10-14（用户要求：预览 20 帧 + 更省性能）：
        #   ① 上下各裁 6%（左右不裁）；② **先缩放到目标尺寸**，再在**小图**上画框
        #      —— 框的坐标按 (原坐标 - ROI原点 - 裁掉高度) * 缩放比 换算。
        _h, _w = img.shape[:2]
        # ★ 2026-10-19：整帧预览时**不裁上下 6%**（否则 16:9 又被裁成 2.0:1，看着还是"被拉长"）
        _crop = 0 if _full else int(_h * 0.06)
        if _crop * 2 >= _h - 8:
            _crop = 0
        _img = img[_crop:_h - _crop, :] if _crop > 0 else img
        _ch = _img.shape[0]
        # 画布尺寸由主线程写进 _canvas_wh（这里绝不去问 Tk：跨线程读 Tk 会崩/卡）
        try:
            cw=max(250,int(self._canvas_wh[0])); chh=max(250,int(self._canvas_wh[1]))
        except Exception:
            cw,chh=420,260
        _s=min(cw/max(1,_w), chh/max(1,_ch))
        if _s>3.0: _s=3.0
        if _s<=0.0: _s=0.001
        _small = cv2.resize(_img, (max(1,int(_w*_s)), max(1,int(_ch*_s))),
                            interpolation=cv2.INTER_AREA if _s < 1.0 else cv2.INTER_NEAREST)
        if paint is not None:
            boxes, debug_guides = paint
        else:
            ranges, matches = self._role_overlay_boxes(frame.shape, display)
            boxes = self._scored_preview_boxes(display, mobs, ranges, matches)
        draw_preview(_small, boxes, (x1, y1 + _crop, _w, _ch), debug_guides)
        pil = Image.fromarray(cv2.cvtColor(_small, cv2.COLOR_BGR2RGB))
        # ===== 状态文字 / 信息栏文字：一起在这里算好，主线程只贴文字 =====
        mode="黑屏" if _black else _nameplate or ("预测" if _predicted else "锁定" if _locked else "搜索")
        if getattr(self, "_air_relax", False) and not _black:
            mode = mode + "·空中"
        mode_fg="#00E676" if _locked else ("#FF9100" if _predicted else "#00E5FF")
        player_info = mode if _nameplate and (_predicted or not _locked) else f"{mode} {_score:.2f}"
        # ★ 把「画面实际从哪来」写进信息栏 —— 双机时一眼能确认走的是推流还是本机抓窗口
        _srctag = ""
        try:
            if getattr(self, "frame_source", None) is not None:
                _srctag = " | 画面来源：%s" % getattr(self.frame_source, "name", "外部")
            else:
                _srctag = " | 画面来源：本机窗口"
        except Exception:
            pass
        _roi="?"
        try:
            _roi="%dx%d" % (x2-x1, y2-y1)
            _yolo_on = bool(self._use_yolo() and self.yolo is not None
                            and getattr(self.yolo,"available",False))
            if self._cw_yolo_selected():
                model = getattr(self.yolo, "cw_model_path", None)
                status = f"CW YOLO（{model.name}）" if _yolo_on and model else "CW YOLO 不可用"
                info=("引擎：%s | 玩家：%s | 怪物：%d | 预览ROI=%s%s"
                      % (status, player_info, _nmob, _roi, _srctag))
            elif _yolo_on:
                info=("引擎：YOLO | 玩家：%s | 怪物：%d | 预览ROI=%s%s"
                      % (player_info, _nmob, _roi, _srctag))
            else:
                info=("引擎：模板v11 | 玩家：%s | 怪物：%d 候选=%d | 预览ROI=%s%s"
                      % (player_info, _nmob, int(getattr(self.monster,"stats",{}).get("raw",0)),
                         _roi, _srctag))
        except Exception:
            info="引擎：? | 玩家：%s | 怪物：%d" % (player_info, _nmob)
        return {"pil":pil, "wh":(pil.width,pil.height), "cw":cw, "chh":chh,
                "roi":(x2-x1,y2-y1), "nmob":_nmob, "score":_score,
                "mode":mode, "mode_fg":mode_fg, "info":info}

    def _paint_preview(self,pkg):
        """主线程只做两件**必须**留在主线程的事：把 PIL 变成 Tk 图像、摆到画布上。

        Tk 对象不能跨线程创建，所以 ImageTk.PhotoImage / canvas.create_image 只能在这里；
        裁剪、缩放、画框、cvtColor、标签文字都已经在 worker 的 _prepare_preview 里做完了。
        """
        if not isinstance(pkg,dict):
            return
        pil=pkg.get("pil")
        if pil is None:
            return
        try:
            cw=max(250,int(self.canvas.winfo_width())); chh=max(250,int(self.canvas.winfo_height()))
        except Exception:
            cw=int(pkg.get("cw") or 420); chh=int(pkg.get("chh") or 260)
        _sz=(pil.width,pil.height)
        # 复用 Tk 图像对象（paste）+ 复用画布 item，避免每帧新建/删除
        if (getattr(self, "_prev_size", None) == _sz
                and getattr(self, "preview", None) is not None):
            try:
                self.preview.paste(pil)
            except Exception:
                self.preview = ImageTk.PhotoImage(pil); self._prev_size = _sz
        else:
            self.preview = ImageTk.PhotoImage(pil); self._prev_size = _sz
            try:
                self.canvas.delete("all")
            except Exception:
                pass
            try:
                self._prev_item = self.canvas.create_image(cw/2, chh/2, anchor="center",
                                                           image=self.preview)
            except Exception:
                pass
        try:
            self.state_lbl.config(text=str(pkg.get("mode") or ""),
                                  fg=str(pkg.get("mode_fg") or "#00E5FF"))
        except Exception:
            pass
        try:
            self.info.config(text=str(pkg.get("info") or ""))
        except Exception:
            pass

    def draw(self,frame,state,mobs):
        """兼容入口：老的排查脚本还在调 draw()。现在等价于"做好一张 + 立刻摆上去"。

        真正的分开调用在 _worker_run（做）与 _render_tick（摆）。
        """
        try:
            # 老的排查脚本可能刚改过画布尺寸 —— 先同步一次，保持 draw() 原来的语义
            # （正常链路里这一步由 _render_tick 每 tick 做）
            try:
                self._canvas_wh=(max(250,int(self.canvas.winfo_width())),
                                 max(250,int(self.canvas.winfo_height())))
            except Exception:
                pass
            pkg=self._prepare_preview(frame,state,mobs)
            if pkg is not None:
                self._paint_preview(pkg)
        except Exception as e:
            try:self._log(f"视觉绘制异常：{e}")
            except Exception:pass

    def destroy(self):
        self.running=False
        self._stop_worker()  # 通知后台识别线程退出
        self._nearby_mob.close()
        if self._worker is None:
            self._close_maple_role()
        if self.tick_id:
            try:self.parent.after_cancel(self.tick_id)
            except Exception:pass
            self.tick_id=None
        try:self.cap.close()
        except Exception:pass
        try:self.window.destroy()
        except Exception:pass
