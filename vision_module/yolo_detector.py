# -*- coding: utf-8 -*-
"""YOLO 检测后端（ONNX 优先，ultralytics/torch 仅作回退）。

一次推理得到怪物、小地图和匿名人物候选。正式运行由 Maple_xfeat 认定角色身份。

为什么默认走 ONNX：
    打包体积。ultralytics 依赖 torch（装完 483 MB），用 Nuitka 打包要把它几千个 Python
    模块逐个编译成 C，既慢（1.5 小时+）又大（dist 约 1 GB）。改用 onnxruntime 后
    运行时只有几十 MB，推理结果完全一致（同一份权重导出）。

关键设计：
1. 类别按“名字”映射（self→玩家, monster→怪物），**不硬编码索引**。
2. 延迟加载：模型加载放到识别线程首次 detect 时执行，不卡 UI。
3. 全程容错：onnxruntime/ultralytics/模型缺失 → available=False，主程序自动回退模板识别，绝不崩溃。
4. 高度层过滤（移植 BL）：只保留与玩家同一水平面的怪物，避免追打上下层怪导致卡住。
5. **ONNX 前后处理和 ultralytics 对齐**：letterbox(stride=32, pad=114, 右上取整)、
   RGB、/255、xywh→xyxy、conf 过滤、NMS(iou=0.7)、按 gain/pad 反映射回原图。
"""
import ast
import os
import threading
from pathlib import Path

try:
    from .monster_overlap import MonsterOverlapRecovery
except ImportError:
    from monster_overlap import MonsterOverlapRecovery

try:
    from .vision_panel import PlayerState
except Exception:  # 允许直接以脚本/独立模块方式导入
    try:
        from vision_panel import PlayerState
    except Exception:
        from dataclasses import dataclass

        @dataclass
        class PlayerState:  # 兜底：字段与 vision_panel.PlayerState 保持一致
            bbox: object = None
            score: float = 0.0
            locked: bool = False
            predicted: bool = False
            vx: float = 0.0
            vy: float = 0.0
            lost_frames: int = 0
            climb: bool = False
            falling: bool = False
            black_screen: bool = False
            search_mode: str = "初始化"
            teleport_check: bool = False

            def foot(self):
                if self.bbox is None:
                    return None
                x, y, w, h = self.bbox
                return int(x + w * 0.5), int(y + h * 0.96)


# 类别名 -> 语义（大小写不敏感，兼容常见命名）
_SELF_NAMES = {"self", "player", "me", "hero", "character", "char"}
_MONSTER_NAMES = {"monster", "mob", "enemy", "npc", "monsters"}

# BL 的高度层阈值默认值（中心Y差）
DEFAULT_HEIGHT_ATTACK_MAX = 80.0   # ≤ 视为同平面，可攻击（BL 原值 50，这里放宽以免漏打）
DEFAULT_HEIGHT_BLOCK_MAX = 160.0   # > 视为悬崖/高台，完全忽略

# 性能档位：优先保证识别尺度与训练分布接近，再控制调用频率和 ROI。
YOLO_PROFILES = {
    # ★★ 2026-10-01 统一为 **640 输入 + 30fps 目标**（用户要求）。
    #
    # 为什么统一 640：
    #   ONNX 模型的输入尺寸是**导出时固定**的（best.onnx=960 / best_800 / best_640），
    #   所谓"统一 640"= 一律用 best_640.onnx。本机实测（GTX 1650 Ti, DirectML）：
    #     960 = 53.7ms(18.6fps) | 800 = 38.5ms(26fps) | **640 = 25.8ms(38.8fps)**
    #   —— 只有 640 能在独显上稳稳跑满 30fps（还有余量），960 连 20fps 都到不了。
    #   CPU 对照：960=396ms、800=268ms、**640=145ms**（那才是需要降帧率的情况）。
    #
    # 为什么档位差别剩下"目标帧率 + ROI"：
    #   输入尺寸统一之后，唯一还能调的就是"每秒跑几次推理"和"送多大范围"。
    #   worker_fps = 目标帧率；machine_fps = 机器实测能到多少（低于目标就按它节流，
    #   不硬撑、不抖动），两者都由 worker 循环用同一个 1ms 精度的节拍器控制。
    #   interval 只作为"万不得已的兜底"（每次推理隔几帧取一次画面），默认都是 1。
    # ★ 2026-10-01 修正：**模型的训练输入是 960**（train_v2\runs\v2_11s_960，最佳 epoch 282
    #   mAP50=0.9608），而 ONNX 的输入尺寸是导出时固定的。所以"用哪个 imgsz"不是自由选择，
    #   而是"能不能和训练口径对上"：
    #     训练 960 -> letterbox 0.702（1368x801 的图）
    #     imgsz=960 推理 = 0.702  ✅ 与训练完全一致（精度优先；实测 53.7ms/帧 ≈ 18fps）
    #     imgsz=800 推理 = 0.585  ⚠️ 怪比训练小 17%（38.5ms ≈ 26fps）
    #     imgsz=640 推理 = 0.468  ⚠️ 怪比训练小 33%（25.8ms ≈ 38fps）
    #   → 想同时要"尺度一致 + 30fps"，唯一正解是**重新训练一个 640 的模型**（见
    #     D:\maple_ai 的 启动检测训练.bat，train_real.py 里 imgsz 已经是 640）。
    # ★★ 2026-10-02：**三个档位统一 imgsz=640**。
    #   原因是 640 版模型已经训出来了（best_640.onnx，10-01；train_real.py 里 imgsz=640），
    #   而上一版这里还写着 960/800 —— 每次加载都会去找 best.onnx / best_800.onnx
    #   （那两个旧模型已从项目里移除），结果打一行"没找到 imgsz=960 对应的模型，回退到…"
    #   的告警，既吵又让人以为配置坏了。现在档位差别只剩"目标帧率 + ROI + 扫描间隔"。
    # ★★★ 2026-10-17（用户要求）：档位**只保留两个**，其余全删。
    #   低配机不再单独适配 —— YOLO 在低配机上本来就慢到没法用，没必要为它做档位。
    #   interval 一律 1：**识别每一帧都真推理**，帧率只由 recog_fps 决定。
    #     default   : 预览 20 帧 / 识别 30 帧（默认，稳定）
    #     unlimited : 预览 30 帧 / 识别不限（recog_fps=0，能跑多快跑多快）
    "default":   {"imgsz": 640, "interval": 1, "roi": (1366, 768), "full_scan_sec": 6.0,
                  "worker_fps": 30.0, "machine_fps": 30.0,
                  "preview_fps": 20, "recog_fps": 30},
    "unlimited": {"imgsz": 640, "interval": 1, "roi": (1366, 768), "full_scan_sec": 6.0,
                  "worker_fps": 0.0, "machine_fps": 0.0,
                  "preview_fps": 30, "recog_fps": 0},
}


def _pick_key(src):
    """DirectML 选卡缓存的键。

    ★ 2026-10-03（第三方审查 P1-2，已核实成立）：
      原来直接用 str(src) 当键 —— 而 src 在**加密模型**时是几 MB 的 bytes，
      str() 会把它整个展开成一个巨大字符串（实测模型 36MB -> 每次查找都造一个
      几十 MB 的临时字符串），既慢又制造内存尖峰。bytes 用稳定哈希做键即可
      （同一次运行内足够唯一；路径仍是原样字符串）。
    """
    try:
        if isinstance(src, (bytes, bytearray, memoryview)):
            return "bytes:%d:%d" % (len(src), hash(bytes(src[:4096])) ^ (len(src) << 16))
        return str(src)
    except Exception:
        return str(type(src))


def _low_priority_thread(target, name=""):
    """开一个**低优先级**后台线程（BELOW_NORMAL）。

    ★ 成熟做法：后台预热/查询不能和界面、游戏抢 CPU —— Windows 上把线程优先级降到
      BELOW_NORMAL（甚至 IDLE）是最省事、最有效的办法，比"少做一点"更根本。
    """
    import threading

    def _run():
        try:
            import ctypes
            h = ctypes.windll.kernel32.GetCurrentThread()
            # THREAD_PRIORITY_BELOW_NORMAL = -1
            ctypes.windll.kernel32.SetThreadPriority(h, -1)
        except Exception:
            pass
        try:
            target()
        except Exception:
            pass

    t = threading.Thread(target=_run, daemon=True, name=name or "bg")
    t.start()
    return t


_GPU_QUERY_STARTED = False   # 后台显卡查询是否已发起
_DML_PICK = {}           # ★ DirectML 选卡结论缓存：{模型路径: (device_id, ms)}
_GPU_CACHE = []          # ★ 显卡列表缓存：查一次要起 PowerShell（实测 0.3~3 秒），
                         #   而它是在**连接窗口时同步调用**的 —— 不缓存就是界面卡死的来源之一。
_GPU_CACHE_DONE = False
_GPU_QUERY_LOCK = None   # ★ 2026-10-06：查显卡串行化（见 _gpu_query_lock）
_GPU_CACHE_T = 0.0       # ★ 上次查成功的时间：短时间内不再重复开 PowerShell


def no_window_kwargs():
    """★ 2026-10-06（用户反馈：打包成 EXE 后点"连接窗口"会闪两个蓝窗口）：

    原因：从源码跑时进程自带控制台，子进程（powershell / cmd / 驱动安装）直接复用；
      打包成 GUI 版（无控制台）后，这些**控制台程序会各自弹一个自己的窗口**闪一下。
      点连接时要查一次显卡（WMI），所以就看到 1~2 个蓝窗口一闪而过。
    做法：凡是"只为拿结果"的子进程，一律加 CREATE_NO_WINDOW；
      再配 STARTUPINFO(SW_HIDE) 兜底（个别环境只看后者）。
    """
    kw = {}
    try:
        import subprocess as _sp
        kw["creationflags"] = getattr(_sp, "CREATE_NO_WINDOW", 0)
    except Exception:
        pass
    try:
        import subprocess as _sp
        _si = _sp.STARTUPINFO()
        _si.dwFlags |= _sp.STARTF_USESHOWWINDOW
        _si.wShowWindow = 0          # SW_HIDE
        kw["startupinfo"] = _si
    except Exception:
        pass
    return kw


def _gpu_query_lock():
    """查显卡用的全局锁：后台预热线程和连接窗口那条路可能同时查，会开出两个 PowerShell。"""
    global _GPU_QUERY_LOCK
    try:
        import threading
        if _GPU_QUERY_LOCK is None:
            _GPU_QUERY_LOCK = threading.Lock()
    except Exception:
        pass
    return _GPU_QUERY_LOCK


def list_gpus(force=False):
    """列出机器上**真实存在**的显卡（WMI Win32_VideoController）。

    ★ 2026-10-01（用户反馈"日志说我这台机器没有 GPU，但显然有"）：
      判断"有没有显卡"**不能**只看 onnxruntime：
        · `ort.get_available_providers()` 里出现 DmlExecutionProvider，
          只说明"这套 onnxruntime 带 DML 后端"，**不代表**机器上有独立显卡
          （微软基础显示适配器也会被 DML 枚举到）；
        · 反过来，DGX/DirectML 探测在远程会话、驱动异常、外接显卡热插拔时都可能失败 ——
          只看它就会得出"这台机器没有 GPU"这种明显错误的结论。
      成熟做法（本项目采用）：**WMI 列真实适配器**（拿名字/显存/驱动版本）+
      **逐 device_id 实测**（见 _probe_dml_devices）—— 两者结合才能既说对名字、又选对卡。

    ★ 2026-10-01（连接卡死修复）：结果**缓存**（显卡型号在一次运行内不会变），
      并且超时从 8 秒压到 3 秒 —— 这个方法会在连接窗口的初始化里被调用，
      慢一行都会让界面看起来"点了没反应"。
    """
    global _GPU_CACHE, _GPU_CACHE_DONE, _GPU_CACHE_T
    if _GPU_CACHE_DONE and not force:
        return list(_GPU_CACHE)
    # ★ 2026-10-01（用户反馈"启动很卡"）：这个方法默认**不阻塞**。
    #   查一次要起 PowerShell（实测 0.37 秒，慢机器上更久），而它只是用来打一行日志。
    #   缓存冷的时候丢给低优先级后台线程去查，立刻返回当前（可能是空的）缓存；
    #   需要真值的场合（force=True，或者后台线程自己）才同步查。
    if not force:
        global _GPU_QUERY_STARTED
        if not _GPU_QUERY_STARTED:
            _GPU_QUERY_STARTED = True
            _low_priority_thread(lambda: list_gpus(force=True), "gpu-query")
        return list(_GPU_CACHE)
    out = []
    _lk = _gpu_query_lock()
    if _lk is not None:
        try:
            _lk.acquire(timeout=5.0)     # 等前面那一路查完，别并行开第二个 PowerShell
        except Exception:
            pass
    try:
        # ★ 刚查成功过（5 秒内）就直接复用 —— 连接窗口时"后台预热"和"连接本身"会同时来查，
        #   以前这里会**连开两个 PowerShell**，打包成 EXE 后就是用户看到的两个蓝窗口。
        import time as _tm
        if _GPU_CACHE_DONE and (not force or (_tm.monotonic() - _GPU_CACHE_T) < 5.0):
            return list(_GPU_CACHE)
        import subprocess
        # 用 PowerShell 读 WMI：不依赖 pywin32/wmi 包，任何 Windows 都有
        ps = ("Get-CimInstance Win32_VideoController | "
              "Select-Object Name,AdapterRAM,DriverVersion,Status | "
              "ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)|$($_.DriverVersion)|$($_.Status)\" }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, timeout=3,
                           **no_window_kwargs())      # ★ 不让 PowerShell 弹窗口
        for line in (r.stdout or b"").decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|")
            name = parts[0].strip()
            if not name:
                continue
            vram = 0
            try:
                vram = int(parts[1] or 0)
            except Exception:
                vram = 0
            out.append({"name": name, "vram_mb": int(vram / 1024 / 1024),
                        "driver": (parts[2].strip() if len(parts) > 2 else ""),
                        "status": (parts[3].strip() if len(parts) > 3 else "")})
    except Exception:
        pass
    finally:
        try:
            if _lk is not None:
                _lk.release()
        except Exception:
            pass
    # ★ 只有查成功才缓存；查失败不缓存，下次还会再试（免得一次超时就永远报"没显卡"）
    if out:
        _GPU_CACHE = list(out)
        _GPU_CACHE_DONE = True
        try:
            import time as _tm2
            _GPU_CACHE_T = _tm2.monotonic()
        except Exception:
            pass
    return out



def _configured_cw_onnx(config):
    """可选的 CW ONNX 路径，相对路径基于 vision_assets。"""
    raw = config.get("yolo_cw_model")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return Path(__file__).resolve().parent / "vision_assets" / Path(raw.strip()).expanduser()


class YoloDetector:
    def __init__(self, model_path, log=None, config=None, cfg_path=None):
        self.log = log or (lambda s: None)
        self.cfg = dict(config or {})
        self.cfg_path = cfg_path          # ★ 有了它，选卡结论可以写回配置，下次直接跳过实测
        self._legacy_model_path = str(model_path)
        self.cw_model_path = _configured_cw_onnx(self.cfg)
        self.model_path = str(self.cw_model_path or self._legacy_model_path)
        self.available = False
        self.loaded = False          # 是否已尝试加载（失败也算，避免反复重试）
        self.load_error = ""
        self.names = {}
        self.self_ids = []
        self.monster_ids = []
        self.minimap_id = None
        self.minimap_box = None
        self.has_self = False        # 模型是否含"玩家"类（单类 monster 模型为 False）
        self._grouped_mob_model = False
        self.separates_pets = False
        self._overlap = MonsterOverlapRecovery()
        self._preview_monsters = None
        self.dying_detections = ()
        self.player_candidates = ()
        self.character_detections = ()
        self.inference_count = 0
        self.backend = ""            # "onnx" / "torch" / ""
        self.infer_ms = 0.0          # 实测单帧推理耗时（ms），载入后测量
        self._model = None           # torch 路径用
        self._session = None         # onnxruntime 路径用
        self._in_name = None
        self._lock = threading.Lock()
        self._runtime_scaleup = bool(self.cfg.get("yolo_scaleup", False))
        # ★ 用户真正请求的档位（auto 自适应降档时不会被自己改掉，见 reload 的注释）
        self._requested_profile = str(
            self.cfg.get("yolo_performance_profile", "auto") or "auto").lower()
        self._check_availability()

    # ---------- 性能档位 ----------
    def performance_profile(self):
        req = str(self.cfg.get("yolo_performance_profile", "default") or "default").lower()
        if req in YOLO_PROFILES:
            return req
        # ★ 2026-10-17（用户要求）：老的 high / medium / low / auto 一律归到 default
        return "default"
        # auto：只要有**任何** GPU 加速（CUDA / TensorRT / DirectML）就上高档 960。
        #
        # 为什么 DirectML 也算：实测（GTX 1650 Ti + onnxruntime-directml 1.23）
        #     960 = 37.5ms/帧（纯推理）、真实 detect ≈ 48ms ≈ 20.8fps
        #     800 = 27.3ms/帧、640 = 19.1ms/帧
        #   而「高」档只要求 ~18Hz（55ms/帧预算），余量够；
        #   降成 800 等于白丢精度（小怪更容易漏），没有收益。
        #   CPU 对照：960 = 396ms、800 = 268ms、640 = 145ms -> 那才是必须降档的情况。
        #
        # ★ 弱显卡/核显上 960 可能超预算：_load_onnx 载入后会用**实测**再提醒一次，
        #   并给出 yolo_gpu_device / 档位的调整建议（不自动改，避免用户没察觉就被换档）。
        try:
            if self._has_any_gpu():
                return "high"
        except Exception:
            pass
        return "low"

    def profile_config(self):
        p = self.performance_profile()
        return dict(YOLO_PROFILES[p], name=p)

    # ---------- 可用性 ----------
    @staticmethod
    def _model_exists(p):
        """模型在不在 —— **明文 .onnx 和加密 .onnx.dat 都算存在**。

        ★ 打包发布时明文 .onnx 会被换成加密的 .dat（见 vision_module/model_crypt.py），
          所以所有"找模型文件"的地方都不能只判断 .onnx，否则加密版会被判成
          "模型不存在" -> available=False -> 直接退回模板识别（模型等于没生效）。
        """
        try:
            p = Path(p)
            return p.exists() or Path(str(p) + ".dat").exists()
        except Exception:
            return False

    def _onnx_sibling(self):
        """优先用同目录的 .onnx（和 best.pt 同一份权重导出，结果一致）。
        配置里显式写 .onnx 路径时直接用那个。

        ★ 加密版优先：如果旁边有同名的 `.onnx.dat`（打包发布用的加密模型），
          就用它 —— 明文模型全程不落盘。开发机上没有 .dat 就照旧用 .onnx。
        """
        if self.cw_model_path is not None:
            return self.cw_model_path
        ov = getattr(self, "_onnx_override", None)
        if ov is not None:
            base = Path(ov)
        else:
            p = Path(self.model_path)
            base = p if p.suffix.lower() == ".onnx" else p.with_suffix(".onnx")
        enc = Path(str(base) + ".dat")
        if enc.exists():
            return enc
        return base

    def _read_model_for_ort(self, path):
        """返回 (传给 InferenceSession 的东西, 说明)。

        加密的 .dat -> 解密成 **bytes** 直接喂给 onnxruntime（不落盘）；
        明文 .onnx   -> 仍然传路径（保持老行为、能用 mmap）。

        ★★ 2026-10-17（用户要求：必须有有效卡密才能用模型）：
          强制模式（MAPLE_MODEL_KEY_ENFORCE）下**禁止任何形式的明文回退** ——
          包括"没有 .dat 但有明文 .onnx"和"读取出异常兜底走路径"这两条。
          否则攻击者丢一份明文模型进来就绕过了整套服务器密钥机制。
          非强制模式行为完全不变。
        """
        enforced = False
        mc = None
        try:
            try:
                from . import model_crypt as mc
            except Exception:
                import model_crypt as mc
            enforced = bool(mc.enforce_server_key())
        except Exception:
            enforced = False
            mc = None

        try:
            p = Path(path)
            if p.exists() and str(p).lower().endswith(".dat"):
                data, was_enc = mc.load_model_bytes(str(p))
                if was_enc:
                    if data is None:
                        self._dbg("❌ 模型解密失败（密钥不匹配或文件被篡改）；"
                                 "如果是服务器下发密钥的模式，请先验证卡密")
                        return None, "解密失败"
                    return data, "内存解密加载"
            # 走到这里说明：不是 .dat，或者 .dat 不存在 -> 会走明文路径
            if enforced and mc is not None and not mc.model_loading_allowed():
                self._dbg("❌ " + mc.model_key_error_message(str(path)))
                return None, "密钥未下发"
            if enforced:
                # 强制模式下即使密钥在，也不接受明文模型（明文=绕过整套机制）
                self._dbg("❌ 强制模式下不接受明文模型：%s（请用加密的 .dat）" % path)
                return None, "强制模式禁用明文模型"
            return str(path), "路径加载"
        except Exception as e:
            if enforced:
                self._dbg("❌ 强制模式下模型读取失败，且禁止兜底明文：%s" % str(e)[:80])
                return None, "读取失败"
            self.log("⚠️ 模型读取异常（%s），按路径加载" % str(e)[:50])
            return str(path), "路径加载"

    def _gpu_device_opt(self):
        """显卡选择：yolo_gpu_device = auto / 0 / 1 / ... / -1(强制CPU)。

        为什么要这个开关：
          DirectML 的 device_id 就是显卡序号。笔记本上通常有核显+独显两块，
          不指定时 onnxruntime 用**默认**那一块 —— 万一默认落到核显/软件渲染，
          实测会掉到 2~4fps（比 CPU 还慢），这里给用户一个一秒能改好的出口。
        """
        raw = self.cfg.get("yolo_gpu_device", "auto")
        s = str(raw).strip().lower()
        if s in ("", "auto", "自动", "none"):
            return None, False
        if s in ("-1", "cpu", "off", "关", "关掉"):
            return None, True
        try:
            return int(s), False
        except Exception:
            return None, False

    def _build_providers(self):
        try:
            import onnxruntime as _ort
            avail = list(_ort.get_available_providers())
        except Exception:
            avail = []
        dev, force_cpu = self._gpu_device_opt()
        if force_cpu or bool(self.cfg.get("yolo_force_cpu", False)):
            return ["CPUExecutionProvider"], dev
        cuda_provider = "CUDAExecutionProvider" in avail or "TensorrtExecutionProvider" in avail
        if cuda_provider and not getattr(YoloDetector, "_ort_preloaded", False):
            YoloDetector._ort_preloaded = True
            preload = getattr(_ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload()
                except Exception as error:
                    self._dbg("CUDA/cuDNN 预加载失败：%r" % (error,))
        out = []
        for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                  "DmlExecutionProvider", "CPUExecutionProvider"):
            if p not in avail:
                continue
            if p == "DmlExecutionProvider" and dev is not None:
                out.append((p, {"device_id": int(dev)}))
            else:
                out.append(p)
        return (out or ["CPUExecutionProvider"]), dev

    def _measure_infer(self):
        """实测当前会话的单帧耗时（ms）：1 次热身 + 2 次计时，取平均。

        用模型自己的输入尺寸喂零张量 —— 推理是计算密集的，喂什么图耗时一样，
        但省掉一次真实截图/letterbox，启动更快。
        """
        sess = self._session
        if sess is None:
            return 0.0
        import time as _time
        import numpy as _np
        w = int(getattr(self, "_in_w", 0) or 0)
        h = int(getattr(self, "_in_h", 0) or 0)
        if w <= 0 or h <= 0:
            return 0.0
        x = _np.zeros((1, 3, h, w), _np.float32)
        name = getattr(self, "_in_name", None) or sess.get_inputs()[0].name
        sess.run(None, {name: x})
        ts = []
        for _ in range(2):
            t = _time.perf_counter()
            sess.run(None, {name: x})
            ts.append((_time.perf_counter() - t) * 1000.0)
        return sum(ts) / len(ts)

    def _has_onnxruntime(self):
        try:
            import onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    def _nvidia_info(self):
        """返回 NVIDIA 独显信息（若 nvidia-smi 可用），用于区分“有独显”和“Python 真能用 CUDA”。"""
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            rows=[]
            for line in (r.stdout or "").splitlines():
                parts=[x.strip() for x in line.split(',')]
                if parts and parts[0]:
                    rows.append({"name":parts[0], "vram_mb":int(float(parts[1])) if len(parts)>1 and parts[1].strip().replace('.','',1).isdigit() else 0,
                                 "driver":parts[2] if len(parts)>2 else ""})
            return rows
        except Exception:
            return []

    def _torch_cuda_info(self):
        """返回 torch CUDA 状态与设备名；不会因为 torch 未安装而报错。"""
        try:
            import torch
            ok=bool(torch.cuda.is_available())
            if not ok:
                return {"available":False, "name":"", "count":0, "version":getattr(torch.version,"cuda",None)}
            n=int(torch.cuda.device_count())
            name=str(torch.cuda.get_device_name(0)) if n else ""
            return {"available":True, "name":name, "count":n, "version":getattr(torch.version,"cuda",None)}
        except Exception as e:
            return {"available":False, "name":"", "count":0, "version":None, "error":str(e)[:120]}

    def _has_cuda(self):
        """torch + CUDA 是否可用。"""
        return bool(self._torch_cuda_info().get("available"))

    def _has_any_gpu(self):
        """任意 GPU 加速是否可用（含 DirectML，不需要 CUDA）。

        用途：只要有任何 GPU 加速，就没必要降级成 best_640.onnx（那是纯 CPU 机器才需要的）。
        """
        if self._has_cuda():
            return True
        try:
            import onnxruntime as ort
            provs = list(ort.get_available_providers() or [])
            for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                      "DmlExecutionProvider"):
                if p in provs:
                    return True
        except Exception:
            pass
        return False

    def _dbg(self, msg):
        """诊断日志：默认不打印（用户长期要求：不是必须让他看到的就别打）。

        ★ 2026-10-03：模型加载/性能档位/显卡选择/解密 这些**过程性**信息，
          用户不需要看，默认静默；排查问题时把配置 perf_debug 设为 true 即可。
        """
        try:
            if bool(self.cfg.get("perf_debug", False)):
                self.log(msg)
        except Exception:
            pass

    def _check_availability(self):
        # 每次重载配置都重新计算，避免旧档位残留 best_800/best_640 路径。
        self._onnx_override = None
        self._runtime_scaleup = bool(self.cfg.get("yolo_scaleup", False))
        want = str(self.cfg.get("yolo_backend", "auto") or "auto").lower()
        has_cuda = self._has_cuda()          # torch 能不能用 CUDA
        has_gpu = self._has_any_gpu()        # 有没有任意 GPU 加速（含 DirectML）
        self._nvidia_gpus = self._nvidia_info()
        if self._nvidia_gpus and not has_cuda:
            self._dbg("🟢 NVIDIA 独显存在，但 torch.cuda 当前不可用；这表示 Python CUDA 环境未就绪，不等于显卡不存在")
        profile = self.performance_profile()
        # 档位统一决定模型尺寸；用户显式 yolo_force_imgsz 仍然优先。
        try:
            forced = int(self.cfg.get("yolo_force_imgsz", 0) or 0)
        except Exception:
            forced = 0
        if not forced and profile in YOLO_PROFILES:
            self.cfg["yolo_imgsz"] = int(YOLO_PROFILES[profile]["imgsz"])
        self.active_profile = profile
        self._dbg(f"🧠 YOLO 性能档位：{profile}（imgsz={self.cfg.get('yolo_imgsz')}）")
        # ★ 2026-10-01：把"机器上到底有什么显卡"说清楚（用户反馈日志误报"没有 GPU"）。
        #   这一行来自 WMI，是**真实硬件**；后面那行"加速=..."才是实际推理后端。
        #   两者分开说，就不会再出现"我这台明明有显卡，日志却说没有"的困惑。
        try:
            _gpus = list_gpus()
            if not _gpus:
                # ★ 2026-10-02：WMI 查询是**异步预热**的（为了启动不卡），首次调用
                #   常常拿到**空缓存** —— 于是日志误报"没能从系统读到显卡信息"，
                #   用户三番五次被这句话误导（本机实测：同一进程里下一个检测器就正确
                #   打印了 Intel UHD 630 / GTX 1650 Ti）。这里补一次同步查询
                #   （实测约 0.37 秒，只在模型加载时发生一次）。
                _gpus = list_gpus(force=True)
            if _gpus:
                _desc = " / ".join("%s%s" % (g["name"],
                                             ("(%dMB)" % g["vram_mb"]) if g.get("vram_mb") else "")
                                   for g in _gpus[:3])
                self._dbg("🖥️ 检测到显卡：%s" % _desc)
                self.gpu_names = [g["name"] for g in _gpus]
            else:
                # WMI 都读不到，才值得说"没检测到显卡"（而且说清楚是"检测不到"）
                self.log("🖥️ 没能从系统读到显卡信息（WMI 查询失败或系统精简过）——"
                         "这不代表没有显卡，推理后端以「加速=」那行为准")
                self.gpu_names = []
        except Exception:
            self.gpu_names = []


        if self.cw_model_path is not None:
            self.backend = "onnx"
            self.available = False
            if not self.cw_model_path.name.lower().endswith((".onnx", ".onnx.dat")):
                self.load_error = f"CW 模型必须是 ONNX：{self.cw_model_path}"
            elif not self.cw_model_path.is_file():
                self.load_error = f"CW 模型文件不存在：{self.cw_model_path}"
            elif not self._has_onnxruntime():
                self.load_error = "CW 模型需要 onnxruntime"
            else:
                self.available = True
                self.load_error = ""
            return

        # ★ 手动指定分辨率：优先用 <名字>_<尺寸>.onnx；960 使用原 best.onnx。
        try:
            _force = int(self.cfg.get("yolo_force_imgsz", 0) or 0)
        except Exception:
            _force = 0
        if _force > 0:
            mp = Path(self.model_path)
            cand = (mp.with_suffix(".onnx") if _force == 960
                    else mp.with_name("%s_%d.onnx" % (mp.stem, _force)))
            if self._model_exists(cand) and self._has_onnxruntime():
                self._onnx_override = cand
                self.backend = "onnx"
                self.available = True
                self.load_error = ""
                self.log(f"🔧 手动指定分辨率 {_force} -> 用 {cand.name}")
                return
            # 没有对应文件就退回 auto 逻辑，不要卡住
            self.log(f"⚠️ 找不到 {cand.name}，退回自动选择")

        # ★★ 2026-10-01 修正（重要）：**档位的 imgsz 必须和选用的 onnx 一一对应**。
        #   ONNX 的输入尺寸是导出时固定的：best.onnx=960 / best_800.onnx=800 / best_640.onnx=640。
        #   上一版为了"统一 640"把所有档位都指向 best_640.onnx —— 结果档位=960 时
        #   会拿 960 的 letterbox 去喂一个 640 的图（或反之），前后处理与图对不上，必错。
        #   现在：按档位 imgsz 找同名模型，找不到再按 800 -> 640 -> 960 顺序回退并明确告警。
        if not forced and profile in YOLO_PROFILES:
            mp = Path(self.model_path)
            try:
                _want_sz = int(self.cfg.get("yolo_imgsz", 960) or 960)
            except Exception:
                _want_sz = 960
            # ★ 2026-10-02：配置里给的路径**本身可能已经带分辨率后缀**
            #   （现在默认就是 best_640.onnx）—— 直接拿 mp.stem 再拼一次会得到
            #   best_640_640.onnx（不存在），于是每次加载都打一行
            #   "没找到 imgsz=640 对应的模型，回退到 best_640.onnx（精度会下降）"，
            #   既误导又吵。这里先把后缀剥掉，拿到真正的基名（best）。
            _stem = mp.stem
            _base = _stem
            for _s in (640, 800, 960):
                if _stem.endswith("_%d" % _s):
                    _base = _stem[: -len("_%d" % _s)]
                    break
            _first = (mp.with_name(_base + ".onnx") if _want_sz >= 960
                      else mp.with_name("%s_%d.onnx" % (_base, _want_sz)))
            _cands = [_first]
            for _sz in (800, 640, 960):          # 回退顺序
                _c = (mp.with_name(_base + ".onnx") if _sz >= 960
                      else mp.with_name("%s_%d.onnx" % (_base, _sz)))
                if _c not in _cands:
                    _cands.append(_c)
            _picked = None
            for _c in _cands:
                if self._has_onnxruntime() and self._model_exists(_c):
                    _picked = _c
                    break
            if _picked is not None:
                # auto 模式不要在这里提前锁死 ONNX：后面还要判断当前环境是否真的有
                # CUDA/DML Execution Provider；如果没有而 torch CUDA 可用，则改走同名 .pt。
                if want != "auto":
                    want = "onnx"
                self._onnx_override = _picked
                if _picked != _first:
                    self._dbg("⚠️ 没找到 imgsz=%d 对应的模型，回退到 %s"
                             "（尺度与训练口径不一致，精度会下降）" % (_want_sz, _picked.name))
            else:
                want = "auto"

        # auto：优先选择真正可用的 GPU 推理链路：
        # 1) ONNXRuntime CUDA/TensorRT（若当前安装提供）；
        # 2) torch CUDA + 同名 .pt；
        # 3) ONNXRuntime DirectML；
        # 4) 最后才 CPU。
        # 关键点：不能因为 torch.cuda=True 就默认当前 .onnx 一定能走 CUDA；
        # ONNXRuntime 必须自己带 CUDAExecutionProvider。
        if want == "auto":
            _ort_provs=[]
            try:
                import onnxruntime as _ort
                _ort_provs=list(_ort.get_available_providers() or [])
            except Exception:
                pass
            if "TensorrtExecutionProvider" in _ort_provs or "CUDAExecutionProvider" in _ort_provs:
                want = "onnx"
            elif has_cuda and (Path(self.model_path).with_suffix(".pt").exists() or
                                Path(self.model_path).with_name(Path(self.model_path).stem + ".pt").exists()):
                # 当前项目同时带 best_640.pt；这样即使只装了 CUDA torch、没装 onnxruntime-gpu，仍不会偷偷落到 CPU。
                want = "torch"
            else:
                want = "onnx"
                if has_cuda and "DmlExecutionProvider" not in _ort_provs:
                    self.log("⚠️ 检测到 CUDA 独显，但当前 ONNXRuntime 没有 CUDA/DML 后端；将检查 torch CUDA 模型，否则只能 CPU")
                elif not has_cuda and has_gpu:
                    self.log("[GPU] 检测到 GPU 加速后端，优先使用 ONNX + DirectML")
        elif want == "torch" and not has_cuda:
            self.log("⚠️ 设了 torch 但没有 CUDA 可用的 GPU，自动改用 ONNX（走 DirectML/CPU）")
            want = "onnx"

        # ---- torch 分支（GPU，高分辨率）----
        if want == "torch":
            try:
                import ultralytics  # noqa: F401
                import torch as _t  # noqa: F401
                if not os.path.exists(self.model_path):
                    # ★ 加密发布版只有 .onnx.dat，磁盘上没有明文模型 —— torch/ultralytics
                    #   必须给真实文件路径，用不了；但 ONNX 可以从内存加载，
                    #   所以这里**回退 ONNX**，而不是直接判定"模型不存在"。
                    if self._has_onnxruntime() and self._model_exists(
                            Path(self.model_path).with_suffix(".onnx")):
                        self.log("🔐 模型是加密版（磁盘上没有明文），torch 用不了 -> 改用 ONNX 内存加载")
                        want = "onnx"
                    else:
                        self.load_error = f"模型文件不存在: {self.model_path}"
                        self.available = False
                        return
                else:
                    self.backend = "torch"
                    self.available = True
                    self.load_error = ""
                    return
            except Exception as e:
                self.log(f"⚠️ torch 后端不可用（{str(e)[:60]}），回退 ONNX")

        # ---- ONNX 分支 ----
        # 没 GPU 时优先找"低分辨率版"（best_640.onnx），CPU 才跑得动
        if not has_gpu:
            try:
                want_sz = int(self.cfg.get("yolo_cpu_imgsz", 640) or 640)
            except Exception:
                want_sz = 640
            mp = Path(self.model_path)
            if mp.suffix.lower() == ".onnx":
                low = mp.with_name("%s_%d.onnx" % (mp.stem, want_sz))
            else:
                low = mp.with_name("%s_%d.onnx" % (mp.stem, want_sz))
            if self._model_exists(low):
                self._onnx_override = low
                self.log(f"🖥 没检测到 GPU -> 用 CPU 低分辨率版：{low.name}")
            else:
                self.log(f"🖥 没检测到 GPU，且找不到 {low.name}，只能用现有 ONNX（CPU 上会比较慢）")

        if self._has_onnxruntime():
            op = self._onnx_sibling()
            if self._model_exists(op):
                self.backend = "onnx"
                self.available = True
                self.load_error = ""
                return
        if want == "onnx":
            self.load_error = "指定了 onnx 后端但 onnxruntime 或模型不可用"
            self.available = False
            return

        # ---- 最后再回退 torch ----
        self.backend = "torch"
        try:
            import ultralytics  # noqa: F401
            import torch  # noqa: F401
        except Exception as e:
            self.load_error = f"缺少 onnxruntime，且缺少 ultralytics/torch: {e}"
            self.available = False
            return
        if not os.path.exists(self.model_path):
            self.load_error = f"模型文件不存在: {self.model_path}"
            self.available = False
            return
        self.backend = "torch"
        self.available = True

    def _ensure_loaded(self):
        """线程内延迟加载模型（ONNX 首次约 0.2 秒，torch 1~3 秒）。"""
        if self.loaded:
            return self.available
        with self._lock:
            if self.loaded:
                return self.available
            if self.cw_model_path is not None and not self.available:
                self.loaded = True
                return False
            if self.backend == "onnx":
                self._load_onnx()
            else:
                self._load_torch()
        return self.available

    # ---------- ONNX 加载 ----------
    def _drop_session(self):
        """丢掉 ONNX 会话并**显式回收**。

        ★ 2026-10-02：DirectML 会话丢引用后显存不会立刻归还，
          反复"新建->丢弃"（热重载、自动降档）会造成显存尖峰/碎片，
          在核显（1GB）上就是设备移除/崩溃的起点。这里补一次 gc 尽快回收。
        """
        try:
            self._session = None
        except Exception:
            pass
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass

    def _probe_time(self, sess):
        """给一个会话快速计时（1 次热身 + 2 次计时，取平均，ms）。失败返回 1e9。"""
        import time as _time
        import numpy as _np
        try:
            inp = sess.get_inputs()[0]
            sp = list(inp.shape)
            h = int(sp[2]) if len(sp) > 2 and isinstance(sp[2], int) else 960
            w = int(sp[3]) if len(sp) > 3 and isinstance(sp[3], int) else 960
            x = _np.zeros((1, 3, h, w), dtype=_np.float32)
            sess.run(None, {inp.name: x})
            ts = []
            for _ in range(2):
                t0 = _time.perf_counter()
                sess.run(None, {inp.name: x})
                ts.append((_time.perf_counter() - t0) * 1000.0)
            return sum(ts) / max(1, len(ts))
        except Exception:
            return 1e9

    def close(self):
        """释放 ONNX 会话（预热线程用完调用，避免和正式会话一起吃显存）。"""
        try:
            self._sess = None
        except Exception:
            pass
        for _n in ("_ort_session", "_sess", "session", "_session"):
            try:
                if getattr(self, _n, None) is not None:
                    setattr(self, _n, None)
            except Exception:
                pass
        try:
            import gc
            gc.collect()
        except Exception:
            pass

    def _probe_dml_devices(self, ort, so, src, providers):
        """auto 档专用：在 DirectML 的 device_id 0/1 各建一个会话，实测取快的那块。

        ★ 为什么必须探（2026-09-30 实测同一台机器，GTX 1650 Ti + Intel UHD 630）：
            device_id 0 = 53.7ms/帧（独显）   device_id 1 = 485.5ms/帧（核显）
          差 9 倍。而"0 号是核显还是独显"取决于机器的 DXGI 枚举顺序，猜不得。
          不指定 device_id 时 onnxruntime 用默认那块 —— 万一落到核显，
          用户看到的就是"预览很卡、打怪不精准"，而他根本没有办法自己判断。
        返回 (providers, 选中的会话或 None, (device_id, ms) 或 None)。
        """
        base = [p for p in providers
                if (p[0] if isinstance(p, (tuple, list)) else p) != "DmlExecutionProvider"]
        # ★ 2026-10-01（连接提速）：同一个模型在一次运行里只探一次。
        #   实测探测本身要几百毫秒到数秒，用户点"连接窗口"时等不起；
        #   启动时的后台预热会先把这里跑热，正式连接就是 0 毫秒。
        try:
            _hit = _DML_PICK.get(_pick_key(src))
        except Exception:
            _hit = None
        if _hit is not None:
            _did = int(_hit[0])
            try:
                s0 = ort.InferenceSession(src, sess_options=so,
                                          providers=[("DmlExecutionProvider", {"device_id": _did})] + base)
                self.gpu_device_used = _did
                self._dbg("  🔎 选卡命中缓存：device_id=%d（上次实测 %.0fms/帧）" % (_did, _hit[1]))
                return ([("DmlExecutionProvider", {"device_id": _did})] + base), s0, (_did, _hit[1])
            except Exception:
                pass
        best = None
        for did in (0, 1):
            cand = [("DmlExecutionProvider", {"device_id": int(did)})] + base
            try:
                s = ort.InferenceSession(src, sess_options=so, providers=cand)
            except Exception as e:
                self._dbg("  🔎 探测 device_id=%d：不可用（%s）" % (did, str(e)[:50]))
                continue
            try:
                if str(s.get_providers()[0]) != "DmlExecutionProvider":
                    continue
            except Exception:
                pass
            ms = self._probe_time(s)
            self._dbg("  🔎 探测 device_id=%d：%.0fms/帧" % (did, ms))
            if best is None or ms < best[2]:
                best = (did, s, ms)
            # ★ 2026-10-01（启动/连接都不许卡）：**短路径提前退出**。
            #   探一块卡要建 DirectML 会话并跑几帧，本机实测"核显那一次"要好几秒。
            #   如果第一块已经够快（< 50ms/帧，独显级别），就没有必要再探第二块 ——
            #   另一块不可能好出一个数量级，用户却要多等好几秒。
            #   只有第一块明显慢（可能落在核显上）才继续探第二块。
            if did == 0 and ms <= 50.0:
                self.log("  ✅ device_id=0 已经够快（%.0fms/帧），不再探测其它卡（省好几秒）" % ms)
                break
            # 单块探测超过 3 秒视为不可用，直接放弃这一块，别拖住用户
            if ms > 3000.0:
                self.log("  ⚠️ device_id=%d 太慢（%.0fms/帧），跳过" % (did, ms))
                continue
        if best is None:
            return providers, None, None
        did, s, ms = best
        try:
            _DML_PICK[_pick_key(src)] = (int(did), float(ms))   # ★ 记住结论，下次直接用
            self.gpu_device_used = int(did)
        except Exception:
            pass
        # ★ 2026-10-01：把选中的卡**写回配置文件**（yolo_gpu_device=0/1）。
        #   这是"启动不卡"的关键：探测本身要建两个 DirectML 会话并各跑几帧，
        #   在本机实测要好几秒。写回之后，以后每次启动都直接读配置，不再探测。
        #   只在原来是 auto 时写（用户显式指定过就别动）。
        try:
            if self.cfg_path and str(self.cfg.get("yolo_gpu_device", "auto")).lower() in ("auto", "", "none"):
                import json as _json
                _d = {}
                try:
                    _d = _json.load(open(self.cfg_path, encoding="utf-8-sig"))
                except Exception:
                    _d = dict(self.cfg or {})
                if str(_d.get("yolo_gpu_device", "auto")).lower() in ("auto", "", "none"):
                    _d["yolo_gpu_device"] = str(int(did))
                    # ★ 2026-10-03（审查 P2-1，已核实）：原来直接 open(...,'w') 覆盖写 ——
                    #   非原子（写一半崩了配置就废了）而且句柄不关。改成 tmp + os.replace，
                    #   与项目别处（ceshi_latest 写 vision_config）的写法保持一致。
                    _tmp = str(self.cfg_path) + ".tmp"
                    with open(_tmp, "w", encoding="utf-8") as _f:
                        _json.dump(_d, _f, ensure_ascii=False, indent=2)
                        _f.flush()
                    import os as _os
                    _os.replace(_tmp, str(self.cfg_path))
                    self._dbg("  💾 已记住这块显卡（yolo_gpu_device=%d），下次启动不再实测" % int(did))
        except Exception:
            pass
        return ([("DmlExecutionProvider", {"device_id": int(did)})] + base), s, (did, ms)

    def _log_runtime_device(self):
        """只打一条用户真正关心的权威日志：YOLO 此刻到底在 CPU 还是 GPU 推理。"""
        prov=str(getattr(self, "provider_used", "?") or "?")
        ms=float(getattr(self, "infer_ms", 0.0) or 0.0)
        gpu_name=str(getattr(self, "runtime_gpu_name", "") or "")
        if prov in ("CUDAExecutionProvider", "TensorrtExecutionProvider", "DmlExecutionProvider") or prov.startswith("CUDA ("):
            label="GPU"
            if prov == "CUDAExecutionProvider" or prov.startswith("CUDA ("): backend="CUDA"
            elif prov == "TensorrtExecutionProvider": backend="TensorRT"
            else: backend="DirectML"
            extra=(f"{gpu_name} | " if gpu_name else "")
            self.log(f"🚀 YOLO 推理设备：{label}（{backend}） | {extra}输入={getattr(self,'_in_w',0)}x{getattr(self,'_in_h',0)}"
                     + (f" | 实测={ms:.0f}ms/帧" if ms>0 else ""))
        else:
            self.log(f"🖥️ YOLO 推理设备：CPU（CPUExecutionProvider） | 输入={getattr(self,'_in_w',0)}x{getattr(self,'_in_h',0)}"
                     + (f" | 实测={ms:.0f}ms/帧" if ms>0 else ""))

    def _load_onnx(self):
        try:
            import onnxruntime as ort
            op = self._onnx_sibling()
            so = ort.SessionOptions()
            # CPU 友好：别把 CPU 吃满，否则游戏/UI 会卡
            try:
                # 实测（12 核）：1线程156ms / 2线程101ms / 4线程75ms / 8线程103ms
                # -> 4 线程最优，线程再多反而因为调度开销变慢
                n = int(self.cfg.get("yolo_threads", 0) or 0)
                if n <= 0:
                    n = min(4, max(1, (os.cpu_count() or 4) // 3))
                so.intra_op_num_threads = int(n)
                so.inter_op_num_threads = 1
            except Exception:
                pass
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # ★ 自动选加速后端：有显卡就用显卡（CUDA/TensorRT 优先，其次 DirectML），否则回退 CPU。
            #   实测同一张图（GTX 1650 Ti）：CPU 960 = 396ms，DirectML 960 = 37.5ms（快 10.6 倍）。
            #   显卡序号可用 yolo_gpu_device 指定（auto/0/1/-1），详见 _gpu_device_opt。
            providers, _dev = self._build_providers()
            # ★ 加密模型：解密到内存直接交给 onnxruntime（明文不落盘）
            _src, _how = self._read_model_for_ort(op)
            if _src is None:
                return False
            if _dev is not None:
                self._dbg("🎮 DirectML 指定显卡 device_id=%d" % int(_dev))
            # ★ auto（没指定卡号）+ 有 DirectML：探 0/1 两块卡选快的（差 9 倍，见 _probe_dml_devices）
            _auto_dev = (
                _dev is None
                and bool(self.cfg.get("yolo_gpu_device_probe", True))
                and str(self.cfg.get("yolo_gpu_device", "auto") or "auto").strip().lower()
                    in ("", "auto", "自动", "none")
                and any((p[0] if isinstance(p, (tuple, list)) else p) == "DmlExecutionProvider"
                        for p in providers)
            )
            _probed = None
            if _auto_dev:
                providers, _psess, _probed = self._probe_dml_devices(ort, so, _src, providers)
                if _probed is not None:
                    self.log("🎮 DirectML 自动选卡：device_id=%d（实测 %.0fms/帧）"
                             % (int(_probed[0]), float(_probed[1])))
            try:
                sess = _psess if (_auto_dev and _probed is not None) else \
                    ort.InferenceSession(_src, sess_options=so, providers=providers)
            except Exception as e:
                _first = providers[0] if providers else "CPUExecutionProvider"
                if isinstance(_first, (tuple, list)):
                    _first = _first[0]
                self.log(f"⚠️ {_first} 初始化失败（{type(e).__name__}: {str(e)[:100]}），GPU 推理不可用，本次回退 CPU")
                providers = ["CPUExecutionProvider"]
                sess = ort.InferenceSession(_src, sess_options=so, providers=providers)
            if _how != "路径加载":
                self.log("🔐 识别模型：%s（%s）" % (Path(op).name, _how))
            self._session = sess
            # 实际生效的后端（onnxruntime 可能悄悄回退）
            self.provider_used = "?"
            try:
                self.provider_used = sess.get_providers()[0]
            except Exception:
                pass
            # 记录真正的 GPU 名称：CUDA 优先从 torch/nvidia-smi，DirectML 从 WMI 列表中提供可读名称。
            self.runtime_gpu_name = ""
            try:
                if self.provider_used in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
                    ti=self._torch_cuda_info()
                    self.runtime_gpu_name=str(ti.get("name") or "")
                    if not self.runtime_gpu_name:
                        ni=self._nvidia_info()
                        self.runtime_gpu_name=str(ni[0].get("name") if ni else "")
                elif self.provider_used == "DmlExecutionProvider":
                    did=getattr(self,"gpu_device_used",None)
                    self.runtime_gpu_name=(f"DirectML device_id={int(did)}" if did is not None else "DirectML")
            except Exception:
                pass
            self._in_name = sess.get_inputs()[0].name
            # ★ 输入尺寸以**模型本身**为准：换了 1280 的模型不用改任何配置
            self._in_h = self._in_w = 0
            try:
                sp = sess.get_inputs()[0].shape      # [1,3,H,W]
                if len(sp) == 4 and isinstance(sp[2], int) and isinstance(sp[3], int):
                    self._in_h, self._in_w = int(sp[2]), int(sp[3])
            except Exception:
                pass
            # 类别名优先从模型元数据里读（ultralytics 导出时会带上）
            names = None
            try:
                meta = sess.get_modelmeta().custom_metadata_map or {}
                raw = meta.get("names")
                if raw:
                    d = ast.literal_eval(raw)
                    names = {int(k): str(v) for k, v in dict(d).items()}
            except Exception:
                names = None
            if not names:
                names = dict(self.cfg.get("yolo_names") or {0: "monster"})
            self.names = names
            self._resolve_class_ids()
            self.loaded = True
            self.available = True
            # ★ 实测一帧到底多快（1 热身 + 2 计时，约 0.1~0.4s）：
            #   ① 让用户一眼看到 GPU 到底有没有在工作、快多少；
            #   ② auto 档位在弱显卡/核显上超预算时给出明确建议。
            self.infer_ms = 0.0
            try:
                self.infer_ms = float(self._measure_infer())
            except Exception:
                self.infer_ms = 0.0
            self._log_runtime_device()
            _acc = "GPU" if "CPUExecutionProvider" != getattr(self, "provider_used", "") else "CPU"
            self._dbg(f"🧠 ONNX 模型已加载：{op.name}  类别={self.names}  "
                     f"输入={getattr(self, '_in_w', 0)}x{getattr(self, '_in_h', 0)}  "
                     f"加速={getattr(self, 'provider_used', '?')}"
                     + ("  实测=%.0fms/帧" % self.infer_ms if self.infer_ms > 0 else ""))
            # 高分辨率模型只能用 CPU 跑时会很慢，提前说一声
            try:
                _w = int(getattr(self, "_in_w", 0) or 0)
                if _w >= 1024 and "CPUExecutionProvider" == str(getattr(self, "provider_used", "")):
                    self.log("⚠️ 模型输入 %d 但只能用 CPU 推理，会比较慢。"
                             "建议装 GPU 加速：pip install onnxruntime-directml" % _w)
            except Exception:
                pass
            # ★ auto 档位自适应：实测跟不上这一档的预算时**自动降一档**（最多降两级）。
            #
            #   为什么要改成"自动降"（2026-09-30）：以前只打一行日志、不换档，
            #   而自动档的逻辑是"只要有 GPU 加速就上 960" —— 在核显机器上就会一直
            #   以 485ms/帧（2 Hz）跑，用户只会觉得"预览很卡、打怪不精准"，
            #   根本不会去翻日志改配置。实测依据（同一台机器）：
            #       独显 960 = 53.7ms   核显 960 = 485.5ms   CPU 960 = 423.5ms
            #   只对 auto 生效：用户手动选的档位一律尊重，不擅自改，只提示。
            try:
                _req = str(getattr(self, "_requested_profile", None)
                           or self.cfg.get("yolo_performance_profile", "auto") or "auto").lower()
                _order = ("high", "medium", "low")
                _cur = str(getattr(self, "active_profile", "low"))
                # 是否允许自动降档：
                #   · 「自动适配」-> 允许
                #   · 默认中档（用户从没动过下拉框）-> 允许，这是给"卡了但不会改设置"的用户兜底
                #   · 用户**显式**选了某一档 -> 不允许，只提示（用户 2026-09-30 拍板：
                #     性能好的自己调高、卡的自己调低）
                _locked = bool(self.cfg.get("yolo_profile_locked", False))
                _adaptive = (_req not in YOLO_PROFILES) or (not _locked)
                if (self.infer_ms > 0 and _adaptive and _cur in _order):
                    _budget = 1000.0 / float(YOLO_PROFILES[_cur]["worker_fps"]) * 1.6
                    _steps = int(self.cfg.get("_auto_tier_steps", 0) or 0)
                    if self.infer_ms > _budget and _steps < 2 and _cur != "low":
                        _nxt = _order[_order.index(_cur) + 1]
                        self.log("⚠️ 实测 %.0fms/帧，超出「%s」档预算 %.0fms"
                                 "（加速=%s）→ 自动降到「%s」档"
                                 % (self.infer_ms, _cur, _budget,
                                    getattr(self, "provider_used", "?"), _nxt))
                        self.cfg["yolo_performance_profile"] = _nxt
                        self.cfg["_auto_tier_steps"] = _steps + 1
                        self.cfg["yolo_force_imgsz"] = 0
                        self._drop_session()
                        self.loaded = False
                        self._check_availability()
                        return self._load_onnx()
                    elif self.infer_ms > _budget:
                        # ★ 2026-10-01：措辞改对（用户反馈"日志说我没有 GPU，但显然有"）。
                        #   以前这里写"这台机器的 GPU 加速基本没起作用"，容易被读成"没有显卡"。
                        #   现在：把**检测到的显卡名**和**实际推理后端**都打出来，
                        #   并给出可执行的原因清单 —— 有显卡但跑 CPU 是另一回事。
                        _names = "、".join(getattr(self, "gpu_names", []) or []) or "（未读到）"
                        self.log("⚠️ 已是最低档（640/低帧率）但实测 %.0fms/帧，仍高于预算 %.0fms。"
                                 % (self.infer_ms, _budget))
                        self.log("   检测到的显卡：%s" % _names)
                        self.log("   实际推理后端：%s" % getattr(self, "provider_used", "?"))
                        if str(getattr(self, "provider_used", "")) == "CPUExecutionProvider":
                            self.log("   → 有显卡但推理落在 CPU 上，常见原因：")
                            self.log("     ① 装的是纯 CPU 版 onnxruntime："
                                     "pip uninstall -y onnxruntime && "
                                     "pip install --no-cache-dir onnxruntime-directml==1.23.0")
                            self.log("     ② 笔记本双显卡把 DML 分到了核显：把 yolo_gpu_device "
                                     "改成 0 或 1 换一块卡（auto 会实测择优）")
                            self.log("     ③ 远程桌面/虚拟显示环境不支持 GPU 加速，"
                                     "换本机物理屏幕运行即可")
                        else:
                            self.log("   → 已在用 %s，但这块卡本身较慢；"
                                     "把「目标帧率」再调低一档更稳。"
                                     % getattr(self, "provider_used", "?"))
                elif self.infer_ms > 0 and _cur in _order:
                    # 用户显式指定了档位 -> 只提示，不动他的选择
                    _budget = 1000.0 / float(YOLO_PROFILES[_cur]["worker_fps"]) * 1.6
                    if self.infer_ms > _budget:
                        self.log("⚠️ 实测单帧 %.0fms，超出「%s」档预算 %.0fms：多半是落在核显"
                                 "或软件渲染上了。可把「YOLO 性能方案」调成更低一档，"
                                 "或改 yolo_gpu_device（0/1）换一块显卡。"
                                 % (self.infer_ms, _cur, _budget))
            except Exception:
                pass
        except Exception as e:
            self.load_error = str(e)
            self.loaded = True
            self.available = False
            self.log(f"❌ ONNX 模型加载失败：{e}")

    # ---------- torch 加载（回退） ----------
    def _load_torch(self):
        try:
            from ultralytics import YOLO
            import torch
            try:
                n = int(self.cfg.get("yolo_threads", 0) or 0)
                if n <= 0:
                    n = max(1, (os.cpu_count() or 4) // 2)
                torch.set_num_threads(n)
            except Exception:
                pass
            m = YOLO(self.model_path)
            try:
                m.fuse()
            except Exception:
                pass
            self._model = m
            # 显式把模型放到 CUDA；若失败，才允许回退 CPU。
            _torch_cuda = self._torch_cuda_info()
            self.torch_device_used = "cuda:0" if _torch_cuda.get("available") else "cpu"
            try:
                m.to(self.torch_device_used)
            except Exception:
                self.torch_device_used = "cpu"
                try: m.to("cpu")
                except Exception: pass
            self.provider_used = "CUDA (torch)" if self.torch_device_used.startswith("cuda") else "CPU (torch)"
            self.runtime_gpu_name = str(_torch_cuda.get("name") or "") if self.torch_device_used.startswith("cuda") else ""
            self.names = dict(getattr(m, "names", {}) or {})
            self._resolve_class_ids()
            self.loaded = True
            self.available = True
            self._log_runtime_device()
            self._dbg(f"🧠 YOLO 模型已加载：{os.path.basename(self.model_path)} 类别={self.names}")
        except Exception as e:
            self.load_error = str(e)
            self.loaded = True
            self.available = False
            self.log(f"❌ YOLO 模型加载失败：{e}")

    def _resolve_class_ids(self):
        """按类别名解析玩家/怪物ID。

        注意：解析不到时**不能**默认成 [0]/[1]——单类 monster 模型里 class 0 就是怪物，
        若把它当玩家会导致"把怪物当成自己"。所以这里只在配置里显式给出时才回退。
        """
        self._grouped_mob_model = False
        self.separates_pets = False
        self.minimap_id = None
        if self.cw_model_path is not None:
            labels = {int(cid): name.strip().lower() for cid, name in self.names.items()}
            self._grouped_mob_model = "mob" in labels.values()
            self.separates_pets = self._grouped_mob_model and "pet" in labels.values()
            self.self_ids = []
            self.monster_ids = []
            for cid, label in labels.items():
                if label in _SELF_NAMES:
                    self.self_ids.append(cid)
                elif label == "minimap":
                    self.minimap_id = cid
                # Grouped models also label items, pets, UI and NPCs; only mob
                # is a target. CW species models have no generic mob label.
                elif label == "mob" or (not self._grouped_mob_model and label != "exclude"):
                    self.monster_ids.append(cid)
            self.has_self = bool(self.self_ids)
            return

        self_ids, mon_ids = [], []
        for cid, nm in (self.names or {}).items():
            s = str(nm).strip().lower()
            if s in _SELF_NAMES:
                self_ids.append(int(cid))
            elif s in _MONSTER_NAMES:
                mon_ids.append(int(cid))
        if not self_ids:
            self_ids = [int(x) for x in (self.cfg.get("yolo_self_ids") or [])]
        if not mon_ids:
            mon_ids = [int(x) for x in (self.cfg.get("yolo_monster_ids") or [])]
        # 单类模型（只有 monster）时，monster_ids 兜底为全部类别
        if not mon_ids and not self_ids and self.names:
            mon_ids = [int(c) for c in self.names.keys()]
        self.self_ids = self_ids
        self.monster_ids = mon_ids
        self.has_self = bool(self_ids)

    # ---------- 推理 ----------
    @property
    def preview_monsters(self):
        """Latest grouped mob boxes before same-level filtering. None otherwise."""
        return self._preview_monsters

    def _dying_class_ids(self):
        return [label for label, name in self.names.items() if name.casefold().strip() == "dying"]

    @property
    def supports_dying_observation(self):
        return self.backend == "onnx" and bool(self._dying_class_ids())

    def reset_overlap(self):
        self._overlap.reset()

    def detect(self, frame, state=None, *, player_hint=None, recover_overlap=False,
               probe_weak_players=False, reject_dying_overlap=False, all_levels=False,
               collect_dying=False):
        self._preview_monsters = None
        self.dying_detections = ()
        self.player_candidates = ()
        self.character_detections = ()
        self.minimap_box = None
        box = PlayerState()
        if frame is None or not self._ensure_loaded():
            return box, []
        recover_overlap = recover_overlap and self.backend == "onnx" and self.separates_pets
        try:
            if self.backend == "onnx":
                weak_zone = player_hint if recover_overlap and self._overlap.wants_weak(player_hint) else None
                options = {"reject_dying_overlap": True} if reject_dying_overlap else {}
                if collect_dying:
                    options["collect_dying"] = True
                dets = self._onnx_forward(frame, keep_weak_player=player_hint is not None or probe_weak_players,
                                          weak_zone=weak_zone, **options)
            else:
                dets = self._torch_forward(frame)
        except Exception as e:
            # ★ 2026-10-02（用户截图里这条冒号后是空的，无法定位）：
            #   带上异常**类型**与 repr，并把消息里的换行压成空格。
            #   onnxruntime-DirectML 的失败经常是空消息，只有类型名才看得出是哪一类。
            try:
                self._infer_err_n = int(getattr(self, "_infer_err_n", 0)) + 1
                _t = type(e).__name__
                _m = (" ".join(str(e).split()) or "<空消息>")[:200]
                self.log(f"YOLO 推理异常（第{self._infer_err_n}次，{_t}）：{_m}")
            except Exception:
                pass
            return box, []
        self.inference_count += 1
        return self._assemble(box, dets, player_hint=player_hint,
                              recover_overlap=recover_overlap, all_levels=all_levels)

    def _assemble(self, box, dets, *, player_hint=None, recover_overlap=False, all_levels=False):
        """分类怪物、小地图和匿名人物候选。本人身份由独立定位器确认。"""
        monsters = []
        weak_monsters = []
        monster_threshold = float(self.cfg.get("yolo_conf", 0.65)) if recover_overlap else 0.0
        players = []
        # yolo_accept_any_class：把任意类别都当怪物返回（跟随模型只有一类 figure）
        _any = self.cw_model_path is None and bool(self.cfg.get("yolo_accept_any_class", False))
        if _any:
            for cid, cf, x1, y1, x2, y2 in dets:
                monsters.append((float(cf), int(x1), int(y1),
                                 max(1, int(x2 - x1)), max(1, int(y2 - y1))))
            box.search_mode = "YOLO-通用"
            return box, monsters
        for cid, cf, x1, y1, x2, y2 in dets:
            if cid in self.self_ids:
                players.append((cf, (int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))))
            elif cid == self.minimap_id:
                self.minimap_box = (round(x1), round(y1), round(x2 - x1), round(y2 - y1))
            elif cid in self.monster_ids:
                target = monsters if cf >= monster_threshold else weak_monsters
                target.append((float(cf), int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1))))
        player_threshold = float(self.cfg.get("yolo_self_lock_conf", 0.5))
        self.character_detections = tuple(players)
        self.player_candidates = tuple(bbox for score, bbox in players if score >= player_threshold)
        if recover_overlap:
            monsters.extend(self._overlap.update(monsters, weak_monsters, player_hint))
        if self._grouped_mob_model:
            self._preview_monsters = tuple(monsters)
        # 同层过滤：只保留和玩家站在同一平台的怪物（避免追打上下层怪卡住）
        if not all_levels and self.cfg.get("yolo_level_filter", True) and player_hint is not None:
            monsters = self._filter_same_level(player_hint, monsters)
        return box, monsters

    # ---------- ONNX 前后处理（对齐 ultralytics） ----------
    def _letterbox(self, im, new_shape=(640, 640), color=(114, 114, 114), stride=32):
        """LetterBox 预处理；**默认只缩小、绝不放大**（保持训练输入尺度稳定）。

        ★ 2026-10-01（用户反复强调"给模型的图不能放大/缩小"）—— 这里的规则说清楚：
          · 模型输入尺寸是导出时固定的（best_640 = 640x640），所以"送到模型前必然要缩一次"，
            这是数学上躲不掉的，不是我们把图搞变形；
          · 真正必须守住的是：**同一模型每次推理的缩放比必须一致**（否则怪物像素大小忽大忽小，
            识别率会明显下降）。所以调用方一律传**整帧**（见 vision_panel 的注释），
            绝不传裁下来的小块；
          · `_runtime_scaleup=False`（默认）时这里 `r = min(1.0, r)`：小图**只补灰边、不放大** ✓；
          · 想主动放大（老版本为找小目标尝试过，实测反而变差）才把 yolo_scaleup 设 True。
        """
        import cv2
        import numpy as np
        shape = im.shape[:2]  # h, w
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not bool(getattr(self, "_runtime_scaleup", False)):
            r = min(1.0, r)
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw = (new_shape[1] - new_unpad[0]) / 2
        dh = (new_shape[0] - new_unpad[1]) / 2
        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
        # 把本次的缩放比记下来：加载日志/自检会用，也方便用户核对"到底缩了多少"
        try:
            self._last_letterbox_r = float(r)
            self._last_letterbox_src = (int(shape[1]), int(shape[0]))
        except Exception:
            pass
        return im, r, dw, dh

    @staticmethod
    def _nms(boxes, scores, iou_thr):
        """纯 numpy NMS，避免依赖 cv2.dnn 的返回格式差异。"""
        import numpy as np
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
            order = rest[iou <= iou_thr]
        return keep

    def _suppress_dying_overlap(self, boxes, labels, scores, keep):
        import numpy as np

        dying_ids = self._dying_class_ids()
        if not dying_ids:
            return
        dying_indices = np.flatnonzero(np.isin(labels, dying_ids) & (scores >= .35))
        if not dying_indices.size:
            return
        live_indices = np.flatnonzero(keep & np.isin(labels, self.monster_ids) & (scores <= .45))
        if not live_indices.size:
            return

        live, dying = boxes[live_indices], boxes[dying_indices]
        live_half, dying_half = live[:, 2:] / 2, dying[:, 2:] / 2
        left = np.maximum((live[:, :2] - live_half)[:, None], (dying[:, :2] - dying_half)[None, :])
        right = np.minimum((live[:, :2] + live_half)[:, None], (dying[:, :2] + dying_half)[None, :])
        common = np.maximum(0, right - left).prod(axis=2)
        shared = live[:, 2:].prod(axis=1)[:, None] + dying[:, 2:].prod(axis=1)[None, :] - common
        stronger = scores[dying_indices][None, :] >= scores[live_indices][:, None] + .15
        dominated = ((common >= .55 * np.maximum(shared, 1e-9)) & stronger).any(axis=1)
        keep[live_indices[dominated]] = False

    @staticmethod
    def _unletterbox_boxes(boxes, gain, pad_x, pad_y, width, height):
        import numpy as np

        xy = np.empty_like(boxes)
        xy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        xy[:, [0, 2]] = (xy[:, [0, 2]] - pad_x) / gain
        xy[:, [1, 3]] = (xy[:, [1, 3]] - pad_y) / gain
        np.clip(xy[:, 0::2], 0, width, out=xy[:, 0::2])
        np.clip(xy[:, 1::2], 0, height, out=xy[:, 1::2])
        return xy

    def _observe_dying_boxes(self, boxes, labels, scores, geometry, iou, limit):
        import numpy as np

        dying_ids = self._dying_class_ids()
        if not dying_ids:
            return ()
        selected = np.isin(labels, dying_ids) & (scores >= .35)
        if not selected.any():
            return ()
        xy = self._unletterbox_boxes(boxes[selected], *geometry)
        confidence = scores[selected]
        valid = (xy[:, 2] > xy[:, 0]) & (xy[:, 3] > xy[:, 1])
        xy, confidence = xy[valid], confidence[valid]
        keep = self._nms(xy, confidence, iou)[:max(0, min(limit, 32))]
        return tuple((float(confidence[i]), int(xy[i, 0]), int(xy[i, 1]),
                      max(1, int(xy[i, 2] - xy[i, 0])), max(1, int(xy[i, 3] - xy[i, 1])))
                     for i in keep)

    def _onnx_forward(self, frame, *, keep_weak_player=False, weak_zone=None, reject_dying_overlap=False,
                      equivalent_classes=(), collect_dying=False):
        import numpy as np
        if collect_dying:
            self.dying_detections = ()
        conf_thr = float(self.cfg.get("yolo_conf", 0.65))
        # 优先用模型自带的输入尺寸（1280 的模型就按 1280 跑），配置只作兜底
        imgsz = int(getattr(self, "_in_w", 0) or 0) or int(self.cfg.get("yolo_imgsz", 640))
        max_det = int(self.cfg.get("yolo_max_det", 20))
        iou_thr = float(self.cfg.get("yolo_iou", 0.7))
        classes = set(self.self_ids + self.monster_ids)
        if self.minimap_id is not None:
            classes.add(self.minimap_id)
        h0, w0 = frame.shape[:2]
        img, r, dw, dh = self._letterbox(frame, (imgsz, imgsz))
        blob = np.empty((1, 3, *img.shape[:2]), dtype=np.float32)
        for plane, channel in zip(blob[0], (2, 1, 0)):
            np.divide(img[:, :, channel], np.float32(255), out=plane, dtype=np.float32)
        out = self._session.run(None, {self._in_name: blob})[0]
        pred = np.asarray(out)
        if pred.ndim == 3:
            pred = pred[0]
        # [4+nc, N] -> [N, 4+nc]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        if pred.shape[0] == 0:
            return []
        boxes_xywh = pred[:, :4]
        scores_all = pred[:, 4:]
        if equivalent_classes:
            scores_all = scores_all.copy()
            for first, *others in equivalent_classes:
                scores_all[:, first] = np.minimum(scores_all[:, [first, *others]].sum(axis=1), .995)
                scores_all[:, others] = 0.
        cls_ids = scores_all.argmax(1)
        confs = scores_all[np.arange(scores_all.shape[0]), cls_ids]
        geometry = r, dw, dh, w0, h0
        if collect_dying:
            self.dying_detections = self._observe_dying_boxes(
                boxes_xywh, cls_ids, confs, geometry, iou_thr, max_det)
        player_threshold = float(self.cfg.get("yolo_self_lock_conf", 0.5))
        if keep_weak_player:
            player_threshold = min(player_threshold, 0.38)
        is_player = np.isin(cls_ids, self.self_ids)
        is_minimap = cls_ids == self.minimap_id
        m = confs >= np.where(is_player, player_threshold, np.where(is_minimap, .60, conf_thr))
        if weak_zone is not None:
            m |= np.isin(cls_ids, self.monster_ids) & (confs >= 0.04)
        if classes:
            m &= np.isin(cls_ids, list(classes))
        if reject_dying_overlap:
            self._suppress_dying_overlap(boxes_xywh, cls_ids, confs, m)
        if not m.any():
            return []
        boxes_xywh = boxes_xywh[m]
        confs = confs[m]
        cls_ids = cls_ids[m]
        # xywh(中心) -> xyxy，再按 gain/pad 反映射回原图
        xy = self._unletterbox_boxes(boxes_xywh, *geometry)
        valid = (xy[:, 2] > xy[:, 0]) & (xy[:, 3] > xy[:, 1])
        xy, confs, cls_ids = xy[valid], confs[valid], cls_ids[valid]
        keep = []
        is_player = np.isin(cls_ids, self.self_ids)
        is_minimap = cls_ids == self.minimap_id
        for group in (is_player, ~is_player & ~is_minimap & (confs >= conf_thr)):
            indices = np.flatnonzero(group)
            keep.extend(indices[self._nms(xy[indices], confs[indices], iou_thr)[:max_det]])
        plausible_map = (is_minimap & (xy[:, 0] <= w0 * .18) & (xy[:, 1] <= h0 * .16)
                         & (xy[:, 2] - xy[:, 0] >= w0 * .05)
                         & (xy[:, 3] - xy[:, 1] >= h0 * .07))
        indices = np.flatnonzero(plausible_map)
        if indices.size:
            keep.append(indices[np.argmax(confs[indices])])
        if weak_zone is not None:
            x, y, w, h = weak_zone
            near = ((xy[:, 0] < x + w + 40) & (xy[:, 2] > x - 40)
                    & (xy[:, 1] < y + h + 32) & (xy[:, 3] > y - 32))
            indices = np.flatnonzero(~is_player & ~is_minimap & (confs < conf_thr) & near)
            keep.extend(indices[self._nms(xy[indices], confs[indices], iou_thr)[:12]])
        return [(int(cls_ids[i]), float(confs[i]),
                 float(xy[i, 0]), float(xy[i, 1]), float(xy[i, 2]), float(xy[i, 3]))
                for i in keep]

    # ---------- torch 回退推理 ----------
    def _torch_forward(self, frame):
        conf = float(self.cfg.get("yolo_conf", 0.65))
        imgsz = int(self.cfg.get("yolo_imgsz", 640))
        max_det = int(self.cfg.get("yolo_max_det", 20))
        classes = list(dict.fromkeys(self.self_ids + self.monster_ids))
        _dev = str(getattr(self, "torch_device_used", "cuda" if self._has_cuda() else "cpu"))
        results = self._model(frame, verbose=False, conf=conf, imgsz=imgsz,
                              device=_dev, max_det=max_det, classes=classes)
        out = []
        r = results[0]
        b = getattr(r, "boxes", None)
        if b is not None and len(b) > 0:
            xyxy = b.xyxy.cpu().numpy()
            clss = b.cls.cpu().numpy().astype(int)
            confs = b.conf.cpu().numpy()
            for bb, cid, cf in zip(xyxy, clss, confs):
                out.append((int(cid), float(cf), float(bb[0]), float(bb[1]),
                            float(bb[2]), float(bb[3])))
        return out

    def _filter_same_level(self, self_box, monsters):
        """同层判定：怪物的框只要和玩家「头顶 ~ 脚下」这条竖带沾到，就算同一平台。

        比起"中心点距离"更符合直觉：站在同一层的高个怪，脚底和玩家齐平，但中心可能
        高出一大截，用中心距离会被误杀；反过来上下层的怪，框根本碰不到这条带子。
        """
        _, ay1, _, ah = self_box
        a_top = float(ay1)
        a_bot = float(ay1) + float(ah)
        m = float(self.cfg.get("yolo_level_margin", 14))
        out = []
        for it in monsters:
            _, _, y, _, h = it
            m_top = float(y)
            m_bot = float(y) + float(h)
            if m_bot >= a_top - m and m_top <= a_bot + m:
                out.append(it)
        return out

    # ---------- 热重载 ----------
    def reload(self, config=None):
        """配置变化时热重载；分辨率/性能档位变化必须立即重新选择后端与 ONNX 版本。"""
        self.reset_overlap()
        old_path = self.model_path
        with self._lock:
            if config is not None:
                self.cfg = dict(config)
            # ★ 记住"用户真正请求的档位"：auto 自适应降档会改 self.cfg 里的值，
            #   如果这里不单独记住，降到 medium 后就会被误判成"用户手动选了 medium"，
            #   于是停在 medium 不再继续降（实测踩过这个坑）。
            self._requested_profile = str(
                self.cfg.get("yolo_performance_profile", "auto") or "auto").lower()
            self._legacy_model_path = str(self.cfg.get("_resolved_model_path") or self._legacy_model_path)
            self.cw_model_path = _configured_cw_onnx(self.cfg)
            new_path = str(self.cw_model_path or self._legacy_model_path)
            self.model_path = new_path
            self._runtime_scaleup = bool(self.cfg.get("yolo_scaleup", False))
            self._model = None
            self._drop_session()
            self._in_name = None
            self.loaded = False
            self.available = False
            self._grouped_mob_model = False
            self.separates_pets = False
            self.minimap_id = self.minimap_box = None
            self._preview_monsters = None
            self.dying_detections = ()
            self.load_error = ""
            self._onnx_override = None
        self._check_availability()
        if new_path != old_path:
            self.log(f"🔄 YOLO 模型切换：{Path(new_path).name}")
        else:
            self._dbg("🔄 YOLO 性能档位/后端已重新选择")
