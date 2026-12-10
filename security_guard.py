# -*- coding: utf-8 -*-
"""security_guard.py — 运行时防护（反调试 / 反篡改 / 运行位置约束）。

★ 为什么会有这个文件（2026-10-17 防护自测结论）
---------------------------------------------------------------
1. **外层 exe 不是加密，是 zstd 压缩。**
   Halcyon.exe 里的 204 MB 载荷可以用一次 zstd 解压直接还原（实测：解出
   454160831 字节，头 16 字节就是 "ceshi_latest.dll" 的 UTF-16 文件名 + MZ 头）。
   也就是说 Nuitka --onefile 的"壳"**不提供任何机密性**，任何人都能在不运行程序的
   前提下把整份代码抠出来。这事在 Python 层修不了，只能换打包方式（见交接文档）。

2. **真正在运行期暴露的是解压目录**：%LOCALAPPDATA%\\Halcyon\\rt\\<PID>\\ 下
   ceshi_latest.dll / python310.dll / 各 .pyd 都是明文，运行期间一直在盘上。
   （模型 .onnx.dat 已经是加密的，那块没问题。）

3. **原先没有任何反调试**：IsDebuggerPresent / CheckRemoteDebuggerPresent /
   NtQueryInformationProcess / 硬件断点 / PEB 标志，一个都没查。

4. **原先没有完整性校验**：把 rt 目录里的 dll 改掉，程序照跑。

本模块补 3 和 4，并给 2 加两道约束（运行位置 + 目录 ACL）。

设计原则（★ 别改坏）
---------------------------------------------------------------
* **默认 fail-open**：policy=warn 只写日志，绝不打断正常使用。
  只有 policy=strict 才会拒绝启动；而**周期性检查永远只报告，不阻断**
  （挂机中途踢掉用户比漏洞本身更糟）。
* **零性能影响**：启动只跑一次；周期检查最快 60 秒一次，且测谎期间跳过。
* **只碰自己**：只读本进程 / 本程序自己的解压目录，绝不碰游戏进程。
* **绝不抛异常出去**：任何失败都吞掉并记为 unknown，防护模块自己不能把主程序搞崩。

怎么切策略
---------------------------------------------------------------
优先级：环境变量 MAPLE_GUARD > config.json 的 guard_policy > 默认 warn
    off    = 全关（诊断用）
    warn   = 只记日志（默认，客户机上安全）
    strict = 启动时发现高危项就拒绝运行

ACL 收紧（可选，默认关）：环境变量 MAPLE_GUARD_ACL=1 才动解压目录权限。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import sys
import threading
import time

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
POLICY_OFF = "off"
POLICY_WARN = "warn"
POLICY_STRICT = "strict"
_VALID_POLICIES = (POLICY_OFF, POLICY_WARN, POLICY_STRICT)
DEFAULT_POLICY = POLICY_WARN

MANIFEST_NAME = "guard.dat"          # 构建期生成的加密完整性清单
_RT_DIR_NAME = "Halcyon"             # 与 ceshi_latest.RT_DIR_NAME 保持一致
_RT_SUBDIR = "rt"                    # 与 ceshi_latest.RT_SUBDIR 保持一致

# 必须校验完整性的关键文件（按后缀/名字匹配解压目录里的文件）
_CRITICAL_SUFFIXES = (".dll", ".pyd")
# 这些 dll 是系统/第三方运行库，被换掉一样致命，但体积大，清单里保留即可
_CRITICAL_MIN_BYTES = 4096

# ★ 2026-10-17：core 模式挑选规则 —— 只看解压目录**根目录**按名字匹配。
#   **构建期生成清单用的是同一份**（make_integrity_manifest.py 调本模块的
#   collect_critical_files(mode="core")），所以两边永远不会漂。
CORE_PATTERNS = (
    "ceshi_latest.dll",      # 主模块（Nuitka 编译产物）—— 最该盯的就是它
    "python3*.dll",
    "python3*.pyd",
    "vcruntime*.dll",
    "msvcp*.dll",
    "libffi*.dll",
    "*.pyd",                 # 根目录的内置扩展（select/unicodedata/...）
)

# 已知调试器窗口标题/类名（命中即可疑；查不到不算安全，只是少一条线索）
_DEBUG_WINDOW_NAMES = (
    "x64dbg", "x32dbg", "ollydbg", "windbg", "ida", "ida64", "idaq", "idaq64",
    "ghidra", "Process Hacker", "procexp", "Scylla", "Cheat Engine",
    "Immunity Debugger", "dnSpy", "HxD",
)

# CONTEXT（x64）里调试寄存器的偏移，见 winnt.h
_CTX_DEBUG_FLAGS = 0x00100000 | 0x00000010      # CONTEXT_AMD64 | CONTEXT_DEBUG_REGISTERS
_CTX_SIZE_X64 = 0x4D0
_DR0_OFF, _DR7_OFF = 0x48, 0x70


class SecurityBlocked(RuntimeError):
    """strict 策略下发现高危项时抛出（只有启动期会抛）。"""


# ---------------------------------------------------------------------------
# 策略解析
# ---------------------------------------------------------------------------
def _env_policy():
    try:
        v = (os.environ.get("MAPLE_GUARD") or "").strip().lower()
        return v if v in _VALID_POLICIES else None
    except Exception:
        return None


def _config_policy(app_dir):
    """从 config.json 读 guard_policy（只读，不改配置、不做迁移）。"""
    if not app_dir:
        return None
    try:
        p = os.path.join(app_dir, "config.json")
        if not os.path.isfile(p):
            return None
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        v = str(data.get("guard_policy", "")).strip().lower()
        return v if v in _VALID_POLICIES else None
    except Exception:
        return None


def resolve_policy(app_dir=None, explicit=None):
    if explicit in _VALID_POLICIES:
        return explicit
    return _env_policy() or _config_policy(app_dir) or DEFAULT_POLICY


# ---------------------------------------------------------------------------
# 反调试 / 反分析
# ---------------------------------------------------------------------------
def _k32():
    return ctypes.WinDLL("kernel32", use_last_error=True)


def _ntdll():
    return ctypes.WinDLL("ntdll", use_last_error=True)


def check_is_debugger_present():
    try:
        return bool(_k32().IsDebuggerPresent())
    except Exception:
        return None


def check_remote_debugger():
    try:
        k32 = _k32()
        flag = wt.BOOL(0)
        h = k32.GetCurrentProcess()
        ok = k32.CheckRemoteDebuggerPresent(wt.HANDLE(h), ctypes.byref(flag))
        if not ok:
            return None
        return bool(flag.value)
    except Exception:
        return None


def _nt_query_process(info_class, size):
    """调 NtQueryInformationProcess，返回原始字节；失败返回 None。"""
    try:
        ntdll = _ntdll()
        buf = ctypes.create_string_buffer(size)
        ret = wt.ULONG(0)
        h = _k32().GetCurrentProcess()
        status = ntdll.NtQueryInformationProcess(
            wt.HANDLE(h), wt.ULONG(info_class), buf, wt.ULONG(size), ctypes.byref(ret)
        )
        if status != 0:
            return None
        return buf.raw
    except Exception:
        return None


def check_debug_port():
    """ProcessDebugPort(7)：非 0 表示有调试端口。"""
    raw = _nt_query_process(7, ctypes.sizeof(ctypes.c_void_p))
    if raw is None:
        return None
    return int.from_bytes(raw[: ctypes.sizeof(ctypes.c_void_p)], "little") != 0


def check_debug_flags():
    """ProcessDebugFlags(0x1f)：0 表示正在被调试（语义是反的）。"""
    raw = _nt_query_process(0x1F, 4)
    if raw is None:
        return None
    return int.from_bytes(raw[:4], "little") == 0


def check_debug_object_handle():
    """ProcessDebugObjectHandle(0x1e)：能拿到句柄说明有调试对象。"""
    raw = _nt_query_process(0x1E, ctypes.sizeof(ctypes.c_void_p))
    if raw is None:
        return None
    return int.from_bytes(raw[: ctypes.sizeof(ctypes.c_void_p)], "little") != 0


def _read_peb_fields():
    """读 PEB 的 BeingDebugged 和 NtGlobalFlag；失败返回 (None, None)。

    ProcessBasicInformation(0) 返回的结构里第 2 个指针是 PebBaseAddress
    （x64: 0=ExitStatus(4)+pad, 8=PebBaseAddress）。这里直接按指针数组读。
    """
    try:
        k32 = _k32()
        # PROCESS_BASIC_INFORMATION: ExitStatus(4+4pad) PebBaseAddress(8) ...
        raw = _nt_query_process(0, 48)
        if raw is None:
            return None, None
        peb_addr = int.from_bytes(raw[8:16], "little")
        if not peb_addr:
            return None, None
        buf = ctypes.create_string_buffer(0x200)
        read = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(
            wt.HANDLE(k32.GetCurrentProcess()), ctypes.c_void_p(peb_addr),
            buf, ctypes.c_size_t(0x200), ctypes.byref(read),
        )
        if not ok:
            return None, None
        being_debugged = bool(buf.raw[0x02])
        # x64 上 NtGlobalFlag 在 PEB+0xBC
        nt_global_flag = int.from_bytes(buf.raw[0xBC:0xC0], "little")
        return being_debugged, nt_global_flag
    except Exception:
        return None, None


def check_peb():
    """返回 (being_debugged, heap_flag_suspicious)。"""
    bd, ngf = _read_peb_fields()
    heap_suspicious = None
    if isinstance(ngf, int):
        # FLG_HEAP_ENABLE_TAIL_CHECK(0x10) | FREE_CHECK(0x20) | VALIDATE_PARAMETERS(0x40)
        heap_suspicious = bool(ngf & 0x70)
    return bd, heap_suspicious


def check_hardware_breakpoints():
    """GetThreadContext 读 Dr0..Dr3，配合 Dr7 的启用位判断是否有硬件断点。"""
    try:
        k32 = _k32()
        buf = ctypes.create_string_buffer(_CTX_SIZE_X64)
        # ContextFlags 在偏移 0x30
        ctypes.memmove(ctypes.byref(buf, 0x30), ctypes.byref(wt.DWORD(_CTX_DEBUG_FLAGS)), 4)
        h = k32.GetCurrentThread()
        if not k32.GetThreadContext(wt.HANDLE(h), buf):
            return None
        dr = [int.from_bytes(buf.raw[o:o + 8], "little") for o in (_DR0_OFF, 0x50, 0x58, 0x60)]
        dr7 = int.from_bytes(buf.raw[_DR7_OFF:_DR7_OFF + 8], "little")
        enabled = [(i, v) for i, v in enumerate(dr) if v]
        # Dr7 低 8 位的 L/G 位，每两位一个寄存器
        if enabled and dr7:
            return True
        return bool(False)
    except Exception:
        return None


def check_debug_windows():
    """扫已知调试器窗口。查不到返回 None（不等于安全）。"""
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.FindWindowW.restype = wt.HWND
        for name in _DEBUG_WINDOW_NAMES:
            try:
                if u32.FindWindowW(None, name):
                    return name
                if u32.FindWindowW(name, None):
                    return name
            except Exception:
                continue
        return None
    except Exception:
        return None


def check_timing(threshold_ms=1500.0):
    """固定工作量计时。阈值故意放得很宽（1.5 秒），避免慢机器误报。"""
    try:
        t0 = time.perf_counter()
        h = hashlib.sha256()
        for _ in range(20000):
            h.update(b"maple-guard-timing")
        _ = h.hexdigest()
        dt = (time.perf_counter() - t0) * 1000.0
        return dt > threshold_ms, dt
    except Exception:
        return None, 0.0


def anti_debug_findings():
    """跑一遍全部反调试检查，返回 findings 列表。"""
    found = []

    def _add(cid, sev, detail):
        found.append({"id": cid, "severity": sev, "detail": detail})

    v = check_is_debugger_present()
    if v:
        _add("debug.is_debugger_present", "high", "IsDebuggerPresent=True")

    v = check_remote_debugger()
    if v:
        _add("debug.remote", "high", "CheckRemoteDebuggerPresent=True")

    v = check_debug_port()
    if v:
        _add("debug.port", "high", "ProcessDebugPort 非 0")

    v = check_debug_flags()
    if v:
        _add("debug.flags", "high", "ProcessDebugFlags=0（被调试语义）")

    v = check_debug_object_handle()
    if v:
        _add("debug.object", "high", "ProcessDebugObjectHandle 非 0")

    bd, heap_susp = check_peb()
    if bd:
        _add("debug.peb", "high", "PEB.BeingDebugged=1")
    if heap_susp:
        _add("debug.ntglobalflag", "medium", "PEB.NtGlobalFlag 命中堆调试位 0x70")

    v = check_hardware_breakpoints()
    if v:
        _add("debug.hwbp", "high", "调试寄存器 Dr0..Dr3 有启用值")

    v = check_debug_windows()
    if v:
        _add("debug.window", "medium", "发现调试/逆向工具窗口: %s" % v)

    slow, dt = check_timing()
    if slow:
        _add("debug.timing", "low", "固定工作量耗时异常 %.0f ms（可能被单步/断点拖慢）" % dt)

    return found


# ---------------------------------------------------------------------------
# 运行位置约束（防止"把 rt 目录整个拷走再跑"）
# ---------------------------------------------------------------------------
def is_packaged():
    """当前是不是打包版（Nuitka 不设 sys.frozen，用 __compiled__）。

    ★ 用途：区分"源码运行"和"客户手里的 exe"。
      源码运行没有 guard.dat 是正常的，不该报"缺清单"刷屏。
    """
    try:
        return ("__compiled__" in globals()) or bool(getattr(sys, "frozen", False))
    except Exception:
        return False


def runtime_root():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or ""
    if not base:
        return None
    return os.path.join(base, _RT_DIR_NAME, _RT_SUBDIR)


def expected_runtime_dir(pid=None):
    root = runtime_root()
    if not root:
        return None
    return os.path.join(root, str(pid if pid is not None else os.getpid()))


def _ppid():
    try:
        return os.getppid()
    except Exception:
        return None


def check_runtime_location(base_dir):
    """打包版必须从 %LOCALAPPDATA%\\Halcyon\\rt\\<某个PID>\\ 里跑。

    ★ 实测踩过的坑（2026-10-17，差点写出假阳性）：
      Nuitka onefile 的**引导进程**先解压到 rt\\<引导进程 PID>，再把真正的程序
      spawn 成**子进程**运行。所以运行期拿到的 os.getpid() 是子进程 PID，
      而目录名是**父进程（引导进程）PID** —— 两者不同！
      （实测：引导进程 2952 建的 rt\\2952，真正跑代码的是子进程 6712。）

    所以判定规则不能只认自己 PID，改成：
      · 必须是 rt 根目录的**直接子目录**
      · 目录名必须是纯数字（PID 形态）
    自己 PID / 父 PID 只作为诊断信息打印，不参与判定。

    源码运行（未打包）直接放行。
    返回 None = 通过/不适用，否则返回说明字符串。
    """
    try:
        packed = is_packaged()
        if not packed:
            return None
        root = runtime_root()
        if not root:
            return None
        got = os.path.abspath(base_dir or "")
        if not got:
            return None
        root = os.path.abspath(root)
        parent = os.path.dirname(got)
        name = os.path.basename(got)
        if os.path.normcase(parent) == os.path.normcase(root) and name.isdigit():
            return None
        _p = _ppid()
        return ("解压目录不是预期的 %s\\<PID>（实际 %s；本进程 pid=%s 父 pid=%s）"
                % (root, got, os.getpid(), _p if _p is not None else "?"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 完整性校验（对照构建期生成的加密清单 guard.dat）
# ---------------------------------------------------------------------------
def _model_crypt():
    """复用项目的模型加密（SHAKE-128 + BLAKE2b MAC），不引第三方库。"""
    try:
        from vision_module import model_crypt as mc
        return mc
    except Exception:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from vision_module import model_crypt as mc
            return mc
        except Exception:
            return None


def manifest_path(base_dir):
    return os.path.join(base_dir or "", MANIFEST_NAME)


def load_manifest(base_dir):
    """读并解密清单；没有/解不开返回 None（不报错）。

    ★★ 2026-10-17（方案 A）：清单**固定用 manifest_key()（内置密钥）**解密，
      绝不能用 current_key()。清单是构建期用内置密钥加密的；
      一旦服务器下发了模型密钥，current_key() 就会变成服务器密钥，
      拿它去解清单必然 MAC 不过 -> 完整性校验静默失效。
      两个密钥各管一件事：模型密钥会变，清单密钥永远不变。
    """
    try:
        p = manifest_path(base_dir)
        if not os.path.isfile(p):
            return None
        with open(p, "rb") as f:
            blob = f.read()
        mc = _model_crypt()
        if mc is None:
            return None
        mk = getattr(mc, "manifest_key", None)
        plain = mc.decrypt_bytes(blob, key=(mk() if callable(mk) else None))
        if not plain:
            return None
        return json.loads(plain.decode("utf-8"))
    except Exception:
        return None


def _pe_volatile_ranges(fp):
    """返回 PE 文件里"每次构建都会变"的字段区间 [(偏移, 长度), ...]；非 PE 返回 []。

    ★★ 2026-10-17 实测（这是本项目完整性校验的关键）：
      Nuitka 用同一份源码**连着构建两次**，ceshi_latest.dll 有 6 个字节不同，
      全部落在这三个字段里：
        1. COFF 头 TimeDateStamp        （链接时间）
        2. 可选头 CheckSum              （链接器校验和）
        3. 导出目录(.edata) TimeDateStamp（导出表时间）
      除了这 6 个字节，5600 万字节**完全一致**。
      所以：把这三个字段清零再算哈希 -> 同一份源码的哈希稳定；
      而代码、数据、资源一个字节都不放过，照样能抓出真正的篡改。
      不这么做的话，**打进去的清单必然"自己报被改动"**（本次就踩了）。
    """
    out = []
    try:
        import struct
        fp.seek(0)
        dos = fp.read(0x40)
        if len(dos) < 0x40 or dos[:2] != b"MZ":
            return []
        e = struct.unpack_from("<I", dos, 0x3C)[0]
        if e <= 0 or e > 0x1000000:
            return []
        fp.seek(e)
        hdr = fp.read(24)
        if len(hdr) < 24 or hdr[:4] != b"PE\0\0":
            return []
        nsec = struct.unpack_from("<H", hdr, 6)[0]
        size_opt = struct.unpack_from("<H", hdr, 20)[0]
        out.append((e + 8, 4))                     # 1) COFF TimeDateStamp
        opt = e + 24
        fp.seek(opt)
        optb = fp.read(min(size_opt, 4096))
        if len(optb) < 68:
            return out
        magic = struct.unpack_from("<H", optb, 0)[0]
        if magic not in (0x10B, 0x20B):
            return out
        out.append((opt + 64, 4))                  # 2) CheckSum
        dd = 112 if magic == 0x20B else 96         # DataDirectory 起始
        if len(optb) < dd + 8:
            return out
        exp_rva, exp_size = struct.unpack_from("<II", optb, dd)
        if not exp_rva or exp_size < 8 or nsec <= 0 or nsec > 96:
            return out
        fp.seek(opt + size_opt)
        sect = fp.read(nsec * 40)
        for i in range(nsec):
            o = i * 40
            if len(sect) < o + 24:
                break
            vsize, vaddr, rsize, roff = struct.unpack_from("<IIII", sect, o + 8)
            span = max(vsize, rsize)
            if vaddr <= exp_rva < vaddr + span and roff:
                # 3) 导出目录里的 TimeDateStamp（结构第 2 个 DWORD）
                out.append((roff + (exp_rva - vaddr) + 4, 4))
                break
    except Exception:
        return []
    return out


def _sha256_file(path, chunk=1 << 20):
    """算文件摘要；对 .dll/.pyd 做 PE 规范化（见 _pe_volatile_ranges）。

    生成清单和校验清单**必须都走这里**，否则两边算出来的值不一样。
    """
    h = hashlib.sha256()
    is_pe = str(path).lower().endswith((".dll", ".pyd"))
    with open(path, "rb") as f:
        ranges = _pe_volatile_ranges(f) if is_pe else []
        f.seek(0)
        pos = 0
        while True:
            b = f.read(chunk)
            if not b:
                break
            if ranges:
                buf = bytearray(b)
                n = len(buf)
                for off, size in ranges:
                    s = max(off, pos)
                    t = min(off + size, pos + n)
                    for i in range(s, t):
                        buf[i - pos] = 0
                b = bytes(buf)
            h.update(b)
            pos += len(b)
    return h.hexdigest()


def collect_critical_files(base_dir, mode="core"):
    """列出解压目录里需要校验的文件（相对路径 -> 绝对路径）。

    ★ 2026-10-17：加了 mode，并且 core 规则是**构建期生成清单用的同一份**
      （make_integrity_manifest.py 直接调用本函数，单一来源）。
      以前这里永远是"整棵树所有 dll/pyd"，而生成端 core 只看根目录 27 个，
      于是运行时恒报"清单外 39 个" —— 报告永远不干净，等于把告警废掉了。

    mode="core"（默认）：只看根目录、按 CORE_PATTERNS 匹配（快，约 60 MB）
    mode="all" ：整棵树的 .dll/.pyd（最严，约 400 MB）
    """
    out = {}
    try:
        abs_root = os.path.abspath(base_dir)
        if str(mode).lower() == "all":
            for root, _dirs, files in os.walk(abs_root):
                for name in files:
                    if not name.lower().endswith(_CRITICAL_SUFFIXES):
                        continue
                    full = os.path.join(root, name)
                    try:
                        if os.path.getsize(full) < _CRITICAL_MIN_BYTES:
                            continue
                    except Exception:
                        continue
                    rel = os.path.relpath(full, abs_root).replace("\\", "/")
                    out[rel] = full
            return out
        import fnmatch
        for name in os.listdir(abs_root):
            full = os.path.join(abs_root, name)
            if not os.path.isfile(full):
                continue
            low = name.lower()
            if not low.endswith(_CRITICAL_SUFFIXES):
                continue
            if not any(fnmatch.fnmatch(low, pat) for pat in CORE_PATTERNS):
                continue
            try:
                if os.path.getsize(full) < _CRITICAL_MIN_BYTES:
                    continue
            except Exception:
                continue
            out[name.replace("\\", "/")] = full
    except Exception:
        pass
    return out


def verify_integrity(base_dir, log=None, max_report=8, manifest=None):
    """校验关键文件是否与清单一致。返回统计 dict。

    manifest 可选：传入已经解析好的清单 dict（构建期 --check 用），
    不传就按 base_dir 里的候选路径去找。

    ★ 2026-10-17 修：以前 --check 只能让 base_dir 里正好有 guard.dat，
      否则 "已校验=0 不一致=0" 会被上层判成"一致" —— **假通过**。
      现在把清单显式传进来，并且调用方要额外核对 checked 是否等于条目数。
    """
    res = {"checked": 0, "mismatch": 0, "missing": 0, "unlisted": 0,
           "manifest": False, "manifest_present": False, "manifest_broken": False,
           "samples": []}
    if manifest is not None:
        res["manifest_present"] = True
        man = manifest
    else:
        try:
            res["manifest_present"] = os.path.isfile(manifest_path(base_dir))
        except Exception:
            res["manifest_present"] = False
        man = load_manifest(base_dir)
    if not man or not isinstance(man.get("files"), dict):
        # ★ 2026-10-17 防御性改进：区分"没有清单"和"清单在但解不开"。
        #   后者几乎总是意味着 **加密清单用的密钥被改掉了**（例如把内置密钥
        #   删了、或换成服务器密钥），必须明确报出来，不能当成"没清单"糊过去 ——
        #   否则完整性校验会静默失效，而你以为它还开着。
        if res["manifest_present"]:
            res["manifest_broken"] = True
        return res
    res["manifest"] = True
    want = man["files"]
    have = collect_critical_files(base_dir)
    for rel, digest in want.items():
        p = have.get(rel) or os.path.join(base_dir, rel.replace("/", os.sep))
        if not os.path.isfile(p):
            res["missing"] += 1
            if len(res["samples"]) < max_report:
                res["samples"].append("缺失: %s" % rel)
            continue
        res["checked"] += 1
        try:
            got = _sha256_file(p)
        except Exception:
            continue
        if got.lower() != str(digest).lower():
            res["mismatch"] += 1
            if len(res["samples"]) < max_report:
                res["samples"].append("被改动: %s" % rel)
    # 清单外新增的同后缀文件也要知道（不算失败，只记录数量）
    res["unlisted"] = max(0, len(have) - len(want))
    return res


# ---------------------------------------------------------------------------
# 解压目录 ACL 收紧（可选，默认关）
# ---------------------------------------------------------------------------
def harden_acl(path, log=None):
    """只给当前用户 + SYSTEM + Administrators 完全控制，去掉继承。

    默认不启用（要 MAPLE_GUARD_ACL=1）。失败只记日志，不影响运行。
    """
    def _log(m):
        if callable(log):
            try:
                log(m)
            except Exception:
                pass

    if (os.environ.get("MAPLE_GUARD_ACL") or "").strip() != "1":
        return None
    if not path or not os.path.isdir(path):
        return None
    try:
        import subprocess
        user = "%s\\%s" % (os.environ.get("USERDOMAIN", "."), os.environ.get("USERNAME", ""))
        args = ["icacls", path, "/inheritance:r",
                "/grant:r", "%s:(OI)(CI)F" % user,
                "/grant:r", "SYSTEM:(OI)(CI)F",
                "/grant:r", "Administrators:(OI)(CI)F",
                "/T", "/Q", "/C"]
        r = subprocess.run(args, capture_output=True, timeout=30,
                           creationflags=0x08000000)      # CREATE_NO_WINDOW
        if r.returncode == 0:
            _log("[防护] 解压目录 ACL 已收紧（仅当前用户/SYSTEM/管理员）")
            return True
        _log("[防护] ACL 收紧返回码 %d（忽略）" % r.returncode)
    except Exception as e:
        _log("[防护] ACL 收紧失败（忽略）: %s" % e)
    return None


# ---------------------------------------------------------------------------
# 入口：启动自检 / 周期自检
# ---------------------------------------------------------------------------
_POLICY_NOTE = {
    POLICY_OFF: "防护已关闭（off）",
    POLICY_WARN: "防护=warn（只记录，不阻断）",
    POLICY_STRICT: "防护=strict（启动期高危项将拒绝运行）",
}


def build_report(base_dir=None, app_dir=None, policy=None, log=None, with_integrity=True):
    pol = resolve_policy(app_dir=app_dir, explicit=policy)
    rep = {"policy": pol, "findings": [], "checks": [], "integrity": None,
           "runtime_location": None, "blocked": False, "ts": time.time()}
    if pol == POLICY_OFF:
        return rep

    rep["checks"].append("anti_debug")
    rep["findings"].extend(anti_debug_findings())

    rep["checks"].append("runtime_location")
    loc = check_runtime_location(base_dir)
    if loc:
        rep["runtime_location"] = loc
        rep["findings"].append({"id": "layout.copied_tree", "severity": "high", "detail": loc})

    if with_integrity and base_dir:
        rep["checks"].append("integrity")
        res = verify_integrity(base_dir, log=log)
        rep["integrity"] = res
        if res.get("manifest"):
            for s in res.get("samples", []):
                rep["findings"].append({"id": "integrity.mismatch", "severity": "high", "detail": s})
        elif res.get("manifest_broken"):
            rep["findings"].append({
                "id": "integrity.manifest_broken", "severity": "medium",
                "detail": "完整性清单 %s 存在但解不开（多半是加密清单的密钥被改了）："
                          "完整性校验实际没有生效" % MANIFEST_NAME})
        elif is_packaged():
            # ★ 2026-10-17：只在**打包版**里才报"缺清单"。
            #   源码运行本来就没有 guard.dat（它是打包后才生成的、随包分发），
            #   在源码目录里报这条纯属噪音 —— 用户跑源码时会被它刷屏。
            rep["findings"].append({
                "id": "integrity.nomanifest", "severity": "low",
                "detail": "未找到完整性清单 %s（本包未生成或未打进包）" % MANIFEST_NAME})

    high = [f for f in rep["findings"] if f["severity"] == "high"]
    rep["blocked"] = (pol == POLICY_STRICT and bool(high))
    return rep


def format_report(rep, verbose=True):
    if not rep or rep.get("policy") == POLICY_OFF:
        return "[防护] %s" % _POLICY_NOTE[POLICY_OFF]
    lines = ["[防护] %s" % _POLICY_NOTE.get(rep["policy"], rep["policy"])]
    integ = rep.get("integrity") or {}
    if integ.get("manifest"):
        lines.append("[防护] 完整性: 校验 %d 个文件，改动 %d，缺失 %d，清单外 %d"
                     % (integ.get("checked", 0), integ.get("mismatch", 0),
                        integ.get("missing", 0), integ.get("unlisted", 0)))
    if rep.get("runtime_location"):
        lines.append("[防护] 运行位置异常: %s" % rep["runtime_location"])
    if verbose:
        for f in rep.get("findings", []):
            lines.append("[防护][%s] %s" % (f["severity"], f["detail"]))
    if not rep.get("findings"):
        lines.append("[防护] 未发现异常")
    return "\n".join(lines)


_THREAD = None
_STOP = threading.Event()


def guard_startup(base_dir=None, app_dir=None, policy=None, log=None):
    """启动自检。strict + 高危 -> 抛 SecurityBlocked；其它情况只返回报告。"""
    def _log(m):
        if callable(log):
            try:
                log(m)
            except Exception:
                pass

    try:
        rep = build_report(base_dir=base_dir, app_dir=app_dir, policy=policy, log=_log)
    except Exception as e:
        _log("[防护] 自检异常（忽略）: %s" % e)
        return None
    try:
        for line in format_report(rep).splitlines():
            _log(line)
    except Exception:
        pass
    try:
        harden_acl(base_dir, log=_log)
    except Exception:
        pass
    if rep.get("blocked"):
        raise SecurityBlocked("启动自检发现高危项（strict）：%s"
                              % "; ".join(f["detail"] for f in rep["findings"]
                                          if f["severity"] == "high"))
    return rep


def start_periodic_check(base_dir=None, log=None, interval=60.0, is_busy=None,
                         initial_findings=None):
    """低频复查。**只报告，永不阻断**；测谎期间跳过（用户红线）。

    initial_findings：把**启动自检已经报过**的项传进来，周期检查不会重复刷
    （否则源码运行时那条"缺清单"会每 60 秒出现一次）。
    """
    global _THREAD
    if (os.environ.get("MAPLE_GUARD") or "").strip().lower() == POLICY_OFF:
        return None
    if _THREAD is not None and _THREAD.is_alive():
        return _THREAD

    def _log(m):
        if callable(log):
            try:
                log(m)
            except Exception:
                pass

    def _loop():
        # ★ 2026-10-17：启动自检已经报过的项预先塞进 seen，
        #   免得周期检查把同一条再刷一遍（源码运行时的"缺清单"最明显）。
        seen = {(f.get("id"), f.get("detail")) for f in (initial_findings or [])}
        while not _STOP.wait(interval):
            try:
                if callable(is_busy) and is_busy():
                    continue
                rep = build_report(base_dir=base_dir, policy=None, log=None,
                                   with_integrity=True)
                for f in rep.get("findings", []):
                    key = (f["id"], f["detail"])
                    if key in seen:
                        continue
                    seen.add(key)
                    _log("[防护][周期] %s" % f["detail"])
            except Exception:
                continue

    try:
        _THREAD = threading.Thread(target=_loop, name="security-guard", daemon=True)
        _THREAD.start()
        _log("[防护] 周期自检已启动（间隔 %.0f 秒，测谎期间跳过）" % interval)
        return _THREAD
    except Exception:
        return None


def guard_shutdown():
    try:
        _STOP.set()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 自测：python -X utf8 security_guard.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("policy(默认)      =", resolve_policy())
    print("policy(env strict)=", resolve_policy(explicit="strict"))
    print("IsDebuggerPresent =", check_is_debugger_present())
    print("RemoteDebugger    =", check_remote_debugger())
    print("DebugPort         =", check_debug_port())
    print("DebugFlags        =", check_debug_flags())
    print("DebugObjectHandle =", check_debug_object_handle())
    print("PEB               =", check_peb())
    print("HW breakpoints    =", check_hardware_breakpoints())
    print("debug windows     =", check_debug_windows())
    print("timing slow,ms    =", check_timing())
    print("anti_debug_findings=", anti_debug_findings())
    print("expected rt dir   =", expected_runtime_dir())
    print("location check    =", check_runtime_location(os.path.dirname(os.path.abspath(__file__))))

    _here = os.path.dirname(os.path.abspath(__file__))
    man = load_manifest(_here)
    print("manifest loaded   =", bool(man), "(期望 None：源码目录没有 guard.dat)")
    rep = build_report(base_dir=_here, policy="warn")
    print("--- format_report ---")
    print(format_report(rep))
    print("blocked(warn)     =", rep["blocked"])
    rep2 = build_report(base_dir=_here, policy="strict")
    print("blocked(strict)   =", rep2["blocked"], "(无高危项时也应为 False)")
    print("SELFTEST DONE")
