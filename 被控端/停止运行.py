# -*- coding: utf-8 -*-
"""停止运行.py — 双击就停掉被控端（打包后叫「StopInput.exe」）。

为什么单独做一个：
    被控端打包后是**无窗口后台进程**，普通用户不会去任务管理器里杀它，
    所以给一个"点一下就停"的小程序。

它做两件事，按顺序：
    1. 读 PID 文件（%TEMP%\\MapleAssistantAgent\\agent.pid），把那个 PID 干掉；
    2. **一次** PowerShell 把所有残留实例找出来（源码方式的 agent.py 进程 +
       打包方式的 InputHost.exe 等）并一起杀掉。

★ 为什么强调"一次"和 CREATE_NO_WINDOW（用户反馈：点停止会闪出好多个蓝色窗口）：
    这个 EXE 编译时是 --windows-disable-console（自己没控制台），
    所以它每启动一个控制台子进程（powershell.exe / taskkill.exe），
    Windows 就会**新开一个控制台窗口** —— 屏幕上就是好几个蓝色窗口闪过。
    修法两条：
      · 所有子进程都加 CREATE_NO_WINDOW(0x08000000)：完全不出窗口；
      · 把原来"N 个进程名各查一次"合并成一次 PowerShell 调用，子进程数量也降下来。

刻意不 import agent.py：那会把整个被控端都拖进来，包又大又慢，
而且这里根本不需要它的功能。
"""
import ctypes
import os
import subprocess
import sys
import tempfile

# 打包后的 EXE 名（新版叫 InputHost，旧名字也一起扫，免得停不掉老版本）
APP_NAMES = ["InputHost", "被控端", "MapleAssistAgent", "agent"]
PID_FILE = "agent.pid"
AGENT_EXE_HINT = "InputHost.exe"

# ★ 关键：不让子进程弹控制台窗口（否则每调一次 powershell/taskkill 就闪一个蓝窗口）
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _pid_dir():
    """PID 文件目录：和被控端保持一致 —— %TEMP%\\MapleAssistantAgent\\。

    （以前放 exe 旁边，现在为了让发布目录保持只有 3 个文件，挪到临时目录了。）
    """
    try:
        d = os.path.join(tempfile.gettempdir(), "MapleAssistantAgent")
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        return app_dir()


def app_dir():
    """自己的工作目录（打包后 = EXE 所在目录）。"""
    try:
        if getattr(sys, "frozen", False) or ("__compiled__" in globals()):
            return os.path.dirname(os.path.abspath(sys.argv[0] or sys.executable))
    except Exception:
        pass
    return os.path.dirname(os.path.abspath(__file__))


def _run(cmd, timeout=20):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              creationflags=_NO_WINDOW)
    except Exception:
        return None


def _taskkill(pid):
    r = _run(["taskkill", "/PID", str(pid), "/F"])
    return bool(r is not None and r.returncode == 0)


def _pids_by_powershell(script):
    r = _run(["powershell", "-NoProfile", "-Command", script])
    out = []
    if r is not None:
        for line in (r.stdout or "").split():
            line = line.strip()
            if line.isdigit():
                out.append(int(line))
    return out


def stop_all():
    killed = []
    me = os.getpid()

    # 1) PID 文件（新位置 + 老位置都找一下）—— 静默 taskkill，不弹窗口
    for pid_path in (os.path.join(_pid_dir(), PID_FILE),
                     os.path.join(app_dir(), PID_FILE)):
        try:
            if not os.path.exists(pid_path):
                continue
            with open(pid_path, encoding="utf-8") as f:
                pid = int(f.read().strip())
            if pid and pid != me and pid not in killed and _taskkill(pid):
                killed.append(pid)
            os.remove(pid_path)
        except Exception:
            pass

    # 2) 一次 PowerShell 把两类残留都收掉：
    #    · 源码方式跑的（命令行含 agent.py 的 python/pythonw）
    #    · 打包方式跑的（进程名是 APP_NAMES 里任意一个）
    #    找到就一起 Stop-Process，并把我自己的 PID 排除掉。
    names = ",".join("'%s'" % n for n in APP_NAMES)
    script = (
        "$ids = @();"
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" "
        "| Where-Object { $_.CommandLine -like '*agent.py*' } "
        "| ForEach-Object { $ids += [int]$_.ProcessId };"
        "Get-Process -Name %s -ErrorAction SilentlyContinue "
        "| ForEach-Object { $ids += [int]$_.Id };"
        "$ids = $ids | Sort-Object -Unique | Where-Object { $_ -ne %d };"
        "foreach ($p in $ids) { "
        "  try { Stop-Process -Id $p -Force -ErrorAction Stop; Write-Output $p } catch {} }"
        % (names, me)
    )
    for p in _pids_by_powershell(script):
        if p != me and p not in killed:
            killed.append(p)

    return killed


def _say(title, text):
    """弹个小对话框，双击运行也能看到结果。"""
    try:
        ctypes.windll.user32.MessageBoxW(None, str(text), str(title), 0x40)
    except Exception:
        try:
            print("%s: %s" % (title, text))
        except Exception:
            pass


def main():
    killed = stop_all()
    if killed:
        _say("已停止",
             "已停止 %d 个后台实例。\n\nPID: %s\n\n要再启动，双击「%s」。"
             % (len(killed), ", ".join(str(k) for k in killed), AGENT_EXE_HINT))
        return 0
    _say("没有在运行",
         "没找到正在运行的实例。\n\n它可能本来就没启动，或者已经被停掉了。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
