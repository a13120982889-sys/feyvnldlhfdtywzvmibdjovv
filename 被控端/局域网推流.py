# -*- coding: utf-8 -*-
"""局域网推流（只推画面，不含任何键鼠/驱动代码）。

游戏机上跑这个程序：
    局域网推流.exe                       # 默认：窗口「冒险岛怀旧服」，端口 47654，60fps，q80
    局域网推流.exe --fps 30              # 降到 30fps（带宽大约减半）
    局域网推流.exe --window 冒险岛 --quality 70

脚本机（虚拟机）那边：
    画面来源 = 局域网推流，IP = 本机 IP，端口 = 这里显示的端口。

★ 2026-11-03：从 box_relay.py 里剥出来的纯推流版。
  原来的「盒子中继」还要加载 msdk.dll 转发键鼠盒子指令，现在那套不用了；
  这个程序只 import video_push（cv2 + numpy + mss + 可选 dxcam），
  **一行输入/驱动代码都没有**。
"""
import argparse
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# 必须和脚本机 input_driver/net_backend.py 里的 DEFAULT_LAN_TOKEN 一致
DEFAULT_TOKEN = os.environ.get("HALCYON_LAN_TOKEN", "").strip()
INFO_NAME = "端口IP.txt"


def exe_dir():
    """用户在资源管理器里看到的目录（端口IP.txt 写这里）。

    ★ Nuitka onefile 下 __file__ 指向临时解压目录、sys.argv[0] 才是原始 exe。
    """
    try:
        if "__compiled__" in globals() or getattr(sys, "frozen", False):
            return os.path.dirname(os.path.abspath(sys.argv[0]))
    except Exception:
        pass
    return HERE


def local_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips or ["127.0.0.1"]


def write_info(path, port, window, fps, quality):
    ips = local_ips()
    lines = [
        "======== 局域网推流 · 运行中 ========",
        "启动时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "本机 IP：%s" % " / ".join(ips),
        "画面端口：%d" % int(port),
        "抓屏窗口：%s" % (window or "整屏"),
        "目标帧率：%d fps（JPEG q%d）" % (int(fps), int(quality)),
        "配对码：不用填（脚本机那边也留空即可）",
        "",
        "---------- 脚本机那边怎么填 ----------",
        "1. 打开 Halcyon，进「双机」页。",
        "2. 画面来源选「局域网推流」。",
        "3. 游戏机 IP 填上面那个，端口填 %d，点「连接」。"
        % int(port),
        "",
        "---------- 退出 ----------",
        "关掉本窗口，或按 Ctrl+C。",
        "",
        "注意：",
        "· 游戏窗口标题要和「抓屏窗口」对得上（模糊匹配包含即可）；",
        "· 游戏最小化时抓不到画面，需要保持窗口可见；",
        "· 本程序不含任何键鼠转发功能，键鼠请用双头盒子或别的方式。",
    ]
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8-sig") as f:
            f.write("\n".join(lines))
        os.replace(tmp, path)
    except Exception as e:
        print("⚠️ 写 %s 失败：%r" % (path, e), flush=True)


def main():
    ap = argparse.ArgumentParser(description="局域网推流（只推画面）")
    ap.add_argument("--port", type=int, default=47654, help="推流端口（默认 47654）")
    ap.add_argument("--window", default="冒险岛怀旧服",
                    help="游戏窗口标题子串（默认「冒险岛怀旧服」；留空=整屏）")
    ap.add_argument("--fps", type=int, default=60, help="目标帧率（默认 60；30 可省一半带宽）")
    ap.add_argument("--quality", type=int, default=80, help="JPEG 质量（默认 80）")
    ap.add_argument("--scale", type=float, default=1.0, help="缩放（默认 1.0）")
    ap.add_argument("--monitor", type=int, default=1, help="整屏抓第几个显示器（默认 1）")
    ap.add_argument("--token", default="", help="配对码（留空=HALCYON_LAN_TOKEN 环境变量）")
    a = ap.parse_args()
    if not (str(a.token).strip() or DEFAULT_TOKEN):
        ap.error("请设置 --token 或 HALCYON_LAN_TOKEN")

    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import video_push
    except Exception as e:
        print("启动失败：缺少 video_push 依赖（cv2 / numpy / mss）：%r" % (e,), flush=True)
        input("按回车退出...")
        return 2

    def log(m):
        print(m, flush=True)

    video_push.set_log(log)
    pusher = video_push.ScreenPusher(
        int(a.port), 0.0, int(a.quality), float(a.scale), int(a.monitor),
        window=str(a.window or ""), token=(a.token or DEFAULT_TOKEN),
        target_fps=int(a.fps), min_fps=0,
    )
    try:
        pusher.start()
    except Exception as e:
        print("端口 %d 监听失败（被占用？）：%r" % (int(a.port), e), flush=True)
        input("按回车退出...")
        return 3

    info = os.path.join(exe_dir(), INFO_NAME)
    write_info(info, a.port, a.window, a.fps, a.quality)

    print("=" * 58, flush=True)
    print(" 局域网推流已启动", flush=True)
    print("   端口      : %d" % int(a.port), flush=True)
    print("   抓屏窗口  : %s" % (a.window or "整屏"), flush=True)
    print("   本机 IP   : %s" % " / ".join(local_ips()), flush=True)
    print("   目标帧率  : %d fps, JPEG q%d" % (int(a.fps), int(a.quality)), flush=True)
    print("   信息文件  : %s" % info, flush=True)
    print("   退出      : 关窗口 或 Ctrl+C", flush=True)
    print("=" * 58, flush=True)
    print("等脚本机连接中...（连上后每 5 秒打一行实测帧率）", flush=True)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在退出...", flush=True)
    finally:
        try:
            pusher.stop()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
