# -*- coding: utf-8 -*-
"""局域网里找 VNC 服务端（默认扫 5900 端口）。给「自动发现」按钮用。

★ 2026-10-21（用户要求：很多用户不会用 VNC，别让他们手填 IP）：
  在**本机网卡所在的 /24 网段**里并发探测 5900 端口，谁开了就列出来。
  · 只发 TCP 连接，不做任何认证，不碰对方数据；
  · 默认 64 线程、0.35 秒超时，整个扫描 1~3 秒；
  · 同时把"本机 IP / 网段"返回去，界面上能说清楚扫的是哪一段。
"""
import socket
import threading
import time


def _local_ipv4():
    """本机在用的 IPv4（取默认路由那个；失败就退回 gethostbyname）。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return ""


def _all_ipv4():
    """本机所有 IPv4（可能有多张网卡：有线 + 无线）。"""
    out = []
    try:
        import subprocess
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-NetIPAddress -AddressFamily IPv4 | "
                            "Where-Object {$_.IPAddress -notlike '127.*' -and "
                            "$_.IPAddress -notlike '169.254.*'}).IPAddress"],
                           capture_output=True, text=True, timeout=8,
                           creationflags=0x08000000)
        for line in (r.stdout or "").splitlines():
            ip = line.strip()
            if ip and ip.count(".") == 3 and not ip.startswith("127."):
                out.append(ip)
    except Exception:
        pass
    try:
        ip = _local_ipv4()
        if ip and ip not in out and not ip.startswith("127."):
            out.append(ip)
    except Exception:
        pass
    return out


def _probe(ip, port, timeout):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            if s.connect_ex((ip, port)) == 0:
                return ip
        finally:
            s.close()
    except Exception:
        pass
    return None


def scan_vnc(port=5900, timeout=0.35, workers=64, subnets=None, max_seconds=12.0,
             skip_local=True):
    """扫局域网里的 VNC 服务端。

    返回 dict：
      {"ok": bool, "subnets": ["192.168.5"], "local_ips": [...],
       "hosts": ["192.168.5.10", ...], "error": "", "elapsed": 1.2}
    """
    t0 = time.time()
    res = {"ok": False, "subnets": [], "local_ips": [], "hosts": [], "error": ""}
    try:
        locals_ = _all_ipv4()
        res["local_ips"] = locals_
        nets = []
        if subnets:
            nets = [str(s).strip() for s in subnets if str(s).strip()]
        else:
            for ip in locals_:
                nets.append(ip.rsplit(".", 1)[0])
        nets = sorted(set(n for n in nets if n))
        res["subnets"] = nets
        if not nets:
            res["error"] = "没找到本机的局域网地址（网络没连上？）"
            return res

        targets = []
        for net in nets:
            for host in range(1, 255):
                targets.append("%s.%d" % (net, host))
        # 先把本机跳过（127/本机 IP 不算）
        if skip_local:
            targets = [t for t in targets if t not in locals_]

        found = []
        lock = threading.Lock()
        idx = [0]

        def _worker():
            while True:
                with lock:
                    if idx[0] >= len(targets):
                        return
                    ip = targets[idx[0]]
                    idx[0] += 1
                if time.time() - t0 > max_seconds:
                    return
                hit = _probe(ip, port, timeout)
                if hit:
                    with lock:
                        found.append(hit)

        ths = [threading.Thread(target=_worker, daemon=True) for _ in range(max(1, int(workers)))]
        for t in ths:
            t.start()
        for t in ths:
            t.join(max_seconds + 2.0)

        # 按网段内顺序排一下，看着舒服
        def _key(ip):
            try:
                return tuple(int(x) for x in ip.split("."))
            except Exception:
                return (999, 999, 999, 999)
        res["hosts"] = sorted(set(found), key=_key)
        res["ok"] = True
    except Exception as e:
        res["error"] = repr(e)
    res["elapsed"] = round(time.time() - t0, 2)
    return res


if __name__ == "__main__":
    import json
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5900
    print(json.dumps(scan_vnc(port=port), ensure_ascii=False, indent=2))