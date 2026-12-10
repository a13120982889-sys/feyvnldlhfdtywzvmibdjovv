# -*- coding: utf-8 -*-
"""网络后端：把按键/鼠标指令发给被控端 agent，由它在游戏机上用 Interception 执行。

这是双机方案的"脚本机那一半"。对 InputManager 来说它和本机 driver 后端
完全一样，主脚本一行都不用改。

三个必须做对的点
----------------
1. **心跳 + 重发**：agent 那边 1 秒收不到指令就会强制松开全部键（防止网络抖动
   导致人物一直朝一个方向跑）。所以这里每 200ms 发一次心跳，并且**周期性重发
   当前按住的键** —— 万一真的被 agent 超时松开了，300ms 内自动按回去，自愈。
2. **断线重连**：断了自动重连，重连成功后先发 RA（清掉 agent 那边的残留状态），
   再把本地认为按住的键重新按下去。
3. **不能本地兜底**：click / mouse_move_rel 在双机模式下**绝不能**落到本机通道
   （本机的系统按键已删除，本机只剩驱动）—— 那会在脚本机的桌面上乱点乱动，
   而不是在游戏机里。所以这里一律返回 True 表示"已接管"。

协议（纯文本行，TCP，开 TCP_NODELAY）
------------------------------------
    服务端->客户端:  HELLO <nonce>
    客户端->服务端:  AUTH <hmac_sha256_hex(token, nonce)>
    服务端->客户端:  OK
    之后:  KD <key> / KU <key> / TAP <key> / MM <dx> <dy> / RA / HB
           CLICKC <x> <y>     在游戏窗口客户区坐标 (x,y) 点一下
           PING <n> -> PONG <n>
"""
import hashlib
import hmac
import os
import queue
import select
import socket
import threading
import time

BEACON_PORT = 47660
BEACON_MAGIC = "MAPLEASSIST1"


def discover(timeout=1.5):
    """UDP 广播找局域网里的被控端，返回 [{"ip","port","name"}]。

    配对被控端时不用手抄 IP —— 被控端每秒广播一次，脚本机听一下就知道有哪些。
    广播里**不含配对码**，所以同网段别人只能看到"有台机器在"，连不上。
    """
    found = {}
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except Exception:
            pass
        s.bind(("", BEACON_PORT))
        s.settimeout(0.25)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                data, addr = s.recvfrom(512)
            except socket.timeout:
                continue
            except Exception:
                break
            p = data.decode("utf-8", "replace").strip().split()
            if len(p) < 4 or p[0] != BEACON_MAGIC:
                continue
            try:
                port = int(p[2])
            except Exception:
                continue
            # ★ 用 (IP, 端口) 做键，不能只用 IP。
            #   同一台机器上跑两个被控端（比如回归测试另起一个测试实例）
            #   时 IP 相同、端口不同，只用 IP 当键会把其中一个覆盖掉，
            #   于是"有时候能发现、有时候发现不了"，配对随机失败。
            found[(addr[0], port)] = {"ip": addr[0], "port": port,
                                      "name": " ".join(p[3:])}
    finally:
        try:
            s.close()
        except Exception:
            pass
    return list(found.values())


def describe_probe_result(line):
    """把探针收到的那行回话翻译成给用户看的中文原因。

    为什么要这么做：被控端连续失败 5 次会把本机 IP 临时封 5 分钟。
    以前客户端只会说"配对码不对或连不上"，用户于是拼命改配对码 ——
    实际上码是对的，只是被封了。把原因说清楚能省掉大量无效排查。
    """
    t = (line or "").strip()
    if t.startswith("BANNED"):
        sec = 0
        try:
            sec = int(float(t.split()[1]))
        except Exception:
            pass
        return ("被控端暂时封禁了本机（连续配对码错误触发），"
                "还要等约 %d 秒" % sec if sec else "被控端暂时封禁了本机")
    if t == "AUTHFAIL":
        return "配对码不对"
    if not t:
        return "对方没回话（被控端没在跑？端口被防火墙拦了？）"
    return "意外回话: %r" % t


# ★ 2026-10-18（用户要求：把配对码机制从主流程删掉）：
#   两边默认用**同一个HALCYON_LAN_TOKEN 环境变量**，用户只需要知道对方 IP。
#   · 脚本机：net_code 留空 -> 用这个
#   · 游戏机：box_relay.py 的 --token 留空 -> 用同一个字符串
#   · 想自定义：脚本机填 net_code、中继加 --token，两边一致即可
#   它只挡"随手扫端口"的人，不是强安全；跨公网请走隧道。
DEFAULT_LAN_TOKEN = os.environ.get("HALCYON_LAN_TOKEN", "").strip()


def _tok(code):
    """空配对码 -> HALCYON_LAN_TOKEN 环境变量。"""
    token = str(code or "").strip() or DEFAULT_LAN_TOKEN
    if not token:
        raise ValueError("请设置配对码或 HALCYON_LAN_TOKEN")
    return token


def probe(ip, port, code, timeout=1.2):
    """试一下这个地址能不能用给定配对码连上。"""
    code = _tok(code)
    s = None
    try:
        s = socket.create_connection((ip, int(port)), timeout=timeout)
        s.settimeout(timeout)
        f = s.makefile("rb")
        hello = f.readline().decode("ascii", "replace").strip()
        if not hello.startswith("HELLO "):
            return False
        if code:
            nonce = bytes.fromhex(hello.split()[1])
            sig = hmac.new(code.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
            s.sendall(("AUTH %s\n" % sig).encode())
            return f.readline().decode("ascii", "replace").strip() == "OK"
        return f.readline().decode("ascii", "replace").strip() == "OK"
    except Exception:
        return False
    finally:
        try:
            if s:
                s.close()
        except Exception:
            pass


def probe_verbose(ip, port, code, timeout=1.2):
    """跟 probe 一样，但返回 (是否成功, 失败原因中文)。

    UI 的"自动发现并连接"用这个，好在失败时明确写出是码错了还是被封了。
    """
    code = _tok(code)
    s = None
    try:
        s = socket.create_connection((ip, int(port)), timeout=timeout)
        s.settimeout(timeout)
        f = s.makefile("rb")
        hello = f.readline().decode("ascii", "replace").strip()
        if not hello.startswith("HELLO "):
            return False, describe_probe_result(hello)
        reply = ""
        if code:
            nonce = bytes.fromhex(hello.split()[1])
            sig = hmac.new(code.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
            s.sendall(("AUTH %s\n" % sig).encode())
            reply = f.readline().decode("ascii", "replace").strip()
        else:
            reply = f.readline().decode("ascii", "replace").strip()
        if reply == "OK":
            return True, ""
        return False, describe_probe_result(reply)
    except Exception as e:
        return False, "连不上（%s）" % e
    finally:
        try:
            if s:
                s.close()
        except Exception:
            pass


def auto_pair(code, hosts=None, timeout=1.5, log=None):
    """自动配对：先广播找，再把手工填的地址也试一遍，返回第一个能连上的。

    hosts 可以是 ["192.168.5.20", "192.168.5.20:47653"] —— 广播找不到时兜底。
    """
    say = log or (lambda s: None)
    cands = []
    disc = discover(timeout=timeout)
    if disc:
        say("发现 %d 台被控端: %s"
            % (len(disc), ", ".join("%s(%s:%d)" % (d["name"], d["ip"], d["port"]) for d in disc)))
    for d in disc:
        cands.append({"ip": d["ip"], "port": d["port"], "name": d["name"]})
    for h in (hosts or []):
        h = str(h).strip()
        if not h:
            continue
        ip, _, pt = h.partition(":")
        try:
            port = int(pt) if pt else 47653
        except Exception:
            port = 47653
        if not any(c["ip"] == ip and c["port"] == port for c in cands):
            cands.append({"ip": ip, "port": port, "name": "手填"})
    if not cands:
        say("没发现任何被控端（被控端在跑吗？同一局域网吗？防火墙？）")
        return None
    reasons = []
    for c in cands:
        say("试连 %s:%d …" % (c["ip"], c["port"]))
        ok, why = probe_verbose(c["ip"], c["port"], code)
        if ok:
            say("✅ 配对成功 -> %s:%d（%s）" % (c["ip"], c["port"], c["name"]))
            return c
        reasons.append("%s:%d %s" % (c["ip"], c["port"], why))
        # ★ 配对码不对就别再试别的候选了：被控端连续 5 次错误会封本机 5 分钟，
        #   拿同一个错码多试几个 = 多记几次错误，点两下就被封（用户实测）。
        _w = str(why or "")
        if ("配对码" in _w) or ("code" in _w.lower()) or ("auth" in _w.lower()):
            say("❌ 配对码不对，停止继续尝试（再试会把本机连封 5 分钟）")
            break
        say("   %s:%d %s" % (c["ip"], c["port"], why))
    # 把每条候选的具体原因带出去，界面能直接告诉用户到底哪儿不对
    say("所有候选都配不上：%s" % "；".join(reasons))
    return None


class NetBackend:
    name = "net"

    def __init__(self, host, port, token="", hb_interval=0.2, reassert=0.3,
                 connect_timeout=2.0, log=None):
        self.host = str(host)
        self.port = int(port)
        # 空配对码 -> HALCYON_LAN_TOKEN 环境变量（见 DEFAULT_LAN_TOKEN 的注释）
        self.token = _tok(token)
        self.hb_interval = float(hb_interval)
        self.reassert = float(reassert)
        self.connect_timeout = float(connect_timeout)
        self._log = log or (lambda s: None)

        self._sock = None
        self._connected = False
        self._lock = threading.Lock()
        self._down = set()              # 本端认为按住的键
        self._q = queue.Queue(maxsize=4000)
        self._stop = threading.Event()
        self._th = None
        self._last_ok = 0.0
        # ★ 2026-10-18：脚本机画面归一化后的尺寸（CLICKC 带过去，让中继按比例换算）
        self.frame_size = (1366, 768)
        self.stats = {"sent": 0, "dropped": 0, "reconnects": 0, "reasserts": 0,
                      "connected": False, "rtt_ms": None}

    # ---------------- 生命周期 ----------------
    def start(self):
        if self._th is None or not self._th.is_alive():
            self._th = threading.Thread(target=self._run, name="net-backend", daemon=True)
            self._th.start()

    def close(self):
        self._stop.set()
        try:
            if self._sock:
                self._sock.close()
        except Exception:
            pass
        t = self._th
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    # ---------------- InputManager 需要的接口 ----------------
    @property
    def available(self):
        # 一直"可用"：后台线程会自己重连。真正通没通看 connected()
        return True

    def connected(self):
        with self._lock:
            return self._connected

    def _put(self, line):
        try:
            self._q.put_nowait(line)
            return True
        except queue.Full:
            try:
                self._q.get_nowait()          # 丢最旧的，保证不阻塞主 tick
                self._q.put_nowait(line)
            except Exception:
                pass
            self.stats["dropped"] += 1
            return False

    def key_down(self, key):
        k = str(key).strip().lower()
        if not k:
            return False
        with self._lock:
            if k in self._down:
                return True
            self._down.add(k)
        self._put("KD " + k)
        return True

    def key_up(self, key):
        k = str(key).strip().lower()
        if not k:
            return False
        with self._lock:
            self._down.discard(k)
        self._put("KU " + k)
        return True

    def tap(self, key):
        k = str(key).strip().lower()
        if not k:
            return False
        # tap 不进 _down：agent 自己会 down+up。但脚本主流程里 KeyCtrl 是
        # "先 down、等一下再 up"，所以 tap 只在 human=False 时才会走到。
        self._put("TAP " + k)
        return True

    def mouse_move_rel(self, dx, dy):
        try:
            dx = int(dx); dy = int(dy)
        except Exception:
            return False
        if dx == 0 and dy == 0:
            return True
        self._put("MM %d %d" % (dx, dy))
        return True

    def click(self, hwnd, x, y):
        """在**游戏机**上点击游戏窗口里的 (x, y)（**帧坐标**，不是客户区像素）。

        ★ 2026-10-18（DPI 缩放 bug）：脚本机看到的画面是归一化过的（默认 1366x768），
          而被控机的窗口客户区是**物理像素** —— 100% 缩放时两者一样，125%/150%
          缩放时客户区更大。所以这里把帧尺寸一起发过去，由中继按比例换算，
          否则点击会按缩放比例偏出去（缩放越大偏得越多）。
        返回 True 表示"已接管"，InputManager 不要在本机做任何动作 ——
        双机模式下在本机点击是错的（会点脚本机的桌面）。
        """
        try:
            fw, fh = getattr(self, "frame_size", (0, 0)) or (0, 0)
            if fw and fh:
                self._put("CLICKC %d %d %d %d" % (int(x), int(y), int(fw), int(fh)))
            else:
                self._put("CLICKC %d %d" % (int(x), int(y)))
        except Exception:
            pass
        return True

    def release_all(self):
        with self._lock:
            self._down.clear()
        self._put("RA")
        return True

    def ping(self):
        """发一个 PING 测 RTT（返回序号；结果在 stats['rtt_ms']）。"""
        n = int(time.monotonic() * 1000) & 0x7FFFFFFF
        self._ping_at = time.monotonic()
        self._put("PING %d" % n)
        return n

    def query_rect(self, timeout=0.8):
        """问被控端要游戏窗口客户区的屏幕坐标 (l, t, w, h)；超时/没窗口返回 None。

        \u2605 2026-10-10\uff08\u7528\u6237\u8981\u6c42\uff09\uff1a\u91c7\u96c6\u5361\u62ff\u5230\u7684\u662f\u6574\u5c4f\u753b\u9762\uff0c\u800c\u6e38\u620f\u8dd1\u5728\u88ab\u63a7\u7aef\u90a3\u53f0\u673a\u5668\u4e0a \u2014\u2014
        \u811a\u672c\u673a\u81ea\u5df1\u770b\u4e0d\u5230\u90a3\u4e2a\u7a97\u53e3\uff0c\u6240\u4ee5\u5fc5\u987b\u95ee\u88ab\u63a7\u7aef\u8981\u4f4d\u7f6e\uff0c\u624d\u80fd\u628a\u91c7\u96c6\u5361\u753b\u9762\u88c1\u6210\u6e38\u620f\u7a97\u53e3\u3002
        """
        try:
            self.last_rect_t = 0.0
            self._put("RECT")
        except Exception:
            return None
        t0 = time.monotonic()
        while time.monotonic() - t0 < float(timeout):
            if float(getattr(self, "last_rect_t", 0.0)) >= t0:
                r = getattr(self, "last_rect", None)
                if r is None:
                    return None
                sc = getattr(self, "rect_screen", None)
                # 前 4 项永远是 (l,t,w,h)；有屏幕尺寸就再多带 2 项（裁切时按比例换算）
                if sc and len(sc) == 2 and sc[0] > 0 and sc[1] > 0:
                    return (r[0], r[1], r[2], r[3], sc[0], sc[1])
                return r
            time.sleep(0.02)
        return None

    @staticmethod
    def _read_line_blocking(sock, buf, timeout):
        """在阻塞 socket 上读一行，返回 (line, 剩余buf)。

        ★ 不要用 makefile：它会把后续回执一起预读走，_pump 的 recv 就再也看不到了
          （2026-10-18 回路实测：RECT 永远超时，就是这个原因）。
        """
        sock.settimeout(timeout)
        while b"\n" not in buf:
            d = sock.recv(4096)
            if not d:
                raise IOError("连接已被对方关闭（握手阶段）")
            buf += d
            if len(buf) > 8192:
                raise IOError("握手数据异常")
        line, buf = buf.split(b"\n", 1)
        return line.decode("ascii", "replace").strip(), buf

    # ---------------- 后台线程 ----------------
    def _run(self):
        while not self._stop.is_set():
            if not self._connected:
                if not self._connect():
                    self._stop.wait(0.5)
                    continue
            try:
                self._pump()
            except Exception as e:
                self._log("net backend 连接异常: %r" % e)
            self._teardown()
            if not self._stop.is_set():
                self._stop.wait(0.3)

    def _connect(self):
        try:
            s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        except Exception as e:
            self.stats["last_error"] = "连接失败 %r" % e
            return False
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(self.connect_timeout)
            # ★★ 2026-10-18（实测踩到）：这里原来用 s.makefile("rb") 读 HELLO/OK。
            #   makefile 内部会**预读一大块**，于是"握手 OK 之后紧跟着到来的回执"
            #   （比如刚连上就发的 RECT 回复）被它吞进自己的缓冲区，
            #   后面 _pump 用 sock.recv 永远读不到 —— 表现为 query_rect 一直超时。
            #   现在改成直接在 socket 上按行读，把没消费完的字节留在 _rbuf 里交给 _pump。
            _buf = b""
            hello, _buf = self._read_line_blocking(s, _buf, self.connect_timeout)
            if not hello.startswith("HELLO "):
                # 被控端封禁时第一句就是 "BANNED <秒>"，这里翻译成人话，
                # 否则用户只看到"握手失败: 'BANNED 297'"根本不知道发生了什么。
                raise IOError(describe_probe_result(hello))
            if self.token:
                nonce = bytes.fromhex(hello.split()[1])
                sig = hmac.new(self.token.encode("utf-8"), nonce, hashlib.sha256).hexdigest()
                s.sendall(("AUTH %s\n" % sig).encode())
                resp, _buf = self._read_line_blocking(s, _buf, self.connect_timeout)
                if resp != "OK":
                    raise IOError(describe_probe_result(resp))
            else:
                resp, _buf = self._read_line_blocking(s, _buf, self.connect_timeout)
                if resp != "OK":
                    raise IOError(describe_probe_result(resp))
            # ★ 评审 N-2：这里原来是 settimeout(0.05) —— 回执读取会**阻塞最多 50ms**，
            #   意思是"发完一批指令后，主循环要卡 50ms 才回来发下一批"，
            #   按键延迟最坏直接多 50ms；而报告建议的"把超时调到 0.2~0.5s"只会更糟。
            #   正确做法：套接字设为**非阻塞**，回执用 select 短轮询（默认 5ms），
            #   数据没到就立刻回发送循环 —— 既不会漏读回执（数据留在缓冲区），
            #   也不会把发送节拍拖住。
            s.setblocking(False)
            self._sock = s
            self._reader = s          # 只当"已连接"的标记用（读数据一律走 _sock）
            self._rbuf = _buf         # ★ 握手时预读到的回执留在这里，_pump 会接着解析
            self._connected = True
            self._last_ok = time.monotonic()
            self._last_hb = 0.0
            self._last_reassert = 0.0
            self.stats["connected"] = True
            self.stats["reconnects"] += 1
            self._log("已连上被控端 %s:%d" % (self.host, self.port))
            # 重连后：先让 agent 清干净，再把本地按住的键按回去
            self._send_line("RA")
            self._reassert(force=True)
            return True
        except Exception as e:
            self.stats["last_error"] = "握手失败 %r" % e
            try:
                s.close()
            except Exception:
                pass
            return False

    def _teardown(self):
        was = self._connected
        self._connected = False
        self.stats["connected"] = False
        try:
            if self._sock:
                self._sock.close()
        except Exception:
            pass
        self._sock = None
        self._reader = None
        # ★ 评审 C-3（断线期间的"输入风暴"）：断线后主循环还在不停入队按键指令，
        #   队列能攒到 maxsize=4000；重连成功的那一刻 _pump 每轮吐 200 条 + _reassert，
        #   于是被控端瞬间收到几千条 KD/KU/TAP/click —— 游戏端轻则镜头乱甩、重则被踢。
        #   断线即**清空积压**：这些指令对应的是几秒前的画面，重放没有任何意义；
        #   重连后 _reassert() 只发"当前按住的键"这一个状态快照，足够恢复到正确状态。
        _dropped = 0
        try:
            while True:
                self._q.get_nowait()
                _dropped += 1
        except queue.Empty:
            pass
        if _dropped:
            self.stats["dropped"] = self.stats.get("dropped", 0) + _dropped
            self._log("断开时已丢弃 %d 条积压指令（避免重连后输入风暴）" % _dropped)
        if was:
            self.stats["reconnects"] += 1
            self._log("与被控端断开，正在重连…")

    def _send_line(self, line):
        if not self._connected or self._sock is None:
            return False
        try:
            self._sock.sendall((line + "\n").encode("ascii", "replace"))
            self.stats["sent"] += 1
            return True
        except Exception:
            self._connected = False
            return False

    def _reassert(self, force=False):
        """把本地认为按住的键重发一遍（agent 超时松开后能自愈）。"""
        with self._lock:
            keys = list(self._down)
        if not keys:
            return
        for k in keys:
            self._send_line("KD " + k)
        self.stats["reasserts"] += 1

    def _pump(self):
        """一个连接的主循环：发队列 + 心跳 + 读回执。

        ★ 评审 C-3：单轮发送上限从 200 降到 _pump_batch（默认 64）。
          200 条/轮在网络抖动后会把积压一次性灌给被控端；64 条/轮、每轮 ~4ms，
          仍然有 1.5 万条/秒的吞吐（远超人手+脚本的实际按键速度），
          但不会出现"一秒钟几千条"的风暴。
        """
        _batch = int(getattr(self, "pump_batch", 64) or 64)
        while not self._stop.is_set() and self._connected:
            now = time.monotonic()
            # 1) 发队列里的指令
            sent_any = False
            for _ in range(max(1, _batch)):
                try:
                    line = self._q.get_nowait()
                except queue.Empty:
                    break
                if not self._send_line(line):
                    return
                sent_any = True
            # 2) 心跳
            if now - self._last_hb >= self.hb_interval:
                self._last_hb = now
                if not self._send_line("HB"):
                    return
            # 3) 周期性重发按住的键（自愈）
            if now - self._last_reassert >= self.reassert:
                self._last_reassert = now
                self._reassert()
            # 4) 读回执（select 短轮询：非阻塞 socket，最多等 read_poll 秒）
            if self._reader is not None:
                try:
                    _rp = float(getattr(self, "read_poll", 0.005) or 0.005)
                    _r, _, _ = select.select([self._sock], [], [], _rp)
                    if not _r:
                        pass                      # 没有回执：立刻回去发下一批
                    else:
                        d = self._sock.recv(512)
                        if d == b"":
                            return
                        self._rbuf += d
                        while b"\n" in self._rbuf:
                            line, self._rbuf = self._rbuf.split(b"\n", 1)
                            self._on_line(line.decode("ascii", "replace").strip())
                except socket.timeout:
                    pass
                except BlockingIOError:
                    pass
                except Exception:
                    return
            if not sent_any:
                time.sleep(0.004)

    def _on_line(self, line):
        if line.startswith("PONG"):
            t0 = getattr(self, "_ping_at", None)
            if t0:
                self.stats["rtt_ms"] = (time.monotonic() - t0) * 1000.0
        elif line.startswith("RECT"):
            # \u2605 2026-10-10\uff08\u91c7\u96c6\u5361\u6a21\u5f0f\uff09\uff1a\u88ab\u63a7\u7aef\u56de\u62a5\u6e38\u620f\u7a97\u53e3\u5ba2\u6237\u533a\uff0c\u811a\u672c\u673a\u62ff\u5b83\u88c1\u6574\u5c4f\u753b\u9762\u3002
            try:
                p = line.split()
                if len(p) >= 5 and str(p[1]).upper() != "NONE":
                    self.last_rect = (int(p[1]), int(p[2]), int(p[3]), int(p[4]))
                    # ★ 2026-10-19：中继可以带出它那台机器的屏幕尺寸（RECT l t w h sw sh），
                    #   采集卡按整屏分辨率抓到的帧要用它把窗口矩形换算过来。
                    if len(p) >= 7:
                        try:
                            self.rect_screen = (int(p[5]), int(p[6]))
                        except Exception:
                            self.rect_screen = None
                    else:
                        self.rect_screen = None
                else:
                    self.last_rect = None
                    self.rect_screen = None
                self.last_rect_t = time.monotonic()
            except Exception:
                pass


class NetStreamReader:
    """把被控端推流的画面接成"帧源"用（没采集卡时的画面通路）。

    真正的实现在 vision_module/frame_source.py 的 NetStreamSource，
    这里只是给不开视觉模块的场景留一个极小实现。
    """

    def __init__(self, host, port):
        self.host = host
        self.port = int(port)
        self._sock = None
        self._buf = b""

    def connect(self, timeout=2.0):
        self._sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return True

    def read_jpeg(self):
        import struct
        if self._sock is None:
            return None
        while len(self._buf) < 4:
            d = self._sock.recv(65536)
            if not d:
                return None
            self._buf += d
        n = struct.unpack(">I", self._buf[:4])[0]
        while len(self._buf) < 4 + n:
            d = self._sock.recv(65536)
            if not d:
                return None
            self._buf += d
        data = self._buf[4:4 + n]
        self._buf = self._buf[4 + n:]
        return data
