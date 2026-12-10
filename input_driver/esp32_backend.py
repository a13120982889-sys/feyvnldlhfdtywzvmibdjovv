"""Serial command adapter for the ESP32-S3 USB keyboard and mouse firmware."""

import threading
import time

from .hidbox_backend import _HID_MAP

try:
    import serial
except ImportError:
    serial = None


class Esp32Backend:
    name = "esp32"
    _PONG = {
        "PONG ESP32S3 HID 1 0": (1, False),
        "PONG ESP32S3 HID 1 1": (1, True),
        "PONG ESP32S3 HID 2 0": (2, False),
        "PONG ESP32S3 HID 2 1": (2, True),
    }
    _BUTTONS = {"left": 1, "right": 2, "middle": 4}

    def __init__(self, serial_factory=None):
        self._serial_factory = serial_factory or getattr(serial, "Serial", None)
        self._lock = threading.RLock()
        self._link = None
        self._port = ""
        self._target_res = None
        self._ready = False
        self._verified = False
        self._protocol = 0
        self._status = "未配置串口"
        self._last_probe = None

    @property
    def available(self):
        return self._ready

    @property
    def supports_jump_attack(self):
        return self._ready and self._protocol == 2

    def mouse_abs_capable(self):
        return self.available

    def status_text(self):
        return self._status

    def configure(self, port, target_res):
        port = str(port or "").strip()
        try:
            if isinstance(target_res, str):
                target_res = target_res.lower().split("x")
            width, height = map(int, target_res)
            resolution = (width, height) if width >= 2 and height >= 2 else None
        except (TypeError, ValueError):
            resolution = None
        with self._lock:
            if (port, resolution) != (self._port, self._target_res):
                self.close()
                self._port = port
                self._target_res = resolution
                self._last_probe = None
                self._set_idle_status()
        return bool(port and resolution)

    def _set_idle_status(self):
        if not self._port:
            self._status = "未配置串口"
        elif self._target_res is None:
            self._status = "游戏机分辨率格式无效"
        else:
            self._status = f"{self._port} 未连接"

    def _open(self):
        # Opening with control lines already inactive avoids resetting the board.
        link = self._serial_factory(baudrate=115200, timeout=0.05, write_timeout=0.15)
        link.dtr = False
        link.rts = False
        link.port = self._port
        self._link = link
        link.open()
        link.reset_input_buffer()

    def _exchange(self, command, *, probe=False):
        self._link.write((command + "\n").encode("ascii"))
        deadline = time.monotonic() + (0.75 if probe else 0.20)
        pending = bytearray()
        while time.monotonic() < deadline:
            pending.extend(self._link.read(min(self._link.in_waiting or 1, 256)))
            while b"\n" in pending:
                raw, _, pending = pending.partition(b"\n")
                reply = raw.strip().decode("ascii", errors="replace")
                if probe:
                    if reply in self._PONG:
                        return reply
                    if reply.startswith("PONG ESP32S3 HID "):
                        raise ValueError("固件协议版本不匹配")
                elif reply == "OK" or reply.startswith("ERR "):
                    return reply
            if len(pending) >= 256:
                pending.clear()
        raise TimeoutError("串口应答超时")

    def _disconnect(self, *, release=True):
        self._ready = False
        link, self._link = self._link, None
        if link is not None and link.is_open:
            if release and self._verified:
                try:
                    # A timed-out command might have executed on the verified board.
                    link.write(b"RA\n")
                except Exception:
                    pass
            try:
                link.close()
            except Exception:
                pass
        self._verified = False
        self._protocol = 0

    def test_connection(self):
        with self._lock:
            self._last_probe = time.monotonic()
            if not self._port or self._target_res is None:
                return False, self._status
            if self._serial_factory is None:
                self._status = "缺少 pyserial 依赖"
                return False, self._status
            try:
                if self._link is None:
                    self._open()
                reply = self._exchange("PING", probe=True)
                protocol, usb_ready = self._PONG[reply]
                reset_required = not self._ready or self._protocol != protocol
                self._protocol = protocol
                self._verified = True
                if not usb_ready:
                    self._ready = False
                    self._status = f"{self._port} 已连接，等待游戏机 USB 枚举"
                else:
                    if reset_required and self._exchange("RA") != "OK":
                        raise RuntimeError("板端未确认释放键鼠")
                    self._ready = True
                    self._status = f"{self._port} 已连接，USB 键鼠就绪"
            except Exception as exc:
                self._disconnect()
                self._status = f"{self._port} 连接失败：{exc}"
            return self.available, self._status

    def recheck(self, min_interval=2.0):
        with self._lock:
            if self._last_probe is not None and time.monotonic() - self._last_probe < min_interval:
                return self.available
            return self.test_connection()[0]

    def _command(self, command):
        with self._lock:
            if not self._ready:
                return False
            try:
                reply = self._exchange(command)
            except Exception as exc:
                self._disconnect()
                self._status = f"{self._port} 通信失败：{exc}"
                return False
            if reply == "ERR USB_NOT_READY":
                self._ready = False
                self._status = f"{self._port} 已连接，等待游戏机 USB 枚举"
            return reply == "OK"

    def _key(self, operation, key):
        usage = _HID_MAP.get(str(key).strip().lower())
        return usage is not None and self._command(f"{operation} {usage}")

    def key_down(self, key):
        return self._key("KD", key)

    def key_up(self, key):
        return self._key("KU", key)

    def tap(self, key):
        with self._lock:
            if not self.key_down(key):
                return False
            time.sleep(0.020)
            if self.key_up(key):
                return True
            self.release_all()
            return False

    def jump_attack(self, jump, attack, hold_ms, extra_ms, delays_ms, gaps_ms):
        def in_range(value, low, high):
            return type(value) is int and low <= value <= high

        jump_usage = _HID_MAP.get(str(jump).strip().lower())
        attack_usage = _HID_MAP.get(str(attack).strip().lower())
        if jump_usage is None or attack_usage is None or jump_usage == attack_usage:
            return False
        try:
            delays_ms, gaps_ms = tuple(delays_ms), tuple(gaps_ms)
        except TypeError:
            return False
        if not (1 <= len(delays_ms) <= 10 and len(gaps_ms) == len(delays_ms) - 1
                and in_range(hold_ms, 20, 200)
                and (in_range(extra_ms, 0, 0) or in_range(extra_ms, 20, 150))
                and all(in_range(value, 0, 5000) for value in (*delays_ms, *gaps_ms))):
            return False

        timings = [delays_ms[0]]
        for gap, delay in zip(gaps_ms, delays_ms[1:]):
            timings.extend((gap, delay))
        arguments = (jump_usage, attack_usage, hold_ms, extra_ms, *timings)
        with self._lock:
            return self.supports_jump_attack and self._command("JA " + " ".join(map(str, arguments)))

    def cancel_jump_attack(self):
        with self._lock:
            return self.supports_jump_attack and self._command("JC")

    def mouse_move_rel(self, dx, dy):
        dx, dy = int(dx), int(dy)
        with self._lock:
            if not self._ready:
                return False
            while dx or dy:
                move_x = min(127, max(-127, dx))
                move_y = min(127, max(-127, dy))
                if not self._command(f"MM {move_x} {move_y}"):
                    return False
                dx -= move_x
                dy -= move_y
            return True

    def mouse_move_abs(self, x, y):
        with self._lock:
            if not self._ready:
                return False
            width, height = self._target_res
            if not (0 <= x < width and 0 <= y < height):
                return False
            report_x = round(x * 32767 / (width - 1))
            report_y = round(y * 32767 / (height - 1))
            return self._command(f"MA {report_x} {report_y}")

    def mouse_button(self, button, down):
        mask = self._BUTTONS.get(button)
        operation = "MD" if down else "MU"
        return mask is not None and self._command(f"{operation} {mask}")

    def mouse_wheel(self, delta):
        delta = int(delta)
        with self._lock:
            if not self._ready:
                return False
            while delta:
                step = min(127, max(-127, delta))
                if not self._command(f"MW {step}"):
                    return False
                delta -= step
            return True

    def click(self, hwnd, x, y):
        if hwnd:
            try:
                import win32gui

                x, y = win32gui.ClientToScreen(hwnd, (x, y))
            except Exception:
                return False
        with self._lock:
            if not self.mouse_move_abs(x, y):
                return False
            time.sleep(0.020)
            if not self.mouse_button("left", True):
                return False
            time.sleep(0.020)
            if self.mouse_button("left", False):
                return True
            self.release_all()
            return False

    def release_all(self):
        return self._command("RA")

    def close(self):
        with self._lock:
            released = self._ready and self.release_all()
            self._disconnect(release=not released)
            self._last_probe = None
            self._set_idle_status()
