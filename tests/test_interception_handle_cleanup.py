import ast
import ctypes
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from input_driver import input_manager
from input_driver import interception_backend as interception


class FakeDeviceApi:
    def __init__(self):
        self.live = {}
        self.next_handle = 100
        self.slot = None
        self.selected_slots = {0, 2, 3, 10, 13, 16}
        self.event_owners = {}
        self.events_created = 0
        self.writes = 0
        self.CreateFileA = Mock(side_effect=self.open_device)
        self.CreateEventA = Mock(side_effect=self.create_event)
        self.DeviceIoControl = Mock(side_effect=self.device_control)
        self.CloseHandle = Mock(side_effect=self.close_handle)

    def allocate(self, kind):
        self.next_handle += 1
        self.live[self.next_handle] = (kind, self.slot)
        return self.next_handle

    def open_device(self, filename, *args):
        self.slot = int(filename[-2:])
        return interception._INVALID_HANDLE if self.slot == 6 else self.allocate("File")

    def create_event(self, security, manual_reset, initial_state, name):
        assert not manual_reset and not initial_state
        if self.slot == 7:
            return None
        self.events_created += 1
        return self.allocate("Event")

    def device_control(self, device, operation, input_buffer, input_size, output, output_size, written, overlap):
        _, slot = self.live[device]
        if operation == interception._IOCTL_SET_EVENT:
            event = input_buffer[0]
            assert self.live[event] == ("Event", slot)
            self.event_owners[event] = device
            return slot != 8
        if operation == interception._IOCTL_WRITE:
            self.writes += 1
            return False
        assert operation == interception._IOCTL_GET_HARDWARE_ID
        if slot == 9:
            raise OSError("simulated failing device query")
        if slot not in self.selected_slots:
            return False
        hardware_id = "HID\\VID_FAKE" if slot not in (0, 10) else "PS2_FAKE"
        data = hardware_id.encode("utf-16-le")
        ctypes.memmove(output, data, len(data))
        ctypes.cast(written, ctypes.POINTER(ctypes.c_uint32)).contents.value = len(data)
        return True

    def close_handle(self, handle):
        owner = self.event_owners.pop(handle, None)
        if owner is not None:
            assert owner not in self.live, "device must close before its registered event"
        self.live.pop(handle)
        return True


class InterceptionHandleCleanupTest(unittest.TestCase):
    def setUp(self):
        self.api = FakeDeviceApi()
        user32 = SimpleNamespace(ClientToScreen=Mock(), GetSystemMetrics=Mock())
        patches = patch.object(interception.ctypes, "WinDLL",
                               side_effect=lambda name, **kw: self.api if name == "kernel32" else user32)
        self.addCleanup(patches.stop)
        patches.start()

    def make_manager(self):
        driver = interception.InterceptionBackend()
        manager = input_manager.InputManager.__new__(input_manager.InputManager)
        manager.mode = "driver"
        manager._dll_dir = None
        manager._driver_probe_t = 0
        manager.driver = manager.active = driver
        return manager

    def test_selected_pairs_survive_probe_and_all_discarded_handles_close(self):
        driver = interception.InterceptionBackend()
        self.assertEqual((driver._kbd_io_dev, driver._mouse_io_dev), (2, 13))
        self.assertCountEqual(self.api.live.values(), [
            ("File", 2), ("Event", 2), ("File", 13), ("Event", 13),
        ])
        self.assertEqual(self.api.events_created, 18)
        driver.close(release=False)
        driver.close(release=False)
        self.assertEqual(self.api.live, {})
        self.assertEqual(self.api.writes, 0)

    def test_constructor_exception_releases_already_selected_pair(self):
        choose = interception.InterceptionBackend._pick_device

        def fail_mouse_probe(driver, lo, hi):
            if lo == 10:
                raise OSError("simulated mouse probe failure")
            return choose(driver, lo, hi)

        with patch.object(interception.InterceptionBackend, "_pick_device", fail_mouse_probe), patch("builtins.print"):
            driver = interception.InterceptionBackend()
        self.assertFalse(driver.available)
        self.assertEqual(self.api.live, {})

    def test_repeated_probes_do_not_leak_or_send_releases(self):
        manager = self.make_manager()
        original = dict(self.api.live)
        clock = SimpleNamespace(value=0.)
        clock.monotonic = lambda: clock.value
        with patch.object(input_manager, "time", clock):
            for poll in range(1, 1201):
                clock.value = poll * .5
                self.assertTrue(manager.recheck_driver())
        self.assertEqual(self.api.events_created, 301 * 18)
        self.assertEqual(self.api.live, original)
        self.assertEqual(self.api.writes, 0)
        manager.driver.close(release=False)
        self.assertEqual(self.api.live, {})

    def test_replaced_driver_closes_its_events(self):
        manager = self.make_manager()
        original = manager.driver
        self.api.selected_slots.clear()
        with patch.object(input_manager, "time", SimpleNamespace(monotonic=lambda: 4.)):
            self.assertFalse(manager.recheck_driver())
        self.assertIsNot(manager.driver, original)
        self.assertIsNone(manager.active)
        self.assertEqual(self.api.live, {})

    def test_failed_switch_keeps_old_pairs_and_closes_fresh_pairs(self):
        manager = self.make_manager()
        previous = manager.driver
        original = dict(self.api.live)
        previous.available = False
        manager.active = None
        manager._resolve = Mock(side_effect=OSError("simulated backend selection failure"))
        with patch.object(input_manager, "time", SimpleNamespace(monotonic=lambda: 4.)):
            self.assertFalse(manager.recheck_driver())
        self.assertIs(manager.driver, previous)
        self.assertIsNone(manager.active)
        self.assertEqual(self.api.live, original)
        self.assertEqual(self.api.writes, 0)
        previous.close(release=False)

    def test_connection_timer_only_probes_driver_in_local_or_auto_mode(self):
        path = Path(__file__).resolve().parents[1] / "ceshi_latest.py"
        module = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        app_class = next(node for node in module.body if getattr(node, "name", None) == "App")
        poll = next(node for node in app_class.body if getattr(node, "name", None) == "_conn_status_tick")
        scope = {}
        exec(compile(ast.Module(body=[poll], type_ignores=[]), str(path), "exec"), scope)
        for mode in ("esp32", "hidbox", "driver", "auto"):
            with self.subTest(mode=mode):
                manager = SimpleNamespace(mode=mode, recheck_driver=Mock(), recheck_hidbox=Mock())
                app = SimpleNamespace(
                    root=SimpleNamespace(winfo_exists=lambda: True, after=Mock()),
                    bot=SimpleNamespace(kc=SimpleNamespace(_im=manager)),
                    _conn_status_tick=Mock(),
                    _probe_esp32=Mock(),
                )
                scope["_conn_status_tick"](app)
                self.assertEqual(manager.recheck_driver.call_count, int(mode in ("driver", "auto")))
                app._probe_esp32.assert_called_once()
                app.root.after.assert_called_once_with(500, app._conn_status_tick)


if __name__ == "__main__":
    unittest.main()
