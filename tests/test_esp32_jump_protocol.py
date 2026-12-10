import unittest

from input_driver.esp32_backend import Esp32Backend
from input_driver.input_manager import InputManager


class FakeSerial:
    def __init__(self, firmware=2, mounted=True):
        self.firmware = firmware
        self.mounted = mounted
        self.writes = []
        self.incoming = bytearray()
        self.next_response = None
        self.drop_jump_ack = False
        self.fail_read = False
        self.is_open = False

    @property
    def in_waiting(self):
        return len(self.incoming)

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def reset_input_buffer(self):
        self.incoming.clear()

    def read(self, count):
        if self.fail_read:
            self.fail_read = False
            raise OSError("connection interrupted after write")
        result = bytes(self.incoming[:count])
        del self.incoming[:count]
        return result

    def write(self, packet):
        self.writes.append(packet)
        if packet == b"PING\n":
            reply = f"PONG ESP32S3 HID {self.firmware} {int(self.mounted)}"
        elif packet.startswith(b"JA ") and self.drop_jump_ack:
            self.fail_read = True
            return len(packet)
        else:
            reply = self.next_response or "OK"
            self.next_response = None
        self.incoming.extend((reply + "\n").encode("ascii"))
        return len(packet)


class Esp32JumpProtocolTests(unittest.TestCase):
    def backend(self, firmware=2, mounted=True):
        link = FakeSerial(firmware=firmware, mounted=mounted)
        backend = Esp32Backend(serial_factory=lambda **options: link)
        self.addCleanup(backend.close)
        self.assertTrue(backend.configure("COM6", "1366x768"))
        self.assertEqual(backend.test_connection()[0], mounted and firmware in (1, 2))
        return backend, link

    def test_single_serial_command_for_multiple_jump_attack_pairs(self):
        backend, link = self.backend()
        self.assertTrue(backend.supports_jump_attack)
        self.assertTrue(backend.jump_attack("space", "x", 150, 20, (0, 35, 5000), (310, 5000)))
        self.assertEqual(link.writes, [b"PING\n", b"RA\n", b"JA 44 27 150 20 0 310 35 5000 5000\n"])

    def test_cancel_macro_and_release_all_are_separate_commands(self):
        backend, link = self.backend()
        self.assertTrue(backend.key_down("left"))
        self.assertTrue(backend.jump_attack("space", "x", 120, 0, [150], []))
        self.assertTrue(backend.cancel_jump_attack())
        self.assertTrue(backend.release_all())
        self.assertEqual(link.writes[-4:], [b"KD 80\n", b"JA 44 27 120 0 150\n", b"JC\n", b"RA\n"])

    def test_legacy_firmware_keeps_normal_input(self):
        backend, link = self.backend(firmware=1)
        self.assertFalse(backend.supports_jump_attack)
        self.assertFalse(backend.jump_attack("space", "x", 150, 0, (120,), ()))
        self.assertFalse(backend.cancel_jump_attack())
        self.assertTrue(backend.key_down("x"))
        self.assertTrue(backend.key_up("x"))
        self.assertEqual(link.writes[-2:], [b"KD 27\n", b"KU 27\n"])
        self.assertEqual(len(link.writes), 4)

    def test_macro_capability_uses_usb_mount_and_protocol_version(self):
        backend, link = self.backend(mounted=False)
        self.assertEqual(link.writes, [b"PING\n"])
        self.assertFalse(backend.supports_jump_attack)
        link.mounted = True
        self.assertTrue(backend.test_connection()[0])
        self.assertTrue(backend.supports_jump_attack)
        link.firmware = 1
        self.assertTrue(backend.test_connection()[0])
        self.assertFalse(backend.supports_jump_attack)
        self.assertEqual(link.writes, [b"PING\n", b"PING\n", b"RA\n", b"PING\n", b"RA\n"])

    def test_unsupported_future_protocol_is_not_assumed_compatible(self):
        backend, link = self.backend(firmware=3)
        self.assertFalse(backend.supports_jump_attack)
        self.assertIn("固件协议版本不匹配", backend.status_text())
        self.assertEqual(link.writes, [b"PING\n"])

    def test_invalid_timing_and_key_pairs_send_nothing(self):
        backend, link = self.backend()
        test_cases = (
            ("space", "invalid", 150, 0, (150,), ()),
            ("ctrl", "lctrl", 150, 0, (150,), ()),
            ("space", "x", 19, 0, (150,), ()),
            ("space", "x", 201, 0, (150,), ()),
            ("space", "x", 150, 19, (150,), ()),
            ("space", "x", 150, 151, (150,), ()),
            ("space", "x", 150, 0, (-1,), ()),
            ("space", "x", 150, 0, (5001,), ()),
            ("space", "x", 150, 0, (0.5,), ()),
            ("space", "x", 150, False, (150,), ()),
            ("space", "x", 150, 0, (), ()),
            ("space", "x", 150, 0, (10,) * 11, (0,) * 10),
            ("space", "x", 150, 0, (150, 170), ()),
            ("space", "x", 150, 0, (150, 170), (5001,)),
        )
        for case in test_cases:
            with self.subTest(case=case):
                self.assertFalse(backend.jump_attack(*case))
        self.assertEqual(link.writes, [b"PING\n", b"RA\n"])

    def test_busy_and_usb_loss_do_not_resend_attack(self):
        backend, link = self.backend()
        command = b"JA 44 27 120 0 150\n"
        link.next_response = "ERR BUSY"
        self.assertFalse(backend.jump_attack("space", "x", 120, 0, (150,), ()))
        self.assertTrue(backend.supports_jump_attack)
        link.next_response = "ERR USB_NOT_READY"
        self.assertFalse(backend.jump_attack("space", "x", 120, 0, (150,), ()))
        self.assertFalse(backend.supports_jump_attack)
        self.assertEqual(link.writes, [b"PING\n", b"RA\n", command, command])

    def test_interrupted_ack_clears_possible_board_action_without_retrying(self):
        backend, link = self.backend()
        link.drop_jump_ack = True
        self.assertFalse(backend.jump_attack("space", "x", 120, 0, (150,), ()))
        self.assertFalse(backend.supports_jump_attack)
        self.assertFalse(link.is_open)
        self.assertEqual(link.writes, [b"PING\n", b"RA\n", b"JA 44 27 120 0 150\n", b"RA\n"])

    def test_input_manager_routes_macro_only_in_esp32_mode(self):
        backend, link = self.backend()
        manager = InputManager.__new__(InputManager)
        manager.esp32 = backend
        manager.mode = "driver"
        self.assertFalse(manager.esp32_jump_available())
        self.assertFalse(manager.jump_attack("space", "x", 150, 0, [120], []))
        self.assertFalse(manager.cancel_jump_attack())
        manager.mode = "esp32"
        self.assertTrue(manager.esp32_jump_available())
        self.assertTrue(manager.jump_attack("space", "x", 150, 0, [120], []))
        self.assertTrue(manager.cancel_jump_attack())
        self.assertEqual(link.writes, [b"PING\n", b"RA\n", b"JA 44 27 150 0 120\n", b"JC\n"])


if __name__ == "__main__":
    unittest.main()
