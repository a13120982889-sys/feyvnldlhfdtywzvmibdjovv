from pathlib import Path
import tempfile
import threading
import time
import unittest

from vision_module import local_alert_sound
from vision_module.local_alert_sound import LocalAlertSound


class AudioBackend:
    SND_FILENAME = 1
    SND_ASYNC = 2
    SND_LOOP = 4
    SND_NODEFAULT = 8

    def __init__(self, *, reject_wav=False, reject_beep=False):
        self.calls = []
        self.sound = threading.Event()
        self.reject_wav = reject_wav
        self.reject_beep = reject_beep

    def PlaySound(self, path, flags):
        self.calls.append(("wav", path, flags))
        if self.reject_wav and path:
            raise RuntimeError("bad file")
        self.sound.set()

    def Beep(self, frequency, duration):
        self.calls.append(("beep", frequency, duration))
        if self.reject_beep:
            raise RuntimeError("no beep device")
        self.sound.set()

    def MessageBeep(self):
        self.calls.append(("system",))
        self.sound.set()


class LocalAlertSoundTests(unittest.TestCase):
    def setUp(self):
        self.backend = AudioBackend()
        self.player = LocalAlertSound(backend=self.backend)
        self.addCleanup(self.player.close)

    def test_wav_loops_and_manual_stop_silences(self):
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "警报.wav"
            wav.touch()
            self.assertTrue(self.player.start(wav))
            self.assertTrue(self.backend.sound.wait(1))
            self.assertTrue(self.player.active)
            self.assertFalse(self.player.start(wav, test=True))
            self.assertTrue(self.player.stop())
            self.assertFalse(self.player.active)
            self.assertFalse(self.player.stop())
            self.assertEqual(self.backend.calls, [("wav", str(wav), 15), ("wav", None, 0)])

    def test_alarm_can_replace_test(self):
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "test.wav"
            wav.touch()
            self.assertTrue(self.player.start(wav, test=True))
            self.assertTrue(self.backend.sound.wait(1))
            self.assertTrue(self.player.testing)
            self.backend.sound.clear()
            self.assertTrue(self.player.start())
            self.assertFalse(self.player.testing)
            self.assertTrue(self.player.active)
            limit = time.monotonic() + 1
            while not any(value[0] == "beep" for value in self.backend.calls) and time.monotonic() < limit:
                time.sleep(.01)
            self.assertEqual(self.backend.calls[:2], [("wav", str(wav), 15), ("wav", None, 0)])
            self.assertEqual(self.backend.calls[2][0], "beep")

    def test_missing_or_unplayable_wav_uses_windows_fallback(self):
        backend = AudioBackend(reject_wav=True, reject_beep=True)
        player = LocalAlertSound(backend=backend)
        self.addCleanup(player.close)
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "broken.wav"
            wav.touch()
            self.assertTrue(player.start(wav))
            self.assertTrue(backend.sound.wait(1))
            self.assertEqual([call[0] for call in backend.calls], ["wav", "beep", "system"])
            self.assertTrue(player.stop())

    def test_short_audition_finishes_without_leaving_a_loop(self):
        from unittest.mock import patch
        with patch.object(local_alert_sound, "_TEST_SECONDS", .04):
            self.assertTrue(self.player.start(test=True))
            self.assertTrue(self.backend.sound.wait(1))
            limit = time.monotonic() + 1
            while self.player.testing and time.monotonic() < limit:
                time.sleep(.01)
            self.assertFalse(self.player.testing)
            self.assertFalse(self.player.active)
            self.assertEqual([call[0] for call in self.backend.calls], ["beep"])

