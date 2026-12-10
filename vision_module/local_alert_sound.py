"""Independent Windows audio for the local international-server warning."""

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time

try:
    import winsound
except ImportError:
    winsound = None


_TEST_SECONDS = 1.5
_TONES = ((880, 100), (1320, 110), (880, 100))
_TONE_GAP = .09
_REPEAT_GAP = .42
_PLAYBACK_ERRORS = (OSError, RuntimeError, TypeError, ValueError)


@dataclass
class _Playback:
    wav_path: str | Path | None
    test: bool
    cancelled: threading.Event = field(default_factory=threading.Event)


class LocalAlertSound:
    """Keep the warning active until dismissed. A short test never replaces it."""

    def __init__(self, *, backend=None):
        self._sound = winsound if backend is None else backend
        self._condition = threading.Condition()
        self._current = None
        self._wav_owner = None
        self._worker = None
        self._closed = False
        self._last_error = None

    @property
    def active(self):
        with self._condition:
            return self._current is not None and not self._current.test

    @property
    def testing(self):
        with self._condition:
            return self._current is not None and self._current.test

    @property
    def last_error(self):
        with self._condition:
            return self._last_error

    def start(self, wav_path=None, *, test=False):
        """Schedule audio on the worker. Return False if it was not scheduled."""
        with self._condition:
            if self._closed:
                return False
            if self._sound is None:
                self._last_error = "Windows 本地音频不可用"
                return False
            if self._current is not None:
                if not self._current.test or test:
                    return False
                self._stop_locked()
            self._last_error = None
            self._current = _Playback(wav_path, test)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="LocalAlertSound", daemon=True)
                self._worker.start()
            self._condition.notify()
            return True

    def stop(self):
        """Cancel future tones and immediately stop an active WAV loop."""
        with self._condition:
            return self._stop_locked()

    def close(self):
        """Silence output and retire the worker during application shutdown."""
        with self._condition:
            self._closed = True
            self._stop_locked()
            self._condition.notify_all()
            worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=.3)

    def _stop_locked(self):
        playback = self._current
        if playback is None:
            return False
        self._current = None
        playback.cancelled.set()
        if self._wav_owner is playback:
            self._stop_wav_locked()
        return True

    def _stop_wav_locked(self):
        try:
            self._sound.PlaySound(None, 0)
        except _PLAYBACK_ERRORS as error:
            self._last_error = f"停止 WAV 播放失败（{error}）"
        finally:
            self._wav_owner = None

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._current is not None)
                if self._closed:
                    return
                playback = self._current
            try:
                if self._start_wav(playback):
                    playback.cancelled.wait(_TEST_SECONDS if playback.test else None)
                else:
                    self._play_tones(playback)
            finally:
                with self._condition:
                    if self._wav_owner is playback:
                        self._stop_wav_locked()
                    if self._current is playback:
                        self._current = None

    def _start_wav(self, playback):
        if not playback.wav_path:
            return False
        try:
            path = Path(playback.wav_path)
            if path.suffix.lower() != ".wav" or not path.is_file():
                return False
            path = str(path)
        except _PLAYBACK_ERRORS:
            return False
        with self._condition:
            if playback.cancelled.is_set():
                return False
            try:
                flags = (self._sound.SND_FILENAME | self._sound.SND_ASYNC
                         | self._sound.SND_LOOP | self._sound.SND_NODEFAULT)
                self._sound.PlaySound(path, flags)
            except _PLAYBACK_ERRORS:
                return False
            self._wav_owner = playback
            return True

    def _play_tones(self, playback):
        deadline = time.monotonic() + _TEST_SECONDS if playback.test else None

        def pause(seconds):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return True
                if remaining <= seconds:
                    playback.cancelled.wait(remaining)
                    return True
            return playback.cancelled.wait(seconds)

        while not pause(0):
            try:
                for frequency, duration in _TONES:
                    if pause(0):
                        return
                    self._sound.Beep(frequency, duration)
                    if pause(_TONE_GAP):
                        return
            except _PLAYBACK_ERRORS:
                self._play_system_tones(playback, pause)
                return
            if pause(_REPEAT_GAP):
                return

    def _play_system_tones(self, playback, pause):
        while not pause(0):
            try:
                self._sound.MessageBeep()
            except _PLAYBACK_ERRORS as error:
                with self._condition:
                    if self._current is playback:
                        self._last_error = f"Windows 无法播放警报音（{error}）"
                if not playback.test:
                    playback.cancelled.wait()
                return
            if pause(_REPEAT_GAP + _TONE_GAP):
                return

