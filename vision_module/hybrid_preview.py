"""Asynchronous, latest-only monster overlays for the preview UI."""

from dataclasses import dataclass
from math import isfinite
from threading import Condition, Thread
from time import monotonic, perf_counter

import cv2

from .frame_source import CAPTURE_ACTION_MAX_AGE, FrameSample
from .hybrid_cv_tracks import CvTracks


@dataclass(frozen=True)
class PreviewTrack:
    track_id: int
    bbox: tuple
    score: float
    source: str
    last_yolo_ts: float
    last_yolo_seq: int
    visual_support: bool
    supported_by_latest_keyframe: bool


@dataclass(frozen=True)
class PreviewPacket:
    sample: FrameSample
    tracks: tuple
    origin_sample: FrameSample
    actor_box: tuple | None
    track_records: tuple[PreviewTrack, ...]
    role_overlay: tuple = ()
    origin_actor_box: tuple | None = None
    held_actor_box: tuple | None = None


@dataclass(frozen=True)
class _Offer:
    sample: FrameSample
    monsters: tuple
    actor_box: tuple | None
    role_overlay: tuple


def _usable(source, sample):
    if sample is None or not 0 <= monotonic() - sample.captured_mono <= CAPTURE_ACTION_MAX_AGE:
        return False
    if sample.signal != "video":
        return False
    return not source.sample_issue(sample) and not source.capture_issue()


class HybridMonsterPreview:
    """Project observations for painting while keeping inferred results out of recognition."""

    def __init__(self, coast_seconds=.24, display_hz=30):
        coast_seconds, display_hz = float(coast_seconds), float(display_hz)
        if not 0 < coast_seconds <= CAPTURE_ACTION_MAX_AGE or not isfinite(display_hz) or display_hz <= 0:
            raise ValueError("Invalid preview age or rate")
        self.coast_seconds = coast_seconds
        self._period = 1.0 / display_hz
        self._ready = Condition()
        self._generation = 0
        self._scope = None
        self._source = None
        self._epoch = None
        self._last_offer = None
        self._pending = None
        self._packet = None
        self._closed = False
        self._worker = None

    def _clear_locked(self):
        self._generation += 1
        self._scope = self._source = self._epoch = None
        self._last_offer = self._pending = self._packet = None
        self._ready.notify_all()

    def clear(self):
        with self._ready:
            self._clear_locked()

    def close(self):
        with self._ready:
            self._closed = True
            self._clear_locked()

    def offer(self, source, scope, sample, monsters, player_bbox, role_overlay=()):
        if (not callable(getattr(source, "wait_for_new_sample", None))
                or not callable(getattr(source, "sample_issue", None))
                or not callable(getattr(source, "capture_issue", None))):
            return False
        if not _usable(source, sample):
            return False
        # Bounding boxes move between threads by value. FrameSample pixels are
        # shared read-only by the capture hub and by both recognition workers.
        monsters = tuple(tuple(row[:5]) for row in monsters or () if len(row) >= 5
                         and (len(row) == 5 or row[5] != "pred"))
        actor_box = tuple(player_bbox) if player_bbox is not None else None
        with self._ready:
            if self._closed:
                return False
            if self._source is not source or self._scope != scope or self._epoch != sample.epoch:
                self._clear_locked()
                self._source, self._scope, self._epoch = source, scope, sample.epoch
            if self._last_offer is not None and (sample.sequence <= self._last_offer[0]
                                                 or sample.captured_mono < self._last_offer[1]):
                return False
            self._last_offer = sample.sequence, sample.captured_mono
            self._pending = _Offer(sample, monsters, actor_box, tuple(role_overlay))
            if self._worker is None:
                self._worker = Thread(target=self._run, name="PreviewCV", daemon=True)
                self._worker.start()
            self._ready.notify()
            return True

    def latest(self, scope):
        with self._ready:
            if self._scope != scope or self._packet is None:
                return None
            packet, source, generation = self._packet, self._source, self._generation
        if (not 0 <= monotonic() - packet.origin_sample.captured_mono <= self.coast_seconds
                or not _usable(source, packet.sample)):
            return None
        with self._ready:
            if generation != self._generation:
                return None
            return packet

    def _tracks(self):
        return (CvTracks(confirm_hits=2, max_coast_seconds=self.coast_seconds),
                CvTracks(confirm_hits=1, max_coast_seconds=self.coast_seconds))

    @staticmethod
    def _advance(trackers, sample):
        for tracker in trackers:
            tracker.advance(sample.frame, sample.sequence, sample.captured_mono)

    @staticmethod
    def _accept(trackers, offer):
        sample = offer.sample
        actors = ((1.0, *offer.actor_box),) if offer.actor_box is not None else ()
        return tuple(tracker.accept_keyframe(rows, sample.frame, sample.sequence, sample.captured_mono)
                     for tracker, rows in zip(trackers, (offer.monsters, actors)))

    @staticmethod
    def _to_packet(trackers, current, origin):
        records = tuple(PreviewTrack(**{k: v for k, v in row.items() if k != "confirmed"})
                        for row in trackers[0].output())
        tracks = tuple((record.score, *record.bbox) + (("pred",) if record.source == "cv" else ())
                       for record in records)
        actor = max(trackers[1].output(), key=lambda row: row["last_yolo_seq"], default=None)
        actor_box = held_actor_box = None
        if actor is not None and current.captured_mono - actor["last_yolo_ts"] <= .20:
            held_actor_box = actor["bbox"]
            if actor["supported_by_latest_keyframe"] and actor["visual_support"]:
                actor_box = held_actor_box
        return PreviewPacket(current, tracks, origin.sample, actor_box, records,
                             origin.role_overlay, origin.actor_box, held_actor_box)

    def _run(self):
        generation = -1
        current = origin = trackers = None
        due = 0.0
        while True:
            with self._ready:
                if self._closed:
                    return
                if generation != self._generation:
                    generation = self._generation
                    current = origin = trackers = None
                    due = 0.0
                active = origin is not None and monotonic() - origin.sample.captured_mono <= self.coast_seconds
                if self._pending is None and not active:
                    self._packet = None
                    current = origin = trackers = None
                    self._ready.wait()
                    continue
                delay = due - perf_counter()
                if delay > 0:
                    self._ready.wait(delay)
                    continue
                pending = self._pending
                self._pending = None
                source, epoch = self._source, self._epoch
            now = perf_counter()
            if due:
                elapsed_periods = int(max(0.0, now - due) / self._period)
                due += (elapsed_periods + 1) * self._period
            else:
                due = now + self._period
            try:
                if pending is not None and _usable(source, pending.sample):
                    if trackers is None:
                        trackers = self._tracks()
                    if current is None or pending.sample.sequence > current.sequence:
                        current = pending.sample
                        self._advance(trackers, current)
                    accepted, _ = self._accept(trackers, pending)
                    if accepted:
                        origin = pending
                if origin is None or current is None:
                    continue
                recent = source.wait_for_new_sample(current.sequence, timeout=0.0)
                if recent is not None:
                    if recent.epoch != epoch or not _usable(source, recent):
                        raise ValueError("Capture episode changed")
                    if recent.sequence > current.sequence and recent.captured_mono >= current.captured_mono:
                        current = recent
                        self._advance(trackers, current)
                if not _usable(source, current) or monotonic() - origin.sample.captured_mono > self.coast_seconds:
                    raise ValueError("Preview observations expired")
                packet = self._to_packet(trackers, current, origin)
            except (AttributeError, RuntimeError, TypeError, ValueError, cv2.error):
                current = origin = trackers = None
                packet = None
            with self._ready:
                if generation == self._generation and not self._closed:
                    self._packet = packet
                    if (packet is not None and not packet.tracks and not origin.monsters
                            and packet.held_actor_box is None and origin.actor_box is None):
                        # An empty scene can wait for the next recognition result
                        # without spending CV cycles following otherwise idle frames.
                        current = origin = trackers = None
