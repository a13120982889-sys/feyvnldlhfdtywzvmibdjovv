from threading import Event, Lock
from time import monotonic, perf_counter_ns, sleep, time
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from vision_module.frame_source import CAPTURE_ACTION_MAX_AGE, FrameSample
from vision_module.hybrid_preview import HybridMonsterPreview


class ReplaySource:
    def __init__(self):
        self._lock = Lock()
        self.sample = None

    def put(self, frame, seq, *, epoch=1, signal="video", age=0):
        captured = monotonic() - age
        sample = FrameSample(frame, seq, epoch, time() - age, captured, captured,
                             signal, perf_counter_ns() - round(age * 1e9))
        with self._lock:
            self.sample = sample
        return sample

    def wait_for_new_sample(self, previous_seq, timeout=0.25):
        with self._lock:
            return self.sample if self.sample is not None and self.sample.sequence != previous_seq else None

    def sample_issue(self, sample):
        with self._lock:
            current = self.sample
        if current is None or sample.epoch != current.epoch:
            return "epoch"
        if monotonic() - sample.captured_mono > CAPTURE_ACTION_MAX_AGE:
            return "stale"
        return "" if sample.signal == "video" else sample.signal

    def capture_issue(self):
        with self._lock:
            sample = self.sample
        return self.sample_issue(sample) if sample is not None else "awaiting"


class HybridPreviewTests(TestCase):
    mob = (.96, 112, 84, 25, 28)
    actor = (55, 49, 25, 42)

    def setUp(self):
        self.source = ReplaySource()
        self.preview = HybridMonsterPreview(display_hz=90)
        self.addCleanup(self.preview.close)
        pixels = np.random.default_rng(29).integers(8, 245, (160, 240), dtype=np.uint8)
        self.image = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)

    def packet(self, scope, seq):
        until = monotonic() + .65
        while monotonic() < until:
            packet = self.preview.latest(scope)
            if packet is not None and packet.sample.sequence == seq:
                return packet
            sleep(.002)
        self.fail(f"No current preview packet for {scope}, sequence {seq}")

    def offer(self, seq, monsters=None, *, scope="tomb", epoch=1):
        sample = self.source.put(self.image, seq, epoch=epoch)
        self.assertTrue(self.preview.offer(self.source, scope, sample,
                                           (self.mob,) if monsters is None else monsters, self.actor))
        return sample, self.packet(scope, seq)

    def test_projection_is_preview_only_and_negative_keyframe_revokes_support(self):
        _, first = self.offer(1)
        self.assertEqual(first.tracks, ())  # a one-inference newcomer stays tentative
        _, positive = self.offer(2)
        self.assertEqual(positive.tracks, (self.mob,))
        self.assertEqual(positive.track_records[0].source, "yolo")
        projected = cv2.warpAffine(self.image, np.float32([[1, 0, 3], [0, 1, 2]]),
                                   (self.image.shape[1], self.image.shape[0]), borderMode=cv2.BORDER_REFLECT101)
        self.source.put(projected, 3)
        packet = self.packet("tomb", 3)
        self.assertEqual(packet.tracks[0][-1], "pred")
        self.assertEqual(packet.track_records[0].last_yolo_seq, 2)
        self.assertEqual(packet.origin_sample.sequence, 2)
        self.assertEqual(packet.actor_box[:2], (self.actor[0] + 3, self.actor[1] + 2))

        flash = np.full_like(self.image, 255)
        self.source.put(flash, 4)
        white = self.packet("tomb", 4)
        self.assertEqual(white.tracks[0][-1], "pred")
        self.assertFalse(white.track_records[0].visual_support)
        self.assertIsNone(white.actor_box)
        self.assertIsNotNone(white.held_actor_box)
        self.assertEqual(white.track_records[0].last_yolo_ts, positive.track_records[0].last_yolo_ts)
        sample = self.source.put(flash, 5)
        self.assertTrue(self.preview.offer(self.source, "tomb", sample, (), None))
        negative = self.packet("tomb", 5)
        self.assertEqual(negative.tracks[0][-1], "pred")
        self.assertFalse(negative.track_records[0].supported_by_latest_keyframe)
        self.assertEqual(negative.track_records[0].last_yolo_seq, 2)
        self.assertIsNotNone(negative.held_actor_box)

    def test_scope_clear_epoch_change_and_stale_offer(self):
        _, first = self.offer(1)
        self.assertEqual(first.origin_sample.sequence, 1)
        self.assertIsNone(self.preview.latest("other"))
        _, new_scope = self.offer(2, scope="other")
        self.assertIsNone(self.preview.latest("tomb"))
        self.assertEqual(new_scope.tracks, ())

        self.preview.clear()
        self.assertIsNone(self.preview.latest("other"))
        self.source.put(self.image, 3)
        sleep(.015)
        self.assertIsNone(self.preview.latest("other"))
        _, next_epoch = self.offer(1, scope="other", epoch=2)
        self.assertEqual(next_epoch.origin_sample.epoch, 2)
        self.source.put(self.image, 1, epoch=3)
        self.assertIsNone(self.preview.latest("other"))

        stale = self.source.put(self.image, 2, epoch=3, age=1)
        self.assertFalse(self.preview.offer(self.source, "other", stale, (self.mob,), self.actor))
        self.preview.close()
        current = self.source.put(self.image, 3, epoch=3)
        self.assertFalse(self.preview.offer(self.source, "other", current, (self.mob,), self.actor))

    def test_clear_drops_a_packet_still_being_prepared(self):
        entered, resumed = Event(), Event()
        prepare = HybridMonsterPreview._to_packet

        def paused(trackers, current, origin):
            if origin.sample.sequence == 1:
                entered.set()
                resumed.wait(.6)
            return prepare(trackers, current, origin)

        with patch.object(HybridMonsterPreview, "_to_packet", staticmethod(paused)):
            first = self.source.put(self.image, 1)
            self.assertTrue(self.preview.offer(self.source, "tomb", first, (self.mob,), self.actor))
            try:
                self.assertTrue(entered.wait(.5), "preview thread did not begin preparing the packet")
                self.preview.clear()
                fresh = self.source.put(self.image, 2)
                self.assertTrue(self.preview.offer(self.source, "other", fresh, (self.mob,), self.actor))
                self.assertIsNone(self.preview.latest("tomb"))
            finally:
                resumed.set()
            self.assertEqual(self.packet("other", 2).origin_sample.sequence, 2)
            self.assertIsNone(self.preview.latest("tomb"))
