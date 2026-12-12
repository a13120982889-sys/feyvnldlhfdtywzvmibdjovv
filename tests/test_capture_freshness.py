import ast
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import time

import numpy as np

from vision_module import frame_source


ROOT = Path(__file__).resolve().parents[1]


def isolated_methods(path, class_name, names):
    source = ROOT / path
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"time": time}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class CaptureFixture:
    kind = "capture_card"
    name = "test capture"

    def __init__(self):
        self.frames = Queue()
        self.stream_epoch = 0
        self.timing = None
        self.closed = Event()

    def frame_timing(self):
        return self.timing

    def put(self, value, *, age=0.0, signal="video"):
        frame = np.full((3, 4, 3), value, dtype=np.uint8)
        self.frames.put((frame, (self.stream_epoch, time.monotonic() - age, time.time() - age, signal)))
        return frame

    def grab(self):
        try:
            frame, self.timing = self.frames.get(timeout=0.03)
            return frame
        except Empty:
            return None

    def close(self):
        self.closed.set()


class CaptureFreshnessTests(TestCase):
    def open_hub(self, inner):
        with patch.object(frame_source, "_win_timer_1ms"):
            hub = frame_source.LatestFrameHub(inner, reader_fps=0)
        self.addCleanup(hub.close)
        return hub

    def test_worker_restart_cannot_retimestamp_old_producer_frame(self):
        inner = CaptureFixture()
        hub = self.open_hub(inner)
        old = inner.put(70, age=2.75)
        sample = hub.wait_for_new_sample(None)
        self.assertIs(sample.frame, old)
        self.assertGreater(time.time() - sample.captured_at, 2.7)
        self.assertEqual(hub.sample_issue(sample), "awaiting")
        self.assertIsNone(hub.wait_for_new_frame(None, timeout=0.01))
        self.assertIsNone(hub.wait_for_new_sample(sample.sequence, timeout=0.01))

        new = inner.put(90)
        current = hub.wait_for_new_sample(sample.sequence)
        self.assertIs(current.frame, new)
        self.assertEqual(hub.capture_issue(), "")

    def test_duplicate_pixels_keep_content_age_and_changed_frame_recovers(self):
        inner = CaptureFixture()
        hub = self.open_hub(inner)
        inner.put(70, age=frame_source.CAPTURE_FREEZE_SEC + 0.01)
        first = hub.wait_for_new_sample(None)
        inner.put(70)
        duplicate = hub.wait_for_new_sample(first.sequence)
        self.assertIsNot(duplicate.frame, first.frame)
        self.assertEqual(duplicate.content_since, first.content_since)
        self.assertEqual(hub.capture_issue(), "frozen")

        inner.put(71)
        fresh = hub.wait_for_new_sample(duplicate.sequence)
        self.assertEqual(fresh.content_since, fresh.captured_mono)
        self.assertEqual(hub.capture_issue(), "")

    def test_reopen_invalidates_previous_epoch_even_when_pixels_match(self):
        inner = CaptureFixture()
        hub = self.open_hub(inner)
        inner.put(70)
        previous = hub.wait_for_new_sample(None)
        inner.stream_epoch += 1
        self.assertEqual(hub.capture_issue(), "awaiting")

        inner.put(70)
        current = hub.wait_for_new_sample(previous.sequence)
        self.assertNotEqual(previous.epoch, current.epoch)
        self.assertEqual(current.content_since, current.captured_mono)
        self.assertEqual(hub.capture_issue(), "")

        inner.put(255, signal="hdcp")
        hub.wait_for_new_sample(current.sequence)
        self.assertEqual(hub.capture_issue(), "hdcp")

    def test_no_signal_remains_visible_and_recovers_without_reopening(self):
        inner = CaptureFixture()
        hub = self.open_hub(inner)
        banner = inner.put(10, signal="no_signal")
        sample = hub.wait_for_new_sample(None)
        self.assertIs(hub.grab(), banner)
        self.assertIsNone(hub.grab_action_frame())
        self.assertEqual(hub.capture_issue(), "no_signal")

        video = inner.put(20)
        recovered = hub.wait_for_new_sample(sample.sequence)
        self.assertEqual(recovered.epoch, sample.epoch)
        self.assertIs(hub.grab_action_frame(), video)
        self.assertEqual(hub.capture_issue(), "")

    def test_blank_hdmi_distinguishes_dark_game_ui(self):
        frame = np.full((180, 320, 3), 8, dtype=np.uint8)
        self.assertEqual(frame_source._capture_input_signal(frame), "blank")
        frame[170:174, 20:90] = (18, 35, 145)
        self.assertEqual(frame_source._capture_input_signal(frame), "video")

    def test_blocked_driver_read_does_not_block_close_caller(self):
        inner = CaptureFixture()
        in_read = Event()
        resume = Event()

        def read():
            in_read.set()
            resume.wait(1.0)
            return None

        inner.grab = read
        hub = self.open_hub(inner)
        try:
            self.assertTrue(in_read.wait(0.5))
            self.assertFalse(hub.close(timeout=0.02))
            self.assertFalse(inner.closed.is_set())
            self.assertEqual(hub.capture_issue(), "awaiting")
        finally:
            resume.set()
        self.assertTrue(hub.close(timeout=0.5))
        self.assertTrue(inner.closed.is_set())

    def test_card_records_decoder_arrival_before_frame_processing(self):
        fixture = frame_source.CaptureCardSource.__new__(frame_source.CaptureCardSource)
        decoded = np.ones((3, 4, 3), np.uint8)
        clock = SimpleNamespace(now=45.0)
        capture_clock = SimpleNamespace(monotonic=lambda: clock.now, perf_counter=lambda: clock.now,
                                        perf_counter_ns=lambda: round(clock.now * 1e9),
                                        time=lambda: clock.now + 100.0)
        fixture.cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, decoded))
        fixture.stream_epoch = 4
        fixture._signal_snapshot = (45.0, "video", (4, 3))
        fixture._io_lock = Lock()
        fixture._observe_input_frame = Mock()
        fixture._rate_tick = Mock()
        fixture._maybe_crop = lambda frame: frame[:2]
        fixture._perf_tick = Mock()
        fixture._reported_frame_shapes = None
        working = np.ones((2, 3, 3), np.uint8)

        def fit(frame):
            self.assertEqual(frame.shape, (2, 4, 3))
            clock.now += 0.12
            return working

        fixture._fit = fit
        with patch.object(frame_source, "time", capture_clock), patch.object(frame_source, "_LOG") as log:
            self.assertIs(fixture.grab(), working)
            self.assertEqual(fixture.frame_timing(), (4, 45.0, 145.0, "video"))
            self.assertEqual(fixture.captured_perf_ns, 45_000_000_000)
            self.assertGreater(clock.now, fixture.frame_timing()[1])
            self.assertIs(fixture.grab(), working)
            log.assert_called_once_with(
                "采集卡帧尺寸：epoch=4 raw_shape=(3, 4, 3) crop_shape=(2, 4, 3) working_shape=(2, 3, 3)")


    def test_visual_crop_confirms_bounds_and_invalidates_moved_window(self):
        fixture = frame_source.CaptureCardSource.__new__(frame_source.CaptureCardSource)
        fixture.visual_crop = True
        fixture._visual_crop_lock = Lock()
        fixture._reset_visual_crop()
        fixture.stream_epoch = 4
        frame = np.arange(12 * 16 * 3, dtype=np.uint16).reshape((12, 16, 3))
        clock = SimpleNamespace(now=45.0)
        first = (1, 2, 8, 6)
        moved = (4, 3, 8, 6)
        with (patch.object(frame_source.time, "monotonic", side_effect=lambda: clock.now),
              patch("vision_module.game_client_crop.locate_game_client",
                    side_effect=[first, first, moved, moved]),
              patch.object(frame_source, "_LOG")):
            self.assertIsNone(fixture._maybe_crop(frame))
            self.assertIsNone(fixture._crop_rect)
            clock.now += .4
            np.testing.assert_array_equal(fixture._maybe_crop(frame), frame[2:8, 1:9])
            self.assertEqual(fixture._crop_rect, first)
            self.assertEqual(fixture.stream_epoch, 4)
            clock.now += .4
            self.assertIsNone(fixture._maybe_crop(frame))
            self.assertIsNone(fixture._crop_rect)
            self.assertEqual(fixture.stream_epoch, 5)
            clock.now += .4
            np.testing.assert_array_equal(fixture._maybe_crop(frame), frame[3:9, 4:12])
            self.assertEqual(fixture._crop_rect, moved)


class CaptureConsumerTests(TestCase):
    def test_worker_rejects_old_sample_and_resumes_after_long_dropout(self):
        from vision_module.vision_panel import VisionPanel

        now = time.monotonic()
        frame = np.zeros((3, 4, 3))
        stale = frame_source.FrameSample(frame, 1, 0, 10.0, now - 3, now - 3)
        first = frame_source.FrameSample(frame + 1, 2, 0, 20.0, now, now,
                                         captured_perf_ns=time.perf_counter_ns())
        expired_during_inference = frame_source.FrameSample(frame + 2, 3, 0, 25., now, now)
        resumed = frame_source.FrameSample(frame + 3, 4, 0, 30.0, now, now)
        timeline = iter([stale, first, expired_during_inference, *[None] * 14, resumed])
        stop = Event()
        recorded, published = [], []
        expired = False

        def sample_issue(sample):
            if sample is None or sample is stale or (expired and sample is expired_during_inference):
                return "awaiting"
            return ""

        def observe(panel, sample, result, inference):
            self.assertIs(panel._last_capture_sample, sample)
            self.assertFalse(panel._res_lock.locked())
            published.append((sample.sequence, result, inference))

        source = SimpleNamespace(sample_issue=sample_issue, capture_issue=lambda: "")
        player = SimpleNamespace(bbox=(1, 1, 2, 2), nameplate_status="人物已锁定")

        def detect(image, _detected, _capture_mono, *, stream_epoch):
            nonlocal expired
            self.assertEqual(stream_epoch, 0)
            if image is expired_during_inference.frame:
                expired = True
            return player
        panel = SimpleNamespace(
            frame_source=source, vision_on=True, cfg={}, _nearby_map=(None,), _worker_stop=stop,
            _res_lock=Lock(), _reload_pending=False, _role_reset_pending=False,
            _published_frame_observer=observe, _nearby_mob=Mock(), _frame_seq=0,
            yolo=None, tracker=None, _cw_yolo_selected=lambda: False, _use_yolo=lambda: False,
            _track_nameplate_player=Mock(side_effect=detect),
            monster=SimpleNamespace(detect=Mock(return_value=[])), _filter_monsters=lambda state, mobs, **_: mobs,
            _verify_pending=Mock(), _log=Mock(), last_state=None, last_monsters=[], last_frame_ts=0.0,
            _last_capture_ts=0.0, _last_capture_sample=None, _result_source=None, _last_yolo_preview_mobs=None,
        )
        panel._result_is_current = lambda: VisionPanel._result_is_current(panel)

        def read(previous):
            recorded.append(VisionPanel.latest(panel))
            sample = next(timeline, None)
            if len(recorded) == 19:
                stop.set()
            return sample

        source.wait_for_new_sample = read
        with patch.object(stop, "wait", return_value=False):
            VisionPanel._worker_run(panel, SimpleNamespace(source=source))
        self.assertEqual(panel._track_nameplate_player.call_count, 3)
        self.assertEqual(published, [(2, player, None), (4, player, None)])
        self.assertIsNone(recorded[1]["player"])
        self.assertEqual(recorded[2]["capture_ts"], 20.0)
        self.assertIs(recorded[2]["player"], player)
        timing = recorded[2]["timing"]
        self.assertEqual(timing["capture_sequence"], 2)
        self.assertEqual(timing["captured_ns"], first.captured_perf_ns)
        self.assertLessEqual(timing["captured_ns"], timing["recognition_started_ns"])
        self.assertLessEqual(timing["recognition_started_ns"], timing["published_ns"])
        self.assertIsNone(timing["yolo_ready_ns"])
        self.assertEqual(recorded[3]["capture_ts"], 20.0)
        self.assertTrue(all(item["player"] is None for item in recorded[4:18]))
        self.assertTrue(all(item["timing"] is None for item in recorded[4:18]))
        self.assertEqual(recorded[18]["capture_ts"], 30.0)
        self.assertIs(recorded[18]["player"], player)

    def test_inflight_capture_cannot_advance_nameplate_on_map_change_or_expiry(self):
        from vision_module.vision_panel import PlayerState, VisionPanel

        for interrupted_at in ("capture", "inference", "expiry"):
            with self.subTest(interrupted_at=interrupted_at):
                now = time.monotonic()
                pixels = np.zeros((3, 4, 3), dtype=np.uint8)
                before = frame_source.FrameSample(pixels, 1, 0, 10., now, now)
                after = frame_source.FrameSample(pixels + 1, 2, 0, 20., now + .016, now + .016)
                stop = Event()
                samples = iter((before, after))
                previous_map = ("111",)
                seen, published = [], []
                expired = False

                def read(previous):
                    sample = next(samples, None)
                    if sample is before and interrupted_at == "capture":
                        VisionPanel.set_overlap_map(panel, "222")
                    if sample is None:
                        stop.set()
                    return sample

                def detect(image, **_options):
                    nonlocal expired
                    detector.inference_count += 1
                    if image is before.frame:
                        if interrupted_at == "inference":
                            VisionPanel.set_overlap_map(panel, "222")
                        elif interrupted_at == "expiry":
                            expired = True
                    return PlayerState(), []

                def track(image, _detection, captured_mono, *, stream_epoch):
                    seen.append((int(image[0, 0, 0]), captured_mono, stream_epoch))
                    return PlayerState(predicted=True)

                source = SimpleNamespace(wait_for_new_sample=read,
                                         sample_issue=lambda s: "awaiting" if s is before and expired else "")
                detector = SimpleNamespace(cfg={}, has_self=True, separates_pets=True, loaded=True, available=True,
                                           reset_overlap=Mock(), detect=Mock(side_effect=detect),
                                           inference_count=0, minimap_box=None, preview_monsters=())
                panel = SimpleNamespace(
                    frame_source=source, vision_on=True, cfg={}, _nearby_map=previous_map,
                    _result_map=previous_map, _worker_stop=stop, _res_lock=Lock(), _reload_pending=False,
                    _role_reset_pending=False, _nearby_mob=Mock(), _frame_seq=0, yolo_frame_count=0,
                    yolo=detector, tracker=None, _cw_yolo_selected=lambda: True, _use_yolo=lambda: True,
                    _track_nameplate_player=track, _filter_monsters=lambda state, mobs, **_: mobs,
                    _published_frame_observer=lambda _panel, sample, *_: published.append(sample.sequence),
                    _verify_pending=Mock(), _log=Mock(),
                )
                with patch.object(stop, "wait", return_value=False):
                    VisionPanel._worker_run(panel, SimpleNamespace(source=source))
                self.assertEqual(seen, [(1, after.captured_mono, after.epoch)])
                self.assertEqual(published, [2])
                self.assertEqual(detector.detect.call_count, 1 if interrupted_at == "capture" else 2)
                timing = panel._result_timing
                self.assertEqual(timing["capture_sequence"], 2)
                self.assertLessEqual(timing["recognition_started_ns"], timing["yolo_started_ns"])
                self.assertLessEqual(timing["yolo_started_ns"], timing["yolo_ready_ns"])
                self.assertLessEqual(timing["yolo_ready_ns"], timing["published_ns"])

    def test_provisional_excursion_keeps_frame_13029_boxes_in_preview_only(self):
        self._assert_provisional_position_is_preview_only("minimap_excursion_pending", "held")

    def test_moving_world_projection_cannot_publish_combat_evidence_or_world_pose(self):
        self._assert_provisional_position_is_preview_only("moving_world_observation", "world")

    def test_moving_world_projection_can_publish_only_a_current_patrol_stop(self):
        self._assert_provisional_position_is_preview_only("moving_world_observation", "world", patrol_stop=True)

    def test_world_settling_hold_cannot_publish_combat_evidence_or_world_pose(self):
        self._assert_provisional_position_is_preview_only("world_settling_hold", "held")

    def test_actor_flow_hold_cannot_publish_combat_evidence_world_pose_or_patrol_stop(self):
        self._assert_provisional_position_is_preview_only("actor_flow_hold", "flow", search_only=True)

    def test_projection_drift_pending_cannot_publish_combat_evidence_world_pose_or_patrol_stop(self):
        self._assert_provisional_position_is_preview_only("world_projection_drift_pending", "held")

    def test_patrol_stop_needs_verified_position_and_fresh_same_layer_target(self):
        from vision_module.standalone_role import RoleEstimateDiagnostic
        from vision_module.vision_panel import PlayerState, VisionPanel

        capture = time.monotonic()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        sample = frame_source.FrameSample(image, 32, 8, time.time(), capture, capture)
        live = (.79, 725, 501, 30, 46)
        another_floor = (.88, 730, 442, 30, 46)
        predicted = (*live, "pred")
        panel = VisionPanel.__new__(VisionPanel)
        panel.cfg = {}
        panel.attack_range_px, panel.attack_box_h = 280, 80
        panel.yolo = SimpleNamespace(supports_dying_observation=True, dying_detections=())
        for position, reason, age, limit in (
            ("held", "flash_hold", .14, .20), ("flow", "optical_flow", .14, .20),
            ("world", "certified_stationary_world", .70, 1.),
        ):
            with self.subTest(position=position):
                certified = reason == "certified_stationary_world"
                state = PlayerState(
                    locked=True, predicted=True, prediction_source=position,
                    last_confirmed_bbox=(635, 481, 50, 66), predicted_feet=(660, 547),
                    patrol_stop_feet=(660, 547),
                    certified_stationary_world=certified,
                    minimap_world_sample=(capture, 190., 140.) if certified else None,
                    world_prediction_age_s=age if certified else None, world_prediction_limit_s=limit,
                    estimate_diagnostic=RoleEstimateDiagnostic(
                        reason, lock_age_s=age, limit_s=limit,
                        stationarity_trace={"direction": 0, "horizontal_moving": False, "confirmed_feet": (660, 547)},
                    ),
                )
                packet = panel._patrol_stop_observation(sample, state, "010003068", [live, another_floor, predicted])
                self.assertEqual(packet["position_source"], position)
                self.assertEqual(packet["live_mobs"], (live,))
                for unsafe in (replace(state, patrol_stop_feet=None), replace(state, predicted_feet=(660, 549)),
                               replace(state, estimate_diagnostic=replace(state.estimate_diagnostic, reason="capture_not_new")),
                               replace(state, estimate_diagnostic=replace(state.estimate_diagnostic, reason="minimap_excursion_pending")),
                               replace(state, estimate_diagnostic=replace(state.estimate_diagnostic, lock_age_s=limit + .01))):
                    self.assertIsNone(panel._patrol_stop_observation(sample, unsafe, "010003068", [live]))
                self.assertIsNone(panel._patrol_stop_observation(sample, state, "010003068", [another_floor, predicted]))
                if certified:
                    self.assertIsNone(panel._directional_observation(sample, state, "010003068", [live],
                                                                    check_level=False))

    def _assert_provisional_position_is_preview_only(self, reason, prediction_source, *,
                                                     patrol_stop=False, search_only=False):
        from vision_module.standalone_role import RoleEstimateDiagnostic, RoleObservation
        from vision_module.vision_panel import PlayerState, VisionPanel

        now = time.monotonic()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        sample = frame_source.FrameSample(frame, 13029, 4, time.time(), now, now)
        confirmed_box = (694, 508, 54, 68)
        rows = ((.90, 592, 527, 67, 52), (.90, 772, 531, 54, 46))
        map_id = "010004134"
        state = PlayerState(
            locked=True, predicted=True, last_confirmed_bbox=confirmed_box,
            predicted_feet=(721, 576), prediction_source=prediction_source,
            patrol_stop_feet=(721, 576) if patrol_stop else None,
            minimap_world_sample=(now, 100., 200.),
            world_prediction_age_s=.14 if prediction_source == "world" else None,
            estimate_diagnostic=RoleEstimateDiagnostic(reason, lock_age_s=1.8, limit_s=2.5),
        )
        if search_only:
            adapter = VisionPanel.__new__(VisionPanel)
            adapter._nearby_map = (map_id,)
            adapter._maple_role = SimpleNamespace(
                update=Mock(return_value=RoleObservation(
                    calibrated=True, prediction_source=prediction_source,
                    estimate_diagnostic=RoleEstimateDiagnostic(reason, lock_age_s=.27, limit_s=.35),
                )),
            )
            state = adapter._track_nameplate_player(frame, None, now, stream_epoch=sample.epoch)
            self.assertIsNone(state.last_confirmed_bbox)
            self.assertIsNone(state.predicted_feet)
        stop = Event()
        published = []

        def observe(panel, _sample, _state, _inference):
            published.append(VisionPanel.latest(panel))
            stop.set()

        def detect(_image, **_options):
            detector.inference_count += 1
            return None, rows

        detector = SimpleNamespace(
            cfg={}, has_self=True, loaded=True, available=True, inference_count=0,
            reset_overlap=Mock(), detect=detect, minimap_box=None, preview_monsters=rows,
            supports_dying_observation=True, dying_detections=(rows[0],), player_candidates=(),
        )
        source = SimpleNamespace(
            wait_for_new_sample=lambda _: sample, sample_issue=lambda _: "", capture_issue=lambda: "",
        )
        panel = SimpleNamespace(
            frame_source=source, vision_on=True, cfg={}, _nearby_map=(map_id,), _worker_stop=stop,
            _res_lock=Lock(), _reload_pending=False, _role_reset_pending=False,
            _published_frame_observer=observe, _nearby_mob=Mock(), _frame_seq=0,
            yolo=detector, yolo_frame_count=0, tracker=Mock(),
            _cw_yolo_selected=lambda: True, _use_yolo=lambda: True,
            _group_attack=True, attack_range_px=280, attack_box_h=78, visible=True,
            _track_nameplate_player=Mock(return_value=state), _filter_monsters=Mock(),
            _verify_pending=Mock(), _log=Mock(side_effect=lambda _: stop.set()),
            _preview_needed=lambda: True, _prepare_preview=Mock(return_value=None),
        )
        panel._result_is_current = lambda: VisionPanel._result_is_current(panel)
        VisionPanel._worker_run(panel, SimpleNamespace(source=source))
        panel._log.assert_not_called()
        panel._prepare_preview.assert_called_once_with(frame, state, rows)
        panel._nearby_mob.preview_skeletons.assert_not_called()
        panel.tracker.update.assert_not_called()
        panel._verify_pending.assert_not_called()

        result, = published
        self.assertTrue(result["provisional_role_frame"])
        self.assertTrue(result["player"].locked)
        self.assertTrue(result["player"].predicted)
        self.assertIsNone(result["player"].bbox)
        self.assertEqual(result["player"].last_confirmed_bbox, state.last_confirmed_bbox)
        self.assertEqual(result["player"].predicted_feet, state.predicted_feet)
        self.assertEqual(result["player"].prediction_source, prediction_source)
        self.assertIsNone(result["player"].world_prediction_age_s)
        self.assertIsNone(result["player"].minimap_world_sample)
        self.assertIsNone(result["minimap_world_sample"])
        self.assertTrue(result["group_observation_required"])
        self.assertIsNone(result["group_observation"])
        self.assertEqual(result["group_observations"], ())
        self.assertEqual(result["group_hold_mobs"], ())
        self.assertFalse(result["group_review_pending"])
        self.assertIsNone(result["directional_observation"])
        self.assertEqual(result["monsters"], [])
        stop_packet = result["patrol_stop_observation"]
        if patrol_stop:
            self.assertEqual(stop_packet["owner_bbox"], confirmed_box)
            self.assertEqual(stop_packet["capture_sequence"], sample.sequence)
            self.assertEqual(stop_packet["capture_epoch"], sample.epoch)
            self.assertEqual(stop_packet["map_id"], map_id)
            self.assertEqual(stop_packet["live_mobs"], rows[1:])
            self.assertEqual(stop_packet["dying_mobs"], rows[:1])
            self.assertEqual(stop_packet["owner_age_s"], 0.)
            self.assertEqual(stop_packet["visual_lock_age_s"], 1.8)
            with patch("vision_module.vision_panel.time.monotonic", return_value=now + .251):
                self.assertIsNone(VisionPanel.latest(panel)["patrol_stop_observation"])
            panel._nearby_map = ("010003068",)
            self.assertIsNone(VisionPanel.latest(panel)["patrol_stop_observation"])
        else:
            self.assertIsNone(stop_packet)

    def test_panel_withholds_previous_detection_until_new_source_publishes(self):
        methods = isolated_methods("vision_module/vision_panel.py", "VisionPanel",
                                   {"latest", "latest_nameplate_status", "_result_is_current"})
        now = time.monotonic()
        sample = frame_source.FrameSample(np.zeros((3, 4, 3)), 1, 0, time.time(), now, now)
        hub = frame_source.LatestFrameHub.__new__(frame_source.LatestFrameHub)
        hub.inner = SimpleNamespace(stream_epoch=0)
        hub.kind = "capture_card"
        hub._stop = Event()
        hub._lock = Lock()
        hub._sample = sample
        profile = object()
        current = SimpleNamespace(nameplate_status="人物已锁定")
        panel = SimpleNamespace(_res_lock=Lock(), frame_source=hub, _result_source=hub,
                                _last_capture_sample=sample, vision_on=True, _cap_failed=False,
                                last_state=current, last_monsters=[(1.0, 20, 20, 20, 20)],
                                last_frame_ts=sample.captured_at, _last_capture_ts=sample.captured_at,
                                _nameplate_tracker=profile)
        panel._result_is_current = lambda: methods["_result_is_current"](panel)
        self.assertIs(methods["latest"](panel)["player"], current)
        panel._last_capture_sample = replace(sample, captured_mono=now - 1.0)
        stale = methods["latest"](panel)
        self.assertIsNone(stale["player"])
        self.assertEqual(stale["monsters"], [])
        self.assertEqual(methods["latest_nameplate_status"](panel), "")
        self.assertIs(panel._nameplate_tracker, profile)
        panel._result_source = None
        panel._last_capture_sample = sample
        self.assertIsNone(methods["latest"](panel)["player"])
        panel._result_source = hub
        self.assertEqual(methods["latest_nameplate_status"](panel), "人物已锁定")

    def test_map_change_withholds_previous_monsters_until_new_result(self):
        methods = isolated_methods("vision_module/vision_panel.py", "VisionPanel",
                                   {"latest", "_result_is_current", "set_overlap_map"})
        previous = ("010004134",)
        player = object()
        monsters = [(1.0, 20, 20, 20, 20)]
        panel = SimpleNamespace(_res_lock=Lock(), vision_on=True, last_state=player, last_monsters=monsters,
                                last_frame_ts=1.0, _last_capture_ts=1.0,
                                _nearby_map=previous, _result_map=previous)
        panel._result_is_current = lambda: methods["_result_is_current"](panel)

        methods["set_overlap_map"](panel, "010004134")
        self.assertEqual(methods["latest"](panel)["monsters"], monsters)
        methods["set_overlap_map"](panel, "010004136")
        self.assertIsNone(methods["latest"](panel)["player"])
        self.assertEqual(methods["latest"](panel)["monsters"], [])
        methods["set_overlap_map"](panel, "010004134")
        self.assertEqual(methods["latest"](panel)["monsters"], [])

        panel._result_map = panel._nearby_map
        self.assertIs(methods["latest"](panel)["player"], player)

    def test_app_pauses_once_recovers_and_still_stops_hdcp(self):
        run_capture = isolated_methods("ceshi_latest.py", "App", {"_capture_actions_ready"})["_capture_actions_ready"]
        issue = Mock(return_value="")
        bot = SimpleNamespace(set_vision=Mock(), _smart_exit=Mock(), _nav_pause_freeze=Mock(),
                              kc=SimpleNamespace(clear_delayed=Mock()), st="attack", ATTACK="attack",
                              CRUISE="cruise", wps=[(60, 120)], _enter_nav_horiz=Mock())
        status = Mock(return_value=("video", ""))
        app = SimpleNamespace(bot=bot, _frame_source=SimpleNamespace(capture_issue=issue),
                              _capture_status=status, _stop=Mock(), log=Mock())
        self.assertTrue(run_capture(app))
        status.return_value = ("no_signal", "")
        self.assertFalse(run_capture(app))
        status.return_value = ("video", "")
        issue.return_value = "frozen"
        self.assertFalse(run_capture(app))
        bot.set_vision.assert_called_once_with(None)
        bot._smart_exit.assert_called_once_with(None)
        bot.kc.clear_delayed.assert_called_once()
        self.assertIsNone(bot.last)
        self.assertIsNone(bot._smart_verified_turn)
        bot._enter_nav_horiz.assert_called_once()
        self.assertEqual(bot.st, bot.CRUISE)
        app._stop.assert_not_called()
        issue.return_value = ""
        self.assertTrue(run_capture(app))
        self.assertFalse(app._capture_run_paused)
        bot.wps = []
        bot._enter_nav_horiz.reset_mock()
        issue.return_value = "frozen"
        self.assertFalse(run_capture(app))
        bot._enter_nav_horiz.assert_not_called()
        status.return_value = ("hdcp", "")
        self.assertFalse(run_capture(app))
        app._stop.assert_called_once()

    def test_potion_waits_for_valid_capture_and_fresh_reading(self):
        run_potion = isolated_methods("ceshi_latest.py", "App", {"_potion_loop"})["_potion_loop"]
        source = SimpleNamespace(grab_action_frame=Mock(return_value=None))
        results = Mock(return_value=(False, None, 0, None, False, 10, 10, time.monotonic() - 1))
        send_key = Mock()
        app = SimpleNamespace(_auto_potion_on=True, _capture_run_paused=False, _frame_source=source,
                              _source_ready=Mock(return_value=(True, "")), _potion_loop=Mock(),
                              root=SimpleNamespace(winfo_exists=lambda: True, after=Mock()),
                              bot=SimpleNamespace(run=True, _detection_thread=SimpleNamespace(get_all_results=results),
                                                  kc=SimpleNamespace(tap=send_key)),
                              hp_thresh_var=Mock(**{"get.return_value": 50}),
                              mp_thresh_var=Mock(**{"get.return_value": 30}),
                              hp_key_var=Mock(**{"get.return_value": "shift"}),
                              mp_key_var=Mock(**{"get.return_value": "end"}),
                              _last_hp_potion=0.0, _last_mp_potion=0.0, log=Mock())

        run_potion(app)
        results.assert_not_called()
        source.grab_action_frame.return_value = object()
        run_potion(app)
        send_key.assert_not_called()
        results.return_value = (*results.return_value[:-1], time.monotonic())
        run_potion(app)
        self.assertEqual([call.args[0] for call in send_key.call_args_list], ["shift", "end"])
        app._last_hp_potion = app._last_mp_potion = 0.
        app.log.reset_mock()
        send_key.return_value = False
        run_potion(app)
        self.assertEqual((app._last_hp_potion, app._last_mp_potion), (0., 0.))
        app.log.assert_not_called()
