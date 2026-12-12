from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json

import cv2
import numpy as np

from vision_module.maple_auto_identity import AutoRoleIdentity
from vision_module.maple_pose_capture import PoseCapture, pose_plan, select_motion
from vision_module.standalone_role import StandaloneRoleTracker
from vision_module.standalone_role_assets import StandaloneRoleAssets
from vision_module.player_localization_standalone.src.vision.player_localizer import PlayerLocalizer


def scene():
    frame = np.full((768, 1366, 3), 45, np.uint8)
    for origin in [(367, 760), (611, 503)]:
        cv2.putText(frame, "Player", origin, cv2.FONT_HERSHEY_SIMPLEX, .42, (243, 243, 243), 1)
    frame[394:490, 600:668] = np.random.default_rng(61).integers(12, 160, (96, 68, 3), dtype=np.uint8)
    return frame


class PoseTests(TestCase):
    def setUp(self):
        self.frame = scene()
        self.reader = AutoRoleIdentity()
        self.reader.read_nameplate = Mock(return_value="player")
        self.keys = Mock(input_available=True, _alert_inputs_paused=False)
        self.keys.get_pressed.return_value = ["left", "right", "d", "a", "s"]
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.assets = StandaloneRoleAssets(Path(home.name))
        self.panel = SimpleNamespace(standalone_role_assets=self.assets, collect_role_poses=Mock(),
                                     role_pose_frame=Mock(return_value=None))
        self.actions = pose_plan("D", "A", "group", "S")
        self.task = PoseCapture(self.panel, self.keys, self.actions)
        self.task.reader = self.reader

    def test_mist_normalization_preserves_label_and_source(self):
        from vision_module.standalone_role_assets import _clear_nameplate_glare, NameplateIdentity
        normal = self.frame[492:506, 605:657]
        mist = cv2.addWeighted(normal, .56, np.full_like(normal, 250), .44, 0)
        original = mist.copy()
        template = _clear_nameplate_glare(mist)
        self.assertTrue(np.array_equal(original, mist))
        self.assertLess(template.mean(), mist.mean())
        for crop in (normal, mist):
            self.assertTrue(NameplateIdentity(template).assess(crop)["complete"])

    def test_automatic_identity_without_character_boxes_and_duplicate_rejection(self):
        c = self.reader.identify(self.frame, (), "player")
        self.assertIsNotNone(c)
        self.assertLess(abs(c.feet[0]-631), 6)
        self.assertIsNone(self.reader.identify(self.frame, (), "player", minimap_box=(550, 450, 150, 100)))
        cv2.putText(self.frame, "Player", (850, 503), cv2.FONT_HERSHEY_SIMPLEX, .42, (243, 243, 243), 1)
        self.assertIsNone(self.reader.identify(self.frame, (), "player"))

    def test_wrong_name_never_starts_actions(self):
        self.reader.read_nameplate.return_value = "other"
        self.assertIsNone(self.reader.identify(self.frame, (), "player"))
        self.keys.input_available = False
        self.task.run()
        self.keys.hold.assert_not_called()
        self.assertIsNone(self.assets.active()[0])

    def test_passive_startup_does_not_wait_for_yolo(self):
        tracker = StandaloneRoleTracker(self.assets)
        self.addCleanup(tracker.close)
        tracker.reader = self.reader
        tracker.reader.read_hud = Mock(return_value="player")
        for i in range(4):
            saved = tracker._auto_calibrate(self.frame, 1+i*.3, (), None, None, None, 1, False)
            if saved:
                break
            tracker.job[0].result(timeout=3)
        self.assertTrue(saved)
        self.assertEqual(self.assets.active()[1], "player")
        self.keys.hold.assert_not_called()

    def test_cleanup_protects_current_manual_other_owners_and_unmanaged_files(self):
        import shutil
        self.test_passive_startup_does_not_wait_for_yolo()
        current = self.assets.active()[0]
        directories = []
        for i in range(7):
            target = current.parent / f"profile-{i:032x}"
            shutil.copytree(current, target)
            directories.append(target)
            meta = target / "player_profile.json"
            data = json.loads(meta.read_text(encoding="utf-8"))
            data.update(created_at=i, automatic_owner="another" if i == 2 else "player",
                        facing_confirmed=i==1)
            meta.write_text(json.dumps(data),encoding="utf-8")
        (directories[0]/"keep.txt").write_text("private",encoding="utf-8")
        self.assertEqual(self.assets.cleanup(), 2)
        self.assertEqual(self.assets.cleanup(keep=1), 2)
        self.assertTrue(all(d.is_dir() for d in directories[:3]))
        self.assertEqual(self.assets.active()[0], current)
        self.assertTrue(current.is_dir())

    def test_attack_keys_follow_mode_not_random_secondary_skill(self):
        self.assertEqual([a[2] for a in self.actions], ["left", "right", "d", "a", "s"])
        self.assertEqual([a[2] for a in pose_plan("alt", "f", "normal", "g")],
                         ["left", "right", "alt", "f"])
        for key in ("", "A", "D", "left"):
            with self.assertRaises(ValueError):
                pose_plan("d", "a", "group", key)

    def test_cancel_mid_hold_releases_key(self):
        self.keys.hold.side_effect = lambda _: self.task.cancel.set()
        with patch("vision_module.maple_pose_capture.time") as clock:
            clock.monotonic.return_value = self.task.last_seen = 1.
            with self.assertRaisesRegex(RuntimeError, "取消"):
                self.task.perform(self.actions[0], None)
        self.keys.release.assert_called_once_with("left")

    def test_stale_capture_during_motion_releases_and_does_not_save(self):
        with patch("vision_module.maple_pose_capture.time") as clock:
            self.task.last_seen = 1.
            clock.monotonic.side_effect = [1., 1., 1., 1.04, 1.55]
            with self.assertRaisesRegex(RuntimeError, "画面中断"):
                self.task.perform(self.actions[0], None)
        self.keys.release.assert_called_once_with("left")
        self.assertIsNone(self.assets.active()[0])

    def test_frozen_pose_and_failed_jump_rejected(self):
        body = self.frame[394:490,600:668]
        still = (630, 490), body
        changed = (630, 490), cv2.flip(body, 1)
        self.assertFalse(select_motion("attack", still, [still]*5))
        self.assertFalse(select_motion("jump", still, [changed]*5))

    def test_three_distinct_phases_survive_duplicate_suppression(self):
        still = (630, 490), self.frame[394:490,600:668]
        frames = [((630, 490), np.random.default_rng(i//4).integers(15, 160, (68,68,3), dtype=np.uint8))
                  for i in range(12)]
        self.assertEqual(len(select_motion("attack", still, frames)), 3)
        self.assertEqual(len(select_motion("attack", still, frames[:4])), 1)

    def test_group_flash_cannot_replace_the_character(self):
        body = self.frame[394:490,600:668]
        still = (630, 490), body
        changed = (630, 490), cv2.flip(body, 1)
        flash = body.copy()
        flash[-54:-20, 12:-12] = (220, 255, 220)
        glare = (630, 490), flash
        self.assertFalse(select_motion("group_attack", still, [glare]*6))
        self.assertIs(select_motion("group_attack", still, [changed]*2+[glare]*6)[0], changed[1])

    def test_group_capture_releases_both_skills_and_reloads_pose_evidence(self):
        role = self.reader.identify(self.frame, (), "player")
        sample = (1., self.frame, role)
        self.task.confirm = Mock(side_effect=[[sample]*3, [sample]])
        t = [1.]
        def wait(dt):
            t[0] += max(.05, dt)
        self.task.cancel.wait = wait
        poses = [np.random.default_rng(i).integers(15, 200, (68, 68, 3), dtype=np.uint8)
                 for i in range(5)]
        def observe():
            self.task.last_seen = self.task.last_stamp = t[0]
            i = self.keys.hold.call_count-1
            if i >= 3 and t[0]-pressed_at[-1] > (4.0 if i == 3 else 1.):
                return (630,490), poses[2]
            return [(609,490), (630,490), (630,450), (630,490), (630,490)][i], poses[i]
        self.task.observe = observe
        pressed_at = []
        self.keys.hold.side_effect = lambda key: pressed_at.append(t[0])
        with patch("vision_module.maple_pose_capture.time") as clock:
            clock.monotonic.side_effect = lambda: t[0]
            self.task.run()
        self.assertTrue(self.task.success, self.task.status)
        self.assertGreaterEqual(pressed_at[1]-pressed_at[0], 1.65)
        self.assertGreaterEqual(pressed_at[4]-pressed_at[3], 4.30)
        self.assertEqual(self.keys.hold.call_args_list, self.keys.release.call_args_list)
        self.assertEqual([c.args[0] for c in self.keys.hold.call_args_list], ["left","right","d","a","s"])
        profile = self.assets.active()[0]
        data = json.loads((profile/"player_profile.json").read_text(encoding="utf-8"))
        self.assertEqual(set(data["skill_sequences"]), {"attack", "group_attack"})
        self.assertTrue((profile/data["skill_sequences"]["attack"][0]).is_file())
        self.assertEqual(data["pose_keys"]["group_attack"], "s")
        self.assertEqual(data["pose_keys"]["attack"], "a")
        self.assertEqual(len(data["pose_templates"]), 5)
        self.assertGreater(data["pose_frame_counts"]["group_attack"], 2)
        self.assertGreater(data["pose_frame_counts"]["attack"], 2)
        self.assertTrue((profile/"player_hat.png").is_file())
        self.assertTrue((profile/"player_body.png").is_file())
        self.assertEqual(len(PlayerLocalizer(str(profile)).feature_identity.pose_references), 5)
