from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vision_module.maple_auto_calibration import MapleAutoCalibration


class InlineExecutor:
    def submit(self, callback, *args):
        result = Future()
        result.set_result(callback(*args))
        return result

    def shutdown(self, **kwargs):
        pass


class MapleAutoCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.calibration = MapleAutoCalibration("role")
        self.calibration.executor = InlineExecutor()
        self.addCleanup(self.calibration.close)
        self.frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.candidate = SimpleNamespace(name="owner", bbox=(400, 420, 42, 55),
                                         feet=(421, 475), nameplate_box=(393, 476, 56, 12))
        self.calibration.reader = Mock()
        self.calibration.reader.read_hud.return_value = "owner"
        self.calibration.reader.identify.return_value = self.candidate

    def update(self, time, **settings):
        options = dict(profile_id=None, known_owner=None, usable=False, recently_locked=False)
        options.update(settings)
        return self.calibration.update(self.frame, time, ((.86, self.candidate.bbox),), **options)

    def test_automatic_calibration_requires_three_fresh_owner_observations(self):
        with patch("vision_module.maple_auto_calibration.build_calibration_feature", return_value=[(402, 424),
                   (437, 425), (421, 443)]), patch("vision_module.maple_auto_calibration.save_upstream_calibration",
                                                  return_value=True) as save:
            for time in (1., 1.25, 1.50, 1.50):
                self.assertFalse(self.update(time).saved)
            save.assert_not_called()
            self.assertTrue(self.update(1.75).saved)
        self.assertEqual(save.call_args.kwargs["automatic_owner"], "owner")
        self.assertFalse(save.call_args.kwargs["facing_confirmed"])

    def test_other_player_does_not_write_a_profile_even_when_hud_changes(self):
        self.candidate.name = "bystander"
        profile = dict(profile_id="previous", known_owner="old_owner", usable=True, recently_locked=False)
        with patch("vision_module.maple_auto_calibration.save_upstream_calibration") as save:
            self.assertFalse(self.update(1., **profile).switching)
            self.assertFalse(self.update(1.25, **profile).switching)
            self.assertFalse(self.update(1.50, **profile).switching)
            self.assertFalse(self.update(1.75, **profile).saved)
        save.assert_not_called()

    def test_hidden_hud_can_reuse_a_previously_verified_name(self):
        self.calibration.reader.read_hud.return_value = None
        self.calibration.reader.read_nameplate.return_value = "owner"
        name, identified, inherited = self.calibration._read(self.frame, (), None, None, self.frame, True)
        self.assertEqual((name, identified, inherited), ("owner", self.candidate, "owner"))

    def test_existing_role_can_learn_a_live_appearance_without_replacing_profile(self):
        active = dict(profile_id="saved", known_owner="owner", usable=True, recently_locked=False)
        with patch("vision_module.maple_auto_calibration.save_upstream_calibration") as save:
            self.assertIsNone(self.update(1., **active).nameplate_sample)
            verified = self.update(1.25, **active).nameplate_sample
            self.assertIs(verified[0], self.frame)
            self.assertEqual(verified[1:], (self.candidate.nameplate_box, self.candidate.feet))
        save.assert_not_called()

    def test_source_gap_discards_old_calibration_samples(self):
        with patch.object(self.calibration, "_save") as save:
            for time in (1., 1.25, 1.50, 3., 3.25, 3.50):
                self.assertFalse(self.update(time).saved)
            save.assert_not_called()
