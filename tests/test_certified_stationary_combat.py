import unittest
from types import SimpleNamespace

from test_combat_handoff_simulation import Simulation


class CertifiedStationaryCombatTests(unittest.TestCase):
    def start_combat(self, *, group=False):
        sim = Simulation(9344)
        bot = sim.bot
        pattern = "group" if group else "normal"
        bot.set_attack_pattern(pattern, .10, .20)
        bot.SMART_ATTACK_TIMES = 1
        bot.ATK_BURST_GAP_MIN = bot.ATK_BURST_GAP_MAX = 0.
        bot.normal_attack_interval = (.20, .20)
        if group:
            bot.set_group_attack_key("s", symmetric_key="s")
        sim.keys.ack = (sim.side, sim.clock.now - .30)
        self.presses = []

        def tap(key):
            self.presses.append(key)
            return sim.clock.now + .10

        sim.keys.tap = tap
        self.cast = sim.clock.now
        self.sequence = 0
        self.sim = sim
        self.group = group
        target = sim.sign * 46
        self.offset = (-46, 42) if group else target
        self.observe(0., self.offset, certified=False, confirmed=True)
        if not group:
            self.observe(.20, self.offset, certified=False, confirmed=True)
            self.cast = sim.clock.now
            sim.keys.direction_presses.clear()
        self.assertEqual(len(self.presses), 1)

    def observe(self, elapsed, offsets, *, certified=True, confirmed=False, dead=(), age=None, delay=0.,
                packet_certified=None, epoch=1, observed_epoch=None, provisional=False,
                sequence_override=None, owner_shift=0.):
        self.sequence += 1
        sim = self.sim
        frame_at = self.cast + elapsed - delay
        capture_sequence = self.sequence if sequence_override is None else sequence_override
        owner = (sim.player_x - 13, sim.player_y + owner_shift, 26, 56)
        role = SimpleNamespace(
            bbox=owner, locked=True, predicted=not confirmed, prediction_source="" if confirmed else "world",
            face=sim.side if confirmed else None, face_score=1. if confirmed else 0.,
            face_margin=.3 if confirmed else 0., certified_stationary_world=certified,
            world_prediction_age_s=elapsed - delay, world_prediction_limit_s=1.,
            predicted_feet=None if confirmed else (sim.player_x, sim.player_y + 56 + owner_shift),
        )
        packet = {
            "scope": ("map", epoch), "map_id": "map", "capture_epoch": epoch, "capture_sequence": capture_sequence,
            "capture_ts": frame_at, "captured_mono": frame_at, "owner_bbox": owner,
            "owner_age_s": elapsed - delay if age is None else age, "owner_limit_s": 1.,
            "owner_state": "confirmed" if confirmed else "world",
            "position_source": "confirmed" if confirmed else "world",
            "player_status": "confirmed" if confirmed else "estimated",
            "certified_stationary_world": certified if packet_certified is None else packet_certified,
            "live_mobs": tuple(sim.mob_boxes(offsets)), "dying_mobs": tuple(sim.mob_boxes(dead)),
            "dying_supported": True,
        }
        observation = "group_observation" if self.group else "directional_observation"
        return sim.observe(role.face, offsets if confirmed else None, span=self.cast + elapsed - sim.clock.now,
                           captured_at=frame_at,
                           timing={"capture_epoch": epoch if observed_epoch is None else observed_epoch,
                                   "capture_sequence": capture_sequence, "captured_mono": frame_at},
                           frame_data={"player": role, "map_id": "map", observation: packet,
                                       "group_observation_required": self.group, "provisional_role_frame": provisional})

    def test_certified_directional_followup_is_one_tap_and_keeps_original_deadline(self):
        self.start_combat()
        bot = self.sim.bot
        contact = bot._directional_contact
        self.assertAlmostEqual(contact.stationary_until, self.cast + 1.)
        bot.SMART_ATTACK_TIMES = 3
        self.assertEqual(self.observe(.91, self.offset)["event"], "smart_attack")
        self.assertIs(bot._directional_contact, contact)
        self.assertAlmostEqual(contact.stationary_until, self.cast + 1.)
        self.assertEqual(self.presses, [bot.akey, bot.akey])
        self.assertEqual(self.sim.keys.pending_burst, [])
        self.assertEqual(self.sim.keys.direction_presses, [])
        self.observe(.98, self.offset)
        self.assertEqual(len(self.presses), 2)

    def test_two_certified_repeats_need_separate_frames_and_keep_confirmed_contact(self):
        self.start_combat()
        bot = self.sim.bot
        contact = bot._directional_contact
        self.assertEqual(self.observe(.30, self.offset)["event"], "smart_attack")
        self.assertEqual(self.observe(.55, self.offset)["event"], "smart_attack")
        self.assertNotEqual(self.observe(.84, self.offset)["event"], "smart_attack")
        self.assertEqual(self.presses, [bot.akey] * 3)
        self.assertIs(bot._directional_contact, contact)
        self.assertAlmostEqual(contact.stationary_until, self.cast + 1.)
        self.assertEqual(contact.estimated_attempts, 2)
        self.assertEqual(self.sim.keys.direction_presses, [])

    def test_second_certified_repeat_rejects_duplicate_precapture_death_or_owner_change(self):
        for case in ("duplicate sequence", "capture before first tap", "dying", "owner displaced", "target changed"):
            with self.subTest(case=case):
                self.start_combat()
                self.sim.bot.normal_attack_interval = (.15, .15)
                self.assertEqual(self.observe(.30, self.offset)["event"], "smart_attack")
                offset = self.offset
                options = {}
                if case == "duplicate sequence":
                    options["sequence_override"] = self.sequence
                elif case == "capture before first tap":
                    options["delay"] = .165
                elif case == "dying":
                    options["dead"] = offset
                elif case == "owner displaced":
                    options["owner_shift"] = 10.
                elif case == "target changed":
                    offset += self.sim.sign * 40
                self.assertNotEqual(self.observe(.46, offset, **options)["event"], "smart_attack")
                self.assertEqual(len(self.presses), 2)

    def test_weak_and_certified_repeats_cannot_stack(self):
        for first_certified in (False, True):
            with self.subTest(first_certified=first_certified):
                self.start_combat()
                self.sim.bot.normal_attack_interval = (.14, .14)
                first_at = .22 if first_certified else .15
                if not first_certified:
                    self.sim.bot._smart_burst_until = self.sim.bot._smart_tap_t = self.cast + .14
                    self.sim.bot._normal_next_single_attack_at = self.cast + .14
                self.assertEqual(self.observe(first_at, self.offset, certified=first_certified)["event"], "smart_attack")
                self.assertNotEqual(self.observe(.40, self.offset, certified=not first_certified,
                                                 age=None if not first_certified else .20)["event"], "smart_attack")
                self.assertEqual(len(self.presses), 2)

    def test_failed_first_certified_key_submission_cannot_grant_another(self):
        self.start_combat()
        bot = self.sim.bot
        submit = self.sim.keys.tap
        self.sim.keys.tap = lambda key: None
        self.assertNotEqual(self.observe(.30, self.offset)["event"], "smart_attack")
        self.assertIsNone(bot._directional_contact.certified_receipt)
        self.sim.keys.tap = submit
        self.assertNotEqual(self.observe(.85, self.offset)["event"], "smart_attack")
        self.assertEqual(self.presses, [bot.akey])

    def test_certified_a_rejects_stale_moved_or_dead_evidence(self):
        for case in ("late detection", "expired anchor", "other target", "death", "input",
                     "wrong epoch", "packet mismatch", "provisional"):
            with self.subTest(case=case):
                self.start_combat()
                options = {}
                offsets = self.offset
                if case == "late detection":
                    options["delay"] = .201
                elif case == "expired anchor":
                    options["age"] = 1.01
                elif case == "other target":
                    offsets += self.sim.sign * 32
                elif case == "death":
                    options["dead"] = offsets
                elif case == "input":
                    self.sim.keys.hold(self.sim.side)
                elif case == "wrong epoch":
                    options["observed_epoch"] = 2
                elif case == "packet mismatch":
                    options["packet_certified"] = False
                elif case == "provisional":
                    options["provisional"] = True
                self.assertNotEqual(self.observe(.82, offsets, **options)["event"], "smart_attack")
                self.assertEqual(len(self.presses), 1)

    def test_certified_s_uses_one_single_tap_per_loss_without_refreshing_prior_cast(self):
        self.start_combat(group=True)
        bot = self.sim.bot
        first_cast = bot._symmetric_evidence.last_supported_s_at
        bot.SMART_ATTACK_TIMES = 3
        self.assertEqual(self.observe(.64, self.offset)["event"], "smart_attack")
        self.assertEqual(self.presses, ["s", "s"])
        self.assertEqual(bot._symmetric_evidence.last_supported_s_at, first_cast)
        self.assertEqual(self.sim.keys.pending_burst, [])
        self.observe(.91, self.offset)
        self.observe(.98, self.offset, certified=False)
        self.assertEqual(self.presses, ["s", "s"])
        self.assertEqual(self.sim.keys.direction_presses, [])

    def test_certified_s_requires_two_current_direct_live_targets(self):
        for case in ("one", "zero", "death", "old", "mismatch"):
            with self.subTest(case=case):
                self.start_combat(group=True)
                offsets = self.offset if case not in ("one", "zero") else 42 if case == "one" else ()
                options = {
                    "death": {"dead": 42}, "old": {"delay": .26}, "mismatch": {"packet_certified": False}
                }.get(case, {})
                self.assertNotEqual(self.observe(.67, offsets, **options)["event"], "smart_attack")
                self.assertEqual(self.presses, ["s"])
                self.assertFalse(self.sim.bot._symmetric_evidence.bridge_used)

    def test_same_layer_patrol_uses_current_minimap_while_role_is_lost(self):
        sim = Simulation(2651)
        bot = sim.bot
        bot.set_wps({"layers": [{"waypoints": [(100, 116), (126, 116)]}]})
        bot.tgt = (126, 116)
        bot.blind_attack = False
        sim.observe(None, None, player_visible=False, frame_data={"map_id": "map"})
        for x in (106, 108, 110):
            sim.advance(.10)
            bot._dot_confidence = .95
            bot._dot_sample_at = sim.clock.now
            self.assertEqual(bot._cruise(True, (x, 116))["event"], "nav_horiz")
        self.assertEqual(sim.keys.held, {"right"})
        self.assertEqual(sim.keys.direction_presses, ["right"])
        self.assertEqual(sim.keys.attacks, [])
