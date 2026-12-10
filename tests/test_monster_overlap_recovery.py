import unittest
from random import Random

from vision_module.monster_overlap import MonsterOverlapRecovery


class MonsterOverlapRecoveryTests(unittest.TestCase):
    CASES = ("visible_partial", "cold_start", "complete_occlusion", "wrong_location", "weak_expiry", "duplicate")

    def test_holdout(self):
        for case in self.CASES:
            with self.subTest(case=case):
                rng = Random(908129)
                passes = sum(self.run_episode(case, rng) for _ in range(180))
                print(f"{case}: {passes}/180")
                self.assertGreaterEqual(passes / 180, 0.98)

    @staticmethod
    def run_episode(case, rng):
        recovery = MonsterOverlapRecovery()
        x, y = rng.randint(100, 1000), rng.randint(190, 580)
        w, h = rng.randint(24, 62), rng.randint(30, 70)
        dx = rng.randint(-4, 4)
        player = (x + rng.randint(-12, 12), y - 6, 45, 70)

        def box(confidence, tick, ox=0, oy=0):
            return (confidence, x + dx * tick + ox, y + oy, w, h)

        if case == "cold_start":
            return not recovery.update([], [box(0.21, 1)], player)

        recovery.update([box(0.76, 0)], [], player)
        recovery.update([box(0.71, 1)], [], player)
        if not recovery.wants_weak(player):
            return False

        if case == "visible_partial":
            weak = box(rng.uniform(0.05, 0.23), 2, rng.randint(-3, 3), rng.randint(-3, 3))
            return recovery.update([], [weak], player) == [weak]
        if case == "complete_occlusion":
            return not recovery.update([], [], player)
        if case == "wrong_location":
            distractor = box(0.20, 2, oy=rng.choice((-1, 1)) * rng.randint(18, 55))
            return not recovery.update([], [distractor], player)
        if case == "weak_expiry":
            first, second, third = [box(0.11, tick) for tick in (2, 3, 4)]
            return (recovery.update([], [first], player) == [first]
                    and recovery.update([], [second], player) == [second]
                    and not recovery.update([], [third], player))
        strong = box(0.82, 2)
        return not recovery.update([strong], [box(0.17, 2, 1, -1)], player)


if __name__ == "__main__":
    unittest.main()
