import unittest

from cw_platform_route import safe_foothold_directions


def segment(left, right, y, end_y=None):
    return {"x1": left, "x2": right, "y1": y, "y2": y if end_y is None else end_y}


class SafeFootholdTests(unittest.TestCase):
    def setUp(self):
        self.terrain = {
            "source_pack": {"matches_installed": True}, "minimap": {"mag": 4},
            "segments": [segment(0, 200, 198), segment(200, 400, 198), segment(402, 600, 198)],
            "portals": [],
        }

    def test_prefers_longer_runway_and_stops_at_foothold_gap(self):
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 120), ("right", "left"))
        self.assertEqual(safe_foothold_directions(self.terrain, 340, 120), ("left",))
        self.assertEqual(safe_foothold_directions(self.terrain, 398, 120), ())

    def test_more_than_one_plausible_floor_or_only_slope_is_unsafe(self):
        self.terrain["segments"].append(segment(65, 350, 260))
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 120), ())
        self.terrain["segments"] = [segment(0, 400, 180, 205)]
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 110), ())

    def test_ignores_spawn_points_but_clips_runway_at_actual_portal(self):
        self.terrain["portals"] = [
            {"type": 0, "x": 125, "y": 198}, {"type": 2, "x": 230, "y": 190},
        ]
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 120), ("left",))
        self.assertEqual(safe_foothold_directions(self.terrain, 200, 120), ())

    def test_rejects_untrusted_or_invalid_coordinates(self):
        self.assertEqual(safe_foothold_directions(self.terrain, float("nan"), 120), ())
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 198), ())
        self.terrain["source_pack"]["matches_installed"] = False
        self.assertEqual(safe_foothold_directions(self.terrain, 125, 120), ())

    def test_reported_subway_position_accepts_a_3_point_5_pixel_dot_gap(self):
        # Logged (203,109), projected through the observed Area 3 registration.
        # Nearby fragments of the WZ upper foothold join at x=2405, 2475 and 2565.
        self.terrain["segments"] = [segment(start, end, -167) for start, end in
                                    ((2385, 2405), (2405, 2475), (2475, 2565), (2565, 2655))]
        self.assertEqual(safe_foothold_directions(self.terrain, 2481.8, -223.1), ("right", "left"))


if __name__ == "__main__":
    unittest.main()
