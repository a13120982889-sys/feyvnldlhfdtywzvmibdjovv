import unittest

from cw_route_preview import draft_same_platform_endpoint, render_reference_terrain
from map_title_match import MinimapRegistration


def horizontal(x1, x2, y=320):
    return {"x1": x1, "x2": x2, "y1": y, "y2": y}


class ReferenceTerrainRenderTests(unittest.TestCase):
    def test_upper_walk_markers_are_drawn_above_route_lines(self):
        terrain = {
            "terrain_extents": {"left": 0, "top": 0, "right": 680, "bottom": 200},
            "segments": [horizontal(0, 680, 160), horizontal(80, 580, 40)],
        }
        route = {
            "platforms": {"ground": {"y": 160}, "top": {"y": 40}},
            "steps": [["ground", 100, "drop"], ["top", 100, "climb"], ["top", 240], ["top", 420]],
        }

        original = render_reference_terrain(terrain)
        annotated = render_reference_terrain(terrain, platform_route=route)

        self.assertEqual(original.size, annotated.size)
        for world_x in (240, 420):
            screen_x, screen_y = world_x + 12, 52
            self.assertNotEqual(original.getpixel((screen_x, screen_y - 1)), (99, 230, 202))
            self.assertEqual(annotated.getpixel((screen_x, screen_y - 1)), (99, 230, 202))
        self.assertEqual(annotated.getpixel((112, 50)), (233, 182, 106))


class SamePlatformDraftTests(unittest.TestCase):
    def setUp(self):
        self.registration = MinimapRegistration(26, 72, 108, 91, .92)
        self.region = {"left": 3, "top": 1, "width": 237, "height": 212}
        self.terrain = {
            "map_id": "010004132",
            "minimap": {"mag": 4, "center_x": 0, "center_y": 0,
                        "asset_width": 108, "asset_height": 91, "world_width": 1728, "world_height": 1456},
            "segments": [horizontal(0, 600), horizontal(600, 1440)],
            "portals": [],
        }

    def endpoint(self):
        return draft_same_platform_endpoint(self.terrain, self.registration, self.region, (70, 85))

    def test_contiguous_flat_terrain_extends_the_route_at_the_manually_anchored_height(self):
        self.assertEqual(self.endpoint(), [50, 85])

    def test_verified_grave_reference_can_extend_a_manual_anchor(self):
        self.terrain["map_id"] = "010006121"
        self.assertEqual(self.endpoint(), [50, 85])
        self.terrain["map_id"] = "010006122"
        self.assertIsNone(self.endpoint())

    def test_gap_and_ambiguous_platform_height_require_manual_points(self):
        self.terrain["segments"].append(horizontal(0, 1400, 304))
        self.assertIsNone(self.endpoint())
        self.terrain["segments"] = [horizontal(0, 680), horizontal(700, 950)]
        self.assertIsNone(self.endpoint())

    def test_draft_does_not_cross_portal_and_can_use_clear_side(self):
        self.terrain["portals"] = [{"type": 2, "x": 528, "y": 320}]
        self.assertEqual(self.endpoint(), [90, 85])
        self.terrain["portals"].append({"type": 2, "x": 990, "y": 320})
        self.assertIsNone(self.endpoint())
