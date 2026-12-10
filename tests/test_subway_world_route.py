from copy import deepcopy
import json
from pathlib import Path
import unittest

from cw_route_preview import draft_world_route
from map_title_match import MinimapRegistration


CATALOG = Path(__file__).resolve().parents[1] / "地图数据.json"


def horizontal(x1, x2, y):
    return {"x1": x1, "x2": x2, "y1": y, "y2": y}


class SubwayWorldRouteTests(unittest.TestCase):
    def setUp(self):
        maps = json.loads(CATALOG.read_text(encoding="utf-8-sig"))["maps"]
        self.route = maps["[010003066] Line 2 <Area 1>"]["cw_world_route"]
        self.terrain = {
            "schema_version": 1,
            "map_id": "010003066",
            "source_pack": {"matches_installed": True, "sha256": self.route["source_pack_sha256"]},
            "minimap": {"asset_width": 266, "asset_height": 66, "world_width": 4270,
                        "world_height": 1060, "mag": 4, "center_x": 694, "center_y": 464},
            "segments": [horizontal(-305, 3185, 323), horizontal(-305, 3185, 198),
                         horizontal(150, 366, 261), horizontal(974, 1190, 261),
                         horizontal(2178, 2394, 261), horizontal(-180, 335, -167)],
            "ladder_ropes": [{"id": index, "x": x, "y1": 200, "y2": 307}
                             for index, x in ((14, 19), (15, 916), (13, 1991), (12, 2644))],
            "portals": [{"type": 2, "x": -264, "y": 197}, {"type": 1, "x": 3096, "y": 158}],
        }
        self.region = {"left": 3, "top": 1, "width": 295, "height": 212}
        self.registration = MinimapRegistration(23, 103, 266, 66, .91)
        self.observed = (120., 145.5, .89)

    def result(self):
        return draft_world_route(self.terrain, self.route, self.registration, self.region, self.observed)

    def test_projects_both_floors_with_the_same_known_foot_offset(self):
        route = self.result()
        self.assertIsNotNone(route)
        self.assertEqual(route["layers"][0]["waypoints"], [[57, 146], [120, 146], [188, 146], [243, 146]])
        self.assertEqual(route["layers"][1]["waypoints"], [[57, 138], [120, 138], [188, 138], [243, 138]])
        self.assertEqual(route["layers"][0]["climb_points"], [[65, 146], [121, 146], [188, 146], [229, 146]])
        self.assertEqual(route["rope_tops"], [[65, 138], [121, 138], [188, 138], [229, 138]])
        self.assertEqual(route["layer_bounds"], [142])
        self.assertEqual(route["layers"][1]["drop_xs"], [57, 102, 151, 181, 235])
        self.assertTrue(route["recorded_route"])
        self.observed = (120., 145.5 - 125/16, .89)
        self.assertEqual(self.result(), route)

    def test_refuses_weak_or_cropped_registration_and_weak_yellow_dot(self):
        self.region["width"] = 237
        self.assertIsNone(self.result())
        self.region["width"] = 295
        self.registration = MinimapRegistration(23, 103, 266, 66, .72)
        self.assertIsNone(self.result())
        self.registration = MinimapRegistration(23, 103, 266, 66, .91)
        self.observed = (120., 145.5, .69)
        self.assertIsNone(self.result())

    def test_projected_route_preserves_every_waypoint_on_each_floor(self):
        for layer in self.route["layers"]:
            layer["waypoints"] = [[x, layer["ground_y"]] for x in range(-100, 2900, 200)]
        route = self.result()
        self.assertIsNotNone(route)
        for layer in route["layers"]:
            self.assertEqual(len(layer["waypoints"]), 15)

    def test_refuses_when_two_surfaces_could_match_or_dot_is_on_unplanned_island(self):
        # Ground and the intermediate shelf both project 4-9 px below this dot.
        self.observed = (80., 142.7, .91)
        self.assertIsNone(self.result())
        self.observed = (64., 115., .89)
        self.assertIsNone(self.result())

    def test_refuses_an_island_at_the_same_height_as_the_route(self):
        self.terrain["segments"].append(horizontal(-600, -450, 323))
        self.observed = (32., 145.5, .89)
        self.assertIsNone(self.result())

    def test_refuses_portal_mismatch_wrong_pack_invalid_ladder_and_ledge_drop(self):
        exact = deepcopy(self.route)
        self.route["layers"][1]["drop_xs"].append(360)
        self.assertIsNone(self.result())
        self.route = deepcopy(exact)
        self.route["layers"][0]["ladders"][0]["foot"][0] += 1
        self.assertIsNone(self.result())
        self.route = deepcopy(exact)
        self.route["source_pack_sha256"] = "mismatch"
        self.assertIsNone(self.result())
        self.route = deepcopy(exact)
        self.terrain["portals"].append({"type": 2, "x": 1024, "y": 198})
        self.assertIsNone(self.result())

    def test_ordered_projection_preserves_direction_and_checks_all_links(self):
        self.route["ordered_waypoints"] = True
        middle = self.route["layers"][1]
        middle["waypoints"].reverse()
        middle["ladders"] = [{"id": 18, "foot": [1000, 198], "top": [1000, 13]}]
        self.route["layers"].append({"ground_y": 13, "waypoints": [[-90, 13], [1400, 13]], "drop_xs": [320]})
        self.terrain["segments"].append(horizontal(-305, 1600, 13))
        self.terrain["ladder_ropes"].append({"id": 18, "x": 1000, "y1": 15, "y2": 181})
        projected = self.result()
        self.assertTrue(projected["ordered_waypoints"])
        self.assertEqual(projected["layer_bounds"], [142, 132])
        self.assertGreater(projected["layers"][1]["waypoints"][0][0], projected["layers"][1]["waypoints"][-1][0])
        self.assertEqual(len(projected["rope_tops"]), 5)
        self.terrain["segments"].append(horizontal(240, 400, 120))
        self.assertIsNone(self.result())
