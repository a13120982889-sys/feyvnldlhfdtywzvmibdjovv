import unittest

from cw_route_recorder import RouteRecorder


def record(*sections):
    recorder = RouteRecorder()
    for index, point in enumerate(point for section in sections for point in section):
        recorder.observe(index * .2, point)
    return recorder


class RouteRecorderTests(unittest.TestCase):
    def test_two_henesys_levels_and_center_rope(self):
        recorder = record(
            [(x, 199) for x in range(71, 116, 2)],
            [(116, y) for y in (199, 197, 195, 193, 191, 189, 187, 185, 183, 181)],
            [(x, 181) for x in range(116, 94, -2)],
            [(x, 181) for x in range(98, 137, 2)],
            [(136, y) for y in (183, 188, 193, 199)],
            [(x, 199) for x in range(138, 149, 2)],
        )
        self.assertEqual(recorder.build(), {
            'layers': [
                {'waypoints': [[71, 199], [148, 199]], 'climb_points': [[116, 199]]},
                {'waypoints': [[96, 181], [136, 181]], 'climb_points': []},
            ],
            'layer_bounds': [190],
            'rope_tops': [[116, 181]],
            'jump_points': [],
        })

    def test_wide_minimap_preserves_route_past_old_right_edge(self):
        recorder = record(
            [(x, 225) for x in range(210, 259, 2)],
            [(258, y) for y in range(223, 206, -2)],
            [(x, 207) for x in range(256, 277, 2)],
            [(276, y) for y in (211, 217, 222, 225)],
            [(x, 225) for x in range(278, 291, 2)],
        )
        draft = recorder.build()
        self.assertEqual(draft['layers'], [
            {'waypoints': [[210, 225], [290, 225]], 'climb_points': [[258, 225]]},
            {'waypoints': [[256, 207], [276, 207]], 'climb_points': []},
        ])
        self.assertEqual(draft['rope_tops'], [[258, 207]])

    def test_long_floor_records_more_than_four_observed_waypoints(self):
        recorder = record([(x, 145) for x in range(10, 402, 2)])
        points = recorder.build()["layers"][0]["waypoints"]
        self.assertGreater(len(points), 4)
        self.assertEqual(points[0], [10, 145])
        self.assertEqual(points[-1], [400, 145])
        self.assertTrue(all(b[0] - a[0] >= 48 for a, b in zip(points, points[1:])))

    def test_rejects_coordinates_outside_reference_frame_without_clamping(self):
        recorder = record([(1362, 766), (1363, 766), (1362, 767), (1362.8, 766),
                           (-1, 100), (float('nan'), 100), (float('inf'), 100)])
        self.assertEqual(recorder.samples, [(0., 1362, 766)])

    def test_same_level_jump_arc_does_not_make_a_floor(self):
        recorder = record(
            [(x, 199) for x in range(70, 91, 2)],
            [(91, 196), (93, 193), (95, 194), (97, 196), (98, 199)],
            [(x, 199) for x in range(100, 115, 2)],
        )
        draft = recorder.build()
        self.assertEqual(draft['layers'], [{'waypoints': [[70, 199], [114, 199]], 'climb_points': []}])
        self.assertEqual(draft['layer_bounds'], [])
        self.assertEqual(draft['jump_points'], [{'kind': 'right', 'x': 90, 'y': 199}])

    def test_jump_is_optional_if_same_span_was_walked(self):
        recorder = record(
            [(x, 199) for x in range(70, 91, 2)],
            [(91, 196), (93, 193), (95, 194), (97, 196), (98, 199)],
            [(x, 199) for x in range(100, 115, 2)],
            [(x, 199) for x in range(112, 69, -2)],
        )
        self.assertEqual(recorder.build()['jump_points'], [])

    def test_variable_sampling_and_marker_jitter_do_not_split_floors(self):
        recorder = RouteRecorder()
        moment = 20.0
        track = (
            [(x, 199 + (i % 3) - 1) for i, x in enumerate(range(76, 117, 2))]
            + [(116 + i % 2, y) for i, y in enumerate(range(197, 180, -2))]
            + [(x, 181 + (i % 3) - 1) for i, x in enumerate(range(116, 139, 2))]
        )
        for i, point in enumerate(track):
            moment += (.12, .19, .27)[i % 3]
            recorder.observe(moment, None if i == 24 else point)
        draft = recorder.build()
        self.assertEqual(len(draft['layers']), 2)
        self.assertEqual(draft['layer_bounds'], [190])
        self.assertEqual(draft['layers'][0]['climb_points'], [[116, 199]])
        self.assertEqual(draft['rope_tops'], [[116, 181]])

    def test_only_downward_transition_is_not_a_climb(self):
        recorder = record(
            [(x, 181) for x in range(96, 117, 2)],
            [(116, y) for y in (185, 190, 195, 199)],
            [(x, 199) for x in range(118, 137, 2)],
        )
        with self.assertRaisesRegex(ValueError, '上行'):
            recorder.build()

    def test_horizontal_rising_motion_does_not_make_a_rope(self):
        recorder = record(
            [(x, 199) for x in range(96, 117, 2)],
            [(116 + 2 * i, 199 - 2 * i) for i in range(1, 10)],
            [(x, 181) for x in range(136, 157, 2)],
        )
        with self.assertRaisesRegex(ValueError, '上行'):
            recorder.build()

    def test_marker_occlusion_cannot_join_motion_across_a_gap(self):
        recorder = record(
            [(x, 199) for x in range(71, 92, 2)],
            [None] * 5,
            [(x, 181) for x in range(95, 116, 2)],
        )
        with self.assertRaisesRegex(ValueError, '没录到'):
            recorder.build()

    def test_ending_halfway_up_the_rope_requires_finishing_route(self):
        recorder = record(
            [(x, 199) for x in range(71, 116, 2)],
            [(116, y) for y in (199, 197, 195, 193, 191, 189)],
        )
        with self.assertRaisesRegex(ValueError, '结束时还在跨层'):
            recorder.build()

    def test_low_motion_or_spikes_cannot_build_a_route(self):
        stalled = record([(71, 199)] * 9)
        with self.assertRaisesRegex(ValueError, '巡航点'):
            stalled.build()
        slipped = record([(x, 199) for x in range(71, 92, 2)], [(155, 181)])
        with self.assertRaisesRegex(ValueError, '没录到'):
            slipped.build()


if __name__ == '__main__':
    unittest.main()
