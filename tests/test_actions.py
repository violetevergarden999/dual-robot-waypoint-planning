import math
import unittest

import numpy as np

from waypoint_rl.actions import (
    decode_joint_action,
    encode_joint_action,
    route_with_yaws,
)


class ActionTests(unittest.TestCase):
    def test_decode_joint_action_has_two_routes_of_ten_points(self) -> None:
        routes = decode_joint_action(
            np.zeros(40),
            robot_count=2,
            waypoint_count=10,
            minimum_x=-10.0,
            maximum_x=9.2,
            minimum_y=-10.0,
            maximum_y=9.2,
        )
        self.assertEqual([len(route) for route in routes], [10, 10])
        self.assertEqual(routes[0][0], (-0.40000000000000036, -0.40000000000000036))

    def test_last_yaw_uses_last_incoming_segment(self) -> None:
        route = route_with_yaws([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
        self.assertTrue(math.isclose(route[0].yaw, 0.0))
        self.assertTrue(math.isclose(route[1].yaw, math.pi / 2.0))
        self.assertTrue(math.isclose(route[2].yaw, math.pi / 2.0))

    def test_world_route_encoding_round_trips_through_action_decoder(self) -> None:
        source = [
            [(float(index), -1.0) for index in range(10)],
            [(float(index), 1.0) for index in range(10)],
        ]
        action = encode_joint_action(
            source,
            waypoint_count=10,
            minimum_x=-10.0,
            maximum_x=10.0,
            minimum_y=-10.0,
            maximum_y=10.0,
        )
        decoded = decode_joint_action(
            action,
            robot_count=2,
            waypoint_count=10,
            minimum_x=-10.0,
            maximum_x=10.0,
            minimum_y=-10.0,
            maximum_y=10.0,
        )
        np.testing.assert_allclose(decoded, source, atol=1e-6)

    def test_overlapping_adjacent_points_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            route_with_yaws([(0.0, 0.0), (0.0, 0.0)])


if __name__ == "__main__":
    unittest.main()
