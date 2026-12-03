from pathlib import Path
import math
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROS_PACKAGE_ROOT = PROJECT_ROOT / "ros2_ws" / "src" / "waypoint_rl_sim"
sys.path.insert(0, str(ROS_PACKAGE_ROOT))

from waypoint_rl_sim.occupancy_grid_los import OccupancyGridGeometry  # noqa: E402
from waypoint_rl_sim.trajectory_state import (  # noqa: E402
    JointTrajectoryAccumulator,
    TrajectoryPose,
    coherent_summary_time,
    euclidean_distance_to_true,
)


def make_grid(width: int = 20, height: int = 20) -> OccupancyGridGeometry:
    cells = np.zeros((height, width), dtype=np.int16)
    cells[0, :] = 100
    cells[-1, :] = 100
    cells[:, 0] = 100
    cells[:, -1] = 100
    return OccupancyGridGeometry(
        width,
        height,
        0.1,
        0.0,
        0.0,
        0.0,
        tuple(int(value) for value in cells.ravel()),
    )


def pose(x: float, y: float, omega: float = 0.0) -> TrajectoryPose:
    return TrajectoryPose(x, y, 0.0, omega)


class EuclideanDistanceFieldTests(unittest.TestCase):
    def test_exact_transform_matches_brute_force(self) -> None:
        mask = np.zeros((6, 8), dtype=bool)
        mask[1, 2] = True
        mask[4, 6] = True
        actual = euclidean_distance_to_true(mask)
        occupied = np.argwhere(mask)
        expected = np.empty_like(actual)
        for row in range(mask.shape[0]):
            for col in range(mask.shape[1]):
                expected[row, col] = min(
                    math.hypot(row - point[0], col - point[1])
                    for point in occupied
                )
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_unknown_cells_are_nonfree(self) -> None:
        grid = make_grid()
        data = list(grid.data)
        data[10 * grid.width + 10] = -1
        unknown_grid = OccupancyGridGeometry(
            grid.width,
            grid.height,
            grid.resolution,
            grid.origin_x,
            grid.origin_y,
            grid.origin_yaw,
            tuple(data),
        )
        accumulator = JointTrajectoryAccumulator(unknown_grid, robot_radius_m=0.12)
        accumulator.start(0.0)
        accumulator.update(
            0.0,
            {"robot1": pose(1.05, 1.05), "robot2": pose(1.7, 1.7)},
        )
        self.assertEqual(
            accumulator.collision_reason,
            "robot_obstacle_collision:robot1",
        )


class JointTrajectoryAccumulatorTests(unittest.TestCase):
    def test_ros_summary_time_is_clamped_without_relaxing_accumulator(self) -> None:
        self.assertEqual(coherent_summary_time(10.0, 10.1), 10.1)
        self.assertEqual(coherent_summary_time(10.2, 10.1), 10.2)
        self.assertIsNone(coherent_summary_time(None, 10.1))

        accumulator = JointTrajectoryAccumulator(make_grid())
        accumulator.start(0.0)
        accumulator.update(
            1.0,
            {"robot1": pose(0.5, 0.5), "robot2": pose(1.5, 1.5)},
        )
        with self.assertRaisesRegex(ValueError, "must not precede"):
            accumulator.summary(0.9)

    def test_accumulates_normalized_metrics_and_excludes_parked_waiting(self) -> None:
        accumulator = JointTrajectoryAccumulator(
            make_grid(),
            robot_radius_m=0.05,
            desired_edge_clearance_m=0.20,
            episode_timeout_s=10.0,
            nominal_linear_speed_mps=1.0,
        )
        accumulator.start(0.0)
        accumulator.update(
            0.0,
            {"robot1": pose(0.5, 0.5), "robot2": pose(1.5, 1.5)},
        )
        accumulator.update(
            1.0,
            {"robot1": pose(0.7, 0.5, 0.5), "robot2": pose(1.5, 1.3)},
        )
        accumulator.deactivate_robot("robot1")
        accumulator.update(
            2.0,
            {"robot1": pose(0.7, 0.5, 1.0), "robot2": pose(1.5, 1.1)},
        )
        summary = accumulator.summary()
        self.assertAlmostEqual(summary.elapsed_s, 2.0)
        self.assertAlmostEqual(summary.total_length_m, 0.6)
        self.assertAlmostEqual(summary.normalized_time, 0.2)
        self.assertAlmostEqual(summary.normalized_length, 0.03)
        self.assertAlmostEqual(summary.active_robot_time_s, 3.0)
        self.assertAlmostEqual(summary.normalized_smoothness, 1.0 / 6.0)
        self.assertIsNone(summary.collision_reason)

    def test_robot_collision_is_monitored_after_one_robot_parks(self) -> None:
        accumulator = JointTrajectoryAccumulator(make_grid(), robot_radius_m=0.12)
        accumulator.start(0.0)
        accumulator.update(
            0.0,
            {"robot1": pose(0.5, 0.5), "robot2": pose(1.5, 0.5)},
        )
        accumulator.deactivate_robot("robot1")
        accumulator.update(
            1.0,
            {"robot1": pose(0.5, 0.5), "robot2": pose(0.70, 0.5)},
        )
        self.assertEqual(accumulator.collision_reason, "robot_robot_collision")

    def test_outside_map_is_an_obstacle_collision(self) -> None:
        accumulator = JointTrajectoryAccumulator(make_grid())
        accumulator.start(0.0)
        accumulator.update(
            0.0,
            {"robot1": pose(-0.1, 0.5), "robot2": pose(1.5, 1.5)},
        )
        self.assertEqual(
            accumulator.collision_reason,
            "robot_obstacle_collision:robot1",
        )


if __name__ == "__main__":
    unittest.main()
