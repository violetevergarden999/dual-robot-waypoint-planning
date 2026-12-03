"""ROS-independent trajectory metrics and geometric collision monitoring."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .execution_state import ROBOT_NAMES
from .occupancy_grid_los import OccupancyGridGeometry


@dataclass(frozen=True)
class TrajectoryPose:
    x: float
    y: float
    yaw: float
    angular_velocity_z: float


@dataclass(frozen=True)
class TrajectorySummary:
    elapsed_s: float
    total_length_m: float
    normalized_time: float
    normalized_length: float
    normalized_clearance_penalty: float
    normalized_smoothness: float
    minimum_edge_clearance_m: float
    collision_reason: str | None
    active_robot_time_s: float


def coherent_summary_time(
    requested_time_s: float | None,
    latest_sample_time_s: float | None,
) -> float | None:
    """Prevent asynchronous ROS clock snapshots from moving a summary backwards."""
    if requested_time_s is None or latest_sample_time_s is None:
        return requested_time_s
    return max(requested_time_s, latest_sample_time_s)


class NonfreeDistanceField:
    """Conservative distance from a robot center to nonfree cell geometry."""

    def __init__(self, grid: OccupancyGridGeometry) -> None:
        self.grid = grid
        nonfree = np.asarray(grid.data, dtype=np.int16).reshape(
            grid.height, grid.width
        ) != 0
        if not np.any(nonfree):
            raise ValueError("The occupancy grid must contain at least one nonfree cell.")
        self._center_distance_cells = euclidean_distance_to_true(nonfree)
        self._cell_half_diagonal_m = math.sqrt(2.0) * grid.resolution / 2.0

    def edge_clearance_m(self, x: float, y: float, robot_radius_m: float) -> float:
        cell = self.grid.world_to_cell(x, y)
        if cell is None:
            return -math.inf
        row, col = cell
        center_distance_m = (
            float(self._center_distance_cells[row, col]) * self.grid.resolution
        )
        return center_distance_m - self._cell_half_diagonal_m - robot_radius_m


class JointTrajectoryAccumulator:
    """Accumulate two-robot terminal metrics from actual odometry samples."""

    def __init__(
        self,
        grid: OccupancyGridGeometry,
        *,
        distance_field: NonfreeDistanceField | None = None,
        robot_radius_m: float = 0.12,
        desired_edge_clearance_m: float = 0.18,
        max_angular_speed_rps: float = 1.0,
        episode_timeout_s: float = 420.0,
        nominal_linear_speed_mps: float = 0.20,
    ) -> None:
        for value, name in (
            (robot_radius_m, "robot_radius_m"),
            (desired_edge_clearance_m, "desired_edge_clearance_m"),
            (max_angular_speed_rps, "max_angular_speed_rps"),
            (episode_timeout_s, "episode_timeout_s"),
            (nominal_linear_speed_mps, "nominal_linear_speed_mps"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if distance_field is not None and distance_field.grid != grid:
            raise ValueError("distance_field does not belong to the supplied grid.")
        self.distance_field = (
            NonfreeDistanceField(grid) if distance_field is None else distance_field
        )
        self.robot_radius_m = robot_radius_m
        self.desired_edge_clearance_m = desired_edge_clearance_m
        self.max_angular_speed_rps = max_angular_speed_rps
        self.episode_timeout_s = episode_timeout_s
        self.nominal_linear_speed_mps = nominal_linear_speed_mps

        self.started_at_s: float | None = None
        self.latest_time_s: float | None = None
        self.previous_poses: dict[str, TrajectoryPose] = {}
        self.active = {robot: True for robot in ROBOT_NAMES}
        self.length_m = {robot: 0.0 for robot in ROBOT_NAMES}
        self.active_robot_time_s = 0.0
        self.clearance_penalty_integral = 0.0
        self.smoothness_integral = 0.0
        self.minimum_edge_clearance_m = math.inf
        self.collision_reason: str | None = None

    def start(self, now_s: float) -> None:
        self._validate_time(now_s)
        if self.started_at_s is not None:
            raise RuntimeError("Trajectory accumulation has already started.")
        self.started_at_s = now_s
        self.latest_time_s = now_s

    def update(
        self,
        now_s: float,
        poses: Mapping[str, TrajectoryPose],
    ) -> None:
        self._require_started()
        self._validate_pose_mapping(poses)
        self._validate_time(now_s)
        assert self.latest_time_s is not None
        if now_s + 1e-9 < self.latest_time_s:
            raise ValueError("Trajectory time must not move backwards.")
        delta_s = max(0.0, now_s - self.latest_time_s)

        pair_clearance_m = math.hypot(
            poses["robot1"].x - poses["robot2"].x,
            poses["robot1"].y - poses["robot2"].y,
        ) - 2.0 * self.robot_radius_m
        wall_clearance_m = {
            robot: self.distance_field.edge_clearance_m(
                poses[robot].x,
                poses[robot].y,
                self.robot_radius_m,
            )
            for robot in ROBOT_NAMES
        }
        all_clearances = (*wall_clearance_m.values(), pair_clearance_m)
        self.minimum_edge_clearance_m = min(
            self.minimum_edge_clearance_m,
            *all_clearances,
        )
        if self.collision_reason is None:
            for robot in ROBOT_NAMES:
                if wall_clearance_m[robot] <= 0.0:
                    self.collision_reason = f"robot_obstacle_collision:{robot}"
                    break
            if self.collision_reason is None and pair_clearance_m <= 0.0:
                self.collision_reason = "robot_robot_collision"

        for robot in ROBOT_NAMES:
            previous = self.previous_poses.get(robot)
            if self.active[robot] and previous is not None:
                self.length_m[robot] += math.hypot(
                    poses[robot].x - previous.x,
                    poses[robot].y - previous.y,
                )
            if not self.active[robot] or delta_s <= 0.0:
                continue
            edge_clearance_m = min(wall_clearance_m[robot], pair_clearance_m)
            clearance_penalty = _clip01(
                (self.desired_edge_clearance_m - edge_clearance_m)
                / self.desired_edge_clearance_m
            )
            smoothness = _clip01(
                abs(poses[robot].angular_velocity_z) / self.max_angular_speed_rps
            )
            self.clearance_penalty_integral += clearance_penalty * delta_s
            self.smoothness_integral += smoothness * delta_s
            self.active_robot_time_s += delta_s

        self.previous_poses = dict(poses)
        self.latest_time_s = now_s

    def deactivate_robot(self, robot: str) -> None:
        if robot not in self.active:
            raise ValueError(f"Unknown robot: {robot}")
        self._require_started()
        self.active[robot] = False

    def summary(self, now_s: float | None = None) -> TrajectorySummary:
        self._require_started()
        if now_s is not None:
            self._validate_time(now_s)
            assert self.latest_time_s is not None
            if now_s + 1e-9 < self.latest_time_s:
                raise ValueError("Summary time must not precede the latest sample.")
        assert self.started_at_s is not None
        end_s = self.latest_time_s if now_s is None else now_s
        assert end_s is not None
        elapsed_s = max(0.0, end_s - self.started_at_s)
        total_length_m = sum(self.length_m.values())
        length_denominator_m = (
            len(ROBOT_NAMES)
            * self.nominal_linear_speed_mps
            * self.episode_timeout_s
        )
        if self.active_robot_time_s > 0.0:
            normalized_clearance = _clip01(
                self.clearance_penalty_integral / self.active_robot_time_s
            )
            normalized_smoothness = _clip01(
                self.smoothness_integral / self.active_robot_time_s
            )
        else:
            normalized_clearance = 0.0
            normalized_smoothness = 0.0
        return TrajectorySummary(
            elapsed_s=elapsed_s,
            total_length_m=total_length_m,
            normalized_time=_clip01(elapsed_s / self.episode_timeout_s),
            normalized_length=_clip01(total_length_m / length_denominator_m),
            normalized_clearance_penalty=normalized_clearance,
            normalized_smoothness=normalized_smoothness,
            minimum_edge_clearance_m=self.minimum_edge_clearance_m,
            collision_reason=self.collision_reason,
            active_robot_time_s=self.active_robot_time_s,
        )

    def _require_started(self) -> None:
        if self.started_at_s is None:
            raise RuntimeError("Call start() before accumulating trajectory data.")

    @staticmethod
    def _validate_time(now_s: float) -> None:
        if not math.isfinite(now_s) or now_s < 0.0:
            raise ValueError("Simulation time must be finite and nonnegative.")

    @staticmethod
    def _validate_pose_mapping(poses: Mapping[str, TrajectoryPose]) -> None:
        if set(poses) != set(ROBOT_NAMES):
            raise ValueError(f"Poses must contain exactly {ROBOT_NAMES}.")
        for robot, pose in poses.items():
            if not all(
                math.isfinite(value)
                for value in (pose.x, pose.y, pose.yaw, pose.angular_velocity_z)
            ):
                raise ValueError(f"{robot} pose contains a non-finite value.")


def euclidean_distance_to_true(mask: np.ndarray) -> np.ndarray:
    """Return exact Euclidean cell-center distance to the nearest true cell."""
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2 or not np.any(array):
        raise ValueError("mask must be two-dimensional and contain a true cell.")
    height, width = array.shape
    maximum_squared_distance = float(height * height + width * width + 1)
    initial = np.where(array, 0.0, maximum_squared_distance)
    horizontal = np.empty_like(initial)
    for row in range(height):
        horizontal[row, :] = _squared_distance_transform_1d(initial[row, :])
    squared = np.empty_like(horizontal)
    for col in range(width):
        squared[:, col] = _squared_distance_transform_1d(horizontal[:, col])
    return np.sqrt(squared)


def _squared_distance_transform_1d(values: Sequence[float]) -> np.ndarray:
    size = len(values)
    if size == 0:
        return np.empty(0, dtype=np.float64)
    source = np.asarray(values, dtype=np.float64)
    locations = np.empty(size, dtype=np.int64)
    boundaries = np.empty(size + 1, dtype=np.float64)
    result = np.empty(size, dtype=np.float64)
    envelope_size = 0
    locations[0] = 0
    boundaries[0] = -math.inf
    boundaries[1] = math.inf
    for candidate in range(1, size):
        intersection = (
            (source[candidate] + candidate * candidate)
            - (source[locations[envelope_size]] + locations[envelope_size] ** 2)
        ) / (2.0 * (candidate - locations[envelope_size]))
        while intersection <= boundaries[envelope_size]:
            envelope_size -= 1
            intersection = (
                (source[candidate] + candidate * candidate)
                - (source[locations[envelope_size]] + locations[envelope_size] ** 2)
            ) / (2.0 * (candidate - locations[envelope_size]))
        envelope_size += 1
        locations[envelope_size] = candidate
        boundaries[envelope_size] = intersection
        boundaries[envelope_size + 1] = math.inf
    envelope_index = 0
    for index in range(size):
        while boundaries[envelope_index + 1] < index:
            envelope_index += 1
        delta = index - locations[envelope_index]
        result[index] = delta * delta + source[locations[envelope_index]]
    return result


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))
