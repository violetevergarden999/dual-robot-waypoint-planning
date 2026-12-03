"""ROS 2 adapter for actual-odometry trajectory accumulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

from .execution_state import ROBOT_NAMES
from .diagnostic_trace import DiagnosticTrace
from .occupancy_grid_los import OccupancyGridGeometry, quaternion_yaw
from .trajectory_state import (
    JointTrajectoryAccumulator,
    NonfreeDistanceField,
    TrajectoryPose,
    TrajectorySummary,
    coherent_summary_time,
)


@dataclass(frozen=True)
class StampedTrajectoryPose:
    pose: TrajectoryPose
    stamp_s: float


class TrajectoryMonitor(Node):
    """Monitor both odometry streams against the original static map."""

    def __init__(
        self,
        *,
        robot_radius_m: float = 0.12,
        desired_edge_clearance_m: float = 0.18,
        max_angular_speed_rps: float = 1.0,
        episode_timeout_s: float = 420.0,
        nominal_linear_speed_mps: float = 0.20,
        pose_max_age_s: float = 0.25,
        odometry_failure_grace_s: float = 1.0,
        diagnostics_enabled: bool = False,
    ) -> None:
        super().__init__("joint_trajectory_monitor")
        if pose_max_age_s <= 0.0:
            raise ValueError("pose_max_age_s must be positive.")
        if odometry_failure_grace_s <= 0.0:
            raise ValueError("odometry_failure_grace_s must be positive.")
        self.robot_radius_m = robot_radius_m
        self.desired_edge_clearance_m = desired_edge_clearance_m
        self.max_angular_speed_rps = max_angular_speed_rps
        self.episode_timeout_s = episode_timeout_s
        self.nominal_linear_speed_mps = nominal_linear_speed_mps
        self.pose_max_age_s = pose_max_age_s
        self.odometry_failure_grace_s = odometry_failure_grace_s
        self.latest_sim_time_s: float | None = None
        self.latest_poses: dict[str, StampedTrajectoryPose | None] = {
            robot: None for robot in ROBOT_NAMES
        }
        self.grid: OccupancyGridGeometry | None = None
        self.accumulator: JointTrajectoryAccumulator | None = None
        self._distance_field: NonfreeDistanceField | None = None
        self.data_failure_reason: str | None = None
        self._stale_since_s: float | None = None
        self._tracking = False
        self.diagnostics_enabled = diagnostics_enabled
        self.diagnostic_trace = DiagnosticTrace()
        self.diagnostic_odometry: dict[str, dict] = {}
        self.diagnostic_commands: dict[str, dict] = {}
        self.navigation_snapshot = None

        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(OccupancyGrid, "/robot1/map", self._on_map, map_qos)
        self.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)
        for robot in ROBOT_NAMES:
            if diagnostics_enabled:
                self.create_subscription(
                    Twist, f"/{robot}/cmd_vel",
                    lambda message, name=robot: self._on_command(name, message),
                    qos_profile_sensor_data,
                )
            self.create_subscription(
                Odometry,
                f"/{robot}/odom",
                lambda message, name=robot: self._on_odometry(name, message),
                qos_profile_sensor_data,
            )

    @property
    def ready(self) -> bool:
        return (
            self.grid is not None
            and self.latest_sim_time_s is not None
            and all(sample is not None for sample in self.latest_poses.values())
            and self._poses_are_fresh(self.latest_sim_time_s)
        )

    @property
    def failure_reason(self) -> str | None:
        if self.data_failure_reason is not None:
            return self.data_failure_reason
        if self.accumulator is None:
            return None
        return self.accumulator.collision_reason

    def wait_until_ready(self, timeout_s: float, spin_once) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.ready:
                return True
            spin_once(0.1)
        return self.ready

    def start_tracking(self, now_s: float) -> None:
        if not self.ready or self.grid is None:
            raise RuntimeError("Trajectory monitor is not ready.")
        if self._tracking:
            raise RuntimeError("Trajectory tracking has already started.")
        self.accumulator = JointTrajectoryAccumulator(
            self.grid,
            distance_field=self._distance_field,
            robot_radius_m=self.robot_radius_m,
            desired_edge_clearance_m=self.desired_edge_clearance_m,
            max_angular_speed_rps=self.max_angular_speed_rps,
            episode_timeout_s=self.episode_timeout_s,
            nominal_linear_speed_mps=self.nominal_linear_speed_mps,
        )
        self.data_failure_reason = None
        self._stale_since_s = None
        self.accumulator.start(now_s)
        self._tracking = True
        poses = self._fresh_poses(now_s)
        if poses is not None:
            self.accumulator.update(now_s, poses)
        self._record_diagnostic()

    def _on_command(self, robot: str, message: Twist) -> None:
        self.diagnostic_commands[robot] = {
            "received_sim_time_s": self.latest_sim_time_s,
            "received_monotonic_s": time.monotonic(),
            "linear_x": float(message.linear.x),
            "linear_y": float(message.linear.y),
            "angular_z": float(message.angular.z),
        }

    def diagnostic_snapshot(self) -> dict:
        now_s = self.latest_sim_time_s
        robots = {}
        for robot, sample in self.latest_poses.items():
            if sample is None:
                robots[robot] = None
                continue
            age = None if now_s is None else now_s - sample.stamp_s
            finite_xy = math.isfinite(sample.pose.x) and math.isfinite(sample.pose.y)
            robots[robot] = {
                "pose": asdict(sample.pose), "stamp_s": sample.stamp_s,
                "age_s": age,
                "fresh": age is not None and -1e-6 <= age <= self.pose_max_age_s,
                "odometry": self.diagnostic_odometry.get(robot),
                "last_cmd_vel": self.diagnostic_commands.get(robot),
                "cell_row_col": None if self.grid is None or not finite_xy else self.grid.world_to_cell(sample.pose.x, sample.pose.y),
                "static_edge_clearance_m": None if self._distance_field is None or not finite_xy else self._distance_field.edge_clearance_m(sample.pose.x, sample.pose.y, self.robot_radius_m),
            }
        samples = list(self.latest_poses.values())
        pair_clearance = None
        if all(sample is not None for sample in samples):
            a, b = samples
            pair_clearance = math.hypot(a.pose.x - b.pose.x, a.pose.y - b.pose.y) - 2 * self.robot_radius_m
        return {
            "sim_time_s": now_s, "monotonic_s": time.monotonic(),
            "robots": robots, "pair_edge_clearance_m": pair_clearance,
            "failure_reason": self.failure_reason,
        }

    def _record_diagnostic(self) -> None:
        if self.diagnostics_enabled:
            snapshot = self.diagnostic_snapshot()
            provider = getattr(self, "navigation_snapshot", None)
            if provider is not None:
                snapshot["navigation"] = provider()
            self.diagnostic_trace.append(snapshot)

    def stop_tracking(self) -> None:
        self._tracking = False

    def deactivate_robot(self, robot: str) -> None:
        if self.accumulator is None:
            raise RuntimeError("Trajectory accumulation has not started.")
        self.accumulator.deactivate_robot(robot)

    def summary(self, now_s: float | None = None) -> TrajectorySummary:
        if self.accumulator is None:
            raise RuntimeError("Trajectory accumulation has not started.")
        summary_time_s = coherent_summary_time(
            now_s,
            self.accumulator.latest_time_s,
        )
        return self.accumulator.summary(summary_time_s)

    def _on_map(self, message: OccupancyGrid) -> None:
        orientation = message.info.origin.orientation
        self.grid = OccupancyGridGeometry(
            width=int(message.info.width),
            height=int(message.info.height),
            resolution=float(message.info.resolution),
            origin_x=float(message.info.origin.position.x),
            origin_y=float(message.info.origin.position.y),
            origin_yaw=quaternion_yaw(
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w),
            ),
            data=tuple(int(value) for value in message.data),
        )
        self._distance_field = NonfreeDistanceField(self.grid)

    def _on_odometry(self, robot: str, message: Odometry) -> None:
        raw_pose = message.pose.pose
        orientation = raw_pose.orientation
        twist = message.twist.twist
        if self.diagnostics_enabled:
            self.diagnostic_odometry[robot] = {
                "frame_id": message.header.frame_id,
                "child_frame_id": message.child_frame_id,
                "z": float(raw_pose.position.z),
                "quaternion_xyzw": [float(getattr(orientation, key)) for key in ("x", "y", "z", "w")],
                "linear_xyz": [float(getattr(twist.linear, key)) for key in ("x", "y", "z")],
                "angular_xyz": [float(getattr(twist.angular, key)) for key in ("x", "y", "z")],
            }
        self.latest_poses[robot] = StampedTrajectoryPose(
            TrajectoryPose(
                float(raw_pose.position.x),
                float(raw_pose.position.y),
                quaternion_yaw(
                    float(orientation.x),
                    float(orientation.y),
                    float(orientation.z),
                    float(orientation.w),
                ),
                float(twist.angular.z),
            ),
            self._stamp_s(message.header.stamp),
        )

    def _on_clock(self, message: Clock) -> None:
        now_s = self._stamp_s(message.clock)
        self.latest_sim_time_s = now_s
        if not self._tracking or self.accumulator is None:
            return
        poses = self._fresh_poses(now_s)
        if poses is None:
            self._record_diagnostic()
            return
        try:
            self.accumulator.update(now_s, poses)
        except ValueError as error:
            self.data_failure_reason = f"trajectory_data_error:{error}"
        self._record_diagnostic()

    def _fresh_poses(self, now_s: float) -> dict[str, TrajectoryPose] | None:
        poses: dict[str, TrajectoryPose] = {}
        stale_robot: str | None = None
        for robot in ROBOT_NAMES:
            sample = self.latest_poses[robot]
            if sample is None:
                stale_robot = robot
                break
            age_s = now_s - sample.stamp_s
            if age_s < -1e-6 or age_s > self.pose_max_age_s:
                stale_robot = robot
                break
            poses[robot] = sample.pose
        if stale_robot is not None:
            if not self._tracking:
                return None
            if self._stale_since_s is None:
                self._stale_since_s = now_s
            elif (
                now_s - self._stale_since_s + 1e-9
                >= self.odometry_failure_grace_s
            ):
                sample = self.latest_poses[stale_robot]
                diagnostic = "unavailable" if sample is None else "stale"
                self.data_failure_reason = (
                    f"odometry_{diagnostic}:{stale_robot}"
                )
            return None
        self._stale_since_s = None
        return poses

    def _poses_are_fresh(self, now_s: float) -> bool:
        for sample in self.latest_poses.values():
            if sample is None:
                return False
            age_s = now_s - sample.stamp_s
            if age_s < -1e-6 or age_s > self.pose_max_age_s:
                return False
        return True

    @staticmethod
    def _stamp_s(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9
