"""Central ROS 2 monitor for target visibility and Gazebo entity deletion."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Sequence

from gazebo_msgs.srv import DeleteEntity
from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

from .execution_state import ROBOT_NAMES
from .occupancy_grid_los import OccupancyGridGeometry, quaternion_yaw
from .target_registry_state import (
    CentralTargetRegistry,
    TargetClaim,
    TargetDeletion,
    TargetSpec,
)


@dataclass(frozen=True)
class RobotPoseSample:
    x: float
    y: float
    yaw: float
    stamp_s: float


@dataclass(frozen=True)
class VisibilityEvaluation:
    robot: str
    target_id: str
    pose_available: bool
    pose_age_s: float | None
    pose_fresh: bool
    distance_m: float | None
    yaw_error_rad: float | None
    los_blocked: bool | None
    visible: bool


class TargetRegistryMonitor(Node):
    """Evaluate all target conditions on `/clock` and serialize deletions."""

    def __init__(
        self,
        targets: Sequence[TargetSpec],
        *,
        node_name: str = "target_registry_monitor",
        detection_range_m: float = 0.5,
        yaw_tolerance_rad: float = math.radians(30.0),
        hold_s: float = 0.5,
        pose_max_age_s: float = 0.2,
    ) -> None:
        super().__init__(node_name)
        if detection_range_m <= 0.0:
            raise ValueError("detection_range_m must be positive.")
        if yaw_tolerance_rad < 0.0:
            raise ValueError("yaw_tolerance_rad must be nonnegative.")
        if pose_max_age_s <= 0.0:
            raise ValueError("pose_max_age_s must be positive.")

        self.detection_range_m = detection_range_m
        self.yaw_tolerance_rad = yaw_tolerance_rad
        self.pose_max_age_s = pose_max_age_s
        self.registry = CentralTargetRegistry(targets, hold_s=hold_s)
        self.latest_sim_time_s: float | None = None
        self.grid: OccupancyGridGeometry | None = None
        self.robot_poses: dict[str, RobotPoseSample | None] = {
            robot: None for robot in ROBOT_NAMES
        }
        self.deletion_callbacks: list[Callable[[TargetDeletion], None]] = []
        self.latest_visibility: dict[tuple[str, str], VisibilityEvaluation] = {}
        self._delete_futures: dict[str, object] = {}

        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(OccupancyGrid, "/robot1/map", self._on_map, map_qos)
        self.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)
        for robot in ROBOT_NAMES:
            self.create_subscription(
                Odometry,
                f"/{robot}/odom",
                lambda message, name=robot: self._on_odometry(name, message),
                qos_profile_sensor_data,
            )
        self.delete_client = self.create_client(DeleteEntity, "/delete_entity")

    @property
    def ready(self) -> bool:
        return (
            self.grid is not None
            and self.latest_sim_time_s is not None
            and all(sample is not None for sample in self.robot_poses.values())
            and self.delete_client.service_is_ready()
        )

    def wait_until_ready(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < deadline:
            if self.ready:
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.ready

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

    def _on_odometry(self, robot: str, message: Odometry) -> None:
        pose = message.pose.pose
        orientation = pose.orientation
        stamp = message.header.stamp
        self.robot_poses[robot] = RobotPoseSample(
            float(pose.position.x),
            float(pose.position.y),
            quaternion_yaw(
                float(orientation.x),
                float(orientation.y),
                float(orientation.z),
                float(orientation.w),
            ),
            float(stamp.sec) + float(stamp.nanosec) * 1e-9,
        )

    def _on_clock(self, message: Clock) -> None:
        now_s = float(message.clock.sec) + float(message.clock.nanosec) * 1e-9
        self.latest_sim_time_s = now_s
        if self.grid is None or self.registry.failure_reason is not None:
            return
        visible_by_robot = {
            robot: self._visible_targets(robot, now_s) for robot in ROBOT_NAMES
        }
        try:
            claims = self.registry.observe(now_s, visible_by_robot)
        except ValueError as error:
            self.get_logger().error(f"Target registry clock failure: {error}")
            return
        for claim in claims:
            self._request_deletion(claim)

    def _visible_targets(self, robot: str, now_s: float) -> frozenset[str]:
        assert self.grid is not None
        pose = self.robot_poses[robot]
        if pose is None:
            for target in self.registry.active_targets():
                self.latest_visibility[(robot, target.target_id)] = VisibilityEvaluation(
                    robot,
                    target.target_id,
                    False,
                    None,
                    False,
                    None,
                    None,
                    None,
                    False,
                )
            return frozenset()
        age_s = now_s - pose.stamp_s
        pose_fresh = -1e-6 <= age_s <= self.pose_max_age_s

        visible: set[str] = set()
        for target in self.registry.active_targets():
            delta_x = target.x - pose.x
            delta_y = target.y - pose.y
            distance_m = math.hypot(delta_x, delta_y)
            target_yaw = math.atan2(delta_y, delta_x)
            yaw_error = math.atan2(
                math.sin(target_yaw - pose.yaw),
                math.cos(target_yaw - pose.yaw),
            )
            los_blocked = self.grid.line_has_occupied(
                (pose.x, pose.y), (target.x, target.y)
            )
            is_visible = (
                pose_fresh
                and distance_m < self.detection_range_m
                and abs(yaw_error) <= self.yaw_tolerance_rad
                and not los_blocked
            )
            self.latest_visibility[(robot, target.target_id)] = VisibilityEvaluation(
                robot,
                target.target_id,
                True,
                age_s,
                pose_fresh,
                distance_m,
                yaw_error,
                los_blocked,
                is_visible,
            )
            if is_visible:
                visible.add(target.target_id)
        return frozenset(visible)

    def _request_deletion(self, claim: TargetClaim) -> None:
        target = next(
            target for target in self.registry.targets if target.target_id == claim.target_id
        )
        if not self.delete_client.service_is_ready():
            self.registry.reject_deletion(claim.target_id, "delete service unavailable")
            self.get_logger().error(self.registry.failure_reason or "Target deletion failed")
            return
        request = DeleteEntity.Request()
        request.name = target.entity_name
        future = self.delete_client.call_async(request)
        self._delete_futures[target.target_id] = future
        future.add_done_callback(
            lambda completed, target_id=target.target_id: self._on_delete_result(
                target_id, completed
            )
        )
        self.get_logger().info(
            f"Reserved {target.target_id} for {claim.robot}; deleting {target.entity_name}"
        )

    def _on_delete_result(self, target_id: str, future: object) -> None:
        self._delete_futures.pop(target_id, None)
        try:
            response = future.result()
        except Exception as error:  # noqa: BLE001 - ROS future transports exceptions
            self.registry.reject_deletion(target_id, f"service exception: {error}")
            self.get_logger().error(self.registry.failure_reason or "Target deletion failed")
            return
        if response is None or not response.success:
            message = "empty response" if response is None else response.status_message
            self.registry.reject_deletion(target_id, f"Gazebo rejected deletion: {message}")
            self.get_logger().error(self.registry.failure_reason or "Target deletion failed")
            return

        now_s = self.latest_sim_time_s
        if now_s is None:
            self.registry.reject_deletion(target_id, "simulation time unavailable")
            return
        deletion = self.registry.confirm_deleted(target_id, now_s)
        self.get_logger().info(
            f"Deleted {target_id} once for {deletion.robot}; "
            f"count={self.registry.deleted_count}/{len(self.registry.targets)}"
        )
        for callback in tuple(self.deletion_callbacks):
            callback(deletion)
