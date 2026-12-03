"""Dispatch two Nav2 goals together and report both terminal results."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


@dataclass(frozen=True)
class GoalSpec:
    x: float
    y: float
    yaw: float


STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
    GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
    GoalStatus.STATUS_EXECUTING: "EXECUTING",
    GoalStatus.STATUS_CANCELING: "CANCELING",
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}


class DualNavProbe(Node):
    def __init__(self) -> None:
        super().__init__("dual_nav_probe")
        self.timeout_s = float(self.declare_parameter("timeout_s", 120.0).value)
        self.motion_linear_threshold = float(
            self.declare_parameter("motion_linear_threshold", 0.01).value
        )
        self.motion_angular_threshold = float(
            self.declare_parameter("motion_angular_threshold", 0.02).value
        )
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive.")

        self.goals = {
            "robot1": GoalSpec(0.275, -0.225, -0.852),
            "robot2": GoalSpec(0.275, -3.225, 0.948),
        }
        self._action_clients = {
            robot: ActionClient(self, NavigateToPose, f"/{robot}/navigate_to_pose")
            for robot in self.goals
        }
        self.motion_start_s: dict[str, float | None] = {
            robot: None for robot in self.goals
        }
        self.record_motion = False
        for robot in self.goals:
            self.create_subscription(
                Odometry,
                f"/{robot}/odom",
                lambda message, name=robot: self._record_motion(name, message),
                qos_profile_sensor_data,
            )

    def run(self) -> bool:
        for robot, client in self._action_clients.items():
            if not client.wait_for_server(timeout_sec=30.0):
                self.get_logger().error(f"Action server unavailable: {robot}")
                return False

        self.record_motion = True
        send_futures = {
            robot: self._action_clients[robot].send_goal_async(self._make_goal(spec))
            for robot, spec in self.goals.items()
        }
        if not self._spin_until_all_done(send_futures, self.timeout_s):
            self.get_logger().error("Timed out while waiting for goal acceptance.")
            return False

        handles: dict[str, Any] = {}
        for robot, future in send_futures.items():
            handle = future.result()
            if handle is None or not handle.accepted:
                self.get_logger().error(f"Goal rejected: {robot}")
                return False
            handles[robot] = handle
            self.get_logger().info(f"Goal accepted: {robot}")

        result_futures = {
            robot: handle.get_result_async() for robot, handle in handles.items()
        }
        if not self._spin_until_all_done(result_futures, self.timeout_s):
            self.get_logger().error("Timed out while waiting for navigation results.")
            for handle in handles.values():
                handle.cancel_goal_async()
            return False

        succeeded = True
        for robot, future in result_futures.items():
            response = future.result()
            status = GoalStatus.STATUS_UNKNOWN if response is None else response.status
            status_name = STATUS_NAMES.get(status, f"UNRECOGNIZED({status})")
            print(f"{robot}: status={status_name}")
            succeeded = succeeded and status == GoalStatus.STATUS_SUCCEEDED

        starts = [value for value in self.motion_start_s.values() if value is not None]
        if len(starts) == len(self.motion_start_s):
            skew_s = max(starts) - min(starts)
            print(
                "motion_start_sim_time_s: "
                + " ".join(
                    f"{robot}={self.motion_start_s[robot]:.3f}"
                    for robot in self.goals
                )
            )
            print(f"motion_start_skew_s={skew_s:.3f}")
        else:
            missing = [
                robot for robot, value in self.motion_start_s.items() if value is None
            ]
            print(f"motion_start_unobserved={','.join(missing)}")
            succeeded = False
        return succeeded

    def _make_goal(self, spec: GoalSpec) -> NavigateToPose.Goal:
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = spec.x
        goal.pose.pose.position.y = spec.y
        goal.pose.pose.orientation.z = math.sin(spec.yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(spec.yaw / 2.0)
        return goal

    def _record_motion(self, robot: str, message: Odometry) -> None:
        if not self.record_motion or self.motion_start_s[robot] is not None:
            return
        linear = message.twist.twist.linear
        angular = message.twist.twist.angular
        linear_speed = math.hypot(float(linear.x), float(linear.y))
        angular_speed = abs(float(angular.z))
        if (
            linear_speed < self.motion_linear_threshold
            and angular_speed < self.motion_angular_threshold
        ):
            return
        stamp = message.header.stamp
        self.motion_start_s[robot] = float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _spin_until_all_done(self, futures: dict[str, object], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < deadline:
            if all(future.done() for future in futures.values()):
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return all(future.done() for future in futures.values())


def main() -> None:
    rclpy.init()
    node = DualNavProbe()
    success = False
    try:
        success = node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
