"""Measure uncommanded two-robot odometry drift over simulation time."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


@dataclass
class RobotWindow:
    first_time_s: float | None = None
    first_x: float = 0.0
    first_y: float = 0.0
    first_yaw: float = 0.0
    last_time_s: float | None = None
    last_x: float = 0.0
    last_y: float = 0.0
    last_yaw: float = 0.0
    max_linear_speed: float = 0.0
    max_angular_speed: float = 0.0

    def update(self, message: Odometry) -> None:
        stamp = message.header.stamp
        time_s = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
            1.0 - 2.0 * (orientation.y**2 + orientation.z**2),
        )
        if self.first_time_s is None:
            self.first_time_s = time_s
            self.first_x = float(position.x)
            self.first_y = float(position.y)
            self.first_yaw = yaw
        self.last_time_s = time_s
        self.last_x = float(position.x)
        self.last_y = float(position.y)
        self.last_yaw = yaw
        linear = message.twist.twist.linear
        angular = message.twist.twist.angular
        self.max_linear_speed = max(
            self.max_linear_speed,
            math.hypot(float(linear.x), float(linear.y)),
        )
        self.max_angular_speed = max(self.max_angular_speed, abs(float(angular.z)))

    def elapsed_s(self) -> float:
        if self.first_time_s is None or self.last_time_s is None:
            return 0.0
        return self.last_time_s - self.first_time_s

    def result(self) -> tuple[float, float, float, float]:
        translation = math.hypot(self.last_x - self.first_x, self.last_y - self.first_y)
        yaw_delta = math.atan2(
            math.sin(self.last_yaw - self.first_yaw),
            math.cos(self.last_yaw - self.first_yaw),
        )
        return (
            translation,
            abs(yaw_delta),
            self.max_linear_speed,
            self.max_angular_speed,
        )


class StabilityProbe(Node):
    def __init__(self) -> None:
        super().__init__("stability_probe")
        self.duration_s = float(self.declare_parameter("duration_s", 20.0).value)
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive.")
        self.windows = {"robot1": RobotWindow(), "robot2": RobotWindow()}
        for robot_name in self.windows:
            self.create_subscription(
                Odometry,
                f"/{robot_name}/odom",
                lambda message, name=robot_name: self.windows[name].update(message),
                qos_profile_sensor_data,
            )

    def complete(self) -> bool:
        return all(window.elapsed_s() >= self.duration_s for window in self.windows.values())

    def report(self) -> None:
        for name, window in self.windows.items():
            translation, yaw, linear_speed, angular_speed = window.result()
            print(
                f"{name}: duration_s={window.elapsed_s():.3f} "
                f"translation_drift_m={translation:.6f} yaw_drift_rad={yaw:.6f} "
                f"max_linear_speed_mps={linear_speed:.6f} "
                f"max_angular_speed_rps={angular_speed:.6f}"
            )


def main() -> None:
    rclpy.init()
    node = StabilityProbe()
    wall_deadline = time.monotonic() + max(30.0, node.duration_s * 3.0)
    try:
        while rclpy.ok() and not node.complete() and time.monotonic() < wall_deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not node.complete():
            missing = [name for name, window in node.windows.items() if window.elapsed_s() == 0.0]
            raise RuntimeError(f"Timed out before collecting both odometry streams: {missing}")
        node.report()
    finally:
        node.destroy_node()
        rclpy.shutdown()
