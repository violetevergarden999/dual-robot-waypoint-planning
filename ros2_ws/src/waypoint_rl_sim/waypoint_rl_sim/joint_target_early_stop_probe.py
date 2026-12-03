"""Verify registry-driven early success while two Nav2 routes are active."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import SingleThreadedExecutor

from .execution_state import ROBOT_NAMES, route_with_derived_yaws
from .joint_waypoint_executor import JointWaypointExecutor
from .target_registry_monitor import TargetRegistryMonitor
from .target_registry_state import TargetSpec


def _load_json(name: str) -> dict[str, object]:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    with (share / "config" / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def main() -> None:
    probe_config = _load_json("joint_target_early_stop_probe.json")[
        "joint_target_early_stop_probe"
    ]
    registry_config = _load_json("target_registry_probe.json")[
        "target_registry_probe"
    ]
    target_ids = frozenset(str(value) for value in probe_config["registry_target_ids"])
    targets = tuple(
        TargetSpec(
            str(item["id"]),
            float(item["x"]),
            float(item["y"]),
            str(item["entity_name"]),
        )
        for item in registry_config["targets"]
        if str(item["id"]) in target_ids
    )
    if {target.target_id for target in targets} != set(target_ids):
        raise ValueError("Probe registry target IDs do not match the fixed target config.")

    routes_config = probe_config["routes"]
    routes = {
        robot: route_with_derived_yaws(
            tuple(
                (float(point[0]), float(point[1]))
                for point in routes_config[robot]
            )
        )
        for robot in ROBOT_NAMES
    }

    rclpy.init()
    monitor = TargetRegistryMonitor(
        targets,
        node_name="joint_target_registry_monitor",
        detection_range_m=float(registry_config["detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(registry_config["yaw_tolerance_deg"])
        ),
        hold_s=float(registry_config["hold_s"]),
        pose_max_age_s=float(registry_config["pose_max_age_s"]),
    )
    waypoint_executor = JointWaypointExecutor(
        default_waypoint_count=int(probe_config["waypoint_count"]),
        default_dwell_s=float(probe_config["dwell_s"]),
        default_waypoint_timeout_s=float(probe_config["waypoint_timeout_s"]),
        default_wall_timeout_s=float(probe_config["wall_timeout_s"]),
    )
    ros_executor = SingleThreadedExecutor()
    ros_executor.add_node(monitor)
    ros_executor.add_node(waypoint_executor)

    success = False
    try:
        readiness_deadline = time.monotonic() + float(
            probe_config["readiness_timeout_s"]
        )
        while rclpy.ok() and not monitor.ready and time.monotonic() < readiness_deadline:
            ros_executor.spin_once(timeout_sec=0.1)
        if not monitor.ready:
            monitor.get_logger().error(
                "Map, clock, odometry, or delete service unavailable."
            )
        else:
            result = waypoint_executor.execute(
                routes,
                spin_once=lambda timeout_s: ros_executor.spin_once(
                    timeout_sec=timeout_s
                ),
                success_condition=lambda: (
                    "all_targets_deleted" if monitor.registry.completed else None
                ),
                failure_condition=lambda: (
                    None
                    if monitor.registry.failure_reason is None
                    else f"target_registry:{monitor.registry.failure_reason}"
                ),
            )
            for robot in ROBOT_NAMES:
                print(
                    f"{robot}: phase={result.phases[robot].value} "
                    f"completed={result.completed_counts[robot]}/"
                    f"{waypoint_executor.waypoint_count} "
                    f"cancel_terminal_status="
                    f"{result.cancel_terminal_statuses.get(robot, 'not_applicable')}"
                )
            print(f"deleted_count={monitor.registry.deleted_count}/{len(targets)}")
            print(f"early_success_reason={result.early_success_reason}")
            print(f"cancellation_complete={result.cancellation_complete}")
            success = (
                result.succeeded
                and result.early_success_reason == "all_targets_deleted"
                and monitor.registry.completed
                and result.cancellation_complete
            )
            print(
                "joint_target_early_stop_result="
                + ("SUCCEEDED" if success else "FAILED")
            )
    finally:
        ros_executor.remove_node(waypoint_executor)
        ros_executor.remove_node(monitor)
        ros_executor.shutdown()
        waypoint_executor.destroy_node()
        monitor.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
