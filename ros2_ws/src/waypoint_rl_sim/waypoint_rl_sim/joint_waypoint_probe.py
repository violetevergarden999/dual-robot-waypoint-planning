"""Run a fixed legal 10+10 waypoint route through the joint executor."""

from __future__ import annotations

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import rclpy

from .execution_state import ROBOT_NAMES, route_with_derived_yaws
from .joint_waypoint_executor import JointWaypointExecutor


def _load_config() -> dict[str, object]:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    with (share / "config" / "joint_waypoint_probe.json").open(
        encoding="utf-8"
    ) as stream:
        document = json.load(stream)
    return document["joint_waypoint_probe"]


def main() -> None:
    config = _load_config()
    routes_config = config["routes"]
    routes = {
        robot: route_with_derived_yaws(
            tuple((float(point[0]), float(point[1])) for point in routes_config[robot])
        )
        for robot in ROBOT_NAMES
    }
    rclpy.init()
    node = JointWaypointExecutor(
        default_waypoint_count=int(config["waypoint_count"]),
        default_dwell_s=float(config["dwell_s"]),
        default_waypoint_timeout_s=float(config["waypoint_timeout_s"]),
        default_wall_timeout_s=float(config["wall_timeout_s"]),
    )
    success = False
    try:
        result = node.execute(routes)
        for robot in ROBOT_NAMES:
            print(
                f"{robot}: phase={result.phases[robot].value} "
                f"completed={result.completed_counts[robot]}/"
                f"{node.waypoint_count} "
                f"completion_sim_time_s={result.completion_sim_time_s[robot]}"
            )
        print(f"dispatch_count={len(result.dispatch_log)}")
        if result.failure_reason is not None:
            print(
                f"failure_robot={result.failure_robot} "
                f"failure_reason={result.failure_reason}"
            )
        print(f"joint_result={'SUCCEEDED' if result.succeeded else 'FAILED'}")
        success = result.succeeded
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
