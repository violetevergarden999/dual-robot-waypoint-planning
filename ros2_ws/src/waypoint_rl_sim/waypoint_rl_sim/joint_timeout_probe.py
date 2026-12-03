"""Verify simulation-time timeout and terminal cancellation of both routes."""

from __future__ import annotations

import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import rclpy

from .episode_timer import SimulationEpisodeTimer
from .execution_state import ROBOT_NAMES, route_with_derived_yaws
from .joint_waypoint_executor import JointWaypointExecutor


def _load_json(name: str) -> dict[str, object]:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    with (share / "config" / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def main() -> None:
    config = _load_json("joint_timeout_probe.json")["joint_timeout_probe"]
    route_config = _load_json("joint_waypoint_probe.json")["joint_waypoint_probe"]
    routes = {
        robot: route_with_derived_yaws(
            tuple(
                (float(point[0]), float(point[1]))
                for point in route_config["routes"][robot]
            )
        )
        for robot in ROBOT_NAMES
    }
    timer = SimulationEpisodeTimer(float(config["episode_timeout_s"]))

    rclpy.init()
    node = JointWaypointExecutor(
        default_waypoint_count=int(config["waypoint_count"]),
        default_dwell_s=float(config["dwell_s"]),
        default_waypoint_timeout_s=float(config["waypoint_timeout_s"]),
        default_wall_timeout_s=float(config["wall_timeout_s"]),
    )
    probe_success = False
    try:
        result = node.execute(
            routes,
            on_started=timer.start,
            truncation_condition=lambda: (
                "episode_timeout"
                if node.sim_time_s is not None and timer.timed_out(node.sim_time_s)
                else None
            ),
        )
        now_s = node.sim_time_s
        elapsed_s = None if now_s is None else timer.elapsed_s(now_s)
        for robot in ROBOT_NAMES:
            print(
                f"{robot}: phase={result.phases[robot].value} "
                f"completed={result.completed_counts[robot]}/"
                f"{node.waypoint_count} "
                f"cancel_terminal_status="
                f"{result.cancel_terminal_statuses.get(robot, 'not_applicable')}"
            )
        print(f"episode_elapsed_sim_s={elapsed_s}")
        print(f"truncation_reason={result.truncation_reason}")
        print(f"cancellation_complete={result.cancellation_complete}")
        probe_success = (
            not result.succeeded
            and result.failure_reason is None
            and result.truncation_reason == "episode_timeout"
            and result.cancellation_complete
        )
        print(
            "joint_timeout_probe_result="
            + ("SUCCEEDED" if probe_success else "FAILED")
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not probe_success:
        raise SystemExit(1)
