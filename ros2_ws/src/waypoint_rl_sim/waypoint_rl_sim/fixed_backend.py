"""Factory for the fixed paper scenario's ROS episode backend."""

from __future__ import annotations

import math

from waypoint_rl.fixed_scenario import FixedScenario

from .reset_state import RobotResetPose
from .ros_episode_backend import RosEpisodeBackend
from .target_registry_state import TargetSpec


def build_fixed_ros_backend(
    fixed: FixedScenario,
    *,
    episode_timeout_s: float | None = None,
    waypoint_timeout_s: float | None = None,
    wall_timeout_s: float | None = None,
    enforce_waypoint_count: bool = True,
    diagnostics_enabled: bool = False,
) -> RosEpisodeBackend:
    scenario = fixed.config["scenario"]
    simulation = fixed.config["simulation"]
    trajectory_metrics = fixed.config["trajectory_metrics"]
    effective_episode_timeout_s = (
        float(scenario["episode_timeout_s"])
        if episode_timeout_s is None
        else float(episode_timeout_s)
    )
    effective_wall_timeout_s = (
        max(120.0, effective_episode_timeout_s * 1.5)
        if wall_timeout_s is None
        else float(wall_timeout_s)
    )
    effective_waypoint_timeout_s = (
        float(scenario["waypoint_timeout_s"])
        if waypoint_timeout_s is None
        else float(waypoint_timeout_s)
    )
    robot_poses = tuple(
        RobotResetPose(
            str(item["name"]),
            float(item["initial_pose"]["x"]),
            float(item["initial_pose"]["y"]),
            float(item["initial_pose"]["z"]) + 0.01,
            float(item["initial_pose"]["yaw"]),
        )
        for item in fixed.config["robots"]
    )
    targets = tuple(
        TargetSpec(target.target_id, target.x, target.y, f"target_{target.target_id}")
        for target in fixed.targets
    )
    return RosEpisodeBackend(
        robot_poses,
        targets,
        waypoint_count=int(scenario["waypoint_count_per_robot"]),
        enforce_waypoint_count=enforce_waypoint_count,
        diagnostics_enabled=diagnostics_enabled,
        dwell_s=float(scenario["waypoint_dwell_s"]),
        waypoint_timeout_s=effective_waypoint_timeout_s,
        episode_timeout_s=effective_episode_timeout_s,
        wall_timeout_s=effective_wall_timeout_s,
        detection_range_m=float(scenario["target_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(scenario["target_yaw_tolerance_deg"])
        ),
        hold_s=float(scenario["target_hold_s"]),
        robot_radius_m=float(simulation["collision_radius_m"]),
        desired_edge_clearance_m=float(
            trajectory_metrics["desired_edge_clearance_m"]
        ),
        max_angular_speed_rps=float(
            trajectory_metrics["smoothness_angular_scale_rps"]
        ),
        nominal_linear_speed_mps=float(
            trajectory_metrics["nominal_linear_speed_mps"]
        ),
    )
