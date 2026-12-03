"""Synchronous ROS/Gazebo backend for the one-decision Gymnasium episode."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Mapping, Sequence

import rclpy
from rclpy.executors import SingleThreadedExecutor

from waypoint_rl.domain import FailureReason, Waypoint
from waypoint_rl.episode import BackendEpisodeResult
from waypoint_rl.reward import EpisodeMetrics

from .episode_reset_manager import EpisodeResetManager
from .diagnostic_trace import DiagnosticTrace, NavigationDiagnostic, json_safe
from .episode_timer import SimulationEpisodeTimer
from .execution_state import NavigationWaypoint, ROBOT_NAMES
from .joint_waypoint_executor import JointWaypointExecutor
from .reset_state import RobotResetPose, TargetResetSpec
from .target_registry_monitor import TargetRegistryMonitor
from .target_registry_state import TargetPhase, TargetSpec
from .trajectory_monitor import TrajectoryMonitor
from .trajectory_state import TrajectorySummary


class RosEpisodeBackend:
    """Run reset, centralized target registry, Nav2 and trajectory scoring."""

    def __init__(
        self,
        robot_poses: Sequence[RobotResetPose],
        targets: Sequence[TargetSpec],
        *,
        waypoint_count: int = 10,
        enforce_waypoint_count: bool = True,
        dwell_s: float = 0.5,
        waypoint_timeout_s: float = 60.0,
        episode_timeout_s: float = 420.0,
        wall_timeout_s: float = 600.0,
        detection_range_m: float = 0.5,
        yaw_tolerance_rad: float = math.radians(30.0),
        hold_s: float = 0.5,
        pose_max_age_s: float = 0.25,
        robot_radius_m: float = 0.12,
        desired_edge_clearance_m: float = 0.18,
        max_angular_speed_rps: float = 1.0,
        nominal_linear_speed_mps: float = 0.20,
        diagnostics_enabled: bool = False,
    ) -> None:
        if len(targets) == 0:
            raise ValueError("At least one target is required.")
        if episode_timeout_s <= 0.0:
            raise ValueError("episode_timeout_s must be positive.")
        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()
        self.targets = tuple(targets)
        self.diagnostics_enabled = diagnostics_enabled
        self.diagnostic_milestones: list[dict] = []
        self.episode_timeout_s = episode_timeout_s
        self.detection_range_m = detection_range_m
        self.yaw_tolerance_rad = yaw_tolerance_rad
        self.hold_s = hold_s
        self.pose_max_age_s = pose_max_age_s
        reset_targets = tuple(
            TargetResetSpec(
                target.target_id,
                target.entity_name,
                target.x,
                target.y,
            )
            for target in self.targets
        )
        self.reset_manager = EpisodeResetManager(robot_poses, reset_targets)
        self.waypoint_executor = JointWaypointExecutor(
            default_waypoint_count=waypoint_count,
            default_enforce_waypoint_count=enforce_waypoint_count,
            default_dwell_s=dwell_s,
            default_waypoint_timeout_s=waypoint_timeout_s,
            default_wall_timeout_s=wall_timeout_s,
        )
        self.trajectory_monitor = TrajectoryMonitor(
            robot_radius_m=robot_radius_m,
            desired_edge_clearance_m=desired_edge_clearance_m,
            max_angular_speed_rps=max_angular_speed_rps,
            episode_timeout_s=episode_timeout_s,
            nominal_linear_speed_mps=nominal_linear_speed_mps,
            pose_max_age_s=pose_max_age_s,
            diagnostics_enabled=diagnostics_enabled,
        )
        self.executor = SingleThreadedExecutor()
        for node in (
            self.reset_manager,
            self.waypoint_executor,
            self.trajectory_monitor,
        ):
            self.executor.add_node(node)
        self._closed = False
        self._episode_ready = False
        self._reset_allowed = True
        self._target_aware_skip_rules: dict[tuple[str, int], str] = {}
        self._target_aware_active_service_rules: dict[
            tuple[str, int], str
        ] = {}

    def configure_target_aware_support_skipping(
        self,
        rules: Mapping[tuple[str, int], str],
    ) -> None:
        """Configure support waypoints skipped only after target deletion commits."""
        self._require_open()
        if self._episode_ready or not self._reset_allowed:
            raise RuntimeError(
                "Configure target-aware skipping only between completed episodes."
            )
        known_targets = {target.target_id for target in self.targets}
        validated: dict[tuple[str, int], str] = {}
        for key, target_id in rules.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("Skip rule keys must be (robot, waypoint_index).")
            robot, waypoint_index = key
            if robot not in ROBOT_NAMES:
                raise ValueError(f"Unknown skip-rule robot: {robot}")
            if not isinstance(waypoint_index, int) or not (
                1 <= waypoint_index < self.waypoint_executor.waypoint_count
            ):
                raise ValueError(f"Invalid skip-rule waypoint index: {waypoint_index}")
            if target_id not in known_targets:
                raise ValueError(f"Unknown skip-rule target: {target_id}")
            validated[(robot, waypoint_index)] = target_id
        self._target_aware_skip_rules = validated
        self._target_aware_active_service_rules = {
            (robot, support_index - 1): target_id
            for (robot, support_index), target_id in validated.items()
        }

    def reset(self) -> dict[str, object]:
        self._require_open()
        if not self._reset_allowed:
            raise RuntimeError("Previous execution did not confirm action termination and physical stop; restart the simulation before resetting.")
        self.trajectory_monitor.stop_tracking()
        self._episode_ready = False
        if self.diagnostics_enabled:
            self.diagnostic_milestones = []
            focus = getattr(self, "diagnostic_focus", None)
            self.trajectory_monitor.diagnostic_trace = DiagnosticTrace(focus=focus)
            if focus is not None:
                navigation = NavigationDiagnostic()
                self.waypoint_executor.navigation_diagnostic = navigation
                self.trajectory_monitor.navigation_snapshot = navigation.snapshot
            self.trajectory_monitor.accumulator = None
            self.trajectory_monitor.data_failure_reason = None
            self._diagnostic_mark("before_reset")
        result = self.reset_manager.reset_episode(
            spin_once=self._spin_once,
            diagnostic_hook=self._diagnostic_mark if self.diagnostics_enabled else None,
        )
        self._diagnostic_mark("after_reset_costmaps_cleared")
        self._episode_ready = True
        return {
            "reset_sim_time_s": result.reset_sim_time_s,
            "respawned_targets": result.respawned_targets,
            "gazebo_pose_errors": result.gazebo_pose_errors,
            "amcl_pose_errors": result.amcl_pose_errors,
        }

    def execute(
        self,
        routes: dict[str, tuple[Waypoint, ...]],
    ) -> BackendEpisodeResult:
        self._require_open()
        if not self._episode_ready:
            raise RuntimeError("Call reset() before execute().")
        self._episode_ready = False
        self._reset_allowed = False
        navigation_routes = {
            robot: tuple(
                NavigationWaypoint(point.x, point.y, point.yaw)
                for point in routes[robot]
            )
            for robot in ROBOT_NAMES
        }
        target_monitor = TargetRegistryMonitor(
            self.targets,
            node_name="episode_target_registry_monitor",
            detection_range_m=self.detection_range_m,
            yaw_tolerance_rad=self.yaw_tolerance_rad,
            hold_s=self.hold_s,
            pose_max_age_s=self.pose_max_age_s,
        )
        self.executor.add_node(target_monitor)
        target_monitor_attached = True
        timer = SimulationEpisodeTimer(self.episode_timeout_s)
        terminal_summary: TrajectorySummary | None = None
        try:
            if not self._wait_for_runtime_ready(target_monitor, 30.0):
                raise RuntimeError(
                    "Map, clock, odometry, or target deletion service is unavailable."
                )

            def on_started(now_s: float) -> None:
                timer.start(now_s)
                self.trajectory_monitor.start_tracking(now_s)
                self._diagnostic_mark("route_started")

            def on_terminal_decided(_: str, __: str, now_s: float) -> None:
                nonlocal terminal_summary
                terminal_summary = self.trajectory_monitor.summary(now_s)
                self._diagnostic_mark("terminal_decided")
                self.trajectory_monitor.stop_tracking()

            def before_start() -> None:
                self.reset_manager.verify_start_ready(spin_once=self._spin_once)
                if not self.trajectory_monitor.wait_until_ready(
                    30.0,
                    self._spin_once,
                ):
                    raise RuntimeError(
                        "Trajectory monitor did not receive a coherent fresh "
                        "map/clock/odometry snapshot before dispatch."
                    )
                self._diagnostic_mark("pre_dispatch_pose_confirmed")

            def skip_condition(robot: str, waypoint_index: int) -> str | None:
                target_id = self._target_aware_skip_rules.get(
                    (robot, waypoint_index)
                )
                if target_id is None:
                    return None
                if target_monitor.registry.phases[target_id] is TargetPhase.DELETED:
                    return f"target_deleted:{target_id}"
                return None

            def active_completion_condition(
                robot: str,
                waypoint_index: int,
            ) -> str | None:
                target_id = self._target_aware_active_service_rules.get(
                    (robot, waypoint_index)
                )
                if target_id is None:
                    return None
                if target_monitor.registry.phases[target_id] is TargetPhase.DELETED:
                    return f"target_deleted:{target_id}"
                return None

            result = self.waypoint_executor.execute(
                navigation_routes,
                spin_once=self._spin_once,
                success_condition=lambda: (
                    "all_targets_deleted"
                    if target_monitor.registry.completed
                    else None
                ),
                failure_condition=lambda: self._runtime_failure(target_monitor),
                truncation_condition=lambda: self._timeout_reason(timer),
                on_started=on_started,
                on_robot_completed=lambda robot, _: (
                    self.trajectory_monitor.deactivate_robot(robot)
                ),
                on_terminal_decided=on_terminal_decided,
                wait_for_external_terminal=True,
                before_start=before_start,
                skip_condition=skip_condition,
                active_completion_condition=active_completion_condition,
                confirm_robot_stopped=lambda robot: (
                    self.reset_manager.wait_for_robot_stopped(
                        robot,
                        spin_once=self._spin_once,
                    )
                ),
            )
            summary = terminal_summary or self._trajectory_summary_or_empty()
            self._diagnostic_mark("execution_returned_after_cancellation")
            if not result.cancellation_complete:
                raise RuntimeError("Nav2 action termination is unresolved; reset is blocked.")
            failure_reason = self._map_failure_reason(result.failure_reason)
            completed = (
                result.succeeded
                and result.early_success_reason == "all_targets_deleted"
                and target_monitor.registry.completed
            )
            timed_out = (
                result.truncation_reason == "episode_timeout"
                and result.cancellation_complete
            )
            if not completed and not timed_out and failure_reason is None:
                failure_reason = FailureReason.NAV2_ABORT
            metrics = EpisodeMetrics(
                target_count=target_monitor.registry.deleted_count,
                total_target_count=len(self.targets),
                completed=completed,
                timed_out=timed_out,
                normalized_time=summary.normalized_time,
                normalized_length=summary.normalized_length,
                normalized_clearance_penalty=(
                    summary.normalized_clearance_penalty
                ),
                normalized_smoothness=summary.normalized_smoothness,
                failure_reason=failure_reason,
            )
            episode_start_s = timer.started_at_s

            def elapsed_from_start(timestamp_s: float) -> float | None:
                if episode_start_s is None:
                    return None
                return max(0.0, timestamp_s - episode_start_s)

            self._episode_ready = False
            episode_result = BackendEpisodeResult(
                metrics,
                {
                    "execution_failure_reason": result.failure_reason,
                    "early_success_reason": result.early_success_reason,
                    "truncation_reason": result.truncation_reason,
                    "completed_waypoints": result.completed_counts,
                    "cancel_terminal_statuses": result.cancel_terminal_statuses,
                    "cancellation_complete": result.cancellation_complete,
                    "physical_stop_confirmed": True,
                    "elapsed_sim_time_s": summary.elapsed_s,
                    "total_length_m": summary.total_length_m,
                    "minimum_edge_clearance_m": (
                        summary.minimum_edge_clearance_m
                    ),
                    "active_robot_time_s": summary.active_robot_time_s,
                    "trajectory_collision_reason": summary.collision_reason,
                    "normalized_time": summary.normalized_time,
                    "normalized_length": summary.normalized_length,
                    "normalized_clearance_penalty": (
                        summary.normalized_clearance_penalty
                    ),
                    "normalized_smoothness": summary.normalized_smoothness,
                    "waypoint_dispatches": [
                        {
                            "robot": dispatch.robot,
                            "waypoint_index": dispatch.waypoint_index,
                            "waypoint_number": dispatch.waypoint_index + 1,
                            "issued_at_sim_time_s": dispatch.issued_at_s,
                            "issued_elapsed_s": elapsed_from_start(
                                dispatch.issued_at_s
                            ),
                        }
                        for dispatch in result.dispatch_log
                    ],
                    "waypoint_completions": [
                        {
                            "robot": completion.robot,
                            "waypoint_index": completion.waypoint_index,
                            "waypoint_number": completion.waypoint_index + 1,
                            "dispatched_at_sim_time_s": (
                                completion.dispatched_at_s
                            ),
                            "reached_at_sim_time_s": completion.reached_at_s,
                            "dispatched_elapsed_s": elapsed_from_start(
                                completion.dispatched_at_s
                            ),
                            "reached_elapsed_s": elapsed_from_start(
                                completion.reached_at_s
                            ),
                            "navigation_duration_s": (
                                completion.navigation_duration_s
                            ),
                        }
                        for completion in result.waypoint_completions
                    ],
                    "waypoint_skips": [
                        {
                            "robot": skipped.robot,
                            "waypoint_index": skipped.waypoint_index,
                            "waypoint_number": skipped.waypoint_index + 1,
                            "skipped_at_sim_time_s": skipped.skipped_at_s,
                            "skipped_elapsed_s": elapsed_from_start(
                                skipped.skipped_at_s
                            ),
                            "reason": skipped.reason,
                            "target_id": self._target_aware_skip_rules.get(
                                (skipped.robot, skipped.waypoint_index)
                            ),
                        }
                        for skipped in result.waypoint_skips
                    ],
                    "waypoint_short_circuits": [
                        {
                            "robot": event.robot,
                            "waypoint_index": event.waypoint_index,
                            "waypoint_number": event.waypoint_index + 1,
                            "dispatched_at_sim_time_s": event.dispatched_at_s,
                            "short_circuited_at_sim_time_s": (
                                event.short_circuited_at_s
                            ),
                            "dispatched_elapsed_s": elapsed_from_start(
                                event.dispatched_at_s
                            ),
                            "short_circuited_elapsed_s": elapsed_from_start(
                                event.short_circuited_at_s
                            ),
                            "navigation_duration_s": event.navigation_duration_s,
                            "reason": event.reason,
                            "target_id": (
                                self._target_aware_active_service_rules.get(
                                    (event.robot, event.waypoint_index)
                                )
                            ),
                            "terminal_status": event.terminal_status,
                            "physical_stop_confirmed": (
                                event.physical_stop_confirmed
                            ),
                        }
                        for event in getattr(
                            result,
                            "waypoint_short_circuits",
                            (),
                        )
                    ],
                    "target_deletions": [
                        {
                            "target_id": deletion.target_id,
                            "robot": deletion.robot,
                            "claimed_at_sim_time_s": deletion.claimed_at_s,
                            "deleted_at_sim_time_s": deletion.deleted_at_s,
                            "claimed_elapsed_s": elapsed_from_start(
                                deletion.claimed_at_s
                            ),
                            "deleted_elapsed_s": elapsed_from_start(
                                deletion.deleted_at_s
                            ),
                        }
                        for deletion in target_monitor.registry.deletions
                    ],
                },
            )
            # Freeze all scoring fields before the extra stopping interval.
            # Detach the target monitor so stopping cannot collect new targets.
            self.executor.remove_node(target_monitor)
            target_monitor_attached = False
            self.reset_manager.wait_for_stopped(spin_once=self._spin_once)
            self._diagnostic_mark("post_cancel_stop_confirmed")
            self._reset_allowed = True
            return episode_result
        finally:
            self.trajectory_monitor.stop_tracking()
            if target_monitor_attached:
                self.executor.remove_node(target_monitor)
            target_monitor.destroy_node()

    def close(self) -> None:
        if self._closed:
            return
        self.trajectory_monitor.stop_tracking()
        for node in (
            self.trajectory_monitor,
            self.waypoint_executor,
            self.reset_manager,
        ):
            self.executor.remove_node(node)
            node.destroy_node()
        self.executor.shutdown()
        if self._owns_rclpy and rclpy.ok():
            rclpy.shutdown()
        self._closed = True

    def _wait_for_runtime_ready(
        self,
        target_monitor: TargetRegistryMonitor,
        timeout_s: float,
    ) -> bool:
        import time

        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < deadline:
            if target_monitor.ready and self.trajectory_monitor.ready:
                return True
            self._spin_once(0.1)
        return target_monitor.ready and self.trajectory_monitor.ready

    def _runtime_failure(self, target_monitor: TargetRegistryMonitor) -> str | None:
        if target_monitor.registry.failure_reason is not None:
            return f"target_registry:{target_monitor.registry.failure_reason}"
        return self.trajectory_monitor.failure_reason

    def _timeout_reason(self, timer: SimulationEpisodeTimer) -> str | None:
        now_s = self.waypoint_executor.sim_time_s
        if now_s is None or timer.started_at_s is None:
            return None
        return "episode_timeout" if timer.timed_out(now_s) else None

    @staticmethod
    def _map_failure_reason(reason: str | None) -> FailureReason | None:
        if reason is None:
            return None
        if reason.startswith("robot_obstacle_collision"):
            return FailureReason.ROBOT_OBSTACLE_COLLISION
        if reason == "robot_robot_collision":
            return FailureReason.ROBOT_ROBOT_COLLISION
        if reason == "waypoint_timeout":
            return FailureReason.WAYPOINT_TIMEOUT
        return FailureReason.NAV2_ABORT

    def _spin_once(self, timeout_s: float) -> None:
        self.executor.spin_once(timeout_sec=timeout_s)

    def _trajectory_summary_or_empty(self) -> TrajectorySummary:
        if self.trajectory_monitor.accumulator is not None:
            return self.trajectory_monitor.summary()
        return TrajectorySummary(
            elapsed_s=0.0,
            total_length_m=0.0,
            normalized_time=0.0,
            normalized_length=0.0,
            normalized_clearance_penalty=0.0,
            normalized_smoothness=0.0,
            minimum_edge_clearance_m=math.inf,
            collision_reason=None,
            active_robot_time_s=0.0,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("ROS episode backend is closed.")

    def _diagnostic_mark(self, label: str) -> None:
        if not self.diagnostics_enabled:
            return
        manager = self.reset_manager
        self.diagnostic_milestones.append({
            "label": label,
            "trajectory": self.trajectory_monitor.diagnostic_snapshot(),
            "reset_manager_sim_time_s": manager.latest_sim_time_s,
            "reset_manager_odometry": {name: None if sample is None else asdict(sample) for name, sample in manager.odom_samples.items()},
            "amcl": {name: None if sample is None else asdict(sample) for name, sample in manager.amcl_samples.items()},
            "stop_confirmation": manager.last_stop_confirmation,
        })

    def diagnostic_payload(self) -> dict:
        """Expose bounded observations, including evidence after an exception."""
        monitor = self.trajectory_monitor
        grid = monitor.grid
        return json_safe({
            "enabled": self.diagnostics_enabled,
            "pose_source": "odom; not an independent Gazebo contact measurement",
            "cmd_vel_timestamp": "reception using latest clock; Twist has no header; missing does not imply zero",
            "collision_geometry": "static cell distance field minus half-cell diagonal and robot radius; pair center distance minus two radii",
            "robot_radius_m": monitor.robot_radius_m,
            "pose_max_age_s": monitor.pose_max_age_s,
            "reset_protocol": "continuous_stop_amcl_generation_v2",
            "stable_stop_duration_s": self.reset_manager.stable_stop_duration_s,
            "reset_odom_max_age_s": self.reset_manager.odometry_max_age_s,
            "reset_amcl_stamp_slack_s": self.reset_manager.amcl_stamp_slack_s,
            "expected_reset_poses": {name: asdict(pose) for name, pose in self.reset_manager.robot_poses.items()},
            "map_geometry": None if grid is None else {key: getattr(grid, key) for key in ("width", "height", "resolution", "origin_x", "origin_y", "origin_yaw")},
            "milestones": self.diagnostic_milestones,
            "trace": monitor.diagnostic_trace.payload(),
        })
