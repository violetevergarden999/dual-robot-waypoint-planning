"""Repeatable Gazebo and Nav2 reset for the fixed two-robot episode."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math
import time
from typing import Any, Callable, Mapping, Sequence

from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState, SpawnEntity
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from nav2_msgs.srv import ClearEntireCostmap, SetInitialPose
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

from .execution_state import ROBOT_NAMES
from .occupancy_grid_los import quaternion_yaw
from .reset_state import (
    ContinuousStabilityWindow,
    RobotResetPose,
    TargetResetSpec,
    planar_pose_error,
    render_target_model_sdf,
    wait_for_entities_present,
)


@dataclass(frozen=True)
class ResetPoseSample:
    x: float
    y: float
    yaw: float
    stamp_s: float
    planar_linear_speed: float = 0.0
    yaw_rate: float = 0.0


@dataclass(frozen=True)
class EpisodeResetResult:
    respawned_targets: tuple[str, ...]
    gazebo_pose_errors: dict[str, tuple[float, float]]
    amcl_pose_errors: dict[str, tuple[float, float]]
    reset_sim_time_s: float


class RobotPoseSettleTimeout(RuntimeError):
    """Raised when reset pose samples do not satisfy the settle contract."""


class EpisodeResetManager(Node):
    """Restore entities, localization and costmaps without restarting Gazebo."""

    def __init__(
        self,
        robot_poses: Sequence[RobotResetPose],
        targets: Sequence[TargetResetSpec],
        *,
        service_timeout_s: float = 30.0,
        settle_timeout_s: float = 30.0,
        gazebo_translation_tolerance_m: float = 0.05,
        gazebo_yaw_tolerance_rad: float = 0.10,
        amcl_translation_tolerance_m: float = 0.20,
        amcl_yaw_tolerance_rad: float = 0.35,
        amcl_reset_attempts: int = 3,
        amcl_stamp_slack_s: float = 0.05,
        stable_stop_duration_s: float = 1.0,
        odometry_max_age_s: float = 0.25,
    ) -> None:
        super().__init__("episode_reset_manager")
        poses_by_name = {pose.name: pose for pose in robot_poses}
        if set(poses_by_name) != set(ROBOT_NAMES):
            raise ValueError(f"Robot reset poses must contain exactly {ROBOT_NAMES}.")
        if not targets:
            raise ValueError("At least one reset target is required.")
        if len({target.entity_name for target in targets}) != len(targets):
            raise ValueError("Target entity names must be unique.")
        if (
            isinstance(amcl_reset_attempts, bool)
            or not isinstance(amcl_reset_attempts, int)
            or amcl_reset_attempts < 1
        ):
            raise ValueError("amcl_reset_attempts must be a positive integer.")
        for value in (
            service_timeout_s,
            settle_timeout_s,
            gazebo_translation_tolerance_m,
            gazebo_yaw_tolerance_rad,
            amcl_translation_tolerance_m,
            amcl_yaw_tolerance_rad,
            stable_stop_duration_s,
            odometry_max_age_s,
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("Reset timeouts and tolerances must be positive.")
        if not math.isfinite(amcl_stamp_slack_s) or amcl_stamp_slack_s < 0.0:
            raise ValueError("amcl_stamp_slack_s must be finite and nonnegative.")

        self.robot_poses = {name: poses_by_name[name] for name in ROBOT_NAMES}
        self.targets = tuple(targets)
        self.service_timeout_s = service_timeout_s
        self.settle_timeout_s = settle_timeout_s
        self.gazebo_translation_tolerance_m = gazebo_translation_tolerance_m
        self.gazebo_yaw_tolerance_rad = gazebo_yaw_tolerance_rad
        self.amcl_translation_tolerance_m = amcl_translation_tolerance_m
        self.amcl_yaw_tolerance_rad = amcl_yaw_tolerance_rad
        self.amcl_reset_attempts = int(amcl_reset_attempts)
        self.amcl_stamp_slack_s = amcl_stamp_slack_s
        self.stable_stop_duration_s = stable_stop_duration_s
        self.odometry_max_age_s = odometry_max_age_s
        self.command_samples: dict[str, dict[str, float] | None] = {
            robot: None for robot in ROBOT_NAMES
        }
        self._motion_generation = 0
        self._robot_motion_generations = {
            robot: 0 for robot in ROBOT_NAMES
        }
        self._pose_generation = 0
        self.last_stop_confirmation: dict[str, object] = {}
        self.last_robot_stop_confirmations: dict[str, dict[str, object]] = {}
        self.last_readiness_diagnostics: dict[str, object] = {}
        self.last_readiness_error: str | None = None
        self.stop_request_publishers = {
            robot: self.create_publisher(Twist, f"/{robot}/cmd_vel_nav", 10)
            for robot in ROBOT_NAMES
        }
        self.command_subscriptions: dict[str, object] = {}

        self.latest_sim_time_s: float | None = None
        self.odom_samples: dict[str, ResetPoseSample | None] = {
            robot: None for robot in ROBOT_NAMES
        }
        self._odom_history: dict[str, deque[ResetPoseSample]] = {
            robot: deque(maxlen=32) for robot in ROBOT_NAMES
        }
        self.amcl_samples: dict[str, ResetPoseSample | None] = {
            robot: None for robot in ROBOT_NAMES
        }
        self._amcl_generations: dict[str, int] = {
            robot: 0 for robot in ROBOT_NAMES
        }

        self.get_entity_client = self.create_client(
            GetEntityState, "/get_entity_state"
        )
        self.set_entity_client = self.create_client(
            SetEntityState, "/set_entity_state"
        )
        self.spawn_entity_client = self.create_client(SpawnEntity, "/spawn_entity")
        self.initial_pose_clients = {
            robot: self.create_client(SetInitialPose, f"/{robot}/set_initial_pose")
            for robot in ROBOT_NAMES
        }
        self.clear_costmap_clients = {
            (robot, scope): self.create_client(
                ClearEntireCostmap,
                f"/{robot}/{scope}_costmap/clear_entirely_{scope}_costmap",
            )
            for robot in ROBOT_NAMES
            for scope in ("global", "local")
        }

        self.create_subscription(
            Clock, "/clock", self._on_clock, qos_profile_sensor_data
        )
        amcl_qos = QoSProfile(depth=1)
        amcl_qos.reliability = ReliabilityPolicy.RELIABLE
        amcl_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        for robot in ROBOT_NAMES:
            self.command_subscriptions[robot] = self.create_subscription(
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
            self.create_subscription(
                PoseWithCovarianceStamped,
                f"/{robot}/amcl_pose",
                lambda message, name=robot: self._on_amcl_pose(name, message),
                amcl_qos,
            )

    def wait_until_ready(
        self,
        *,
        spin_once: Callable[[float], None] | None = None,
    ) -> bool:
        """Wait for reset services and prove both command pipelines are active."""
        spin = self._default_spin_once if spin_once is None else spin_once
        clients = (
            self.get_entity_client,
            self.set_entity_client,
            self.spawn_entity_client,
            *self.initial_pose_clients.values(),
            *self.clear_costmap_clients.values(),
        )
        self.last_readiness_diagnostics = {}
        self.last_readiness_error = None
        deadline = time.monotonic() + self.service_timeout_s
        zero_request_started_wall_s: float | None = None
        next_zero_s = time.monotonic()
        while rclpy.ok() and time.monotonic() < deadline:
            services_ready = all(
                client.service_is_ready() for client in clients
            )
            clock_ready = self.latest_sim_time_s is not None
            pipeline = self._command_pipeline_diagnostics(
                zero_request_started_wall_s
            )
            endpoints_ready = all(
                bool(item["endpoints_ready"])
                for item in pipeline.values()
            )
            if clock_ready and services_ready and endpoints_ready:
                now_wall_s = time.monotonic()
                if zero_request_started_wall_s is None:
                    zero_request_started_wall_s = now_wall_s
                    next_zero_s = now_wall_s
                if now_wall_s >= next_zero_s:
                    for publisher in self.stop_request_publishers.values():
                        publisher.publish(Twist())
                    next_zero_s = now_wall_s + 0.1
                pipeline = self._command_pipeline_diagnostics(
                    zero_request_started_wall_s
                )
                if all(
                    bool(item["fresh_zero_observed"])
                    for item in pipeline.values()
                ):
                    self.last_readiness_diagnostics = {
                        "clock_ready": clock_ready,
                        "services_ready": services_ready,
                        "command_pipeline": pipeline,
                    }
                    return True
            else:
                # A handshake may not span a graph disconnect or an incomplete
                # lifecycle transition. Require a new downstream sample after
                # all endpoints become available together.
                zero_request_started_wall_s = None

            self.last_readiness_diagnostics = {
                "clock_ready": clock_ready,
                "services_ready": services_ready,
                "command_pipeline": pipeline,
            }
            spin(0.1)

        pipeline = self._command_pipeline_diagnostics(
            zero_request_started_wall_s
        )
        self.last_readiness_diagnostics = {
            "clock_ready": self.latest_sim_time_s is not None,
            "services_ready": all(
                client.service_is_ready() for client in clients
            ),
            "command_pipeline": pipeline,
        }
        self.last_readiness_error = self._readiness_failure_message(
            self.last_readiness_diagnostics
        )
        return False

    def _command_pipeline_diagnostics(
        self,
        zero_request_started_wall_s: float | None,
    ) -> dict[str, dict[str, object]]:
        diagnostics: dict[str, dict[str, object]] = {}
        for robot in ROBOT_NAMES:
            input_subscribers = int(
                self.count_subscribers(f"/{robot}/cmd_vel_nav")
            )
            output_publishers = int(
                self.count_publishers(f"/{robot}/cmd_vel")
            )
            command = self.command_samples[robot]
            fresh_zero_observed = (
                zero_request_started_wall_s is not None
                and command is not None
                and math.isfinite(command["magnitude"])
                and command["magnitude"] <= 1e-6
                and command["received_wall_s"] >= zero_request_started_wall_s
            )
            diagnostics[robot] = {
                "input_subscribers": input_subscribers,
                "output_publishers": output_publishers,
                "endpoints_ready": (
                    input_subscribers >= 1 and output_publishers >= 1
                ),
                "fresh_zero_observed": fresh_zero_observed,
                "command": command,
            }
        return diagnostics

    @staticmethod
    def _readiness_failure_message(
        diagnostics: Mapping[str, object],
    ) -> str:
        if not diagnostics.get("clock_ready") or not diagnostics.get(
            "services_ready"
        ):
            return (
                "Reset services or simulation clock are unavailable; "
                f"diagnostics={diagnostics}"
            )
        pipeline = diagnostics.get("command_pipeline", {})
        failures: list[str] = []
        if isinstance(pipeline, Mapping):
            for robot in ROBOT_NAMES:
                item = pipeline.get(robot, {})
                if not isinstance(item, Mapping):
                    failures.append(f"{robot} diagnostics unavailable")
                elif not item.get("endpoints_ready"):
                    failures.append(
                        f"{robot} endpoints unmatched "
                        f"(input_subscribers={item.get('input_subscribers')}, "
                        f"output_publishers={item.get('output_publishers')})"
                    )
                elif not item.get("fresh_zero_observed"):
                    failures.append(
                        f"{robot} produced no downstream cmd_vel after zero request"
                    )
        detail = "; ".join(failures) or "unknown command-pipeline failure"
        return f"Command pipeline unavailable: {detail}; diagnostics={diagnostics}"

    def reset_episode(
        self,
        *,
        spin_once: Callable[[float], None] | None = None,
        diagnostic_hook: Callable[[str], None] | None = None,
    ) -> EpisodeResetResult:
        """Perform one complete reset and verify fresh Gazebo and AMCL poses."""
        spin = self._default_spin_once if spin_once is None else spin_once
        if not self.wait_until_ready(spin_once=spin):
            raise RuntimeError(
                self.last_readiness_error
                or "Episode reset prerequisites are unavailable."
            )
        reset_started_s = self._require_sim_time()
        if diagnostic_hook is not None:
            diagnostic_hook("reset_services_ready")

        # No teleport until downstream output and physical odometry are quiet.
        self.wait_for_stopped(spin_once=spin)
        if diagnostic_hook is not None:
            diagnostic_hook("pre_reset_stop_confirmed")

        self.odom_samples = {robot: None for robot in ROBOT_NAMES}
        pose_set_started_s = self._require_sim_time()
        for robot in ROBOT_NAMES:
            self.set_entity_pose(self.robot_poses[robot], spin_once=spin)
        gazebo_errors = self._wait_for_robot_poses(
            self.odom_samples,
            translation_tolerance_m=self.gazebo_translation_tolerance_m,
            yaw_tolerance_rad=self.gazebo_yaw_tolerance_rad,
            require_stopped=True,
            minimum_stamp_s=pose_set_started_s,
            spin_once=spin,
        )

        if diagnostic_hook is not None:
            diagnostic_hook("robot_pose_settle_complete")
        respawned = self._restore_targets(spin)

        if diagnostic_hook is not None:
            diagnostic_hook("targets_restored")

        amcl_errors = self._reset_amcl_poses(spin)

        if diagnostic_hook is not None:
            diagnostic_hook("amcl_reset_complete")

        for key, client in self.clear_costmap_clients.items():
            self._call_service(
                client,
                ClearEntireCostmap.Request(),
                f"clear_costmap:{key[0]}:{key[1]}",
                spin,
            )

        gazebo_errors = self.verify_start_ready(spin_once=spin)
        if diagnostic_hook is not None:
            diagnostic_hook("final_reset_pose_confirmed")

        return EpisodeResetResult(
            tuple(respawned),
            gazebo_errors,
            amcl_errors,
            reset_started_s,
        )

    def set_entity_pose(
        self,
        pose: RobotResetPose,
        *,
        spin_once: Callable[[float], None] | None = None,
    ) -> None:
        """Set one Gazebo entity pose and explicitly zero all velocity."""
        spin = self._default_spin_once if spin_once is None else spin_once
        request = SetEntityState.Request()
        request.state = self._entity_state(
            pose.name,
            pose.x,
            pose.y,
            pose.z,
            pose.yaw,
        )
        response = self._call_service(
            self.set_entity_client,
            request,
            f"set_entity_state:{pose.name}",
            spin,
        )
        if response is None or not response.success:
            raise RuntimeError(f"Gazebo rejected reset pose for {pose.name}.")

    def entity_exists(
        self,
        entity_name: str,
        *,
        spin_once: Callable[[float], None] | None = None,
    ) -> bool:
        spin = self._default_spin_once if spin_once is None else spin_once
        request = GetEntityState.Request()
        request.name = entity_name
        request.reference_frame = "world"
        response = self._call_service(
            self.get_entity_client,
            request,
            f"get_entity_state:{entity_name}",
            spin,
        )
        return response is not None and bool(response.success)

    def _restore_targets(self, spin_once: Callable[[float], None]) -> list[str]:
        respawned: list[str] = []
        targets_by_entity = {target.entity_name: target for target in self.targets}

        def restore_missing(entity_name: str) -> None:
            target = targets_by_entity[entity_name]
            self.get_logger().info(
                f"Reset detected absent target {entity_name}; requesting respawn."
            )
            request = SpawnEntity.Request()
            request.name = target.entity_name
            request.xml = render_target_model_sdf(target)
            request.robot_namespace = ""
            request.initial_pose.position.x = target.x
            request.initial_pose.position.y = target.y
            request.initial_pose.position.z = target.z
            request.initial_pose.orientation.w = 1.0
            request.reference_frame = "world"
            response = self._call_service(
                self.spawn_entity_client,
                request,
                f"spawn_entity:{target.entity_name}",
                spin_once,
            )
            if response is None or not response.success:
                message = "empty response" if response is None else response.status_message
                raise RuntimeError(
                    f"Gazebo rejected target respawn {target.entity_name}: {message}"
                )
            self.get_logger().info(
                f"Gazebo accepted target respawn {target.entity_name}: "
                f"{response.status_message}"
            )
            respawned.append(target.target_id)

        missing = wait_for_entities_present(
            tuple(targets_by_entity),
            lambda entity_name: self.entity_exists(
                entity_name,
                spin_once=spin_once,
            ),
            spin_once,
            timeout_s=self.service_timeout_s,
            stable_absence_s=1.0,
            stable_presence_s=0.5,
            restore_missing=restore_missing,
        )
        if missing:
            raise RuntimeError(
                f"Targets remain absent after reset: {list(missing)}"
            )
        return respawned

    def _set_initial_pose(
        self,
        pose: RobotResetPose,
        spin_once: Callable[[float], None],
    ) -> None:
        request = SetInitialPose.Request()
        request.pose.header.frame_id = "map"
        now_s = self._require_sim_time()
        request.pose.header.stamp.sec = int(now_s)
        request.pose.header.stamp.nanosec = int((now_s - int(now_s)) * 1e9)
        request.pose.pose.pose.position.x = pose.x
        request.pose.pose.pose.position.y = pose.y
        request.pose.pose.pose.position.z = 0.0
        request.pose.pose.pose.orientation.z = math.sin(pose.yaw / 2.0)
        request.pose.pose.pose.orientation.w = math.cos(pose.yaw / 2.0)
        request.pose.pose.covariance[0] = 0.01
        request.pose.pose.covariance[7] = 0.01
        request.pose.pose.covariance[35] = 0.01
        self._call_service(
            self.initial_pose_clients[pose.name],
            request,
            f"set_initial_pose:{pose.name}",
            spin_once,
        )

    def _reset_amcl_poses(
        self,
        spin_once: Callable[[float], None],
    ) -> dict[str, tuple[float, float]]:
        """Set both AMCL poses, retrying within the original settle budget."""
        attempt_timeout_s = self.settle_timeout_s / self.amcl_reset_attempts
        last_error: RobotPoseSettleTimeout | None = None
        for attempt in range(1, self.amcl_reset_attempts + 1):
            reset_started_s = self._require_sim_time()
            minimum_generations = {
                robot: self._amcl_generations[robot] + 1
                for robot in ROBOT_NAMES
            }
            self.amcl_samples = {robot: None for robot in ROBOT_NAMES}
            for robot in ROBOT_NAMES:
                self._set_initial_pose(self.robot_poses[robot], spin_once)
            try:
                return self._wait_for_robot_poses(
                    self.amcl_samples,
                    translation_tolerance_m=self.amcl_translation_tolerance_m,
                    yaw_tolerance_rad=self.amcl_yaw_tolerance_rad,
                    require_stopped=False,
                    minimum_stamp_s=reset_started_s,
                    timestamp_slack_s=self.amcl_stamp_slack_s,
                    sample_generations=self._amcl_generations,
                    minimum_generations=minimum_generations,
                    spin_once=spin_once,
                    timeout_s=attempt_timeout_s,
                    sample_label="AMCL",
                )
            except RobotPoseSettleTimeout as error:
                last_error = error
                if attempt < self.amcl_reset_attempts:
                    self.get_logger().warning(
                        "AMCL reset attempt "
                        f"{attempt}/{self.amcl_reset_attempts} did not settle; "
                        "retrying set_initial_pose for both robots. "
                        f"Details: {error}"
                    )
        raise RuntimeError(
            "AMCL reset failed after "
            f"{self.amcl_reset_attempts} attempts: {last_error}"
        )

    def _wait_for_robot_poses(
        self,
        samples: Mapping[str, ResetPoseSample | None],
        *,
        translation_tolerance_m: float,
        yaw_tolerance_rad: float,
        require_stopped: bool,
        minimum_stamp_s: float,
        timestamp_slack_s: float = 0.0,
        sample_generations: Mapping[str, int] | None = None,
        minimum_generations: Mapping[str, int] | None = None,
        spin_once: Callable[[float], None],
        timeout_s: float | None = None,
        sample_label: str = "robot",
    ) -> dict[str, tuple[float, float]]:
        effective_timeout_s = (
            self.settle_timeout_s if timeout_s is None else timeout_s
        )
        if not math.isfinite(timestamp_slack_s) or timestamp_slack_s < 0.0:
            raise ValueError("timestamp_slack_s must be finite and nonnegative.")
        if (sample_generations is None) != (minimum_generations is None):
            raise ValueError(
                "sample_generations and minimum_generations must be provided together."
            )
        if require_stopped:
            return self._wait_for_quiescence(
                spin_once, require_pose=True, request_zero=False,
                minimum_stamp_s=minimum_stamp_s,
                translation_tolerance_m=translation_tolerance_m,
                yaw_tolerance_rad=yaw_tolerance_rad,
                timeout_s=effective_timeout_s,
            )
        deadline = time.monotonic() + effective_timeout_s
        latest_errors: dict[str, tuple[float, float]] = {}
        latest_diagnostics: dict[str, dict[str, object]] = {}
        while rclpy.ok() and time.monotonic() < deadline:
            spin_once(0.05)
            latest_errors = {}
            latest_diagnostics = {}
            all_valid = True
            for robot in ROBOT_NAMES:
                sample = samples[robot]
                if sample is None:
                    all_valid = False
                    latest_diagnostics[robot] = {"status": "missing"}
                    continue
                if sample_generations is not None and minimum_generations is not None:
                    generation = sample_generations[robot]
                    minimum_generation = minimum_generations[robot]
                    if generation < minimum_generation:
                        all_valid = False
                        latest_diagnostics[robot] = {
                            "status": "pre_reset_generation",
                            "generation": generation,
                            "minimum_generation": minimum_generation,
                            "stamp_s": sample.stamp_s,
                        }
                        continue
                if sample.stamp_s + timestamp_slack_s + 1e-6 < minimum_stamp_s:
                    all_valid = False
                    latest_diagnostics[robot] = {
                        "status": "stale",
                        "stamp_s": sample.stamp_s,
                        "minimum_stamp_s": minimum_stamp_s,
                        "timestamp_slack_s": timestamp_slack_s,
                    }
                    continue
                errors = planar_pose_error(
                    sample.x,
                    sample.y,
                    sample.yaw,
                    self.robot_poses[robot],
                )
                latest_errors[robot] = errors
                stopped = (
                    sample.planar_linear_speed <= 0.02
                    and sample.yaw_rate <= 0.02
                )
                pose_valid = (
                    errors[0] <= translation_tolerance_m
                    and errors[1] <= yaw_tolerance_rad
                )
                latest_diagnostics[robot] = {
                    "status": "valid" if pose_valid else "outside_tolerance",
                    "translation_error_m": errors[0],
                    "yaw_error_rad": errors[1],
                    "stamp_s": sample.stamp_s,
                    "planar_linear_speed_mps": sample.planar_linear_speed,
                    "yaw_rate_rps": sample.yaw_rate,
                    "stopped": stopped,
                }
                if (
                    not pose_valid
                    or (require_stopped and not stopped)
                ):
                    all_valid = False
            if all_valid and len(latest_errors) == len(ROBOT_NAMES):
                return latest_errors
        raise RobotPoseSettleTimeout(
            f"{sample_label} reset pose did not settle within "
            f"{effective_timeout_s:.3f}s; diagnostics={latest_diagnostics}"
        )

    def wait_for_stopped(self, *, spin_once: Callable[[float], None]) -> None:
        """Drain the smoother only after the caller confirms action termination."""
        self._wait_for_quiescence(
            spin_once, require_pose=False, request_zero=True,
            minimum_stamp_s=self._require_sim_time(),
            translation_tolerance_m=self.gazebo_translation_tolerance_m,
            yaw_tolerance_rad=self.gazebo_yaw_tolerance_rad,
            timeout_s=self.settle_timeout_s,
        )

    def wait_for_robot_stopped(
        self,
        robot: str,
        *,
        spin_once: Callable[[float], None],
    ) -> None:
        """Confirm one canceled robot is continuously stopped while its peer moves."""
        if robot not in ROBOT_NAMES:
            raise ValueError(f"Unknown robot: {robot}")
        started_wall_s = time.monotonic()
        deadline = started_wall_s + self.settle_timeout_s
        next_zero_s = started_wall_s
        minimum_stamp_s = self._require_sim_time()
        window = ContinuousStabilityWindow(self.stable_stop_duration_s)
        diagnostics: dict[str, object] = {}
        while rclpy.ok() and time.monotonic() < deadline:
            if time.monotonic() >= next_zero_s:
                self.stop_request_publishers[robot].publish(Twist())
                next_zero_s = time.monotonic() + 0.1
            spin_once(0.05)
            now_s = self._require_sim_time()
            sample = next(
                (
                    item
                    for item in reversed(self._odom_history[robot])
                    if item.stamp_s <= now_s + 1e-6
                ),
                None,
            )
            command = self.command_samples[robot]
            valid = sample is not None and command is not None
            diagnostic: dict[str, object] = {"command": command}
            evidence_s = math.nan
            if sample is not None:
                evidence_s = sample.stamp_s
                age = now_s - sample.stamp_s
                finite = all(
                    math.isfinite(value)
                    for value in (
                        sample.x,
                        sample.y,
                        sample.yaw,
                        sample.stamp_s,
                        sample.planar_linear_speed,
                        sample.yaw_rate,
                    )
                )
                valid = valid and finite and -1e-6 <= age <= self.odometry_max_age_s
                valid = valid and sample.stamp_s + 1e-6 >= minimum_stamp_s
                valid = (
                    valid
                    and abs(sample.planar_linear_speed) <= 0.02
                    and abs(sample.yaw_rate) <= 0.02
                )
                diagnostic.update(
                    age_s=age,
                    speed=sample.planar_linear_speed,
                    yaw_rate=sample.yaw_rate,
                )
            if command is not None:
                valid = (
                    valid
                    and math.isfinite(command["magnitude"])
                    and command["magnitude"] <= 1e-6
                    and command["received_wall_s"] >= started_wall_s
                )
            diagnostic["valid"] = valid
            diagnostics = diagnostic
            if window.update(
                evidence_s,
                valid,
                self._robot_motion_generations[robot],
            ):
                self.last_robot_stop_confirmations[robot] = {
                    "sim_time_s": now_s,
                    "evidence_end_s": evidence_s,
                    "stable_duration_s": self.stable_stop_duration_s,
                    "robot": robot,
                    "diagnostics": diagnostic,
                }
                return
        raise RobotPoseSettleTimeout(
            f"Continuous single-robot stop gate timed out for {robot} after "
            f"{self.settle_timeout_s:.3f}s; diagnostics={diagnostics}"
        )

    def verify_start_ready(
        self, *, spin_once: Callable[[float], None]
    ) -> dict[str, tuple[float, float]]:
        """Recheck the actual start after localization/costmaps/server discovery."""
        return self._wait_for_robot_poses(
            self.odom_samples,
            translation_tolerance_m=self.gazebo_translation_tolerance_m,
            yaw_tolerance_rad=self.gazebo_yaw_tolerance_rad,
            require_stopped=True, minimum_stamp_s=self._require_sim_time(),
            spin_once=spin_once, sample_label="final_start",
        )

    def _wait_for_quiescence(
        self, spin_once: Callable[[float], None], *, require_pose: bool,
        request_zero: bool, minimum_stamp_s: float,
        translation_tolerance_m: float, yaw_tolerance_rad: float,
        timeout_s: float,
    ) -> dict[str, tuple[float, float]]:
        started_wall_s = time.monotonic()
        deadline = started_wall_s + timeout_s
        next_zero_s = started_wall_s
        window = ContinuousStabilityWindow(self.stable_stop_duration_s)
        diagnostics: dict[str, object] = {}
        while rclpy.ok() and time.monotonic() < deadline:
            if request_zero and time.monotonic() >= next_zero_s:
                for publisher in self.stop_request_publishers.values():
                    publisher.publish(Twist())
                next_zero_s = time.monotonic() + 0.1
            spin_once(0.05)
            now_s = self._require_sim_time()
            errors: dict[str, tuple[float, float]] = {}
            stamps: list[float] = []
            all_valid = True
            for robot in ROBOT_NAMES:
                # Odom may arrive ahead of the 10 Hz clock. Use the newest
                # coherent sample instead of treating future data as evidence.
                sample = next((item for item in reversed(self._odom_history[robot]) if item.stamp_s <= now_s + 1e-6), None)
                command = self.command_samples[robot]
                valid = sample is not None and command is not None
                diagnostic: dict[str, object] = {"command": command}
                if sample is not None:
                    age = now_s - sample.stamp_s
                    finite = all(math.isfinite(value) for value in (
                        sample.x, sample.y, sample.yaw, sample.stamp_s,
                        sample.planar_linear_speed, sample.yaw_rate,
                    ))
                    errors[robot] = planar_pose_error(sample.x, sample.y, sample.yaw, self.robot_poses[robot])
                    valid = valid and finite and -1e-6 <= age <= self.odometry_max_age_s
                    valid = valid and sample.stamp_s + 1e-6 >= minimum_stamp_s
                    valid = valid and abs(sample.planar_linear_speed) <= 0.02 and abs(sample.yaw_rate) <= 0.02
                    if require_pose:
                        valid = valid and errors[robot][0] <= translation_tolerance_m and errors[robot][1] <= yaw_tolerance_rad
                    stamps.append(sample.stamp_s)
                    diagnostic.update(age_s=age, pose_error=errors[robot], speed=sample.planar_linear_speed, yaw_rate=sample.yaw_rate)
                if command is not None:
                    valid = valid and math.isfinite(command["magnitude"]) and command["magnitude"] <= 1e-6
                    if request_zero:
                        # Do not reuse a zero observed before this stop request.
                        valid = valid and command["received_wall_s"] >= started_wall_s
                diagnostic["valid"] = valid
                diagnostics[robot] = diagnostic
                all_valid = all_valid and valid
            generation = self._motion_generation + (self._pose_generation if require_pose else 0)
            evidence_s = min(stamps) if len(stamps) == len(ROBOT_NAMES) else math.nan
            if window.update(evidence_s, all_valid, generation):
                self.last_stop_confirmation = {
                    "sim_time_s": now_s, "evidence_end_s": evidence_s,
                    "stable_duration_s": self.stable_stop_duration_s,
                    "require_pose": require_pose, "robots": diagnostics,
                }
                return errors
        raise RobotPoseSettleTimeout(
            f"Continuous stop/start gate timed out after {timeout_s:.3f}s "
            f"(require_pose={require_pose}); diagnostics={diagnostics}"
        )

    def _on_command(self, robot: str, message: Twist) -> None:
        values = [float(getattr(vector, axis)) for vector in (message.linear, message.angular) for axis in ("x", "y", "z")]
        magnitude = max(abs(value) for value in values) if all(math.isfinite(value) for value in values) else math.inf
        self.command_samples[robot] = {
            "magnitude": magnitude, "received_wall_s": time.monotonic(),
            "linear_x": float(message.linear.x), "angular_z": float(message.angular.z),
        }
        if magnitude > 1e-6:
            self._motion_generation += 1
            self._robot_motion_generations[robot] += 1

    def _call_service(
        self,
        client: Any,
        request: Any,
        label: str,
        spin_once: Callable[[float], None],
    ) -> Any:
        if not client.service_is_ready():
            raise RuntimeError(f"Service is not ready: {label}")
        future = client.call_async(request)
        deadline = time.monotonic() + self.service_timeout_s
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            spin_once(0.05)
        if not future.done():
            raise RuntimeError(f"Service call timed out: {label}")
        try:
            return future.result()
        except Exception as error:
            raise RuntimeError(f"Service call failed: {label}: {error!r}") from error

    @staticmethod
    def _entity_state(
        name: str,
        x: float,
        y: float,
        z: float,
        yaw: float,
    ) -> EntityState:
        state = EntityState()
        state.name = name
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = z
        state.pose.orientation.z = math.sin(yaw / 2.0)
        state.pose.orientation.w = math.cos(yaw / 2.0)
        state.reference_frame = "world"
        return state

    def _on_clock(self, message: Clock) -> None:
        self.latest_sim_time_s = (
            float(message.clock.sec) + float(message.clock.nanosec) * 1e-9
        )

    def _on_odometry(self, robot: str, message: Odometry) -> None:
        pose = message.pose.pose
        twist = message.twist.twist
        self.odom_samples[robot] = ResetPoseSample(
            float(pose.position.x),
            float(pose.position.y),
            quaternion_yaw(
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            ),
            self._stamp_s(message.header.stamp),
            math.hypot(float(twist.linear.x), float(twist.linear.y)),
            abs(float(twist.angular.z)),
        )
        sample = self.odom_samples[robot]
        self._odom_history[robot].append(sample)
        if not all(math.isfinite(value) for value in (sample.x, sample.y, sample.yaw, sample.planar_linear_speed, sample.yaw_rate)):
            self._motion_generation += 1
            self._robot_motion_generations[robot] += 1
            self._pose_generation += 1
        else:
            if sample.planar_linear_speed > 0.02 or sample.yaw_rate > 0.02:
                self._motion_generation += 1
                self._robot_motion_generations[robot] += 1
            errors = planar_pose_error(sample.x, sample.y, sample.yaw, self.robot_poses[robot])
            if errors[0] > self.gazebo_translation_tolerance_m or errors[1] > self.gazebo_yaw_tolerance_rad:
                self._pose_generation += 1

    def _on_amcl_pose(
        self,
        robot: str,
        message: PoseWithCovarianceStamped,
    ) -> None:
        pose = message.pose.pose
        self._amcl_generations[robot] += 1
        self.amcl_samples[robot] = ResetPoseSample(
            float(pose.position.x),
            float(pose.position.y),
            quaternion_yaw(
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            ),
            self._stamp_s(message.header.stamp),
        )

    def _default_spin_once(self, timeout_s: float) -> None:
        rclpy.spin_once(self, timeout_sec=timeout_s)

    def _require_sim_time(self) -> float:
        if self.latest_sim_time_s is None:
            raise RuntimeError("Simulation clock has not been received.")
        return self.latest_sim_time_s

    @staticmethod
    def _stamp_s(stamp: Any) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9
