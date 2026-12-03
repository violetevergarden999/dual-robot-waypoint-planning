"""Dirty and restore the fixed Gazebo/Nav2 episode state."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Callable

from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.srv import DeleteEntity, GetEntityState
import rclpy
from rclpy.executors import SingleThreadedExecutor

from .episode_reset_manager import EpisodeResetManager
from .execution_state import ROBOT_NAMES
from .reset_state import RobotResetPose, TargetResetSpec


def _load_json(name: str) -> dict[str, object]:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    with (share / "config" / name).open(encoding="utf-8") as stream:
        return json.load(stream)


class EpisodeResetProbe(EpisodeResetManager):
    """Add destructive test setup around the production reset manager."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.delete_entity_client = self.create_client(DeleteEntity, "/delete_entity")
        self.declare_parameter("immediate_reset", False)

    def prepare_dirty_state(
        self,
        dirty_poses: dict[str, RobotResetPose],
        deleted_target_entity: str,
        *,
        spin_once: Callable[[float], None],
        verify_absent_before_reset: bool = True,
    ) -> dict[str, float]:
        spin = spin_once
        deadline = time.monotonic() + self.service_timeout_s
        while (
            rclpy.ok()
            and not self.delete_entity_client.service_is_ready()
            and time.monotonic() < deadline
        ):
            spin(0.1)
        if not self.delete_entity_client.service_is_ready():
            raise RuntimeError("DeleteEntity service is unavailable.")

        for robot in ROBOT_NAMES:
            self.set_entity_pose(dirty_poses[robot], spin_once=spin)

        dirty_distances: dict[str, float] = {}
        for robot in ROBOT_NAMES:
            request = GetEntityState.Request()
            request.name = robot
            request.reference_frame = "world"
            response = self._call_service(
                self.get_entity_client,
                request,
                f"probe_get_dirty_state:{robot}",
                spin,
            )
            if response is None or not response.success:
                raise RuntimeError(f"Could not read dirty Gazebo state for {robot}.")
            canonical = self.robot_poses[robot]
            delta_x = float(response.state.pose.position.x) - canonical.x
            delta_y = float(response.state.pose.position.y) - canonical.y
            dirty_distances[robot] = (delta_x * delta_x + delta_y * delta_y) ** 0.5
            if dirty_distances[robot] < 0.10:
                raise RuntimeError(f"Dirty pose did not move {robot} far enough.")

        if self.entity_exists(deleted_target_entity, spin_once=spin):
            request = DeleteEntity.Request()
            request.name = deleted_target_entity
            response = self._call_service(
                self.delete_entity_client,
                request,
                f"probe_delete:{deleted_target_entity}",
                spin,
            )
            if response is None or not response.success:
                message = (
                    "empty response" if response is None else response.status_message
                )
                raise RuntimeError(
                    f"Could not delete probe target {deleted_target_entity}: {message}"
                )
        else:
            self.get_logger().warning(
                f"Probe target {deleted_target_entity} is already absent; "
                "continuing with reset verification."
            )
        if (
            verify_absent_before_reset
            and self.entity_exists(deleted_target_entity, spin_once=spin)
        ):
            raise RuntimeError("Probe target still exists after successful deletion.")
        return dirty_distances


def main() -> None:
    config = _load_json("episode_reset_probe.json")["episode_reset_probe"]
    registry_config = _load_json("target_registry_probe.json")[
        "target_registry_probe"
    ]
    robot_poses = tuple(
        RobotResetPose(
            str(item["name"]),
            float(item["x"]),
            float(item["y"]),
            float(item["z"]),
            float(item["yaw"]),
        )
        for item in config["robots"]
    )
    targets = tuple(
        TargetResetSpec(
            str(item["id"]),
            str(item["entity_name"]),
            float(item["x"]),
            float(item["y"]),
        )
        for item in registry_config["targets"]
    )
    dirty_poses = {
        robot: RobotResetPose(
            robot,
            float(config["dirty_poses"][robot]["x"]),
            float(config["dirty_poses"][robot]["y"]),
            float(config["dirty_poses"][robot]["z"]),
            float(config["dirty_poses"][robot]["yaw"]),
        )
        for robot in ROBOT_NAMES
    }
    deleted_target_id = str(config["deleted_target_id"])
    deleted_target = next(
        target for target in targets if target.target_id == deleted_target_id
    )

    rclpy.init()
    node = EpisodeResetProbe(
        robot_poses,
        targets,
        service_timeout_s=float(config["service_timeout_s"]),
        settle_timeout_s=float(config["settle_timeout_s"]),
        gazebo_translation_tolerance_m=float(
            config["gazebo_translation_tolerance_m"]
        ),
        gazebo_yaw_tolerance_rad=float(config["gazebo_yaw_tolerance_rad"]),
        amcl_translation_tolerance_m=float(
            config["amcl_translation_tolerance_m"]
        ),
        amcl_yaw_tolerance_rad=float(config["amcl_yaw_tolerance_rad"]),
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = lambda timeout_s: executor.spin_once(timeout_sec=timeout_s)
    success = False
    try:
        if not node.wait_until_ready(spin_once=spin):
            raise RuntimeError(
                node.last_readiness_error
                or "Episode reset prerequisites are unavailable."
            )
        dirty_distances = node.prepare_dirty_state(
            dirty_poses,
            deleted_target.entity_name,
            spin_once=spin,
            verify_absent_before_reset=not bool(
                node.get_parameter("immediate_reset").value
            ),
        )
        result = node.reset_episode(spin_once=spin)
        target_present = node.entity_exists(
            deleted_target.entity_name,
            spin_once=spin,
        )
        for robot in ROBOT_NAMES:
            gazebo_error = result.gazebo_pose_errors[robot]
            amcl_error = result.amcl_pose_errors[robot]
            print(
                f"{robot}: dirty_translation_m={dirty_distances[robot]:.6f} "
                f"gazebo_translation_error_m={gazebo_error[0]:.6f} "
                f"gazebo_yaw_error_rad={gazebo_error[1]:.6f} "
                f"amcl_translation_error_m={amcl_error[0]:.6f} "
                f"amcl_yaw_error_rad={amcl_error[1]:.6f}"
            )
        print(f"respawned_targets={','.join(result.respawned_targets)}")
        print(f"target_{deleted_target_id}_present={target_present}")
        print(f"reset_sim_time_s={result.reset_sim_time_s:.3f}")
        success = (
            deleted_target_id in result.respawned_targets
            and target_present
            and set(result.gazebo_pose_errors) == set(ROBOT_NAMES)
            and set(result.amcl_pose_errors) == set(ROBOT_NAMES)
        )
        print("episode_reset_probe_result=" + ("SUCCEEDED" if success else "FAILED"))
    except Exception as error:  # noqa: BLE001 - probe must report runtime failures.
        node.get_logger().error(f"Episode reset probe failed: {error}")
        print("episode_reset_probe_result=FAILED")
    finally:
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
