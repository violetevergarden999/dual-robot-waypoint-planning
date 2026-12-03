"""Navigate one robot to a directly reachable viewpoint and verify deletion."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Callable

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient

from .target_registry_monitor import TargetRegistryMonitor
from .target_registry_state import TargetSpec


STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
    GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
    GoalStatus.STATUS_EXECUTING: "EXECUTING",
    GoalStatus.STATUS_CANCELING: "CANCELING",
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}


def _load_config() -> dict[str, object]:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    with (share / "config" / "target_registry_probe.json").open(
        encoding="utf-8"
    ) as stream:
        return json.load(stream)["target_registry_probe"]


class TargetRegistryProbe(TargetRegistryMonitor):
    def __init__(self, config: dict[str, object]) -> None:
        targets = tuple(
            TargetSpec(
                str(item["id"]),
                float(item["x"]),
                float(item["y"]),
                str(item["entity_name"]),
            )
            for item in config["targets"]
        )
        super().__init__(
            targets,
            node_name="target_registry_probe",
            detection_range_m=float(config["detection_range_m"]),
            yaw_tolerance_rad=math.radians(float(config["yaw_tolerance_deg"])),
            hold_s=float(config["hold_s"]),
            pose_max_age_s=float(config["pose_max_age_s"]),
        )
        self.config = config
        self.probe_robot = str(config["probe"]["robot"])
        self.action_client = ActionClient(
            self, NavigateToPose, f"/{self.probe_robot}/navigate_to_pose"
        )

    def run(self) -> bool:
        readiness_timeout_s = float(self.config["readiness_timeout_s"])
        if not self.wait_until_ready(readiness_timeout_s):
            self.get_logger().error("Map, clock, odometry, or delete service unavailable.")
            return False
        if not self.action_client.wait_for_server(timeout_sec=readiness_timeout_s):
            self.get_logger().error(
                f"{self.probe_robot} NavigateToPose action server unavailable."
            )
            return False

        probe = self.config["probe"]
        target_id = str(probe["target_id"])
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        assert self.latest_sim_time_s is not None
        total_nanoseconds = round(self.latest_sim_time_s * 1e9)
        seconds, nanoseconds = divmod(total_nanoseconds, 1_000_000_000)
        goal.pose.header.stamp.sec = seconds
        goal.pose.header.stamp.nanosec = nanoseconds
        goal.pose.pose.position.x = float(probe["x"])
        goal.pose.pose.position.y = float(probe["y"])
        yaw = float(probe["yaw"])
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        send_future = self.action_client.send_goal_async(goal)
        if not self._spin_until(lambda: send_future.done(), readiness_timeout_s):
            self.get_logger().error("Timed out waiting for goal acceptance.")
            return False
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{self.probe_robot} probe goal was rejected.")
            return False
        self.get_logger().info(f"Probe goal accepted for {target_id}")
        result_future = handle.get_result_async()

        deadline_s = float(self.config["probe_timeout_s"])
        succeeded = self._spin_until(
            lambda: (
                any(item.target_id == target_id for item in self.registry.deletions)
                or self.registry.failure_reason is not None
                or (
                    result_future.done()
                    and result_future.result() is not None
                    and result_future.result().status != GoalStatus.STATUS_SUCCEEDED
                )
            ),
            deadline_s,
        )
        deleted = any(item.target_id == target_id for item in self.registry.deletions)
        if deleted:
            self._cancel_if_active(handle, result_future)
            deletion = next(
                item for item in self.registry.deletions if item.target_id == target_id
            )
            print(
                f"target={target_id} deleted_by={deletion.robot} "
                f"claimed_at_sim_s={deletion.claimed_at_s:.3f} "
                f"deleted_at_sim_s={deletion.deleted_at_s:.3f}"
            )
            print(f"deleted_count={self.registry.deleted_count}")
            print("target_registry_result=SUCCEEDED")
            return True
        self._print_diagnostics(target_id, result_future)
        self._cancel_if_active(handle, result_future)
        if self.registry.failure_reason is not None:
            self.get_logger().error(self.registry.failure_reason)
        elif not succeeded:
            self.get_logger().error(f"Timed out before {target_id} was deleted.")
        else:
            self.get_logger().error(
                f"Navigation ended without deleting {target_id}."
            )
        print("target_registry_result=FAILED")
        return False

    def _print_diagnostics(self, target_id: str, result_future: object) -> None:
        status_name = "ACTIVE_OR_UNRESOLVED"
        if result_future.done():
            response = result_future.result()
            status = GoalStatus.STATUS_UNKNOWN if response is None else response.status
            status_name = STATUS_NAMES.get(status, f"UNRECOGNIZED({status})")
        print(f"navigation_status={status_name}")
        now_s = self.latest_sim_time_s
        if now_s is not None:
            print(f"diagnostic_sim_time_s={now_s:.3f}")
        print(f"target_phase={self.registry.phases[target_id].value}")
        for robot in self.registry.robots:
            pose = self.robot_poses[robot]
            if pose is None:
                print(f"{robot}: pose=UNAVAILABLE")
                continue
            evaluation = self.latest_visibility.get((robot, target_id))
            print(
                f"{robot}: pose=({pose.x:.3f},{pose.y:.3f},{pose.yaw:.3f}) "
                f"pose_stamp_s={pose.stamp_s:.3f}"
            )
            if evaluation is None:
                print(f"{robot}: visibility=UNEVALUATED")
                continue
            yaw_error_deg = (
                None
                if evaluation.yaw_error_rad is None
                else math.degrees(evaluation.yaw_error_rad)
            )
            hold_elapsed_s = (
                0.0
                if now_s is None
                else self.registry.hold_elapsed_s(robot, target_id, now_s)
            )
            print(
                f"{robot}: pose_age_s={evaluation.pose_age_s} "
                f"pose_fresh={evaluation.pose_fresh} "
                f"distance_m={evaluation.distance_m} "
                f"yaw_error_deg={yaw_error_deg} "
                f"los_blocked={evaluation.los_blocked} "
                f"visible={evaluation.visible} "
                f"hold_elapsed_s={hold_elapsed_s:.3f}"
            )

    def _cancel_if_active(self, handle: object, result_future: object) -> None:
        if result_future.done():
            return
        cancel_future = handle.cancel_goal_async()
        if not self._spin_until(lambda: cancel_future.done(), 5.0):
            self.get_logger().error("Timed out waiting for probe goal cancel response.")
            return
        response = cancel_future.result()
        accepted = response is not None and bool(response.goals_canceling)
        print(f"probe_goal_cancel_accepted={accepted}")
        if accepted and not self._spin_until(lambda: result_future.done(), 5.0):
            self.get_logger().error("Probe goal did not reach terminal state after cancel.")
        if result_future.done():
            result = result_future.result()
            status = GoalStatus.STATUS_UNKNOWN if result is None else result.status
            print(
                "probe_goal_terminal_status="
                + STATUS_NAMES.get(status, f"UNRECOGNIZED({status})")
            )

    def _spin_until(self, predicate: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < deadline:
            if predicate():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return bool(predicate())


def main() -> None:
    rclpy.init()
    node = TargetRegistryProbe(_load_config())
    success = False
    try:
        success = node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
