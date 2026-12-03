"""Centralized two-robot Nav2 waypoint executor."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock

from .execution_state import (
    JointRouteScheduler,
    NavigationWaypoint,
    ROBOT_NAMES,
    RoutePhase,
    WaypointDispatch,
    WaypointSkip,
    WaypointShortCircuit,
    execution_loop_should_continue,
)


STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "unknown",
    GoalStatus.STATUS_ACCEPTED: "accepted",
    GoalStatus.STATUS_EXECUTING: "executing",
    GoalStatus.STATUS_CANCELING: "canceling",
    GoalStatus.STATUS_SUCCEEDED: "succeeded",
    GoalStatus.STATUS_CANCELED: "canceled",
    GoalStatus.STATUS_ABORTED: "aborted",
}


@dataclass(frozen=True)
class JointExecutionResult:
    succeeded: bool
    failure_robot: str | None
    failure_reason: str | None
    completed_counts: dict[str, int]
    phases: dict[str, RoutePhase]
    completion_sim_time_s: dict[str, float | None]
    dispatch_log: tuple[WaypointDispatch, ...]
    early_success_reason: str | None
    cancel_terminal_statuses: dict[str, str]
    cancellation_complete: bool
    truncation_reason: str | None
    waypoint_completions: tuple["WaypointCompletionTiming", ...]
    waypoint_skips: tuple[WaypointSkip, ...]
    waypoint_short_circuits: tuple[WaypointShortCircuit, ...]


@dataclass(frozen=True)
class WaypointCompletionTiming:
    """Simulation-time interval for one successfully reached Nav2 waypoint."""

    robot: str
    waypoint_index: int
    dispatched_at_s: float
    reached_at_s: float
    navigation_duration_s: float


class JointWaypointExecutor(Node):
    """Execute two routes without a per-waypoint barrier."""

    def __init__(
        self,
        *,
        default_waypoint_count: int = 10,
        default_enforce_waypoint_count: bool = True,
        default_dwell_s: float = 0.5,
        default_waypoint_timeout_s: float = 60.0,
        default_wall_timeout_s: float = 300.0,
    ) -> None:
        super().__init__("joint_waypoint_executor")
        self.waypoint_count = int(
            self.declare_parameter("waypoint_count", default_waypoint_count).value
        )
        self.enforce_waypoint_count = bool(
            self.declare_parameter(
                "enforce_waypoint_count", default_enforce_waypoint_count
            ).value
        )
        self.dwell_s = float(
            self.declare_parameter("dwell_s", default_dwell_s).value
        )
        self.waypoint_timeout_s = float(
            self.declare_parameter(
                "waypoint_timeout_s", default_waypoint_timeout_s
            ).value
        )
        self.wall_timeout_s = float(
            self.declare_parameter("wall_timeout_s", default_wall_timeout_s).value
        )
        if self.waypoint_timeout_s < 0.0:
            raise ValueError("waypoint_timeout_s must be nonnegative.")
        if self.wall_timeout_s <= 0.0:
            raise ValueError("wall_timeout_s must be positive.")

        self._action_clients = {
            robot: ActionClient(self, NavigateToPose, f"/{robot}/navigate_to_pose")
            for robot in ROBOT_NAMES
        }
        self._sim_time_s: float | None = None
        self.navigation_diagnostic = None
        self.create_subscription(
            Clock,
            "/clock",
            self._clock_callback,
            qos_profile_sensor_data,
        )

    def execute(
        self,
        routes: Mapping[str, Sequence[NavigationWaypoint]],
        *,
        spin_once: Callable[[float], None] | None = None,
        success_condition: Callable[[], str | None] | None = None,
        failure_condition: Callable[[], str | None] | None = None,
        truncation_condition: Callable[[], str | None] | None = None,
        on_started: Callable[[float], None] | None = None,
        on_robot_completed: Callable[[str, float], None] | None = None,
        on_terminal_decided: Callable[[str, str, float], None] | None = None,
        wait_for_external_terminal: bool = False,
        before_start: Callable[[], None] | None = None,
        skip_condition: Callable[[str, int], str | None] | None = None,
        active_completion_condition: (
            Callable[[str, int], str | None] | None
        ) = None,
        confirm_robot_stopped: Callable[[str], None] | None = None,
    ) -> JointExecutionResult:
        if (
            active_completion_condition is not None
            and confirm_robot_stopped is None
        ):
            raise ValueError(
                "Active waypoint completion requires a robot stop callback."
            )
        spin = self._default_spin_once if spin_once is None else spin_once
        scheduler = JointRouteScheduler(
            routes,
            waypoint_count=(
                self.waypoint_count if self.enforce_waypoint_count else None
            ),
            dwell_s=self.dwell_s,
        )
        if not self._wait_for_clock(10.0, spin):
            scheduler.fail(None, "simulation_clock_unavailable")
            return self._result(scheduler)
        for robot, client in self._action_clients.items():
            if not client.wait_for_server(timeout_sec=30.0):
                scheduler.fail(robot, "action_server_unavailable")
                return self._result(scheduler)

        pending_sends: dict[str, Any] = {}
        active_handles: dict[str, Any] = {}
        pending_results: dict[str, Any] = {}
        dispatch_started_s: dict[str, float] = {}
        waypoint_completions: list[WaypointCompletionTiming] = []
        completion_notified: set[str] = set()
        terminal_notified = False

        def notify_terminal(kind: str, reason: str, now_s: float) -> None:
            nonlocal terminal_notified
            if terminal_notified or on_terminal_decided is None:
                return
            terminal_notified = True
            on_terminal_decided(kind, reason, now_s)

        if before_start is not None:
            before_start()
        start_time_s = self._require_sim_time()
        initial_dispatches = scheduler.start(start_time_s)
        if on_started is not None:
            on_started(start_time_s)
        for dispatch in initial_dispatches:
            self._send_dispatch(dispatch, pending_sends, dispatch_started_s)

        wall_deadline = time.monotonic() + self.wall_timeout_s
        cancel_terminal_statuses: dict[str, str] = {}
        while rclpy.ok() and execution_loop_should_continue(
            scheduler,
            wait_for_external_terminal=wait_for_external_terminal,
        ):
            if time.monotonic() >= wall_deadline:
                scheduler.fail(None, "executor_wall_timeout")
                notify_terminal(
                    "failure",
                    "executor_wall_timeout",
                    self._require_sim_time(),
                )
                break
            spin(0.05)
            now_s = self._require_sim_time()

            external_failure = (
                None if failure_condition is None else failure_condition()
            )
            if external_failure is not None:
                scheduler.fail(None, external_failure)
                notify_terminal("failure", external_failure, now_s)
                break
            external_success = (
                None if success_condition is None else success_condition()
            )
            if external_success is not None:
                scheduler.succeed_early(external_success, now_s)
                notify_terminal("success", external_success, now_s)
                break
            external_truncation = (
                None if truncation_condition is None else truncation_condition()
            )
            if external_truncation is not None:
                scheduler.truncate_early(external_truncation, now_s)
                notify_terminal("truncation", external_truncation, now_s)
                break

            for robot, future in tuple(pending_sends.items()):
                if not future.done():
                    continue
                del pending_sends[robot]
                try:
                    handle = future.result()
                except Exception as error:  # rclpy futures surface transport errors here.
                    self.get_logger().error(
                        f"Goal request failed for {robot}: {error!r}"
                    )
                    scheduler.fail(robot, "goal_send_error")
                    notify_terminal("failure", "goal_send_error", now_s)
                    break
                if handle is None or not handle.accepted:
                    scheduler.fail(robot, "goal_rejected")
                    notify_terminal("failure", "goal_rejected", now_s)
                    break
                active_handles[robot] = handle
                if self.navigation_diagnostic is not None:
                    self.navigation_diagnostic.status(robot, "accepted")
                pending_results[robot] = handle.get_result_async()
                state = scheduler.states[robot]
                self.get_logger().info(
                    f"{robot} accepted waypoint {state.active_index + 1}/"
                    f"{len(state.route)}"
                )
            if scheduler.failure_reason is not None:
                break

            for robot, future in tuple(pending_results.items()):
                if not future.done():
                    continue
                del pending_results[robot]
                active_handles.pop(robot, None)
                try:
                    response = future.result()
                except Exception as error:  # rclpy futures surface transport errors here.
                    self.get_logger().error(
                        f"Goal result failed for {robot}: {error!r}"
                    )
                    scheduler.fail(robot, "goal_result_error")
                    notify_terminal("failure", "goal_result_error", now_s)
                    break
                status = (
                    GoalStatus.STATUS_UNKNOWN if response is None else response.status
                )
                if self.navigation_diagnostic is not None:
                    self.navigation_diagnostic.status(robot, STATUS_NAMES.get(status, "unknown"))
                if status != GoalStatus.STATUS_SUCCEEDED:
                    failure_reason = (
                        f"nav2_{STATUS_NAMES.get(status, f'unrecognized_{status}')}"
                    )
                    scheduler.fail(
                        robot,
                        failure_reason,
                    )
                    notify_terminal("failure", failure_reason, now_s)
                    break
                state = scheduler.states[robot]
                if state.active_index is None:
                    raise RuntimeError(f"{robot} completed without an active waypoint.")
                waypoint_index = state.active_index
                dispatched_at_s = dispatch_started_s.pop(robot)
                scheduler.goal_succeeded(robot, now_s)
                waypoint_completions.append(
                    WaypointCompletionTiming(
                        robot=robot,
                        waypoint_index=waypoint_index,
                        dispatched_at_s=dispatched_at_s,
                        reached_at_s=now_s,
                        navigation_duration_s=max(0.0, now_s - dispatched_at_s),
                    )
                )
                self.get_logger().info(
                    f"{robot} reached waypoint "
                    f"{waypoint_index + 1}/"
                    f"{len(scheduler.states[robot].route)}; "
                    f"dwelling {self.dwell_s:.3f}s"
                )
            if scheduler.failure_reason is not None:
                break

            if active_completion_condition is not None:
                for robot, handle in tuple(active_handles.items()):
                    state = scheduler.states[robot]
                    if (
                        state.phase is not RoutePhase.ACTIVE
                        or state.active_index is None
                    ):
                        continue
                    reason = active_completion_condition(robot, state.active_index)
                    if reason is None:
                        continue
                    if not reason:
                        raise ValueError(
                            "Active waypoint completion reason must not be empty."
                        )
                    result_future = pending_results[robot]
                    terminal_status = self._cancel_goal_for_continuation(
                        robot,
                        handle,
                        result_future,
                        spin,
                    )
                    active_handles.pop(robot, None)
                    pending_results.pop(robot, None)
                    if self.navigation_diagnostic is not None:
                        self.navigation_diagnostic.status(robot, terminal_status)
                    completed_at_s = self._require_sim_time()
                    dispatched_at_s = dispatch_started_s.pop(robot)
                    if terminal_status == "succeeded":
                        waypoint_index = state.active_index
                        scheduler.goal_succeeded(robot, completed_at_s)
                        waypoint_completions.append(
                            WaypointCompletionTiming(
                                robot=robot,
                                waypoint_index=waypoint_index,
                                dispatched_at_s=dispatched_at_s,
                                reached_at_s=completed_at_s,
                                navigation_duration_s=max(
                                    0.0,
                                    completed_at_s - dispatched_at_s,
                                ),
                            )
                        )
                        self.get_logger().info(
                            f"{robot} reached waypoint {waypoint_index + 1}/"
                            f"{len(state.route)} while target-satisfied "
                            "cancellation was requested"
                        )
                        continue
                    if terminal_status != "canceled":
                        failure_reason = (
                            "target_satisfied_cancel_" + terminal_status
                        )
                        scheduler.fail(robot, failure_reason)
                        notify_terminal("failure", failure_reason, completed_at_s)
                        break
                    try:
                        assert confirm_robot_stopped is not None
                        confirm_robot_stopped(robot)
                    except Exception as error:
                        self.get_logger().error(
                            f"Physical stop confirmation failed for {robot} "
                            f"after target-satisfied cancellation: {error!r}"
                        )
                        failure_reason = "target_satisfied_stop_unconfirmed"
                        scheduler.fail(robot, failure_reason)
                        notify_terminal("failure", failure_reason, completed_at_s)
                        break
                    short_circuit_time_s = self._require_sim_time()
                    waypoint_index = state.active_index
                    scheduler.short_circuit_active_waypoint(
                        robot,
                        short_circuit_time_s,
                        dispatched_at_s=dispatched_at_s,
                        reason=reason,
                        terminal_status=terminal_status,
                        physical_stop_confirmed=True,
                    )
                    self.get_logger().info(
                        f"{robot} short-circuited waypoint "
                        f"{waypoint_index + 1}/{len(state.route)} after "
                        f"target completion: {reason}"
                    )
                now_s = self._require_sim_time()
            if scheduler.failure_reason is not None:
                break

            if self.waypoint_timeout_s > 0.0:
                for robot, started_s in tuple(dispatch_started_s.items()):
                    if now_s - started_s + 1e-9 < self.waypoint_timeout_s:
                        continue
                    scheduler.fail(robot, "waypoint_timeout")
                    notify_terminal("failure", "waypoint_timeout", now_s)
                    break
            if scheduler.failure_reason is not None:
                break

            skip_count = len(scheduler.skip_log)
            dispatches = scheduler.poll(
                now_s,
                skip_condition=skip_condition,
            )
            for skipped in scheduler.skip_log[skip_count:]:
                self.get_logger().info(
                    f"{skipped.robot} skipped waypoint "
                    f"{skipped.waypoint_index + 1}/"
                    f"{len(scheduler.states[skipped.robot].route)}: "
                    f"{skipped.reason}"
                )
            for dispatch in dispatches:
                self._send_dispatch(dispatch, pending_sends, dispatch_started_s)
            if on_robot_completed is not None:
                for robot in ROBOT_NAMES:
                    state = scheduler.states[robot]
                    if (
                        state.phase is RoutePhase.COMPLETED
                        and robot not in completion_notified
                    ):
                        completion_notified.add(robot)
                        on_robot_completed(robot, now_s)

        if scheduler.failure_reason is not None:
            self.get_logger().error(
                "Joint route failed: "
                f"robot={scheduler.failure_robot} reason={scheduler.failure_reason}"
            )
            cancel_terminal_statuses = self._cancel_active_goals(
                active_handles,
                pending_sends,
                pending_results,
                spin,
            )
        elif scheduler.success_reason is not None:
            self.get_logger().info(
                f"Joint route stopped early: reason={scheduler.success_reason}"
            )
            cancel_terminal_statuses = self._cancel_active_goals(
                active_handles,
                pending_sends,
                pending_results,
                spin,
            )
        elif scheduler.truncation_reason is not None:
            self.get_logger().info(
                f"Joint route truncated: reason={scheduler.truncation_reason}"
            )
            cancel_terminal_statuses = self._cancel_active_goals(
                active_handles,
                pending_sends,
                pending_results,
                spin,
            )
        return self._result(
            scheduler,
            cancel_terminal_statuses,
            waypoint_completions,
        )

    def _send_dispatch(
        self,
        dispatch: WaypointDispatch,
        pending_sends: dict[str, Any],
        dispatch_started_s: dict[str, float],
    ) -> None:
        if dispatch.robot in pending_sends:
            raise RuntimeError(f"{dispatch.robot} already has a pending goal request.")
        kwargs = {}
        if self.navigation_diagnostic is not None:
            diagnostic = self.navigation_diagnostic
            row = diagnostic.dispatch(dispatch)
            kwargs["feedback_callback"] = lambda message: diagnostic.feedback(
                dispatch.robot, row, message, self._sim_time_s
            )
        pending_sends[dispatch.robot] = self._action_clients[
            dispatch.robot
        ].send_goal_async(self._make_goal(dispatch.waypoint), **kwargs)
        dispatch_started_s[dispatch.robot] = dispatch.issued_at_s

    def _make_goal(self, waypoint: NavigationWaypoint) -> NavigateToPose.Goal:
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        now_s = self._require_sim_time()
        goal.pose.header.stamp.sec = int(now_s)
        goal.pose.header.stamp.nanosec = int((now_s - int(now_s)) * 1e9)
        goal.pose.pose.position.x = waypoint.x
        goal.pose.pose.position.y = waypoint.y
        goal.pose.pose.orientation.z = math.sin(waypoint.yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(waypoint.yaw / 2.0)
        return goal

    def _clock_callback(self, message: Clock) -> None:
        self._sim_time_s = (
            float(message.clock.sec) + float(message.clock.nanosec) * 1e-9
        )

    def _wait_for_clock(
        self,
        timeout_s: float,
        spin_once: Callable[[float], None],
    ) -> bool:
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and self._sim_time_s is None and time.monotonic() < deadline:
            spin_once(0.1)
        return self._sim_time_s is not None

    def _default_spin_once(self, timeout_s: float) -> None:
        rclpy.spin_once(self, timeout_sec=timeout_s)

    def _require_sim_time(self) -> float:
        if self._sim_time_s is None:
            raise RuntimeError("Simulation clock has not been received.")
        return self._sim_time_s

    @property
    def sim_time_s(self) -> float | None:
        return self._sim_time_s

    def _cancel_active_goals(
        self,
        active_handles: dict[str, Any],
        pending_sends: dict[str, Any],
        pending_results: dict[str, Any],
        spin_once: Callable[[float], None],
    ) -> dict[str, str]:
        terminal_statuses: dict[str, str] = {}
        send_deadline = time.monotonic() + 2.0
        while pending_sends and rclpy.ok() and time.monotonic() < send_deadline:
            spin_once(0.05)
            for robot, future in tuple(pending_sends.items()):
                if not future.done():
                    continue
                del pending_sends[robot]
                try:
                    handle = future.result()
                except Exception as error:
                    self.get_logger().warning(
                        f"Pending goal request failed during cancellation for "
                        f"{robot}: {error!r}"
                    )
                    continue
                if handle is not None and handle.accepted:
                    active_handles[robot] = handle
                    pending_results[robot] = handle.get_result_async()
        if pending_sends:
            self.get_logger().warning(
                "A goal request remained unresolved while joint cancellation ran."
            )
            for robot in pending_sends:
                terminal_statuses[robot] = "send_unresolved"

        cancel_futures = {
            robot: handle.cancel_goal_async()
            for robot, handle in active_handles.items()
        }
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            if all(future.done() for future in cancel_futures.values()):
                break
            spin_once(0.05)

        result_deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < result_deadline:
            if all(future.done() for future in pending_results.values()):
                break
            spin_once(0.05)

        for robot, future in pending_results.items():
            if not future.done():
                terminal_statuses[robot] = "unresolved"
                continue
            try:
                response = future.result()
            except Exception as error:
                terminal_statuses[robot] = f"result_error:{error!r}"
                continue
            status = GoalStatus.STATUS_UNKNOWN if response is None else response.status
            terminal_statuses[robot] = STATUS_NAMES.get(
                status, f"unrecognized_{status}"
            )
        return terminal_statuses

    def _cancel_goal_for_continuation(
        self,
        robot: str,
        handle: Any,
        result_future: Any,
        spin_once: Callable[[float], None],
    ) -> str:
        """Cancel one goal and return its terminal status before route continuation."""
        cancel_future = handle.cancel_goal_async()
        cancel_deadline = time.monotonic() + 5.0
        while (
            rclpy.ok()
            and not cancel_future.done()
            and not result_future.done()
            and time.monotonic() < cancel_deadline
        ):
            spin_once(0.05)
        if result_future.done():
            return self._result_status_name(result_future)
        if not cancel_future.done():
            return "cancel_unresolved"
        try:
            cancel_response = cancel_future.result()
        except Exception as error:
            self.get_logger().error(
                f"Goal cancellation failed for {robot}: {error!r}"
            )
            return "cancel_error"
        if (
            cancel_response is None
            or not getattr(cancel_response, "goals_canceling", ())
        ):
            return "cancel_rejected"

        result_deadline = time.monotonic() + 5.0
        while (
            rclpy.ok()
            and not result_future.done()
            and time.monotonic() < result_deadline
        ):
            spin_once(0.05)
        if not result_future.done():
            return "result_unresolved"
        return self._result_status_name(result_future)

    @staticmethod
    def _result_status_name(result_future: Any) -> str:
        try:
            response = result_future.result()
        except Exception as error:
            return f"result_error:{error!r}"
        status = GoalStatus.STATUS_UNKNOWN if response is None else response.status
        return STATUS_NAMES.get(status, f"unrecognized_{status}")

    @staticmethod
    def _result(
        scheduler: JointRouteScheduler,
        cancel_terminal_statuses: Mapping[str, str] | None = None,
        waypoint_completions: Sequence[WaypointCompletionTiming] = (),
    ) -> JointExecutionResult:
        statuses = dict(cancel_terminal_statuses or {})
        cancellation_complete = all(
            status in {"canceled", "succeeded", "aborted"}
            for status in statuses.values()
        )
        return JointExecutionResult(
            succeeded=scheduler.succeeded and cancellation_complete,
            failure_robot=scheduler.failure_robot,
            failure_reason=scheduler.failure_reason,
            completed_counts=scheduler.completed_counts(),
            phases=scheduler.phases(),
            completion_sim_time_s=scheduler.completion_times(),
            dispatch_log=tuple(scheduler.dispatch_log),
            early_success_reason=scheduler.success_reason,
            cancel_terminal_statuses=statuses,
            cancellation_complete=cancellation_complete,
            truncation_reason=scheduler.truncation_reason,
            waypoint_completions=tuple(waypoint_completions),
            waypoint_skips=tuple(scheduler.skip_log),
            waypoint_short_circuits=tuple(scheduler.short_circuit_log),
        )
