"""ROS-independent state machine for centralized joint waypoint execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Mapping, Sequence


ROBOT_NAMES = ("robot1", "robot2")
Point2D = tuple[float, float]


@dataclass(frozen=True)
class NavigationWaypoint:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class WaypointDispatch:
    robot: str
    waypoint_index: int
    waypoint: NavigationWaypoint
    issued_at_s: float


@dataclass(frozen=True)
class WaypointSkip:
    """A route waypoint omitted before dispatch by an execution-time rule."""

    robot: str
    waypoint_index: int
    skipped_at_s: float
    reason: str


@dataclass(frozen=True)
class WaypointShortCircuit:
    """An active service waypoint released after its target was committed."""

    robot: str
    waypoint_index: int
    dispatched_at_s: float
    short_circuited_at_s: float
    navigation_duration_s: float
    reason: str
    terminal_status: str
    physical_stop_confirmed: bool


class RoutePhase(str, Enum):
    READY = "ready"
    ACTIVE = "active"
    DWELLING = "dwelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


@dataclass
class RobotRouteState:
    route: tuple[NavigationWaypoint, ...]
    phase: RoutePhase = RoutePhase.READY
    active_index: int | None = None
    next_index: int = 0
    completed_count: int = 0
    dwell_until_s: float | None = None
    completion_time_s: float | None = None


class JointRouteScheduler:
    """Advance two routes independently after one synchronized start."""

    def __init__(
        self,
        routes: Mapping[str, Sequence[NavigationWaypoint]],
        *,
        waypoint_count: int | None,
        dwell_s: float,
    ) -> None:
        if set(routes) != set(ROBOT_NAMES) or len(routes) != len(ROBOT_NAMES):
            raise ValueError(f"Routes must contain exactly {ROBOT_NAMES}.")
        if waypoint_count is not None and waypoint_count < 2:
            raise ValueError("waypoint_count must be at least two.")
        if dwell_s < 0.0:
            raise ValueError("dwell_s must be nonnegative.")

        self.waypoint_count = waypoint_count
        self.dwell_s = dwell_s
        self.states: dict[str, RobotRouteState] = {}
        for robot in ROBOT_NAMES:
            route = routes[robot]
            route_tuple = tuple(route)
            if len(route_tuple) < 2:
                raise ValueError(f"{robot} must contain at least two waypoints.")
            if waypoint_count is not None and len(route_tuple) != waypoint_count:
                raise ValueError(
                    f"{robot} must contain exactly {waypoint_count} waypoints."
                )
            self._validate_route(robot, route_tuple)
            self.states[robot] = RobotRouteState(route_tuple)

        self.started = False
        self.failure_robot: str | None = None
        self.failure_reason: str | None = None
        self.success_reason: str | None = None
        self.truncation_reason: str | None = None
        self.dispatch_log: list[WaypointDispatch] = []
        self.skip_log: list[WaypointSkip] = []
        self.short_circuit_log: list[WaypointShortCircuit] = []

    def start(self, now_s: float) -> tuple[WaypointDispatch, ...]:
        if self.started:
            raise RuntimeError("Joint execution has already started.")
        self._validate_time(now_s)
        self.started = True
        return tuple(self._dispatch_next(robot, now_s) for robot in ROBOT_NAMES)

    def goal_succeeded(self, robot: str, now_s: float) -> None:
        self._validate_time(now_s)
        state = self._state(robot)
        if self.failure_reason is not None:
            raise RuntimeError("Cannot accept success after joint execution failed.")
        if state.phase is not RoutePhase.ACTIVE or state.active_index is None:
            raise RuntimeError(f"{robot} has no active waypoint.")
        state.completed_count += 1
        state.next_index = state.active_index + 1
        state.active_index = None
        state.phase = RoutePhase.DWELLING
        state.dwell_until_s = now_s + self.dwell_s

    def short_circuit_active_waypoint(
        self,
        robot: str,
        now_s: float,
        *,
        dispatched_at_s: float,
        reason: str,
        terminal_status: str,
        physical_stop_confirmed: bool,
    ) -> None:
        """Release an active waypoint after task completion and safe cancellation."""
        self._validate_time(now_s)
        state = self._state(robot)
        if self.failure_reason is not None:
            raise RuntimeError("Cannot short-circuit after joint execution failed.")
        if state.phase is not RoutePhase.ACTIVE or state.active_index is None:
            raise RuntimeError(f"{robot} has no active waypoint to short-circuit.")
        if not reason:
            raise ValueError("Waypoint short-circuit reason must not be empty.")
        self._validate_time(dispatched_at_s)
        if dispatched_at_s > now_s + 1e-9:
            raise ValueError("Waypoint dispatch time must not follow short-circuit time.")
        if terminal_status != "canceled":
            raise ValueError(
                "Waypoint short-circuit requires a canceled Nav2 terminal status."
            )
        if not physical_stop_confirmed:
            raise ValueError(
                "Waypoint short-circuit requires physical stop confirmation."
            )

        waypoint_index = state.active_index
        self.short_circuit_log.append(
            WaypointShortCircuit(
                robot=robot,
                waypoint_index=waypoint_index,
                dispatched_at_s=dispatched_at_s,
                short_circuited_at_s=now_s,
                navigation_duration_s=max(0.0, now_s - dispatched_at_s),
                reason=reason,
                terminal_status=terminal_status,
                physical_stop_confirmed=True,
            )
        )
        state.next_index = waypoint_index + 1
        state.active_index = None
        state.phase = RoutePhase.DWELLING
        # The target deletion commit already proves the service hold completed.
        # No additional waypoint dwell is required after cancellation and stop.
        state.dwell_until_s = now_s

    def poll(
        self,
        now_s: float,
        *,
        skip_condition: Callable[[str, int], str | None] | None = None,
    ) -> tuple[WaypointDispatch, ...]:
        self._validate_time(now_s)
        if self.failure_reason is not None:
            return ()
        dispatches: list[WaypointDispatch] = []
        for robot in ROBOT_NAMES:
            state = self.states[robot]
            if state.phase is not RoutePhase.DWELLING:
                continue
            if state.dwell_until_s is None or now_s + 1e-9 < state.dwell_until_s:
                continue
            state.dwell_until_s = None
            while state.next_index < len(state.route) and skip_condition is not None:
                reason = skip_condition(robot, state.next_index)
                if reason is None:
                    break
                if not reason:
                    raise ValueError("Waypoint skip reason must not be empty.")
                self.skip_log.append(
                    WaypointSkip(robot, state.next_index, now_s, reason)
                )
                state.next_index += 1
            if state.next_index == len(state.route):
                state.phase = RoutePhase.COMPLETED
                state.completion_time_s = now_s
            else:
                dispatches.append(self._dispatch_next(robot, now_s))
        return tuple(dispatches)

    def fail(self, robot: str | None, reason: str) -> tuple[str, ...]:
        if (
            self.failure_reason is not None
            or self.success_reason is not None
            or self.truncation_reason is not None
        ):
            return ()
        if robot is not None:
            self._state(robot)
        if not reason:
            raise ValueError("Failure reason must not be empty.")

        active = tuple(
            name
            for name, state in self.states.items()
            if state.phase is RoutePhase.ACTIVE
        )
        self.failure_robot = robot
        self.failure_reason = reason
        for name, state in self.states.items():
            if state.phase is RoutePhase.COMPLETED:
                continue
            state.active_index = None
            state.dwell_until_s = None
            state.phase = RoutePhase.FAILED if name == robot else RoutePhase.CANCELED
        return active

    def succeed_early(self, reason: str, now_s: float) -> tuple[str, ...]:
        """Finish successfully before both fixed routes are exhausted."""
        self._validate_time(now_s)
        if (
            self.failure_reason is not None
            or self.success_reason is not None
            or self.truncation_reason is not None
        ):
            return ()
        if not reason:
            raise ValueError("Early-success reason must not be empty.")
        active = tuple(
            name
            for name, state in self.states.items()
            if state.phase is RoutePhase.ACTIVE
        )
        self.success_reason = reason
        for state in self.states.values():
            if state.phase is RoutePhase.COMPLETED:
                continue
            state.active_index = None
            state.dwell_until_s = None
            state.phase = RoutePhase.CANCELED
        return active

    def truncate_early(self, reason: str, now_s: float) -> tuple[str, ...]:
        """Stop unfinished routes for an episode truncation such as timeout."""
        self._validate_time(now_s)
        if (
            self.failure_reason is not None
            or self.success_reason is not None
            or self.truncation_reason is not None
        ):
            return ()
        if not reason:
            raise ValueError("Truncation reason must not be empty.")
        active = tuple(
            name
            for name, state in self.states.items()
            if state.phase is RoutePhase.ACTIVE
        )
        self.truncation_reason = reason
        for state in self.states.values():
            if state.phase is RoutePhase.COMPLETED:
                continue
            state.active_index = None
            state.dwell_until_s = None
            state.phase = RoutePhase.CANCELED
        return active

    @property
    def finished(self) -> bool:
        if self.failure_reason is not None:
            return True
        if self.success_reason is not None:
            return True
        if self.truncation_reason is not None:
            return True
        return all(
            state.phase is RoutePhase.COMPLETED for state in self.states.values()
        )

    @property
    def succeeded(self) -> bool:
        return (
            self.finished
            and self.failure_reason is None
            and self.truncation_reason is None
        )

    def completed_counts(self) -> dict[str, int]:
        return {
            robot: state.completed_count for robot, state in self.states.items()
        }

    def route_lengths(self) -> dict[str, int]:
        return {robot: len(state.route) for robot, state in self.states.items()}

    def phases(self) -> dict[str, RoutePhase]:
        return {robot: state.phase for robot, state in self.states.items()}

    def completion_times(self) -> dict[str, float | None]:
        return {
            robot: state.completion_time_s for robot, state in self.states.items()
        }

    def _dispatch_next(self, robot: str, now_s: float) -> WaypointDispatch:
        state = self.states[robot]
        index = state.next_index
        if index >= len(state.route):
            raise RuntimeError(f"{robot} route is already complete.")
        state.phase = RoutePhase.ACTIVE
        state.active_index = index
        command = WaypointDispatch(robot, index, state.route[index], now_s)
        self.dispatch_log.append(command)
        return command

    def _state(self, robot: str) -> RobotRouteState:
        try:
            return self.states[robot]
        except KeyError as error:
            raise ValueError(f"Unknown robot: {robot}") from error

    @staticmethod
    def _validate_route(
        robot: str,
        route: tuple[NavigationWaypoint, ...],
    ) -> None:
        for index, waypoint in enumerate(route):
            if not all(math.isfinite(value) for value in (waypoint.x, waypoint.y, waypoint.yaw)):
                raise ValueError(f"{robot} waypoint {index} contains a non-finite value.")
        for index, (first, second) in enumerate(zip(route, route[1:])):
            if math.hypot(second.x - first.x, second.y - first.y) < 1e-6:
                raise ValueError(
                    f"{robot} waypoints {index} and {index + 1} overlap."
                )

    @staticmethod
    def _validate_time(now_s: float) -> None:
        if not math.isfinite(now_s) or now_s < 0.0:
            raise ValueError("Simulation time must be finite and nonnegative.")


def route_with_derived_yaws(
    points: Sequence[Point2D],
) -> tuple[NavigationWaypoint, ...]:
    """Apply the policy action contract, including the final incoming yaw."""
    if len(points) < 2:
        raise ValueError("A route needs at least two points.")
    headings: list[float] = []
    for first, second in zip(points, points[1:]):
        delta_x = second[0] - first[0]
        delta_y = second[1] - first[1]
        if math.hypot(delta_x, delta_y) < 1e-6:
            raise ValueError("Adjacent route points must not overlap.")
        headings.append(math.atan2(delta_y, delta_x))
    return tuple(
        NavigationWaypoint(point[0], point[1], headings[index])
        for index, point in enumerate(points[:-1])
    ) + (NavigationWaypoint(points[-1][0], points[-1][1], headings[-1]),)


def execution_loop_should_continue(
    scheduler: JointRouteScheduler,
    *,
    wait_for_external_terminal: bool,
) -> bool:
    """Keep parked robots observable until a global success or timeout arrives."""
    if not scheduler.finished:
        return True
    return (
        wait_for_external_terminal
        and scheduler.failure_reason is None
        and scheduler.success_reason is None
        and scheduler.truncation_reason is None
    )
