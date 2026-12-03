"""Execution-aware proxy metrics for ranking refined surrogate-VI plans."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .domain import Pose2D
from .surrogate_vi import ROBOT_ORDER, ExpertRobotRoute, SurrogateExpertPlan


def planning_yaw_tolerance_rad(
    contract_tolerance_rad: float,
    required_margin_rad: float,
) -> float:
    """Return the tighter VI limit that reserves a deployment yaw margin."""
    if not math.isfinite(contract_tolerance_rad) or contract_tolerance_rad <= 0.0:
        raise ValueError("contract_tolerance_rad must be finite and positive.")
    if not math.isfinite(required_margin_rad) or required_margin_rad < 0.0:
        raise ValueError("required_margin_rad must be finite and non-negative.")
    if required_margin_rad >= contract_tolerance_rad:
        raise ValueError("required_margin_rad must be below the contract tolerance.")
    return contract_tolerance_rad - required_margin_rad


@dataclass(frozen=True)
class ExecutionProxyWeights:
    """Convert route geometry into a rough Nav2 execution-time proxy."""

    nominal_linear_speed_mps: float = 0.20
    turn_time_s_per_rad: float = 1.0
    waypoint_overhead_s: float = 0.8
    total_distance_weight_s_per_m: float = 0.10

    def __post_init__(self) -> None:
        values = (
            self.nominal_linear_speed_mps,
            self.turn_time_s_per_rad,
            self.waypoint_overhead_s,
            self.total_distance_weight_s_per_m,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Execution proxy weights must be finite.")
        if self.nominal_linear_speed_mps <= 0.0:
            raise ValueError("Nominal linear speed must be positive.")
        if any(value < 0.0 for value in values[1:]):
            raise ValueError("Execution proxy penalties must be nonnegative.")


@dataclass(frozen=True)
class RobotExecutionProxy:
    robot: str
    service_completion_waypoint_count: int
    prefix_distance_m: float
    absolute_turn_rad: float
    estimated_execution_time_s: float


@dataclass(frozen=True)
class JointExecutionProxy:
    score: float
    estimated_makespan_time_s: float
    total_prefix_distance_m: float
    total_absolute_turn_rad: float
    total_service_waypoint_count: int
    robots: dict[str, RobotExecutionProxy]


def score_execution_proxy(
    plan: SurrogateExpertPlan,
    starts: Mapping[str, Pose2D],
    *,
    weights: ExecutionProxyWeights = ExecutionProxyWeights(),
) -> JointExecutionProxy:
    """Score only each route prefix required to service its final target."""
    if set(starts) != set(ROBOT_ORDER):
        raise ValueError(f"starts must contain exactly {ROBOT_ORDER}.")
    robot_metrics = {
        robot: _score_robot_route(plan.routes[robot], starts[robot], weights)
        for robot in ROBOT_ORDER
    }
    makespan = max(
        metric.estimated_execution_time_s for metric in robot_metrics.values()
    )
    total_distance = sum(
        metric.prefix_distance_m for metric in robot_metrics.values()
    )
    return JointExecutionProxy(
        score=makespan + weights.total_distance_weight_s_per_m * total_distance,
        estimated_makespan_time_s=makespan,
        total_prefix_distance_m=total_distance,
        total_absolute_turn_rad=sum(
            metric.absolute_turn_rad for metric in robot_metrics.values()
        ),
        total_service_waypoint_count=sum(
            metric.service_completion_waypoint_count
            for metric in robot_metrics.values()
        ),
        robots=robot_metrics,
    )


def _score_robot_route(
    route: ExpertRobotRoute,
    start: Pose2D,
    weights: ExecutionProxyWeights,
) -> RobotExecutionProxy:
    if route.service_pairs:
        last_support_id = route.service_pairs[-1][1]
        try:
            completion_count = route.waypoint_node_ids.index(last_support_id) + 1
        except ValueError as error:
            raise ValueError(
                f"Final service support is absent from the {route.robot} route."
            ) from error
    else:
        completion_count = 0
    prefix = route.waypoints[:completion_count]
    points = ((start.x, start.y), *prefix)
    segment_headings = tuple(
        math.atan2(second[1] - first[1], second[0] - first[0])
        for first, second in zip(points, points[1:])
    )
    distance_m = sum(
        math.dist(first, second) for first, second in zip(points, points[1:])
    )
    headings = (start.yaw, *segment_headings)
    absolute_turn_rad = sum(
        abs(_wrap_angle(second - first))
        for first, second in zip(headings, headings[1:])
    )
    estimated_time_s = (
        distance_m / weights.nominal_linear_speed_mps
        + absolute_turn_rad * weights.turn_time_s_per_rad
        + completion_count * weights.waypoint_overhead_s
    )
    return RobotExecutionProxy(
        robot=route.robot,
        service_completion_waypoint_count=completion_count,
        prefix_distance_m=distance_m,
        absolute_turn_rad=absolute_turn_rad,
        estimated_execution_time_s=estimated_time_s,
    )


def proxy_to_payload(proxy: JointExecutionProxy) -> dict[str, object]:
    """Convert proxy dataclasses to stable JSON-compatible metadata."""
    return {
        "score": proxy.score,
        "estimated_makespan_time_s": proxy.estimated_makespan_time_s,
        "total_prefix_distance_m": proxy.total_prefix_distance_m,
        "total_absolute_turn_rad": proxy.total_absolute_turn_rad,
        "total_service_waypoint_count": proxy.total_service_waypoint_count,
        "robots": {
            robot: {
                "service_completion_waypoint_count": (
                    metric.service_completion_waypoint_count
                ),
                "prefix_distance_m": metric.prefix_distance_m,
                "absolute_turn_rad": metric.absolute_turn_rad,
                "estimated_execution_time_s": metric.estimated_execution_time_s,
            }
            for robot, metric in proxy.robots.items()
        },
    }


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
