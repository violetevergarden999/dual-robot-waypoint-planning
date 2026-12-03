"""Distance-based balanced assignment and open-TSP waypoint baseline."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Mapping, Sequence

import numpy as np

from .candidates import CandidateEdge, CandidateGraph, visible_targets_at_pose
from .domain import Target
from .occupancy import OccupancyMap
from .surrogate_vi import (
    ROBOT_ORDER,
    ExpertRobotRoute,
    SurrogateExpertPlan,
    TargetServiceOption,
    build_target_service_options,
    solve_joint_surrogate_fixed_orders,
)


TRADITIONAL_METHOD = "balanced_distance_assignment_open_tsp"


@dataclass(frozen=True)
class BalancedAssignment:
    """Capacity-balanced target allocation based only on depot distance."""

    targets_by_robot: dict[str, tuple[str, ...]]
    cost_by_robot_m: dict[str, float]
    total_cost_m: float


@dataclass(frozen=True)
class TraditionalRoutingPlan:
    """Traditional high-level decision plus shared feasible waypoint realization."""

    assignment: BalancedAssignment
    target_orders: dict[str, tuple[str, ...]]
    open_tsp_cost_by_robot_m: dict[str, float]
    realized_plan: SurrogateExpertPlan

    @property
    def routes(self) -> dict[str, ExpertRobotRoute]:
        return self.realized_plan.routes

    def normalized_action(self, occupancy: OccupancyMap) -> np.ndarray:
        return self.realized_plan.normalized_action(occupancy)


def traditional_service_diagnostic(
    plan: TraditionalRoutingPlan,
    targets: Sequence[Target],
    occupancy: OccupancyMap,
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> str | None:
    """Return the first strict service violation, or None when all pass."""
    targets_by_id = {target.target_id: target for target in targets}
    if len(targets_by_id) != len(targets):
        raise ValueError("Target IDs must be unique.")
    for robot in ROBOT_ORDER:
        route = plan.routes[robot]
        for target_id, (viewpoint_id, support_id) in zip(
            route.assigned_targets,
            route.service_pairs,
        ):
            viewpoint_index = route.waypoint_node_ids.index(viewpoint_id)
            if (
                viewpoint_index + 1 >= len(route.waypoint_node_ids)
                or route.waypoint_node_ids[viewpoint_index + 1] != support_id
            ):
                return f"{robot}:{target_id}:support_not_after_viewpoint"
            viewpoint = route.waypoints[viewpoint_index]
            support = route.waypoints[viewpoint_index + 1]
            yaw = math.atan2(
                support[1] - viewpoint[1],
                support[0] - viewpoint[0],
            )
            visible = visible_targets_at_pose(
                occupancy,
                viewpoint,
                yaw,
                (targets_by_id[target_id],),
                detection_range_m=detection_range_m,
                yaw_tolerance_rad=yaw_tolerance_rad,
            )
            if target_id not in visible:
                return f"{robot}:{target_id}:target_not_visible"
    return None


def solve_balanced_distance_assignment(
    target_ids: Sequence[str],
    depot_target_costs: Mapping[str, Mapping[str, float]],
) -> BalancedAssignment:
    """Solve a balanced two-depot linear assignment without route-order costs."""
    ordered_targets = tuple(str(target_id) for target_id in target_ids)
    if not ordered_targets or len(set(ordered_targets)) != len(ordered_targets):
        raise ValueError("target_ids must be nonempty and unique.")
    if set(depot_target_costs) != set(ROBOT_ORDER):
        raise ValueError(f"depot_target_costs must contain exactly {ROBOT_ORDER}.")
    for robot in ROBOT_ORDER:
        if set(depot_target_costs[robot]) != set(ordered_targets):
            raise ValueError(f"Missing or extra target costs for {robot}.")
        if any(
            not math.isfinite(float(cost)) or float(cost) < 0.0
            for cost in depot_target_costs[robot].values()
        ):
            raise ValueError("Assignment costs must be finite and nonnegative.")

    lower_capacity = len(ordered_targets) // 2
    upper_capacity = len(ordered_targets) - lower_capacity
    robot1_capacities = tuple(sorted({lower_capacity, upper_capacity}))
    best: tuple[
        tuple[float, float, tuple[str, ...]],
        dict[str, tuple[str, ...]],
        dict[str, float],
    ] | None = None
    target_set = set(ordered_targets)
    for robot1_capacity in robot1_capacities:
        for robot1_targets in itertools.combinations(
            ordered_targets,
            robot1_capacity,
        ):
            robot1_set = set(robot1_targets)
            robot2_targets = tuple(
                target_id
                for target_id in ordered_targets
                if target_id in target_set - robot1_set
            )
            targets_by_robot = {
                "robot1": tuple(robot1_targets),
                "robot2": robot2_targets,
            }
            costs = {
                robot: sum(
                    float(depot_target_costs[robot][target_id])
                    for target_id in targets_by_robot[robot]
                )
                for robot in ROBOT_ORDER
            }
            total = sum(costs.values())
            key = (total, max(costs.values()), tuple(robot1_targets))
            candidate = (key, targets_by_robot, costs)
            if best is None or key < best[0]:
                best = candidate
    if best is None:
        raise RuntimeError("No balanced assignment candidate was generated.")
    _, targets_by_robot, costs = best
    return BalancedAssignment(targets_by_robot, costs, sum(costs.values()))


def solve_open_tsp_order(
    target_ids: Sequence[str],
    start_costs: Mapping[str, float],
    transition_costs: Mapping[tuple[str, str], float],
) -> tuple[tuple[str, ...], float]:
    """Solve an exact open TSP path from a fixed depot without returning home."""
    ordered_targets = tuple(str(target_id) for target_id in target_ids)
    if len(set(ordered_targets)) != len(ordered_targets):
        raise ValueError("target_ids must be unique.")
    if not ordered_targets:
        return (), 0.0
    if set(start_costs) != set(ordered_targets):
        raise ValueError("start_costs must contain exactly the requested targets.")
    for target_id, cost in start_costs.items():
        if not math.isfinite(float(cost)) or float(cost) < 0.0:
            raise ValueError(f"Invalid start cost for {target_id}.")
    required_transitions = {
        (source, destination)
        for source in ordered_targets
        for destination in ordered_targets
        if source != destination
    }
    if set(transition_costs) != required_transitions:
        raise ValueError("transition_costs do not match the requested targets.")
    if any(
        not math.isfinite(float(cost)) or float(cost) < 0.0
        for cost in transition_costs.values()
    ):
        raise ValueError("Transition costs must be finite and nonnegative.")

    best: tuple[float, tuple[str, ...]] | None = None
    for order in itertools.permutations(ordered_targets):
        cost = float(start_costs[order[0]]) + sum(
            float(transition_costs[(source, destination)])
            for source, destination in zip(order, order[1:])
        )
        candidate = (cost, order)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best[1], best[0]


def solve_distance_assignment_open_tsp(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    targets: Sequence[Target],
    *,
    waypoint_count: int = 10,
    detection_range_m: float = 0.5,
    yaw_tolerance_rad: float = math.radians(30.0),
    minimum_heading_support_m: float = 0.0,
    route_clearance_m: float = 0.20,
) -> TraditionalRoutingPlan:
    """Plan by depot-distance assignment followed by independent open TSPs."""
    target_ids = tuple(target.target_id for target in targets)
    if not target_ids or len(set(target_ids)) != len(target_ids):
        raise ValueError("Targets must be nonempty and have unique IDs.")
    starts = {
        node.robot_id: node.node_id
        for node in graph.nodes
        if node.kind == "start" and node.robot_id is not None
    }
    if set(starts) != set(ROBOT_ORDER):
        raise ValueError(f"Candidate graph must contain starts for {ROBOT_ORDER}.")

    service_options = build_target_service_options(
        occupancy,
        graph,
        targets,
        detection_range_m=detection_range_m,
        yaw_tolerance_rad=yaw_tolerance_rad,
        minimum_heading_support_m=minimum_heading_support_m,
    )
    relevant_sources = set(starts.values())
    relevant_sources.update(
        option.support_node_id
        for options in service_options.values()
        for option in options
    )
    shortest_distances = {
        source: _dijkstra_distances(graph, source) for source in relevant_sources
    }

    depot_target_costs = {
        robot: {
            target_id: _minimum_service_arrival_cost(
                starts[robot],
                service_options[target_id],
                shortest_distances,
            )
            for target_id in target_ids
        }
        for robot in ROBOT_ORDER
    }
    assignment = solve_balanced_distance_assignment(
        target_ids,
        depot_target_costs,
    )

    transition_costs = {
        (source_target, destination_target): _minimum_service_transition_cost(
            service_options[source_target],
            service_options[destination_target],
            shortest_distances,
        )
        for source_target in target_ids
        for destination_target in target_ids
        if source_target != destination_target
    }
    target_orders: dict[str, tuple[str, ...]] = {}
    tsp_costs: dict[str, float] = {}
    for robot in ROBOT_ORDER:
        assigned = assignment.targets_by_robot[robot]
        order, cost = solve_open_tsp_order(
            assigned,
            {target_id: depot_target_costs[robot][target_id] for target_id in assigned},
            {
                (source, destination): transition_costs[(source, destination)]
                for source in assigned
                for destination in assigned
                if source != destination
            },
        )
        target_orders[robot] = order
        tsp_costs[robot] = cost

    realized = solve_joint_surrogate_fixed_orders(
        occupancy,
        graph,
        targets,
        target_orders,
        waypoint_count=waypoint_count,
        detection_range_m=detection_range_m,
        yaw_tolerance_rad=yaw_tolerance_rad,
        minimum_heading_support_m=minimum_heading_support_m,
        route_clearance_m=route_clearance_m,
    )
    return TraditionalRoutingPlan(assignment, target_orders, tsp_costs, realized)


def _minimum_service_arrival_cost(
    source_node_id: int,
    options: Sequence[TargetServiceOption],
    shortest_distances: Mapping[int, Mapping[int, float]],
) -> float:
    costs = [
        shortest_distances[source_node_id].get(option.viewpoint_node_id, math.inf)
        + option.service_distance_m
        for option in options
    ]
    result = min(costs, default=math.inf)
    if not math.isfinite(result):
        raise RuntimeError("A target service is unreachable from a depot.")
    return result


def _minimum_service_transition_cost(
    source_options: Sequence[TargetServiceOption],
    destination_options: Sequence[TargetServiceOption],
    shortest_distances: Mapping[int, Mapping[int, float]],
) -> float:
    result = min(
        (
            shortest_distances[source.support_node_id].get(
                destination.viewpoint_node_id,
                math.inf,
            )
            + destination.service_distance_m
        )
        for source in source_options
        for destination in destination_options
    )
    if not math.isfinite(result):
        raise RuntimeError("A target-to-target service transition is unreachable.")
    return result


def _dijkstra_distances(
    graph: CandidateGraph,
    source_node_id: int,
) -> dict[int, float]:
    adjacency: dict[int, list[CandidateEdge]] = {
        node.node_id: [] for node in graph.nodes
    }
    for edge in graph.edges:
        adjacency[edge.source].append(edge)
    distances = {source_node_id: 0.0}
    queue = [(0.0, source_node_id)]
    while queue:
        distance_m, node_id = heapq.heappop(queue)
        if distance_m > distances[node_id] + 1e-12:
            continue
        for edge in adjacency[node_id]:
            next_distance = distance_m + edge.distance_m
            if next_distance + 1e-12 >= distances.get(edge.destination, math.inf):
                continue
            distances[edge.destination] = next_distance
            heapq.heappush(queue, (next_distance, edge.destination))
    return distances
