"""Coarse candidate-graph dynamic programming for a feasible joint expert."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Mapping, Sequence

import numpy as np

from .actions import encode_joint_action
from .candidates import (
    CandidateEdge,
    CandidateGraph,
    CandidateNode,
    visible_targets_on_departure,
)
from .domain import Target
from .occupancy import OccupancyMap, bresenham


ROBOT_ORDER = ("robot1", "robot2")


@dataclass(frozen=True)
class TargetServiceOption:
    target_id: str
    viewpoint_node_id: int
    support_node_id: int
    service_distance_m: float


@dataclass(frozen=True)
class SingleRobotValue:
    distance_m: float
    services: tuple[TargetServiceOption, ...]


@dataclass(frozen=True)
class ExpertRobotRoute:
    robot: str
    assigned_targets: tuple[str, ...]
    service_pairs: tuple[tuple[int, int], ...]
    waypoint_node_ids: tuple[int, ...]
    waypoints: tuple[tuple[float, float], ...]
    estimated_distance_m: float


@dataclass(frozen=True)
class SurrogateExpertPlan:
    routes: dict[str, ExpertRobotRoute]
    objective_value: float
    estimated_makespan_distance_m: float
    estimated_total_distance_m: float

    def normalized_action(self, occupancy: OccupancyMap) -> np.ndarray:
        return encode_joint_action(
            [self.routes[robot].waypoints for robot in ROBOT_ORDER],
            waypoint_count=len(self.routes[ROBOT_ORDER[0]].waypoints),
            minimum_x=occupancy.minimum_x,
            maximum_x=occupancy.maximum_x,
            minimum_y=occupancy.minimum_y,
            maximum_y=occupancy.maximum_y,
        )


def build_target_service_options(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    targets: Sequence[Target],
    *,
    detection_range_m: float = 0.5,
    yaw_tolerance_rad: float = math.radians(30.0),
    minimum_heading_support_m: float = 0.0,
) -> dict[str, tuple[TargetServiceOption, ...]]:
    """Pair each viewpoint with a safe next point that fixes its policy yaw."""
    if not math.isfinite(minimum_heading_support_m) or minimum_heading_support_m < 0.0:
        raise ValueError("minimum_heading_support_m must be finite and nonnegative.")
    nodes = {node.node_id: node for node in graph.nodes}
    targets_by_id = {target.target_id: target for target in targets}
    if len(targets_by_id) != len(targets):
        raise ValueError("Target IDs must be unique.")
    outgoing: dict[int, list[CandidateEdge]] = {
        node.node_id: [] for node in graph.nodes
    }
    for edge in graph.edges:
        outgoing[edge.source].append(edge)

    options: dict[str, list[TargetServiceOption]] = {
        target.target_id: [] for target in targets
    }
    for viewpoint in graph.nodes:
        target_id = viewpoint.target_id
        if viewpoint.kind != "viewpoint" or target_id is None:
            continue
        if target_id not in targets_by_id:
            raise ValueError(f"Graph contains unknown target viewpoint: {target_id}")
        for edge in sorted(outgoing[viewpoint.node_id], key=_edge_sort_key):
            if edge.distance_m + 1e-12 < minimum_heading_support_m:
                continue
            support = nodes[edge.destination]
            if support.kind == "start":
                continue
            visible = visible_targets_on_departure(
                occupancy,
                viewpoint,
                support,
                targets,
                detection_range_m=detection_range_m,
                yaw_tolerance_rad=yaw_tolerance_rad,
            )
            if target_id not in visible:
                continue
            options[target_id].append(
                TargetServiceOption(
                    target_id,
                    viewpoint.node_id,
                    support.node_id,
                    edge.distance_m,
                )
            )
    result = {
        target_id: tuple(
            sorted(
                target_options,
                key=lambda item: (
                    item.service_distance_m,
                    item.viewpoint_node_id,
                    item.support_node_id,
                ),
            )
        )
        for target_id, target_options in options.items()
    }
    missing = [target_id for target_id, target_options in result.items() if not target_options]
    if missing:
        raise ValueError(f"Targets have no yaw-feasible service option: {missing}")
    return result


def solve_joint_surrogate_vi(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    targets: Sequence[Target],
    *,
    waypoint_count: int = 10,
    detection_range_m: float = 0.5,
    yaw_tolerance_rad: float = math.radians(30.0),
    minimum_heading_support_m: float = 0.0,
    route_clearance_m: float = 0.20,
    makespan_weight: float = 1.0,
    total_distance_weight: float = 0.10,
) -> SurrogateExpertPlan:
    """Solve target allocation/order by finite deterministic value iteration."""
    if waypoint_count < 2:
        raise ValueError("waypoint_count must be at least two.")
    if route_clearance_m < 0.0:
        raise ValueError("route_clearance_m must be nonnegative.")
    if makespan_weight < 0.0 or total_distance_weight < 0.0:
        raise ValueError("Objective weights must be nonnegative.")
    if makespan_weight == 0.0 and total_distance_weight == 0.0:
        raise ValueError("At least one objective weight must be positive.")
    target_ids = tuple(target.target_id for target in targets)
    if len(target_ids) == 0 or len(set(target_ids)) != len(target_ids):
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
    values = {
        robot: _single_robot_value_iteration(
            starts[robot],
            target_ids,
            service_options,
            shortest_distances,
        )
        for robot in ROBOT_ORDER
    }

    full_mask = (1 << len(target_ids)) - 1
    maximum_targets_per_robot = waypoint_count // 2
    best: tuple[float, float, float, int] | None = None
    best_realized_routes: dict[str, tuple[int, ...]] | None = None
    path_cache: dict[tuple[int, int], tuple[int, ...]] = {}
    for robot1_mask in range(full_mask + 1):
        robot2_mask = full_mask ^ robot1_mask
        if (
            robot1_mask.bit_count() > maximum_targets_per_robot
            or robot2_mask.bit_count() > maximum_targets_per_robot
        ):
            continue
        first = values["robot1"].get(robot1_mask)
        second = values["robot2"].get(robot2_mask)
        if first is None or second is None:
            continue
        partition_values = {"robot1": first, "robot2": second}
        realized_routes: dict[str, tuple[int, ...]] = {}
        feasible = True
        for robot in ROBOT_ORDER:
            realized = _realize_service_route(
                occupancy,
                graph,
                starts[robot],
                partition_values[robot].services,
                clearance_m=route_clearance_m,
                path_cache=path_cache,
            )
            if len(realized) > waypoint_count or len(set(realized)) != len(realized):
                feasible = False
                break
            realized_routes[robot] = realized
        if not feasible:
            continue
        makespan = max(first.distance_m, second.distance_m)
        total = first.distance_m + second.distance_m
        objective = makespan_weight * makespan + total_distance_weight * total
        candidate = (objective, makespan, total, robot1_mask)
        if best is None or candidate < best:
            best = candidate
            best_realized_routes = realized_routes
    if best is None:
        raise RuntimeError("No target partition fits the fixed waypoint budget.")
    assert best_realized_routes is not None

    _, makespan, total, robot1_mask = best
    robot_values = {
        "robot1": values["robot1"][robot1_mask],
        "robot2": values["robot2"][full_mask ^ robot1_mask],
    }
    used_node_ids: set[int] = set()
    routes: dict[str, ExpertRobotRoute] = {}
    for robot in ROBOT_ORDER:
        value = robot_values[robot]
        service_node_ids = best_realized_routes[robot]
        padding = _safe_continuation(
            graph,
            starts[robot] if not service_node_ids else service_node_ids[-1],
            waypoint_count - len(service_node_ids),
            excluded=used_node_ids | set(service_node_ids),
        )
        waypoint_node_ids = service_node_ids + padding
        if len(waypoint_node_ids) != waypoint_count:
            raise RuntimeError(f"Could not pad {robot} to K={waypoint_count}.")
        used_node_ids.update(waypoint_node_ids)
        nodes = {node.node_id: node for node in graph.nodes}
        routes[robot] = ExpertRobotRoute(
            robot=robot,
            assigned_targets=tuple(
                service.target_id for service in value.services
            ),
            service_pairs=tuple(
                (service.viewpoint_node_id, service.support_node_id)
                for service in value.services
            ),
            waypoint_node_ids=waypoint_node_ids,
            waypoints=tuple(
                (nodes[node_id].x, nodes[node_id].y)
                for node_id in waypoint_node_ids
            ),
            estimated_distance_m=value.distance_m,
        )
    return SurrogateExpertPlan(
        routes=routes,
        objective_value=best[0],
        estimated_makespan_distance_m=makespan,
        estimated_total_distance_m=total,
    )


def solve_joint_surrogate_fixed_orders(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    targets: Sequence[Target],
    target_orders: Mapping[str, Sequence[str]],
    *,
    route_layouts: Mapping[str, Sequence[int]] | None = None,
    waypoint_count: int = 10,
    detection_range_m: float = 0.5,
    yaw_tolerance_rad: float = math.radians(30.0),
    minimum_heading_support_m: float = 0.0,
    route_clearance_m: float = 0.20,
    makespan_weight: float = 1.0,
    total_distance_weight: float = 0.10,
) -> SurrogateExpertPlan:
    """Optimize service options while preserving a fixed allocation and visit order."""
    if waypoint_count < 2:
        raise ValueError("waypoint_count must be at least two.")
    if route_clearance_m < 0.0:
        raise ValueError("route_clearance_m must be nonnegative.")
    if makespan_weight < 0.0 or total_distance_weight < 0.0:
        raise ValueError("Objective weights must be nonnegative.")
    if makespan_weight == 0.0 and total_distance_weight == 0.0:
        raise ValueError("At least one objective weight must be positive.")
    if set(target_orders) != set(ROBOT_ORDER):
        raise ValueError(f"target_orders must contain exactly {ROBOT_ORDER}.")

    target_ids = tuple(target.target_id for target in targets)
    if len(target_ids) == 0 or len(set(target_ids)) != len(target_ids):
        raise ValueError("Targets must be nonempty and have unique IDs.")
    ordered_targets = tuple(
        str(target_id)
        for robot in ROBOT_ORDER
        for target_id in target_orders[robot]
    )
    if len(ordered_targets) != len(target_ids) or set(ordered_targets) != set(
        target_ids
    ):
        raise ValueError("Fixed orders must assign every target exactly once.")
    if len(set(ordered_targets)) != len(ordered_targets):
        raise ValueError("Fixed orders must not assign a target more than once.")
    if any(len(target_orders[robot]) * 2 > waypoint_count for robot in ROBOT_ORDER):
        raise RuntimeError("A fixed target order exceeds the waypoint budget.")
    normalized_layouts: dict[str, tuple[int, ...]] | None = None
    if route_layouts is not None:
        if set(route_layouts) != set(ROBOT_ORDER):
            raise ValueError(f"route_layouts must contain exactly {ROBOT_ORDER}.")
        normalized_layouts = {}
        for robot in ROBOT_ORDER:
            layout = tuple(int(value) for value in route_layouts[robot])
            if len(layout) != len(target_orders[robot]) + 1:
                raise ValueError(
                    "Each route layout needs one pre-service count per target "
                    "plus one continuation count."
                )
            if any(value < 0 for value in layout):
                raise ValueError("Route layout counts must be nonnegative.")
            if sum(layout) + 2 * len(target_orders[robot]) != waypoint_count:
                raise ValueError(
                    f"Route layout for {robot} does not fill K={waypoint_count}."
                )
            normalized_layouts[robot] = layout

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
    values = {
        robot: _single_robot_fixed_order(
            starts[robot],
            tuple(str(target_id) for target_id in target_orders[robot]),
            service_options,
            shortest_distances,
        )
        for robot in ROBOT_ORDER
    }

    path_cache: dict[tuple[int, int], tuple[int, ...]] = {}
    realized_routes: dict[str, tuple[int, ...]] = {}
    for robot in ROBOT_ORDER:
        if normalized_layouts is None:
            realized = _realize_service_route(
                occupancy,
                graph,
                starts[robot],
                values[robot].services,
                clearance_m=route_clearance_m,
                path_cache=path_cache,
            )
        else:
            realized = _realize_service_route_with_layout(
                occupancy,
                graph,
                starts[robot],
                values[robot].services,
                normalized_layouts[robot][:-1],
                clearance_m=route_clearance_m,
                path_cache=path_cache,
            )
        if len(realized) > waypoint_count or len(set(realized)) != len(realized):
            raise RuntimeError(
                f"Fixed order for {robot} cannot fit the waypoint budget."
            )
        realized_routes[robot] = realized

    nodes = {node.node_id: node for node in graph.nodes}
    used_node_ids: set[int] = set()
    routes: dict[str, ExpertRobotRoute] = {}
    for robot in ROBOT_ORDER:
        value = values[robot]
        service_node_ids = realized_routes[robot]
        padding_count = (
            waypoint_count - len(service_node_ids)
            if normalized_layouts is None
            else normalized_layouts[robot][-1]
        )
        padding = _safe_continuation(
            graph,
            starts[robot] if not service_node_ids else service_node_ids[-1],
            padding_count,
            excluded=used_node_ids | set(service_node_ids),
        )
        waypoint_node_ids = service_node_ids + padding
        if len(waypoint_node_ids) != waypoint_count:
            raise RuntimeError(f"Could not pad {robot} to K={waypoint_count}.")
        used_node_ids.update(waypoint_node_ids)
        routes[robot] = ExpertRobotRoute(
            robot=robot,
            assigned_targets=tuple(str(item) for item in target_orders[robot]),
            service_pairs=tuple(
                (service.viewpoint_node_id, service.support_node_id)
                for service in value.services
            ),
            waypoint_node_ids=waypoint_node_ids,
            waypoints=tuple(
                (nodes[node_id].x, nodes[node_id].y)
                for node_id in waypoint_node_ids
            ),
            estimated_distance_m=value.distance_m,
        )
    makespan = max(values[robot].distance_m for robot in ROBOT_ORDER)
    total = sum(values[robot].distance_m for robot in ROBOT_ORDER)
    return SurrogateExpertPlan(
        routes=routes,
        objective_value=makespan_weight * makespan + total_distance_weight * total,
        estimated_makespan_distance_m=makespan,
        estimated_total_distance_m=total,
    )


def _single_robot_fixed_order(
    start_node_id: int,
    target_order: tuple[str, ...],
    service_options: Mapping[str, tuple[TargetServiceOption, ...]],
    shortest_distances: Mapping[int, Mapping[int, float]],
) -> SingleRobotValue:
    states: dict[int, tuple[float, tuple[TargetServiceOption, ...]]] = {
        start_node_id: (0.0, ())
    }
    for target_id in target_order:
        next_states: dict[int, tuple[float, tuple[TargetServiceOption, ...]]] = {}
        for current_node_id, (distance_m, services) in sorted(states.items()):
            used_nodes = {
                node_id
                for service in services
                for node_id in (
                    service.viewpoint_node_id,
                    service.support_node_id,
                )
            }
            for option in service_options[target_id]:
                if (
                    option.viewpoint_node_id in used_nodes
                    or option.support_node_id in used_nodes
                ):
                    continue
                travel_distance = shortest_distances[current_node_id].get(
                    option.viewpoint_node_id
                )
                if travel_distance is None:
                    continue
                next_value = (
                    distance_m + travel_distance + option.service_distance_m,
                    services + (option,),
                )
                existing = next_states.get(option.support_node_id)
                if existing is None or _value_sort_key(next_value) < _value_sort_key(
                    existing
                ):
                    next_states[option.support_node_id] = next_value
        states = next_states
        if not states:
            raise RuntimeError(
                f"No yaw-feasible service sequence for fixed order {target_order}."
            )
    if not states:
        return SingleRobotValue(0.0, ())
    distance_m, services = min(states.values(), key=_value_sort_key)
    return SingleRobotValue(distance_m, services)


def _single_robot_value_iteration(
    start_node_id: int,
    target_ids: tuple[str, ...],
    service_options: Mapping[str, tuple[TargetServiceOption, ...]],
    shortest_distances: Mapping[int, Mapping[int, float]],
) -> dict[int, SingleRobotValue]:
    states: dict[
        tuple[int, int],
        tuple[float, tuple[TargetServiceOption, ...]],
    ] = {(0, start_node_id): (0.0, ())}
    full_mask = (1 << len(target_ids)) - 1
    for mask in range(full_mask + 1):
        current_states = sorted(
            (
                (current, value)
                for (state_mask, current), value in states.items()
                if state_mask == mask
            ),
            key=lambda item: item[0],
        )
        for current_node_id, (distance_m, services) in current_states:
            used_nodes = {
                node_id
                for service in services
                for node_id in (
                    service.viewpoint_node_id,
                    service.support_node_id,
                )
            }
            for target_index, target_id in enumerate(target_ids):
                target_bit = 1 << target_index
                if mask & target_bit:
                    continue
                for option in service_options[target_id]:
                    if (
                        option.viewpoint_node_id in used_nodes
                        or option.support_node_id in used_nodes
                    ):
                        continue
                    travel_distance = shortest_distances[current_node_id].get(
                        option.viewpoint_node_id
                    )
                    if travel_distance is None:
                        continue
                    next_mask = mask | target_bit
                    next_key = (next_mask, option.support_node_id)
                    next_services = services + (option,)
                    next_value = (
                        distance_m + travel_distance + option.service_distance_m,
                        next_services,
                    )
                    existing = states.get(next_key)
                    if existing is None or _value_sort_key(next_value) < _value_sort_key(
                        existing
                    ):
                        states[next_key] = next_value

    result: dict[int, SingleRobotValue] = {}
    for mask in range(full_mask + 1):
        candidates = [
            value
            for (state_mask, _), value in states.items()
            if state_mask == mask
        ]
        if not candidates:
            continue
        distance_m, services = min(candidates, key=_value_sort_key)
        result[mask] = SingleRobotValue(distance_m, services)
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


def _realize_service_route(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    start_node_id: int,
    services: tuple[TargetServiceOption, ...],
    *,
    clearance_m: float,
    path_cache: dict[tuple[int, int], tuple[int, ...]],
) -> tuple[int, ...]:
    route: list[int] = []
    current = start_node_id
    for service in services:
        cache_key = (current, service.viewpoint_node_id)
        graph_path = path_cache.get(cache_key)
        if graph_path is None:
            graph_path = _dijkstra_path(
                graph,
                current,
                service.viewpoint_node_id,
            )
            path_cache[cache_key] = graph_path
        simplified = _simplify_path_by_line_of_sight(
            occupancy,
            graph,
            graph_path,
            clearance_m=clearance_m,
        )
        route.extend(simplified[1:-1])
        route.append(service.viewpoint_node_id)
        route.append(service.support_node_id)
        current = service.support_node_id
    return tuple(route)


def _realize_service_route_with_layout(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    start_node_id: int,
    services: tuple[TargetServiceOption, ...],
    transit_counts: tuple[int, ...],
    *,
    clearance_m: float,
    path_cache: dict[tuple[int, int], tuple[int, ...]],
) -> tuple[int, ...]:
    if len(transit_counts) != len(services):
        raise ValueError("A transit count is required before every service pair.")
    route: list[int] = []
    current = start_node_id
    for service, transit_count in zip(services, transit_counts):
        cache_key = (current, service.viewpoint_node_id)
        graph_path = path_cache.get(cache_key)
        if graph_path is None:
            graph_path = _dijkstra_path(
                graph,
                current,
                service.viewpoint_node_id,
            )
            path_cache[cache_key] = graph_path
        fixed_path = _path_with_exact_intermediates(
            occupancy,
            graph,
            graph_path,
            transit_count,
            clearance_m=clearance_m,
        )
        route.extend(fixed_path[1:-1])
        route.append(service.viewpoint_node_id)
        route.append(service.support_node_id)
        current = service.support_node_id
    return tuple(route)


def _path_with_exact_intermediates(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    path: tuple[int, ...],
    intermediate_count: int,
    *,
    clearance_m: float,
) -> tuple[int, ...]:
    if intermediate_count < 0:
        raise ValueError("intermediate_count must be nonnegative.")
    if len(path) < 2 or len(path) - 2 < intermediate_count:
        raise RuntimeError(
            f"Shortest graph path cannot supply {intermediate_count} transit slots."
        )
    nodes = {node.node_id: node for node in graph.nodes}
    unsafe = occupancy.unsafe_mask(clearance_m)

    def line_is_clear(source_id: int, destination_id: int) -> bool:
        source = nodes[source_id]
        destination = nodes[destination_id]
        source_cell = occupancy.world_to_cell(source.x, source.y)
        destination_cell = occupancy.world_to_cell(destination.x, destination.y)
        if source_cell is None or destination_cell is None:
            return False
        exempt = {source_cell} if source.kind == "start" else set()
        return all(
            cell in exempt or not bool(unsafe[cell])
            for cell in bresenham(source_cell, destination_cell)
        )

    candidates: list[tuple[float, tuple[int, ...]]] = []
    for indices in itertools.combinations(
        range(1, len(path) - 1),
        intermediate_count,
    ):
        candidate = (path[0], *(path[index] for index in indices), path[-1])
        if not all(
            line_is_clear(source, destination)
            for source, destination in zip(candidate, candidate[1:])
        ):
            continue
        distance = sum(
            math.hypot(
                nodes[destination].x - nodes[source].x,
                nodes[destination].y - nodes[source].y,
            )
            for source, destination in zip(candidate, candidate[1:])
        )
        candidates.append((distance, candidate))
    if not candidates:
        raise RuntimeError(
            f"No clear route with exactly {intermediate_count} transit slots."
        )
    return min(candidates)[1]


def _dijkstra_path(
    graph: CandidateGraph,
    source_node_id: int,
    destination_node_id: int,
) -> tuple[int, ...]:
    if source_node_id == destination_node_id:
        return (source_node_id,)
    adjacency: dict[int, list[CandidateEdge]] = {
        node.node_id: [] for node in graph.nodes
    }
    for edge in graph.edges:
        adjacency[edge.source].append(edge)
    for edges in adjacency.values():
        edges.sort(key=_edge_sort_key)
    distances = {source_node_id: 0.0}
    parents: dict[int, int] = {}
    queue = [(0.0, source_node_id)]
    while queue:
        distance_m, node_id = heapq.heappop(queue)
        if distance_m > distances[node_id] + 1e-12:
            continue
        if node_id == destination_node_id:
            break
        for edge in adjacency[node_id]:
            next_distance = distance_m + edge.distance_m
            existing = distances.get(edge.destination, math.inf)
            if next_distance + 1e-12 < existing:
                distances[edge.destination] = next_distance
                parents[edge.destination] = node_id
                heapq.heappush(queue, (next_distance, edge.destination))
    if destination_node_id not in distances:
        raise RuntimeError(
            f"No candidate-graph path from {source_node_id} "
            f"to {destination_node_id}."
        )
    reversed_path = [destination_node_id]
    while reversed_path[-1] != source_node_id:
        reversed_path.append(parents[reversed_path[-1]])
    return tuple(reversed(reversed_path))


def _simplify_path_by_line_of_sight(
    occupancy: OccupancyMap,
    graph: CandidateGraph,
    path: tuple[int, ...],
    *,
    clearance_m: float,
) -> tuple[int, ...]:
    if len(path) <= 2:
        return path
    nodes = {node.node_id: node for node in graph.nodes}
    unsafe = occupancy.unsafe_mask(clearance_m)

    def line_is_clear(source_id: int, destination_id: int) -> bool:
        source = nodes[source_id]
        destination = nodes[destination_id]
        source_cell = occupancy.world_to_cell(source.x, source.y)
        destination_cell = occupancy.world_to_cell(destination.x, destination.y)
        if source_cell is None or destination_cell is None:
            return False
        exempt = {source_cell} if source.kind == "start" else set()
        return all(
            cell in exempt or not bool(unsafe[cell])
            for cell in bresenham(source_cell, destination_cell)
        )

    simplified = [path[0]]
    current_index = 0
    while current_index < len(path) - 1:
        for candidate_index in range(len(path) - 1, current_index, -1):
            if line_is_clear(path[current_index], path[candidate_index]):
                break
        if candidate_index == current_index:
            raise RuntimeError("Could not simplify a valid candidate-graph path.")
        simplified.append(path[candidate_index])
        current_index = candidate_index
    return tuple(simplified)


def _safe_continuation(
    graph: CandidateGraph,
    anchor_node_id: int,
    count: int,
    *,
    excluded: set[int],
) -> tuple[int, ...]:
    if count < 0:
        raise ValueError("Continuation count must be nonnegative.")
    if count == 0:
        return ()
    nodes = {node.node_id: node for node in graph.nodes}
    adjacency: dict[int, list[int]] = {node.node_id: [] for node in graph.nodes}
    for edge in graph.edges:
        destination = nodes[edge.destination]
        if destination.kind == "transit":
            adjacency[edge.source].append(edge.destination)
    for destinations in adjacency.values():
        destinations.sort()

    def search(current: int, path: tuple[int, ...]) -> tuple[int, ...] | None:
        if len(path) == count:
            return path
        for destination in adjacency[current]:
            if destination in excluded or destination in path:
                continue
            result = search(destination, path + (destination,))
            if result is not None:
                return result
        return None

    result = search(anchor_node_id, ())
    if result is None:
        raise RuntimeError(
            f"No nonrepeating transit continuation of length {count} "
            f"from node {anchor_node_id}."
        )
    return result


def _edge_sort_key(edge: CandidateEdge) -> tuple[float, int]:
    return edge.distance_m, edge.destination


def _value_sort_key(
    value: tuple[float, tuple[TargetServiceOption, ...]],
) -> tuple[float, tuple[tuple[int, int], ...]]:
    return (
        value[0],
        tuple(
            (service.viewpoint_node_id, service.support_node_id)
            for service in value[1]
        ),
    )
