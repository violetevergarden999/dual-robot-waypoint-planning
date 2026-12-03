"""Loading and validation for the fixed-scene surrogate-VI expert artifact."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .candidates import visible_targets_at_pose
from .domain import Target
from .episode import ActionValidationResult
from .occupancy import OccupancyMap


EXPERT_METHOD = "candidate_graph_finite_value_iteration"
ROBOT_ORDER = ("robot1", "robot2")


@dataclass(frozen=True)
class ExpertArtifact:
    """Validated expert action and route metadata used for BC initialization."""

    normalized_action: np.ndarray
    routes: dict[str, tuple[tuple[float, float], ...]]
    assigned_targets: dict[str, tuple[str, ...]]
    service_waypoint_indices: dict[str, tuple[int, ...]]
    objective_value: float


def service_support_waypoint_map(
    expert: ExpertArtifact,
    *,
    target_ids: Sequence[str] | None = None,
) -> dict[tuple[str, int], str]:
    """Map each selected target to its zero-based heading-support waypoint."""
    selected = None if target_ids is None else tuple(target_ids)
    if selected is not None:
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Selected target IDs must be nonempty and unique.")
    available = {
        target_id
        for targets in expert.assigned_targets.values()
        for target_id in targets
    }
    if selected is not None:
        unknown = sorted(set(selected) - available)
        if unknown:
            raise ValueError(f"Unknown expert target IDs: {unknown}")
    selected_set = available if selected is None else set(selected)
    rules: dict[tuple[str, int], str] = {}
    for robot in ROBOT_ORDER:
        for target_id, viewpoint_index in zip(
            expert.assigned_targets[robot],
            expert.service_waypoint_indices[robot],
        ):
            if target_id not in selected_set:
                continue
            support_index = viewpoint_index + 1
            if support_index >= len(expert.routes[robot]):
                raise ValueError(
                    f"{robot} target {target_id} has no waypoint after its "
                    "service viewpoint."
                )
            key = (robot, support_index)
            if key in rules:
                raise ValueError(
                    f"Multiple targets share {robot} waypoint {support_index + 1}."
                )
            rules[key] = target_id
    return rules


def route_service_indices(
    route_payload: dict[str, Any], robot: str, waypoint_count: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Read ordered target IDs and their zero-based viewpoints from a frozen route."""
    if not isinstance(route_payload, dict):
        raise ValueError(f"Malformed route payload for {robot}.")
    targets = route_payload.get("assigned_targets")
    if not isinstance(targets, list) or not all(
        isinstance(target, str) and target for target in targets
    ):
        raise ValueError(f"Malformed assigned_targets for {robot}.")
    node_ids = route_payload.get("waypoint_node_ids")
    service_pairs = route_payload.get("service_pairs")
    if (
        not isinstance(node_ids, list)
        or len(node_ids) != waypoint_count
        or not all(isinstance(node_id, int) for node_id in node_ids)
        or not isinstance(service_pairs, list)
        or len(service_pairs) != len(targets)
    ):
        raise ValueError(f"Malformed service metadata for {robot}.")
    indices: list[int] = []
    for pair in service_pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(node_id, int) for node_id in pair)
        ):
            raise ValueError(f"Malformed service pair for {robot}.")
        viewpoint_id, support_id = pair
        matches = [
            i for i in range(waypoint_count - 1)
            if node_ids[i] == viewpoint_id and node_ids[i + 1] == support_id
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one adjacent service pair {pair} in the {robot} route.")
        indices.append(matches[0])
    return tuple(targets), tuple(indices)


def load_expert_artifact(
    path: str | Path,
    *,
    waypoint_count: int,
) -> ExpertArtifact:
    """Load an expert JSON artifact and reject incompatible policy contracts."""
    if waypoint_count < 2:
        raise ValueError("waypoint_count must be at least two.")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("method") != EXPERT_METHOD:
        raise ValueError("Unsupported or missing expert method.")

    routes_payload = payload.get("routes")
    if not isinstance(routes_payload, dict) or set(routes_payload) != set(ROBOT_ORDER):
        raise ValueError(f"Expert routes must contain exactly {ROBOT_ORDER}.")

    routes: dict[str, tuple[tuple[float, float], ...]] = {}
    assigned_targets: dict[str, tuple[str, ...]] = {}
    service_waypoint_indices: dict[str, tuple[int, ...]] = {}
    for robot in ROBOT_ORDER:
        route_payload = routes_payload[robot]
        if not isinstance(route_payload, dict):
            raise ValueError(f"Malformed route payload for {robot}.")
        points = np.asarray(route_payload.get("waypoints"), dtype=np.float64)
        if points.shape != (waypoint_count, 2) or not np.all(np.isfinite(points)):
            raise ValueError(
                f"{robot} waypoints must have finite shape ({waypoint_count}, 2)."
            )
        routes[robot] = tuple((float(x), float(y)) for x, y in points)
        assigned_targets[robot], service_waypoint_indices[robot] = route_service_indices(
            route_payload, robot, waypoint_count,
        )

    expected_dimension = len(ROBOT_ORDER) * waypoint_count * 2
    action = np.asarray(payload.get("normalized_action"), dtype=np.float32)
    if action.shape != (expected_dimension,):
        raise ValueError(
            f"Expected normalized action shape ({expected_dimension},), "
            f"received {action.shape}."
        )
    if not np.all(np.isfinite(action)) or np.any(action < -1.0) or np.any(action > 1.0):
        raise ValueError("Expert normalized action must be finite and inside [-1, 1].")

    objective = payload.get("objective")
    if not isinstance(objective, dict):
        raise ValueError("Expert objective metadata is missing.")
    objective_value = float(objective.get("value", float("nan")))
    if not np.isfinite(objective_value):
        raise ValueError("Expert objective value must be finite.")

    return ExpertArtifact(
        normalized_action=action.copy(),
        routes=routes,
        assigned_targets=assigned_targets,
        service_waypoint_indices=service_waypoint_indices,
        objective_value=objective_value,
    )


def validate_expert_services(
    static_validation: ActionValidationResult,
    expert: ExpertArtifact,
    targets: Sequence[Target],
    occupancy: OccupancyMap,
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> ActionValidationResult:
    """Require the local PPO action to preserve every expert service event."""
    if not static_validation.valid:
        return static_validation
    assert static_validation.routes is not None
    targets_by_id = {target.target_id: target for target in targets}
    if len(targets_by_id) != len(targets):
        raise ValueError("Target IDs must be unique.")

    for robot in ROBOT_ORDER:
        route = static_validation.routes[robot]
        target_ids = expert.assigned_targets[robot]
        waypoint_indices = expert.service_waypoint_indices[robot]
        for target_id, waypoint_index in zip(target_ids, waypoint_indices):
            target = targets_by_id.get(target_id)
            if target is None:
                raise ValueError(f"Expert references unknown target {target_id}.")
            waypoint = route[waypoint_index]
            visible = visible_targets_at_pose(
                occupancy,
                (waypoint.x, waypoint.y),
                waypoint.yaw,
                (target,),
                detection_range_m=detection_range_m,
                yaw_tolerance_rad=yaw_tolerance_rad,
            )
            if target_id not in visible:
                return ActionValidationResult(
                    None,
                    invalid_robot=robot,
                    invalid_waypoint_index=waypoint_index,
                    diagnostic=f"expert_service_target_not_visible:{target_id}",
                )
    return static_validation
