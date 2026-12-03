"""Batch surrogate-VI expert generation for target-generalization scenarios."""

from __future__ import annotations

import math
from pathlib import Path
import json
from typing import Any, Callable, Mapping

import numpy as np

from .candidates import build_candidate_graph, visible_targets_at_pose
from .domain import Pose2D, Target
from .episode import StaticJointActionValidator
from .occupancy import OccupancyMap
from .scenario_dataset import (
    SPLIT_ORDER,
    SurrogateFeasibilityContract,
    validate_target_scenario_dataset_payload,
)
from .surrogate_vi import ROBOT_ORDER, SurrogateExpertPlan, solve_joint_surrogate_vi


EXPERT_DATASET_SCHEMA = "waypoint_rl.vi_expert_dataset"
EXPERT_DATASET_SCHEMA_VERSION = 1


def generate_vi_expert_dataset(
    occupancy: OccupancyMap,
    scenario_dataset: Mapping[str, Any],
    *,
    source_dataset_sha256: str,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Recompute and audit one complete expert for every stored scenario."""
    validate_target_scenario_dataset_payload(scenario_dataset)
    starts = _parse_starts(scenario_dataset["fixed_starts"])
    contract = _parse_contract(scenario_dataset["feasibility_contract"])
    validator = StaticJointActionValidator(
        occupancy,
        waypoint_count=contract.waypoint_count,
        clearance_m=contract.waypoint_clearance_m,
    )
    expert_records: list[dict[str, Any]] = []

    for scenario_record in scenario_dataset["scenarios"]:
        targets = tuple(
            Target(str(item["id"]), float(item["x"]), float(item["y"]))
            for item in scenario_record["targets"]
        )
        graph = build_candidate_graph(
            occupancy,
            tuple((robot, starts[robot]) for robot in ROBOT_ORDER),
            targets,
            clearance_m=contract.waypoint_clearance_m,
            target_view_radius_m=contract.target_view_radius_m,
            target_view_samples=contract.target_view_samples,
            transit_spacing_m=contract.transit_spacing_m,
            max_edge_length_m=contract.max_edge_length_m,
        )
        plan = solve_joint_surrogate_vi(
            occupancy,
            graph,
            targets,
            waypoint_count=contract.waypoint_count,
            detection_range_m=contract.service_detection_range_m,
            yaw_tolerance_rad=math.radians(contract.service_yaw_tolerance_deg),
            minimum_heading_support_m=contract.minimum_heading_support_m,
            route_clearance_m=contract.waypoint_clearance_m,
        )
        action = plan.normalized_action(occupancy)
        validation = validator.validate(action)
        if not validation.valid:
            raise RuntimeError(
                f"Scenario {scenario_record['scenario_id']} regenerated an invalid "
                f"expert action: {validation.diagnostic}"
            )
        if not plan_services_are_valid(
            occupancy,
            plan,
            targets,
            validation.routes,
            contract,
        ):
            raise RuntimeError(
                f"Scenario {scenario_record['scenario_id']} failed service audit."
            )
        _require_source_audit_match(scenario_record, graph, plan)

        expert_records.append(
            {
                "scenario_id": scenario_record["scenario_id"],
                "split": scenario_record["split"],
                "scenario_index": int(scenario_record["scenario_index"]),
                "targets": scenario_record["targets"],
                "candidate_node_count": len(graph.nodes),
                "candidate_edge_count": len(graph.edges),
                "objective": {
                    "value": plan.objective_value,
                    "estimated_makespan_distance_m": (
                        plan.estimated_makespan_distance_m
                    ),
                    "estimated_total_distance_m": (
                        plan.estimated_total_distance_m
                    ),
                },
                "routes": {
                    robot: {
                        "assigned_targets": list(
                            plan.routes[robot].assigned_targets
                        ),
                        "service_pairs": [
                            list(pair) for pair in plan.routes[robot].service_pairs
                        ],
                        "waypoint_node_ids": list(
                            plan.routes[robot].waypoint_node_ids
                        ),
                        "waypoints": [
                            list(point) for point in plan.routes[robot].waypoints
                        ],
                        "estimated_distance_m": (
                            plan.routes[robot].estimated_distance_m
                        ),
                    }
                    for robot in ROBOT_ORDER
                },
                "normalized_action": action.tolist(),
                "audit": {
                    "source_audit_match": True,
                    "static_action_valid": True,
                    "service_action_valid": True,
                    "assigned_target_count": sum(
                        len(plan.routes[robot].assigned_targets)
                        for robot in ROBOT_ORDER
                    ),
                },
            }
        )
        if progress_callback is not None:
            progress_callback(
                len(expert_records),
                len(scenario_dataset["scenarios"]),
                str(scenario_record["scenario_id"]),
            )

    split_counts = {
        split: sum(record["split"] == split for record in expert_records)
        for split in SPLIT_ORDER
    }
    objectives = [float(record["objective"]["value"]) for record in expert_records]
    payload = {
        "schema": EXPERT_DATASET_SCHEMA,
        "schema_version": EXPERT_DATASET_SCHEMA_VERSION,
        "source_scenario_dataset": {
            "schema": scenario_dataset["schema"],
            "schema_version": scenario_dataset["schema_version"],
            "sha256": source_dataset_sha256,
            "map": scenario_dataset["map"],
            "master_seed": scenario_dataset["generator"]["master_seed"],
        },
        "fixed_starts": scenario_dataset["fixed_starts"],
        "feasibility_contract": scenario_dataset["feasibility_contract"],
        "split_counts": split_counts,
        "summary": {
            "scenario_count": len(expert_records),
            "all_static_actions_valid": True,
            "all_service_actions_valid": True,
            "all_source_audits_match": True,
            "objective_min": min(objectives),
            "objective_mean": sum(objectives) / len(objectives),
            "objective_max": max(objectives),
        },
        "experts": expert_records,
    }
    validate_vi_expert_dataset_payload(payload)
    return payload


def write_vi_expert_dataset(payload: Mapping[str, Any], path: str | Path) -> None:
    validate_vi_expert_dataset_payload(payload)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_vi_expert_dataset_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("VI expert dataset root must be an object.")
    validate_vi_expert_dataset_payload(payload)
    return payload


def validate_vi_expert_dataset_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("schema") != EXPERT_DATASET_SCHEMA:
        raise ValueError("Unsupported VI expert dataset schema.")
    if payload.get("schema_version") != EXPERT_DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported VI expert dataset schema version.")
    split_counts = payload.get("split_counts")
    if not isinstance(split_counts, dict) or set(split_counts) != set(SPLIT_ORDER):
        raise ValueError(f"split_counts must contain exactly {SPLIT_ORDER}.")
    experts = payload.get("experts")
    if not isinstance(experts, list):
        raise ValueError("experts must be a list.")
    if len(experts) != sum(int(split_counts[split]) for split in SPLIT_ORDER):
        raise ValueError("Expert count does not match split_counts.")
    scenario_ids: set[str] = set()
    actual_splits = {split: 0 for split in SPLIT_ORDER}
    for expert in experts:
        if not isinstance(expert, dict):
            raise ValueError("Each expert must be an object.")
        scenario_id = expert.get("scenario_id")
        if not isinstance(scenario_id, str) or scenario_id in scenario_ids:
            raise ValueError("Expert scenario IDs must be nonempty and unique.")
        scenario_ids.add(scenario_id)
        split = expert.get("split")
        if split not in actual_splits:
            raise ValueError(f"Unsupported expert split: {split}")
        actual_splits[split] += 1
        action = np.asarray(expert.get("normalized_action"), dtype=np.float64)
        contract = payload.get("feasibility_contract")
        if not isinstance(contract, dict):
            raise ValueError("feasibility_contract is missing.")
        expected_dimension = int(contract["joint_action_dimension"])
        if (
            action.shape != (expected_dimension,)
            or not np.all(np.isfinite(action))
            or np.any(action < -1.0)
            or np.any(action > 1.0)
        ):
            raise ValueError("Expert action has an invalid shape or value.")
        routes = expert.get("routes")
        if not isinstance(routes, dict) or set(routes) != set(ROBOT_ORDER):
            raise ValueError(f"Expert routes must contain exactly {ROBOT_ORDER}.")
        targets = expert.get("targets")
        if not isinstance(targets, list) or len(targets) != 7:
            raise ValueError("Each expert must contain exactly seven targets.")
        target_ids = [str(target["id"]) for target in targets]
        if len(set(target_ids)) != 7:
            raise ValueError("Expert target IDs must be unique.")
        assigned_targets: list[str] = []
        waypoint_count = int(contract["waypoint_count"])
        for robot in ROBOT_ORDER:
            route = routes[robot]
            if not isinstance(route, dict):
                raise ValueError(f"Malformed route for {robot}.")
            robot_targets = route.get("assigned_targets")
            service_pairs = route.get("service_pairs")
            node_ids = route.get("waypoint_node_ids")
            waypoints = np.asarray(route.get("waypoints"), dtype=np.float64)
            if (
                not isinstance(robot_targets, list)
                or not isinstance(service_pairs, list)
                or len(service_pairs) != len(robot_targets)
                or not isinstance(node_ids, list)
                or len(node_ids) != waypoint_count
                or waypoints.shape != (waypoint_count, 2)
                or not np.all(np.isfinite(waypoints))
            ):
                raise ValueError(f"Malformed fixed-length expert route for {robot}.")
            assigned_targets.extend(str(target_id) for target_id in robot_targets)
        if len(assigned_targets) != 7 or set(assigned_targets) != set(target_ids):
            raise ValueError("Expert routes must assign every target exactly once.")
        audit = expert.get("audit")
        if not isinstance(audit, dict) or not all(
            audit.get(field) is True
            for field in (
                "source_audit_match",
                "static_action_valid",
                "service_action_valid",
            )
        ):
            raise ValueError("Every expert must pass all audit gates.")
        if int(audit.get("assigned_target_count", -1)) != 7:
            raise ValueError("Each expert must assign all seven targets exactly once.")
    expected_splits = {split: int(split_counts[split]) for split in SPLIT_ORDER}
    if actual_splits != expected_splits:
        raise ValueError("Actual expert splits do not match split_counts.")


def _parse_starts(payload: Mapping[str, Any]) -> dict[str, Pose2D]:
    if set(payload) != set(ROBOT_ORDER):
        raise ValueError(f"fixed_starts must contain exactly {ROBOT_ORDER}.")
    return {
        robot: Pose2D(
            float(payload[robot]["x"]),
            float(payload[robot]["y"]),
            float(payload[robot]["yaw"]),
        )
        for robot in ROBOT_ORDER
    }


def _parse_contract(payload: Mapping[str, Any]) -> SurrogateFeasibilityContract:
    return SurrogateFeasibilityContract(
        waypoint_count=int(payload["waypoint_count"]),
        waypoint_clearance_m=float(payload["waypoint_clearance_m"]),
        target_view_radius_m=float(payload["target_view_radius_m"]),
        target_view_samples=int(payload["target_view_samples"]),
        transit_spacing_m=float(payload["transit_spacing_m"]),
        max_edge_length_m=float(payload["max_edge_length_m"]),
        service_detection_range_m=float(payload["service_detection_range_m"]),
        service_yaw_tolerance_deg=float(payload["service_yaw_tolerance_deg"]),
        minimum_heading_support_m=float(payload["minimum_heading_support_m"]),
    )


def plan_services_are_valid(
    occupancy: OccupancyMap,
    plan: SurrogateExpertPlan,
    targets: tuple[Target, ...],
    decoded_routes: Mapping[str, tuple[Any, ...]] | None,
    contract: SurrogateFeasibilityContract,
) -> bool:
    if decoded_routes is None:
        return False
    targets_by_id = {target.target_id: target for target in targets}
    observed: list[str] = []
    for robot in ROBOT_ORDER:
        plan_route = plan.routes[robot]
        decoded_route = decoded_routes[robot]
        for target_id, (viewpoint_id, support_id) in zip(
            plan_route.assigned_targets,
            plan_route.service_pairs,
        ):
            try:
                waypoint_index = plan_route.waypoint_node_ids.index(viewpoint_id)
            except ValueError:
                return False
            if (
                waypoint_index + 1 >= len(plan_route.waypoint_node_ids)
                or plan_route.waypoint_node_ids[waypoint_index + 1] != support_id
            ):
                return False
            waypoint = decoded_route[waypoint_index]
            visible = visible_targets_at_pose(
                occupancy,
                (waypoint.x, waypoint.y),
                waypoint.yaw,
                (targets_by_id[target_id],),
                detection_range_m=contract.service_detection_range_m,
                yaw_tolerance_rad=math.radians(
                    contract.service_yaw_tolerance_deg
                ),
            )
            if target_id not in visible:
                return False
            observed.append(target_id)
    return len(observed) == 7 and len(set(observed)) == 7


def _require_source_audit_match(
    scenario_record: Mapping[str, Any],
    graph: Any,
    plan: SurrogateExpertPlan,
) -> None:
    audit = scenario_record["audit"]
    if int(audit["candidate_node_count"]) != len(graph.nodes):
        raise RuntimeError(
            f"Scenario {scenario_record['scenario_id']} candidate node count drifted."
        )
    if int(audit["candidate_edge_count"]) != len(graph.edges):
        raise RuntimeError(
            f"Scenario {scenario_record['scenario_id']} candidate edge count drifted."
        )
    if not math.isclose(
        float(audit["expert_objective"]),
        plan.objective_value,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"Scenario {scenario_record['scenario_id']} expert objective drifted."
        )
