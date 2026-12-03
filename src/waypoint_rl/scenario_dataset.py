"""Deterministic same-map target generalization dataset generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .candidates import CandidateGraph, build_candidate_graph
from .domain import Pose2D, Target
from .episode import StaticJointActionValidator
from .occupancy import OccupancyMap
from .surrogate_vi import ROBOT_ORDER, solve_joint_surrogate_vi


DATASET_SCHEMA = "waypoint_rl.target_scenario_dataset"
DATASET_SCHEMA_VERSION = 1
SPLIT_ORDER = ("train", "validation", "test")


@dataclass(frozen=True)
class TargetGeneralizationConfig:
    """Sampling contract for fixed-start, randomized-target scenarios."""

    master_seed: int = 20260903
    train_count: int = 150
    validation_count: int = 20
    test_count: int = 30
    target_perturbation_radius_m: float = 0.30
    target_clearance_m: float = 0.20
    minimum_target_separation_m: float = 0.50
    minimum_start_target_separation_m: float = 0.75
    maximum_attempts_per_scenario: int = 5000
    observation_height: int = 96
    observation_width: int = 96

    def __post_init__(self) -> None:
        counts = (self.train_count, self.validation_count, self.test_count)
        if any(count < 0 for count in counts) or sum(counts) == 0:
            raise ValueError("Dataset split counts must be nonnegative and nonempty.")
        for value, name in (
            (self.target_perturbation_radius_m, "target_perturbation_radius_m"),
            (self.target_clearance_m, "target_clearance_m"),
            (self.minimum_target_separation_m, "minimum_target_separation_m"),
            (
                self.minimum_start_target_separation_m,
                "minimum_start_target_separation_m",
            ),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative.")
        if self.target_perturbation_radius_m <= 0.0:
            raise ValueError("target_perturbation_radius_m must be positive.")
        if self.maximum_attempts_per_scenario < 1:
            raise ValueError("maximum_attempts_per_scenario must be positive.")
        if self.observation_height < 1 or self.observation_width < 1:
            raise ValueError("Observation dimensions must be positive.")

    @property
    def total_count(self) -> int:
        return self.train_count + self.validation_count + self.test_count

    def split_for_index(self, index: int) -> str:
        if not 0 <= index < self.total_count:
            raise IndexError("Scenario index is outside the configured dataset.")
        if index < self.train_count:
            return "train"
        if index < self.train_count + self.validation_count:
            return "validation"
        return "test"

    def split_counts(self) -> dict[str, int]:
        return {
            "train": self.train_count,
            "validation": self.validation_count,
            "test": self.test_count,
        }


@dataclass(frozen=True)
class SurrogateFeasibilityContract:
    """Candidate-graph and fixed-action constraints used as an acceptance gate."""

    waypoint_count: int = 10
    waypoint_clearance_m: float = 0.20
    target_view_radius_m: float = 0.30
    target_view_samples: int = 8
    transit_spacing_m: float = 0.50
    max_edge_length_m: float = 0.80
    service_detection_range_m: float = 0.35
    service_yaw_tolerance_deg: float = 15.0
    minimum_heading_support_m: float = 0.25

    def __post_init__(self) -> None:
        if self.waypoint_count < 2:
            raise ValueError("waypoint_count must be at least two.")
        if self.target_view_samples < 1:
            raise ValueError("target_view_samples must be positive.")
        for value, name in (
            (self.waypoint_clearance_m, "waypoint_clearance_m"),
            (self.target_view_radius_m, "target_view_radius_m"),
            (self.transit_spacing_m, "transit_spacing_m"),
            (self.max_edge_length_m, "max_edge_length_m"),
            (self.service_detection_range_m, "service_detection_range_m"),
            (self.service_yaw_tolerance_deg, "service_yaw_tolerance_deg"),
            (self.minimum_heading_support_m, "minimum_heading_support_m"),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True)
class ScenarioAudit:
    graph_connected: bool
    candidate_node_count: int
    candidate_edge_count: int
    vi_feasible: bool
    static_action_valid: bool
    expert_objective: float
    maximum_anchor_displacement_m: float
    minimum_target_separation_m: float
    minimum_start_target_separation_m: float


@dataclass(frozen=True)
class TargetScenarioRecord:
    scenario_id: str
    split: str
    scenario_index: int
    seed_material: tuple[int, int]
    sampling_attempts: int
    targets: tuple[Target, ...]
    audit: ScenarioAudit


@dataclass(frozen=True)
class TargetScenarioDataset:
    map_reference: str
    map_sha256: str
    map_width: int
    map_height: int
    map_resolution_m: float
    fixed_starts: dict[str, Pose2D]
    anchor_targets: tuple[Target, ...]
    generator_config: TargetGeneralizationConfig
    feasibility_contract: SurrogateFeasibilityContract
    scenarios: tuple[TargetScenarioRecord, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": DATASET_SCHEMA,
            "schema_version": DATASET_SCHEMA_VERSION,
            "map": {
                "reference": self.map_reference,
                "sha256": self.map_sha256,
                "width": self.map_width,
                "height": self.map_height,
                "resolution_m": self.map_resolution_m,
            },
            "fixed_starts": {
                robot: {
                    "x": self.fixed_starts[robot].x,
                    "y": self.fixed_starts[robot].y,
                    "yaw": self.fixed_starts[robot].yaw,
                }
                for robot in ROBOT_ORDER
            },
            "anchor_targets": [_target_payload(target) for target in self.anchor_targets],
            "generator": {
                "master_seed": self.generator_config.master_seed,
                "split_counts": self.generator_config.split_counts(),
                "target_perturbation_radius_m": (
                    self.generator_config.target_perturbation_radius_m
                ),
                "target_clearance_m": self.generator_config.target_clearance_m,
                "minimum_target_separation_m": (
                    self.generator_config.minimum_target_separation_m
                ),
                "minimum_start_target_separation_m": (
                    self.generator_config.minimum_start_target_separation_m
                ),
                "maximum_attempts_per_scenario": (
                    self.generator_config.maximum_attempts_per_scenario
                ),
                "observation_size": [
                    self.generator_config.observation_height,
                    self.generator_config.observation_width,
                ],
                "sampling_distribution": (
                    "uniform_legal_observation_cell_centers_per_anchor"
                ),
                "targets_quantized_to_observation_cells": True,
                "start_randomization": False,
            },
            "feasibility_contract": {
                "waypoint_count": self.feasibility_contract.waypoint_count,
                "joint_action_dimension": (
                    len(ROBOT_ORDER) * self.feasibility_contract.waypoint_count * 2
                ),
                "waypoint_clearance_m": (
                    self.feasibility_contract.waypoint_clearance_m
                ),
                "target_view_radius_m": (
                    self.feasibility_contract.target_view_radius_m
                ),
                "target_view_samples": self.feasibility_contract.target_view_samples,
                "transit_spacing_m": self.feasibility_contract.transit_spacing_m,
                "max_edge_length_m": self.feasibility_contract.max_edge_length_m,
                "service_detection_range_m": (
                    self.feasibility_contract.service_detection_range_m
                ),
                "service_yaw_tolerance_deg": (
                    self.feasibility_contract.service_yaw_tolerance_deg
                ),
                "minimum_heading_support_m": (
                    self.feasibility_contract.minimum_heading_support_m
                ),
            },
            "scenarios": [
                {
                    "scenario_id": record.scenario_id,
                    "split": record.split,
                    "scenario_index": record.scenario_index,
                    "seed_material": list(record.seed_material),
                    "sampling_attempts": record.sampling_attempts,
                    "targets": [_target_payload(target) for target in record.targets],
                    "audit": {
                        "graph_connected": record.audit.graph_connected,
                        "candidate_node_count": record.audit.candidate_node_count,
                        "candidate_edge_count": record.audit.candidate_edge_count,
                        "vi_feasible": record.audit.vi_feasible,
                        "static_action_valid": record.audit.static_action_valid,
                        "expert_objective": record.audit.expert_objective,
                        "maximum_anchor_displacement_m": (
                            record.audit.maximum_anchor_displacement_m
                        ),
                        "minimum_target_separation_m": (
                            record.audit.minimum_target_separation_m
                        ),
                        "minimum_start_target_separation_m": (
                            record.audit.minimum_start_target_separation_m
                        ),
                    },
                }
                for record in self.scenarios
            ],
        }


def generate_target_scenario_dataset(
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    anchor_targets: Sequence[Target],
    *,
    map_reference: str,
    map_sha256: str,
    generator_config: TargetGeneralizationConfig,
    feasibility_contract: SurrogateFeasibilityContract,
) -> TargetScenarioDataset:
    """Generate fixed-start target scenarios accepted by the production VI contract."""
    _validate_fixed_inputs(starts, anchor_targets)
    ordered_starts = {robot: starts[robot] for robot in ROBOT_ORDER}
    anchors = tuple(anchor_targets)
    validator = StaticJointActionValidator(
        occupancy,
        waypoint_count=feasibility_contract.waypoint_count,
        clearance_m=feasibility_contract.waypoint_clearance_m,
    )
    target_candidates = _target_candidates_by_anchor(
        occupancy,
        anchors,
        generator_config,
    )
    records: list[TargetScenarioRecord] = []
    seen_observation_signatures: set[tuple[tuple[int, int], ...]] = set()

    for scenario_index in range(generator_config.total_count):
        seed_material = (generator_config.master_seed, scenario_index)
        rng = np.random.default_rng(np.random.SeedSequence(seed_material))
        for attempt in range(1, generator_config.maximum_attempts_per_scenario + 1):
            targets = _sample_targets(rng, anchors, target_candidates)
            if not _passes_geometric_contract(
                occupancy,
                ordered_starts,
                targets,
                generator_config,
            ):
                continue
            observation_signature = _target_observation_signature(
                occupancy,
                targets,
                generator_config,
            )
            if observation_signature in seen_observation_signatures:
                continue

            graph = _build_graph(
                occupancy,
                ordered_starts,
                targets,
                feasibility_contract,
            )
            if not _graph_is_connected(graph):
                continue
            try:
                plan = solve_joint_surrogate_vi(
                    occupancy,
                    graph,
                    targets,
                    waypoint_count=feasibility_contract.waypoint_count,
                    detection_range_m=(
                        feasibility_contract.service_detection_range_m
                    ),
                    yaw_tolerance_rad=math.radians(
                        feasibility_contract.service_yaw_tolerance_deg
                    ),
                    minimum_heading_support_m=(
                        feasibility_contract.minimum_heading_support_m
                    ),
                    route_clearance_m=(
                        feasibility_contract.waypoint_clearance_m
                    ),
                )
            except (RuntimeError, ValueError):
                continue
            static_validation = validator.validate(plan.normalized_action(occupancy))
            if not static_validation.valid:
                continue

            audit = ScenarioAudit(
                graph_connected=True,
                candidate_node_count=len(graph.nodes),
                candidate_edge_count=len(graph.edges),
                vi_feasible=True,
                static_action_valid=True,
                expert_objective=plan.objective_value,
                maximum_anchor_displacement_m=max(
                    math.hypot(target.x - anchor.x, target.y - anchor.y)
                    for target, anchor in zip(targets, anchors)
                ),
                minimum_target_separation_m=_minimum_target_separation(targets),
                minimum_start_target_separation_m=min(
                    math.hypot(target.x - pose.x, target.y - pose.y)
                    for target in targets
                    for pose in ordered_starts.values()
                ),
            )
            records.append(
                TargetScenarioRecord(
                    scenario_id=f"scenario_{scenario_index:06d}",
                    split=generator_config.split_for_index(scenario_index),
                    scenario_index=scenario_index,
                    seed_material=seed_material,
                    sampling_attempts=attempt,
                    targets=targets,
                    audit=audit,
                )
            )
            seen_observation_signatures.add(observation_signature)
            break
        else:
            raise RuntimeError(
                f"Could not generate scenario {scenario_index} after "
                f"{generator_config.maximum_attempts_per_scenario} attempts."
            )

    return TargetScenarioDataset(
        map_reference=map_reference,
        map_sha256=map_sha256,
        map_width=occupancy.width,
        map_height=occupancy.height,
        map_resolution_m=occupancy.metadata.resolution,
        fixed_starts=ordered_starts,
        anchor_targets=anchors,
        generator_config=generator_config,
        feasibility_contract=feasibility_contract,
        scenarios=tuple(records),
    )


def write_target_scenario_dataset(
    dataset: TargetScenarioDataset,
    path: str | Path,
) -> None:
    """Write the versioned JSON dataset without changing floating-point values."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dataset.to_payload(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def validate_target_scenario_dataset_payload(payload: Mapping[str, Any]) -> None:
    """Validate the cross-stage fields needed by batch expert generation."""
    if payload.get("schema") != DATASET_SCHEMA:
        raise ValueError("Unsupported target scenario dataset schema.")
    if payload.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError("Unsupported target scenario dataset schema version.")
    fixed_starts = payload.get("fixed_starts")
    if not isinstance(fixed_starts, dict) or set(fixed_starts) != set(ROBOT_ORDER):
        raise ValueError(f"fixed_starts must contain exactly {ROBOT_ORDER}.")
    generator = payload.get("generator")
    if not isinstance(generator, dict) or generator.get("start_randomization") is not False:
        raise ValueError("This dataset contract requires fixed robot starts.")
    split_counts = generator.get("split_counts")
    if not isinstance(split_counts, dict) or set(split_counts) != set(SPLIT_ORDER):
        raise ValueError(f"split_counts must contain exactly {SPLIT_ORDER}.")
    if generator.get("targets_quantized_to_observation_cells") is not True:
        raise ValueError("Targets must be observable at the stored image resolution.")
    scenarios = payload.get("scenarios")
    if not isinstance(scenarios, list):
        raise ValueError("scenarios must be a list.")
    expected_total = sum(int(split_counts[split]) for split in SPLIT_ORDER)
    if len(scenarios) != expected_total:
        raise ValueError("Scenario count does not match split_counts.")

    scenario_ids: set[str] = set()
    split_actual = {split: 0 for split in SPLIT_ORDER}
    target_sets: set[tuple[tuple[str, float, float], ...]] = set()
    for record in scenarios:
        if not isinstance(record, dict):
            raise ValueError("Each scenario record must be an object.")
        scenario_id = record.get("scenario_id")
        split = record.get("split")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("Each scenario must have a nonempty scenario_id.")
        if scenario_id in scenario_ids:
            raise ValueError(f"Duplicate scenario_id: {scenario_id}")
        if split not in split_actual:
            raise ValueError(f"Unsupported dataset split: {split}")
        scenario_ids.add(scenario_id)
        split_actual[split] += 1
        targets = record.get("targets")
        if not isinstance(targets, list) or len(targets) != 7:
            raise ValueError("Each scenario must contain exactly seven targets.")
        target_set = tuple(
            (str(item["id"]), float(item["x"]), float(item["y"]))
            for item in targets
        )
        if len({item[0] for item in target_set}) != 7:
            raise ValueError("Target IDs must be unique within each scenario.")
        if target_set in target_sets:
            raise ValueError("Duplicate target scenario detected across dataset splits.")
        target_sets.add(target_set)
        audit = record.get("audit")
        if not isinstance(audit, dict) or not all(
            audit.get(field) is True
            for field in ("graph_connected", "vi_feasible", "static_action_valid")
        ):
            raise ValueError("Every stored scenario must pass all feasibility gates.")
    if split_actual != {split: int(split_counts[split]) for split in SPLIT_ORDER}:
        raise ValueError("Actual scenario splits do not match split_counts.")


def load_target_scenario_dataset_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Target scenario dataset root must be an object.")
    validate_target_scenario_dataset_payload(payload)
    return payload


def _sample_targets(
    rng: np.random.Generator,
    anchors: tuple[Target, ...],
    candidates: tuple[tuple[tuple[float, float], ...], ...],
) -> tuple[Target, ...]:
    return tuple(
        Target(anchor.target_id, *positions[int(rng.integers(len(positions)))])
        for anchor, positions in zip(anchors, candidates)
    )


def _target_candidates_by_anchor(
    occupancy: OccupancyMap,
    anchors: tuple[Target, ...],
    config: TargetGeneralizationConfig,
) -> tuple[tuple[tuple[float, float], ...], ...]:
    if (
        occupancy.height % config.observation_height
        or occupancy.width % config.observation_width
    ):
        raise ValueError("Occupancy dimensions must divide observation dimensions.")
    row_factor = occupancy.height // config.observation_height
    col_factor = occupancy.width // config.observation_width
    result: list[tuple[tuple[float, float], ...]] = []
    for anchor in anchors:
        positions: list[tuple[float, float]] = []
        for observation_row in range(config.observation_height):
            for observation_col in range(config.observation_width):
                first = occupancy.cell_to_world(
                    observation_row * row_factor,
                    observation_col * col_factor,
                )
                last = occupancy.cell_to_world(
                    (observation_row + 1) * row_factor - 1,
                    (observation_col + 1) * col_factor - 1,
                )
                x = (first[0] + last[0]) * 0.5
                y = (first[1] + last[1]) * 0.5
                if (
                    math.hypot(x - anchor.x, y - anchor.y)
                    > config.target_perturbation_radius_m + 1e-12
                ):
                    continue
                if occupancy.is_legal(x, y, config.target_clearance_m):
                    positions.append((x, y))
        if not positions:
            raise RuntimeError(
                f"Anchor {anchor.target_id} has no legal observation-cell target."
            )
        result.append(tuple(positions))
    return tuple(result)


def _target_observation_signature(
    occupancy: OccupancyMap,
    targets: tuple[Target, ...],
    config: TargetGeneralizationConfig,
) -> tuple[tuple[int, int], ...]:
    row_factor = occupancy.height // config.observation_height
    col_factor = occupancy.width // config.observation_width
    signature: list[tuple[int, int]] = []
    for target in targets:
        cell = occupancy.world_to_cell(target.x, target.y)
        if cell is None:
            raise RuntimeError("A sampled target unexpectedly lies outside the map.")
        signature.append((cell[0] // row_factor, cell[1] // col_factor))
    # The target channel is an unordered binary set, so identity/order must not
    # make two otherwise identical policy observations look unique here.
    return tuple(sorted(signature))


def _passes_geometric_contract(
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    targets: tuple[Target, ...],
    config: TargetGeneralizationConfig,
) -> bool:
    if not all(
        occupancy.is_legal(target.x, target.y, config.target_clearance_m)
        for target in targets
    ):
        return False
    if _minimum_target_separation(targets) < config.minimum_target_separation_m:
        return False
    return all(
        math.hypot(target.x - pose.x, target.y - pose.y)
        >= config.minimum_start_target_separation_m
        for target in targets
        for pose in starts.values()
    )


def _minimum_target_separation(targets: Sequence[Target]) -> float:
    if len(targets) < 2:
        return math.inf
    return min(
        math.hypot(first.x - second.x, first.y - second.y)
        for index, first in enumerate(targets)
        for second in targets[index + 1 :]
    )


def _build_graph(
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    targets: tuple[Target, ...],
    contract: SurrogateFeasibilityContract,
) -> CandidateGraph:
    return build_candidate_graph(
        occupancy,
        tuple((robot, starts[robot]) for robot in ROBOT_ORDER),
        targets,
        clearance_m=contract.waypoint_clearance_m,
        target_view_radius_m=contract.target_view_radius_m,
        target_view_samples=contract.target_view_samples,
        transit_spacing_m=contract.transit_spacing_m,
        max_edge_length_m=contract.max_edge_length_m,
    )


def _graph_is_connected(graph: CandidateGraph) -> bool:
    if not graph.nodes:
        return False
    adjacency = {node.node_id: set() for node in graph.nodes}
    for edge in graph.edges:
        adjacency[edge.source].add(edge.destination)
        adjacency[edge.destination].add(edge.source)
    visited: set[int] = set()
    pending = [graph.nodes[0].node_id]
    while pending:
        node_id = pending.pop()
        if node_id in visited:
            continue
        visited.add(node_id)
        pending.extend(adjacency[node_id] - visited)
    return len(visited) == len(graph.nodes)


def _target_payload(target: Target) -> dict[str, str | float]:
    return {"id": target.target_id, "x": target.x, "y": target.y}


def _validate_fixed_inputs(
    starts: Mapping[str, Pose2D],
    anchor_targets: Sequence[Target],
) -> None:
    if set(starts) != set(ROBOT_ORDER):
        raise ValueError(f"starts must contain exactly {ROBOT_ORDER}.")
    target_ids = tuple(target.target_id for target in anchor_targets)
    if len(target_ids) != 7 or len(set(target_ids)) != 7:
        raise ValueError("Exactly seven uniquely identified anchor targets are required.")
