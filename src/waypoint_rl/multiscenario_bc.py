"""Supervised data and offline gates for multi-scenario behavior cloning."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import math
from typing import Any, Mapping

import numpy as np

from .candidates import visible_targets_at_pose
from .domain import Pose2D, Target
from .episode import StaticJointActionValidator
from .expert_dataset import validate_vi_expert_dataset_payload
from .observation import build_target_generalization_observation
from .occupancy import OccupancyMap
from .scenario_dataset import SPLIT_ORDER
from .surrogate_vi import ROBOT_ORDER


@dataclass(frozen=True)
class BCSupervisedSplit:
    name: str
    scenario_ids: tuple[str, ...]
    images: np.ndarray
    start_yaws: np.ndarray
    target_coordinates: np.ndarray
    actions: np.ndarray
    expert_records: tuple[dict[str, Any], ...]

    def __len__(self) -> int:
        return len(self.scenario_ids)


@dataclass(frozen=True)
class ServiceActionSlot:
    robot: str
    robot_index: int
    target_id: str
    target_index: int
    viewpoint_index: int
    support_index: int


@dataclass(frozen=True)
class BCOfflineMetrics:
    sample_count: int
    mse: float
    mean_absolute_error: float
    maximum_absolute_error: float
    static_valid_count: int
    expert_pair_preserved_count: int
    task_service_valid_count: int
    serviceable_target_count: int
    serviceable_target_counts: dict[str, int]
    static_invalid_diagnostics: dict[str, int]

    @property
    def static_valid_rate(self) -> float:
        return self.static_valid_count / self.sample_count

    @property
    def expert_pair_preserved_rate(self) -> float:
        return self.expert_pair_preserved_count / self.sample_count

    @property
    def task_service_valid_rate(self) -> float:
        return self.task_service_valid_count / self.sample_count

    @property
    def mean_target_service_rate(self) -> float:
        return self.serviceable_target_count / (self.sample_count * 7)

    @property
    def service_valid_count(self) -> int:
        """Backward-compatible alias for the former expert-index metric."""
        return self.expert_pair_preserved_count

    @property
    def service_valid_rate(self) -> float:
        """Backward-compatible alias for the former expert-index metric."""
        return self.expert_pair_preserved_rate

    def to_payload(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "mse": self.mse,
            "mean_absolute_error": self.mean_absolute_error,
            "maximum_absolute_error": self.maximum_absolute_error,
            "static_valid_count": self.static_valid_count,
            "static_valid_rate": self.static_valid_rate,
            "expert_pair_preserved_count": self.expert_pair_preserved_count,
            "expert_pair_preserved_rate": self.expert_pair_preserved_rate,
            "task_service_valid_count": self.task_service_valid_count,
            "task_service_valid_rate": self.task_service_valid_rate,
            "serviceable_target_count": self.serviceable_target_count,
            "mean_target_service_rate": self.mean_target_service_rate,
            "serviceable_target_counts": self.serviceable_target_counts,
            "static_invalid_diagnostics": self.static_invalid_diagnostics,
            "legacy_service_valid_count": self.service_valid_count,
            "legacy_service_valid_rate": self.service_valid_rate,
        }


def build_bc_supervised_splits(
    expert_dataset: Mapping[str, Any],
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    *,
    output_height: int = 96,
    output_width: int = 96,
) -> dict[str, BCSupervisedSplit]:
    """Rebuild policy observations and preserve the frozen dataset splits."""
    validate_vi_expert_dataset_payload(expert_dataset)
    expected_starts = {
        robot: {
            "x": starts[robot].x,
            "y": starts[robot].y,
            "yaw": starts[robot].yaw,
        }
        for robot in ROBOT_ORDER
    }
    if expert_dataset["fixed_starts"] != expected_starts:
        raise ValueError("Expert dataset starts do not match the supplied starts.")

    grouped: dict[str, list[dict[str, Any]]] = {
        split: [] for split in SPLIT_ORDER
    }
    for record in expert_dataset["experts"]:
        grouped[str(record["split"])].append(record)

    result: dict[str, BCSupervisedSplit] = {}
    for split in SPLIT_ORDER:
        records = tuple(grouped[split])
        observations = []
        actions = []
        for record in records:
            targets = _record_targets(record)
            observations.append(
                build_target_generalization_observation(
                    occupancy,
                    starts,
                    targets,
                    output_height=output_height,
                    output_width=output_width,
                )
            )
            actions.append(np.asarray(record["normalized_action"], dtype=np.float32))
        result[split] = BCSupervisedSplit(
            name=split,
            scenario_ids=tuple(str(record["scenario_id"]) for record in records),
            images=np.stack([item["image"] for item in observations]),
            start_yaws=np.stack([item["start_yaw"] for item in observations]),
            target_coordinates=np.stack(
                [item["target_coords"] for item in observations]
            ),
            actions=np.stack(actions),
            expert_records=records,
        )
    return result


def evaluate_bc_actions(
    split: BCSupervisedSplit,
    predicted_actions: np.ndarray,
    occupancy: OccupancyMap,
    *,
    waypoint_count: int,
    waypoint_clearance_m: float,
    service_detection_range_m: float,
    service_yaw_tolerance_deg: float,
) -> BCOfflineMetrics:
    """Measure regression error plus production static and service validity."""
    predictions = np.asarray(predicted_actions, dtype=np.float32)
    if predictions.shape != split.actions.shape:
        raise ValueError(
            f"Expected predictions with shape {split.actions.shape}, "
            f"received {predictions.shape}."
        )
    if len(split) == 0:
        raise ValueError("Cannot evaluate an empty BC split.")
    predictions = np.clip(predictions, -1.0, 1.0)
    differences = predictions - split.actions
    validator = StaticJointActionValidator(
        occupancy,
        waypoint_count=waypoint_count,
        clearance_m=waypoint_clearance_m,
    )
    static_valid_count = 0
    expert_pair_preserved_count = 0
    task_service_valid_count = 0
    serviceable_target_count = 0
    serviceable_target_counts: Counter[str] = Counter()
    static_invalid_diagnostics: Counter[str] = Counter()
    for prediction, record in zip(predictions, split.expert_records):
        validation = validator.validate(prediction)
        if not validation.valid:
            static_invalid_diagnostics[str(validation.diagnostic)] += 1
            continue
        static_valid_count += 1
        targets = _record_targets(record)
        serviceable_targets = _serviceable_target_ids(
            validation.routes,
            targets,
            occupancy,
            detection_range_m=service_detection_range_m,
            yaw_tolerance_rad=math.radians(service_yaw_tolerance_deg),
        )
        serviceable_target_count += len(serviceable_targets)
        serviceable_target_counts.update(serviceable_targets)
        if serviceable_targets == {target.target_id for target in targets}:
            task_service_valid_count += 1
        if _prediction_preserves_expert_pairs(
            validation.routes,
            record,
            occupancy,
            detection_range_m=service_detection_range_m,
            yaw_tolerance_rad=math.radians(service_yaw_tolerance_deg),
        ):
            expert_pair_preserved_count += 1
    return BCOfflineMetrics(
        sample_count=len(split),
        mse=float(np.mean(np.square(differences))),
        mean_absolute_error=float(np.mean(np.abs(differences))),
        maximum_absolute_error=float(np.max(np.abs(differences))),
        static_valid_count=static_valid_count,
        expert_pair_preserved_count=expert_pair_preserved_count,
        task_service_valid_count=task_service_valid_count,
        serviceable_target_count=serviceable_target_count,
        serviceable_target_counts={
            target_id: serviceable_target_counts[target_id]
            for target_id in sorted(serviceable_target_counts)
        },
        static_invalid_diagnostics=dict(static_invalid_diagnostics.most_common()),
    )


def task_services_are_valid(
    decoded_routes: Mapping[str, tuple[Any, ...]] | None,
    targets: tuple[Target, ...],
    occupancy: OccupancyMap,
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> bool:
    """Check whether any route waypoints can conservatively service all targets."""
    target_ids = {target.target_id for target in targets}
    if len(target_ids) != len(targets):
        raise ValueError("Targets must have unique IDs.")
    return _serviceable_target_ids(
        decoded_routes,
        targets,
        occupancy,
        detection_range_m=detection_range_m,
        yaw_tolerance_rad=yaw_tolerance_rad,
    ) == target_ids


def _serviceable_target_ids(
    decoded_routes: Mapping[str, tuple[Any, ...]] | None,
    targets: tuple[Target, ...],
    occupancy: OccupancyMap,
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> set[str]:
    if decoded_routes is None or set(decoded_routes) != set(ROBOT_ORDER):
        return set()
    observed: set[str] = set()
    for robot in ROBOT_ORDER:
        for waypoint in decoded_routes[robot]:
            observed.update(
                visible_targets_at_pose(
                    occupancy,
                    (waypoint.x, waypoint.y),
                    waypoint.yaw,
                    targets,
                    detection_range_m=detection_range_m,
                    yaw_tolerance_rad=yaw_tolerance_rad,
                )
            )
    return observed


def build_service_action_weights(
    expert_records: tuple[dict[str, Any], ...],
    *,
    waypoint_count: int,
    service_weight: float,
) -> tuple[np.ndarray, dict[str, tuple[int, ...]]]:
    """Weight fixed service viewpoint/support slots without using target values."""
    if waypoint_count < 2 or service_weight < 1.0:
        raise ValueError("Invalid waypoint count or service weight.")
    slots = build_service_action_slots(expert_records)
    expected_indices = {
        robot: tuple(
            sorted(
                {
                    index
                    for slot in slots
                    if slot.robot == robot
                    for index in (slot.viewpoint_index, slot.support_index)
                }
            )
        )
        for robot in ROBOT_ORDER
    }
    weights = np.ones(len(ROBOT_ORDER) * waypoint_count * 2, dtype=np.float32)
    for robot_index, robot in enumerate(ROBOT_ORDER):
        for waypoint_index in expected_indices[robot]:
            if waypoint_index >= waypoint_count:
                raise ValueError("Service slot exceeds the fixed waypoint count.")
            coordinate_offset = (robot_index * waypoint_count + waypoint_index) * 2
            weights[coordinate_offset : coordinate_offset + 2] = service_weight
    weights /= float(np.mean(weights))
    return weights, expected_indices


def build_service_action_slots(
    expert_records: tuple[dict[str, Any], ...],
) -> tuple[ServiceActionSlot, ...]:
    """Extract one fixed target-to-viewpoint/support mapping from canonical labels."""
    if not expert_records:
        raise ValueError("At least one expert record is required.")
    expected_slots: tuple[ServiceActionSlot, ...] | None = None
    for record in expert_records:
        record_slots: list[ServiceActionSlot] = []
        for robot_index, robot in enumerate(ROBOT_ORDER):
            route = record["routes"][robot]
            node_ids = route["waypoint_node_ids"]
            for target_id, pair in zip(
                route["assigned_targets"],
                route["service_pairs"],
            ):
                viewpoint_id, support_id = pair
                try:
                    viewpoint_index = node_ids.index(viewpoint_id)
                except ValueError as error:
                    raise ValueError("Service viewpoint is absent from its route.") from error
                support_index = viewpoint_index + 1
                if (
                    support_index >= len(node_ids)
                    or node_ids[support_index] != support_id
                ):
                    raise ValueError(
                        "Every service support must immediately follow its viewpoint."
                    )
                target_name = str(target_id)
                if target_name not in {f"T{index}" for index in range(1, 8)}:
                    raise ValueError("Canonical target IDs must be T1 through T7.")
                record_slots.append(
                    ServiceActionSlot(
                        robot=robot,
                        robot_index=robot_index,
                        target_id=target_name,
                        target_index=int(target_name[1:]) - 1,
                        viewpoint_index=viewpoint_index,
                        support_index=support_index,
                    )
                )
        current_slots = tuple(record_slots)
        if expected_slots is None:
            expected_slots = current_slots
        elif current_slots != expected_slots:
            raise ValueError("Expert service slots are not semantically aligned.")
    assert expected_slots is not None
    if len(expected_slots) != 7:
        raise ValueError("Canonical labels must contain exactly seven service slots.")
    return expected_slots


def _prediction_preserves_expert_pairs(
    decoded_routes: Mapping[str, tuple[Any, ...]] | None,
    record: Mapping[str, Any],
    occupancy: OccupancyMap,
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> bool:
    if decoded_routes is None:
        return False
    targets_by_id = {
        target.target_id: target for target in _record_targets(record)
    }
    observed: list[str] = []
    for robot in ROBOT_ORDER:
        route_metadata = record["routes"][robot]
        node_ids = route_metadata["waypoint_node_ids"]
        for target_id, pair in zip(
            route_metadata["assigned_targets"],
            route_metadata["service_pairs"],
        ):
            viewpoint_id, support_id = pair
            try:
                waypoint_index = node_ids.index(viewpoint_id)
            except ValueError:
                return False
            if (
                waypoint_index + 1 >= len(node_ids)
                or node_ids[waypoint_index + 1] != support_id
            ):
                return False
            waypoint = decoded_routes[robot][waypoint_index]
            visible = visible_targets_at_pose(
                occupancy,
                (waypoint.x, waypoint.y),
                waypoint.yaw,
                (targets_by_id[str(target_id)],),
                detection_range_m=detection_range_m,
                yaw_tolerance_rad=yaw_tolerance_rad,
            )
            if target_id not in visible:
                return False
            observed.append(str(target_id))
    return len(observed) == 7 and len(set(observed)) == 7


def _record_targets(record: Mapping[str, Any]) -> tuple[Target, ...]:
    return tuple(
        Target(str(item["id"]), float(item["x"]), float(item["y"]))
        for item in record["targets"]
    )
