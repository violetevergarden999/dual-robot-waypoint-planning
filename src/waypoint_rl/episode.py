"""Terminal contracts for the one-decision macro-action episode."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .actions import decode_joint_action, route_with_yaws
from .domain import FailureReason, Waypoint
from .occupancy import OccupancyMap
from .reward import EpisodeMetrics, RewardWeights, calculate_terminal_reward


ROBOT_ORDER = ("robot1", "robot2")


class EpisodeOutcome(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    FAILURE = "failure"


@dataclass(frozen=True)
class ActionValidationResult:
    routes: dict[str, tuple[Waypoint, ...]] | None
    invalid_robot: str | None = None
    invalid_waypoint_index: int | None = None
    diagnostic: str | None = None

    @property
    def valid(self) -> bool:
        return self.routes is not None


@dataclass(frozen=True)
class BackendEpisodeResult:
    metrics: EpisodeMetrics
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TerminalTransition:
    reward: float
    terminated: bool
    truncated: bool
    outcome: EpisodeOutcome
    info: dict[str, Any]


class StaticJointActionValidator:
    """Decode and reject illegal waypoint centers before calling Nav2."""

    def __init__(
        self,
        occupancy: OccupancyMap,
        *,
        waypoint_count: int = 10,
        clearance_m: float = 0.20,
    ) -> None:
        if waypoint_count < 2:
            raise ValueError("waypoint_count must be at least two.")
        if clearance_m < 0.0:
            raise ValueError("clearance_m must be nonnegative.")
        self.occupancy = occupancy
        self.waypoint_count = waypoint_count
        self.clearance_m = clearance_m
        self._clearance_radius_cells = math.ceil(
            clearance_m / occupancy.metadata.resolution
        )
        self._unsafe_mask = occupancy.unsafe_mask(clearance_m)

    def validate(self, action: Sequence[float] | np.ndarray) -> ActionValidationResult:
        try:
            decoded = decode_joint_action(
                action,
                robot_count=len(ROBOT_ORDER),
                waypoint_count=self.waypoint_count,
                minimum_x=self.occupancy.minimum_x,
                maximum_x=self.occupancy.maximum_x,
                minimum_y=self.occupancy.minimum_y,
                maximum_y=self.occupancy.maximum_y,
            )
        except ValueError as error:
            return ActionValidationResult(None, diagnostic=str(error))

        routes: dict[str, tuple[Waypoint, ...]] = {}
        for robot, points in zip(ROBOT_ORDER, decoded):
            for index, point in enumerate(points):
                cell = self.occupancy.world_to_cell(point[0], point[1])
                radius = self._clearance_radius_cells
                legal = cell is not None
                if cell is not None:
                    row, col = cell
                    legal = (
                        row >= radius
                        and col >= radius
                        and row < self.occupancy.height - radius
                        and col < self.occupancy.width - radius
                        and not bool(self._unsafe_mask[row, col])
                    )
                if not legal:
                    return ActionValidationResult(
                        None,
                        invalid_robot=robot,
                        invalid_waypoint_index=index,
                        diagnostic="waypoint_outside_clearance_legal_free_space",
                    )
            try:
                routes[robot] = tuple(route_with_yaws(points))
            except ValueError as error:
                return ActionValidationResult(
                    None,
                    invalid_robot=robot,
                    diagnostic=str(error),
                )
        return ActionValidationResult(routes)


def terminal_transition(
    metrics: EpisodeMetrics,
    *,
    weights: RewardWeights = RewardWeights(),
    extra_info: Mapping[str, Any] | None = None,
) -> TerminalTransition:
    """Map exactly one terminal cause to Gymnasium termination flags."""
    cause_count = sum(
        (
            int(metrics.completed),
            int(metrics.timed_out),
            int(metrics.failure_reason is not None),
        )
    )
    if cause_count != 1:
        raise ValueError("Episode metrics must contain exactly one terminal cause.")
    if metrics.completed:
        outcome = EpisodeOutcome.SUCCESS
        terminated, truncated = True, False
    elif metrics.timed_out:
        outcome = EpisodeOutcome.TIMEOUT
        terminated, truncated = False, True
    else:
        outcome = EpisodeOutcome.FAILURE
        terminated, truncated = True, False

    info = dict(extra_info or {})
    info.update(
        {
            "outcome": outcome.value,
            "target_count": metrics.target_count,
            "total_target_count": metrics.total_target_count,
            "failure_reason": (
                None
                if metrics.failure_reason is None
                else metrics.failure_reason.value
            ),
        }
    )
    return TerminalTransition(
        calculate_terminal_reward(metrics, weights),
        terminated,
        truncated,
        outcome,
        info,
    )


def invalid_action_metrics(total_target_count: int) -> EpisodeMetrics:
    """Create the common terminal failure used for any static-invalid action."""
    return EpisodeMetrics(
        target_count=0,
        total_target_count=total_target_count,
        completed=False,
        timed_out=False,
        normalized_time=0.0,
        normalized_length=0.0,
        normalized_clearance_penalty=0.0,
        normalized_smoothness=0.0,
        failure_reason=FailureReason.INVALID_WAYPOINT,
    )
