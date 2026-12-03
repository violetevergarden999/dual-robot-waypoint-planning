"""Single-decision terminal reward aggregation."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import FailureReason


@dataclass(frozen=True)
class RewardWeights:
    target: float = 1.0
    completion_bonus: float = 3.0
    remaining_target_timeout: float = -1.0
    failure: float = -10.0
    normalized_time: float = -1.0
    normalized_length: float = -0.5
    normalized_clearance: float = -1.0
    normalized_smoothness: float = -0.25


@dataclass(frozen=True)
class EpisodeMetrics:
    target_count: int
    total_target_count: int
    completed: bool
    timed_out: bool
    normalized_time: float
    normalized_length: float
    normalized_clearance_penalty: float
    normalized_smoothness: float
    failure_reason: FailureReason | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.target_count <= self.total_target_count:
            raise ValueError("target_count must be inside the configured target range.")
        for value in (
            self.normalized_time,
            self.normalized_length,
            self.normalized_clearance_penalty,
            self.normalized_smoothness,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("Normalized metrics must be inside [0, 1].")
        if self.completed and self.target_count != self.total_target_count:
            raise ValueError("A completed episode must have removed every target.")


def calculate_terminal_reward(
    metrics: EpisodeMetrics,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Aggregate one scalar reward; all failure reasons share one coefficient."""
    reward = weights.target * metrics.target_count
    if metrics.completed:
        reward += weights.completion_bonus
    if metrics.timed_out:
        remaining = metrics.total_target_count - metrics.target_count
        reward += weights.remaining_target_timeout * remaining
    if metrics.failure_reason is not None:
        reward += weights.failure
    reward += weights.normalized_time * metrics.normalized_time
    reward += weights.normalized_length * metrics.normalized_length
    reward += weights.normalized_clearance * metrics.normalized_clearance_penalty
    reward += weights.normalized_smoothness * metrics.normalized_smoothness
    return float(reward)

