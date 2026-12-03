"""ROS-independent state for centralized target observation and deletion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Mapping, Sequence

from .execution_state import ROBOT_NAMES


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    x: float
    y: float
    entity_name: str


@dataclass(frozen=True)
class TargetClaim:
    target_id: str
    robot: str
    hold_started_at_s: float
    claimed_at_s: float


@dataclass(frozen=True)
class TargetDeletion:
    target_id: str
    robot: str
    claimed_at_s: float
    deleted_at_s: float


class TargetPhase(str, Enum):
    ACTIVE = "active"
    PENDING_DELETE = "pending_delete"
    DELETED = "deleted"
    FAILED = "failed"


class CentralTargetRegistry:
    """Reserve each target once, then commit it after Gazebo deletion succeeds."""

    def __init__(
        self,
        targets: Sequence[TargetSpec],
        *,
        hold_s: float,
        robots: Sequence[str] = ROBOT_NAMES,
    ) -> None:
        if not targets:
            raise ValueError("At least one target is required.")
        if not math.isfinite(hold_s) or hold_s < 0.0:
            raise ValueError("hold_s must be finite and nonnegative.")
        if not robots or len(set(robots)) != len(robots):
            raise ValueError("Robot names must be nonempty and unique.")

        target_ids = [target.target_id for target in targets]
        entity_names = [target.entity_name for target in targets]
        if any(not value for value in target_ids + entity_names):
            raise ValueError("Target IDs and entity names must not be empty.")
        if len(set(target_ids)) != len(target_ids):
            raise ValueError("Target IDs must be unique.")
        if len(set(entity_names)) != len(entity_names):
            raise ValueError("Gazebo entity names must be unique.")
        for target in targets:
            if not all(math.isfinite(value) for value in (target.x, target.y)):
                raise ValueError(f"Target {target.target_id} has a non-finite position.")

        self.targets = tuple(targets)
        self.hold_s = hold_s
        self.robots = tuple(robots)
        self.phases = {target.target_id: TargetPhase.ACTIVE for target in targets}
        self._hold_starts = {
            (robot, target.target_id): None
            for robot in self.robots
            for target in self.targets
        }
        self._pending_claims: dict[str, TargetClaim] = {}
        self.deletions: list[TargetDeletion] = []
        self.failure_reason: str | None = None
        self._last_observation_time_s: float | None = None

    def observe(
        self,
        now_s: float,
        visible_by_robot: Mapping[str, Iterable[str]],
    ) -> tuple[TargetClaim, ...]:
        """Update continuous-hold timers and reserve at most one claim per target."""
        self._validate_time(now_s)
        if set(visible_by_robot) != set(self.robots):
            raise ValueError(f"Visibility must contain exactly {self.robots}.")
        visible = {robot: frozenset(values) for robot, values in visible_by_robot.items()}
        known_ids = {target.target_id for target in self.targets}
        unknown_ids = set().union(*visible.values()) - known_ids
        if unknown_ids:
            raise ValueError(f"Unknown target IDs in visibility: {sorted(unknown_ids)}")
        if self.failure_reason is not None:
            return ()

        for target in self.targets:
            target_id = target.target_id
            if self.phases[target_id] is not TargetPhase.ACTIVE:
                continue
            for robot in self.robots:
                key = (robot, target_id)
                if target_id not in visible[robot]:
                    self._hold_starts[key] = None
                elif self._hold_starts[key] is None:
                    self._hold_starts[key] = now_s

        claims: list[TargetClaim] = []
        for target in self.targets:
            target_id = target.target_id
            if self.phases[target_id] is not TargetPhase.ACTIVE:
                continue
            eligible = [
                robot
                for robot in self.robots
                if (
                    (start := self._hold_starts[(robot, target_id)]) is not None
                    and now_s - start + 1e-9 >= self.hold_s
                )
            ]
            if not eligible:
                continue
            winner = eligible[0]
            start = self._hold_starts[(winner, target_id)]
            assert start is not None
            claim = TargetClaim(target_id, winner, start, now_s)
            self.phases[target_id] = TargetPhase.PENDING_DELETE
            self._pending_claims[target_id] = claim
            for robot in self.robots:
                self._hold_starts[(robot, target_id)] = None
            claims.append(claim)
        return tuple(claims)

    def confirm_deleted(self, target_id: str, now_s: float) -> TargetDeletion:
        """Commit one target only after the Gazebo delete service succeeds."""
        self._validate_time(now_s, update_observation_time=False)
        if self.phases.get(target_id) is not TargetPhase.PENDING_DELETE:
            raise RuntimeError(f"Target {target_id} is not pending deletion.")
        claim = self._pending_claims.pop(target_id)
        deletion = TargetDeletion(
            target_id,
            claim.robot,
            claim.claimed_at_s,
            now_s,
        )
        self.phases[target_id] = TargetPhase.DELETED
        self.deletions.append(deletion)
        return deletion

    def reject_deletion(self, target_id: str, reason: str) -> None:
        """Fail the registry transaction without awarding the target."""
        if self.phases.get(target_id) is not TargetPhase.PENDING_DELETE:
            raise RuntimeError(f"Target {target_id} is not pending deletion.")
        if not reason:
            raise ValueError("Deletion failure reason must not be empty.")
        self.phases[target_id] = TargetPhase.FAILED
        self.failure_reason = f"{target_id}: {reason}"

    @property
    def deleted_count(self) -> int:
        return len(self.deletions)

    @property
    def completed(self) -> bool:
        return self.deleted_count == len(self.targets) and self.failure_reason is None

    def active_targets(self) -> tuple[TargetSpec, ...]:
        return tuple(
            target
            for target in self.targets
            if self.phases[target.target_id] is TargetPhase.ACTIVE
        )

    def pending_targets(self) -> tuple[TargetSpec, ...]:
        return tuple(
            target
            for target in self.targets
            if self.phases[target.target_id] is TargetPhase.PENDING_DELETE
        )

    def hold_elapsed_s(self, robot: str, target_id: str, now_s: float) -> float:
        """Return the current uninterrupted visibility duration for diagnostics."""
        self._validate_time(now_s, update_observation_time=False)
        if robot not in self.robots:
            raise ValueError(f"Unknown robot: {robot}")
        if target_id not in self.phases:
            raise ValueError(f"Unknown target: {target_id}")
        start = self._hold_starts[(robot, target_id)]
        return 0.0 if start is None else max(0.0, now_s - start)

    def _validate_time(
        self,
        now_s: float,
        *,
        update_observation_time: bool = True,
    ) -> None:
        if not math.isfinite(now_s) or now_s < 0.0:
            raise ValueError("Simulation time must be finite and nonnegative.")
        if (
            self._last_observation_time_s is not None
            and now_s + 1e-9 < self._last_observation_time_s
        ):
            raise ValueError("Simulation time must not move backwards.")
        if update_observation_time:
            self._last_observation_time_s = now_s
