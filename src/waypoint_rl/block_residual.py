"""Semantic low-dimensional residual actions for fixed-scene route refinement."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Sequence

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .expert import ExpertArtifact, ROBOT_ORDER


@dataclass(frozen=True)
class SemanticRouteBlock:
    name: str
    robot: str
    target_id: str
    waypoint_indices: tuple[int, ...]
    action_indices: tuple[int, ...]
    service_viewpoint_index: int
    service_support_index: int


def build_semantic_route_blocks(
    expert: ExpertArtifact,
) -> tuple[SemanticRouteBlock, ...]:
    """Partition each executed route prefix into target-ending semantic legs."""
    waypoint_count = len(expert.routes[ROBOT_ORDER[0]])
    blocks: list[SemanticRouteBlock] = []
    for robot_index, robot in enumerate(ROBOT_ORDER):
        if len(expert.routes[robot]) != waypoint_count:
            raise ValueError("Expert routes must have the same waypoint count.")
        previous_support_index = -1
        for target_id, viewpoint_index in zip(
            expert.assigned_targets[robot],
            expert.service_waypoint_indices[robot],
        ):
            support_index = viewpoint_index + 1
            if viewpoint_index <= previous_support_index or support_index >= waypoint_count:
                raise ValueError("Expert service pairs must be ordered and adjacent.")
            waypoint_indices = tuple(
                range(previous_support_index + 1, support_index + 1)
            )
            action_indices = tuple(
                robot_index * waypoint_count * 2 + waypoint_index * 2 + axis
                for waypoint_index in waypoint_indices
                for axis in (0, 1)
            )
            blocks.append(
                SemanticRouteBlock(
                    name=f"{robot}_{target_id}_leg",
                    robot=robot,
                    target_id=target_id,
                    waypoint_indices=waypoint_indices,
                    action_indices=action_indices,
                    service_viewpoint_index=viewpoint_index,
                    service_support_index=support_index,
                )
            )
            previous_support_index = support_index
    if not blocks or len({index for block in blocks for index in block.action_indices}) != sum(
        len(block.action_indices) for block in blocks
    ):
        raise ValueError("Semantic route blocks must be nonempty and disjoint.")
    return tuple(blocks)


def freeze_skipped_support_coordinates(
    blocks: Sequence[SemanticRouteBlock],
    skip_rules: Mapping[tuple[str, int], str],
) -> tuple[tuple[SemanticRouteBlock, ...], tuple[int, ...]]:
    """Remove executor-skipped support coordinates from PPO action blocks.

    A service viewpoint yaw is derived from the following support waypoint.
    Keeping the support coordinates at their BC values therefore preserves the
    offline service-heading contract while the executor may omit that waypoint
    after the corresponding target deletion has committed.
    """
    if not skip_rules:
        return tuple(blocks), ()

    remaining_rules = dict(skip_rules)
    frozen_action_indices: list[int] = []
    updated_blocks: list[SemanticRouteBlock] = []
    for block in blocks:
        key = (block.robot, block.service_support_index)
        target_id = remaining_rules.get(key)
        if target_id is None:
            updated_blocks.append(block)
            continue
        if target_id != block.target_id:
            raise ValueError(
                f"Skip rule {key} targets {target_id}, but the semantic block "
                f"terminates at {block.target_id}."
            )
        try:
            local_index = block.waypoint_indices.index(
                block.service_support_index
            )
        except ValueError as error:
            raise ValueError(
                f"Block {block.name} does not contain its service support."
            ) from error
        pair_start = local_index * 2
        frozen_pair = block.action_indices[pair_start : pair_start + 2]
        if len(frozen_pair) != 2:
            raise ValueError(
                f"Block {block.name} does not expose two support coordinates."
            )
        trainable_indices = tuple(
            index for index in block.action_indices if index not in frozen_pair
        )
        if not trainable_indices:
            raise ValueError(
                f"Freezing {block.name} support leaves no trainable dimensions."
            )
        updated_blocks.append(
            replace(block, action_indices=trainable_indices)
        )
        frozen_action_indices.extend(frozen_pair)
        del remaining_rules[key]

    if remaining_rules:
        raise ValueError(
            "Skip rules do not match service-support blocks: "
            f"{sorted(remaining_rules.items())}"
        )
    return tuple(updated_blocks), tuple(sorted(frozen_action_indices))


@dataclass(frozen=True)
class BlockResidualTransform:
    base_action: np.ndarray
    block: SemanticRouteBlock
    residual_scale: float

    def __post_init__(self) -> None:
        base = np.asarray(self.base_action, dtype=np.float32).reshape(-1)
        if base.shape != (40,) or not np.all(np.isfinite(base)):
            raise ValueError("base_action must be a finite 40-D vector.")
        if np.any(base < -1.0) or np.any(base > 1.0):
            raise ValueError("base_action must lie inside [-1, 1].")
        if not math.isfinite(self.residual_scale) or self.residual_scale <= 0.0:
            raise ValueError("residual_scale must be finite and positive.")
        if not self.block.action_indices:
            raise ValueError("A block must contain at least one action dimension.")
        if min(self.block.action_indices) < 0 or max(self.block.action_indices) >= 40:
            raise ValueError("Block action indices are outside the 40-D contract.")
        object.__setattr__(self, "base_action", base.copy())

    @property
    def action_dimension(self) -> int:
        return len(self.block.action_indices)

    def apply(self, residual_action: np.ndarray) -> np.ndarray:
        residual = np.asarray(residual_action, dtype=np.float32).reshape(-1)
        if residual.shape != (self.action_dimension,):
            raise ValueError(
                f"Expected residual shape ({self.action_dimension},), "
                f"received {residual.shape}."
            )
        if not np.all(np.isfinite(residual)) or np.any(residual < -1.0) or np.any(
            residual > 1.0
        ):
            raise ValueError("Residual action must be finite and inside [-1, 1].")
        result = self.base_action.copy()
        indices = np.asarray(self.block.action_indices, dtype=np.int64)
        result[indices] = np.clip(
            result[indices] + self.residual_scale * residual,
            -1.0,
            1.0,
        )
        return result

    def to_payload(self) -> dict[str, object]:
        return {
            "type": "semantic_block_bounded_residual",
            "base_action": self.base_action.tolist(),
            "residual_scale": self.residual_scale,
            "block": {
                "name": self.block.name,
                "robot": self.block.robot,
                "target_id": self.block.target_id,
                "waypoint_indices": self.block.waypoint_indices,
                "action_indices": self.block.action_indices,
                "service_viewpoint_index": self.block.service_viewpoint_index,
                "service_support_index": self.block.service_support_index,
            },
        }


class BlockResidualWaypointEnv(gym.ActionWrapper):
    """Expose only one semantic block while executing a full absolute action."""

    def __init__(self, env: gym.Env, transform: BlockResidualTransform) -> None:
        super().__init__(env)
        self.transform = transform
        self.action_space = spaces.Box(
            -1.0,
            1.0,
            shape=(transform.action_dimension,),
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        return self.transform.apply(action)

    def step(self, action: np.ndarray):
        residual = np.asarray(action, dtype=np.float32).reshape(-1)
        absolute = self.action(residual)
        observation, reward, terminated, truncated, info = self.env.step(absolute)
        info = dict(info)
        info.update(
            {
                "active_block": self.transform.block.name,
                "residual_action": residual.tolist(),
                "absolute_action": absolute.tolist(),
                "residual_scale": self.transform.residual_scale,
            }
        )
        return observation, reward, terminated, truncated, info


def order_blocks_from_execution_audit(
    blocks: Sequence[SemanticRouteBlock],
    audit: Mapping[str, Any] | None,
) -> tuple[SemanticRouteBlock, ...]:
    """Prioritize blocks whose completed waypoints consumed the most Nav2 time."""
    if audit is None:
        return tuple(blocks)
    waypoint_metrics = audit.get("waypoint_navigation_duration_s", {})

    def block_duration(block: SemanticRouteBlock) -> float:
        duration = 0.0
        for waypoint_index in block.waypoint_indices:
            metric = waypoint_metrics.get(f"{block.robot}:{waypoint_index + 1}")
            if isinstance(metric, Mapping) and metric.get("mean") is not None:
                duration += float(metric["mean"])
        return duration

    return tuple(
        sorted(
            blocks,
            key=lambda block: (-block_duration(block), block.name),
        )
    )
