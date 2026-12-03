"""Gymnasium adapter for one centralized joint waypoint decision per episode."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Protocol

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .domain import Waypoint
from .episode import (
    ActionValidationResult,
    BackendEpisodeResult,
    ROBOT_ORDER,
    StaticJointActionValidator,
    invalid_action_metrics,
    terminal_transition,
)
from .reward import RewardWeights


class EpisodeBackend(Protocol):
    """Synchronous backend implemented by the ROS/Gazebo execution layer."""

    def reset(self) -> dict[str, Any]: ...

    def execute(
        self,
        routes: dict[str, tuple[Waypoint, ...]],
    ) -> BackendEpisodeResult: ...

    def close(self) -> None: ...


class SingleDecisionWaypointEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    """Expose a temporally extended two-robot route as one Gymnasium step."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        fixed_observation: dict[str, np.ndarray],
        validator: StaticJointActionValidator,
        backend: EpisodeBackend,
        *,
        total_target_count: int = 7,
        reward_weights: RewardWeights = RewardWeights(),
        validation_hook: (
            Callable[[ActionValidationResult], ActionValidationResult] | None
        ) = None,
    ) -> None:
        super().__init__()
        image = np.asarray(fixed_observation["image"], dtype=np.uint8)
        start_yaw = np.asarray(fixed_observation["start_yaw"], dtype=np.float32)
        if image.ndim != 3:
            raise ValueError("Observation image must be channel-first and three-dimensional.")
        if start_yaw.shape != (4,):
            raise ValueError("start_yaw must contain sin/cos for exactly two robots.")
        if total_target_count <= 0:
            raise ValueError("total_target_count must be positive.")

        self.fixed_observation = {"image": image, "start_yaw": start_yaw}
        self.validator = validator
        self.backend = backend
        self.total_target_count = total_target_count
        self.reward_weights = reward_weights
        self.validation_hook = validation_hook
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(0, 255, shape=image.shape, dtype=np.uint8),
                "start_yaw": spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
            }
        )
        action_dimension = len(ROBOT_ORDER) * self.validator.waypoint_count * 2
        self.action_space = spaces.Box(
            -1.0,
            1.0,
            shape=(action_dimension,),
            dtype=np.float32,
        )
        self._ready = False
        self._finished = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        del options
        info = dict(self.backend.reset())
        info["fixed_scenario"] = True
        self._ready = True
        self._finished = False
        return self._observation(), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if not self._ready or self._finished:
            raise gym.error.ResetNeeded("Call reset() before each one-step episode.")

        validation = self.validator.validate(action)
        if validation.valid and self.validation_hook is not None:
            validation = self.validation_hook(validation)
        if not validation.valid:
            transition = terminal_transition(
                invalid_action_metrics(self.total_target_count),
                weights=self.reward_weights,
                extra_info={
                    "invalid_robot": validation.invalid_robot,
                    "invalid_waypoint_index": validation.invalid_waypoint_index,
                    "invalid_diagnostic": validation.diagnostic,
                    "nav2_dispatched": False,
                },
            )
        else:
            assert validation.routes is not None
            backend_result = self.backend.execute(validation.routes)
            transition = terminal_transition(
                backend_result.metrics,
                weights=self.reward_weights,
                extra_info={**backend_result.info, "nav2_dispatched": True},
            )

        self._finished = True
        return (
            self._observation(),
            transition.reward,
            transition.terminated,
            transition.truncated,
            transition.info,
        )

    def close(self) -> None:
        self.backend.close()

    def _observation(self) -> dict[str, np.ndarray]:
        return deepcopy(self.fixed_observation)
