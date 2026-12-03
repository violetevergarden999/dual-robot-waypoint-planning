"""Logging helpers for the serial one-decision PPO training loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def diagonal_gaussian_kl(
    old_mean: np.ndarray,
    old_log_std: np.ndarray,
    new_mean: np.ndarray,
    new_log_std: np.ndarray,
) -> float:
    """Return KL(old || new) summed over independent action dimensions."""
    old_mean = np.asarray(old_mean, dtype=np.float64)
    new_mean = np.asarray(new_mean, dtype=np.float64)
    old_log_std = np.broadcast_to(
        np.asarray(old_log_std, dtype=np.float64), old_mean.shape
    )
    new_log_std = np.broadcast_to(
        np.asarray(new_log_std, dtype=np.float64), new_mean.shape
    )
    if old_mean.shape != new_mean.shape:
        raise ValueError("Old and new means must have the same shape.")
    old_variance = np.exp(2.0 * old_log_std)
    new_variance = np.exp(2.0 * new_log_std)
    terms = (
        new_log_std
        - old_log_std
        + (old_variance + np.square(old_mean - new_mean)) / (2.0 * new_variance)
        - 0.5
    )
    return float(np.sum(terms))


class EpisodeJsonlCallback(BaseCallback):
    """Write one compact, auditable JSON record per completed episode."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        truncate_on_start: bool = True,
        episode_offset: int = 0,
    ) -> None:
        super().__init__(verbose=0)
        self.output_path = Path(output_path)
        if episode_offset < 0:
            raise ValueError("episode_offset must be nonnegative.")
        self.truncate_on_start = truncate_on_start
        self.episode_count = episode_offset

    def _on_training_start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.truncate_on_start:
            self.output_path.write_text("", encoding="utf-8")

    def _on_step(self) -> bool:
        dones = np.asarray(self.locals["dones"], dtype=bool)
        rewards = np.asarray(self.locals["rewards"], dtype=np.float64)
        actions = np.asarray(self.locals["clipped_actions"], dtype=np.float64)
        infos: list[dict[str, Any]] = self.locals["infos"]
        for index, done in enumerate(dones):
            if not done:
                continue
            self.episode_count += 1
            info = infos[index]
            record = {
                "episode": self.episode_count,
                "reward": float(rewards[index]),
                "outcome": info.get("outcome"),
                "target_count": info.get("target_count"),
                "total_target_count": info.get("total_target_count"),
                "elapsed_sim_time_s": info.get("elapsed_sim_time_s"),
                "total_length_m": info.get("total_length_m"),
                "minimum_edge_clearance_m": info.get("minimum_edge_clearance_m"),
                "failure_reason": info.get("failure_reason"),
                "execution_failure_reason": info.get("execution_failure_reason"),
                "nav2_dispatched": info.get("nav2_dispatched"),
                "invalid_robot": info.get("invalid_robot"),
                "invalid_waypoint_index": info.get("invalid_waypoint_index"),
                "invalid_diagnostic": info.get("invalid_diagnostic"),
                "sample_action_min": float(np.min(actions[index])),
                "sample_action_max": float(np.max(actions[index])),
                "sample_action": actions[index].tolist(),
                "absolute_action": info.get("absolute_action"),
                "residual_scale": info.get("residual_scale"),
                "normalized_time": info.get("normalized_time"),
                "normalized_length": info.get("normalized_length"),
                "normalized_clearance_penalty": info.get(
                    "normalized_clearance_penalty"
                ),
                "normalized_smoothness": info.get("normalized_smoothness"),
                "waypoint_dispatches": info.get("waypoint_dispatches", []),
                "waypoint_completions": info.get("waypoint_completions", []),
                "waypoint_skips": info.get("waypoint_skips", []),
                "waypoint_short_circuits": info.get(
                    "waypoint_short_circuits", []
                ),
                "target_deletions": info.get("target_deletions", []),
                "cancellation_complete": info.get("cancellation_complete"),
                "physical_stop_confirmed": info.get("physical_stop_confirmed"),
                "active_block": info.get("active_block"),
            }
            with self.output_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"ppo_episode={self.episode_count} reward={record['reward']:.6f} "
                f"outcome={record['outcome']} "
                f"targets={record['target_count']}/{record['total_target_count']} "
                f"failure_reason={record['failure_reason']}"
            )
        return True
