"""SB3-compatible joint actor-critic policy used by both BC and PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from gymnasium import spaces
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


CHECKPOINT_FORMAT_VERSION = 1
DEFAULT_FEATURES_DIM = 128
DEFAULT_LOG_STD_INIT = -5.0
DEFAULT_NET_ARCH = {"pi": [128, 64], "vf": [128, 64]}


class FixedScenarioFeatureExtractor(BaseFeaturesExtractor):
    """Fuse a map CNN with yaw and optional ordered target coordinates."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        features_dim: int = DEFAULT_FEATURES_DIM,
    ) -> None:
        if features_dim <= 0:
            raise ValueError("features_dim must be positive.")
        observation_keys = set(observation_space.spaces)
        if observation_keys not in (
            {"image", "start_yaw"},
            {"image", "start_yaw", "target_coords"},
        ):
            raise ValueError("Unexpected policy observation fields.")
        image_shape = observation_space["image"].shape
        yaw_shape = observation_space["start_yaw"].shape
        if len(image_shape) != 3 or yaw_shape != (4,):
            raise ValueError("Unexpected fixed-scenario observation shapes.")

        super().__init__(observation_space, features_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(image_shape[0], 16, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            flattened = int(self.cnn(th.zeros(1, *image_shape)).shape[1])
        self.target_coordinate_count = (
            int(observation_space["target_coords"].shape[0])
            if "target_coords" in observation_space.spaces
            else 0
        )
        if self.target_coordinate_count not in (0, 14):
            raise ValueError("target_coords must contain seven normalized xy pairs.")
        self.fusion = nn.Sequential(
            nn.Linear(flattened + 4 + self.target_coordinate_count, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: Mapping[str, th.Tensor]) -> th.Tensor:
        image_features = self.cnn(observations["image"].float())
        yaw_features = observations["start_yaw"].float()
        features = [image_features, yaw_features]
        if self.target_coordinate_count:
            features.append(observations["target_coords"].float())
        return self.fusion(th.cat(features, dim=1))


def make_policy_spaces(
    fixed_observation: Mapping[str, np.ndarray],
    *,
    waypoint_count: int,
) -> tuple[spaces.Dict, spaces.Box]:
    """Construct the exact spaces used to initialize BC and PPO policies."""
    image = np.asarray(fixed_observation["image"], dtype=np.uint8)
    start_yaw = np.asarray(fixed_observation["start_yaw"], dtype=np.float32)
    if image.ndim != 3 or start_yaw.shape != (4,):
        raise ValueError("Unexpected fixed observation contract.")
    if waypoint_count < 2:
        raise ValueError("waypoint_count must be at least two.")
    observation_spaces: dict[str, spaces.Space] = {
        "image": spaces.Box(0, 255, shape=image.shape, dtype=np.uint8),
        "start_yaw": spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
    }
    if "target_coords" in fixed_observation:
        target_coords = np.asarray(
            fixed_observation["target_coords"],
            dtype=np.float32,
        )
        if target_coords.shape != (14,):
            raise ValueError("target_coords must contain seven normalized xy pairs.")
        observation_spaces["target_coords"] = spaces.Box(
            -1.0,
            1.0,
            shape=(14,),
            dtype=np.float32,
        )
    observation_space = spaces.Dict(observation_spaces)
    action_space = spaces.Box(
        -1.0,
        1.0,
        shape=(2 * waypoint_count * 2,),
        dtype=np.float32,
    )
    return observation_space, action_space


def build_joint_policy(
    observation_space: spaces.Dict,
    action_space: spaces.Box,
    *,
    learning_rate: float,
    log_std_init: float = DEFAULT_LOG_STD_INIT,
) -> MultiInputActorCriticPolicy:
    """Create the shared policy architecture for BC initialization and PPO."""
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive.")
    return MultiInputActorCriticPolicy(
        observation_space,
        action_space,
        lr_schedule=lambda _: learning_rate,
        **joint_policy_kwargs(log_std_init=log_std_init),
    )


def joint_policy_kwargs(*, log_std_init: float) -> dict[str, Any]:
    """Return one architecture contract shared by direct policy and PPO setup."""
    return {
        "net_arch": DEFAULT_NET_ARCH,
        "activation_fn": nn.ReLU,
        "ortho_init": False,
        "log_std_init": log_std_init,
        "features_extractor_class": FixedScenarioFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": DEFAULT_FEATURES_DIM},
        "normalize_images": True,
    }


def predict_deterministic_action(
    policy: MultiInputActorCriticPolicy,
    observation: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Return one clipped deterministic policy mean in normalized action space."""
    action, _ = policy.predict(dict(observation), deterministic=True)
    return np.asarray(action, dtype=np.float32).reshape(-1)


def save_bc_checkpoint(
    path: str | Path,
    policy: MultiInputActorCriticPolicy,
    *,
    metadata: dict[str, Any],
) -> None:
    """Save a reconstruction-friendly policy state for later PPO loading."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    th.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "policy_state_dict": policy.state_dict(),
            "metadata": metadata,
        },
        destination,
    )


def load_bc_checkpoint(
    path: str | Path,
    observation_space: spaces.Dict,
    action_space: spaces.Box,
    *,
    learning_rate: float | None = None,
    device: str | th.device = "cpu",
) -> tuple[MultiInputActorCriticPolicy, dict[str, Any]]:
    """Reconstruct the shared policy and load a validated BC checkpoint."""
    state_dict, metadata = read_bc_checkpoint(path, device=device)
    effective_learning_rate = (
        float(metadata["learning_rate"])
        if learning_rate is None
        else float(learning_rate)
    )
    policy = build_joint_policy(
        observation_space,
        action_space,
        learning_rate=effective_learning_rate,
        log_std_init=float(metadata["log_std_init"]),
    ).to(device)
    policy.load_state_dict(state_dict, strict=True)
    policy.set_training_mode(False)
    return policy, metadata


def read_bc_checkpoint(
    path: str | Path,
    *,
    device: str | th.device = "cpu",
) -> tuple[dict[str, th.Tensor], dict[str, Any]]:
    """Read the state and metadata without constructing a second policy."""
    checkpoint = th.load(Path(path), map_location=device, weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported BC checkpoint format.")
    metadata = checkpoint.get("metadata")
    state_dict = checkpoint.get("policy_state_dict")
    if not isinstance(metadata, dict) or not isinstance(state_dict, dict):
        raise ValueError("Malformed BC checkpoint.")
    if int(metadata.get("action_dimension", -1)) != 40:
        raise ValueError("BC checkpoint does not use the fixed 40-D action contract.")
    return state_dict, metadata
