"""Fixed-scene observation construction for the centralized joint policy."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .domain import Pose2D, Target
from .occupancy import OccupancyMap


ROBOT_ORDER = ("robot1", "robot2")
IMAGE_CHANNELS = ("nonfree", "robot1_start", "robot2_start", "targets")


def build_fixed_observation(
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    targets: Sequence[Target],
    *,
    output_height: int = 96,
    output_width: int = 96,
) -> dict[str, np.ndarray]:
    """Build a channel-first uint8 image and ordered start-yaw vector."""
    if set(starts) != set(ROBOT_ORDER):
        raise ValueError(f"Starts must contain exactly {ROBOT_ORDER}.")
    if not targets:
        raise ValueError("At least one target is required.")
    if output_height <= 0 or output_width <= 0:
        raise ValueError("Observation dimensions must be positive.")
    if occupancy.height % output_height or occupancy.width % output_width:
        raise ValueError("Occupancy dimensions must divide the observation dimensions.")

    row_factor = occupancy.height // output_height
    col_factor = occupancy.width // output_width
    nonfree = (occupancy.data != 0).reshape(
        output_height,
        row_factor,
        output_width,
        col_factor,
    )
    pooled_nonfree = nonfree.max(axis=(1, 3)).astype(np.uint8) * 255
    image = np.zeros((len(IMAGE_CHANNELS), output_height, output_width), dtype=np.uint8)
    image[0] = pooled_nonfree

    for channel, robot in enumerate(ROBOT_ORDER, start=1):
        cell = occupancy.world_to_cell(starts[robot].x, starts[robot].y)
        if cell is None:
            raise ValueError(f"Start pose is outside the map: {robot}")
        row, col = cell
        image[channel, row // row_factor, col // col_factor] = 255

    for target in targets:
        cell = occupancy.world_to_cell(target.x, target.y)
        if cell is None:
            raise ValueError(f"Target is outside the map: {target.target_id}")
        row, col = cell
        image[3, row // row_factor, col // col_factor] = 255

    start_yaw = np.asarray(
        [
            component
            for robot in ROBOT_ORDER
            for component in (
                math.sin(starts[robot].yaw),
                math.cos(starts[robot].yaw),
            )
        ],
        dtype=np.float32,
    )
    return {"image": image, "start_yaw": start_yaw}


def build_target_generalization_observation(
    occupancy: OccupancyMap,
    starts: Mapping[str, Pose2D],
    targets: Sequence[Target],
    *,
    output_height: int = 96,
    output_width: int = 96,
) -> dict[str, np.ndarray]:
    """Add ordered normalized target coordinates to the image observation."""
    observation = build_fixed_observation(
        occupancy,
        starts,
        targets,
        output_height=output_height,
        output_width=output_width,
    )
    ordered_targets = tuple(sorted(targets, key=lambda target: target.target_id))
    if len(ordered_targets) != 7 or tuple(
        target.target_id for target in ordered_targets
    ) != tuple(f"T{index}" for index in range(1, 8)):
        raise ValueError("Target generalization requires ordered IDs T1 through T7.")
    coordinates = []
    for target in ordered_targets:
        coordinates.extend(
            (
                2.0 * (target.x - occupancy.minimum_x)
                / (occupancy.maximum_x - occupancy.minimum_x)
                - 1.0,
                2.0 * (target.y - occupancy.minimum_y)
                / (occupancy.maximum_y - occupancy.minimum_y)
                - 1.0,
            )
        )
    observation["target_coords"] = np.asarray(coordinates, dtype=np.float32)
    return observation
