"""Continuous joint-action decoding and waypoint yaw derivation."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .domain import Waypoint


Point2D = tuple[float, float]


def decode_joint_action(
    action: Sequence[float] | np.ndarray,
    *,
    robot_count: int,
    waypoint_count: int,
    minimum_x: float,
    maximum_x: float,
    minimum_y: float,
    maximum_y: float,
) -> list[list[Point2D]]:
    """Map a normalized flat action in [-1, 1] to world-coordinate routes."""
    if robot_count <= 0 or waypoint_count < 2:
        raise ValueError("robot_count must be positive and waypoint_count at least two.")
    if not minimum_x < maximum_x or not minimum_y < maximum_y:
        raise ValueError("Action bounds must have positive extent.")

    values = np.asarray(action, dtype=np.float64)
    expected = robot_count * waypoint_count * 2
    if values.size != expected:
        raise ValueError(f"Expected {expected} action values, received {values.size}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Action values must be finite.")
    if np.any(values < -1.0) or np.any(values > 1.0):
        raise ValueError("Normalized actions must remain inside [-1, 1].")

    shaped = values.reshape((robot_count, waypoint_count, 2))
    shaped[:, :, 0] = minimum_x + (shaped[:, :, 0] + 1.0) * 0.5 * (
        maximum_x - minimum_x
    )
    shaped[:, :, 1] = minimum_y + (shaped[:, :, 1] + 1.0) * 0.5 * (
        maximum_y - minimum_y
    )
    return [
        [(float(point[0]), float(point[1])) for point in robot_route]
        for robot_route in shaped
    ]


def encode_joint_action(
    routes: Sequence[Sequence[Point2D]],
    *,
    waypoint_count: int,
    minimum_x: float,
    maximum_x: float,
    minimum_y: float,
    maximum_y: float,
) -> np.ndarray:
    """Encode world-coordinate routes into the policy's flat [-1, 1] action."""
    if waypoint_count < 2:
        raise ValueError("waypoint_count must be at least two.")
    if not minimum_x < maximum_x or not minimum_y < maximum_y:
        raise ValueError("Action bounds must have positive extent.")
    values = np.asarray(routes, dtype=np.float64)
    expected_shape = (len(routes), waypoint_count, 2)
    if values.shape != expected_shape:
        raise ValueError(
            f"Expected route shape {expected_shape}, received {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Route coordinates must be finite.")
    values[:, :, 0] = 2.0 * (values[:, :, 0] - minimum_x) / (
        maximum_x - minimum_x
    ) - 1.0
    values[:, :, 1] = 2.0 * (values[:, :, 1] - minimum_y) / (
        maximum_y - minimum_y
    ) - 1.0
    if np.any(values < -1.0) or np.any(values > 1.0):
        raise ValueError("Route coordinates must remain inside the map bounds.")
    return values.astype(np.float32).reshape(-1)


def route_with_yaws(
    points: Sequence[Point2D],
    *,
    minimum_spacing: float = 1e-6,
) -> list[Waypoint]:
    """Derive yaw from the outgoing segment and reuse the last incoming heading."""
    if len(points) < 2:
        raise ValueError("A route needs at least two waypoints.")
    if minimum_spacing <= 0.0:
        raise ValueError("minimum_spacing must be positive.")

    headings: list[float] = []
    for first, second in zip(points, points[1:]):
        delta_x = float(second[0]) - float(first[0])
        delta_y = float(second[1]) - float(first[1])
        if math.hypot(delta_x, delta_y) < minimum_spacing:
            raise ValueError("Adjacent waypoints must not overlap.")
        headings.append(math.atan2(delta_y, delta_x))

    return [
        Waypoint(float(point[0]), float(point[1]), headings[index])
        for index, point in enumerate(points[:-1])
    ] + [Waypoint(float(points[-1][0]), float(points[-1][1]), headings[-1])]
