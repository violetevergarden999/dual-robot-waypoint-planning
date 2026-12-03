"""Minimal ROS OccupancyGrid geometry used by the runtime LOS monitor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator, Sequence


Cell = tuple[int, int]


@dataclass(frozen=True)
class OccupancyGridGeometry:
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    data: tuple[int, ...]
    occupied_threshold: int = 65

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Occupancy grid dimensions must be positive.")
        if self.resolution <= 0.0:
            raise ValueError("Occupancy grid resolution must be positive.")
        if len(self.data) != self.width * self.height:
            raise ValueError("Occupancy grid data length does not match its dimensions.")

    def world_to_cell(self, x: float, y: float) -> Cell | None:
        delta_x = x - self.origin_x
        delta_y = y - self.origin_y
        cosine = math.cos(self.origin_yaw)
        sine = math.sin(self.origin_yaw)
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        col = math.floor(local_x / self.resolution)
        row = math.floor(local_y / self.resolution)
        if not 0 <= row < self.height or not 0 <= col < self.width:
            return None
        return row, col

    def line_has_occupied(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> bool:
        start_cell = self.world_to_cell(*start)
        end_cell = self.world_to_cell(*end)
        if start_cell is None or end_cell is None:
            return True
        return any(
            self.data[row * self.width + col] >= self.occupied_threshold
            for row, col in bresenham(start_cell, end_cell)
        )


def bresenham(start: Cell, end: Cell) -> Iterator[Cell]:
    row0, col0 = start
    row1, col1 = end
    delta_col = abs(col1 - col0)
    step_col = 1 if col0 < col1 else -1
    delta_row = -abs(row1 - row0)
    step_row = 1 if row0 < row1 else -1
    error = delta_col + delta_row
    while True:
        yield row0, col0
        if row0 == row1 and col0 == col1:
            return
        doubled = 2 * error
        if doubled >= delta_row:
            error += delta_row
            col0 += step_col
        if doubled <= delta_col:
            error += delta_col
            row0 += step_row


def quaternion_yaw(x: float, y: float, z: float, w: float) -> float:
    """Return planar yaw from a quaternion without depending on tf_transformations."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
