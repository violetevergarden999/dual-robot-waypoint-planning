"""PGM loading and occupancy-grid geometry in ROS map coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np


Cell = tuple[int, int]


@dataclass(frozen=True)
class MapMetadata:
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float = 0.0
    negate: int = 0
    occupied_threshold: float = 0.65
    free_threshold: float = 0.196

    def __post_init__(self) -> None:
        if self.resolution <= 0.0:
            raise ValueError("resolution must be positive.")
        if self.negate not in (0, 1):
            raise ValueError("negate must be zero or one.")
        if not 0.0 <= self.free_threshold < self.occupied_threshold <= 1.0:
            raise ValueError("Occupancy thresholds must satisfy 0 <= free < occupied <= 1.")


@dataclass(frozen=True)
class OccupancyMap:
    """ROS-style occupancy values with row zero at the map's lower edge."""

    data: np.ndarray
    metadata: MapMetadata

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError("Occupancy data must be two-dimensional.")

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def minimum_x(self) -> float:
        return self.metadata.origin_x

    @property
    def maximum_x(self) -> float:
        return self.metadata.origin_x + self.width * self.metadata.resolution

    @property
    def minimum_y(self) -> float:
        return self.metadata.origin_y

    @property
    def maximum_y(self) -> float:
        return self.metadata.origin_y + self.height * self.metadata.resolution

    def contains(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def world_to_cell(self, world_x: float, world_y: float) -> Cell | None:
        delta_x = world_x - self.metadata.origin_x
        delta_y = world_y - self.metadata.origin_y
        cosine = math.cos(self.metadata.origin_yaw)
        sine = math.sin(self.metadata.origin_yaw)
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        col = math.floor(local_x / self.metadata.resolution)
        row = math.floor(local_y / self.metadata.resolution)
        if not self.contains(row, col):
            return None
        return row, col

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        if not self.contains(row, col):
            raise ValueError("Cell is outside the map.")
        local_x = (col + 0.5) * self.metadata.resolution
        local_y = (row + 0.5) * self.metadata.resolution
        cosine = math.cos(self.metadata.origin_yaw)
        sine = math.sin(self.metadata.origin_yaw)
        return (
            self.metadata.origin_x + cosine * local_x - sine * local_y,
            self.metadata.origin_y + sine * local_x + cosine * local_y,
        )

    def known_free_mask(self) -> np.ndarray:
        return self.data == 0

    def occupied_mask(self) -> np.ndarray:
        return self.data == 100

    def unsafe_mask(self, clearance_m: float) -> np.ndarray:
        if clearance_m < 0.0:
            raise ValueError("clearance_m must be nonnegative.")
        radius = math.ceil(clearance_m / self.metadata.resolution)
        return inflate_mask(self.data != 0, radius)

    def is_legal(self, world_x: float, world_y: float, clearance_m: float) -> bool:
        cell = self.world_to_cell(world_x, world_y)
        if cell is None:
            return False
        radius = math.ceil(clearance_m / self.metadata.resolution)
        row, col = cell
        if (
            row < radius
            or col < radius
            or row >= self.height - radius
            or col >= self.width - radius
        ):
            return False
        return not bool(self.unsafe_mask(clearance_m)[row, col])

    def line_is_clear(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        clearance_m: float,
    ) -> bool:
        start_cell = self.world_to_cell(*start)
        end_cell = self.world_to_cell(*end)
        if start_cell is None or end_cell is None:
            return False
        unsafe = self.unsafe_mask(clearance_m)
        return all(not unsafe[row, col] for row, col in bresenham(start_cell, end_cell))

    def line_has_occupied(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> bool:
        start_cell = self.world_to_cell(*start)
        end_cell = self.world_to_cell(*end)
        if start_cell is None or end_cell is None:
            return True
        occupied = self.occupied_mask()
        return any(occupied[row, col] for row, col in bresenham(start_cell, end_cell))


def load_pgm(path: str | Path, metadata: MapMetadata) -> OccupancyMap:
    """Load P2 or P5 PGM and convert it to trinary ROS occupancy values."""
    with Path(path).open("rb") as stream:
        magic = _read_token(stream)
        if magic not in (b"P2", b"P5"):
            raise ValueError("Only P2 and P5 PGM files are supported.")
        width = int(_read_token(stream))
        height = int(_read_token(stream))
        maximum = int(_read_token(stream))
        if width <= 0 or height <= 0 or not 0 < maximum <= 65535:
            raise ValueError("Invalid PGM dimensions or maximum value.")

        if magic == b"P5":
            bytes_per_value = 1 if maximum < 256 else 2
            raw = stream.read(width * height * bytes_per_value)
            if len(raw) != width * height * bytes_per_value:
                raise ValueError("PGM raster is truncated.")
            dtype = np.uint8 if bytes_per_value == 1 else np.dtype(">u2")
            image = np.frombuffer(raw, dtype=dtype).reshape((height, width))
        else:
            values = [int(token) for token in _remaining_tokens(stream)]
            if len(values) != width * height:
                raise ValueError("P2 PGM raster has an unexpected value count.")
            image = np.asarray(values, dtype=np.float64).reshape((height, width))

    normalized = image.astype(np.float64) / float(maximum)
    occupied_probability = normalized if metadata.negate else 1.0 - normalized
    occupancy = np.full((height, width), -1, dtype=np.int8)
    occupancy[occupied_probability <= metadata.free_threshold] = 0
    occupancy[occupied_probability >= metadata.occupied_threshold] = 100
    return OccupancyMap(np.flipud(occupancy), metadata)


def inflate_mask(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional.")
    if radius_cells <= 0:
        return mask.copy()
    height, width = mask.shape
    inflated = np.zeros_like(mask, dtype=bool)
    for delta_row in range(-radius_cells, radius_cells + 1):
        for delta_col in range(-radius_cells, radius_cells + 1):
            if delta_row * delta_row + delta_col * delta_col > radius_cells**2:
                continue
            source_row_start = max(0, -delta_row)
            source_row_end = min(height, height - delta_row)
            source_col_start = max(0, -delta_col)
            source_col_end = min(width, width - delta_col)
            inflated[
                source_row_start + delta_row : source_row_end + delta_row,
                source_col_start + delta_col : source_col_end + delta_col,
            ] |= mask[
                source_row_start:source_row_end,
                source_col_start:source_col_end,
            ]
    return inflated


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
            break
        doubled = 2 * error
        if doubled >= delta_row:
            error += delta_row
            col0 += step_col
        if doubled <= delta_col:
            error += delta_col
            row0 += step_row


def _read_token(stream: BinaryIO) -> bytes:
    token = bytearray()
    while True:
        byte = stream.read(1)
        if not byte:
            raise ValueError("Unexpected end of PGM header.")
        if byte == b"#":
            stream.readline()
            continue
        if byte.isspace():
            continue
        token.extend(byte)
        break
    while True:
        byte = stream.read(1)
        if not byte or byte.isspace():
            return bytes(token)
        token.extend(byte)


def _remaining_tokens(stream: BinaryIO) -> Iterator[bytes]:
    while True:
        try:
            yield _read_token(stream)
        except ValueError:
            return

