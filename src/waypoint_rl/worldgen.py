"""Generate a fixed Gazebo Classic world from the ROS occupancy map."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Sequence

import numpy as np

from .domain import Target
from .occupancy import OccupancyMap


@dataclass(frozen=True)
class CellRectangle:
    row_start: int
    row_end: int
    col_start: int
    col_end: int

    @property
    def cell_count(self) -> int:
        return (self.row_end - self.row_start) * (self.col_end - self.col_start)


def occupied_rectangles(mask: np.ndarray) -> tuple[CellRectangle, ...]:
    """Merge identical horizontal occupied runs across consecutive rows."""
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional.")

    active: dict[tuple[int, int], CellRectangle] = {}
    completed: list[CellRectangle] = []
    for row in range(mask.shape[0]):
        runs: list[tuple[int, int]] = []
        col = 0
        while col < mask.shape[1]:
            if not mask[row, col]:
                col += 1
                continue
            start = col
            while col < mask.shape[1] and mask[row, col]:
                col += 1
            runs.append((start, col))

        current: dict[tuple[int, int], CellRectangle] = {}
        for run in runs:
            previous = active.get(run)
            if previous is None:
                current[run] = CellRectangle(row, row + 1, run[0], run[1])
            else:
                current[run] = CellRectangle(
                    previous.row_start,
                    row + 1,
                    previous.col_start,
                    previous.col_end,
                )
        completed.extend(rectangle for run, rectangle in active.items() if run not in current)
        active = current

    completed.extend(active.values())
    return tuple(completed)


def render_gazebo_world(
    occupancy: OccupancyMap,
    targets: Sequence[Target],
    *,
    wall_height_m: float = 0.50,
    target_radius_m: float = 0.06,
    target_height_m: float = 0.15,
) -> str:
    """Render an SDF 1.6 world whose walls exactly cover occupied map cells."""
    if abs(occupancy.metadata.origin_yaw) > 1e-12:
        raise ValueError("World generation currently requires zero map origin yaw.")
    if wall_height_m <= 0.0 or target_radius_m <= 0.0 or target_height_m <= 0.0:
        raise ValueError("World dimensions must be positive.")

    rectangles = occupied_rectangles(occupancy.occupied_mask())
    resolution = occupancy.metadata.resolution
    origin_x = occupancy.metadata.origin_x
    origin_y = occupancy.metadata.origin_y
    center_x = 0.5 * (occupancy.minimum_x + occupancy.maximum_x)
    center_y = 0.5 * (occupancy.minimum_y + occupancy.maximum_y)

    lines = [
        '<?xml version="1.0"?>',
        '<sdf version="1.6">',
        '  <world name="lab_map">',
        '    <scene><shadows>false</shadows></scene>',
        '    <physics name="default_physics" type="ode">',
        '      <max_step_size>0.01</max_step_size>',
        '      <real_time_update_rate>100</real_time_update_rate>',
        '      <real_time_factor>1.0</real_time_factor>',
        '    </physics>',
        '    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so"/>',
        '    <include><uri>model://sun</uri></include>',
        '    <include><uri>model://ground_plane</uri></include>',
        '    <model name="map_floor">',
        '      <static>true</static>',
        f'      <pose>{center_x:.6f} {center_y:.6f} -0.026 0 0 0</pose>',
        '      <link name="floor">',
        '        <visual name="visual"><geometry><box><size>'
        f'{occupancy.width * resolution:.6f} {occupancy.height * resolution:.6f} 0.05'
        '</size></box></geometry><material><ambient>0.82 0.82 0.82 1</ambient>'
        '<diffuse>0.82 0.82 0.82 1</diffuse></material></visual>',
        '      </link>',
        '    </model>',
        '    <model name="map_walls">',
        '      <static>true</static>',
        '      <link name="walls">',
    ]

    for index, rectangle in enumerate(rectangles):
        x = origin_x + 0.5 * (rectangle.col_start + rectangle.col_end) * resolution
        y = origin_y + 0.5 * (rectangle.row_start + rectangle.row_end) * resolution
        size_x = (rectangle.col_end - rectangle.col_start) * resolution
        size_y = (rectangle.row_end - rectangle.row_start) * resolution
        pose = f"{x:.6f} {y:.6f} {0.5 * wall_height_m:.6f} 0 0 0"
        size = f"{size_x:.6f} {size_y:.6f} {wall_height_m:.6f}"
        lines.extend(
            [
                f'        <collision name="wall_{index}"><pose>{pose}</pose>'
                f'<geometry><box><size>{size}</size></box></geometry></collision>',
                f'        <visual name="wall_{index}"><pose>{pose}</pose>'
                f'<geometry><box><size>{size}</size></box></geometry>'
                '<material><ambient>0.08 0.08 0.08 1</ambient>'
                '<diffuse>0.12 0.12 0.12 1</diffuse></material></visual>',
            ]
        )
    lines.extend(['      </link>', '    </model>'])

    for target in targets:
        model_name = f"target_{escape(target.target_id, quote=True)}"
        pose = f"{target.x:.6f} {target.y:.6f} {0.5 * target_height_m:.6f} 0 0 0"
        geometry = (
            f'<cylinder><radius>{target_radius_m:.6f}</radius>'
            f'<length>{target_height_m:.6f}</length></cylinder>'
        )
        lines.extend(
            [
                f'    <model name="{model_name}">',
                '      <static>true</static>',
                f'      <pose>{pose}</pose>',
                '      <link name="body">',
                f'        <collision name="collision"><geometry>{geometry}</geometry></collision>',
                f'        <visual name="visual"><geometry>{geometry}</geometry>'
                '<material><ambient>0.85 0.05 0.05 1</ambient>'
                '<diffuse>0.95 0.08 0.08 1</diffuse></material></visual>',
                '      </link>',
                '    </model>',
            ]
        )

    lines.extend(['  </world>', '</sdf>', ''])
    return "\n".join(lines)


def write_gazebo_world(
    output_path: str | Path,
    occupancy: OccupancyMap,
    targets: Sequence[Target],
) -> None:
    Path(output_path).write_text(render_gazebo_world(occupancy, targets), encoding="utf-8")
