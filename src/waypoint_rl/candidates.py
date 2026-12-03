"""Target-oriented candidate graph construction."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from .domain import Pose2D, Target
from .occupancy import OccupancyMap, bresenham


@dataclass(frozen=True)
class CandidateNode:
    node_id: int
    x: float
    y: float
    kind: str
    target_id: str | None = None
    robot_id: str | None = None


@dataclass(frozen=True)
class CandidateEdge:
    source: int
    destination: int
    distance_m: float


@dataclass(frozen=True)
class CandidateGraph:
    nodes: tuple[CandidateNode, ...]
    edges: tuple[CandidateEdge, ...]

    def outgoing(self, node_id: int) -> tuple[CandidateEdge, ...]:
        return tuple(edge for edge in self.edges if edge.source == node_id)


def build_candidate_graph(
    occupancy: OccupancyMap,
    starts: Sequence[tuple[str, Pose2D]],
    targets: Sequence[Target],
    *,
    clearance_m: float,
    target_view_radius_m: float = 0.40,
    target_view_samples: int = 8,
    transit_spacing_m: float = 0.50,
    max_edge_length_m: float = 0.80,
) -> CandidateGraph:
    """Build a sparse graph of starts, target viewpoints, and free transit cells."""
    return build_nested_candidate_graph(
        occupancy,
        starts,
        targets,
        clearance_m=clearance_m,
        target_view_radii_m=(target_view_radius_m,),
        target_view_sample_counts=(target_view_samples,),
        transit_spacings_m=(transit_spacing_m,),
        max_edge_length_m=max_edge_length_m,
    )


def build_nested_candidate_graph(
    occupancy: OccupancyMap,
    starts: Sequence[tuple[str, Pose2D]],
    targets: Sequence[Target],
    *,
    clearance_m: float,
    target_view_radii_m: Sequence[float],
    target_view_sample_counts: Sequence[int],
    transit_spacings_m: Sequence[float],
    max_edge_length_m: float = 0.80,
) -> CandidateGraph:
    """Build a deterministic union of coarse and refined candidate lattices."""
    radii = tuple(float(value) for value in target_view_radii_m)
    sample_counts = tuple(int(value) for value in target_view_sample_counts)
    spacings = tuple(float(value) for value in transit_spacings_m)
    if not radii or not sample_counts or not spacings:
        raise ValueError("Nested candidate graph dimensions must not be empty.")
    if any(value <= 0.0 or not math.isfinite(value) for value in radii + spacings):
        raise ValueError("Candidate spacings and radii must be finite and positive.")
    if any(value < 1 for value in sample_counts):
        raise ValueError("Target viewpoint sample counts must be positive.")
    if not math.isfinite(max_edge_length_m) or max_edge_length_m <= 0.0:
        raise ValueError("max_edge_length_m must be finite and positive.")
    if max_edge_length_m + 1e-12 < max(spacings):
        raise ValueError(
            "max_edge_length_m must not be smaller than any transit spacing."
        )

    candidates: list[CandidateNode] = []
    seen_cells: set[tuple[int, int]] = set()
    unsafe = occupancy.unsafe_mask(clearance_m)

    def is_legal(x: float, y: float) -> bool:
        cell = occupancy.world_to_cell(x, y)
        return cell is not None and not bool(unsafe[cell])

    def line_is_clear(
        start: tuple[float, float],
        end: tuple[float, float],
        exempt_cells: frozenset[tuple[int, int]] = frozenset(),
    ) -> bool:
        start_cell = occupancy.world_to_cell(*start)
        end_cell = occupancy.world_to_cell(*end)
        if start_cell is None or end_cell is None:
            return False
        return all(
            cell in exempt_cells or not unsafe[cell]
            for cell in bresenham(start_cell, end_cell)
        )

    def add_node(
        x: float,
        y: float,
        kind: str,
        *,
        target_id: str | None = None,
        robot_id: str | None = None,
    ) -> None:
        cell = occupancy.world_to_cell(x, y)
        if cell is None or cell in seen_cells:
            return
        # Fixed simulator starts are not policy outputs. They must be known-free,
        # but may sit exactly on the conservative clearance boundary.
        if kind == "start":
            if occupancy.data[cell] != 0:
                raise ValueError(f"Fixed start {robot_id!r} is not in known free space.")
        elif not is_legal(x, y):
            return
        seen_cells.add(cell)
        candidates.append(
            CandidateNode(len(candidates), x, y, kind, target_id, robot_id)
        )

    for robot_id, pose in starts:
        add_node(pose.x, pose.y, "start", robot_id=robot_id)

    for target in targets:
        for radius_m in radii:
            for sample_count in sample_counts:
                for sample in range(sample_count):
                    angle = 2.0 * math.pi * sample / sample_count
                    x = target.x - radius_m * math.cos(angle)
                    y = target.y - radius_m * math.sin(angle)
                    if occupancy.line_has_occupied((x, y), (target.x, target.y)):
                        continue
                    add_node(x, y, "viewpoint", target_id=target.target_id)

    for spacing_m in spacings:
        stride = max(1, round(spacing_m / occupancy.metadata.resolution))
        for row in range(stride // 2, occupancy.height, stride):
            for col in range(stride // 2, occupancy.width, stride):
                x, y = occupancy.cell_to_world(row, col)
                add_node(x, y, "transit")

    edges: list[CandidateEdge] = []
    for source in candidates:
        for destination in candidates:
            if source.node_id == destination.node_id:
                continue
            distance = math.hypot(
                destination.x - source.x,
                destination.y - source.y,
            )
            if distance > max_edge_length_m + 1e-9:
                continue
            exempt_cells = frozenset(
                cell
                for node in (source, destination)
                if node.kind == "start"
                if (cell := occupancy.world_to_cell(node.x, node.y)) is not None
            )
            if not line_is_clear(
                (source.x, source.y),
                (destination.x, destination.y),
                exempt_cells,
            ):
                continue
            edges.append(CandidateEdge(source.node_id, destination.node_id, distance))

    return CandidateGraph(tuple(candidates), tuple(edges))


def visible_targets_at_pose(
    occupancy: OccupancyMap,
    position: tuple[float, float],
    yaw: float,
    targets: Iterable[Target],
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> frozenset[str]:
    visible: set[str] = set()
    for target in targets:
        delta_x = target.x - position[0]
        delta_y = target.y - position[1]
        distance = math.hypot(delta_x, delta_y)
        if distance >= detection_range_m:
            continue
        target_yaw = math.atan2(delta_y, delta_x)
        yaw_error = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
        if abs(yaw_error) > yaw_tolerance_rad:
            continue
        if occupancy.line_has_occupied(position, (target.x, target.y)):
            continue
        visible.add(target.target_id)
    return frozenset(visible)


def visible_targets_on_departure(
    occupancy: OccupancyMap,
    source: CandidateNode,
    destination: CandidateNode,
    targets: Iterable[Target],
    *,
    detection_range_m: float,
    yaw_tolerance_rad: float,
) -> frozenset[str]:
    yaw = math.atan2(destination.y - source.y, destination.x - source.x)
    return visible_targets_at_pose(
        occupancy,
        (source.x, source.y),
        yaw,
        targets,
        detection_range_m=detection_range_m,
        yaw_tolerance_rad=yaw_tolerance_rad,
    )
