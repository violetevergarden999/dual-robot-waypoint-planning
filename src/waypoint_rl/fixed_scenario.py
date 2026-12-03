"""Load the immutable map, starts, targets and policy observation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .domain import Pose2D, Target
from .episode import StaticJointActionValidator
from .observation import build_fixed_observation
from .occupancy import MapMetadata, OccupancyMap, load_pgm


@dataclass(frozen=True)
class FixedScenario:
    occupancy: OccupancyMap
    starts: dict[str, Pose2D]
    targets: tuple[Target, ...]
    observation: dict[str, np.ndarray]
    validator: StaticJointActionValidator
    config: dict[str, Any]


def load_fixed_scenario(project_root: str | Path) -> FixedScenario:
    import yaml

    root = Path(project_root).resolve()
    with (root / "configs" / "scenario.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    scenario = config["scenario"]
    map_yaml_path = root / str(scenario["map_yaml"])
    with map_yaml_path.open(encoding="utf-8") as stream:
        map_config = yaml.safe_load(stream)
    origin = map_config["origin"]
    metadata = MapMetadata(
        resolution=float(map_config["resolution"]),
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        origin_yaw=float(origin[2]),
        negate=int(map_config.get("negate", 0)),
        occupied_threshold=float(map_config.get("occupied_thresh", 0.65)),
        free_threshold=float(map_config.get("free_thresh", 0.196)),
    )
    occupancy = load_pgm(map_yaml_path.parent / str(map_config["image"]), metadata)
    starts = {
        str(item["name"]): Pose2D(
            float(item["initial_pose"]["x"]),
            float(item["initial_pose"]["y"]),
            float(item["initial_pose"]["yaw"]),
        )
        for item in config["robots"]
    }
    targets = tuple(
        Target(str(item["id"]), float(item["x"]), float(item["y"]))
        for item in config["targets"]
    )
    output_height, output_width = (
        int(value) for value in scenario["observation_size"]
    )
    observation = build_fixed_observation(
        occupancy,
        starts,
        targets,
        output_height=output_height,
        output_width=output_width,
    )
    validator = StaticJointActionValidator(
        occupancy,
        waypoint_count=int(scenario["waypoint_count_per_robot"]),
        clearance_m=float(scenario["waypoint_clearance_m"]),
    )
    return FixedScenario(
        occupancy,
        starts,
        targets,
        observation,
        validator,
        config,
    )
