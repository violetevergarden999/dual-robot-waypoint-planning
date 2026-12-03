"""Regenerate the fixed Gazebo world from the project scenario and PGM."""

from __future__ import annotations

from pathlib import Path
import shutil

import yaml

from waypoint_rl.domain import Target
from waypoint_rl.occupancy import MapMetadata, load_pgm
from waypoint_rl.worldgen import write_gazebo_world


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    scenario_path = PROJECT_ROOT / "configs" / "scenario.yaml"
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    map_yaml_path = PROJECT_ROOT / scenario["scenario"]["map_yaml"]
    map_yaml = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8"))
    origin = map_yaml["origin"]
    metadata = MapMetadata(
        resolution=float(map_yaml["resolution"]),
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        origin_yaw=float(origin[2]),
        negate=int(map_yaml["negate"]),
        occupied_threshold=float(map_yaml["occupied_thresh"]),
        free_threshold=float(map_yaml["free_thresh"]),
    )
    occupancy = load_pgm(map_yaml_path.parent / map_yaml["image"], metadata)
    targets = [
        Target(str(item["id"]), float(item["x"]), float(item["y"]))
        for item in scenario["targets"]
    ]
    output = (
        PROJECT_ROOT
        / "ros2_ws"
        / "src"
        / "waypoint_rl_sim"
        / "worlds"
        / "lab_map.world"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_gazebo_world(output, occupancy, targets)
    package_maps = (
        PROJECT_ROOT / "ros2_ws" / "src" / "waypoint_rl_sim" / "maps"
    )
    package_maps.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(map_yaml_path, package_maps / "lab_map.yaml")
    shutil.copyfile(map_yaml_path.parent / map_yaml["image"], package_maps / "lab_map.pgm")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
