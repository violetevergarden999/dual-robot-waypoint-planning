from pathlib import Path
import json
import math
import re
import sys
import unittest
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROS_PACKAGE_ROOT = PROJECT_ROOT / "ros2_ws" / "src" / "waypoint_rl_sim"
sys.path.insert(0, str(ROS_PACKAGE_ROOT))

from waypoint_rl.candidates import visible_targets_at_pose  # noqa: E402
from waypoint_rl.domain import Target  # noqa: E402
from waypoint_rl.occupancy import MapMetadata, load_pgm  # noqa: E402
from waypoint_rl_sim.occupancy_grid_los import OccupancyGridGeometry  # noqa: E402
from waypoint_rl_sim.target_registry_state import (  # noqa: E402
    CentralTargetRegistry,
    TargetPhase,
    TargetSpec,
)


def make_targets(count: int = 2) -> tuple[TargetSpec, ...]:
    return tuple(
        TargetSpec(f"T{index}", float(index), 0.0, f"target_T{index}")
        for index in range(1, count + 1)
    )


class TargetRegistryStateTests(unittest.TestCase):
    def test_continuous_hold_resets_immediately_when_visibility_breaks(self) -> None:
        registry = CentralTargetRegistry(make_targets(1), hold_s=0.5)
        self.assertEqual(
            registry.observe(1.0, {"robot1": {"T1"}, "robot2": set()}),
            (),
        )
        self.assertEqual(
            registry.observe(1.4, {"robot1": set(), "robot2": set()}),
            (),
        )
        self.assertEqual(
            registry.observe(1.6, {"robot1": {"T1"}, "robot2": set()}),
            (),
        )
        self.assertEqual(
            registry.observe(2.09, {"robot1": {"T1"}, "robot2": set()}),
            (),
        )
        claims = registry.observe(2.1, {"robot1": {"T1"}, "robot2": set()})
        self.assertEqual([(claim.target_id, claim.robot) for claim in claims], [("T1", "robot1")])

    def test_simultaneous_observation_reserves_one_team_claim(self) -> None:
        registry = CentralTargetRegistry(make_targets(1), hold_s=0.5)
        both = {"robot1": {"T1"}, "robot2": {"T1"}}
        registry.observe(0.0, both)
        claims = registry.observe(0.5, both)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].robot, "robot1")
        self.assertEqual(registry.phases["T1"], TargetPhase.PENDING_DELETE)
        self.assertEqual(registry.observe(0.6, both), ())

    def test_reward_count_changes_only_after_delete_service_commit(self) -> None:
        registry = CentralTargetRegistry(make_targets(1), hold_s=0.0)
        claims = registry.observe(3.0, {"robot1": {"T1"}, "robot2": set()})
        self.assertEqual(len(claims), 1)
        self.assertEqual(registry.deleted_count, 0)
        deletion = registry.confirm_deleted("T1", 3.1)
        self.assertEqual(deletion.robot, "robot1")
        self.assertEqual(registry.deleted_count, 1)
        self.assertTrue(registry.completed)

    def test_delete_failure_does_not_award_target(self) -> None:
        registry = CentralTargetRegistry(make_targets(1), hold_s=0.0)
        registry.observe(0.0, {"robot1": {"T1"}, "robot2": set()})
        registry.reject_deletion("T1", "service rejected")
        self.assertEqual(registry.deleted_count, 0)
        self.assertFalse(registry.completed)
        self.assertEqual(registry.phases["T1"], TargetPhase.FAILED)
        self.assertIn("service rejected", registry.failure_reason or "")

    def test_all_targets_must_commit_before_completion(self) -> None:
        registry = CentralTargetRegistry(make_targets(2), hold_s=0.0)
        claims = registry.observe(
            0.0,
            {"robot1": {"T1", "T2"}, "robot2": set()},
        )
        self.assertEqual(len(claims), 2)
        registry.confirm_deleted("T1", 0.1)
        self.assertFalse(registry.completed)
        registry.confirm_deleted("T2", 0.1)
        self.assertTrue(registry.completed)


class OccupancyGridLineOfSightTests(unittest.TestCase):
    def test_line_detects_occupied_cell_but_not_unknown_cell(self) -> None:
        free = [0] * 25
        free[2 * 5 + 2] = 100
        grid = OccupancyGridGeometry(5, 5, 1.0, 0.0, 0.0, 0.0, tuple(free))
        self.assertTrue(grid.line_has_occupied((0.5, 0.5), (4.5, 4.5)))

        free[2 * 5 + 2] = -1
        unknown_grid = OccupancyGridGeometry(
            5, 5, 1.0, 0.0, 0.0, 0.0, tuple(free)
        )
        self.assertFalse(unknown_grid.line_has_occupied((0.5, 0.5), (4.5, 4.5)))

    def test_rotated_map_origin_is_respected(self) -> None:
        grid = OccupancyGridGeometry(
            2,
            2,
            1.0,
            10.0,
            20.0,
            math.pi / 2.0,
            (0, 100, 0, 0),
        )
        self.assertEqual(grid.world_to_cell(9.5, 21.5), (0, 1))


class TargetRegistryProbeConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (
            ROS_PACKAGE_ROOT / "config" / "target_registry_probe.json"
        ).open(encoding="utf-8") as stream:
            cls.config = json.load(stream)["target_registry_probe"]
        cls.grid = load_pgm(
            PROJECT_ROOT / "assets" / "maps" / "lab_map.pgm",
            MapMetadata(0.05, -10.0, -10.0),
        )

    def test_probe_target_list_matches_fixed_scenario(self) -> None:
        scenario_text = (PROJECT_ROOT / "configs" / "scenario.yaml").read_text(
            encoding="utf-8"
        )
        expected = {
            target_id: (float(x), float(y))
            for target_id, x, y in re.findall(
                r"^\s*- \{id: (T\d+), x: ([-\d.]+), y: ([-\d.]+)\}\s*$",
                scenario_text,
                flags=re.MULTILINE,
            )
        }
        self.assertEqual(len(expected), 7)
        actual = {
            item["id"]: (float(item["x"]), float(item["y"]))
            for item in self.config["targets"]
        }
        self.assertEqual(actual, expected)

    def test_probe_viewpoint_is_legal_visible_and_directly_reachable(self) -> None:
        probe = self.config["probe"]
        position = (float(probe["x"]), float(probe["y"]))
        yaw = float(probe["yaw"])
        targets = {
            item["id"]: Target(item["id"], float(item["x"]), float(item["y"]))
            for item in self.config["targets"]
        }
        starts = {"robot1": (0.045, 0.038), "robot2": (-0.062, -3.694)}
        target = targets[probe["target_id"]]
        self.assertTrue(self.grid.is_legal(*position, 0.20))
        self.assertTrue(
            self.grid.line_is_clear(
                starts[probe["robot"]], position, clearance_m=0.12
            )
        )
        visible = visible_targets_at_pose(
            self.grid,
            position,
            yaw,
            [target],
            detection_range_m=0.5,
            yaw_tolerance_rad=math.radians(30.0),
        )
        self.assertEqual(visible, frozenset({target.target_id}))

    def test_probe_entities_and_positions_match_generated_world(self) -> None:
        root = ET.parse(
            ROS_PACKAGE_ROOT / "worlds" / "lab_map.world"
        ).getroot()
        models = {
            model.attrib["name"]: model
            for model in root.findall("./world/model")
        }
        for item in self.config["targets"]:
            model = models[item["entity_name"]]
            pose = [float(value) for value in model.findtext("pose", "").split()]
            self.assertAlmostEqual(pose[0], float(item["x"]))
            self.assertAlmostEqual(pose[1], float(item["y"]))

    def test_primitive_model_explicitly_uses_world_odometry(self) -> None:
        root = ET.parse(
            ROS_PACKAGE_ROOT / "models" / "primitive_waffle.sdf"
        ).getroot()
        source = root.findtext("./model/plugin[@name='diff_drive']/odometry_source")
        self.assertEqual(source, "1")


if __name__ == "__main__":
    unittest.main()
