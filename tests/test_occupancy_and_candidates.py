from pathlib import Path
import unittest

import numpy as np

from waypoint_rl.candidates import build_candidate_graph, build_nested_candidate_graph
from waypoint_rl.domain import Pose2D, Target
from waypoint_rl.occupancy import MapMetadata, OccupancyMap, load_pgm


ROOT = Path(__file__).resolve().parents[1]
TARGETS = (
    Target("T1", 2.1, -0.5),
    Target("T2", 3.9, -0.9),
    Target("T3", 2.1, -1.4),
    Target("T4", 3.0, -1.8),
    Target("T5", 2.1, -2.3),
    Target("T6", 4.0, -2.8),
    Target("T7", 2.0, -3.1),
)


class OccupancyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = load_pgm(
            ROOT / "assets" / "maps" / "lab_map.pgm",
            MapMetadata(
                resolution=0.05,
                origin_x=-10.0,
                origin_y=-10.0,
                negate=0,
                occupied_threshold=0.65,
                free_threshold=0.196,
            ),
        )

    def test_map_dimensions_match_fixed_contract(self) -> None:
        self.assertEqual((self.grid.height, self.grid.width), (384, 384))

    def test_fixed_targets_are_clearance_legal(self) -> None:
        for target in TARGETS:
            with self.subTest(target=target.target_id):
                self.assertTrue(self.grid.is_legal(target.x, target.y, 0.20))

    def test_candidate_graph_contains_starts_and_each_target(self) -> None:
        graph = build_candidate_graph(
            self.grid,
            (
                ("robot1", Pose2D(0.045, 0.038, -0.012)),
                ("robot2", Pose2D(-0.062, -3.694, -0.066)),
            ),
            TARGETS,
            clearance_m=0.20,
            target_view_radius_m=0.40,
            target_view_samples=8,
            transit_spacing_m=0.50,
            max_edge_length_m=0.80,
        )
        starts = {node.robot_id for node in graph.nodes if node.kind == "start"}
        represented_targets = {
            node.target_id for node in graph.nodes if node.kind == "viewpoint"
        }
        self.assertEqual(starts, {"robot1", "robot2"})
        self.assertEqual(represented_targets, {target.target_id for target in TARGETS})
        self.assertGreater(len(graph.edges), 0)

    def test_occupied_cell_blocks_line_of_sight(self) -> None:
        data = np.zeros((10, 10), dtype=np.int8)
        data[5, 5] = 100
        grid = OccupancyMap(data, MapMetadata(1.0, 0.0, 0.0))
        self.assertTrue(grid.line_has_occupied((1.5, 1.5), (8.5, 8.5)))

    def test_nested_graph_preserves_every_coarse_candidate_cell(self) -> None:
        starts = (
            ("robot1", Pose2D(0.045, 0.038, -0.012)),
            ("robot2", Pose2D(-0.062, -3.694, -0.066)),
        )
        coarse = build_candidate_graph(
            self.grid,
            starts,
            TARGETS,
            clearance_m=0.20,
            target_view_radius_m=0.30,
            target_view_samples=8,
            transit_spacing_m=0.50,
            max_edge_length_m=0.80,
        )
        refined = build_nested_candidate_graph(
            self.grid,
            starts,
            TARGETS,
            clearance_m=0.20,
            target_view_radii_m=(0.30, 0.275, 0.325),
            target_view_sample_counts=(8, 16),
            transit_spacings_m=(0.50, 0.35),
            max_edge_length_m=0.80,
        )
        coarse_cells = {
            self.grid.world_to_cell(node.x, node.y) for node in coarse.nodes
        }
        refined_cells = {
            self.grid.world_to_cell(node.x, node.y) for node in refined.nodes
        }
        self.assertLessEqual(coarse_cells, refined_cells)
        self.assertGreater(len(refined.nodes), len(coarse.nodes))

    def test_single_level_nested_builder_matches_legacy_builder(self) -> None:
        starts = (
            ("robot1", Pose2D(0.045, 0.038, -0.012)),
            ("robot2", Pose2D(-0.062, -3.694, -0.066)),
        )
        legacy = build_candidate_graph(
            self.grid,
            starts,
            TARGETS,
            clearance_m=0.20,
            target_view_radius_m=0.30,
            target_view_samples=8,
            transit_spacing_m=0.50,
            max_edge_length_m=0.80,
        )
        nested = build_nested_candidate_graph(
            self.grid,
            starts,
            TARGETS,
            clearance_m=0.20,
            target_view_radii_m=(0.30,),
            target_view_sample_counts=(8,),
            transit_spacings_m=(0.50,),
            max_edge_length_m=0.80,
        )
        self.assertEqual(nested, legacy)


if __name__ == "__main__":
    unittest.main()
