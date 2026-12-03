"""Generate the deterministic coarse-DP expert and write a JSON artifact."""

from __future__ import annotations

import json
import math
from pathlib import Path

from waypoint_rl.candidates import build_candidate_graph
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.surrogate_vi import ROBOT_ORDER, solve_joint_surrogate_vi


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    scenario = fixed.config["scenario"]
    candidate_config = fixed.config["candidate_graph"]
    graph = build_candidate_graph(
        fixed.occupancy,
        tuple((robot, fixed.starts[robot]) for robot in ROBOT_ORDER),
        fixed.targets,
        clearance_m=float(scenario["waypoint_clearance_m"]),
        target_view_radius_m=float(candidate_config["target_view_radius_m"]),
        target_view_samples=int(candidate_config["target_view_samples"]),
        transit_spacing_m=float(candidate_config["transit_spacing_m"]),
        max_edge_length_m=float(candidate_config["max_edge_length_m"]),
    )
    plan = solve_joint_surrogate_vi(
        fixed.occupancy,
        graph,
        fixed.targets,
        waypoint_count=int(scenario["waypoint_count_per_robot"]),
        detection_range_m=float(candidate_config["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(candidate_config["service_yaw_tolerance_deg"])
        ),
        minimum_heading_support_m=float(
            candidate_config["minimum_heading_support_m"]
        ),
    )
    payload = {
        "method": "candidate_graph_finite_value_iteration",
        "candidate_node_count": len(graph.nodes),
        "candidate_edge_count": len(graph.edges),
        "service_contract": {
            "detection_range_m": float(
                candidate_config["service_detection_range_m"]
            ),
            "yaw_tolerance_deg": float(
                candidate_config["service_yaw_tolerance_deg"]
            ),
            "minimum_heading_support_m": float(
                candidate_config["minimum_heading_support_m"]
            ),
        },
        "objective": {
            "makespan_weight": 1.0,
            "total_distance_weight": 0.10,
            "value": plan.objective_value,
            "estimated_makespan_distance_m": (
                plan.estimated_makespan_distance_m
            ),
            "estimated_total_distance_m": plan.estimated_total_distance_m,
        },
        "routes": {
            robot: {
                "assigned_targets": plan.routes[robot].assigned_targets,
                "service_pairs": plan.routes[robot].service_pairs,
                "waypoint_node_ids": plan.routes[robot].waypoint_node_ids,
                "waypoints": plan.routes[robot].waypoints,
                "estimated_distance_m": plan.routes[robot].estimated_distance_m,
            }
            for robot in ROBOT_ORDER
        },
        "normalized_action": plan.normalized_action(fixed.occupancy).tolist(),
    }
    output_path = PROJECT_ROOT / "results" / "surrogate_vi_expert.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for robot in ROBOT_ORDER:
        route = plan.routes[robot]
        print(
            f"{robot}: targets={','.join(route.assigned_targets)} "
            f"estimated_distance_m={route.estimated_distance_m:.6f}"
        )
        for index, point in enumerate(route.waypoints, start=1):
            print(f"  waypoint_{index}: x={point[0]:.6f} y={point[1]:.6f}")
    print(
        f"graph_nodes={len(graph.nodes)} graph_edges={len(graph.edges)} "
        f"objective={plan.objective_value:.6f}"
    )
    print(f"expert_output={output_path}")
    print("generate_vi_expert_result=SUCCEEDED")


if __name__ == "__main__":
    main()
