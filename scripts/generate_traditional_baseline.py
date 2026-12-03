"""Generate the fixed-scene distance-assignment plus open-TSP baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from waypoint_rl.candidates import build_candidate_graph
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.surrogate_vi import ROBOT_ORDER
from waypoint_rl.traditional_routing import (
    TRADITIONAL_METHOD,
    solve_distance_assignment_open_tsp,
    traditional_service_diagnostic,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    scenario = fixed.config["scenario"]
    candidate = fixed.config["candidate_graph"]

    graph_start_ns = time.perf_counter_ns()
    graph = build_candidate_graph(
        fixed.occupancy,
        tuple((robot, fixed.starts[robot]) for robot in ROBOT_ORDER),
        fixed.targets,
        clearance_m=float(scenario["waypoint_clearance_m"]),
        target_view_radius_m=float(candidate["target_view_radius_m"]),
        target_view_samples=int(candidate["target_view_samples"]),
        transit_spacing_m=float(candidate["transit_spacing_m"]),
        max_edge_length_m=float(candidate["max_edge_length_m"]),
    )
    graph_build_time_s = (time.perf_counter_ns() - graph_start_ns) / 1e9

    planner_start_ns = time.perf_counter_ns()
    plan = solve_distance_assignment_open_tsp(
        fixed.occupancy,
        graph,
        fixed.targets,
        waypoint_count=int(scenario["waypoint_count_per_robot"]),
        detection_range_m=float(candidate["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(candidate["service_yaw_tolerance_deg"])
        ),
        minimum_heading_support_m=float(candidate["minimum_heading_support_m"]),
        route_clearance_m=float(scenario["waypoint_clearance_m"]),
    )
    planner_solve_time_s = (time.perf_counter_ns() - planner_start_ns) / 1e9
    action = plan.normalized_action(fixed.occupancy)
    static_validation = fixed.validator.validate(action)
    service_diagnostic = traditional_service_diagnostic(
        plan,
        fixed.targets,
        fixed.occupancy,
        detection_range_m=float(candidate["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(candidate["service_yaw_tolerance_deg"])
        ),
    )
    if not static_validation.valid:
        raise RuntimeError(
            f"Traditional baseline failed static preflight: "
            f"{static_validation.diagnostic}"
        )
    if service_diagnostic is not None:
        raise RuntimeError(
            f"Traditional baseline failed service preflight: {service_diagnostic}"
        )

    payload = {
        "schema_version": 1,
        "method": TRADITIONAL_METHOD,
        "decision_contract": {
            "assignment": "balanced_minimum_depot_distance",
            "capacity_profiles": [[4, 3], [3, 4]],
            "route_order": "exact_open_tsp_without_return",
            "uses_joint_vi_assignment_or_order": False,
            "waypoint_realization": "shared_candidate_graph_fixed_order",
        },
        "candidate_node_count": len(graph.nodes),
        "candidate_edge_count": len(graph.edges),
        "timing": {
            "graph_build_time_s_single_run": graph_build_time_s,
            "planner_solve_time_s_single_run": planner_solve_time_s,
            "formal_repeated_timing_pending": True,
        },
        "service_contract": {
            "detection_range_m": float(candidate["service_detection_range_m"]),
            "yaw_tolerance_deg": float(candidate["service_yaw_tolerance_deg"]),
            "minimum_heading_support_m": float(
                candidate["minimum_heading_support_m"]
            ),
        },
        "assignment": {
            "targets_by_robot": plan.assignment.targets_by_robot,
            "cost_by_robot_m": plan.assignment.cost_by_robot_m,
            "total_cost_m": plan.assignment.total_cost_m,
        },
        "open_tsp": {
            "target_orders": plan.target_orders,
            "estimated_cost_by_robot_m": plan.open_tsp_cost_by_robot_m,
        },
        "realized_objective": {
            "value": plan.realized_plan.objective_value,
            "estimated_makespan_distance_m": (
                plan.realized_plan.estimated_makespan_distance_m
            ),
            "estimated_total_distance_m": (
                plan.realized_plan.estimated_total_distance_m
            ),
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
        "normalized_action": action.tolist(),
        "preflight": {
            "static_valid": True,
            "service_valid": True,
        },
    }
    output = PROJECT_ROOT / "results" / "traditional_distance_tsp_baseline.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for robot in ROBOT_ORDER:
        route = plan.routes[robot]
        print(
            f"{robot}: assignment={','.join(plan.assignment.targets_by_robot[robot])} "
            f"tsp_order={','.join(plan.target_orders[robot])} "
            f"realized_distance_m={route.estimated_distance_m:.6f}"
        )
        for index, (x, y) in enumerate(route.waypoints, start=1):
            print(f"  waypoint_{index}: x={x:.6f} y={y:.6f}")
    print(
        f"traditional_preflight: static_valid=True service_valid=True "
        f"assignment_cost_m={plan.assignment.total_cost_m:.6f} "
        f"graph_build_time_s={graph_build_time_s:.6f} "
        f"planner_solve_time_s={planner_solve_time_s:.6f}"
    )
    print(f"traditional_baseline_output={output}")
    print("generate_traditional_baseline_result=SUCCEEDED")


if __name__ == "__main__":
    main()
