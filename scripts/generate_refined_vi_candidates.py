"""Generate nested-graph VI candidates without replacing the frozen expert."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from waypoint_rl.candidates import build_nested_candidate_graph
from waypoint_rl.expert import ExpertArtifact, validate_expert_services
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.refined_vi import (
    ExecutionProxyWeights,
    planning_yaw_tolerance_rad,
    proxy_to_payload,
    score_execution_proxy,
)
from waypoint_rl.surrogate_vi import ROBOT_ORDER, SurrogateExpertPlan, solve_joint_surrogate_vi


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHOD = "candidate_graph_finite_value_iteration"


def main() -> None:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    scenario = fixed.config["scenario"]
    service = fixed.config["candidate_graph"]
    refined = fixed.config["refined_vi"]
    contract_yaw_tolerance_rad = math.radians(
        float(service["service_yaw_tolerance_deg"])
    )
    service_heading_margin_deg = float(refined["service_heading_margin_deg"])
    solve_yaw_tolerance_rad = planning_yaw_tolerance_rad(
        contract_yaw_tolerance_rad,
        math.radians(service_heading_margin_deg),
    )
    print(
        "refined_vi_heading_contract: "
        f"runtime_gate_deg={math.degrees(contract_yaw_tolerance_rad):.3f} "
        f"required_margin_deg={service_heading_margin_deg:.3f} "
        f"planning_limit_deg={math.degrees(solve_yaw_tolerance_rad):.3f}"
    )
    weights = ExecutionProxyWeights(
        nominal_linear_speed_mps=float(
            fixed.config["trajectory_metrics"]["nominal_linear_speed_mps"]
        ),
        turn_time_s_per_rad=float(refined["proxy_turn_time_s_per_rad"]),
        waypoint_overhead_s=float(refined["proxy_waypoint_overhead_s"]),
        total_distance_weight_s_per_m=float(
            refined["proxy_total_distance_weight_s_per_m"]
        ),
    )
    candidate_directory = PROJECT_ROOT / "results" / "refined_vi_candidates"
    candidate_directory.mkdir(parents=True, exist_ok=True)

    unique: dict[bytes, dict[str, object]] = {}
    failures: list[dict[str, str]] = []
    for profile_name, profile in refined["graph_profiles"].items():
        graph_started_ns = time.perf_counter_ns()
        graph = build_nested_candidate_graph(
            fixed.occupancy,
            tuple((robot, fixed.starts[robot]) for robot in ROBOT_ORDER),
            fixed.targets,
            clearance_m=float(scenario["waypoint_clearance_m"]),
            target_view_radii_m=tuple(
                float(value) for value in profile["target_view_radii_m"]
            ),
            target_view_sample_counts=tuple(
                int(value) for value in profile["target_view_sample_counts"]
            ),
            transit_spacings_m=tuple(
                float(value) for value in profile["transit_spacings_m"]
            ),
            max_edge_length_m=float(profile["max_edge_length_m"]),
        )
        graph_time_s = (time.perf_counter_ns() - graph_started_ns) / 1e9
        print(
            f"refined_vi_graph={profile_name} nodes={len(graph.nodes)} "
            f"edges={len(graph.edges)} build_time_s={graph_time_s:.6f}"
        )
        for distance_weight in refined["solver_total_distance_weights"]:
            solve_started_ns = time.perf_counter_ns()
            try:
                plan = solve_joint_surrogate_vi(
                    fixed.occupancy,
                    graph,
                    fixed.targets,
                    waypoint_count=int(scenario["waypoint_count_per_robot"]),
                    detection_range_m=float(service["service_detection_range_m"]),
                    yaw_tolerance_rad=solve_yaw_tolerance_rad,
                    minimum_heading_support_m=float(
                        service["minimum_heading_support_m"]
                    ),
                    route_clearance_m=float(scenario["waypoint_clearance_m"]),
                    makespan_weight=1.0,
                    total_distance_weight=float(distance_weight),
                )
            except RuntimeError as error:
                failures.append(
                    {
                        "profile": str(profile_name),
                        "total_distance_weight": str(distance_weight),
                        "error": str(error),
                    }
                )
                print(
                    f"refined_vi_infeasible profile={profile_name} "
                    f"distance_weight={distance_weight} error={error}"
                )
                continue
            solve_time_s = (time.perf_counter_ns() - solve_started_ns) / 1e9
            action = plan.normalized_action(fixed.occupancy)
            static_validation = fixed.validator.validate(action)
            expert = _expert_from_plan(plan, action)
            margin_validation = validate_expert_services(
                static_validation,
                expert,
                fixed.targets,
                fixed.occupancy,
                detection_range_m=float(service["service_detection_range_m"]),
                yaw_tolerance_rad=solve_yaw_tolerance_rad,
            )
            if not margin_validation.valid:
                raise RuntimeError(
                    "Refined VI produced a route without the required heading margin: "
                    f"{margin_validation.diagnostic}"
                )
            proxy = score_execution_proxy(plan, fixed.starts, weights=weights)
            key = np.round(action.astype(np.float64), decimals=7).tobytes()
            source = {
                "graph_profile": str(profile_name),
                "solver_total_distance_weight": float(distance_weight),
                "graph_node_count": len(graph.nodes),
                "graph_edge_count": len(graph.edges),
                "graph_build_time_s": graph_time_s,
                "solver_time_s": solve_time_s,
            }
            existing = unique.get(key)
            if existing is None:
                unique[key] = {
                    "plan": plan,
                    "action": action,
                    "proxy": proxy,
                    "sources": [source],
                }
            else:
                existing["sources"].append(source)  # type: ignore[index,union-attr]
            print(
                f"refined_vi_solution profile={profile_name} "
                f"distance_weight={float(distance_weight):.3f} "
                f"proxy={proxy.score:.6f} solve_time_s={solve_time_s:.6f}"
            )

    ranked = sorted(
        unique.values(),
        key=lambda item: (
            item["proxy"].score,  # type: ignore[union-attr]
            item["plan"].objective_value,  # type: ignore[union-attr]
            tuple(float(value) for value in item["action"]),  # type: ignore[union-attr]
        ),
    )
    if not ranked:
        raise RuntimeError("No refined VI candidate was generated.")
    summary_candidates: list[dict[str, object]] = []
    for rank, item in enumerate(ranked, start=1):
        plan = item["plan"]
        action = item["action"]
        proxy = item["proxy"]
        assert isinstance(plan, SurrogateExpertPlan)
        candidate_id = f"refined_vi_{rank:02d}"
        artifact_path = candidate_directory / f"{candidate_id}.json"
        payload = _plan_payload(
            plan,
            action,
            candidate_id=candidate_id,
            sources=item["sources"],
            proxy_payload=proxy_to_payload(proxy),  # type: ignore[arg-type]
            service_config=service,
            service_heading_margin_deg=service_heading_margin_deg,
        )
        artifact_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        candidate_summary = {
            "candidate_id": candidate_id,
            "rank": rank,
            "artifact": str(artifact_path.relative_to(PROJECT_ROOT)),
            "proxy": payload["execution_proxy"],
            "objective": payload["objective"],
            "sources": item["sources"],
            "routes": {
                robot: {
                    "assigned_targets": plan.routes[robot].assigned_targets,
                    "waypoints": plan.routes[robot].waypoints,
                }
                for robot in ROBOT_ORDER
            },
            "normalized_action": action.tolist(),
        }
        summary_candidates.append(candidate_summary)
        print(
            f"refined_vi_candidate={candidate_id} proxy={proxy.score:.6f} "
            f"artifact={artifact_path}"
        )

    output = PROJECT_ROOT / "results" / "refined_vi_candidates.json"
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "method": "nested_candidate_graph_vi_sweep",
                "original_map_is_geometry_truth": True,
                "service_heading_margin_deg": service_heading_margin_deg,
                "planning_yaw_tolerance_deg": math.degrees(
                    solve_yaw_tolerance_rad
                ),
                "execution_proxy_weights": {
                    "nominal_linear_speed_mps": weights.nominal_linear_speed_mps,
                    "turn_time_s_per_rad": weights.turn_time_s_per_rad,
                    "waypoint_overhead_s": weights.waypoint_overhead_s,
                    "total_distance_weight_s_per_m": (
                        weights.total_distance_weight_s_per_m
                    ),
                },
                "candidate_count": len(summary_candidates),
                "pilot_candidate_count": min(
                    int(refined["pilot_candidate_count"]),
                    len(summary_candidates),
                ),
                "candidates": summary_candidates,
                "infeasible_combinations": failures,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"refined_vi_candidate_count={len(summary_candidates)}")
    print(f"refined_vi_candidates_output={output}")
    print("generate_refined_vi_candidates_result=SUCCEEDED")


def _expert_from_plan(
    plan: SurrogateExpertPlan,
    action: np.ndarray,
) -> ExpertArtifact:
    return ExpertArtifact(
        normalized_action=action,
        routes={robot: plan.routes[robot].waypoints for robot in ROBOT_ORDER},
        assigned_targets={
            robot: plan.routes[robot].assigned_targets for robot in ROBOT_ORDER
        },
        service_waypoint_indices={
            robot: tuple(
                plan.routes[robot].waypoint_node_ids.index(viewpoint_id)
                for viewpoint_id, _ in plan.routes[robot].service_pairs
            )
            for robot in ROBOT_ORDER
        },
        objective_value=plan.objective_value,
    )


def _plan_payload(
    plan: SurrogateExpertPlan,
    action: np.ndarray,
    *,
    candidate_id: str,
    sources: object,
    proxy_payload: dict[str, object],
    service_config: dict[str, object],
    service_heading_margin_deg: float,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "method": METHOD,
        "candidate_id": candidate_id,
        "generation": {
            "kind": "nested_candidate_graph_vi_sweep",
            "sources": sources,
            "original_map_is_geometry_truth": True,
            "service_heading_margin_deg": service_heading_margin_deg,
        },
        "service_contract": {
            "detection_range_m": float(service_config["service_detection_range_m"]),
            "yaw_tolerance_deg": float(service_config["service_yaw_tolerance_deg"]),
            "required_heading_margin_deg": service_heading_margin_deg,
            "planning_yaw_tolerance_deg": (
                float(service_config["service_yaw_tolerance_deg"])
                - service_heading_margin_deg
            ),
            "minimum_heading_support_m": float(
                service_config["minimum_heading_support_m"]
            ),
        },
        "objective": {
            "value": plan.objective_value,
            "estimated_makespan_distance_m": plan.estimated_makespan_distance_m,
            "estimated_total_distance_m": plan.estimated_total_distance_m,
        },
        "execution_proxy": proxy_payload,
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
            "service_heading_margin_valid": True,
        },
    }


if __name__ == "__main__":
    main()
