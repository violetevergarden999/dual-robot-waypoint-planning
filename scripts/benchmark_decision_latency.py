"""Measure auditable warm and reinitialized high-level decision latency."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Callable

import numpy as np

from waypoint_rl.candidates import build_candidate_graph, build_nested_candidate_graph
from waypoint_rl.decision_latency import (
    action_sha256,
    file_sha256,
    measure_interleaved,
)
from waypoint_rl.expert import load_expert_artifact, validate_expert_services
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.policy import (
    load_bc_checkpoint,
    make_policy_spaces,
    predict_deterministic_action,
)
from waypoint_rl.surrogate_vi import ROBOT_ORDER, solve_joint_surrogate_vi
from waypoint_rl.traditional_routing import (
    solve_distance_assignment_open_tsp,
    traditional_service_diagnostic,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = (
    "selected_vi",
    "traditional_distance_tsp",
    "bc",
    "block_residual_ppo",
)
NEURAL_METHODS = METHOD_ORDER[2:]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expert",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_expert_selected.json",
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "bc_policy.pt",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models"
            / "skip_aware_block_residual_ppo_signal56_01_policy.pt"
        ),
    )
    parser.add_argument(
        "--warm-repeats",
        "--solver-repeats",
        dest="warm_repeats",
        type=int,
        default=10,
        help="Interleaved warm rounds for all four methods.",
    )
    parser.add_argument(
        "--neural-repeats",
        type=int,
        default=1000,
        help="Additional interleaved BC/PPO forward-pass rounds.",
    )
    parser.add_argument(
        "--cold-repeats",
        type=int,
        default=5,
        help="Interleaved reinitialized end-to-end rounds for all methods.",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "decision_latency_signal56_active_service_01.json"
        ),
    )
    args = parser.parse_args()
    if min(
        args.warm_repeats,
        args.neural_repeats,
        args.cold_repeats,
        args.threads,
    ) < 1:
        parser.error("Repeat counts and threads must be positive.")
    return args


def main() -> None:
    args = parse_arguments()
    import torch as th

    th.set_num_threads(args.threads)
    try:
        th.set_num_interop_threads(args.threads)
    except RuntimeError as error:
        raise RuntimeError(
            "Torch inter-op threads must be configured before parallel work starts."
        ) from error

    fixed = load_fixed_scenario(PROJECT_ROOT)
    selected_payload = json.loads(args.expert.read_text(encoding="utf-8"))
    expert = load_expert_artifact(
        args.expert,
        waypoint_count=fixed.validator.waypoint_count,
    )
    vi_mode, refined_profile_name, refined_distance_weight = _vi_contract(
        selected_payload
    )
    coarse_graph = _build_coarse_graph(fixed)
    selected_vi_graph = (
        coarse_graph
        if vi_mode == "coarse"
        else _build_refined_graph(fixed, refined_profile_name)
    )
    observation_space, action_space = make_policy_spaces(
        fixed.observation,
        waypoint_count=fixed.validator.waypoint_count,
    )
    bc_policy, bc_metadata = load_bc_checkpoint(
        args.bc_checkpoint,
        observation_space,
        action_space,
    )
    ppo_policy, ppo_metadata = load_bc_checkpoint(
        args.ppo_checkpoint,
        observation_space,
        action_space,
    )

    selected_vi_plan = _solve_selected_vi_plan(
        fixed,
        selected_vi_graph,
        refined_distance_weight,
    )
    traditional_plan = _solve_traditional_plan(fixed, coarse_graph)
    preflight_actions = {
        "selected_vi": selected_vi_plan.normalized_action(fixed.occupancy),
        "traditional_distance_tsp": traditional_plan.normalized_action(
            fixed.occupancy
        ),
        "bc": predict_deterministic_action(bc_policy, fixed.observation),
        "block_residual_ppo": predict_deterministic_action(
            ppo_policy,
            fixed.observation,
        ),
    }
    preflight = _preflight(
        fixed,
        expert,
        preflight_actions,
        traditional_plan,
    )

    warm_operations: dict[str, Callable[[], np.ndarray]] = {
        "selected_vi": lambda: _selected_vi_action(
            fixed,
            selected_vi_graph,
            refined_distance_weight,
        ),
        "traditional_distance_tsp": lambda: _traditional_action(
            fixed,
            coarse_graph,
        ),
        "bc": lambda: predict_deterministic_action(
            bc_policy,
            fixed.observation,
        ),
        "block_residual_ppo": lambda: predict_deterministic_action(
            ppo_policy,
            fixed.observation,
        ),
    }
    warm_group = measure_interleaved(
        warm_operations,
        repeats=args.warm_repeats,
        warmups={
            "selected_vi": 1,
            "traditional_distance_tsp": 1,
            "bc": 20,
            "block_residual_ppo": 20,
        },
    )
    neural_group = measure_interleaved(
        {name: warm_operations[name] for name in NEURAL_METHODS},
        repeats=args.neural_repeats,
        warmups=50,
    )
    cold_operations: dict[str, Callable[[], np.ndarray]] = {
        "selected_vi": lambda: _cold_selected_vi(
            vi_mode,
            refined_profile_name,
            refined_distance_weight,
        ),
        "traditional_distance_tsp": _cold_traditional,
        "bc": lambda: _cold_neural(args.bc_checkpoint),
        "block_residual_ppo": lambda: _cold_neural(args.ppo_checkpoint),
    }
    cold_group = measure_interleaved(
        cold_operations,
        repeats=args.cold_repeats,
        warmups=0,
    )

    output = {
        "schema_version": 2,
        "contract": {
            "decision_output": (
                "Every timed operation returns the final normalized 40-D joint "
                "waypoint action. Static/service validity is checked once outside "
                "the timed regions."
            ),
            "warm": (
                "Scenario, observation, candidate graph and neural model are "
                "already loaded. Measure one solve-to-action or forward-to-action."
            ),
            "cold": (
                "Reinitialize the scenario/observation and each method's graph or "
                "model for every decision. Python imports and ROS/Gazebo/Nav2 "
                "startup are excluded; operating-system filesystem caches are not "
                "flushed."
            ),
            "neural_microbenchmark": (
                "Additional preloaded BC/PPO forward-to-action comparison; not a "
                "replacement for the four-method warm benchmark."
            ),
            "ordering": "Cyclic method rotation within every timing group.",
            "wall_clock": "time.perf_counter_ns",
            "process_cpu": "time.process_time_ns",
            "garbage_collection": "Disabled only during measured schedules.",
            "navigation_runtime_cpu": (
                "Out of scope because all methods share Gazebo, localization and "
                "Nav2 after the high-level decision."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "torch": th.__version__,
            "torch_num_threads": th.get_num_threads(),
            "torch_num_interop_threads": th.get_num_interop_threads(),
        },
        "artifacts": _artifact_manifest(args, fixed),
        "selected_vi_contract": {
            "graph_mode": vi_mode,
            "profile": refined_profile_name,
            "solver_total_distance_weight": refined_distance_weight,
            "candidate_nodes": len(selected_vi_graph.nodes),
            "candidate_edges": len(selected_vi_graph.edges),
        },
        "policy_metadata": {
            "bc": _metadata_contract(bc_metadata),
            "block_residual_ppo": _metadata_contract(ppo_metadata),
        },
        "preflight": preflight,
        "warm": warm_group["methods"],
        "warm_schedule": _schedule_contract(warm_group),
        "neural_microbenchmark": neural_group["methods"],
        "neural_microbenchmark_schedule": _schedule_contract(neural_group),
        "cold": cold_group["methods"],
        "cold_schedule": _schedule_contract(cold_group),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _print_group("warm", output["warm"])
    _print_group("neural_microbenchmark", output["neural_microbenchmark"])
    _print_group("cold", output["cold"])
    print(f"decision_latency_output={args.output.resolve()}")
    print("benchmark_decision_latency_result=SUCCEEDED")


def _preflight(fixed, expert, actions, traditional_plan) -> dict[str, object]:
    candidate = fixed.config["candidate_graph"]
    result: dict[str, object] = {}
    for method, action in actions.items():
        normalized = np.asarray(action, dtype=np.float32).reshape(-1)
        static = fixed.validator.validate(normalized)
        if method == "traditional_distance_tsp":
            diagnostic = traditional_service_diagnostic(
                traditional_plan,
                fixed.targets,
                fixed.occupancy,
                detection_range_m=float(candidate["service_detection_range_m"]),
                yaw_tolerance_rad=math.radians(
                    float(candidate["service_yaw_tolerance_deg"])
                ),
            )
            service_valid = diagnostic is None
        else:
            service = validate_expert_services(
                static,
                expert,
                fixed.targets,
                fixed.occupancy,
                detection_range_m=float(candidate["service_detection_range_m"]),
                yaw_tolerance_rad=math.radians(
                    float(candidate["service_yaw_tolerance_deg"])
                ),
            )
            diagnostic = service.diagnostic
            service_valid = service.valid
        result[method] = {
            "action_dimension": int(normalized.size),
            "action_sha256_float32_le": action_sha256(normalized),
            "static_valid": static.valid,
            "service_valid": service_valid,
            "diagnostic": diagnostic,
            "max_abs_shift_from_selected_vi": float(
                np.max(np.abs(normalized - expert.normalized_action))
            ),
        }
        if normalized.shape != (40,) or not static.valid or not service_valid:
            raise RuntimeError(
                f"{method} failed latency preflight: shape={normalized.shape} "
                f"static={static.diagnostic} service={diagnostic}"
            )
        print(
            f"decision_latency_preflight: method={method} "
            f"static_valid={static.valid} service_valid={service_valid} "
            f"action_sha256={action_sha256(normalized)}"
        )
    return result


def _print_group(mode: str, methods: object) -> None:
    assert isinstance(methods, dict)
    for method, raw_result in methods.items():
        assert isinstance(raw_result, dict)
        wall = raw_result["wall_time_ms"]
        cpu = raw_result["process_cpu_time_ms"]
        assert isinstance(wall, dict) and isinstance(cpu, dict)
        print(
            f"decision_latency: mode={mode} method={method} "
            f"repeats={raw_result['repeats']} "
            f"wall_median_ms={wall['median']:.6f} "
            f"wall_mean_ms={wall['mean']:.6f} "
            f"wall_p95_ms={wall['p95']:.6f} "
            f"cpu_median_ms={cpu['median']:.6f}"
        )


def _schedule_contract(group: dict[str, object]) -> dict[str, object]:
    return {
        "method_order": group["method_order"],
        "schedule": group["schedule"],
    }


def _artifact_manifest(args: argparse.Namespace, fixed) -> dict[str, object]:
    import yaml

    scenario_path = PROJECT_ROOT / "configs" / "scenario.yaml"
    map_yaml_path = PROJECT_ROOT / str(fixed.config["scenario"]["map_yaml"])
    map_payload = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8"))
    map_image_path = map_yaml_path.parent / str(map_payload["image"])
    paths = {
        "selected_vi_expert": args.expert,
        "bc_checkpoint": args.bc_checkpoint,
        "ppo_checkpoint": args.ppo_checkpoint,
        "scenario_config": scenario_path,
        "map_yaml": map_yaml_path,
        "map_image": map_image_path,
        "benchmark_source": Path(__file__),
        "vi_source": PROJECT_ROOT / "src" / "waypoint_rl" / "surrogate_vi.py",
        "traditional_source": (
            PROJECT_ROOT / "src" / "waypoint_rl" / "traditional_routing.py"
        ),
        "policy_source": PROJECT_ROOT / "src" / "waypoint_rl" / "policy.py",
    }
    return {
        name: {
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in paths.items()
    }


def _metadata_contract(metadata: dict[str, Any]) -> dict[str, object]:
    retained = (
        "action_dimension",
        "log_std_init",
        "learning_rate",
        "training_method",
        "skip_aware_target",
        "execution_contract",
    )
    return {key: metadata[key] for key in retained if key in metadata}


def _build_coarse_graph(fixed):
    scenario = fixed.config["scenario"]
    candidate = fixed.config["candidate_graph"]
    return build_candidate_graph(
        fixed.occupancy,
        tuple((robot, fixed.starts[robot]) for robot in ROBOT_ORDER),
        fixed.targets,
        clearance_m=float(scenario["waypoint_clearance_m"]),
        target_view_radius_m=float(candidate["target_view_radius_m"]),
        target_view_samples=int(candidate["target_view_samples"]),
        transit_spacing_m=float(candidate["transit_spacing_m"]),
        max_edge_length_m=float(candidate["max_edge_length_m"]),
    )


def _build_refined_graph(fixed, profile_name: str | None):
    if profile_name is None:
        raise ValueError("A refined graph requires a profile name.")
    scenario = fixed.config["scenario"]
    profile = fixed.config["refined_vi"]["graph_profiles"][profile_name]
    return build_nested_candidate_graph(
        fixed.occupancy,
        tuple((robot, fixed.starts[robot]) for robot in ROBOT_ORDER),
        fixed.targets,
        clearance_m=float(scenario["waypoint_clearance_m"]),
        target_view_radii_m=profile["target_view_radii_m"],
        target_view_sample_counts=profile["target_view_sample_counts"],
        transit_spacings_m=profile["transit_spacings_m"],
        max_edge_length_m=float(profile["max_edge_length_m"]),
    )


def _solve_selected_vi_plan(fixed, graph, distance_weight: float):
    scenario = fixed.config["scenario"]
    candidate = fixed.config["candidate_graph"]
    return solve_joint_surrogate_vi(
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
        makespan_weight=1.0,
        total_distance_weight=distance_weight,
    )


def _solve_traditional_plan(fixed, graph):
    scenario = fixed.config["scenario"]
    candidate = fixed.config["candidate_graph"]
    return solve_distance_assignment_open_tsp(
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


def _selected_vi_action(fixed, graph, distance_weight: float) -> np.ndarray:
    return _solve_selected_vi_plan(
        fixed,
        graph,
        distance_weight,
    ).normalized_action(fixed.occupancy)


def _traditional_action(fixed, graph) -> np.ndarray:
    return _solve_traditional_plan(fixed, graph).normalized_action(fixed.occupancy)


def _cold_selected_vi(
    mode: str,
    profile_name: str | None,
    distance_weight: float,
) -> np.ndarray:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    graph = (
        _build_coarse_graph(fixed)
        if mode == "coarse"
        else _build_refined_graph(fixed, profile_name)
    )
    return _selected_vi_action(fixed, graph, distance_weight)


def _vi_contract(payload: dict[str, object]) -> tuple[str, str | None, float]:
    generation = payload.get("generation")
    if isinstance(generation, dict):
        sources = generation.get("sources")
        if isinstance(sources, list) and sources and isinstance(sources[0], dict):
            source = sources[0]
            return (
                "refined",
                str(source["graph_profile"]),
                float(source["solver_total_distance_weight"]),
            )
    objective = payload.get("objective")
    if not isinstance(objective, dict) or "total_distance_weight" not in objective:
        raise ValueError("Selected VI artifact has no reproducible solver contract.")
    return "coarse", None, float(objective["total_distance_weight"])


def _cold_traditional() -> np.ndarray:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    return _traditional_action(fixed, _build_coarse_graph(fixed))


def _cold_neural(checkpoint: Path) -> np.ndarray:
    fixed = load_fixed_scenario(PROJECT_ROOT)
    observation_space, action_space = make_policy_spaces(
        fixed.observation,
        waypoint_count=fixed.validator.waypoint_count,
    )
    policy, _ = load_bc_checkpoint(checkpoint, observation_space, action_space)
    return predict_deterministic_action(policy, fixed.observation)


if __name__ == "__main__":
    main()
