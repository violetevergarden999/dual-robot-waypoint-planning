"""Run a small Gazebo pilot over the highest-ranked refined VI candidates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from typing import Any

from waypoint_rl.benchmark import (
    cyclic_policy_schedule,
    make_episode_record,
    summarize_benchmark,
)
from waypoint_rl.expert import load_expert_artifact, validate_expert_services
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.gym_env import SingleDecisionWaypointEnv
from waypoint_rl.refined_vi import planning_yaw_tolerance_rad
from waypoint_rl_sim.fixed_backend import build_fixed_ros_backend


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_candidates.json",
    )
    parser.add_argument("--candidate-count", type=int, default=None)
    parser.add_argument("--runs-per-candidate", type=int, default=1)
    parser.add_argument(
        "--incumbent",
        type=Path,
        default=PROJECT_ROOT / "results" / "surrogate_vi_expert.json",
    )
    parser.add_argument(
        "--episode-log",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_episodes.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_summary.json",
    )
    parser.add_argument(
        "--selected-artifact",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_expert_selected.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.runs_per_candidate < 1:
        raise ValueError("runs-per-candidate must be positive.")
    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Refined VI candidate file contains no candidates.")
    requested_count = (
        int(payload["pilot_candidate_count"])
        if args.candidate_count is None
        else args.candidate_count
    )
    if requested_count < 1:
        raise ValueError("candidate-count must be positive.")
    selected_candidates = candidates[: min(requested_count, len(candidates))]

    fixed = load_fixed_scenario(PROJECT_ROOT)
    scenario = fixed.config["scenario"]
    service = fixed.config["candidate_graph"]
    refined = fixed.config["refined_vi"]
    contract_yaw_tolerance_rad = math.radians(
        float(service["service_yaw_tolerance_deg"])
    )
    margin_yaw_tolerance_rad = planning_yaw_tolerance_rad(
        contract_yaw_tolerance_rad,
        math.radians(float(refined["service_heading_margin_deg"])),
    )
    policies: dict[str, dict[str, Any]] = {}
    incumbent_id = "coarse_vi_incumbent"
    incumbent = load_expert_artifact(
        args.incumbent,
        waypoint_count=int(scenario["waypoint_count_per_robot"]),
    )
    incumbent_validation = validate_expert_services(
        fixed.validator.validate(incumbent.normalized_action),
        incumbent,
        fixed.targets,
        fixed.occupancy,
        detection_range_m=float(service["service_detection_range_m"]),
        yaw_tolerance_rad=contract_yaw_tolerance_rad,
    )
    if not incumbent_validation.valid:
        raise RuntimeError(
            "Coarse VI incumbent failed pilot preflight: "
            f"{incumbent_validation.diagnostic}"
        )
    incumbent_margin_validation = validate_expert_services(
        fixed.validator.validate(incumbent.normalized_action),
        incumbent,
        fixed.targets,
        fixed.occupancy,
        detection_range_m=float(service["service_detection_range_m"]),
        yaw_tolerance_rad=margin_yaw_tolerance_rad,
    )
    policies[incumbent_id] = {
        "action": incumbent.normalized_action,
        "artifact": args.incumbent,
        "proxy": None,
        "heading_margin_valid": incumbent_margin_validation.valid,
    }
    print(
        "refined_vi_pilot_preflight: candidate=coarse_vi_incumbent "
        "proxy=not_available static_valid=True service_valid=True "
        f"heading_margin_valid={incumbent_margin_validation.valid}"
    )
    for candidate in selected_candidates:
        candidate_id = str(candidate["candidate_id"])
        artifact_path = PROJECT_ROOT / str(candidate["artifact"])
        expert = load_expert_artifact(
            artifact_path,
            waypoint_count=int(scenario["waypoint_count_per_robot"]),
        )
        static_validation = fixed.validator.validate(expert.normalized_action)
        validation = validate_expert_services(
            static_validation,
            expert,
            fixed.targets,
            fixed.occupancy,
            detection_range_m=float(service["service_detection_range_m"]),
            yaw_tolerance_rad=contract_yaw_tolerance_rad,
        )
        if not validation.valid:
            raise RuntimeError(
                f"{candidate_id} failed pilot preflight: {validation.diagnostic}"
            )
        margin_validation = validate_expert_services(
            static_validation,
            expert,
            fixed.targets,
            fixed.occupancy,
            detection_range_m=float(service["service_detection_range_m"]),
            yaw_tolerance_rad=margin_yaw_tolerance_rad,
        )
        if not margin_validation.valid:
            raise RuntimeError(
                f"{candidate_id} lost its generated heading margin: "
                f"{margin_validation.diagnostic}"
            )
        policies[candidate_id] = {
            "action": expert.normalized_action,
            "artifact": artifact_path,
            "proxy": candidate["proxy"],
            "heading_margin_valid": True,
        }
        print(
            f"refined_vi_pilot_preflight: candidate={candidate_id} "
            f"proxy={float(candidate['proxy']['score']):.6f} "
            "static_valid=True service_valid=True heading_margin_valid=True"
        )

    policy_order = tuple(policies)
    schedule = cyclic_policy_schedule(policy_order, args.runs_per_candidate)
    args.episode_log.parent.mkdir(parents=True, exist_ok=True)
    args.episode_log.write_text("", encoding="utf-8")
    records: list[dict[str, Any]] = []
    backend = build_fixed_ros_backend(fixed)
    env = SingleDecisionWaypointEnv(
        fixed.observation,
        fixed.validator,
        backend,
        total_target_count=len(fixed.targets),
    )
    try:
        for round_index, policy in schedule:
            _, reset_info = env.reset()
            _, reward, terminated, truncated, info = env.step(
                policies[policy]["action"]
            )
            record = make_episode_record(
                sequence=len(records) + 1,
                round_index=round_index,
                policy=policy,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
                reset_info=reset_info,
            )
            records.append(record)
            with args.episode_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"refined_vi_pilot_episode={record['sequence']} "
                f"round={round_index} candidate={policy} "
                f"reward={record['reward']:.6f} outcome={record['outcome']} "
                f"targets={record['target_count']}/{record['total_target_count']} "
                f"time_s={record['elapsed_sim_time_s']:.3f} "
                f"length_m={record['total_length_m']:.6f} "
                f"failure_reason={record['failure_reason']}"
            )
    finally:
        env.close()

    summaries = summarize_benchmark(records, policy_order)
    successful = [
        policy for policy in policy_order if summaries[policy]["successes"] > 0
    ]
    runtime_winner = (
        None
        if not successful
        else max(successful, key=lambda policy: _selection_key(summaries[policy]))
    )
    eligible = [
        policy
        for policy in successful
        if bool(policies[policy]["heading_margin_valid"])
    ]
    if not eligible:
        selected_policy = None
    else:
        selected_policy = max(
            eligible,
            key=lambda policy: _selection_key(summaries[policy]),
        )
        args.selected_artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(policies[selected_policy]["artifact"], args.selected_artifact)

    summary_payload = {
        "schema_version": 1,
        "candidate_source": str(args.candidates),
        "runs_per_candidate": args.runs_per_candidate,
        "policy_order": policy_order,
        "selection_rule": (
            "heading_margin_eligible_then_success_rate_desc_reward_mean_desc_"
            "success_time_mean_asc_success_length_mean_asc"
        ),
        "runtime_winner": runtime_winner,
        "selected_candidate": selected_policy,
        "selected_artifact": (
            str(args.selected_artifact) if selected_policy is not None else None
        ),
        "candidate_proxy": {
            policy: policies[policy]["proxy"] for policy in policy_order
        },
        "heading_margin_valid": {
            policy: bool(policies[policy]["heading_margin_valid"])
            for policy in policy_order
        },
        "result": summaries,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for policy in policy_order:
        result = summaries[policy]
        print(
            f"refined_vi_pilot_summary: candidate={policy} "
            f"success={result['successes']}/{result['episodes']} "
            f"reward_mean={result['reward']['mean']} "
            f"time_mean_s={result['successful_elapsed_sim_time_s']['mean']} "
            f"length_mean_m={result['successful_total_length_m']['mean']}"
        )
    print(f"refined_vi_pilot_runtime_winner={runtime_winner}")
    print(f"refined_vi_pilot_selected={selected_policy}")
    print(f"refined_vi_pilot_summary_file={args.summary}")
    print(
        "refined_vi_pilot_result="
        + ("SUCCEEDED" if selected_policy is not None else "FAILED")
    )
    if selected_policy is None:
        raise SystemExit(1)


def _selection_key(summary: dict[str, Any]) -> tuple[float, float, float, float]:
    reward = summary["reward"]["mean"]
    elapsed = summary["successful_elapsed_sim_time_s"]["mean"]
    length = summary["successful_total_length_m"]["mean"]
    return (
        float(summary["success_rate"]),
        float("-inf") if reward is None else float(reward),
        float("-inf") if elapsed is None else -float(elapsed),
        float("-inf") if length is None else -float(length),
    )


if __name__ == "__main__":
    main()
