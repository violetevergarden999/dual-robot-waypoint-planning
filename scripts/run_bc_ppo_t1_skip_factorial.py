"""Run a matched 2x2 BC/PPO by T1 support-skip diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import traceback

import numpy as np

from waypoint_rl.benchmark import (
    classify_skip_intervention,
    cyclic_policy_schedule,
    factorial_interaction_differences,
    make_episode_record,
    numeric_summary,
    paired_policy_differences,
    summarize_policy_records,
    validate_resume_prefix,
)
from waypoint_rl.expert import (
    ExpertArtifact,
    load_expert_artifact,
    service_support_waypoint_map,
    validate_expert_services,
)
from waypoint_rl.episode import ActionValidationResult
from waypoint_rl.fixed_scenario import FixedScenario, load_fixed_scenario
from waypoint_rl.gym_env import SingleDecisionWaypointEnv
from waypoint_rl.policy import (
    load_bc_checkpoint,
    make_policy_spaces,
    predict_deterministic_action,
)
from waypoint_rl_sim.diagnostic_trace import json_safe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_ORDER = (
    "bc",
    "bc_t1_skip",
    "block_residual_ppo",
    "block_residual_ppo_t1_skip",
)
SKIP_POLICIES = frozenset(("bc_t1_skip", "block_residual_ppo_t1_skip"))
ACTION_SOURCE = {
    "bc": "bc",
    "bc_t1_skip": "bc",
    "block_residual_ppo": "block_residual_ppo",
    "block_residual_ppo_t1_skip": "block_residual_ppo",
}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def next_detail_path(output_dir: Path, sequence: int, policy: str) -> Path:
    base = output_dir / f"episode_{sequence:03d}_{policy}.json"
    if not base.exists():
        return base
    attempt = 1
    while True:
        candidate = output_dir / (
            f"episode_{sequence:03d}_{policy}_retry_{attempt:02d}.json"
        )
        if not candidate.exists():
            return candidate
        attempt += 1


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Matched rounds; four frozen-action episodes are run per round.",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Validate actions and write a manifest without importing ROS.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an exact incomplete schedule prefix in --output-dir.",
    )
    parser.add_argument(
        "--expert",
        type=Path,
        default=PROJECT_ROOT / "results/refined_vi_expert_selected.json",
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models/bc_policy.pt",
    )
    parser.add_argument(
        "--ppo-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "models/block_residual_ppo_coarse_224_policy.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results/bc_ppo_t1_skip_factorial",
    )
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2 for matched statistics")
    if args.offline_only and args.resume:
        parser.error("--offline-only and --resume cannot be combined")
    return args


def validate_frozen_action(
    action: np.ndarray,
    *,
    fixed: FixedScenario,
    expert: ExpertArtifact,
) -> tuple[ActionValidationResult, ActionValidationResult]:
    validation = fixed.validator.validate(action)
    candidates = fixed.config["candidate_graph"]
    service = validate_expert_services(
        validation,
        expert,
        fixed.targets,
        fixed.occupancy,
        detection_range_m=float(candidates["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(candidates["service_yaw_tolerance_deg"])
        ),
    )
    return validation, service


def pair_contrast(
    rows: list[dict],
    *,
    minuend: str,
    subtrahend: str,
) -> dict:
    return {
        "sign_convention": f"{minuend} minus {subtrahend}",
        "reward_all_complete_rounds": numeric_summary(
            paired_policy_differences(
                rows,
                minuend_policy=minuend,
                subtrahend_policy=subtrahend,
                field="reward",
            )
        ),
        "reward_both_success": numeric_summary(
            paired_policy_differences(
                rows,
                minuend_policy=minuend,
                subtrahend_policy=subtrahend,
                field="reward",
                require_both_success=True,
            )
        ),
        "elapsed_sim_time_s_both_success": numeric_summary(
            paired_policy_differences(
                rows,
                minuend_policy=minuend,
                subtrahend_policy=subtrahend,
                field="elapsed_sim_time_s",
                require_both_success=True,
            )
        ),
        "total_length_m_both_success": numeric_summary(
            paired_policy_differences(
                rows,
                minuend_policy=minuend,
                subtrahend_policy=subtrahend,
                field="total_length_m",
                require_both_success=True,
            )
        ),
    }


def interaction_contrast(rows: list[dict]) -> dict:
    arguments = {
        "joint_policy": "block_residual_ppo_t1_skip",
        "policy_only": "block_residual_ppo",
        "intervention_only": "bc_t1_skip",
        "control": "bc",
    }
    return {
        "sign_convention": (
            "(block_residual_ppo_t1_skip - block_residual_ppo) - "
            "(bc_t1_skip - bc)"
        ),
        "reward_all_complete_rounds": numeric_summary(
            factorial_interaction_differences(
                rows,
                field="reward",
                **arguments,
            )
        ),
        "reward_all_success": numeric_summary(
            factorial_interaction_differences(
                rows,
                field="reward",
                require_all_success=True,
                **arguments,
            )
        ),
        "elapsed_sim_time_s_all_success": numeric_summary(
            factorial_interaction_differences(
                rows,
                field="elapsed_sim_time_s",
                require_all_success=True,
                **arguments,
            )
        ),
        "total_length_m_all_success": numeric_summary(
            factorial_interaction_differences(
                rows,
                field="total_length_m",
                require_all_success=True,
                **arguments,
            )
        ),
    }


def main() -> None:
    args = parse_arguments()
    fixed = load_fixed_scenario(PROJECT_ROOT)
    expert = load_expert_artifact(
        args.expert,
        waypoint_count=fixed.validator.waypoint_count,
    )
    spaces = make_policy_spaces(
        fixed.observation,
        waypoint_count=fixed.validator.waypoint_count,
    )

    checkpoint_paths = {
        "bc": args.bc_checkpoint,
        "block_residual_ppo": args.ppo_checkpoint,
    }
    actions: dict[str, np.ndarray] = {}
    preflight: dict[str, dict] = {}
    for name, path in checkpoint_paths.items():
        policy, _ = load_bc_checkpoint(path, *spaces)
        action = predict_deterministic_action(policy, fixed.observation)
        validation, service = validate_frozen_action(
            action,
            fixed=fixed,
            expert=expert,
        )
        preflight[name] = {
            "static_valid": validation.valid,
            "service_valid": service.valid,
            "diagnostic": service.diagnostic,
        }
        print(
            "factorial_preflight: "
            f"action={name} static_valid={validation.valid} "
            f"service_valid={service.valid}",
            flush=True,
        )
        if not validation.valid or not service.valid:
            raise ValueError(
                f"Frozen action is invalid for {name}: {service.diagnostic}"
            )
        actions[name] = action.copy()

    skip_rules = service_support_waypoint_map(expert, target_ids=("T1",))
    if len(skip_rules) != 1:
        raise ValueError(
            f"Expected exactly one T1 support rule, received {skip_rules}"
        )
    (skip_robot, skip_index), skip_target = next(iter(skip_rules.items()))
    schedule = cyclic_policy_schedule(POLICY_ORDER, args.runs)
    artifacts = {
        name: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in {**checkpoint_paths, "expert": args.expert}.items()
    }
    manifest_payload = json_safe(
        {
            "schema_version": 2,
            "reset_protocol": "continuous_stop_v1",
            "purpose": (
                "matched 2x2 BC/PPO by T1 support-skip diagnostic; frozen "
                "deterministic actions; no training or final evaluation"
            ),
            "runs_per_arm": args.runs,
            "total_scheduled_episodes": len(schedule),
            "policy_order": list(POLICY_ORDER),
            "schedule": [list(item) for item in schedule],
            "factors": {
                policy: {
                    "action_source": ACTION_SOURCE[policy],
                    "t1_support_skip_enabled": policy in SKIP_POLICIES,
                }
                for policy in POLICY_ORDER
            },
            "actions": {
                name: action.tolist() for name, action in actions.items()
            },
            "preflight": preflight,
            "max_abs_normalized_ppo_minus_bc": float(
                np.max(
                    np.abs(
                        actions["block_residual_ppo"] - actions["bc"]
                    )
                )
            ),
            "skip_contract": {
                "target_id": skip_target,
                "robot": skip_robot,
                "support_waypoint_index": skip_index,
                "support_waypoint_number": skip_index + 1,
                "condition": "Gazebo deletion committed before dispatch",
                "active_goal_cancellation": "after_target_delete_commit",
                "single_robot_physical_stop_required": True,
                "target_service_hold_commit_required": True,
                "exact_service_goal_completion_required_after_commit": False,
            },
            "artifacts": artifacts,
            "config": fixed.config,
            "reset_and_collision_thresholds_modified": False,
            "analysis_contract": {
                "all_failures_retained_in_reward_and_success_rate": True,
                "motion_metrics_require_matched_successful_arms": True,
                "ppo_main_effect_without_skip": (
                    "block_residual_ppo minus bc"
                ),
                "ppo_main_effect_with_skip": (
                    "block_residual_ppo_t1_skip minus bc_t1_skip"
                ),
                "skip_effect_on_bc": "bc_t1_skip minus bc",
                "skip_effect_on_ppo": (
                    "block_residual_ppo_t1_skip minus block_residual_ppo"
                ),
                "interaction": (
                    "(block_residual_ppo_t1_skip - block_residual_ppo) "
                    "- (bc_t1_skip - bc)"
                ),
            },
        }
    )

    manifest_path = args.output_dir / "manifest.json"
    episode_log_path = args.output_dir / "episodes.jsonl"
    if args.output_dir.exists():
        if not args.resume:
            raise FileExistsError(
                "Choose a new --output-dir or pass --resume; refusing to "
                f"overwrite {args.output_dir}"
            )
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Resume directory has no manifest: {manifest_path}"
            )
        existing_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing_manifest != manifest_payload:
            mismatches = sorted(
                key
                for key in set(existing_manifest) | set(manifest_payload)
                if existing_manifest.get(key) != manifest_payload.get(key)
            )
            raise ValueError(
                "Resume manifest does not match the current experiment: "
                f"{mismatches}"
            )
        rows = read_json_lines(episode_log_path)
        validate_resume_prefix(rows, schedule)
        if len(rows) == len(schedule):
            print(
                "factorial_resume_result=ALREADY_COMPLETED "
                f"episodes={len(rows)} output={args.output_dir.resolve()}"
            )
            return
        print(
            f"factorial_resume: completed={len(rows)}/{len(schedule)} "
            f"next_sequence={len(rows) + 1}",
            flush=True,
        )
    else:
        if args.resume:
            raise FileNotFoundError(
                "--resume requires an existing output directory: "
                f"{args.output_dir}"
            )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest_payload)
        rows = []

    print(
        "factorial_skip_contract: "
        f"robot={skip_robot} target={skip_target} "
        f"support_waypoint={skip_index + 1} "
        f"scheduled_episodes={len(schedule)}",
        flush=True,
    )
    if args.offline_only:
        print(
            "factorial_offline_result=SUCCEEDED "
            f"output={args.output_dir.resolve()}; no ROS execution"
        )
        return

    from waypoint_rl_sim.fixed_backend import build_fixed_ros_backend

    backend = build_fixed_ros_backend(fixed, diagnostics_enabled=True)
    backend.diagnostic_focus = (skip_robot, (skip_index, skip_index + 1))
    env = SingleDecisionWaypointEnv(
        fixed.observation,
        fixed.validator,
        backend,
        total_target_count=len(fixed.targets),
    )
    completed = False
    try:
        for sequence, (round_index, policy_name) in enumerate(
            schedule[len(rows):],
            len(rows) + 1,
        ):
            action_source = ACTION_SOURCE[policy_name]
            action = actions[action_source]
            active_rules = skip_rules if policy_name in SKIP_POLICIES else {}
            backend.configure_target_aware_support_skipping(active_rules)
            detail = {
                "sequence": sequence,
                "round": round_index,
                "policy": policy_name,
                "action_source": action_source,
                "t1_support_skip_enabled": policy_name in SKIP_POLICIES,
                "active_skip_rules": [
                    {
                        "robot": robot,
                        "waypoint_index": index,
                        "waypoint_number": index + 1,
                        "target_id": target_id,
                    }
                    for (robot, index), target_id in active_rules.items()
                ],
            }
            detail_path = next_detail_path(
                args.output_dir,
                sequence,
                policy_name,
            )
            write_json(detail_path, {**detail, "state": "starting_reset"})
            try:
                _, reset_info = env.reset()
                detail["reset_info"] = reset_info
                _, reward, terminated, truncated, info = env.step(
                    action.copy()
                )
                row = make_episode_record(
                    sequence=sequence,
                    round_index=round_index,
                    policy=policy_name,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    reset_info=reset_info,
                )
                row["action_source"] = action_source
                row["t1_support_skip_enabled"] = (
                    policy_name in SKIP_POLICIES
                )
                row["physical_stop_confirmed"] = info.get(
                    "physical_stop_confirmed",
                    False,
                )
                row["t1_support_skip_observed"] = any(
                    item.get("target_id") == skip_target
                    and item.get("robot") == skip_robot
                    and item.get("waypoint_index") == skip_index
                    for item in row["waypoint_skips"]
                )
                row["t1_service_short_circuit_observed"] = any(
                    item.get("target_id") == skip_target
                    and item.get("robot") == skip_robot
                    and item.get("waypoint_index") == skip_index - 1
                    for item in row["waypoint_short_circuits"]
                )
                if policy_name in SKIP_POLICIES:
                    row["intervention_class"] = classify_skip_intervention(
                        row,
                        skip_policy=policy_name,
                        robot=skip_robot,
                        waypoint_index=skip_index,
                        target_id=skip_target,
                    )
                else:
                    row["intervention_class"] = "control"
                detail.update(state="episode_returned", result=row)
                rows.append(row)
                with episode_log_path.open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(json_safe(row), allow_nan=False) + "\n"
                    )
                print(
                    f"factorial_episode={sequence}/{len(schedule)} "
                    f"round={round_index} policy={policy_name} "
                    f"reward={reward:.6f} outcome={info['outcome']} "
                    f"time_s={info.get('elapsed_sim_time_s')} "
                    f"length_m={info.get('total_length_m')} "
                    f"skip={row['t1_support_skip_observed']} "
                    "service_short_circuit="
                    f"{row['t1_service_short_circuit_observed']} "
                    f"intervention={row['intervention_class']} "
                    f"failure={info.get('execution_failure_reason')}",
                    flush=True,
                )
                if not info.get("cancellation_complete", False):
                    raise RuntimeError(
                        "Execution did not confirm cancellation completion; "
                        "refusing next reset"
                    )
            except BaseException:
                detail.update(
                    state="interrupted_or_error",
                    exception=traceback.format_exc(),
                )
                raise
            finally:
                detail["diagnostics"] = backend.diagnostic_payload()
                write_json(detail_path, detail)
        completed = True
    finally:
        per_policy = {
            policy_name: summarize_policy_records(
                [row for row in rows if row["policy"] == policy_name]
            )
            for policy_name in POLICY_ORDER
            if any(row["policy"] == policy_name for row in rows)
        }
        for policy_name, metrics in per_policy.items():
            print(
                f"factorial_summary: policy={policy_name} "
                f"success={metrics['successes']}/{metrics['episodes']} "
                f"reward_mean={metrics['reward']['mean']} "
                "time_mean_s="
                f"{metrics['successful_elapsed_sim_time_s']['mean']} "
                "length_mean_m="
                f"{metrics['successful_total_length_m']['mean']}",
                flush=True,
            )

        pair_contrasts = {
            "ppo_without_skip_minus_bc": pair_contrast(
                rows,
                minuend="block_residual_ppo",
                subtrahend="bc",
            ),
            "skip_effect_on_bc": pair_contrast(
                rows,
                minuend="bc_t1_skip",
                subtrahend="bc",
            ),
            "skip_effect_on_ppo": pair_contrast(
                rows,
                minuend="block_residual_ppo_t1_skip",
                subtrahend="block_residual_ppo",
            ),
            "ppo_with_skip_minus_bc_with_skip": pair_contrast(
                rows,
                minuend="block_residual_ppo_t1_skip",
                subtrahend="bc_t1_skip",
            ),
        }
        intervention_counts = {
            policy_name: dict(
                sorted(
                    Counter(
                        row.get("intervention_class", "unclassified")
                        for row in rows
                        if row["policy"] == policy_name
                    ).items()
                )
            )
            for policy_name in POLICY_ORDER
        }
        write_json(
            args.output_dir / "summary.json",
            {
                "completed_schedule": completed,
                "episodes": len(rows),
                "policies": per_policy,
                "paired_contrasts": pair_contrasts,
                "factorial_interaction": interaction_contrast(rows),
                "intervention_class_counts": intervention_counts,
                "terminal_safety": {
                    "cancellation_complete": sum(
                        bool(row.get("cancellation_complete")) for row in rows
                    ),
                    "physical_stop_confirmed": sum(
                        bool(row.get("physical_stop_confirmed")) for row in rows
                    ),
                    "episodes": len(rows),
                },
                "skip_observation": {
                    policy_name: {
                        "observed": sum(
                            bool(row["t1_support_skip_observed"])
                            for row in rows
                            if row["policy"] == policy_name
                        ),
                        "episodes": sum(
                            row["policy"] == policy_name for row in rows
                        ),
                    }
                    for policy_name in POLICY_ORDER
                },
                "service_short_circuit_observation": {
                    policy_name: {
                        "observed": sum(
                            bool(row["t1_service_short_circuit_observed"])
                            for row in rows
                            if row["policy"] == policy_name
                        ),
                        "episodes": sum(
                            row["policy"] == policy_name for row in rows
                        ),
                    }
                    for policy_name in POLICY_ORDER
                },
                "interpretation": (
                    "Independent matched 2x2 diagnostic. The PPO effect is "
                    "reported separately with and without executor-side T1 "
                    "support skipping. The interaction tests whether the skip "
                    "effect changes under PPO. Failures remain in reward and "
                    "success-rate summaries; motion metrics condition on all "
                    "arms required by each contrast succeeding."
                ),
            },
        )
        env.close()

    print(f"factorial_output={args.output_dir.resolve()}")
    print("bc_ppo_t1_skip_factorial_result=COMPLETED")


if __name__ == "__main__":
    main()
