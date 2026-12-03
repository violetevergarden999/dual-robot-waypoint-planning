"""Run the matched final execution benchmark for frozen high-level methods."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import traceback
from typing import Any

import numpy as np

from waypoint_rl.benchmark import (
    classify_skip_intervention,
    cyclic_policy_schedule,
    make_episode_record,
    paired_policy_contrast,
    summarize_policy_records,
    validate_resume_prefix,
)
from waypoint_rl.decision_latency import action_sha256, file_sha256
from waypoint_rl.expert import (
    ROBOT_ORDER,
    ExpertArtifact,
    load_expert_artifact,
    route_service_indices,
    service_support_waypoint_map,
    validate_expert_services,
)
from waypoint_rl.fixed_scenario import FixedScenario, load_fixed_scenario
from waypoint_rl.gym_env import SingleDecisionWaypointEnv
from waypoint_rl.policy import (
    load_bc_checkpoint,
    make_policy_spaces,
    predict_deterministic_action,
)
from waypoint_rl_sim.diagnostic_trace import json_safe


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROPOSED_POLICY = "proposed_bc_residual_ppo_t1_skip"
EVENT_SCOPE_MODE = "event-scope"
SEARCH_MODE = "review-3-3"
SEARCH_POLICY = "block_random_search_t1_skip"
EXPANDED_POLICY = "proposed_bc_residual_ppo_t1_t4_t7_skip"
SCOPE_TARGETS = {PROPOSED_POLICY: ("T1",), EXPANDED_POLICY: ("T1", "T4", "T7")}
ACTION_SOURCES = {
    SEARCH_POLICY: "final frozen action from 56-episode block random search",
    "selected_vi": "selected frozen VI expert",
    "traditional_distance_tsp": "balanced distance assignment plus open TSP",
    "bc": "frozen deterministic BC inference",
    EXPANDED_POLICY: "frozen residual PPO action recorded in the main benchmark manifest",
    PROPOSED_POLICY: "frozen deterministic residual PPO inference",
}
# Keys select frozen actions; values specify the T1 execution condition.
EVENT_BY_MODE = {
    SEARCH_MODE: {SEARCH_POLICY: True, PROPOSED_POLICY: True},
    EVENT_SCOPE_MODE: dict.fromkeys(SCOPE_TARGETS, True),
    "original": {
        "selected_vi": False,
        "traditional_distance_tsp": False,
        "bc": False,
        PROPOSED_POLICY: True,
    },
    "review-3-1": {
        "selected_vi": True,
        "traditional_distance_tsp": True,
        PROPOSED_POLICY: True,
    },
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=tuple(EVENT_BY_MODE), default="original",
        help="Select a matched execution benchmark for frozen policies.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Matched rounds per group (default: 10).",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Validate and freeze the manifest without running ROS episodes.",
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
        "--traditional",
        type=Path,
        default=PROJECT_ROOT / "results/traditional_distance_tsp_baseline.json",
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
            / "models/skip_aware_block_residual_ppo_signal56_01_policy.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New output directory (defaults to a separate directory per mode).",
    )
    parser.add_argument(
        "--frozen-manifest", type=Path,
        default=PROJECT_ROOT / "results/final_policy_benchmark_confirm10_01/manifest.json",
        help="Original-mode manifest supplying frozen actions for supplementary comparisons.",
    )
    parser.add_argument("--search-result", type=Path,
                        help="Completed search_result.json for reviewer 3-3.")
    args = parser.parse_args()
    if args.mode == SEARCH_MODE and args.search_result is None:
        parser.error("--mode review-3-3 requires --search-result")
    if args.runs < 2:
        parser.error("--runs must be at least 2 for matched statistics")
    if args.offline_only and args.resume:
        parser.error("--offline-only and --resume cannot be combined")
    if args.output_dir is None:
        dirname = {
            "original": "final_policy_benchmark",
            "review-3-1": "review_3_1_benchmark",
            SEARCH_MODE: "review_3_3_benchmark",
            EVENT_SCOPE_MODE: "event_scope_benchmark",
        }[args.mode]
        args.output_dir = PROJECT_ROOT / "results" / dirname
    return args


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json_lines(path: Path) -> list[dict[str, Any]]:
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


def t1_rules_by_policy(
    event_enabled: dict[str, bool],
    expert: ExpertArtifact,
    traditional_payload: dict[str, Any],
    waypoint_count: int,
) -> dict[str, dict[tuple[str, int], str]]:
    """Resolve the executor's zero-based support rule for each frozen method."""
    vi_rules = service_support_waypoint_map(expert, target_ids=("T1",))
    if len(vi_rules) != 1:
        raise ValueError("Expected exactly one T1 assignment in the VI route.")
    route_rules = {"selected_vi": vi_rules, "bc": vi_rules, PROPOSED_POLICY: vi_rules,
                   SEARCH_POLICY: vi_rules}
    if event_enabled.get("traditional_distance_tsp"):
        routes = traditional_payload.get("routes")
        if not isinstance(routes, dict) or set(routes) != set(ROBOT_ORDER):
            raise ValueError("Expected both robot routes in the Distance+TSP artifact.")
        matches: list[tuple[str, int]] = []
        for robot in ROBOT_ORDER:
            targets, viewpoints = route_service_indices(routes[robot], robot, waypoint_count)
            matches.extend(
                (robot, index + 1) for target, index in zip(targets, viewpoints) if target == "T1"
            )
        if len(matches) != 1:
            raise ValueError("Expected exactly one T1 assignment in the Distance+TSP route.")
        route_rules["traditional_distance_tsp"] = {matches[0]: "T1"}
    return {
        policy: dict(route_rules[policy]) if enabled else {}
        for policy, enabled in event_enabled.items()
    }


def describe_rule(robot: str, support_index: int, target: str) -> dict[str, Any]:
    return {
        "robot": robot,
        "target_id": target,
        "service_waypoint_index": support_index - 1,
        "support_waypoint_index": support_index,
        "service_waypoint_number": support_index,
        "support_waypoint_number": support_index + 1,
    }


def observed_event(events: list[dict], robot: str, index: int, target: str) -> bool:
    return any(
        event.get("robot") == robot and event.get("waypoint_index") == index
        and event.get("target_id") == target for event in events
    )


def validate_actions(
    actions: dict[str, np.ndarray],
    *,
    fixed: FixedScenario,
    expert: ExpertArtifact,
    traditional_payload: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    candidate = fixed.config["candidate_graph"]
    diagnostics: dict[str, dict[str, Any]] = {}
    for policy, action in actions.items():
        static = fixed.validator.validate(action)
        if policy == "traditional_distance_tsp":
            service_valid = bool(
                traditional_payload.get("preflight", {}).get(
                    "service_valid",
                    False,
                )
            )
            service_diagnostic = (
                None
                if service_valid
                else "traditional_service_preflight_missing"
            )
        else:
            service = validate_expert_services(
                static,
                expert,
                fixed.targets,
                fixed.occupancy,
                detection_range_m=float(
                    candidate["service_detection_range_m"]
                ),
                yaw_tolerance_rad=math.radians(
                    float(candidate["service_yaw_tolerance_deg"])
                ),
            )
            service_valid = service.valid
            service_diagnostic = service.diagnostic
        diagnostics[policy] = {
            "static_valid": static.valid,
            "static_diagnostic": static.diagnostic,
            "service_valid": service_valid,
            "service_diagnostic": service_diagnostic,
            "action_dimension": int(action.size),
            "action_sha256": action_sha256(action),
            "max_abs_shift_from_selected_vi": float(
                np.max(np.abs(action - expert.normalized_action))
            ),
        }
        print(
            f"final_benchmark_preflight: policy={policy} "
            f"static_valid={static.valid} service_valid={service_valid} "
            f"action_sha256={diagnostics[policy]['action_sha256']}",
            flush=True,
        )
        if not static.valid or not service_valid:
            raise ValueError(
                f"Frozen action is invalid for {policy}: "
                f"static={static.diagnostic} service={service_diagnostic}"
            )
    return diagnostics


def summarize_interventions(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "class_counts": dict(sorted(Counter(row["intervention_class"] for row in records).items())),
        "service_short_circuit_observed": sum(row["t1_service_short_circuit_observed"] for row in records),
        "support_skip_observed": sum(row["t1_support_skip_observed"] for row in records),
        "episodes": len(records),
    }


def write_benchmark_summary(
    output_dir: Path, mode: str, policy_order: tuple[str, ...],
    rows: list[dict[str, Any]], *, completed: bool,
) -> None:
    summaries = {
        policy: summarize_policy_records(
            [row for row in rows if row["policy"] == policy]
        )
        for policy in policy_order
        if any(row["policy"] == policy for row in rows)
    }
    for policy, metrics in summaries.items():
        print(
            f"final_benchmark_summary: policy={policy} "
            f"success={metrics['successes']}/{metrics['episodes']} "
            f"reward_mean={metrics['reward']['mean']} "
            "time_mean_s="
            f"{metrics['successful_elapsed_sim_time_s']['mean']} "
            "length_mean_m="
            f"{metrics['successful_total_length_m']['mean']}",
            flush=True,
        )
    if mode == EVENT_SCOPE_MODE:
        contrasts = {
            "expanded_minus_t1": paired_policy_contrast(
                rows, minuend_policy=EXPANDED_POLICY, subtrahend_policy=PROPOSED_POLICY,
            )
        }
    else:
        contrasts = {
            f"proposed_minus_{baseline}": paired_policy_contrast(
                rows,
                minuend_policy=PROPOSED_POLICY,
                subtrahend_policy=baseline,
            )
            for baseline in policy_order
            if baseline != PROPOSED_POLICY
        }
    summary = {
        "completed_schedule": completed,
        "episodes": len(rows),
        "policies": summaries,
        "paired_contrasts": contrasts,
        "terminal_safety": {
            "cancellation_complete": sum(
                bool(row.get("cancellation_complete")) for row in rows
            ),
            "physical_stop_confirmed": sum(
                bool(row.get("physical_stop_confirmed")) for row in rows
            ),
            "episodes": len(rows),
        },
    }
    if mode == EVENT_SCOPE_MODE:
        counts = {}
        for policy in policy_order:
            records = [row for row in rows if row["policy"] == policy]
            counts[policy] = {}
            for target in SCOPE_TARGETS[EXPANDED_POLICY]:
                events = [row["target_events"][target] for row in records]
                counts[policy][target] = {
                    "episodes": len(events),
                    "enabled": sum(event["enabled"] for event in events),
                    "service_short_circuit": sum(event["service_short_circuit"] for event in events),
                    "support_skipped": sum(event["support_skipped"] for event in events),
                }
        summary["target_event_counts"] = counts
        summary["interpretation"] = (
            "Expanded minus T1-only execution on identical frozen PPO actions. "
            "Reward includes failures; motion contrasts use paired successes."
        )
    elif mode in ("review-3-1", SEARCH_MODE):
        by_policy = {}
        for policy in policy_order:
            records = [row for row in rows if row["policy"] == policy]
            counts = summarize_interventions(records)
            counts["intervention_observed"] = sum(row["t1_intervention_observed"] for row in records)
            counts["enabled_without_observed_intervention"] = len(records) - counts["intervention_observed"]
            by_policy[policy] = counts
        summary["interventions_by_policy"] = by_policy
        summary["interpretation"] = (
            "Matched comparisons with T1 execution enabled in all groups. "
            "Reward includes failures; time and length differences require both runs to succeed."
        )
    else:
        summary["proposed_intervention"] = summarize_interventions(
            [row for row in rows if row["policy"] == PROPOSED_POLICY]
        )
        summary["interpretation"] = (
            "Main matched execution comparison. All methods use frozen "
            "actions and the same Nav2 execution layer. Only the proposed "
            "method enables the predeclared T1 active-service/support "
            "skip contract. The separate 2x2 factorial experiment is the "
            "ablation that isolates PPO and skip effects. Failures remain "
            "in success rate and reward; time and length contrasts require "
            "both paired policies to succeed."
        )
    write_json(output_dir / "summary.json", summary)


def main() -> None:
    args = parse_arguments()
    event_enabled = EVENT_BY_MODE[args.mode]
    policy_order = tuple(event_enabled)
    fixed = load_fixed_scenario(PROJECT_ROOT)
    expert = load_expert_artifact(
        args.expert,
        waypoint_count=fixed.validator.waypoint_count,
    )
    artifact_paths = {"expert": args.expert, "ppo_checkpoint": args.ppo_checkpoint}
    actions = {}
    traditional_payload = {}
    if "traditional_distance_tsp" in event_enabled:
        traditional_payload = json.loads(args.traditional.read_text(encoding="utf-8"))
        actions["selected_vi"] = expert.normalized_action.copy()
        actions["traditional_distance_tsp"] = np.asarray(
            traditional_payload["normalized_action"], dtype=np.float32,
        )
        artifact_paths["traditional"] = args.traditional
    if args.mode == "original":
        spaces = make_policy_spaces(
            fixed.observation, waypoint_count=fixed.validator.waypoint_count,
        )
        bc_policy, bc_metadata = load_bc_checkpoint(args.bc_checkpoint, *spaces)
        ppo_policy, ppo_metadata = load_bc_checkpoint(args.ppo_checkpoint, *spaces)
        actions["bc"] = predict_deterministic_action(bc_policy, fixed.observation).copy()
        actions[PROPOSED_POLICY] = predict_deterministic_action(ppo_policy, fixed.observation).copy()
        artifact_paths["bc_checkpoint"] = args.bc_checkpoint
    else:
        # Replay the recorded PPO action to avoid inference differences between runtimes.
        archive_path = args.frozen_manifest
        archive = json.loads(archive_path.read_text(encoding="utf-8"))
        for name, path in artifact_paths.items():
            if file_sha256(path) != archive["artifacts"][name]["sha256"]:
                raise ValueError(f"{name} differs from the frozen main benchmark")
        actions[PROPOSED_POLICY] = np.asarray(archive["actions"][PROPOSED_POLICY], dtype=np.float32)
        for name, action in actions.items():
            if action_sha256(action) != archive["preflight"][name]["action_sha256"]:
                raise ValueError(f"{name} action differs from the frozen main benchmark")
        if args.mode == EVENT_SCOPE_MODE:
            actions[EXPANDED_POLICY] = actions[PROPOSED_POLICY].copy()
        artifact_paths["frozen_action_manifest"] = archive_path
        ppo_metadata = archive["ppo_metadata"]
        if args.mode == SEARCH_MODE:
            search = json.loads(args.search_result.read_text(encoding="utf-8"))
            if (search["method"] != "block_random_search" or search["total_search_episodes"] != 56
                    or search["initial_action"] != ppo_metadata["initial_action"]
                    or search["skip_aware_target_ids"] != ["T1"]):
                raise ValueError("Expected a completed 56-episode search from the common BC action.")
            action = np.asarray(search["final_action"], dtype=np.float32)
            frozen = ppo_metadata["frozen_action_indices"]
            initial = np.asarray(search["initial_action"], dtype=np.float32)
            if action.shape != (40,) or not np.array_equal(action[frozen], initial[frozen]):
                raise ValueError("Invalid search action shape or changed frozen coordinates.")
            actions[SEARCH_POLICY] = action
            artifact_paths["search_result"] = args.search_result
    preflight = validate_actions(
        actions,
        fixed=fixed,
        expert=expert,
        traditional_payload=traditional_payload,
    )

    schedule = cyclic_policy_schedule(policy_order, args.runs)
    purpose = (
        "matched final execution comparison with frozen actions; "
        "high-level decision latency is measured separately"
    )
    skip_contract = {
        "target_id": "T1",
        "condition": "Gazebo deletion committed",
        "active_goal_cancellation": "after_target_delete_commit",
        "single_robot_physical_stop_required": True,
    }
    if args.mode == EVENT_SCOPE_MODE:
        policy_rules = {}
        for policy, targets in SCOPE_TARGETS.items():
            rules = service_support_waypoint_map(expert, target_ids=targets)
            if Counter(rules.values()) != Counter(targets):
                raise ValueError(f"Expected a unique support rule for each target in {targets}")
            policy_rules[policy] = rules
    else:
        policy_rules = t1_rules_by_policy(
            event_enabled, expert, traditional_payload, fixed.validator.waypoint_count,
        )
    (skip_robot, skip_index), skip_target = next(iter(policy_rules[PROPOSED_POLICY].items()))
    if args.mode == "original":
        skip_contract.update(
            enabled_policy=PROPOSED_POLICY,
            robot=skip_robot,
            support_waypoint_index=skip_index,
            support_waypoint_number=skip_index + 1,
            service_waypoint_index=skip_index - 1,
        )
    elif args.mode == EVENT_SCOPE_MODE:
        del skip_contract["target_id"]
        skip_contract["rules_by_policy"] = {
            policy: [describe_rule(robot, index, target) for (robot, index), target in rules.items()]
            for policy, rules in policy_rules.items()
        }
        purpose = "paired comparison of T1 versus T1/T4/T7 event execution on identical frozen PPO actions"
    else:
        route_rules = {}
        for policy, rules in policy_rules.items():
            (robot, support_index), target = next(iter(rules.items()))
            route_rules[policy] = describe_rule(robot, support_index, target)
        skip_contract["rules_by_policy"] = route_rules
        purpose = "reviewer 3-1: compare three frozen methods with T1 event execution enabled"
        if args.mode == SEARCH_MODE:
            purpose = "reviewer 3-3: block random search versus residual PPO with common T1 execution"
    manifest = json_safe(
        {
            "schema_version": 1,
            "purpose": purpose,
            "reset_protocol": "continuous_stop_amcl_generation_v2",
            "runs_per_policy": args.runs,
            "total_scheduled_episodes": len(schedule),
            "policy_order": list(policy_order),
            "schedule": [list(item) for item in schedule],
            "method_contracts": {
                policy: {
                    "action_source": ACTION_SOURCES[policy],
                    "t1_active_service_skip": event_enabled[policy],
                }
                for policy in policy_order
            },
            "actions": {
                policy: action.tolist() for policy, action in actions.items()
            },
            "preflight": preflight,
            "skip_contract": skip_contract,
            "artifacts": {
                name: {
                    "path": str(path.resolve()),
                    "sha256": file_sha256(path),
                }
                for name, path in artifact_paths.items()
            },
            "ppo_metadata": ppo_metadata,
            "config": fixed.config,
            "execution_contract": {
                "frozen_actions": True,
                "online_training": False,
                "common_nav2_execution_layer": True,
                "all_failures_retained_in_reward_and_success_rate": True,
                "motion_contrasts_require_both_policies_to_succeed": True,
                "reset_and_collision_thresholds_modified": False,
            },
        }
    )

    if args.mode == "original":
        manifest["bc_metadata"] = bc_metadata
    else:
        manifest["mode"] = args.mode
        manifest["method_contracts"][PROPOSED_POLICY]["action_source"] = (
            "frozen residual PPO action recorded in the main benchmark manifest"
        )

    manifest_path = args.output_dir / "manifest.json"
    log_path = args.output_dir / "episodes.jsonl"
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
        # Stage-two offline plans have the same route contract and no episodes.
        legacy_plan = (
            args.mode == "review-3-1" and existing_manifest.get("plan_only") is True
            and log_path.is_file() and log_path.stat().st_size == 0
        )
        if legacy_plan:
            del existing_manifest["plan_only"]
        if existing_manifest != manifest:
            mismatches = sorted(
                key
                for key in set(existing_manifest) | set(manifest)
                if existing_manifest.get(key) != manifest.get(key)
            )
            raise ValueError(
                "Resume manifest does not match the current experiment: "
                f"{mismatches}"
            )
        if legacy_plan:
            staged_manifest = manifest_path.with_suffix(".tmp")
            write_json(staged_manifest, manifest)
            staged_manifest.replace(manifest_path)
        rows = read_json_lines(log_path)
        validate_resume_prefix(rows, schedule)
        if len(rows) == len(schedule):
            if args.mode != "original":
                write_benchmark_summary(args.output_dir, args.mode, policy_order, rows,
                                        completed=bool(rows[-1]["cancellation_complete"]))
            print(
                "final_benchmark_resume_result=ALREADY_COMPLETED "
                f"episodes={len(rows)} output={args.output_dir.resolve()}"
            )
            return
        print(
            f"final_benchmark_resume={len(rows)}/{len(schedule)}",
            flush=True,
        )
    else:
        if args.resume:
            raise FileNotFoundError(
                "--resume requires an existing output directory: "
                f"{args.output_dir}"
            )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, manifest)
        log_path.write_text("", encoding="utf-8")
        rows = []

    if args.mode != "original":
        label = args.mode.replace("-", "_")
        print(f"{label}_schedule: groups={len(policy_order)} rounds={args.runs} "
              f"scheduled_episodes={len(schedule)} manifest={manifest_path.resolve()}")
    else:
        print(
            "final_benchmark_skip_contract: "
            f"policy={PROPOSED_POLICY} robot={skip_robot} "
            f"target={skip_target} support_waypoint={skip_index + 1} "
            f"scheduled_episodes={len(schedule)}",
            flush=True,
        )
    if args.offline_only:
        print(
            "final_benchmark_offline_result=SUCCEEDED "
            f"output={args.output_dir.resolve()}; no ROS execution"
        )
        return

    from waypoint_rl_sim.fixed_backend import build_fixed_ros_backend

    backend = build_fixed_ros_backend(fixed, diagnostics_enabled=True)
    env = SingleDecisionWaypointEnv(
        fixed.observation,
        fixed.validator,
        backend,
        total_target_count=len(fixed.targets),
    )
    completed = False
    try:
        for sequence, (round_index, policy) in enumerate(
            schedule[len(rows):],
            len(rows) + 1,
        ):
            active_rules = policy_rules[policy]
            enabled = bool(active_rules)
            if args.mode in ("review-3-1", SEARCH_MODE):
                rule = route_rules[policy]
                skip_robot = rule["robot"]
                skip_index = rule["support_waypoint_index"]
                skip_target = rule["target_id"]
                backend.diagnostic_focus = (
                    skip_robot, (rule["service_waypoint_number"], rule["support_waypoint_number"])
                )
            elif args.mode == EVENT_SCOPE_MODE:
                # Use identical diagnostic sampling for both arms; discrete events cover both robots.
                backend.diagnostic_focus = (skip_robot, (skip_index, skip_index + 1))
            else:
                backend.diagnostic_focus = (skip_robot, (skip_index - 1, skip_index + 1))
            backend.configure_target_aware_support_skipping(active_rules)
            detail: dict[str, Any] = {
                "sequence": sequence,
                "round": round_index,
                "policy": policy,
                "t1_active_service_skip_enabled": enabled,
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
            detail_path = next_detail_path(args.output_dir, sequence, policy)
            write_json(detail_path, {**detail, "state": "starting_reset"})
            try:
                _, reset_info = env.reset()
                detail["reset_info"] = reset_info
                _, reward, terminated, truncated, info = env.step(
                    actions[policy].copy()
                )
                row = make_episode_record(
                    sequence=sequence,
                    round_index=round_index,
                    policy=policy,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    reset_info=reset_info,
                )
                row["t1_active_service_skip_enabled"] = enabled
                row["physical_stop_confirmed"] = bool(
                    info.get("physical_stop_confirmed", False)
                )
                row["t1_support_skip_observed"] = observed_event(
                    row["waypoint_skips"], skip_robot, skip_index, skip_target,
                )
                row["t1_service_short_circuit_observed"] = observed_event(
                    row["waypoint_short_circuits"], skip_robot, skip_index - 1, skip_target,
                )
                if args.mode == EVENT_SCOPE_MODE:
                    row["target_events"] = {
                        target: {
                            **describe_rule(robot, index, target),
                            "enabled": (robot, index) in active_rules,
                            "service_short_circuit": observed_event(
                                row["waypoint_short_circuits"], robot, index - 1, target,
                            ),
                            "support_skipped": observed_event(row["waypoint_skips"], robot, index, target),
                        }
                        for (robot, index), target in policy_rules[EXPANDED_POLICY].items()
                    }
                row["intervention_class"] = (
                    classify_skip_intervention(
                        row,
                        skip_policy=policy,
                        robot=skip_robot,
                        waypoint_index=skip_index,
                        target_id=skip_target,
                    )
                    if enabled
                    else "control"
                )
                if args.mode in ("review-3-1", SEARCH_MODE):
                    row["t1_rule"] = rule
                    row["t1_intervention_observed"] = (
                        row["t1_support_skip_observed"] or row["t1_service_short_circuit_observed"]
                    )
                    if row["t1_service_short_circuit_observed"] and not row["t1_support_skip_observed"]:
                        row["intervention_class"] = f"short_circuit_without_skip_{row['outcome']}"
                detail.update(state="episode_returned", result=row)
                rows.append(row)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(json_safe(row), allow_nan=False) + "\n"
                    )
                print(
                    f"final_benchmark_episode={sequence}/{len(schedule)} "
                    f"round={round_index} policy={policy} "
                    f"reward={reward:.6f} outcome={info['outcome']} "
                    f"targets={info['target_count']}/{info['total_target_count']} "
                    f"time_s={info.get('elapsed_sim_time_s')} "
                    f"length_m={info.get('total_length_m')} "
                    f"service_short_circuit="
                    f"{row['t1_service_short_circuit_observed']} "
                    f"support_skip={row['t1_support_skip_observed']} "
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
        try:
            write_benchmark_summary(args.output_dir, args.mode, policy_order, rows, completed=completed)
        finally:
            env.close()

    print(f"final_benchmark_output={args.output_dir.resolve()}")
    print("final_policy_benchmark_result=COMPLETED")


if __name__ == "__main__":
    main()
