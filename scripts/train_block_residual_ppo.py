"""Sequentially optimize semantic route-leg residuals with one-step Clip-PPO."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from waypoint_rl.block_residual import (
    BlockResidualTransform,
    BlockResidualWaypointEnv,
    SemanticRouteBlock,
    build_semantic_route_blocks,
    freeze_skipped_support_coordinates,
    order_blocks_from_execution_audit,
)
from waypoint_rl.expert import (
    load_expert_artifact,
    service_support_waypoint_map,
    validate_expert_services,
)
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.gym_env import SingleDecisionWaypointEnv
from waypoint_rl.policy import (
    joint_policy_kwargs,
    load_bc_checkpoint,
    make_policy_spaces,
    predict_deterministic_action,
    read_bc_checkpoint,
    save_bc_checkpoint,
)
from waypoint_rl.ppo_training import EpisodeJsonlCallback, diagonal_gaussian_kl
from waypoint_rl_sim.fixed_backend import build_fixed_ros_backend


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expert",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_expert_selected.json",
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "bc_refined_policy.pt",
    )
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "block_residual_ppo_policy.pt",
    )
    parser.add_argument(
        "--episode-log",
        type=Path,
        default=PROJECT_ROOT / "results" / "block_residual_ppo_episodes.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "block_residual_ppo_training.json",
    )
    parser.add_argument(
        "--execution-audit",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_audit.json",
    )
    parser.add_argument(
        "--pilot-summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_summary.json",
    )
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--episodes-per-block", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--clip-range", type=float, default=0.20)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-block-kl", type=float, default=0.10)
    parser.add_argument("--log-std", type=float, default=-0.5)
    parser.add_argument(
        "--residual-scale-candidates",
        nargs="+",
        type=float,
        default=[0.010, 0.0075, 0.0050, 0.0030, 0.0020],
    )
    parser.add_argument("--calibration-samples", type=int, default=2000)
    parser.add_argument("--minimum-valid-rate", type=float, default=0.95)
    parser.add_argument(
        "--skip-aware-target",
        action="append",
        default=[],
        metavar="TARGET_ID",
        help=(
            "Enable target-aware executor skipping for the target's heading "
            "support waypoint and freeze that support coordinate pair during "
            "PPO. Repeat the option to select multiple targets."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    _validate_arguments(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    th.set_num_threads(args.threads)

    fixed = load_fixed_scenario(PROJECT_ROOT)
    service_config = fixed.config["candidate_graph"]
    expert = load_expert_artifact(
        args.expert,
        waypoint_count=fixed.validator.waypoint_count,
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
    initial_action = predict_deterministic_action(bc_policy, fixed.observation)

    def validate_action(action: np.ndarray):
        return validate_expert_services(
            fixed.validator.validate(action),
            expert,
            fixed.targets,
            fixed.occupancy,
            detection_range_m=float(
                service_config["service_detection_range_m"]
            ),
            yaw_tolerance_rad=math.radians(
                float(service_config["service_yaw_tolerance_deg"])
            ),
        )

    initial_validation = validate_action(initial_action)
    if not initial_validation.valid:
        raise RuntimeError(
            f"BC action violates the selected expert: {initial_validation.diagnostic}"
        )
    skip_target_ids = tuple(args.skip_aware_target)
    skip_rules = (
        service_support_waypoint_map(expert, target_ids=skip_target_ids)
        if skip_target_ids
        else {}
    )
    raw_blocks = build_semantic_route_blocks(expert)
    trainable_blocks, frozen_action_indices = freeze_skipped_support_coordinates(
        raw_blocks,
        skip_rules,
    )
    blocks = order_blocks_from_execution_audit(
        trainable_blocks,
        _load_selected_audit(args.execution_audit, args.pilot_summary),
    )
    print("block_training_order=" + ",".join(block.name for block in blocks))
    if skip_rules:
        print(
            "block_skip_aware_contract="
            + json.dumps(
                {
                    "targets": skip_target_ids,
                    "rules": _skip_rule_payload(skip_rules),
                    "frozen_action_indices": frozen_action_indices,
                },
                separators=(",", ":"),
            )
        )

    source_state, _ = read_bc_checkpoint(args.bc_checkpoint)
    backend = build_fixed_ros_backend(fixed)
    if skip_rules:
        backend.configure_target_aware_support_skipping(skip_rules)
    absolute_env = SingleDecisionWaypointEnv(
        fixed.observation,
        fixed.validator,
        backend,
        total_target_count=len(fixed.targets),
        validation_hook=lambda validation: validate_expert_services(
            validation,
            expert,
            fixed.targets,
            fixed.occupancy,
            detection_range_m=float(
                service_config["service_detection_range_m"]
            ),
            yaw_tolerance_rad=math.radians(
                float(service_config["service_yaw_tolerance_deg"])
            ),
        ),
    )
    args.episode_log.parent.mkdir(parents=True, exist_ok=True)
    args.episode_log.write_text("", encoding="utf-8")
    stage_directory = (
        args.output_checkpoint.parent
        / f"{args.output_checkpoint.stem}_stages"
    )
    stage_directory.mkdir(parents=True, exist_ok=True)
    current_action = initial_action.copy()
    stage_records: list[dict[str, Any]] = []
    global_episode_count = 0
    try:
        stage_number = 0
        for cycle in range(1, args.cycles + 1):
            for block in blocks:
                stage_number += 1
                scale, calibration = _calibrate_block_scale(
                    current_action,
                    block,
                    tuple(sorted(args.residual_scale_candidates, reverse=True)),
                    validate_action,
                    sample_count=args.calibration_samples,
                    log_std=args.log_std,
                    seed=args.seed + stage_number,
                    minimum_valid_rate=args.minimum_valid_rate,
                )
                transform = BlockResidualTransform(current_action, block, scale)
                block_env = BlockResidualWaypointEnv(absolute_env, transform)
                callback = EpisodeJsonlCallback(
                    args.episode_log,
                    truncate_on_start=False,
                    episode_offset=global_episode_count,
                )
                model = PPO(
                    MultiInputActorCriticPolicy,
                    block_env,
                    learning_rate=args.learning_rate,
                    n_steps=args.episodes_per_block,
                    batch_size=args.batch_size,
                    n_epochs=args.n_epochs,
                    gamma=0.0,
                    gae_lambda=1.0,
                    clip_range=args.clip_range,
                    ent_coef=0.0,
                    vf_coef=0.5,
                    max_grad_norm=0.5,
                    normalize_advantage=True,
                    target_kl=args.target_kl,
                    policy_kwargs=joint_policy_kwargs(log_std_init=args.log_std),
                    verbose=1,
                    seed=args.seed + stage_number,
                    device="cpu",
                )
                _initialize_block_policy(model, source_state, args.log_std)
                initial_residual = predict_deterministic_action(
                    model.policy,
                    fixed.observation,
                )
                initial_log_std = model.policy.log_std.detach().cpu().numpy().copy()
                model.learn(
                    total_timesteps=args.episodes_per_block,
                    callback=callback,
                    log_interval=1,
                    progress_bar=False,
                )
                global_episode_count = callback.episode_count
                final_residual = predict_deterministic_action(
                    model.policy,
                    fixed.observation,
                )
                final_log_std = model.policy.log_std.detach().cpu().numpy().copy()
                candidate_action = transform.apply(final_residual)
                validation = validate_action(candidate_action)
                block_kl = diagonal_gaussian_kl(
                    initial_residual,
                    initial_log_std,
                    final_residual,
                    final_log_std,
                )
                accepted = validation.valid and block_kl <= args.max_block_kl
                if accepted:
                    current_action = candidate_action
                model_path = stage_directory / (
                    f"stage_{stage_number:02d}_{block.name}"
                    + ("" if accepted else "_rejected")
                )
                model.save(model_path)
                record = {
                    "stage": stage_number,
                    "cycle": cycle,
                    "block": _block_payload(block),
                    "episodes": args.episodes_per_block,
                    "residual_scale": scale,
                    "calibration": calibration,
                    "initial_residual_mean": initial_residual.tolist(),
                    "final_residual_mean": final_residual.tolist(),
                    "block_kl": block_kl,
                    "max_block_kl": args.max_block_kl,
                    "static_and_service_valid": validation.valid,
                    "validation_diagnostic": validation.diagnostic,
                    "accepted": accepted,
                    "max_abs_action_shift": float(
                        np.max(np.abs(candidate_action - transform.base_action))
                    ),
                    "model": str(model_path.with_suffix(".zip")),
                }
                stage_records.append(record)
                print(
                    f"block_ppo_stage={stage_number} cycle={cycle} "
                    f"block={block.name} episodes={args.episodes_per_block} "
                    f"scale={scale:.6f} kl={block_kl:.6f} "
                    f"valid={validation.valid} accepted={accepted}"
                )
    finally:
        absolute_env.close()

    final_validation = validate_action(current_action)
    if not final_validation.valid:
        raise RuntimeError(
            f"Final block PPO action is invalid: {final_validation.diagnostic}"
        )
    frozen_coordinate_error = (
        float(
            np.max(
                np.abs(
                    current_action[list(frozen_action_indices)]
                    - initial_action[list(frozen_action_indices)]
                )
            )
        )
        if frozen_action_indices
        else 0.0
    )
    if frozen_coordinate_error != 0.0:
        raise RuntimeError(
            "Skip-aware support coordinates changed during PPO: "
            f"{frozen_coordinate_error}"
        )
    training_skip_observation = _summarize_training_skips(
        args.episode_log,
        skip_rules,
        expected_episode_count=global_episode_count,
    )
    distilled_policy, _ = load_bc_checkpoint(
        args.bc_checkpoint,
        observation_space,
        action_space,
    )
    with th.no_grad():
        base_prediction = predict_deterministic_action(
            distilled_policy,
            fixed.observation,
        )
        delta = th.as_tensor(
            current_action - base_prediction,
            dtype=distilled_policy.action_net.bias.dtype,
            device=distilled_policy.action_net.bias.device,
        )
        distilled_policy.action_net.bias.add_(delta)
    distilled_action = predict_deterministic_action(
        distilled_policy,
        fixed.observation,
    )
    distillation_error = float(np.max(np.abs(distilled_action - current_action)))
    if distillation_error > 1e-6:
        raise RuntimeError(
            f"Final action distillation error is too large: {distillation_error}"
        )
    metadata = {
        **bc_metadata,
        "kind": (
            "fixed_scene_skip_aware_semantic_block_residual_ppo"
            if skip_rules
            else "fixed_scene_semantic_block_residual_ppo"
        ),
        "action_dimension": 40,
        "source_bc_checkpoint": str(args.bc_checkpoint),
        "selected_expert": str(args.expert),
        "cycles": args.cycles,
        "episodes_per_block": args.episodes_per_block,
        "block_count": len(blocks),
        "total_training_episodes": global_episode_count,
        "accepted_stage_count": sum(
            int(record["accepted"]) for record in stage_records
        ),
        "initial_action": initial_action.tolist(),
        "final_action": current_action.tolist(),
        "max_abs_shift_from_bc": float(
            np.max(np.abs(current_action - initial_action))
        ),
        "distillation_max_abs_error": distillation_error,
        "static_action_valid": True,
        "service_action_valid": True,
        "skip_aware_target_ids": list(skip_target_ids),
        "target_aware_support_skip_rules": _skip_rule_payload(skip_rules),
        "frozen_action_indices": list(frozen_action_indices),
        "frozen_coordinate_max_abs_error": frozen_coordinate_error,
        "training_skip_observation": training_skip_observation,
    }
    save_bc_checkpoint(
        args.output_checkpoint,
        distilled_policy,
        metadata=metadata,
    )
    summary = {
        "schema_version": 2,
        "method": "semantic_block_coordinate_residual_clip_ppo",
        "executor_mode": (
            "target_aware_support_skip" if skip_rules else "normal"
        ),
        "seed": args.seed,
        "expert": str(args.expert),
        "bc_checkpoint": str(args.bc_checkpoint),
        "output_checkpoint": str(args.output_checkpoint),
        "cycles": args.cycles,
        "episodes_per_block": args.episodes_per_block,
        "block_count": len(blocks),
        "total_training_episodes": global_episode_count,
        "learning_rate": args.learning_rate,
        "clip_range": args.clip_range,
        "target_kl": args.target_kl,
        "max_block_kl": args.max_block_kl,
        "fixed_log_std": args.log_std,
        "block_order": [block.name for block in blocks],
        "stages": stage_records,
        "initial_action": initial_action.tolist(),
        "final_action": current_action.tolist(),
        "max_abs_shift_from_bc": float(
            np.max(np.abs(current_action - initial_action))
        ),
        "distillation_max_abs_error": distillation_error,
        "final_static_action_valid": True,
        "final_service_action_valid": True,
        "skip_aware_target_ids": list(skip_target_ids),
        "target_aware_support_skip_rules": _skip_rule_payload(skip_rules),
        "frozen_action_indices": list(frozen_action_indices),
        "frozen_coordinate_max_abs_error": frozen_coordinate_error,
        "training_skip_observation": training_skip_observation,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"block_residual_ppo_summary: episodes={global_episode_count} "
        f"accepted_stages={metadata['accepted_stage_count']}/{len(stage_records)} "
        f"max_abs_shift_from_bc={metadata['max_abs_shift_from_bc']:.10f} "
        f"distillation_error={distillation_error:.10f} "
        "skip_observed="
        f"{training_skip_observation['episodes_with_all_expected_skips']}/"
        f"{global_episode_count}"
    )
    print(f"block_residual_ppo_checkpoint={args.output_checkpoint}")
    print(f"block_residual_ppo_episode_log={args.episode_log}")
    print(f"block_residual_ppo_summary_file={args.summary}")
    print("block_residual_ppo_training_result=SUCCEEDED")


def _validate_arguments(args: argparse.Namespace) -> None:
    if args.cycles < 1 or args.episodes_per_block <= 1:
        raise ValueError("cycles must be positive and episodes-per-block must exceed one.")
    if args.batch_size <= 1 or args.episodes_per_block % args.batch_size != 0:
        raise ValueError("batch-size must exceed one and divide episodes-per-block.")
    if args.n_epochs < 1 or args.learning_rate <= 0.0:
        raise ValueError("n-epochs and learning-rate must be positive.")
    if args.calibration_samples < 1:
        raise ValueError("calibration-samples must be positive.")
    if not 0.0 < args.minimum_valid_rate <= 1.0:
        raise ValueError("minimum-valid-rate must lie in (0, 1].")
    if not args.residual_scale_candidates or any(
        scale <= 0.0 for scale in args.residual_scale_candidates
    ):
        raise ValueError("Residual scale candidates must be positive.")
    if args.threads < 1:
        raise ValueError("threads must be positive.")
    if any(not target_id for target_id in args.skip_aware_target):
        raise ValueError("skip-aware-target values must be nonempty.")
    if len(set(args.skip_aware_target)) != len(args.skip_aware_target):
        raise ValueError("skip-aware-target values must be unique.")


def _calibrate_block_scale(
    base_action: np.ndarray,
    block: SemanticRouteBlock,
    scale_candidates: tuple[float, ...],
    validator,
    *,
    sample_count: int,
    log_std: float,
    seed: int,
    minimum_valid_rate: float,
) -> tuple[float, dict[str, object]]:
    rng = np.random.default_rng(seed)
    noise = np.clip(
        rng.normal(
            0.0,
            math.exp(log_std),
            size=(sample_count, len(block.action_indices)),
        ),
        -1.0,
        1.0,
    ).astype(np.float32)
    results: list[dict[str, object]] = []
    for scale in scale_candidates:
        transform = BlockResidualTransform(base_action, block, scale)
        diagnostics: Counter[str] = Counter()
        valid_count = 0
        for sample in noise:
            validation = validator(transform.apply(sample))
            if validation.valid:
                valid_count += 1
            else:
                diagnostics[validation.diagnostic or "unknown"] += 1
        valid_rate = valid_count / sample_count
        result = {
            "scale": scale,
            "valid_count": valid_count,
            "sample_count": sample_count,
            "valid_rate": valid_rate,
            "invalid_diagnostics": dict(diagnostics),
        }
        results.append(result)
        if valid_rate >= minimum_valid_rate:
            return scale, {
                "minimum_valid_rate": minimum_valid_rate,
                "selected": result,
                "tried": results,
            }
    raise RuntimeError(
        f"No residual scale passed the validity gate for {block.name}: {results}"
    )


def _initialize_block_policy(
    model: PPO,
    source_state: dict[str, th.Tensor],
    log_std: float,
) -> None:
    target_state = model.policy.state_dict()
    for key, value in source_state.items():
        if key in target_state and target_state[key].shape == value.shape:
            target_state[key] = value.detach().clone()
    model.policy.load_state_dict(target_state, strict=True)
    with th.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
        model.policy.log_std.fill_(log_std)
    model.policy.log_std.requires_grad_(False)


def _load_selected_audit(
    audit_path: Path,
    pilot_summary_path: Path,
) -> dict[str, Any] | None:
    if not audit_path.exists() or not pilot_summary_path.exists():
        return None
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
    selected = pilot.get("selected_candidate")
    policies = audit.get("policies")
    if not isinstance(policies, dict) or selected not in policies:
        return None
    selected_audit = policies[selected]
    return selected_audit if isinstance(selected_audit, dict) else None


def _block_payload(block: SemanticRouteBlock) -> dict[str, object]:
    return {
        "name": block.name,
        "robot": block.robot,
        "target_id": block.target_id,
        "waypoint_indices": block.waypoint_indices,
        "action_indices": block.action_indices,
        "service_viewpoint_index": block.service_viewpoint_index,
        "service_support_index": block.service_support_index,
    }


def _skip_rule_payload(
    rules: dict[tuple[str, int], str],
) -> list[dict[str, object]]:
    return [
        {
            "robot": robot,
            "waypoint_index": waypoint_index,
            "waypoint_number": waypoint_index + 1,
            "target_id": target_id,
            "condition": "target_deletion_committed_before_dispatch",
        }
        for (robot, waypoint_index), target_id in sorted(rules.items())
    ]


def _summarize_training_skips(
    episode_log: Path,
    rules: dict[tuple[str, int], str],
    *,
    expected_episode_count: int,
) -> dict[str, object]:
    rows = [
        json.loads(line)
        for line in episode_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != expected_episode_count:
        raise RuntimeError(
            f"Episode log has {len(rows)} rows; expected {expected_episode_count}."
        )
    rule_counts: dict[str, int] = {}
    short_circuit_counts: dict[str, int] = {}
    episodes_with_expected_skip = 0
    for (robot, waypoint_index), target_id in sorted(rules.items()):
        label = f"{robot}:{waypoint_index + 1}:{target_id}"
        count = sum(
            any(
                item.get("robot") == robot
                and item.get("waypoint_index") == waypoint_index
                and item.get("target_id") == target_id
                for item in row.get("waypoint_skips", ())
            )
            for row in rows
        )
        rule_counts[label] = count
        short_circuit_counts[label] = sum(
            any(
                item.get("robot") == robot
                and item.get("waypoint_index") == waypoint_index - 1
                and item.get("target_id") == target_id
                for item in row.get("waypoint_short_circuits", ())
            )
            for row in rows
        )
    if rules:
        episodes_with_expected_skip = sum(
            all(
                any(
                    item.get("robot") == robot
                    and item.get("waypoint_index") == waypoint_index
                    and item.get("target_id") == target_id
                    for item in row.get("waypoint_skips", ())
                )
                for (robot, waypoint_index), target_id in rules.items()
            )
            for row in rows
        )
    return {
        "episodes": len(rows),
        "outcome_counts": dict(
            sorted(
                Counter(row.get("outcome") or "unknown" for row in rows).items()
            )
        ),
        "failure_reason_counts": dict(
            sorted(
                Counter(
                    row.get("failure_reason")
                    for row in rows
                    if row.get("failure_reason") is not None
                ).items()
            )
        ),
        "configured_rule_count": len(rules),
        "episodes_with_all_expected_skips": episodes_with_expected_skip,
        "per_rule_episode_count": rule_counts,
        "per_rule_active_service_short_circuit_count": short_circuit_counts,
        "cancellation_complete_count": sum(
            bool(row.get("cancellation_complete")) for row in rows
        ),
        "physical_stop_confirmed_count": sum(
            bool(row.get("physical_stop_confirmed")) for row in rows
        ),
    }


if __name__ == "__main__":
    main()
