"""Fit the shared SB3 policy mean to the single fixed-scene VI expert action."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch as th

from waypoint_rl.actions import encode_joint_action
from waypoint_rl.expert import load_expert_artifact, validate_expert_services
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.policy import (
    DEFAULT_LOG_STD_INIT,
    build_joint_policy,
    make_policy_spaces,
    predict_deterministic_action,
    save_bc_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", type=Path, default=PROJECT_ROOT / "results" / "surrogate_vi_expert.json")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "bc_policy.pt")
    parser.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "results" / "bc_training.json")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--max-abs-error", type=float, default=5e-4)
    parser.add_argument("--log-std-init", type=float, default=DEFAULT_LOG_STD_INIT)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.max_steps <= 0 or args.max_abs_error <= 0.0 or args.threads <= 0:
        raise ValueError("max_steps, max_abs_error and threads must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    th.set_num_threads(args.threads)

    fixed = load_fixed_scenario(PROJECT_ROOT)
    candidate_config = fixed.config["candidate_graph"]
    waypoint_count = fixed.validator.waypoint_count
    expert = load_expert_artifact(args.expert, waypoint_count=waypoint_count)
    encoded_routes = encode_joint_action(
        [expert.routes[robot] for robot in ("robot1", "robot2")],
        waypoint_count=waypoint_count,
        minimum_x=fixed.occupancy.minimum_x,
        maximum_x=fixed.occupancy.maximum_x,
        minimum_y=fixed.occupancy.minimum_y,
        maximum_y=fixed.occupancy.maximum_y,
    )
    if not np.allclose(
        encoded_routes,
        expert.normalized_action,
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError("Expert routes and normalized_action disagree.")
    validation = fixed.validator.validate(expert.normalized_action)
    if not validation.valid:
        raise RuntimeError(f"Expert action failed static validation: {validation.diagnostic}")

    observation_space, action_space = make_policy_spaces(
        fixed.observation,
        waypoint_count=waypoint_count,
    )
    policy = build_joint_policy(
        observation_space,
        action_space,
        learning_rate=args.learning_rate,
        log_std_init=args.log_std_init,
    )
    policy.set_training_mode(True)
    observation_tensor, _ = policy.obs_to_tensor(fixed.observation)
    target = th.as_tensor(expert.normalized_action, dtype=th.float32).unsqueeze(0)

    actor_parameters = [
        *policy.features_extractor.parameters(),
        *policy.mlp_extractor.policy_net.parameters(),
        *policy.action_net.parameters(),
    ]
    optimizer = th.optim.Adam(actor_parameters, lr=args.learning_rate)

    with th.no_grad():
        initial_action, _, _ = policy(observation_tensor, deterministic=True)
        initial_mse = float(th.mean((initial_action - target) ** 2).item())

    final_mse = initial_mse
    final_max_error = float("inf")
    steps_completed = 0
    for step in range(1, args.max_steps + 1):
        predicted_action, _, _ = policy(observation_tensor, deterministic=True)
        loss = th.mean((predicted_action - target) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        th.nn.utils.clip_grad_norm_(actor_parameters, max_norm=1.0)
        optimizer.step()

        steps_completed = step
        final_mse = float(loss.detach().item())
        final_max_error = float(
            th.max(th.abs(predicted_action.detach() - target)).item()
        )
        if step == 1 or step % 250 == 0:
            print(
                f"bc_step={step} mse={final_mse:.10f} "
                f"max_abs_error={final_max_error:.10f}"
            )
        if final_max_error <= args.max_abs_error:
            break

    policy.set_training_mode(False)
    predicted = predict_deterministic_action(policy, fixed.observation)
    final_difference = predicted - expert.normalized_action
    final_mse = float(np.mean(np.square(final_difference)))
    final_max_error = float(np.max(np.abs(final_difference)))
    predicted_validation = fixed.validator.validate(predicted)
    service_validation = validate_expert_services(
        predicted_validation,
        expert,
        fixed.targets,
        fixed.occupancy,
        detection_range_m=float(candidate_config["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(
            float(candidate_config["service_yaw_tolerance_deg"])
        ),
    )
    converged = final_max_error <= args.max_abs_error and service_validation.valid

    metadata = {
        "kind": "fixed_scene_bc_expert_initialization",
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "steps_completed": steps_completed,
        "initial_mse": initial_mse,
        "final_mse": final_mse,
        "final_max_abs_error": final_max_error,
        "max_abs_error_tolerance": args.max_abs_error,
        "log_std_init": args.log_std_init,
        "action_dimension": int(expert.normalized_action.size),
        "expert_objective": expert.objective_value,
        "static_action_valid": predicted_validation.valid,
        "service_action_valid": service_validation.valid,
        "service_diagnostic": service_validation.diagnostic,
        "single_unique_state": True,
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if converged:
        save_bc_checkpoint(args.checkpoint, policy, metadata=metadata)

    print(
        f"bc_summary: initial_mse={initial_mse:.10f} final_mse={final_mse:.10f} "
        f"final_max_abs_error={final_max_error:.10f} "
        f"static_action_valid={predicted_validation.valid} "
        f"service_action_valid={service_validation.valid}"
    )
    print(f"bc_checkpoint={args.checkpoint if converged else 'NOT_WRITTEN'}")
    print(f"bc_metrics={args.metrics}")
    print("bc_initialization_result=" + ("SUCCEEDED" if converged else "FAILED"))
    if not converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
