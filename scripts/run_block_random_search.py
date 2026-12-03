"""Reviewer 3-3: search seven route blocks from the frozen BC action."""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
from statistics import mean
from typing import TextIO

import numpy as np

from waypoint_rl.block_residual import (
    BlockResidualTransform,
    SemanticRouteBlock,
    build_semantic_route_blocks,
    freeze_skipped_support_coordinates,
)
from waypoint_rl.expert import (
    load_expert_artifact,
    service_support_waypoint_map,
    validate_expert_services,
)
from waypoint_rl.fixed_scenario import load_fixed_scenario
from waypoint_rl.gym_env import SingleDecisionWaypointEnv

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/skip_aware_block_residual_ppo_signal56_01_training.json"
# Candidate 0 is the incumbent. Mirroring balances mean run position.
ORDER = (0, 1, 2, 3, 3, 2, 1, 0)


def candidates(base: np.ndarray, block: SemanticRouteBlock, scale: float,
               sigma: float, rng: np.random.Generator) -> list[np.ndarray]:
    transform = BlockResidualTransform(base, block, scale)
    residuals = rng.normal(0, sigma, size=(3, transform.action_dimension))
    return [base.copy(), *(transform.apply(r) for r in np.clip(residuals, -1, 1))]


def run_block(env: SingleDecisionWaypointEnv, actions: list[np.ndarray],
              name: str, stage: int, log: TextIO) -> dict:
    scores: list[list[float]] = [[] for _ in actions]
    successes = [0] * len(actions)
    for slot, candidate in enumerate(ORDER, start=1):
        episode = (stage - 1) * len(ORDER) + slot
        env.reset()
        _, reward, _, _, info = env.step(actions[candidate])
        scores[candidate].append(float(reward))
        successes[candidate] += int(info["outcome"] == "success")
        record = {
            "episode": episode, "stage": stage, "active_block": name,
            "candidate": candidate, "repeat": len(scores[candidate]),
            "absolute_action": actions[candidate].tolist(), "reward": float(reward),
        }
        for key in ("outcome", "target_count", "total_target_count", "failure_reason",
                    "invalid_diagnostic", "elapsed_sim_time_s", "total_length_m",
                    "nav2_dispatched", "waypoint_skips"):
            record[key] = info.get(key)
        log.write(json.dumps(record, allow_nan=False) + "\n")
        log.flush()
        print(f"episode={episode}/56 block={name} candidate={candidate} "
              f"outcome={info['outcome']} reward={reward:.6f}", flush=True)

    averages = [mean(pair) for pair in scores]
    selected = 0
    for candidate in range(1, len(actions)):
        if successes[candidate] == 2 and averages[candidate] > averages[selected]:
            selected = candidate
    return {"block": name, "mean_rewards": averages, "success_counts": successes,
            "selected_candidate": selected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-only", action="store_true",
                        help="Check the search setup without ROS or output files.")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/review33_block_random_search")
    parser.add_argument("--training-summary", type=Path, default=REFERENCE,
                        help="56-episode PPO training summary defining the shared search setup.")
    args = parser.parse_args()
    ref = json.loads(args.training_summary.read_text(encoding="utf-8"))
    initial = np.asarray(ref["initial_action"], dtype=np.float32)
    current = initial.copy()
    fixed = load_fixed_scenario(ROOT)
    expert = load_expert_artifact(ROOT / ref["expert"], waypoint_count=fixed.validator.waypoint_count)
    rules = service_support_waypoint_map(expert, target_ids=("T1",))
    blocks, frozen = freeze_skipped_support_coordinates(build_semantic_route_blocks(expert), rules)
    by_name = {block.name: block for block in blocks}
    stages = ref["stages"]
    order = [stage["block"]["name"] for stage in stages]
    if (len(stages) != 7 or len(set(order)) != 7 or order != ref["block_order"]
            or list(frozen) != ref["frozen_action_indices"]):
        raise ValueError("Route blocks do not match the 56-episode PPO reference.")
    cfg = fixed.config["candidate_graph"]
    validate_services = partial(
        validate_expert_services, expert=expert, targets=fixed.targets, occupancy=fixed.occupancy,
        detection_range_m=float(cfg["service_detection_range_m"]),
        yaw_tolerance_rad=math.radians(cfg["service_yaw_tolerance_deg"]),
    )
    baseline = validate_services(fixed.validator.validate(initial))
    if not baseline.valid:
        raise ValueError(f"Invalid initial BC action: {baseline.diagnostic}")
    sigma = math.exp(ref["fixed_log_std"])
    seed = ref["seed"]
    for stage, name in zip(stages, order):
        block = by_name[name]
        if list(block.action_indices) != stage["block"]["action_indices"] or stage["episodes"] != 8:
            raise ValueError(f"Reference coordinate mask or budget mismatch for {name}.")
    if args.offline_only:
        rng = np.random.default_rng(seed)
        for stage, name in zip(stages, order):
            actions = candidates(initial, by_name[name], stage["residual_scale"], sigma, rng)
            valid = sum(validate_services(fixed.validator.validate(a)).valid for a in actions)
            print(f"block={name} scale={stage['residual_scale']} valid_from_bc={valid}/4")
        print("offline_check=PASSED blocks=7 scheduled_episodes=56")
        return

    from waypoint_rl_sim.fixed_backend import build_fixed_ros_backend

    args.output_dir.mkdir(parents=True, exist_ok=False)
    backend = build_fixed_ros_backend(fixed)
    decisions = []
    rng = np.random.default_rng(seed)
    try:
        backend.configure_target_aware_support_skipping(rules)
        env = SingleDecisionWaypointEnv(fixed.observation, fixed.validator, backend,
                                        total_target_count=len(fixed.targets),
                                        validation_hook=validate_services)
        with (args.output_dir / "episodes.jsonl").open("x", encoding="utf-8") as log:
            for index, (stage, name) in enumerate(zip(stages, order), start=1):
                scale = stage["residual_scale"]
                actions = candidates(current, by_name[name], scale, sigma, rng)
                decision = run_block(env, actions, name, index, log)
                current = actions[decision["selected_candidate"]]
                decisions.append({**decision, "residual_scale": scale})
                print(f"block_complete={name} selected={decision['selected_candidate']}", flush=True)
    finally:
        backend.close()
    summary = {
        "method": "block_random_search", "seed": seed, "ppo_reference": (REFERENCE.name if args.training_summary.resolve() == REFERENCE.resolve()
                          else str(args.training_summary.resolve())),
        "executor_mode": ref["executor_mode"], "skip_aware_target_ids": ["T1"],
        "total_search_episodes": len(decisions) * len(ORDER), "stages": decisions,
        "frozen_action_indices": list(frozen), "initial_action": initial.tolist(),
        "final_action": current.tolist(),
    }
    result = args.output_dir / "search_result.json"
    result.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"block_random_search=COMPLETED result={result}")


if __name__ == "__main__":
    main()
