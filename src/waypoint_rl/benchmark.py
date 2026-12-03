"""Pure aggregation helpers for fixed-scenario policy benchmarks."""

from __future__ import annotations

from collections import Counter
import math
from statistics import fmean, stdev
from typing import Any, Mapping, Sequence


def cyclic_policy_schedule(
    policy_order: Sequence[str],
    runs_per_policy: int,
) -> tuple[tuple[int, str], ...]:
    """Build a cyclically rotated round-robin execution schedule."""
    if not policy_order or len(set(policy_order)) != len(policy_order):
        raise ValueError("policy_order must contain unique policy names.")
    if runs_per_policy < 1:
        raise ValueError("runs_per_policy must be positive.")
    policies = tuple(policy_order)
    schedule: list[tuple[int, str]] = []
    for round_index in range(1, runs_per_policy + 1):
        offset = (round_index - 1) % len(policies)
        rotated = policies[offset:] + policies[:offset]
        schedule.extend((round_index, policy) for policy in rotated)
    return tuple(schedule)


def finite_or_none(value: Any) -> float | None:
    """Convert a numeric value to finite float or JSON-safe None."""

    number = float(value)
    return number if math.isfinite(number) else None


def make_episode_record(
    *,
    sequence: int,
    round_index: int,
    policy: str,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: Mapping[str, Any],
    reset_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the common JSON-safe episode record used by all benchmarks."""

    return {
        "sequence": sequence,
        "round": round_index,
        "policy": policy,
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "outcome": str(info["outcome"]),
        "target_count": int(info["target_count"]),
        "total_target_count": int(info["total_target_count"]),
        "elapsed_sim_time_s": float(info.get("elapsed_sim_time_s", 0.0)),
        "total_length_m": float(info.get("total_length_m", 0.0)),
        "minimum_edge_clearance_m": finite_or_none(
            info.get("minimum_edge_clearance_m", math.inf)
        ),
        "failure_reason": info.get("failure_reason"),
        "execution_failure_reason": info.get("execution_failure_reason"),
        "cancellation_complete": bool(info.get("cancellation_complete", False)),
        "completed_waypoints": info.get("completed_waypoints"),
        "normalized_time": info.get("normalized_time"),
        "normalized_length": info.get("normalized_length"),
        "normalized_clearance_penalty": info.get(
            "normalized_clearance_penalty"
        ),
        "normalized_smoothness": info.get("normalized_smoothness"),
        "waypoint_dispatches": info.get("waypoint_dispatches", []),
        "waypoint_completions": info.get("waypoint_completions", []),
        "waypoint_skips": info.get("waypoint_skips", []),
        "waypoint_short_circuits": info.get("waypoint_short_circuits", []),
        "target_deletions": info.get("target_deletions", []),
        "reset_respawned_targets": list(reset_info.get("respawned_targets", ())),
    }


def classify_skip_intervention(
    record: Mapping[str, Any],
    *,
    skip_policy: str,
    robot: str,
    waypoint_index: int,
    target_id: str,
) -> str:
    """Classify whether an episode reached and executed one skip intervention."""
    if str(record.get("policy")) != skip_policy:
        return "control"
    outcome = str(record.get("outcome", "unknown"))
    skip_executed = any(
        item.get("robot") == robot
        and item.get("waypoint_index") == waypoint_index
        and item.get("target_id") == target_id
        for item in record.get("waypoint_skips", ())
    )
    if skip_executed:
        return f"skip_executed_{outcome}"
    support_dispatched = any(
        item.get("robot") == robot
        and item.get("waypoint_index") == waypoint_index
        for item in record.get("waypoint_dispatches", ())
    )
    if support_dispatched:
        return f"support_dispatched_without_skip_{outcome}"
    return f"pre_skip_opportunity_{outcome}"


def validate_resume_prefix(
    records: Sequence[Mapping[str, Any]],
    schedule: Sequence[tuple[int, str]],
) -> None:
    """Require an existing JSONL log to be an exact schedule prefix."""
    if len(records) > len(schedule):
        raise ValueError("Resume log contains more records than the schedule.")
    for index, record in enumerate(records):
        expected_round, expected_policy = schedule[index]
        expected_sequence = index + 1
        if (
            int(record.get("sequence", -1)) != expected_sequence
            or int(record.get("round", -1)) != expected_round
            or str(record.get("policy", "")) != expected_policy
        ):
            raise ValueError(
                "Resume log is not an exact benchmark schedule prefix at "
                f"record {expected_sequence}."
            )


def paired_policy_differences(
    records: Sequence[Mapping[str, Any]],
    *,
    minuend_policy: str,
    subtrahend_policy: str,
    field: str,
    require_both_success: bool = False,
) -> list[float]:
    """Return round-matched ``minuend - subtrahend`` observations."""
    if minuend_policy == subtrahend_policy:
        raise ValueError("Paired policies must be different.")
    by_round: dict[int, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        round_index = int(record["round"])
        policy = str(record["policy"])
        policies = by_round.setdefault(round_index, {})
        if policy in policies:
            raise ValueError(
                f"Duplicate policy {policy!r} in round {round_index}."
            )
        policies[policy] = record

    differences: list[float] = []
    for round_index in sorted(by_round):
        pair = by_round[round_index]
        if minuend_policy not in pair or subtrahend_policy not in pair:
            continue
        selected = (pair[minuend_policy], pair[subtrahend_policy])
        if require_both_success and not all(
            str(record.get("outcome")) == "success" for record in selected
        ):
            continue
        differences.append(
            float(pair[minuend_policy][field])
            - float(pair[subtrahend_policy][field])
        )
    return differences


def paired_policy_contrast(
    records: Sequence[Mapping[str, Any]],
    *,
    minuend_policy: str,
    subtrahend_policy: str,
) -> dict[str, Any]:
    """Summarize one round-matched policy contrast with explicit conditioning."""
    return {
        "sign_convention": f"{minuend_policy} minus {subtrahend_policy}",
        "reward_all_complete_rounds": numeric_summary(
            paired_policy_differences(
                records,
                minuend_policy=minuend_policy,
                subtrahend_policy=subtrahend_policy,
                field="reward",
            )
        ),
        "reward_both_success": numeric_summary(
            paired_policy_differences(
                records,
                minuend_policy=minuend_policy,
                subtrahend_policy=subtrahend_policy,
                field="reward",
                require_both_success=True,
            )
        ),
        "elapsed_sim_time_s_both_success": numeric_summary(
            paired_policy_differences(
                records,
                minuend_policy=minuend_policy,
                subtrahend_policy=subtrahend_policy,
                field="elapsed_sim_time_s",
                require_both_success=True,
            )
        ),
        "total_length_m_both_success": numeric_summary(
            paired_policy_differences(
                records,
                minuend_policy=minuend_policy,
                subtrahend_policy=subtrahend_policy,
                field="total_length_m",
                require_both_success=True,
            )
        ),
    }


def factorial_interaction_differences(
    records: Sequence[Mapping[str, Any]],
    *,
    joint_policy: str,
    policy_only: str,
    intervention_only: str,
    control: str,
    field: str,
    require_all_success: bool = False,
) -> list[float]:
    """Return round-matched difference-in-differences observations."""
    policies = (joint_policy, policy_only, intervention_only, control)
    if len(set(policies)) != len(policies):
        raise ValueError("Factorial policies must be unique.")
    by_round: dict[int, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        round_index = int(record["round"])
        policy = str(record["policy"])
        round_records = by_round.setdefault(round_index, {})
        if policy in round_records:
            raise ValueError(
                f"Duplicate policy {policy!r} in round {round_index}."
            )
        round_records[policy] = record

    interactions: list[float] = []
    for round_index in sorted(by_round):
        round_records = by_round[round_index]
        if not all(policy in round_records for policy in policies):
            continue
        selected = tuple(round_records[policy] for policy in policies)
        if require_all_success and not all(
            str(record.get("outcome")) == "success" for record in selected
        ):
            continue
        interactions.append(
            float(round_records[joint_policy][field])
            - float(round_records[policy_only][field])
            - float(round_records[intervention_only][field])
            + float(round_records[control][field])
        )
    return interactions


def numeric_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return paper-ready descriptive statistics with sample standard deviation."""
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": len(finite),
        "mean": fmean(finite),
        "std": stdev(finite) if len(finite) > 1 else 0.0,
        "min": min(finite),
        "max": max(finite),
    }


def summarize_policy_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize one policy using all rewards and success-only motion metrics."""
    if not records:
        raise ValueError("At least one benchmark record is required.")
    outcomes = Counter(str(record["outcome"]) for record in records)
    successes = [record for record in records if record["outcome"] == "success"]
    failure_reasons = Counter(
        str(record["failure_reason"])
        for record in records
        if record.get("failure_reason") is not None
    )
    return {
        "episodes": len(records),
        "successes": len(successes),
        "success_rate": len(successes) / len(records),
        "outcome_counts": dict(sorted(outcomes.items())),
        "failure_reason_counts": dict(sorted(failure_reasons.items())),
        "reward": numeric_summary([float(record["reward"]) for record in records]),
        "target_count": numeric_summary(
            [float(record["target_count"]) for record in records]
        ),
        "successful_elapsed_sim_time_s": numeric_summary(
            [float(record["elapsed_sim_time_s"]) for record in successes]
        ),
        "successful_total_length_m": numeric_summary(
            [float(record["total_length_m"]) for record in successes]
        ),
        "successful_minimum_edge_clearance_m": numeric_summary(
            [float(record["minimum_edge_clearance_m"]) for record in successes
             if record.get("minimum_edge_clearance_m") is not None]
        ),
    }


def summarize_benchmark(
    records: Sequence[Mapping[str, Any]],
    policy_order: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Group benchmark records in a stable caller-specified policy order."""
    if not policy_order or len(set(policy_order)) != len(policy_order):
        raise ValueError("policy_order must contain unique policy names.")
    unknown = sorted(
        {str(record["policy"]) for record in records} - set(policy_order)
    )
    if unknown:
        raise ValueError(f"Records contain unknown policies: {unknown}")
    return {
        policy: summarize_policy_records(
            [record for record in records if record["policy"] == policy]
        )
        for policy in policy_order
    }
