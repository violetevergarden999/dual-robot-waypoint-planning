"""Aggregate target and waypoint timing evidence from episode JSONL records."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from .benchmark import numeric_summary


def summarize_execution_audit(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, object]]:
    """Summarize terminal reward components and event timing by policy."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("policy", "unknown"))].append(record)
    return {
        policy: _summarize_policy(policy_records)
        for policy, policy_records in sorted(grouped.items())
    }


def _summarize_policy(records: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    completion_durations: dict[tuple[str, int], list[float]] = defaultdict(list)
    target_deletion_times: dict[str, list[float]] = defaultdict(list)
    incomplete_dispatches: Counter[str] = Counter()
    for record in records:
        completed_keys: set[tuple[str, int]] = set()
        for completion in record.get("waypoint_completions", []):
            key = (
                str(completion["robot"]),
                int(completion["waypoint_index"]),
            )
            completed_keys.add(key)
            completion_durations[key].append(
                float(completion["navigation_duration_s"])
            )
        for dispatch in record.get("waypoint_dispatches", []):
            key = (str(dispatch["robot"]), int(dispatch["waypoint_index"]))
            if key not in completed_keys:
                incomplete_dispatches[f"{key[0]}:{key[1] + 1}"] += 1
        for deletion in record.get("target_deletions", []):
            elapsed = deletion.get("deleted_elapsed_s")
            if elapsed is not None:
                target_deletion_times[str(deletion["target_id"])].append(
                    float(elapsed)
                )
    component_names = (
        "normalized_time",
        "normalized_length",
        "normalized_clearance_penalty",
        "normalized_smoothness",
    )
    return {
        "episodes": len(records),
        "reward_components": {
            component: numeric_summary(
                [
                    float(record[component])
                    for record in records
                    if record.get(component) is not None
                ]
            )
            for component in component_names
        },
        "waypoint_navigation_duration_s": {
            f"{robot}:{index + 1}": numeric_summary(values)
            for (robot, index), values in sorted(completion_durations.items())
        },
        "target_deleted_elapsed_s": {
            target_id: numeric_summary(values)
            for target_id, values in sorted(target_deletion_times.items())
        },
        "incomplete_dispatch_counts": dict(sorted(incomplete_dispatches.items())),
    }
