"""Summarize enriched benchmark JSONL into route-level timing evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from waypoint_rl.execution_audit import summarize_execution_audit


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_episodes.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "refined_vi_pilot_audit.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("The episode log is empty.")
    summary = summarize_execution_audit(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "episode_log": str(args.input),
                "policies": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for policy, result in summary.items():
        waypoint_durations = result["waypoint_navigation_duration_s"]
        slowest = sorted(
            waypoint_durations.items(),
            key=lambda item: float(item[1]["mean"]),
            reverse=True,
        )[:3]
        print(
            f"execution_audit: policy={policy} episodes={result['episodes']} "
            f"slowest_waypoints={[(key, value['mean']) for key, value in slowest]} "
            f"incomplete={result['incomplete_dispatch_counts']}"
        )
    print(f"execution_audit_output={args.output}")
    print("summarize_execution_audit_result=SUCCEEDED")


if __name__ == "__main__":
    main()
