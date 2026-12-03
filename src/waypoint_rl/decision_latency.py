"""Auditable timing primitives for high-level decision benchmarks."""

from __future__ import annotations

import gc
import hashlib
import math
from pathlib import Path
import statistics
import time
from typing import Callable, Mapping

import numpy as np


def cyclic_timing_schedule(
    method_names: tuple[str, ...],
    repeats: int,
) -> tuple[tuple[int, str], ...]:
    """Rotate method order every round to reduce fixed-order timing bias."""
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    if not method_names or len(set(method_names)) != len(method_names):
        raise ValueError("method_names must be nonempty and unique.")
    schedule: list[tuple[int, str]] = []
    for round_index in range(1, repeats + 1):
        offset = (round_index - 1) % len(method_names)
        order = method_names[offset:] + method_names[:offset]
        schedule.extend((round_index, name) for name in order)
    return tuple(schedule)


def measure_interleaved(
    operations: Mapping[str, Callable[[], object]],
    *,
    repeats: int,
    warmups: int | Mapping[str, int] = 0,
) -> dict[str, object]:
    """Measure operations with a cyclic order and retain every raw sample."""
    method_names = tuple(operations)
    schedule = cyclic_timing_schedule(method_names, repeats)
    warmup_counts = _warmup_counts(method_names, warmups)
    for name in method_names:
        for _ in range(warmup_counts[name]):
            operations[name]()

    samples = {name: [] for name in method_names}
    sequence = 0
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for round_index, name in schedule:
            sequence += 1
            wall_start = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            result = operations[name]()
            cpu_end = time.process_time_ns()
            wall_end = time.perf_counter_ns()
            if result is None:
                raise RuntimeError(f"Timed operation {name} returned None.")
            samples[name].append(
                {
                    "sequence": sequence,
                    "round": round_index,
                    "wall_time_ms": (wall_end - wall_start) / 1e6,
                    "process_cpu_time_ms": (cpu_end - cpu_start) / 1e6,
                }
            )
    finally:
        if gc_enabled:
            gc.enable()

    methods: dict[str, object] = {}
    for name in method_names:
        method_samples = samples[name]
        methods[name] = {
            "repeats": repeats,
            "warmup_calls": warmup_counts[name],
            "wall_time_ms": numeric_timing_summary(
                [float(sample["wall_time_ms"]) for sample in method_samples]
            ),
            "process_cpu_time_ms": numeric_timing_summary(
                [
                    float(sample["process_cpu_time_ms"])
                    for sample in method_samples
                ]
            ),
            "samples": method_samples,
        }
    return {
        "method_order": list(method_names),
        "schedule": [
            {"round": round_index, "method": name}
            for round_index, name in schedule
        ],
        "methods": methods,
    }


def numeric_timing_summary(values: list[float]) -> dict[str, float | int]:
    """Summarize finite timing samples with sample standard deviation."""
    if not values or any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("Timing values must be finite, nonnegative, and nonempty.")
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "std": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "min": ordered[0],
        "p05": _linear_percentile(ordered, 0.05),
        "p25": _linear_percentile(ordered, 0.25),
        "median": statistics.median(ordered),
        "p75": _linear_percentile(ordered, 0.75),
        "p95": _linear_percentile(ordered, 0.95),
        "max": ordered[-1],
    }


def action_sha256(action: np.ndarray) -> str:
    """Hash a finite flattened float32 action using a fixed byte contract."""
    normalized = np.asarray(action, dtype="<f4").reshape(-1)
    if normalized.size == 0 or not np.all(np.isfinite(normalized)):
        raise ValueError("Action must be finite and nonempty.")
    return hashlib.sha256(normalized.tobytes(order="C")).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Hash one artifact without loading the complete file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _warmup_counts(
    method_names: tuple[str, ...],
    warmups: int | Mapping[str, int],
) -> dict[str, int]:
    if isinstance(warmups, int):
        if warmups < 0:
            raise ValueError("warmups must be nonnegative.")
        return {name: warmups for name in method_names}
    if set(warmups) != set(method_names):
        raise ValueError("Warmup mapping must contain every method exactly once.")
    result = {name: int(warmups[name]) for name in method_names}
    if any(value < 0 for value in result.values()):
        raise ValueError("warmups must be nonnegative.")
    return result


def _linear_percentile(ordered: list[float], quantile: float) -> float:
    rank = (len(ordered) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])
