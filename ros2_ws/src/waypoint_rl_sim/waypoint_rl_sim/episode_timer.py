"""ROS-independent simulation-time episode deadline."""

from __future__ import annotations

import math


class SimulationEpisodeTimer:
    def __init__(self, timeout_s: float) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("timeout_s must be finite and positive.")
        self.timeout_s = timeout_s
        self.started_at_s: float | None = None
        self._last_time_s: float | None = None

    def start(self, now_s: float) -> None:
        self._validate_time(now_s)
        if self.started_at_s is not None:
            raise RuntimeError("Episode timer has already started.")
        self.started_at_s = now_s
        self._last_time_s = now_s

    def elapsed_s(self, now_s: float) -> float:
        self._validate_running_time(now_s)
        assert self.started_at_s is not None
        self._last_time_s = now_s
        return max(0.0, now_s - self.started_at_s)

    def remaining_s(self, now_s: float) -> float:
        return max(0.0, self.timeout_s - self.elapsed_s(now_s))

    def timed_out(self, now_s: float) -> bool:
        return self.elapsed_s(now_s) + 1e-9 >= self.timeout_s

    def _validate_running_time(self, now_s: float) -> None:
        self._validate_time(now_s)
        if self.started_at_s is None:
            raise RuntimeError("Episode timer has not started.")
        if self._last_time_s is not None and now_s + 1e-9 < self._last_time_s:
            raise ValueError("Simulation time must not move backwards.")

    @staticmethod
    def _validate_time(now_s: float) -> None:
        if not math.isfinite(now_s) or now_s < 0.0:
            raise ValueError("Simulation time must be finite and nonnegative.")
