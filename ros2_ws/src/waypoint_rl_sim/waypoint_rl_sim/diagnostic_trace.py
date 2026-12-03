"""Bounded, detached diagnostic snapshots; never used for control or reward."""

from collections import deque
from copy import deepcopy
import math
from typing import Any


def json_safe(value: Any) -> Any:
    """Replace nonfinite floats explicitly rather than writing invalid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class DiagnosticTrace:
    """Retain startup samples, terminal-adjacent samples and first failure."""

    def __init__(self, capacity: int = 100, *, focus: tuple[str, tuple[int, ...]] | None = None,
                 focus_capacity: int = 6000) -> None:
        if capacity < 1 or focus_capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.first: list[dict] = []
        self.tail: deque[dict] = deque(maxlen=capacity)
        self.first_failure: dict | None = None
        self.count = 0
        self.focus = focus
        self.focus_capacity = focus_capacity
        self.focus_samples: list[dict] = []
        self.focus_count = 0

    def append(self, snapshot: dict) -> None:
        row = deepcopy(snapshot)
        row["sample_index"] = self.count
        self.count += 1
        if len(self.first) < self.capacity:
            self.first.append(row)
        self.tail.append(row)
        if self.focus is not None:
            robot, numbers = self.focus
            goal = row.get("navigation", {}).get(robot, {})
            if goal.get("waypoint_number") in numbers:
                self.focus_count += 1
                if len(self.focus_samples) < self.focus_capacity:
                    self.focus_samples.append(row)
        if row.get("failure_reason") and self.first_failure is None:
            self.first_failure = row

    def payload(self) -> dict:
        return json_safe(deepcopy({
            "sample_count": self.count,
            "capacity_per_window": self.capacity,
            "first_samples": self.first,
            "last_samples": list(self.tail),
            "first_failure": self.first_failure,
            "focus": self.focus,
            "focus_samples": self.focus_samples,
            "focus_sample_count": self.focus_count,
            "focus_dropped_samples": self.focus_count - len(self.focus_samples),
        }))


class NavigationDiagnostic:
    """Latest goal-scoped feedback; never participates in scheduling."""

    def __init__(self) -> None:
        self.goals: dict[str, dict] = {}

    def dispatch(self, dispatch) -> dict:
        waypoint = dispatch.waypoint
        row = {"waypoint_number": dispatch.waypoint_index + 1,
               "issued_at_sim_s": dispatch.issued_at_s, "status": "sent",
               "goal": {"x": waypoint.x, "y": waypoint.y, "yaw": waypoint.yaw},
               "feedback": None, "max_recoveries": None}
        self.goals[dispatch.robot] = row
        return row

    def feedback(self, robot: str, row: dict, message, now_s: float | None) -> None:
        if self.goals.get(robot) is not row:
            return
        feedback = message.feedback
        pose = feedback.current_pose.pose
        q = pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        error = row["goal"]["yaw"] - yaw
        stamp = feedback.current_pose.header.stamp
        row["feedback"] = {
            "received_sim_time_s": now_s,
            "pose_stamp_s": float(stamp.sec) + float(stamp.nanosec) * 1e-9,
            "frame_id": feedback.current_pose.header.frame_id,
            "current_pose": {"x": pose.position.x, "y": pose.position.y, "yaw": yaw},
            "goal_distance_m": (math.hypot(row["goal"]["x"] - pose.position.x, row["goal"]["y"] - pose.position.y)
                                if feedback.current_pose.header.frame_id == "map" else None),
            "goal_yaw_error_rad": (math.atan2(math.sin(error), math.cos(error))
                                   if feedback.current_pose.header.frame_id == "map" else None),
            "distance_remaining_m": float(feedback.distance_remaining),
            "number_of_recoveries": int(feedback.number_of_recoveries),
        }
        row["max_recoveries"] = max(row["max_recoveries"] or 0, int(feedback.number_of_recoveries))

    def status(self, robot: str, value: str) -> None:
        if robot in self.goals:
            self.goals[robot]["status"] = value

    def snapshot(self) -> dict:
        return deepcopy(self.goals)
