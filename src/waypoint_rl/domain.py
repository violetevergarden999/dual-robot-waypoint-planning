"""Shared immutable domain objects."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float = 0.0


@dataclass(frozen=True)
class Target:
    target_id: str
    x: float
    y: float


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    yaw: float


class FailureReason(str, Enum):
    INVALID_WAYPOINT = "invalid_waypoint"
    NAV2_ABORT = "nav2_abort"
    WAYPOINT_TIMEOUT = "waypoint_timeout"
    ROBOT_OBSTACLE_COLLISION = "robot_obstacle_collision"
    ROBOT_ROBOT_COLLISION = "robot_robot_collision"

