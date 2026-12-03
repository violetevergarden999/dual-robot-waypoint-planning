"""ROS-independent contracts and SDF helpers for episode reset."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
import time
from typing import Callable, Sequence


class ContinuousStabilityWindow:
    """Require advancing sensor evidence, resetting on every observed violation."""

    def __init__(self, duration_s: float = 1.0) -> None:
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("Stability duration must be finite and positive.")
        self.duration_s = duration_s
        self.since_s: float | None = None
        self.last_s: float | None = None
        self.generation: int | None = None

    def update(self, evidence_s: float, valid: bool, generation: int) -> bool:
        if (
            not math.isfinite(evidence_s) or not valid
            or (self.last_s is not None and evidence_s < self.last_s)
            or (self.generation is not None and generation != self.generation)
        ):
            self.since_s = None
        self.generation = generation
        self.last_s = evidence_s if math.isfinite(evidence_s) else None
        if not valid or not math.isfinite(evidence_s):
            return False
        if self.since_s is None:
            self.since_s = evidence_s
        return evidence_s - self.since_s + 1e-9 >= self.duration_s


@dataclass(frozen=True)
class RobotResetPose:
    name: str
    x: float
    y: float
    z: float
    yaw: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Robot name must not be empty.")
        if not all(math.isfinite(value) for value in (self.x, self.y, self.z, self.yaw)):
            raise ValueError("Robot reset pose must contain finite values.")


@dataclass(frozen=True)
class TargetResetSpec:
    target_id: str
    entity_name: str
    x: float
    y: float
    radius_m: float = 0.06
    height_m: float = 0.15

    def __post_init__(self) -> None:
        if not self.target_id or not self.entity_name:
            raise ValueError("Target ID and entity name must not be empty.")
        if not all(math.isfinite(value) for value in (self.x, self.y)):
            raise ValueError("Target reset position must contain finite values.")
        if self.radius_m <= 0.0 or self.height_m <= 0.0:
            raise ValueError("Target dimensions must be positive.")

    @property
    def z(self) -> float:
        return 0.5 * self.height_m


def render_target_model_sdf(target: TargetResetSpec) -> str:
    """Render the self-contained target model used for post-deletion respawn."""
    model_name = escape(target.entity_name, quote=True)
    geometry = (
        f"<cylinder><radius>{target.radius_m:.6f}</radius>"
        f"<length>{target.height_m:.6f}</length></cylinder>"
    )
    return "\n".join(
        (
            '<?xml version="1.0"?>',
            '<sdf version="1.6">',
            f'  <model name="{model_name}">',
            '    <static>true</static>',
            '    <link name="body">',
            f'      <collision name="collision"><geometry>{geometry}</geometry></collision>',
            f'      <visual name="visual"><geometry>{geometry}</geometry>',
            '        <material><ambient>0.85 0.05 0.05 1</ambient>',
            '        <diffuse>0.95 0.08 0.08 1</diffuse></material>',
            '      </visual>',
            '    </link>',
            '  </model>',
            '</sdf>',
        )
    )


def wait_for_entities_present(
    entity_names: Sequence[str],
    entity_exists: Callable[[str], bool],
    spin_once: Callable[[float], None],
    *,
    timeout_s: float,
    stable_absence_s: float = 0.0,
    stable_presence_s: float = 0.0,
    restore_missing: Callable[[str], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> tuple[str, ...]:
    """Restore missing entities and require stable Gazebo state visibility."""
    if not entity_names:
        return ()
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and positive.")
    if not math.isfinite(stable_absence_s) or stable_absence_s < 0.0:
        raise ValueError("stable_absence_s must be finite and non-negative.")
    if not math.isfinite(stable_presence_s) or stable_presence_s < 0.0:
        raise ValueError("stable_presence_s must be finite and non-negative.")
    deadline = monotonic() + timeout_s
    missing = tuple(entity_names)
    restore_requested: set[str] = set()
    missing_since: dict[str, float] = {}
    present_since: dict[str, float] = {}
    while True:
        now = monotonic()
        missing_names: list[str] = []
        for name in entity_names:
            first_missing = missing_since.get(name)
            if (
                restore_missing is not None
                and name not in restore_requested
                and first_missing is not None
                and now - first_missing < stable_absence_s
            ):
                # Gazebo logs every expected negative GetEntityState response as
                # an error.  After the first negative sample, wait out the
                # absence window before issuing the single confirmation query.
                missing_names.append(name)
                continue
            if entity_exists(name):
                missing_since.pop(name, None)
                present_since.setdefault(name, now)
                continue
            missing_names.append(name)
            present_since.pop(name, None)
            first_missing = missing_since.setdefault(name, now)
            if (
                restore_missing is not None
                and name not in restore_requested
                and now - first_missing >= stable_absence_s
            ):
                restore_missing(name)
                restore_requested.add(name)
        missing = tuple(missing_names)
        if not missing and all(
            now - present_since[name] >= stable_presence_s
            for name in entity_names
        ):
            return ()
        if monotonic() >= deadline:
            # An all-present sample is insufficient when the stability window
            # itself could not be completed before the deadline.
            return missing if missing else tuple(entity_names)
        spin_once(0.05)


def planar_pose_error(
    actual_x: float,
    actual_y: float,
    actual_yaw: float,
    expected: RobotResetPose,
) -> tuple[float, float]:
    """Return translation and wrapped-yaw reset errors."""
    translation = math.hypot(actual_x - expected.x, actual_y - expected.y)
    yaw_error = abs(
        math.atan2(
            math.sin(actual_yaw - expected.yaw),
            math.cos(actual_yaw - expected.yaw),
        )
    )
    return translation, yaw_error
