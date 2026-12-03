"""ROS-independent core for the BC-PPO Nav2 waypoint project."""

from .actions import decode_joint_action, route_with_yaws
from .candidates import CandidateGraph, build_candidate_graph
from .domain import FailureReason, Pose2D, Target, Waypoint
from .episode import (
    ActionValidationResult,
    BackendEpisodeResult,
    EpisodeOutcome,
    StaticJointActionValidator,
    TerminalTransition,
    invalid_action_metrics,
    terminal_transition,
)
from .expert_dataset import generate_vi_expert_dataset
from .observation import IMAGE_CHANNELS, ROBOT_ORDER, build_fixed_observation
from .multiscenario_bc import build_bc_supervised_splits, evaluate_bc_actions
from .occupancy import MapMetadata, OccupancyMap, load_pgm
from .reward import EpisodeMetrics, RewardWeights, calculate_terminal_reward
from .scenario_dataset import (
    SurrogateFeasibilityContract,
    TargetGeneralizationConfig,
    TargetScenarioDataset,
    generate_target_scenario_dataset,
)
from .traditional_routing import (
    BalancedAssignment,
    TraditionalRoutingPlan,
    solve_balanced_distance_assignment,
    solve_distance_assignment_open_tsp,
    solve_open_tsp_order,
)
from .worldgen import CellRectangle, occupied_rectangles, render_gazebo_world

__all__ = [
    "CandidateGraph",
    "CellRectangle",
    "ActionValidationResult",
    "BackendEpisodeResult",
    "EpisodeMetrics",
    "EpisodeOutcome",
    "FailureReason",
    "MapMetadata",
    "OccupancyMap",
    "Pose2D",
    "RewardWeights",
    "ROBOT_ORDER",
    "IMAGE_CHANNELS",
    "StaticJointActionValidator",
    "SurrogateFeasibilityContract",
    "Target",
    "TargetGeneralizationConfig",
    "TargetScenarioDataset",
    "BalancedAssignment",
    "TraditionalRoutingPlan",
    "Waypoint",
    "build_candidate_graph",
    "build_bc_supervised_splits",
    "build_fixed_observation",
    "calculate_terminal_reward",
    "decode_joint_action",
    "generate_target_scenario_dataset",
    "generate_vi_expert_dataset",
    "evaluate_bc_actions",
    "load_pgm",
    "occupied_rectangles",
    "render_gazebo_world",
    "route_with_yaws",
    "solve_balanced_distance_assignment",
    "solve_distance_assignment_open_tsp",
    "solve_open_tsp_order",
    "TerminalTransition",
    "invalid_action_metrics",
    "terminal_transition",
]
