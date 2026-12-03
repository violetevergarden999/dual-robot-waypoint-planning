"""Pure gate and real adapter-method tests without requiring ROS bindings."""

from pathlib import Path
import ast
from collections.abc import Mapping
from collections import deque
import math
import sys
from types import SimpleNamespace
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT_ROOT / "ros2_ws/src/waypoint_rl_sim/waypoint_rl_sim"
sys.path.insert(0, str(PACKAGE.parent))
from waypoint_rl_sim.reset_state import ContinuousStabilityWindow, RobotResetPose, planar_pose_error
from waypoint_rl_sim.episode_timer import SimulationEpisodeTimer
from waypoint_rl.episode import BackendEpisodeResult
from waypoint_rl.reward import EpisodeMetrics


def adapter_class(filename: str, class_name: str, methods: set[str], namespace: dict) -> type:
    tree = ast.parse((PACKAGE / filename).read_text(encoding="utf-8"))
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == class_name)
    node.bases = []
    node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in methods]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(PACKAGE / filename), "exec"), namespace)
    return namespace[class_name]


class WindowTests(unittest.TestCase):
    def test_frozen_time_and_bad_sample_cannot_satisfy_hold(self) -> None:
        gate = ContinuousStabilityWindow(1.0)
        for _ in range(50):
            self.assertFalse(gate.update(0.0, True, 0))
        self.assertFalse(gate.update(0.8, False, 0))
        self.assertFalse(gate.update(1.0, True, 0))
        self.assertTrue(gate.update(2.0, True, 0))

    def test_observed_pulse_and_backward_clock_reset_hold(self) -> None:
        gate = ContinuousStabilityWindow(1.0)
        gate.update(5.0, True, 0)
        self.assertFalse(gate.update(6.0, True, 1))
        self.assertFalse(gate.update(5.9, True, 1))
        self.assertFalse(gate.update(6.8, True, 1))
        self.assertTrue(gate.update(7.0, True, 1))


class _Endpoint:
    def __init__(self, publish=None) -> None:
        self.publish_callback = publish
        self.published = 0

    def publish(self, message) -> None:
        self.published += 1
        if self.publish_callback is not None:
            self.publish_callback(message)


class _ReadyClient:
    def __init__(self, ready: bool = True) -> None:
        self.ready = ready

    def service_is_ready(self) -> bool:
        return self.ready


class ReadinessAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wall = 10.0
        names = {
            "wait_until_ready",
            "_command_pipeline_diagnostics",
            "_readiness_failure_message",
        }
        cls = adapter_class(
            "episode_reset_manager.py",
            "EpisodeResetManager",
            names,
            {
                "time": SimpleNamespace(monotonic=lambda: self.wall),
                "math": math,
                "rclpy": SimpleNamespace(ok=lambda: True),
                "ROBOT_NAMES": ("robot1", "robot2"),
                "Mapping": Mapping,
                "Twist": lambda: None,
            },
        )
        self.manager = cls()
        self.manager.service_timeout_s = 0.6
        self.manager.latest_sim_time_s = 1.0
        self.manager.command_samples = {
            "robot1": None,
            "robot2": None,
        }
        self.manager.last_readiness_diagnostics = {}
        self.manager.last_readiness_error = None
        self.manager.stop_request_publishers = {
            name: _Endpoint() for name in ("robot1", "robot2")
        }
        self.manager.command_subscriptions = {
            name: object() for name in ("robot1", "robot2")
        }
        self.input_subscribers = {
            f"/{name}/cmd_vel_nav": 1 for name in ("robot1", "robot2")
        }
        self.output_publishers = {
            f"/{name}/cmd_vel": 1 for name in ("robot1", "robot2")
        }
        self.manager.count_subscribers = self.input_subscribers.__getitem__
        self.manager.count_publishers = self.output_publishers.__getitem__
        client = _ReadyClient()
        self.manager.get_entity_client = client
        self.manager.set_entity_client = client
        self.manager.spawn_entity_client = client
        self.manager.initial_pose_clients = {
            name: client for name in ("robot1", "robot2")
        }
        self.manager.clear_costmap_clients = {
            (name, scope): client
            for name in ("robot1", "robot2")
            for scope in ("global", "local")
        }

    def set_command(self, robot: str, value: float = 0.0) -> None:
        self.manager.command_samples[robot] = {
            "magnitude": value,
            "received_wall_s": self.wall,
            "linear_x": value,
            "angular_z": 0.0,
        }

    def tick(self, duration_s: float) -> None:
        self.wall += duration_s

    def test_fresh_zero_handshake_accepts_both_active_pipelines(self) -> None:
        def spin(duration_s: float) -> None:
            self.tick(duration_s)
            if self.wall >= 10.2:
                self.set_command("robot1")
                self.set_command("robot2")

        self.assertTrue(self.manager.wait_until_ready(spin_once=spin))
        self.assertGreater(
            self.manager.stop_request_publishers["robot1"].published,
            0,
        )
        self.assertGreater(
            self.manager.stop_request_publishers["robot2"].published,
            0,
        )
        self.assertIsNone(self.manager.last_readiness_error)

    def test_inactive_robot_is_reported_before_reset(self) -> None:
        def spin(duration_s: float) -> None:
            self.tick(duration_s)
            self.set_command("robot1")

        self.assertFalse(self.manager.wait_until_ready(spin_once=spin))
        self.assertIn(
            "robot2 produced no downstream cmd_vel after zero request",
            self.manager.last_readiness_error,
        )
        self.assertNotIn(
            "robot1 produced no downstream cmd_vel",
            self.manager.last_readiness_error,
        )

    def test_unmatched_endpoint_does_not_start_handshake(self) -> None:
        self.input_subscribers["/robot2/cmd_vel_nav"] = 0
        self.assertFalse(self.manager.wait_until_ready(spin_once=self.tick))
        self.assertIn(
            "robot2 endpoints unmatched",
            self.manager.last_readiness_error,
        )
        self.assertEqual(
            self.manager.stop_request_publishers["robot1"].published,
            0,
        )

    def test_zero_observed_before_request_is_not_reused(self) -> None:
        self.set_command("robot1")
        self.set_command("robot2")
        self.wall += 0.1
        self.assertFalse(self.manager.wait_until_ready(spin_once=self.tick))
        self.assertIn(
            "robot1 produced no downstream cmd_vel after zero request",
            self.manager.last_readiness_error,
        )
        self.assertIn(
            "robot2 produced no downstream cmd_vel after zero request",
            self.manager.last_readiness_error,
        )


class QuiescenceAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wall = 10.0
        self.published = 0
        names = {"_wait_for_quiescence", "wait_for_stopped", "wait_for_robot_stopped", "verify_start_ready", "_reset_amcl_poses", "_wait_for_robot_poses", "_require_sim_time", "_on_command", "reset_episode"}
        cls = adapter_class("episode_reset_manager.py", "EpisodeResetManager", names, {
            "time": SimpleNamespace(monotonic=lambda: self.wall),
            "math": math, "rclpy": SimpleNamespace(ok=lambda: True),
            "ROBOT_NAMES": ("robot1", "robot2"),
            "ContinuousStabilityWindow": ContinuousStabilityWindow,
            "planar_pose_error": planar_pose_error,
            "RobotPoseSettleTimeout": RuntimeError, "Twist": lambda: None,
            "ClearEntireCostmap": SimpleNamespace(Request=lambda: None),
            "EpisodeResetResult": lambda *args: args,
        })
        self.manager = cls()
        self.manager.latest_sim_time_s = 1.0
        self.manager.stable_stop_duration_s = 1.0
        self.manager.odometry_max_age_s = 0.25
        self.manager.settle_timeout_s = 3.0
        self.manager.gazebo_translation_tolerance_m = 0.05
        self.manager.gazebo_yaw_tolerance_rad = 0.1
        self.manager.amcl_translation_tolerance_m = 0.2
        self.manager.amcl_yaw_tolerance_rad = 0.35
        self.manager.amcl_reset_attempts = 1
        self.manager.amcl_stamp_slack_s = 0.05
        self.manager._motion_generation = 0
        self.manager._robot_motion_generations = {name: 0 for name in ("robot1", "robot2")}
        self.manager._pose_generation = 0
        self.manager.last_robot_stop_confirmations = {}
        self.manager.odom_samples = {}
        self.manager._odom_history = {name: deque(maxlen=32) for name in ("robot1", "robot2")}
        self.manager.command_samples = {name: None for name in ("robot1", "robot2")}
        self.manager._amcl_generations = {name: 0 for name in ("robot1", "robot2")}
        self.manager.robot_poses = {name: RobotResetPose(name, 0, 0, 0, 0) for name in ("robot1", "robot2")}
        self.manager.stop_request_publishers = {name: SimpleNamespace(publish=self.publish) for name in ("robot1", "robot2")}

    def publish(self, _message) -> None:
        self.published += 1

    def command(self, value: float) -> None:
        for name in self.manager.command_samples:
            self.manager._on_command(name, SimpleNamespace(linear=SimpleNamespace(x=0, y=0, z=0), angular=SimpleNamespace(x=0, y=0, z=value)))

    def tick(self, duration: float, *, speed: float = 0, x: float = 0, future: bool = False) -> None:
        self.wall += duration
        self.manager.latest_sim_time_s += duration
        for name in self.manager._odom_history:
            sample = SimpleNamespace(x=x, y=0, yaw=0, stamp_s=self.manager.latest_sim_time_s + (0.05 if future else 0), planar_linear_speed=speed, yaw_rate=0)
            self.manager.odom_samples[name] = sample
            self.manager._odom_history[name].append(sample)

    def test_nonzero_command_prevents_teleport_and_resets_window(self) -> None:
        def spin(dt):
            self.tick(dt)
            self.command(0.5 if self.wall < 10.6 else 0)
        self.manager.wait_for_stopped(spin_once=spin)
        self.assertGreaterEqual(self.wall, 11.6)
        self.assertGreater(self.published, 0)

    def test_missing_command_is_not_zero(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "gate timed out"):
            self.manager.wait_for_stopped(spin_once=self.tick)

    def test_old_zero_is_not_stop_acknowledgement(self) -> None:
        self.command(0)
        self.wall += 1
        with self.assertRaisesRegex(RuntimeError, "gate timed out"):
            self.manager.wait_for_stopped(spin_once=self.tick)

    def test_brief_zero_velocity_does_not_pass(self) -> None:
        def spin(dt):
            self.tick(dt, speed=0 if self.wall < 10.2 else 0.2)
            self.command(0)
        with self.assertRaisesRegex(RuntimeError, "gate timed out"):
            self.manager.wait_for_stopped(spin_once=spin)

    def test_paused_clock_does_not_pass_on_wall_time(self) -> None:
        self.tick(0.05)
        def spin(dt):
            self.wall += dt
            self.command(0)
        with self.assertRaisesRegex(RuntimeError, "gate timed out"):
            self.manager.wait_for_stopped(spin_once=spin)

    def test_future_odom_uses_coherent_history(self) -> None:
        def spin(dt):
            self.tick(dt, future=True)
            self.command(0)
        self.manager.wait_for_stopped(spin_once=spin)
        self.assertLessEqual(self.manager.last_stop_confirmation["evidence_end_s"], self.manager.latest_sim_time_s)

    def test_single_robot_stop_ignores_moving_peer(self) -> None:
        published = []
        self.manager.stop_request_publishers = {
            name: SimpleNamespace(
                publish=lambda _message, robot=name: published.append(robot)
            )
            for name in ("robot1", "robot2")
        }

        def spin(duration_s: float) -> None:
            self.wall += duration_s
            self.manager.latest_sim_time_s += duration_s
            for name, speed in (("robot1", 0.0), ("robot2", 0.3)):
                sample = SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    yaw=0.0,
                    stamp_s=self.manager.latest_sim_time_s,
                    planar_linear_speed=speed,
                    yaw_rate=0.0,
                )
                self.manager._odom_history[name].append(sample)
            self.manager._on_command(
                "robot1",
                SimpleNamespace(
                    linear=SimpleNamespace(x=0, y=0, z=0),
                    angular=SimpleNamespace(x=0, y=0, z=0),
                ),
            )
            self.manager._on_command(
                "robot2",
                SimpleNamespace(
                    linear=SimpleNamespace(x=0.3, y=0, z=0),
                    angular=SimpleNamespace(x=0, y=0, z=0),
                ),
            )

        self.manager.wait_for_robot_stopped("robot1", spin_once=spin)
        self.assertEqual(set(published), {"robot1"})
        self.assertIn("robot1", self.manager.last_robot_stop_confirmations)

    def test_single_robot_stop_rejects_unknown_robot(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown robot"):
            self.manager.wait_for_robot_stopped("robot3", spin_once=self.tick)

    def test_final_pose_recheck_rejects_drift_without_publishing(self) -> None:
        self.command(0)
        with self.assertRaisesRegex(RuntimeError, "require_pose=True"):
            self.manager.verify_start_ready(spin_once=lambda dt: self.tick(dt, x=0.1))
        self.assertEqual(self.published, 0)

    def test_reset_order_has_barrier_before_teleport_and_final_recheck(self) -> None:
        events = []
        manager = self.manager
        manager.wait_until_ready = lambda **kwargs: True
        manager.wait_for_stopped = lambda **kwargs: events.append("stop")
        manager.set_entity_pose = lambda *args, **kwargs: events.append("teleport")
        manager._wait_for_robot_poses = lambda *args, **kwargs: events.append("pose_hold") or {}
        manager._restore_targets = lambda spin: events.append("targets") or []
        manager._reset_amcl_poses = lambda spin: events.append("amcl") or {}
        manager.clear_costmap_clients = {("robot1", "local"): object()}
        manager._call_service = lambda *args: events.append("costmap")
        manager.verify_start_ready = lambda **kwargs: events.append("final_recheck") or {}
        manager.reset_episode(spin_once=lambda dt: None)
        self.assertEqual(events, ["stop", "teleport", "teleport", "pose_hold", "targets", "amcl", "costmap", "final_recheck"])

    def test_amcl_accepts_bounded_stamp_lag_from_new_callback(self) -> None:
        samples = {name: None for name in ("robot1", "robot2")}

        def spin(duration_s: float) -> None:
            self.wall += duration_s
            for name in samples:
                samples[name] = SimpleNamespace(
                    x=0.0,
                    y=0.0,
                    yaw=0.0,
                    stamp_s=4.99,
                    planar_linear_speed=0.0,
                    yaw_rate=0.0,
                )
                self.manager._amcl_generations[name] = 1

        errors = self.manager._wait_for_robot_poses(
            samples,
            translation_tolerance_m=0.2,
            yaw_tolerance_rad=0.35,
            require_stopped=False,
            minimum_stamp_s=5.0,
            timestamp_slack_s=0.05,
            sample_generations=self.manager._amcl_generations,
            minimum_generations={"robot1": 1, "robot2": 1},
            spin_once=spin,
            timeout_s=0.2,
            sample_label="AMCL",
        )
        self.assertEqual(set(errors), {"robot1", "robot2"})

    def test_amcl_reset_attempt_wires_callback_generation_gate(self) -> None:
        def set_initial_pose(pose, _spin_once) -> None:
            self.manager._amcl_generations[pose.name] += 1
            self.manager.amcl_samples[pose.name] = SimpleNamespace(
                x=0.0,
                y=0.0,
                yaw=0.0,
                stamp_s=0.99,
                planar_linear_speed=0.0,
                yaw_rate=0.0,
            )

        self.manager._set_initial_pose = set_initial_pose
        errors = self.manager._reset_amcl_poses(
            lambda duration_s: setattr(self, "wall", self.wall + duration_s)
        )
        self.assertEqual(set(errors), {"robot1", "robot2"})

    def test_amcl_rejects_old_generation_even_with_bounded_stamp_lag(self) -> None:
        samples = {
            name: SimpleNamespace(
                x=0.0,
                y=0.0,
                yaw=0.0,
                stamp_s=4.99,
                planar_linear_speed=0.0,
                yaw_rate=0.0,
            )
            for name in ("robot1", "robot2")
        }

        def spin(duration_s: float) -> None:
            self.wall += duration_s

        with self.assertRaisesRegex(RuntimeError, "pre_reset_generation"):
            self.manager._wait_for_robot_poses(
                samples,
                translation_tolerance_m=0.2,
                yaw_tolerance_rad=0.35,
                require_stopped=False,
                minimum_stamp_s=5.0,
                timestamp_slack_s=0.05,
                sample_generations=self.manager._amcl_generations,
                minimum_generations={"robot1": 1, "robot2": 1},
                spin_once=spin,
                timeout_s=0.2,
                sample_label="AMCL",
            )

    def test_amcl_rejects_stamp_older_than_slack(self) -> None:
        samples = {
            name: SimpleNamespace(
                x=0.0,
                y=0.0,
                yaw=0.0,
                stamp_s=4.90,
                planar_linear_speed=0.0,
                yaw_rate=0.0,
            )
            for name in ("robot1", "robot2")
        }
        self.manager._amcl_generations = {name: 1 for name in samples}

        def spin(duration_s: float) -> None:
            self.wall += duration_s

        with self.assertRaisesRegex(RuntimeError, "timestamp_slack_s"):
            self.manager._wait_for_robot_poses(
                samples,
                translation_tolerance_m=0.2,
                yaw_tolerance_rad=0.35,
                require_stopped=False,
                minimum_stamp_s=5.0,
                timestamp_slack_s=0.05,
                sample_generations=self.manager._amcl_generations,
                minimum_generations={"robot1": 1, "robot2": 1},
                spin_once=spin,
                timeout_s=0.2,
                sample_label="AMCL",
            )


class BackendStopBarrierTests(unittest.TestCase):
    def make_backend(self, *, cancel_complete=True, stop_error=False):
        events = []
        registry = SimpleNamespace(completed=True, deleted_count=7, deletions=[])
        target = SimpleNamespace(registry=registry, destroy_node=lambda: events.append("destroy"))
        cls = adapter_class("ros_episode_backend.py", "RosEpisodeBackend", {"execute", "reset"}, {
            "ROBOT_NAMES": ("robot1", "robot2"),
            "NavigationWaypoint": lambda *args: args,
            "TargetRegistryMonitor": lambda *args, **kwargs: target,
            "SimulationEpisodeTimer": SimulationEpisodeTimer,
            "EpisodeMetrics": EpisodeMetrics, "BackendEpisodeResult": BackendEpisodeResult,
        })
        backend = cls()
        backend._episode_ready = True
        backend._reset_allowed = True
        backend._require_open = lambda: None
        backend.targets = tuple(range(7))
        backend.episode_timeout_s = 420
        backend.detection_range_m = 0.5
        backend.yaw_tolerance_rad = 0.5
        backend.hold_s = 0.5
        backend.pose_max_age_s = 0.25
        backend._target_aware_skip_rules = {("robot2", 6): "T1"}
        backend._target_aware_active_service_rules = {("robot2", 5): "T1"}
        backend.executor = SimpleNamespace(add_node=lambda node: events.append("add"), remove_node=lambda node: events.append("remove"))
        backend._spin_once = lambda dt: None
        backend._wait_for_runtime_ready = lambda *args: True
        backend._diagnostic_mark = lambda name: events.append(name)
        backend._map_failure_reason = lambda reason: None
        summary = SimpleNamespace(
            elapsed_s=10.0, normalized_time=0.1, normalized_length=0.2,
            normalized_clearance_penalty=0.3, normalized_smoothness=0.4,
            total_length_m=1.0, minimum_edge_clearance_m=0.1,
            collision_reason=None, active_robot_time_s=10.0,
        )
        backend.trajectory_monitor = SimpleNamespace(
            wait_until_ready=lambda timeout, spin: events.append("trajectory_ready") or True,
            start_tracking=lambda now: events.append("tracking_start"),
            summary=lambda now: summary, stop_tracking=lambda: events.append("tracking_stop"),
        )
        result = SimpleNamespace(
            succeeded=True, failure_reason=None, early_success_reason="all_targets_deleted",
            truncation_reason=None, cancellation_complete=cancel_complete,
            completed_counts={}, cancel_terminal_statuses={}, dispatch_log=(), waypoint_completions=(),
            waypoint_skips=(),
            waypoint_short_circuits=(
                SimpleNamespace(
                    robot="robot2",
                    waypoint_index=5,
                    dispatched_at_s=12.0,
                    short_circuited_at_s=18.0,
                    navigation_duration_s=6.0,
                    reason="target_deleted:T1",
                    terminal_status="canceled",
                    physical_stop_confirmed=True,
                ),
            ),
        )
        def execute(routes, **callbacks):
            if callable(callbacks.get("active_completion_condition")):
                events.append("active_completion_wired")
            if callable(callbacks.get("confirm_robot_stopped")):
                events.append("single_robot_stop_wired")
            callbacks["before_start"]()
            callbacks["on_started"](10.0)
            callbacks["on_terminal_decided"]("success", "all_targets_deleted", 20.0)
            return result
        backend.waypoint_executor = SimpleNamespace(execute=execute)
        def stop(**kwargs):
            events.append("physical_stop")
            self.assertIn("remove", events)
            if stop_error:
                raise RuntimeError("stop timeout")
            # Extra spinning must not alter the already assembled score record.
            registry.deleted_count = 99
        backend.reset_manager = SimpleNamespace(
            verify_start_ready=lambda **kwargs: events.append("verify_start"),
            wait_for_stopped=stop,
        )
        return backend, events

    def routes(self):
        return {name: (SimpleNamespace(x=0, y=0, yaw=0),) for name in ("robot1", "robot2")}

    def test_stop_is_outside_scoring_and_required_before_reset(self) -> None:
        backend, events = self.make_backend()
        result = backend.execute(self.routes())
        self.assertEqual(result.metrics.target_count, 7)
        self.assertEqual(result.info["elapsed_sim_time_s"], 10.0)
        self.assertTrue(result.info["physical_stop_confirmed"])
        self.assertEqual(
            result.info["waypoint_short_circuits"][0]["target_id"],
            "T1",
        )
        self.assertTrue(
            result.info["waypoint_short_circuits"][0][
                "physical_stop_confirmed"
            ]
        )
        self.assertTrue(backend._reset_allowed)
        self.assertLess(events.index("verify_start"), events.index("tracking_start"))
        self.assertLess(events.index("verify_start"), events.index("trajectory_ready"))
        self.assertLess(events.index("trajectory_ready"), events.index("tracking_start"))
        self.assertLess(events.index("tracking_stop"), events.index("physical_stop"))
        self.assertIn("active_completion_wired", events)
        self.assertIn("single_robot_stop_wired", events)

    def test_stale_trajectory_snapshot_blocks_dispatch(self) -> None:
        backend, events = self.make_backend()
        backend.trajectory_monitor.wait_until_ready = (
            lambda timeout, spin: events.append("trajectory_not_ready") or False
        )
        with self.assertRaisesRegex(RuntimeError, "coherent fresh"):
            backend.execute(self.routes())
        self.assertIn("verify_start", events)
        self.assertIn("trajectory_not_ready", events)
        self.assertNotIn("tracking_start", events)

    def test_unresolved_action_blocks_stop_requests_and_next_reset(self) -> None:
        backend, events = self.make_backend(cancel_complete=False)
        with self.assertRaisesRegex(RuntimeError, "termination is unresolved"):
            backend.execute(self.routes())
        self.assertNotIn("physical_stop", events)
        with self.assertRaisesRegex(RuntimeError, "Previous execution"):
            backend.reset()

    def test_stop_timeout_blocks_next_reset(self) -> None:
        backend, _ = self.make_backend(stop_error=True)
        with self.assertRaisesRegex(RuntimeError, "stop timeout"):
            backend.execute(self.routes())
        with self.assertRaisesRegex(RuntimeError, "Previous execution"):
            backend.reset()


class BackendSkipConfigurationTests(unittest.TestCase):
    def make_backend(self):
        cls = adapter_class(
            "ros_episode_backend.py",
            "RosEpisodeBackend",
            {"configure_target_aware_support_skipping"},
            {"ROBOT_NAMES": ("robot1", "robot2")},
        )
        backend = cls()
        backend._closed = False
        backend._episode_ready = False
        backend._reset_allowed = True
        backend._require_open = lambda: None
        backend.targets = (SimpleNamespace(target_id="T1"),)
        backend.waypoint_executor = SimpleNamespace(waypoint_count=10)
        backend._target_aware_skip_rules = {}
        backend._target_aware_active_service_rules = {}
        return backend

    def test_rules_are_validated_and_replace_previous_mode(self) -> None:
        backend = self.make_backend()
        backend.configure_target_aware_support_skipping({("robot2", 6): "T1"})
        self.assertEqual(
            backend._target_aware_skip_rules,
            {("robot2", 6): "T1"},
        )
        self.assertEqual(
            backend._target_aware_active_service_rules,
            {("robot2", 5): "T1"},
        )
        backend.configure_target_aware_support_skipping({("robot1", 4): "T1"})
        self.assertEqual(backend._target_aware_skip_rules, {("robot1", 4): "T1"})
        self.assertEqual(backend._target_aware_active_service_rules, {("robot1", 3): "T1"})
        backend.configure_target_aware_support_skipping({})
        self.assertEqual(backend._target_aware_skip_rules, {})
        self.assertEqual(backend._target_aware_active_service_rules, {})

    def test_first_waypoint_cannot_be_declared_a_support_waypoint(self) -> None:
        backend = self.make_backend()
        with self.assertRaisesRegex(ValueError, "Invalid skip-rule waypoint index"):
            backend.configure_target_aware_support_skipping({("robot2", 0): "T1"})

    def test_configuration_is_rejected_during_a_prepared_episode(self) -> None:
        backend = self.make_backend()
        backend._episode_ready = True
        with self.assertRaisesRegex(RuntimeError, "between completed episodes"):
            backend.configure_target_aware_support_skipping({("robot2", 6): "T1"})


if __name__ == "__main__":
    unittest.main()
