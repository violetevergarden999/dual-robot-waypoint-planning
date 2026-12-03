from pathlib import Path
import json
import math
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROS_PACKAGE_ROOT = PROJECT_ROOT / "ros2_ws" / "src" / "waypoint_rl_sim"
sys.path.insert(0, str(ROS_PACKAGE_ROOT))

from waypoint_rl_sim.execution_state import (  # noqa: E402
    execution_loop_should_continue,
    JointRouteScheduler,
    NavigationWaypoint,
    RoutePhase,
)
from waypoint_rl_sim.episode_timer import SimulationEpisodeTimer  # noqa: E402
from waypoint_rl.occupancy import MapMetadata, load_pgm  # noqa: E402


def make_route(offset_y: float, count: int = 3) -> tuple[NavigationWaypoint, ...]:
    return tuple(
        NavigationWaypoint(0.25 + 0.25 * index, offset_y, 0.0)
        for index in range(count)
    )


class JointRouteSchedulerTests(unittest.TestCase):
    def make_scheduler(self, *, count: int = 3) -> JointRouteScheduler:
        return JointRouteScheduler(
            {
                "robot1": make_route(-0.25, count),
                "robot2": make_route(-3.25, count),
            },
            waypoint_count=count,
            dwell_s=0.5,
        )

    def test_routes_start_together_but_advance_without_barrier(self) -> None:
        scheduler = self.make_scheduler()
        initial = scheduler.start(1.0)
        self.assertEqual(
            [(item.robot, item.waypoint_index, item.issued_at_s) for item in initial],
            [("robot1", 0, 1.0), ("robot2", 0, 1.0)],
        )

        scheduler.goal_succeeded("robot1", 2.0)
        self.assertEqual(scheduler.poll(2.49), ())
        next_dispatch = scheduler.poll(2.5)
        self.assertEqual(
            [(item.robot, item.waypoint_index) for item in next_dispatch],
            [("robot1", 1)],
        )
        self.assertEqual(scheduler.states["robot2"].phase, RoutePhase.ACTIVE)

    def test_deleted_target_support_is_skipped_before_dispatch(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(1.0)
        scheduler.goal_succeeded("robot1", 2.0)

        dispatches = scheduler.poll(
            2.5,
            skip_condition=lambda robot, index: (
                "target_deleted:T1"
                if (robot, index) == ("robot1", 1)
                else None
            ),
        )

        self.assertEqual(
            [(item.robot, item.waypoint_index) for item in dispatches],
            [("robot1", 2)],
        )
        self.assertEqual(scheduler.completed_counts()["robot1"], 1)
        self.assertEqual(
            [
                (item.robot, item.waypoint_index, item.reason)
                for item in scheduler.skip_log
            ],
            [("robot1", 1, "target_deleted:T1")],
        )

    def test_support_is_not_skipped_before_target_delete_commit(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(1.0)
        scheduler.goal_succeeded("robot1", 2.0)

        dispatches = scheduler.poll(
            2.5,
            skip_condition=lambda _robot, _index: None,
        )

        self.assertEqual(
            [(item.robot, item.waypoint_index) for item in dispatches],
            [("robot1", 1)],
        )
        self.assertEqual(scheduler.skip_log, [])

    def test_target_satisfied_active_service_is_canceled_then_support_skips(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(1.0)

        scheduler.short_circuit_active_waypoint(
            "robot1",
            2.2,
            dispatched_at_s=1.0,
            reason="target_deleted:T1",
            terminal_status="canceled",
            physical_stop_confirmed=True,
        )
        dispatches = scheduler.poll(
            2.2,
            skip_condition=lambda robot, index: (
                "target_deleted:T1"
                if (robot, index) == ("robot1", 1)
                else None
            ),
        )

        self.assertEqual(
            [(item.robot, item.waypoint_index) for item in dispatches],
            [("robot1", 2)],
        )
        self.assertEqual(scheduler.completed_counts()["robot1"], 0)
        self.assertEqual(len(scheduler.short_circuit_log), 1)
        event = scheduler.short_circuit_log[0]
        self.assertEqual(event.waypoint_index, 0)
        self.assertEqual(event.terminal_status, "canceled")
        self.assertAlmostEqual(event.navigation_duration_s, 1.2)
        self.assertEqual(scheduler.skip_log[0].waypoint_index, 1)

    def test_active_service_short_circuit_requires_cancel_and_stop_proof(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(1.0)
        with self.assertRaisesRegex(ValueError, "canceled Nav2 terminal"):
            scheduler.short_circuit_active_waypoint(
                "robot1",
                2.0,
                dispatched_at_s=1.0,
                reason="target_deleted:T1",
                terminal_status="aborted",
                physical_stop_confirmed=True,
            )
        with self.assertRaisesRegex(ValueError, "physical stop confirmation"):
            scheduler.short_circuit_active_waypoint(
                "robot1",
                2.0,
                dispatched_at_s=1.0,
                reason="target_deleted:T1",
                terminal_status="canceled",
                physical_stop_confirmed=False,
            )

    def test_skipping_a_trailing_support_completes_after_viewpoint_dwell(self) -> None:
        scheduler = self.make_scheduler(count=2)
        scheduler.start(0.0)
        scheduler.goal_succeeded("robot1", 1.0)

        self.assertEqual(scheduler.poll(1.49), ())
        self.assertEqual(
            scheduler.poll(
                1.5,
                skip_condition=lambda robot, index: (
                    "target_deleted:T1"
                    if (robot, index) == ("robot1", 1)
                    else None
                ),
            ),
            (),
        )
        self.assertEqual(scheduler.states["robot1"].phase, RoutePhase.COMPLETED)
        self.assertEqual(scheduler.completed_counts()["robot1"], 1)
        self.assertEqual(scheduler.states["robot1"].completion_time_s, 1.5)

    def test_both_routes_complete_only_after_final_dwell(self) -> None:
        scheduler = self.make_scheduler(count=2)
        scheduler.start(0.0)
        scheduler.goal_succeeded("robot1", 1.0)
        scheduler.goal_succeeded("robot2", 1.2)
        self.assertEqual(len(scheduler.poll(1.5)), 1)
        self.assertEqual(len(scheduler.poll(1.7)), 1)
        scheduler.goal_succeeded("robot1", 2.0)
        scheduler.goal_succeeded("robot2", 2.1)
        scheduler.poll(2.5)
        self.assertFalse(scheduler.finished)
        scheduler.poll(2.6)
        self.assertTrue(scheduler.succeeded)
        self.assertEqual(scheduler.completed_counts(), {"robot1": 2, "robot2": 2})

    def test_any_robot_failure_cancels_the_joint_execution(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(0.0)
        active = scheduler.fail("robot1", "nav2_aborted")
        self.assertEqual(active, ("robot1", "robot2"))
        self.assertEqual(scheduler.states["robot1"].phase, RoutePhase.FAILED)
        self.assertEqual(scheduler.states["robot2"].phase, RoutePhase.CANCELED)
        self.assertTrue(scheduler.finished)
        self.assertFalse(scheduler.succeeded)

    def test_fixed_waypoint_count_is_enforced(self) -> None:
        with self.assertRaises(ValueError):
            JointRouteScheduler(
                {"robot1": make_route(-0.25), "robot2": make_route(-3.25, 2)},
                waypoint_count=3,
                dwell_s=0.5,
            )

    def test_variable_route_lengths_can_be_explicitly_enabled(self) -> None:
        scheduler = JointRouteScheduler(
            {"robot1": make_route(-0.25, 2), "robot2": make_route(-3.25, 4)},
            waypoint_count=None,
            dwell_s=0.5,
        )
        self.assertEqual(scheduler.route_lengths(), {"robot1": 2, "robot2": 4})
        self.assertEqual(
            [dispatch.robot for dispatch in scheduler.start(0.0)],
            ["robot1", "robot2"],
        )

    def test_mapping_insertion_order_does_not_change_robot_identity(self) -> None:
        scheduler = JointRouteScheduler(
            {
                "robot2": make_route(-3.25),
                "robot1": make_route(-0.25),
            },
            waypoint_count=3,
            dwell_s=0.5,
        )
        self.assertEqual(
            [dispatch.robot for dispatch in scheduler.start(0.0)],
            ["robot1", "robot2"],
        )

    def test_external_success_cancels_remaining_routes_without_failure(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(0.0)
        active = scheduler.succeed_early("all_targets_deleted", 1.0)
        self.assertEqual(active, ("robot1", "robot2"))
        self.assertTrue(scheduler.finished)
        self.assertTrue(scheduler.succeeded)
        self.assertEqual(scheduler.success_reason, "all_targets_deleted")
        self.assertEqual(
            scheduler.phases(),
            {"robot1": RoutePhase.CANCELED, "robot2": RoutePhase.CANCELED},
        )

    def test_timeout_truncation_is_not_success_or_failure(self) -> None:
        scheduler = self.make_scheduler()
        scheduler.start(0.0)
        active = scheduler.truncate_early("episode_timeout", 5.0)
        self.assertEqual(active, ("robot1", "robot2"))
        self.assertTrue(scheduler.finished)
        self.assertFalse(scheduler.succeeded)
        self.assertIsNone(scheduler.failure_reason)
        self.assertEqual(scheduler.truncation_reason, "episode_timeout")

    def test_completed_routes_can_wait_for_a_global_terminal_condition(self) -> None:
        scheduler = self.make_scheduler(count=2)
        scheduler.start(0.0)
        scheduler.goal_succeeded("robot1", 1.0)
        scheduler.goal_succeeded("robot2", 1.0)
        scheduler.poll(1.5)
        scheduler.goal_succeeded("robot1", 2.0)
        scheduler.goal_succeeded("robot2", 2.0)
        scheduler.poll(2.5)
        self.assertTrue(scheduler.finished)
        self.assertFalse(
            execution_loop_should_continue(
                scheduler,
                wait_for_external_terminal=False,
            )
        )
        self.assertTrue(
            execution_loop_should_continue(
                scheduler,
                wait_for_external_terminal=True,
            )
        )
        scheduler.truncate_early("episode_timeout", 3.0)
        self.assertFalse(
            execution_loop_should_continue(
                scheduler,
                wait_for_external_terminal=True,
            )
        )


class SimulationEpisodeTimerTests(unittest.TestCase):
    def test_timeout_uses_elapsed_simulation_time(self) -> None:
        timer = SimulationEpisodeTimer(420.0)
        timer.start(10.0)
        self.assertFalse(timer.timed_out(429.999))
        self.assertTrue(timer.timed_out(430.0))
        self.assertEqual(timer.remaining_s(430.0), 0.0)

    def test_timer_rejects_restart_and_backward_time(self) -> None:
        timer = SimulationEpisodeTimer(5.0)
        timer.start(2.0)
        with self.assertRaises(RuntimeError):
            timer.start(3.0)
        timer.elapsed_s(4.0)
        with self.assertRaises(ValueError):
            timer.elapsed_s(3.0)


class JointWaypointProbeRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (
            ROS_PACKAGE_ROOT / "config" / "joint_waypoint_probe.json"
        ).open(encoding="utf-8") as stream:
            cls.config = json.load(stream)["joint_waypoint_probe"]
        cls.grid = load_pgm(
            PROJECT_ROOT / "assets" / "maps" / "lab_map.pgm",
            MapMetadata(0.05, -10.0, -10.0),
        )

    def test_probe_routes_are_fixed_length_unique_and_statically_legal(self) -> None:
        starts = {"robot1": (0.045, 0.038), "robot2": (-0.062, -3.694)}
        expected_count = int(self.config["waypoint_count"])
        for robot, raw_route in self.config["routes"].items():
            route = [tuple(float(value) for value in point) for point in raw_route]
            with self.subTest(robot=robot):
                self.assertEqual(len(route), expected_count)
                self.assertEqual(len(set(route)), expected_count)
                self.assertTrue(
                    all(self.grid.is_legal(*point, 0.20) for point in route)
                )
                segments = zip([starts[robot]] + route[:-1], route)
                self.assertTrue(
                    all(
                        self.grid.line_is_clear(start, end, clearance_m=0.12)
                        for start, end in segments
                    )
                )


class JointTargetEarlyStopProbeRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (
            ROS_PACKAGE_ROOT / "config" / "joint_target_early_stop_probe.json"
        ).open(encoding="utf-8") as stream:
            cls.config = json.load(stream)["joint_target_early_stop_probe"]
        cls.grid = load_pgm(
            PROJECT_ROOT / "assets" / "maps" / "lab_map.pgm",
            MapMetadata(0.05, -10.0, -10.0),
        )

    def test_routes_are_fixed_length_legal_and_first_t7_view_has_correct_yaw(self) -> None:
        from waypoint_rl.candidates import visible_targets_at_pose
        from waypoint_rl.domain import Target
        from waypoint_rl_sim.execution_state import route_with_derived_yaws

        starts = {"robot1": (0.045, 0.038), "robot2": (-0.062, -3.694)}
        expected_count = int(self.config["waypoint_count"])
        for robot, raw_route in self.config["routes"].items():
            points = [tuple(float(value) for value in point) for point in raw_route]
            with self.subTest(robot=robot):
                self.assertEqual(len(points), expected_count)
                self.assertEqual(len(set(points)), expected_count)
                self.assertTrue(all(self.grid.is_legal(*point, 0.20) for point in points))
                self.assertTrue(
                    all(
                        self.grid.line_is_clear(first, second, clearance_m=0.12)
                        for first, second in zip(
                            [starts[robot]] + points[:-1], points
                        )
                    )
                )

        robot2_route = route_with_derived_yaws(
            [tuple(point) for point in self.config["routes"]["robot2"]]
        )
        first = robot2_route[0]
        visible = visible_targets_at_pose(
            self.grid,
            (first.x, first.y),
            first.yaw,
            [Target("T7", 2.0, -3.1)],
            detection_range_m=0.5,
            yaw_tolerance_rad=math.radians(30.0),
        )
        self.assertEqual(visible, frozenset({"T7"}))


if __name__ == "__main__":
    unittest.main()
