"""Start the fixed two-robot Gazebo world and two namespaced Nav2 stacks."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from nav2_common.launch import ReplaceString


ROBOTS = (
    {
        "name": "robot1",
        "x": "0.045",
        "y": "0.038",
        "yaw": "-0.012",
        "nav2_start_delay_s": 3.0,
    },
    {
        "name": "robot2",
        "x": "-0.062",
        "y": "-3.694",
        "yaw": "-0.066",
        "nav2_start_delay_s": 8.0,
    },
)


def generate_launch_description() -> LaunchDescription:
    simulation_share = Path(get_package_share_directory("waypoint_rl_sim"))
    nav2_share = Path(get_package_share_directory("nav2_bringup"))
    base_params = simulation_share / "config" / "nav2_params.yaml"
    map_yaml = simulation_share / "maps" / "lab_map.yaml"

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(simulation_share / "launch" / "two_robot_gazebo.launch.py")
            )
        )
    ]

    for robot in ROBOTS:
        namespace = robot["name"]
        configured_params = ReplaceString(
            source_file=str(base_params),
            replacements={
                "<robot_namespace>": f"/{namespace}",
                "<initial_pose_x>": robot["x"],
                "<initial_pose_y>": robot["y"],
                "<initial_pose_yaw>": robot["yaw"],
            },
        )
        nav2_bringup = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(nav2_share / "launch" / "bringup_launch.py")
            ),
            launch_arguments={
                "namespace": namespace,
                "use_namespace": "True",
                "slam": "False",
                "map": str(map_yaml),
                "use_sim_time": "True",
                "params_file": configured_params,
                "autostart": "True",
                "use_composition": "False",
                "use_respawn": "False",
                "log_level": "info",
            }.items(),
        )
        actions.append(
            TimerAction(
                period=robot["nav2_start_delay_s"],
                actions=[nav2_bringup],
            )
        )

    return LaunchDescription(actions)
