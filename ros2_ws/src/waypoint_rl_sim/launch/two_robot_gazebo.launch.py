"""Start the fixed lab world and spawn two namespaced primitive robots."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


ROBOTS = (
    {"name": "robot1", "x": "0.045", "y": "0.038", "yaw": "-0.012"},
    {"name": "robot2", "x": "-0.062", "y": "-3.694", "yaw": "-0.066"},
)


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("waypoint_rl_sim"))
    world = share / "worlds" / "lab_map.world"
    robot_sdf = share / "models" / "primitive_waffle.sdf"
    robot_description = (share / "urdf" / "primitive_waffle.urdf").read_text(
        encoding="utf-8"
    )
    actions = [
        ExecuteProcess(
            cmd=[
                "gzserver",
                "--verbose",
                "-s",
                "libgazebo_ros_init.so",
                "-s",
                "libgazebo_ros_factory.so",
                str(world),
            ],
            output="screen",
        ),
    ]

    for robot in ROBOTS:
        namespace = robot["name"]
        actions.extend(
            [
                Node(
                    package="robot_state_publisher",
                    executable="robot_state_publisher",
                    namespace=namespace,
                    name="robot_state_publisher",
                    output="screen",
                    parameters=[
                        {"robot_description": robot_description, "use_sim_time": True}
                    ],
                    remappings=[("/tf", "tf"), ("/tf_static", "tf_static")],
                ),
                Node(
                    package="gazebo_ros",
                    executable="spawn_entity.py",
                    name=f"spawn_{namespace}",
                    output="screen",
                    arguments=[
                        "-entity",
                        namespace,
                        "-file",
                        str(robot_sdf),
                        "-robot_namespace",
                        namespace,
                        "-x",
                        robot["x"],
                        "-y",
                        robot["y"],
                        "-z",
                        "0.01",
                        "-Y",
                        robot["yaw"],
                    ],
                ),
            ]
        )

    return LaunchDescription(actions)
