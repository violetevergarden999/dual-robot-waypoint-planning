from glob import glob
from setuptools import find_packages, setup


package_name = "waypoint_rl_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*")),
        (f"share/{package_name}/models", glob("models/*")),
        (f"share/{package_name}/maps", glob("maps/*")),
        (f"share/{package_name}/urdf", glob("urdf/*")),
        (f"share/{package_name}/worlds", glob("worlds/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="EulerCar Research",
    maintainer_email="research@example.com",
    description="Two-robot Gazebo Classic simulation assets.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "dual_nav_probe = waypoint_rl_sim.dual_nav_probe:main",
            "episode_reset_probe = waypoint_rl_sim.episode_reset_probe:main",
            "joint_waypoint_probe = waypoint_rl_sim.joint_waypoint_probe:main",
            "joint_target_early_stop_probe = waypoint_rl_sim.joint_target_early_stop_probe:main",
            "joint_timeout_probe = waypoint_rl_sim.joint_timeout_probe:main",
            "stability_probe = waypoint_rl_sim.stability_probe:main",
            "target_registry_probe = waypoint_rl_sim.target_registry_probe:main",
        ],
    },
)
