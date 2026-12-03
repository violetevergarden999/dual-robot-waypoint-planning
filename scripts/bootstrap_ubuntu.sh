#!/usr/bin/env bash
set -eo pipefail

project_dir="${1:-$PWD}"
cd "$project_dir"

# ROS 2 Humble setup scripts are not guaranteed to be compatible with
# Bash nounset, so this bootstrap intentionally does not enable `set -u`.
source /opt/ros/humble/setup.bash

# Keep ROS's apt-installed rclpy visible while isolating pip dependencies.
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
# colcon-core 0.20.x requires setuptools < 80.
python -m pip install --upgrade pip "setuptools>=68,<80" wheel
python -m pip install -r requirements/rl-cpu.txt
python -m pip install --editable .

python - <<'PY'
import gymnasium
import rclpy
import setuptools
import stable_baselines3
import torch

print("rclpy OK")
print("setuptools", setuptools.__version__)
print("torch", torch.__version__)
print("gymnasium", gymnasium.__version__)
print("stable_baselines3", stable_baselines3.__version__)
PY
