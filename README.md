# 双机器人多目标服务的路点规划与事件触发执行

本包包含论文返修阶段的算法、评测和双车仿真实现。场景为一张固定地图、两台移动机器人和七个服务目标。地图、初始位姿与目标坐标随包提供。运行产生的回合记录、统计结果、冻结动作及训练权重由使用者在本地生成。

## 环境与场景

仿真环境使用 Ubuntu 22.04、ROS 2 Humble、Nav2 和 Gazebo Classic 11。在已安装这些组件及 colcon 的机器上，于项目根目录依次执行：

```bash
bash scripts/bootstrap_ubuntu.sh
source /opt/ros/humble/setup.bash
source .venv/bin/activate
colcon build --base-paths ros2_ws/src --packages-select waypoint_rl_sim --symlink-install
source install/setup.bash
ros2 launch waypoint_rl_sim two_robot_nav2.launch.py
```

保持仿真运行，在另一个终端进入同一目录并加载相同 ROS、虚拟环境和工作区。地图原件在 `assets/maps/`，场景参数在 `configs/scenario.yaml`。包内还包含与固定场景对应的 Gazebo world、机器人几何模型及 Nav2 参数。

## 方法入口

脚本位于 `scripts/`。建议从项目根目录运行。

| 任务 | 入口 |
|---|---|
| 生成候选图 VI 专家和传统 Distance+TSP 路线 | `generate_vi_expert.py`、`generate_traditional_baseline.py` |
| 选择改进的 VI 专家，生成路段诊断 | `generate_refined_vi_candidates.py`、`run_refined_vi_pilot.py`、`summarize_execution_audit.py` |
| 行为克隆与残差 PPO | `train_bc_initialization.py`、`train_block_residual_ppo.py` |
| 冻结策略评测、消融和决策耗时 | `run_final_policy_benchmark.py`、`run_bc_ppo_t1_skip_factorial.py`、`benchmark_decision_latency.py` |
| 同初值、同预算的逐块随机搜索 | `run_block_random_search.py` |

训练 BC 时用 `--expert` 指定自己选择的 VI 专家。训练残差 PPO 时，用 `--bc-checkpoint` 指向所得 BC 权重，并提供相应先导评测摘要和诊断。56 回合设置采用 `--cycles 1 --episodes-per-block 8 --skip-aware-target T1`。使用 `--summary`、`--output-checkpoint` 指定训练摘要与权重的输出位置。当前代码包含返修时的执行器；历史训练与部署阶段所用的执行规则见论文第 3.7 节。

## 补充对照的输入

先用 `run_final_policy_benchmark.py --mode original` 指定本地生成的专家、传统基线和 BC/PPO 权重，保存该组冻结动作的 `manifest.json`。下面的命令假定文件已生成在示例路径；可按实际位置调整。`--offline-only` 只检查输入和调度。离线检查之后，正式评测使用新的输出目录。

```bash
python scripts/run_final_policy_benchmark.py --mode review-3-1 \
  --frozen-manifest results/my_main/manifest.json \
  --expert results/refined_vi_expert_selected.json \
  --traditional results/traditional_distance_tsp_baseline.json \
  --ppo-checkpoint models/my_ppo.pt --offline-only --output-dir results/check31

python scripts/run_block_random_search.py \
  --training-summary results/my_ppo_training.json --offline-only
```

随机搜索使用同一 BC 初值及 7 个路段各 8 回合的 PPO 训练摘要，读取其中的专家文件路径、分块顺序和扰动尺度。去掉随机搜索的 `--offline-only` 并指定新的 `--output-dir`，会生成 `search_result.json`。将该文件通过 `--search-result` 传给 `run_final_policy_benchmark.py --mode review-3-3`，同时指定同一组 `--frozen-manifest`、`--expert` 和 `--ppo-checkpoint`，即可比较两组冻结路点。评测会检查输入文件与 manifest 的摘要值是否一致。

## 本地测试

安装依赖后，在项目根目录运行 `python -m unittest discover -s tests`。随包测试覆盖几何、奖励、双车执行与复位等逻辑，可以独立于历史实验记录运行。

## 许可证

团队自有源码采用 Apache License 2.0，见 [LICENSE](LICENSE)。第三方组件遵循各自的许可证。
