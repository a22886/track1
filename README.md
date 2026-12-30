# SO-101 · Lift、Stack、Sort 与照片复原

**[自定义任务 · 看照片复原 3～6 块积木](src/custom/README.md)**　给出目标照片，打乱积木，再由上层 PPO 和下层 Q 网络协作复原。[10 个 SAPIEN 仿真用例](src/custom/Lower/joint_tests.json)完成 **8 个**，含拆塔换位和印字方向复原。附源码、权重、训练记录与复现实验方法。自定义任务尚未通过实机验证。

[下载六块复原演示 · 75 秒 · 1080p](https://github.com/a22886/track1/releases/download/photo-restore-v1/SO101-Photo-Restoration-v2.mp4) · [GitHub 发布页](https://github.com/a22886/track1/releases/tag/photo-restore-v1)

## 三个基础任务

[演示视频 · 40 秒](https://github.com/a22886/track1/releases/download/track1-basic-20261229/SO101-Basics.mp4) · [实验报告 PDF](https://github.com/a22886/track1/releases/download/track1-basic-20261229/SO101-experiments.pdf) · [完整复现包](https://github.com/a22886/track1/releases/download/track1-basic-20261229/Track1-Basic.zip) · [发布页](https://github.com/a22886/track1/releases/tag/track1-basic-20261229)

这个仓库包含三个 Gymnasium 环境、仿真策略及其权重、60 局采集轨迹和 150 局独立评测轨迹。基础策略源码位于 [src](src)，四个基线入口位于 [src/Tasks](src/Tasks)。运行三个任务无需真机或现场摄像头。

| 任务 | 环境 ID | 采集成功 | 独立评测成功 | 成功局时间中位数 |
|---|---|---:|---:|---:|
| [Lift](simulation/track1_gym/goals.py#L70-L71) · 右臂抬起红块 | `Track1-Lift-v0` | [19/20](simulation/evaluation/lift.json) | **50/50 · 100%** | 3.82 秒 |
| [Stack](simulation/track1_gym/goals.py#L72-L88) · 红块叠在绿块上 | `Track1-Stack-v0` | [14/20](simulation/evaluation/stack.json) | **47/50 · 94%** | 8.93 秒 |
| [Sort](simulation/track1_gym/goals.py#L89-L98) · 双臂分拣红绿块 | `Track1-Sort-v0` | [20/20](simulation/evaluation/sort.json) | **49/50 · 98%** | 20.47 秒 |

以上均为 SAPIEN 物理仿真结果。每局最多 1,350 个控制步，合计 45 秒仿真时间。采集种子为 100–119，独立评测种子为 7000–7049。独立评测成功 146 局，4 局超时，全部计入分母。未据此推算真机成功率。

![每项 50 局的仿真结果，绿色为成功，橙色为超时](demo/scores.png)

## 从这里运行

建议在独立 Python 环境中从仓库根目录执行。测试平台为 Windows x64、Python 3.13、SAPIEN 3.0.3 和 Gymnasium 1.2.3。

```bash
python -m pip install ./simulation
python experiments/rollout.py --seed 7000 --episodes 1 --out scratch/quick
```

第二条命令用当前策略完整运行三个任务。只运行一项可加 `--task lift`、`--task stack` 或 `--task sort`。策略评测与完整单元测试需要可用的 Vulkan 渲染设备。没有图形设备时仍可重放已保存的轨迹。

```bash
# 纯 CPU 重放 60 局采集轨迹和 150 局独立评测轨迹
python simulation/replay.py simulation/evaluation
python experiments/verify.py

# 环境测试和重新评测
python -m unittest discover -s simulation/tests -v
python experiments/rollout.py --seed 7000 --episodes 50 --out scratch/eval
```

原始评测通过助教 v2 的 PolicyFileAdapter 展开动作段，开启 Normalized。若有助教工程，可向 `rollout.py` 增加 `--scripts /path/to/robot_console/scripts`。默认直接调用同一策略。种子 7000 的三局共 1,000 个控制步，两条路径逐步输出一致。

## 实现与实验数据

| 内容 | 文件 |
|---|---|
| 环境定义与场景 | [环境注册](simulation/track1_gym/__init__.py) · [reset 和 step](simulation/track1_gym/env.py) · [物理场景](simulation/track1_gym/world.py) · [成功条件](simulation/track1_gym/goals.py) |
| 轨迹采集 | [02 采集基线](src/Tasks/02_RL_All_Tasks.py) · [任务索引](baseline-index.md) · [场景参数和复现说明](simulation/README.md) · [采集轨迹](simulation/evaluation/trajectories) |
| 仿真策略 | [06 入口](sim_policy/06_Gym_RGB_Q.py) · [颜色矩](sim_policy/measure.py) · [姿态回归和融合](sim_policy/vision.py) · [Q 网络](src/RestoreKit/skill_q.py) |
| 评测和回放 | [按段读取前视图](experiments/rollout.py) · [每步渲染全部相机](experiments/physics_eval.py) · [逐步回放核验](experiments/verify.py) |
| 实验记录 | [逐局 JSON 和 NPZ](results/policy) · [汇总 JSON](results/summary.json) · [全部对照 CSV](results/episodes.csv) · [回放核验结果](results/verified.json) |

02 采集基线根据起始图像规划。06 复用分段 Q 网络，在每次决策时获取当前前视 RGB，更新还在桌面上的目标。输入还包括任务文字与初始关节读数。仿真对象坐标、奖励和成功状态仅用于评测。仿真中的双臂几何换算只适用于这套虚拟桌面。

Stack 的失败种子为 [7029](results/policy/stack-7029.json)、[7036](results/policy/stack-7036.json)、[7046](results/policy/stack-7046.json)。红块落在绿块上，中心偏差为 8.1–10.1 mm，超过本实验设定的 5 mm 容差。Sort 的 [7006](results/policy/sort-7006.json) 只完成了红块搬运。

CSV 中按 `source` 区分实验。正式评测取 `policy`，采集取 `collector`。其余分组是对照，使用了重复种子。实时前视 `same` 与冻结首帧 `still` 在相同的 60 局中均成功，全部 60 对动作序列存在差异。此对照说明图像更新影响了动作，尚不能证明它能提高这批场景的成功率。

## 复现训练和演示

仓库已含训练好的单臂和双臂视觉权重。重新训练时使用 2000–2023 号采集轨迹抽取遮挡姿态。单臂与双臂各生成 3,000 个布局，每个布局两张图像。各取 2,400 个布局训练、600 个验证。Lift 和 Stack 共用单臂权重。拟合阶段需另装 PyTorch。

```bash
python simulation/evaluate.py --seed 2000 --episodes 24 --traces --out scratch/teacher
python experiments/collect_vision.py --teacher scratch/teacher/trajectories --out scratch/features --n 3000 --seed 49831
python experiments/fit_vision.py --samples scratch/features --task both --out scratch/heads
```

[完整复现包](https://github.com/a22886/track1/releases/download/track1-basic-20261229/Track1-Basic.zip) 包含训练特征、对照实验轨迹、真实示范学习的独立检查点及其离线接口记录。已发布的压缩包保留发布时的目录名 `Track1`，当前分支使用 `src`。压缩包与仓库的 `physics_eval.py` 默认入口不同，明确指定 `--policy sim_policy/06_Gym_RGB_Q.py` 即可测试仿真策略。完整包内有独立的 README 和 [SHA-256 校验文件](https://github.com/a22886/track1/releases/download/track1-basic-20261229/Track1-Basic.sha256)。

[演示生成脚本](experiments/demo.py) 会重放三条 7000 号轨迹，核验取图摘要和积木位置。需要 Pillow、FFmpeg 和中文字体。Windows 默认使用微软雅黑，其他平台可通过环境变量 `BASIC_FONT` 与 `BASIC_FONT_BOLD` 指定字体路径。

```bash
python experiments/demo.py --ffmpeg ffmpeg --out scratch/video
```
