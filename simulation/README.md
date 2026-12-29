# Track 1 · SO-101 Gymnasium 仿真

[安装与测试](#安装与测试) · [任务定义](#场景与成功条件) · [轨迹和评测](#固定种子评测) · [成功和失败示例](#成功和失败示例)

按课程 Project Announcement §4.2 和 Track 1 Real-World Details 图 2、4–6 实现。三个环境使用 SAPIEN 3 的 PhysX 刚体仿真。策略只能下发关节位置目标，抓取、滑落、碰撞和堆叠由物理引擎计算。只在 reset 时设置积木初始位姿。这里不需要连接机械臂、打开摄像头或启动 Robot Console。

| 环境 ID | 任务 | 动作 | 基准成功率（种子 100–119） |
|---|---|---|---|
| `Track1-Lift-v0` | 右臂夹起红块 | 6 维 | [19/20 · 95%](evaluation/lift.json) |
| `Track1-Stack-v0` | 右臂把红块叠在绿块上 | 6 维 | [14/20 · 70%](evaluation/stack.json) |
| `Track1-Sort-v0` | 双臂将红绿块分到两侧 | 12 维 | [20/20 · 100%](evaluation/sort.json) |

以上为仿真评测，Sort 使用与仿真桌面匹配的左臂坐标换算。原真机入口、参数和权重均未修改。详见下方对照实验。

## 安装与测试

在独立 Python 虚拟环境中，从仓库根目录执行。安装包已含 URDF 和网格。测试和策略评测请保留相邻的 [Track1 目录](../Track1)，单独使用环境或回放无需真机策略。

```bash
cd simulation
python -m pip install .
python -m unittest discover -s tests -v
python replay.py evaluation
```

RGB、`render_mode="rgb_array"`、完整测试和策略评测需要 SAPIEN 能使用 Vulkan。无图形设备时可用 `obs_mode="proprio"` 和默认的 `render_mode=None` 运行物理仿真，或直接运行上面的回放命令。实测平台为 Windows x64、Python 3.13.12、SAPIEN 3.0.3、Gymnasium 1.2.3、NumPy 2.5.5、OpenCV 4.14.0.94、RTX 4060 Laptop。不同 PhysX 版本或硬件可能影响边缘接触，回放会报告差异。

```python
import gymnasium as gym
import track1_gym  # 注册三个 ID

with gym.make("Track1-Stack-v0", render_mode="rgb_array") as env:
    obs, info = env.reset(seed=100)
    frame = env.render()
    action = obs["state"]["right_arm"].copy()  # 保持初始姿势一帧
    obs, reward, terminated, truncated, info = env.step(action)
    print(frame.shape, info["elapsed_steps"], info["is_success"])
```

[测试](tests/test_gym.py)覆盖三个任务的 RGB 与本体观测 `check_env()`、3,000 组初始布局、相同种子和动作的可重复性、非法动作、超时和重置、渲染与关闭、旋转积木边界，以及完整成功轨迹。每个任务也会原地保持 1,350 步，验证不会误判成功。

## 接口

- `reset(seed=...)` 返回 `(obs, info)`。重建物理场景，清空接触、速度和成功计数，稳定 0.25 秒后开始计时。随机策略如需复现动作，另调 `env.action_space.seed(seed)`。
- `obs["prompt"]` 是任务文字。`obs["state"]` 每臂返回 6 个 float32 关节读数，单臂键为 `right_arm`，双臂为 `left_arm`、`right_arm`。默认 `obs_mode="rgb"` 另返回 `obs["images"]`，单臂含 `front`、`wrist`，双臂含 `front`、`left_wrist`、`right_wrist`。每帧为 480×640×3 的 uint8 RGB。启用 `rgb_array` 后可用 `render()` 取前视图。
- `action_space` 为 float32 Box。单臂发右臂，双臂先左后右。每臂顺序为 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper。前五项为 [−100, 100]、夹爪为 [0, 100] 的归一化绝对目标。Gymnasium 会建议对称单位区间，此处保留课程动作约定。仿真按 [world.py](track1_gym/world.py) 的 RANGES 换算到弧度，并约束在 URDF 关节极限内，触及限位用 `info["joint_limited"]` 记录。实际反馈来自关节读数。
- `step(action)` 返回 `(obs, reward, terminated, truncated, info)`。控制频率 30 Hz，每步 16 个 480 Hz 物理子步。三项均为成功奖励 1 并终止，其他步奖励 0。默认 `horizon=1350`，即 45 秒仿真时间，最后一步仍未成功则截断。结束后需再次 reset。
- `info` 用于评测，含 `is_success`、`elapsed_steps`、`positions_m`、`bottom_m`、接触和稳定帧数。重置时另有 `initial_xy_yaw`（米、米、弧度）。策略不会接收 info、物体真值或评测种子。

## 场景与成功条件

单位为米，右臂底座在桌面的投影中心为原点，X 轴从操作者指向桌内，Y 轴指向操作者左方，Z 轴向上。桌面 z=0，x ∈ [−0.050, 0.550]，y ∈ [−0.701, 0.481]。按图纸宽度和两侧安装尺寸推算双臂中心距为 0.600 − 2 × (0.064 + 0.055) = 0.362，Sort 左臂底座在 (0, 0.362, 0)。黑胶带宽 0.018，以下均为胶带内的净区域。前视相机从桌面上方观察，图像左右可能与操作者左右相反。

| 区域 | X 范围 | Y 范围 | 用途 |
|---|---|---|---|
| 右格 | 0.118 至 0.282 | −0.081 至 0.085 | Lift、Stack 起点，Sort 红块终点 |
| 中格 | 0.118 至 0.282 | 0.103 至 0.259 | Sort 两块起点 |
| 左格 | 0.118 至 0.282 | 0.277 至 0.443 | Sort 绿块终点 |

所有积木为边长 0.030 的立方体。中心在对应区域各边内缩 0.022 后均匀采样，绕 Z 轴的角度在 ±30° 内均匀采样。先取红块，双块场景再采绿块，若中心距小于 0.060 则重采绿块。中心初始高度为 0.01505，随后靠重力落稳。

[成功判定代码](track1_gym/goals.py)逐步读取碰撞接触、速度及姿态。以下稳定时间、居中容差和接触容差是本实现对课程定性要求的量化，便于重复核查。

| 任务 | 判定条件 |
|---|---|
| Lift | 右夹爪两指同时接触红块，按旋转后的最低点计算，红块底面离桌至少 50 mm。 |
| Stack | 右夹爪曾双指夹起红块。绿块落在桌面，红块与绿块接触且在其上方，两中心水平偏移 ≤5 mm，高差与 30 mm 相差 <2 mm。释放后连续稳定 30 帧。 |
| Sort | 两块都曾被夹起且左右臂都参与过抓取。红块完整进入右格，绿块完整进入左格，按旋转后全部顶点的水平范围判断。两块落桌并释放，连续稳定 30 帧。 |

Stack 和 Sort 记录抓取时要求两指接触且积木最低点高于桌面 1 mm。落桌要求与桌面接触且最低点距桌面小于 1 mm。释放要求两块均无机械臂接触，稳定要求每块线速度 <8 mm/s、角速度 <0.25 rad/s。条件中断即重新计时。

## 固定种子评测

```bash
python evaluate.py --episodes 20 --seed 100 --out runs --traces
python replay.py runs --out runs/transitions
python evaluate.py --full-rgb --episodes 1 --seed 100 --out runs/rgb
python evaluate.py --task sort --mode raw --episodes 20 --seed 100 --out runs/raw
```

- [评测脚本](evaluate.py)逐步执行 [02_RL_All_Tasks.py](../Track1/Tasks/02_RL_All_Tasks.py) 的动作段，直至成功或超时。该策略读起始前视图、任务文字和关节状态进行规划。基准模式复用起始前视图，每步更新关节和物理状态。`--full-rgb` 改为每步渲染所有相机。`--mode idle` 用于保持初始姿态的负对照。
- Sort 的原策略使用 300 mm 双臂间距。[仿真适配器](track1_gym/policy.py)只在计算左臂抓放点时将 Y 坐标减去 62 mm，使其与当前场景的 362 mm 间距一致。右臂、网络和物理模型保持原样。`--mode raw` 可跳过该换算。[同种子原入口对照](evaluation/raw/sort.json)为 0/20，20 局均未夹起绿块，其中 19 局红块进入正确区域。这个结果仅适用于当前仿真几何，不能推断真机表现。
- 主评测固定使用 100 至 119 共 20 个种子，三项各跑 20 局，合计 27,721 步，53 局成功，7 局超时，无策略异常。Lift、Stack、Sort 分别有 8、13、1 局至少一次触及 URDF 限位，实际次数可在逐局 JSON 的 `limited_steps` 中查看。成功与失败都已保留。
- [60 份轨迹](evaluation/trajectories)每个 NPZ 含种子、T 个关节动作、T+1 个关节状态、T 个奖励、最终 terminated 与 truncated 标志。图像不写入轨迹，可用种子和动作重新渲染。[回放](replay.py)逐步重新执行，核对关节状态、奖励、结束时刻、终止原因和最终方块位置（绝对容差 0.01 mm）。自行运行 `--traces` 先保存动作，随后用回放的 `--out` 导出完整状态。
- 单独使用每步 RGB 跑了 [3 个成功例](evaluation/rgb) 和 [3 个失败例](evaluation/rgb/failure)。其中 Sort 的失败例使用额外种子 1，未计入主评测。可用 `python evaluate.py --task sort --seed 1 --episodes 1 --full-rgb --out runs/sort-failure` 复现。

## 成功和失败示例

下面均为仿真前视图，点击图片可查看大图。45 秒都指仿真经过的时间。

| 任务、种子和结果 | 初始画面 | 结束画面 |
|---|---|---|
| Lift 100 · 第 116 步双指夹持，红块最低点 52.1 mm | ![Lift 初始](evaluation/lift-success-start.jpg) | ![Lift 成功](evaluation/lift-success-end.jpg) |
| Lift 111 · 未夹起红块，45 秒超时 | ![Lift 失败起点](evaluation/lift-timeout-start.jpg) | ![Lift 未抓到](evaluation/lift-timeout-end.jpg) |
| Stack 100 · 第 269 步稳定满一秒，中心偏移 1.58 mm | ![Stack 初始](evaluation/stack-success-start.jpg) | ![Stack 成功](evaluation/stack-success-end.jpg) |
| Stack 104 · 红块落在绿块上，但中心偏移 9.90 mm，超过 5 mm | ![Stack 失败起点](evaluation/stack-timeout-start.jpg) | ![Stack 偏心](evaluation/stack-timeout-end.jpg) |
| Sort 100 · 第 612 步两块分入正确区域且稳定 | ![Sort 初始](evaluation/sort-success-start.jpg) | ![Sort 成功](evaluation/sort-success-end.jpg) |
| Sort 1 · 红块到位，左臂未抓起绿块，绿块留在中格 | ![Sort 失败起点](evaluation/sort-timeout-start.jpg) | ![Sort 未完成](evaluation/sort-timeout-end.jpg) |

## 资源来源

[SO-101 资源](track1_gym/robot)取自课程 `track1_reference_scripts/assets/SO101`，保留 URDF 关节与惯性参数。网格经过简化，夹爪使用组合碰撞体，纯物理模式去掉视觉材质。模拟相机使用固定的投影参数，未读取现场照片。只有需要重新生成网格时才用 [prepare_meshes.py](prepare_meshes.py)，另装 `trimesh==5.2.6` 和 `meshoptimizer==0.2.30a0` 后执行 `python prepare_meshes.py <SO101目录>`。
