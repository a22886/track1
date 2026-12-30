# 自定义任务 · 看照片复原积木

[下载六块复原演示 · 75 秒 · 1080p](https://github.com/a22886/track1/releases/download/photo-restore-v1/SO101-Photo-Restoration-v2.mp4) · [GitHub 发布页](https://github.com/a22886/track1/releases/tag/photo-restore-v1)

给机械臂看一张目标照片，把桌面上的 **3～6 块不同颜色的积木**打乱，再让它根据当前画面把积木放回目标位置。除了平移，还需要判断谁叠在谁上面、何时先拆塔腾位置、怎样把顶面的字母或数字转回原来的方向。目标位置采用桌面连续坐标。

**视频导览**　开场展示目标、打乱后的桌面与训练曲线。00:13 开始六次抓放，00:46 回看最后一块的抓取与旋转，00:50 展示等待、闭爪、抬升的下层决策，01:10 对照复原结果。[这局的仿真位姿](Lower/poses.npz)与[指令记录](Lower/decisions.json)已一同保存。

| 目标照片 | 打乱后 | 仿真复原结果 |
| --- | --- | --- |
| ![目标](Direct/goal.png) | ![打乱](Direct/shuffled.png) | ![复原](Lower/finish.png) |

## 一次搬运怎么完成

演示前四次搬运先将红、蓝、青、紫四块放到目标位置。第五次由左臂把黄块叠到蓝块上，最后由右臂把绿块叠到红块上。上层共发出 6 组抓放指令和 1 条停止指令。

```text
PICK LEFT Y  → STACK B → RELEASE
PICK RIGHT G → STACK R → RELEASE
STOP
```

[上层](RestoreKit/direct.py)根据两张照片中识别出的物体关系选指令。[下层](RestoreKit/skill_q.py)在一次搬运中多次重选短动作，例如先下降、闭爪、抬升，再平移、下降和松开。旋转角度由目标与当前姿态的差值换算。

## 怎么运行

从仓库根目录进入 `src/custom`，保留这里独立的 `RestoreKit` 目录。以下测试只用本地图片、权重和决策记录，无需连接机械臂或下载课程数据。

```bash
cd src/custom
python -m pip install numpy opencv-python pillow
python -m unittest -v test_direct test_skill_q
```

测试会从目标图和打乱图推理第一组指令，检查完成图上的停止指令，并逐条重算六块演示里下层的 360 次决策。它还覆盖关节反馈延迟、抓空和无效动作。测试通过只说明这些离线检查通过。

有课程 v2 控制台时，可从同一目录运行以下命令。将 `/path/to/robot_console` 替换为含有 `scripts` 的课程目录。

```bash
python RestoreKit/preflight.py --console /path/to/robot_console --lower-rl
python RestoreKit/restore_console.py --console /path/to/robot_console --simulate --lower-rl
```

`--lower-rl` 同时启用 PPO 上层和 Q 网络下层。`--ppo` 单独启用学习型上层，保留旧的下层控制。课程控制台的模拟模式用于核对接口。完整抓放结果来自下方的 SAPIEN 物理仿真。

## 怎么训练

1. **视觉**。[合成数据](vision_data.py)覆盖不同字体、方向、光照和遮挡。[两个卷积网络](vision_train.py)分别估计方块位姿、比较顶面图案的相对朝向。每个网络使用 4 万个训练样本和 4 千个验证样本，训练 18 轮。识别身份依赖颜色，图案网络只判断相对旋转。[训练记录](Vision/train.json) · [曲线](Vision/learning.png)
2. **上层 PPO**。[策略](RestoreKit/direct.py)读取视觉模块从目标图和当前图提取的物体状态，决定用哪只手、抓哪一块、放到目标点、另一块上或临时空位。每次搬运前生成一组指令，放下并回位后重新观察。[训练](direct_train.py)从两块逐步增加到六块，先训练 750 轮，再根据 108 个临时落点的相机可见性训练 400 轮。奖励鼓励正确放置和完成后停止，惩罚无效动作及丢失目标。[第一阶段](Direct/training.json) · [第二阶段](Direct/finetune.json)
3. **下层 Q 学习**。[训练器](train_skill_q.py)在简化的接触和延迟环境里从 5,180 个起始状态随机探索，累计 9,842,000 次单步状态转移，再用 4,200 步把 Q 表拟合到两层各 96 个单元的网络。[控制器](RestoreKit/rl_motor.py)根据伸展、平移进度、高度、夹爪、接触、净空和滞后，从十个短动作中选择下一步。关节映射、角度换算、插值与保护由程序实现。[训练日志](Lower/train.json) · [学习曲线数据](Lower/learning.csv)

## 效果怎么样

**在课程 v2 适配器与 SAPIEN 联合仿真的 10 个测试用例中完成 8 个。** 这是已有小样本记录，包含重复布局和不同噪声。尚无这套自定义策略的真机成功率。

| 环境 | 通过 | 未完成的场景 |
| --- | --- | --- |
| 轻度噪声，种子 67243 | 6/7 | 六块拥挤，搬运九次后未观察到进展，停止 |
| 较强噪声，种子 58513 | 2/3 | 六块宽间距，目标图中绿块的层级不确定，未发动作 |

[十次联调记录](Lower/joint_tests.json) · [六块演示逐步记录](Lower/decisions.json)

演示中的宽间距六块场景分三轮完成六次搬运，最大位置误差 **3.495 mm**，可见印字的最大方向误差 **1.694°**。下层作出 360 次决策，生成 2,309 帧控制指令。三轮合计超过单轮 45 秒，视频对部分过程做了加速。

单独评估上层时，2～6 块各测 512 局，最终 PPO 在简化环境中完成 2,133/2,560 局。该指标只衡量指令规划，不涵盖真实抓放。[分块数结果](Direct/evaluation.json)

| 上层独立评测 | 2 块 | 3 块 | 4 块 | 5 块 | 6 块 |
|---|---:|---:|---:|---:|---:|
| 完成局数 / 512 | 498 | 483 | 450 | 401 | 301 |
| 完成率 | 97.3% | 94.3% | 87.9% | 78.3% | 58.8% |

积木越多，上层独立评测的成功率越低。六块视频选自成功的宽间距场景。拥挤布局和堆叠遮挡仍是后续要解决的问题。

## 复现训练

在 `src/custom` 下使用装有 PyTorch、NumPy、Pillow 和 OpenCV 的环境。原实验使用 PyTorch 2.10.0。下面的命令把新结果放入 `runs/`，不覆盖随仓库发布的权重。PPO 训练要求输出目录尚不存在。

```bash
# 直接评估已发布的四个上层检查点，无需重训
python direct_eval.py Direct/0000.npz Direct/0300.npz Direct/0750.npz RestoreKit/actor.npz --out evaluation.json

# 上层先学习搬运，再按前视相机的观测概率微调
python direct_train.py --out runs/stage1 --seed 11652 --steps 750 --device cpu --batch 192 --towers --lr .0026 --n 10
python direct_train.py --out runs/stage2 --seed 97175 --steps 400 --device cpu --batch 192 --n 10 --lr .0014 --resume runs/stage1/0750.npz --visibility Direct/visibility.json

# 下层独立进行 Q 学习和蒸馏
python train_skill_q.py --out runs/lower
```

重训得到的上层文件是 `runs/stage2/0400.npz`，下层是 `runs/lower/skill.npz`。上层微调使用已发布的 [108 个临时落点观测统计](Direct/visibility.json)。可按 [第一阶段曲线](Direct/progress.csv)、[微调曲线](Direct/finetune.csv) 和 [Q 表](Lower/critic.npz) 核对训练过程。

视觉训练需要 [字体列表](vision_data.py#L13-L32) 中的本机字体，默认从 `C:/Windows/Fonts` 读取。其他环境请把 `TRACK1_FONTS` 设为包含相应字体文件的目录。只跑离线单测无需这些字体。

```bash
python vision_data.py runs/cache --train 40000 --val 4000 --seed 271217
python vision_train.py runs/cache --out runs/vision --epochs 18 --seed 20261217
```

视觉导出文件为 `runs/vision/vision.npz`。训练日志包含原随机种子和超参数，跨设备或库版本重训时结果可能有差异。

## 复核原始记录

在 `src/custom` 下运行以下命令，无需课程控制台和 GPU。

```bash
python skill_audit.py Lower/trials --out runs/audit
```

脚本读取 [7 个常规用例](Lower/trials/check2) 和 [3 个压力用例](Lower/trials/stress)。它核对策略权重摘要、上层指令得分与选择、下层网络重算的 Q 值、抓取检查和最终稳定性，把统计写入 `runs/audit/joint_tests.json`。预期末行是 `passed 8 of 10`。这一步复核已保存的执行记录，不会启动新的物理仿真。

## 重新运行物理仿真

[场景与物理控制](physics) · [评测入口](restore_bench.py) · [演示采集](skill_record.py)

1. 使用带 Vulkan 图形驱动的机器，安装 `sapien==3.0.3`、`scipy`、`transforms3d`、`numpy`、`opencv-python`、`pillow` 和课程 v2 的依赖。本次复现使用 Windows、Python 3.13 与课程原版 `track1_robot_console_v2.zip`。解压课程包，找到同时包含 `policy_adapter.py` 和 `console_simulation.py` 的 `scripts` 目录。
2. 下载 [原始 SO-101 模型与网格](https://github.com/a22886/track1/releases/download/photo-restore-v1/SO101-photo-sim-assets.zip)，将其中的 `SO101` 文件夹解压到 `src/custom/runs/`。也可直接使用课程 `track1_reference_scripts/assets/SO101`。默认回退到基础任务的简化网格，可能影响视觉和接触结果。复现原实验请明确指定原版目录。
3. 新字体场景用到 `GOTHICB.ttf`、`cambriab.ttf`、`trebucbi.ttf`。默认从 Windows 字体目录读取，也可设置 `TRACK1_FONTS`。场景只连接模拟器，适配器用 Sort 的双臂接口，启用 Normalized。

下面以 PowerShell 为例，替换第一行的课程路径。

```powershell
$scripts = "C:\path\to\robot_console\scripts"
$env:TRACK1_SO101 = (Resolve-Path "runs/SO101").Path
python skill_record.py runs/playback --scripts "$scripts"
```

该命令以种子 67243 复跑视频中的六块场景。输出包含 `runs/playback/commands.json`、`poses.npz` 和 `wide/report.json`。原环境的末行是 `6 360 decisions verified`。模型训练使用简化环境，完整物理仿真用于评估。

其他场景可单独运行，例如拆塔换位。

```powershell
python restore_bench.py "$scripts" --ppo RestoreKit/actor.npz --lower-rl RestoreKit/skill.npz --case swap --seed 67243 --novel --console-home --noise mild --runs 8 --out runs/check2
```

将 `--case` 换成 `trio`、`four`、`five`、`wide`、`swap`、`mark`、`six` 即可复测七个常规布局。三项压力测试用 `trio`、`swap`、`wide`，改为 `--seed 58513 --noise normal --out runs/stress`。未完成的用例会写报告并以非零状态退出，统计时保留这些用例。

[判定代码](physics/table.py)检查每块中心距目标不超过 6 mm、堆叠上下层中心相差不超过 5 mm，同时检查高度、支撑接触、夹爪脱离和速度。策略需发出停止指令，最终状态连续稳定 30 步，各块轮廓角度及可见顶面图案的方向误差不超过 8°。物理真值只用于仿真生成与验收。

## 用原始轨迹重新生成演示

无需启动课程控制台。保持上面的网格路径，安装 PyAV，并备好 `NotoSansSC-VF.ttf` 和 `CascadiaMono.ttf`。第一行用 SAPIEN 渲染旁观视角，第二行合成字幕、曲线和音频。先用预览命令生成 12 个样例画面。

```bash
python Lower/demo_views.py Lower runs/views --preview
python Lower/demo_edit.py Lower runs/views --preview
```

两行都去掉 `--preview` 可生成完整视频 `Lower/SO101-Photo-Restoration-v2.mp4`。合成脚本针对仓库内的这局演示，核对策略摘要和动作日志。视频中的动作高亮表示执行进度，三条上层指令在每次搬运前已经生成。

## 交接时先看这里

- [会话与选路](RestoreKit/session.py) · [双层策略入口](RestoreKit/dummy_eval.py) · [控制台说明](RestoreKit/README.md)
- 本目录的 [视觉](RestoreKit/vision.npz)、[上层](RestoreKit/actor.npz)、[下层](RestoreKit/skill.npz) 和 [运动映射](RestoreKit/weights.npz) 共同使用。基础任务的同名目录有不同的参数与控制逻辑。
- 当前假设每块颜色不同、同一面朝上、相机能看到足够的颜色区域。完全遮挡、同色积木或翻面不在验证范围内。
- 自定义控制器保留旧版仿真舵机偏差、滞后阈值和 `HOLD`。直接迁移到真机可能反复等待。基础任务后来对这部分的调整没有同步到这里。

