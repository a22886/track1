# 自定义任务 · 看照片复原积木

给机械臂看一张目标照片，把桌面上的 **3～6 块不同颜色的积木**打乱，再让它根据当前画面把积木放回目标位置。除了平移，还需要判断谁叠在谁上面、何时先拆塔腾位置、怎样把顶面的字母或数字转回原来的方向。目标位置采用桌面连续坐标。

| 目标照片 | 打乱后 | 仿真复原结果 |
| --- | --- | --- |
| ![目标](Direct/goal.png) | ![打乱](Direct/shuffled.png) | ![复原](Direct/finish.png) |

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

## 交接时先看这里

- [会话与选路](RestoreKit/session.py) · [双层策略入口](RestoreKit/dummy_eval.py) · [控制台说明](RestoreKit/README.md)
- 本目录的 [视觉](RestoreKit/vision.npz)、[上层](RestoreKit/actor.npz)、[下层](RestoreKit/skill.npz) 和 [运动映射](RestoreKit/weights.npz) 共同使用。基础任务的同名目录有不同的参数与控制逻辑。
- 当前假设每块颜色不同、同一面朝上、相机能看到足够的颜色区域。完全遮挡、同色积木或翻面不在验证范围内。
- 自定义控制器保留旧版仿真舵机偏差、滞后阈值和 `HOLD`。直接迁移到真机可能反复等待。基础任务后来对这部分的调整没有同步到这里。

