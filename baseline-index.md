# Track 1 · SO-101 任务索引

Lift、Stack 和 Sort 共用 [Gymnasium 环境](simulation/track1_gym/env.py) 和 [任务注册表](simulation/track1_gym/__init__.py)。下表的策略列对应 [02_RL_All_Tasks.py](Track1/Tasks/02_RL_All_Tasks.py)，点击链接可直接查看各任务的代码。

| 任务与环境 ID | 动作实现 | 成功判定 | 仿真记录 |
|---|---|---|---|
| **Lift** · `Track1-Lift-v0` | [选择红块并抬升](Track1/Lower/dummy_eval.py#L112-L132) · [右臂动作](Track1/RestoreKit/rl_motor.py#L16) | [右夹爪双指夹持，红块底部离桌至少 5 cm](simulation/track1_gym/goals.py#L70-L71) | [逐局结果](simulation/evaluation/lift.json) |
| **Stack** · `Track1-Stack-v0` | [以绿块上方为放置目标](Track1/Lower/dummy_eval.py#L118-L132) · [右臂动作](Track1/RestoreKit/rl_motor.py#L16) | [红块居中叠在绿块上，松爪后保持稳定](simulation/track1_gym/goals.py#L72-L88) | [逐局结果](simulation/evaluation/stack.json) |
| **Sort** · `Track1-Sort-v0` | [双臂分工](Track1/Lower/dummy_eval.py#L133-L141) · [抓放动作](Track1/Lower/sort_skill.py#L49) | [双臂参与，红块入右格、绿块入左格，释放后稳定](simulation/track1_gym/goals.py#L89-L98) | [仿真适配](simulation/evaluation/sort.json) · [原策略对照](simulation/evaluation/raw/sort.json) |

## 仿真与测试

- [桌面、积木与随机初始位置](simulation/track1_gym/world.py) · [reset](simulation/track1_gym/env.py#L70) · [step](simulation/track1_gym/env.py#L87) · [稳定计时](simulation/track1_gym/goals.py#L99-L104)
- [安装和复现实验](simulation/README.md) · [自动化测试](simulation/tests/test_gym.py) · [评测脚本](simulation/evaluate.py) · [60 局轨迹](simulation/evaluation/trajectories) · [回放脚本](simulation/replay.py)

## 真机策略入口

在助教 Robot Console 中选择任务，再在 **Policy file** 中选择一个入口。四个入口均支持三个任务。

| 入口 | 策略实现 |
|---|---|
| [01_Direct_All_Tasks.py](Track1/Tasks/01_Direct_All_Tasks.py) | [直接控制](Track1/Lower/policy_backup.py) |
| [02_RL_All_Tasks.py](Track1/Tasks/02_RL_All_Tasks.py) | [强化学习分段控制](Track1/Lower/policy_rl_relaxed.py) |
| [03_RL_Online_All_Tasks.py](Track1/Tasks/03_RL_Online_All_Tasks.py) | [强化学习策略在线执行](Track1/Lower/dummy_eval.py) |
| [04_Imitation_All_Tasks.py](Track1/Tasks/04_Imitation_All_Tasks.py) | [模仿学习](Track1/Lower/policy_imitation.py) |

Sort 基准评测中的[坐标换算](simulation/track1_gym/policy.py#L40)仅用于仿真。真机入口不会加载该适配器。
