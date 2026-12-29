"""Optional evaluation of a v2 submission. Does not access the simulator's object state."""

import importlib.util
from pathlib import Path
import sys
import numpy as np


def load_file(path):
    spec = importlib.util.spec_from_file_location(
        "_track1_submission", Path(path).resolve()
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


class Policy:
    def __init__(self, module, dual):
        self.policy = module.DummyPolicy(
            module.DummyPolicyConfig(policy_type="dual_arm" if dual else "single_arm")
        )
        self.policy.reset()
        # Match TA v2 for policies that already return native normalized targets.
        enable = getattr(self.policy, "enable_normalized", None)
        if callable(enable):
            enable()
        self.rows = iter(())

    def __call__(self, obs):
        row = next(self.rows, None)
        if row is None:
            pred = getattr(self.policy, "get_action", None) or self.policy.get_actions
            x = np.asarray(pred(obs), dtype="f")
            if x.ndim == 1:
                return x
            self.rows = iter(x)
            row = next(self.rows)
        return row


def benchmark_policy(module, dual):
    """Use the existing Q model with the documented base separation only in this simulator."""
    from .world import SPACING

    if not dual:
        return Policy(module, False)
    api = module.implementation
    poses = api.poses

    class SimSort(api.DummyPolicy):
        def _prepare(self, obs):
            self.task = poses.PROMPTS[obs["prompt"]]
            initial = np.concatenate([obs["state"][s] for s in self.sides])
            self.units = poses.units.Units(
                self.sides, True, self.scales, self.task, initial
            )
            self.last = self.units.decode(initial)
            front = obs["images"]["front"]
            objects, parts = poses.grasp_input(front, "RG", self.task)
            tables = poses.sort_poses(front, parts)
            for color, arm, target in poses.ORDER:
                src = objects[color][:4]
                # The motor regressor expects the left shoulder at Y=300 mm.
                # Express world landmarks in that reference without moving either base.
                shift = 0.0 if arm == 1 else 1000 * SPACING - poses._sort.LEFT_BASE_Y_MM
                src[1] -= shift
                move = dict(
                    color=color,
                    arm=arm,
                    src=src,
                    dst=[target[0], target[1] - shift, 0, src[3]],
                    on=None,
                )
                self.skills.append(
                    poses.SortSkill(
                        move, self.last, self.units.limits, poses.MODEL, tables
                    )
                )

    runner = Policy(module, True)
    runner.policy = SimSort(module.DummyPolicyConfig(policy_type="dual_arm"))
    runner.policy.enable_normalized()
    return runner
