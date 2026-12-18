"""Normalized TA v2 policy. Use the trained Q network to select each segment.

Plan from the initial image. The v2 adapter consumes each segment one row
per control tick. Feedback never gates a transition or requests a retry.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _models():
    # Load the same pose and interpolation code as the ordinary RL entry.
    # Never invoke the ordinary policy's state/advance or Skill.step methods.
    spec = importlib.util.spec_from_file_location(
        __name__ + "_poses", Path(__file__).with_name("dummy_eval.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module, importlib.import_module(module.rl_motor.__package__ + ".skill_q")


poses, qnet = _models()
DummyPolicyConfig = poses.DummyPolicyConfig


class DummyPolicy:
    def __init__(self, config):
        self.config = config
        self.sides = poses.ARMS if config.policy_type == "dual_arm" else poses.ARMS[1:]
        self.reset()

    def reset(self):
        self.normalized = False
        self.scales = {}
        self.task = None
        self.skills = []
        self.active = 0
        self.last = None
        self.frames = 0
        self.finished_at = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = scales

    def _prepare(self, obs):
        if not self.normalized:
            raise ValueError("Select Normalized in the v2 console.")
        self.task = poses.PROMPTS[obs["prompt"]]
        initial = np.concatenate([obs["state"][s] for s in self.sides])
        # v2 supplies the device scales for Stack / Sort. Lift uses native
        # dataset coordinates. Do not infer calibration from home readings.
        if self.task == "lift":
            self.units = SimpleNamespace(
                limits=[None, poses.units.NATIVE.T], encode=np.asarray
            )
            self.last = initial.copy()
        else:
            self.units = poses.units.Units(
                self.sides, True, self.scales, self.task, initial
            )
            self.last = self.units.decode(initial)
        geometry = poses.DummyPolicy(self.config)
        geometry.task = self.task
        geometry.units = self.units
        geometry.begin(self.last, obs["images"]["front"])
        self.skills = geometry.skills

    def get_actions(self, observation):
        if self.task is None:
            self._prepare(observation)
        while self.active < len(self.skills):
            sk = self.skills[self.active]
            a = sk.axis
            if sk.phase == 0 and a[3] == 0:
                sk.phase = 1
            elif sk.phase == 1 and a[3] > 0:
                sk.phase = 2
            # Lift ends raised. For Stack and right Sort finish above the
            # destination. Left Sort retracts until the network emits DONE.
            if a[2] == 4 and (
                (self.task == "lift" and sk.phase == 1)
                or (sk.arm == 1 and sk.phase == 2 and a[3] == 2)
            ):
                self.active += 1
                continue
            state = [*a.tolist(), sk.phase, sk.clearance]
            index, _ = qnet.select(state, sk.path)
            if qnet.NAMES[index] == "DONE":
                self.active += 1
                continue
            if qnet.NAMES[index] == "HOLD":
                return self.units.encode(self.last)
            goal = a + qnet.DELTA[index]
            if self.task == "stack" and a[2] == 1 and goal[2] == 0:
                # One bounded position correction at each fixed approach.
                # The sample changes only the pose, never the timing.
                sample = self.units.decode(observation["state"]["right_arm"])
                sk.correction = np.clip(sk.last[1:4] - sample[1:4], -4, 4)
            path = np.asarray(sk.interpolate(index, goal))
            dwell = 0
            if self.task == "stack" and a[2] == 2 and goal[2] == 1:
                dwell = 12
            if self.task == "sort" and goal[2] == 0 and goal[3] != 1:
                # Let the fingers settle before lifting and after release.
                dwell = 4
            if dwell:
                path = np.vstack([path, np.repeat(path[-1:], dwell, axis=0)])
            sk.axis = goal
            sk.ticks += len(path)
            sk.last = path[-1]
            self.frames += len(path)
            rows = np.tile(self.last, (len(path), 1))
            rows[:, sk.section if len(self.sides) == 2 else slice(None)] = path
            self.last = rows[-1].copy()
            return self.units.encode(rows)
        self.finished_at = self.frames
        return self.units.encode(self.last)
