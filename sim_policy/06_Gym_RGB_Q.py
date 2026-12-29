"""Simulator RGB policy. v2 observation/action schema. No SAPIEN dependency at inference.

This experiment uses the simulated rig and its separately fitted visual model.
It is not a substitute for the 05_ACT policy at the real robot.
"""

from pathlib import Path
import importlib.util
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, file, folder=None):
    spec = importlib.util.spec_from_file_location(
        __name__ + "_" + name, file, submodule_search_locations=folder
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vision = load("vision", HERE / "vision.py", [str(HERE)])
api = load("actor", HERE.parent / "Track1" / "Lower" / "policy_rl_relaxed.py")
p = api.poses
DummyPolicyConfig = api.DummyPolicyConfig

# This number describes only the virtual rig in simulation/track1_gym/world.py.
SIM_SPACING_MM = 362.0


class DummyPolicy(api.DummyPolicy):
    """Use the same Q network as the trajectory collector. Refresh the visual
    estimate at every Q decision before constructing the next action chunk."""

    def reset(self):
        super().reset()
        self.object_history = []
        self.queries = 0

    def _new_skill(self, idx, pose):
        x, y, angle = map(float, pose[0])
        src = [x, y, 0, angle]
        if self.task != "sort":
            stack = self.task == "stack"
            dst = (
                [float(pose[1, 0]), float(pose[1, 1]), 1, angle]
                if stack
                else src.copy()
            )
            move = dict(color="R", arm=1, src=src, dst=dst, on="G" if stack else None)
            skill = p.rl_motor.Skill(move, self.origin, self.units.limits, p.MODEL)
            if not stack:
                skill.clearance = 1
            return skill
        color, arm, goal = p.ORDER[idx]
        x, y, angle = map(float, pose[int(color == "G")])
        offset = SIM_SPACING_MM - p._sort.LEFT_BASE_Y_MM if arm == 0 else 0.0
        move = dict(
            color=color,
            arm=arm,
            src=[x, y - offset, 0, angle],
            dst=[goal[0], goal[1] - offset, 0, angle],
            on=None,
        )
        return p.SortSkill(move, self.origin, self.units.limits, p.MODEL, self.tables)

    def _prepare(self, obs):
        self.task = p.PROMPTS[obs["prompt"]]
        initial = np.concatenate([obs["state"][s] for s in self.sides])
        self.units = p.units.Units(self.sides, True, self.scales, self.task, initial)
        self.last = self.units.decode(initial)
        self.origin = (
            self.last.copy() if self.task == "sort" else np.r_[np.zeros(6), self.last]
        )
        front = obs["images"]["front"]
        self.reference = vision.estimate(front, self.task)
        self.estimate = self.reference.copy()
        self.queries += 1
        if self.task == "sort":
            self.tables = p.estimate(front)
        self.skills = [
            self._new_skill(i, self.estimate) for i in range(len(self.sides))
        ]

    def _refresh(self, obs):
        old = self.skills[self.active]
        # Once lifted, the source cube is not on the table. Only update
        # targets that are still on the tabletop, including Stack's support.
        now = vision.estimate(obs["images"]["front"], self.task, self.reference)
        self.queries += 1
        src = int(old.m["color"] == "G")
        if old.phase == 0 and old.axis[3] == 2:
            self.estimate[src] = now[src]
        if self.task == "stack" and old.phase < 2:
            self.estimate[1] = now[1]
        if self.task == "sort" and self.active == 0:
            self.estimate[0] = now[0]
            self.skills[1] = self._new_skill(1, self.estimate)
        fresh = self._new_skill(self.active, self.estimate)
        for k in ("phase", "axis", "last", "ticks"):
            setattr(fresh, k, getattr(old, k))
        self.skills[self.active] = fresh

    def get_actions(self, observation):
        if self.prepared and self.active < len(self.skills):
            self._refresh(observation)
        cmd = super().get_actions(observation)
        if self.active < len(self.skills):
            self.object_history.append(self.estimate.copy())
        return cmd
