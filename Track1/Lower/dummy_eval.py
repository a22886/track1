"""Single v2 policy for Lift, Stack and Sort. All tasks run the same online Q model."""

import sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np


def _load_runtime():
    # PolicyFileAdapter loads a user-selected file, not an installed package.
    # Bind only our own modules under a private, path-specific package.
    import hashlib
    import importlib
    import types

    folder = Path(__file__).resolve().parents[1]
    name = "_track1_runtime_" + hashlib.sha256(str(folder).encode()).hexdigest()[:16]
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(folder)]
        pkg.__package__ = name
        sys.modules[name] = pkg
    return (
        importlib.import_module(name + ".Lower.sort_skill"),
        importlib.import_module(name + ".RestoreKit.photo"),
        importlib.import_module(name + ".RestoreKit.rl_motor"),
        importlib.import_module(name + ".RestoreKit.board"),
        importlib.import_module(name + ".Lower.units"),
    )


_sort, photo, rl_motor, board, units = _load_runtime()
SortSkill, estimate = _sort.SortSkill, _sort.estimate

MODEL = Path(__file__).resolve().parents[1] / "RestoreKit" / "skill.npz"
ORDER = _sort.SORT_GOALS
ARMS = ("left_arm", "right_arm")
RATE = rl_motor.RATE
PROMPTS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
PROMPTS.update({t: t for t in tuple(PROMPTS.values())})


def grasp_input(front, colors):
    parts = photo.parts(front, required=colors)
    if "G" in colors and "G" not in parts:
        parts.update(photo.parts(front, required="G", pale=True))
    poses = {}
    for k in colors:
        if k not in parts:
            raise ValueError("Missing block: " + k)
        poses[k] = photo.visible_pose(parts[k])
    photo.refine(parts, [[k] for k in colors], poses)
    return poses, parts


def sort_poses(front, parts):
    # Under a color cast the unbalanced RGB threshold can miss a face the
    # white-balanced detector already verified. Reuse its measured contours.
    keep = (parts["R"][0] | parts["G"][0]).astype(bool)
    try:
        return estimate(np.where(keep[:, :, None], front, np.uint8(0)))
    except _sort.MissingCube:
        labels = np.zeros_like(front)
        labels[:, :, 0] = parts["R"][0] * 255
        labels[:, :, 1] = parts["G"][0] * 255
        return estimate(labels)


@dataclass
class DummyPolicyConfig:
    policy_type: str = "dual_arm"


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError("Unsupported v2 policy type")
        self.dual = config.policy_type == "dual_arm"
        self.sides = ARMS if self.dual else ARMS[1:]
        self.normalized = False
        self.reset()

    def reset(self):
        self.task = None
        self.scales = {}
        self.units = None
        self.grid = None
        self.last = None
        self.home = None
        self.skills = []
        self.active = 0
        self.calls = 0
        self.finished_at = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        for k in self.sides:
            v = np.asarray(scales[k], dtype=float)
            if (
                v.shape != (6,)
                or not np.isfinite(v).all()
                or (v <= 0).any()
                or v[-1] != 1
            ):
                raise ValueError("Invalid v2 scale for " + k)
            self.scales[k] = v.copy()

    def begin(self, q, front):
        self.grid = board.register(front)
        front = board.rectify(front, self.grid)
        self.last = q.copy()
        self.skills = []
        poses, parts = grasp_input(front, "R" if self.task == "lift" else "RG")
        limits = self.units.limits
        if not self.dual:
            src = poses["R"][:4]
            stacking = self.task == "stack"
            dst = (
                [*poses["G"][:2], poses["G"][2] + 1, src[3]] if stacking else src.copy()
            )
            move = dict(
                color="R", arm=1, src=src, dst=dst, on="G" if stacking else None
            )
            # The shared model indexes the right arm as slot 1. Slot 0 is unused
            # and never exposed to the single-arm console.
            skill = rl_motor.Skill(move, np.r_[np.zeros(6), q], limits, MODEL)
            if not stacking:
                skill.clearance = 1
            self.skills.append(skill)
            self.home = q.copy()
            return
        # The Sort regressor has its own RGB red test, which can accept orange.
        # Only pass pixels from the already verified red and green contours.
        tables = sort_poses(front, parts)
        self.tables = tables
        for color, arm, xy in ORDER:
            src = poses[color][:4]
            m = dict(color=color, arm=arm, src=src, dst=[*xy, 0, src[3]], on=None)
            skill = SortSkill(m, q, limits, MODEL, tables)
            self.skills.append(skill)
        self.home = q.copy()

    @property
    def current(self):
        return self.skills[self.active] if self.active < len(self.skills) else None

    def state(self, obs):
        task = PROMPTS.get(obs.get("prompt"))
        if task is None or (task == "sort") != self.dual:
            raise ValueError("Unknown prompt or incorrect arm count")
        if self.task is not None and self.task != task:
            scales = self.scales
            self.reset()
            self.scales = scales
        self.task = task
        vectors = [np.asarray(obs["state"][k], dtype="f") for k in self.sides]
        if any(v.shape != (6,) for v in vectors):
            raise ValueError("Expected 6 joint values per arm")
        q = np.concatenate(vectors)
        if not np.isfinite(q).all():
            raise ValueError("Invalid arm state")
        if self.units is None:
            self.units = units.Units(
                self.sides, self.normalized, self.scales, self.task, q
            )
        return self.units.decode(q)

    def advance(self, q, images):
        skill = self.current
        cmd = skill.step(q[skill.section] if self.dual else q, images)
        y = self.last.copy()
        if cmd is None:
            self.active += 1
            return y
        if self.dual:
            y[skill.section] = cmd
            # The right arm performs the final placement. Finish raised
            # instead of sweeping the wrist back through the sorted block.
            if (
                skill.arm == 1
                and skill.phase == 2
                and not skill.queue
                and skill.axis[2] == 4
                and skill.axis[3] == 2
            ):
                self.active += 1
        else:
            y[:] = cmd
            if not skill.queue and skill.axis[2] == 4:
                if self.task == "lift" and skill.phase == 1:
                    self.active += 1
                if self.task == "stack" and skill.phase == 2 and skill.axis[3] == 2:
                    self.active += 1
        return y

    def get_action(self, observation):
        if self.finished_at is not None:
            return self.units.encode(self.last)
        q = self.state(observation)
        if self.home is None:
            self.begin(q, observation["images"]["front"])
        self.calls += 1
        if self.current is None:
            return self.units.encode(self.last)
        target = self.advance(q, observation["images"])
        output = self.units.encode(target)
        self.last = self.units.decode(output)
        if self.current is None:
            self.finished_at = self.calls
        return output
