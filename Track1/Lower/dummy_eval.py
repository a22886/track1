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
    )


_sort, photo, rl_motor = _load_runtime()
SortSkill, estimate = _sort.SortSkill, _sort.estimate

MODEL = Path(__file__).resolve().parents[1] / "RestoreKit" / "skill.npz"
ORDER = (("G", 0, (204.0, 385.0)), ("R", 1, (204.0, 9.0)))
ARMS = ("left_arm", "right_arm")
RATE = rl_motor.RATE
# v2 native positions. Device-specific limits and encoding belong to the console.
BOUNDS = (np.array([-100.0] * 5 + [0.0]), np.full(6, 100.0))

PROMPTS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
PROMPTS.update({t: t for t in tuple(PROMPTS.values())})


def grasp_input(front, colors):
    parts = photo.parts(front, required=colors)
    if not set(colors).issubset(parts):
        raise ValueError(
            "Missing block(s): " + ", ".join(sorted(set(colors) - set(parts)))
        )
    poses = {k: photo.fit_column(parts, [k])[k] for k in colors}
    photo.refine(parts, [[k] for k in colors], poses)
    return poses, parts


@dataclass
class DummyPolicyConfig:
    policy_type: str = "dual_arm"


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError("Unsupported v2 policy type")
        self.dual = config.policy_type == "dual_arm"
        self.sides = ARMS if self.dual else ARMS[1:]
        self.rate = np.tile(RATE, len(self.sides))
        self.max_error = np.tile([26, 39, 38, 28, 27, 37], len(self.sides))
        self.normalized = False
        self.reset()

    def reset(self):
        self.task = None
        self.last = None
        self.home = None
        self.skills = []
        self.active = 0
        self.calls = 0
        self.finished_at = None
        self.stopped = False

    def enable_normalized(self):
        self.normalized = True

    def begin(self, q, front):
        if not self.normalized:
            raise ValueError("This policy requires the v2 Normalized option")
        self.home = self.last = q.copy()
        poses, parts = grasp_input(front, "R" if self.task == "lift" else "RG")
        limits = (BOUNDS, BOUNDS)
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
            return
        # The Sort regressor has its own RGB red test, which can accept orange.
        # Only pass pixels from the already verified red and green contours.
        keep = (parts["R"][0] | parts["G"][0]).astype(bool)
        tables = estimate(np.where(keep[:, :, None], front, np.uint8(0)))
        for color, arm, xy in ORDER:
            src = poses[color][:4]
            m = dict(color=color, arm=arm, src=src, dst=[*xy, 0, src[3]], on=None)
            skill = SortSkill(m, self.home, limits, MODEL, tables)
            self.skills.append(skill)

    @property
    def current(self):
        return self.skills[self.active] if self.active < len(self.skills) else None

    def state(self, obs):
        task = PROMPTS.get(obs.get("prompt"))
        if task is None or (task == "sort") != self.dual:
            raise ValueError("Unknown prompt or incorrect arm count")
        if self.task is not None and self.task != task:
            raise ValueError("Reset before switching tasks")
        self.task = task
        vectors = [np.asarray(obs["state"][k], dtype="f") for k in self.sides]
        if any(v.shape != (6,) for v in vectors):
            raise ValueError("Expected 6 joint values per arm")
        q = np.concatenate(vectors)
        if (
            q.shape != self.rate.shape
            or not np.isfinite(q).all()
            or abs(q).max() > 100.01
            or min(q[5::6]) < 0
        ):
            raise ValueError("Invalid arm state")
        if self.last is not None and np.any(abs(q - self.last) > self.max_error):
            i = int(np.argmax(abs(q - self.last) / self.max_error))
            raise ValueError(
                f"Excessive target/readback difference at call {self.calls + 1}, {self.sides[i // 6]} "
                f"joint {i % 6 + 1}, previous target {self.last[i]:.2f}, measured {q[i]:.2f} "
                "in normalized units"
            )
        return q

    def advance(self, q):
        skill = self.current
        cmd = skill.step(q[skill.section] if self.dual else q)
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
        if self.stopped:
            raise ValueError("Reset the policy after an error")
        try:
            q = self.state(observation)
            if self.home is None:
                self.begin(q, observation["images"]["front"])
            self.calls += 1
            if self.current is None:
                return self.last.copy()
            target = self.advance(q)
            if not np.isfinite(target).all() or np.any(
                abs(target - self.last) > self.rate + 1e-4
            ):
                raise ValueError("Invalid joint step")
            if (target.reshape(-1, 6) < BOUNDS[0]).any() or (target > 100).any():
                raise ValueError("Invalid normalized target")
            self.last = target.copy()
            if self.current is None:
                self.finished_at = self.calls
            return target
        except Exception:
            self.stopped = True
            raise
