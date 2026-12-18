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
    poses = {}
    for k in colors:
        if k in parts:
            try:
                poses[k] = photo.fit_column(parts, [k])[k]
                continue
            except ValueError:
                if k != "G":
                    raise
        if k != "G":
            raise ValueError("Missing block: " + k)
        retry = photo.parts(front, required="G", pale=True)
        if k not in retry:
            raise ValueError("Missing green block")
        if k in parts and np.linalg.norm(parts[k][1] - retry[k][1]) > 30:
            raise ValueError("Ambiguous green block")
        parts[k] = photo.green_outline(front, retry[k])
        poses[k] = photo.fit_column(parts, [k])[k]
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
        self.rate = np.tile(RATE, len(self.sides))
        self.max_error = np.tile([26, 39, 38, 28, 27, 37], len(self.sides))
        self.normalized = False
        self.reset()

    def reset(self):
        self.task = None
        self.scales = {}
        self.units = None
        self.grid = None
        self.checked = set()
        self.grasps = {}
        self.front_missing = 0
        self.last = None
        self.home = None
        self.skills = []
        self.active = 0
        self.calls = 0
        self.finished_at = None
        self.stopped = False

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
        self.home = self.last = q.copy()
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
            return
        # The Sort regressor has its own RGB red test, which can accept orange.
        # Only pass pixels from the already verified red and green contours.
        tables = sort_poses(front, parts)
        self.tables = tables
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
            or abs(q).max() > (100.01 if self.normalized else 180.01)
            or max(q[5::6]) > 100.01
            or min(q[5::6]) < 0
        ):
            raise ValueError("Invalid arm state")
        if self.units is None:
            self.units = units.Units(
                self.sides, self.normalized, self.scales, self.task, q
            )
        q = self.units.decode(q)
        if self.last is not None and np.any(abs(q - self.last) > self.max_error):
            i = int(np.argmax(abs(q - self.last) / self.max_error))
            raise ValueError(
                f"Excessive target/readback difference at call {self.calls + 1}, {self.sides[i // 6]} "
                f"joint {i % 6 + 1}, previous target {self.last[i]:.2f}, measured {q[i]:.2f} "
                "in policy coordinates"
            )
        return q

    def refresh(self, images):
        sk = self.current
        if sk is None:
            return
        # Reacquire early, while the hand is above and clear of the block.
        if sk.ticks != 8 or self.active in self.checked:
            return
        self.checked.add(self.active)
        color = sk.m["color"]
        try:
            raw = images["front"]
            pic = board.rectify(raw, board.register(raw))
            both = sk.m["on"] or (self.dual and self.active == 0)
            poses, parts = grasp_input(pic, "RG" if both else color)
        except ValueError:
            return  # a partially occluded observation cannot replace a valid fix
        src = poses[color][:4]
        dst = sk.m["dst"]
        if sk.m["on"]:
            dst = [*poses["G"][:2], 1, src[3]]
        delta = max(
            np.linalg.norm(np.subtract(src[:2], sk.src[:2])),
            np.linalg.norm(np.subtract(dst[:2], sk.dst[:2])),
        )
        if delta < 2.0 or delta > 15.0:
            return
        move = dict(sk.m, src=src, dst=dst)
        if self.dual:
            # Only the current arm is eligible to move. Keep the other arm's
            # target and the learned wrist orientation.
            if self.active == 0:
                try:
                    tables = sort_poses(pic, parts)
                except _sort.MissingCube:
                    return
            else:
                tables = self.tables
            updated = SortSkill(move, sk.home, self.units.limits, MODEL, tables)
            sk.source = updated.source
            sk.src = updated.src
        else:
            updated = rl_motor.Skill(move, sk.home, self.units.limits, MODEL)
            sk.a, sk.b, sk.src, sk.dst = updated.a, updated.b, updated.src, updated.dst
            sk.yaw, sk.turn = updated.yaw, updated.turn

    def advance(self, q, images):
        skill = self.current
        cmd = skill.step(q[skill.section] if self.dual else q, images)
        if skill.phase == 1 and skill.axis[2] == 4 and not skill.queue:
            g = skill.guard
            g.check_jaw(skill, images)
            self.grasps[skill.m["color"]] = g.grip
            if g.grip == "no closing motion":
                raise ValueError("Gripper reopened during lift")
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
                return self.units.encode(self.last)
            # Reject sustained missing input, not occlusion or distractor colors.
            front = observation["images"].get("front")
            blank = (
                front is None
                or front.shape != (480, 640, 3)
                or not front[::12, ::12].any()
            )
            self.front_missing = self.front_missing + 1 if blank else 0
            if self.front_missing >= 3:
                raise ValueError("Front camera returned consecutive empty frames")
            if not blank:
                self.refresh(observation["images"])
            target = self.advance(q, observation["images"])
            if not np.isfinite(target).all() or np.any(
                abs(target - self.last) > self.rate + 1e-4
            ):
                raise ValueError("Invalid joint step")
            output = self.units.encode(target)
            self.last = self.units.decode(output)
            if self.current is None:
                self.finished_at = self.calls
            return output
        except Exception:
            self.stopped = True
            raise
