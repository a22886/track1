"""Single v2 policy for Lift, Stack and Sort. All tasks run the same online Q model."""

import sys
from pathlib import Path
from dataclasses import dataclass
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Lower.sort_skill import SortSkill, estimate
from RestoreKit import motor, photo, rl_motor


MODEL = Path(__file__).resolve().parents[1] / "RestoreKit" / "skill.npz"
ORDER = (("G", 0, (204.0, 385.0)), ("R", 1, (204.0, 9.0)))
ARMS = ("left_arm", "right_arm")
RATE = np.array([3.5, 6, 6, 3.5, 3, 5])
LIMIT_S = 44.0


PROMPTS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
PROMPTS.update({t: t for t in tuple(PROMPTS.values())})
# v2 omits the scale hook in its Lift loop. Course right follower, jaw in percent.
LIFT_SCALE = np.r_[np.array([2558, 2318, 2227, 2380, 4095]) * (360 / 4095 / 200), 1.0]


def grasp_input(front, colors):
    parts = photo.parts(front)
    if not set(colors).issubset(parts):
        raise ValueError(
            "Missing block(s): " + ", ".join(sorted(set(colors) - set(parts)))
        )
    poses = {k: photo.fit_column(parts, [k])[k] for k in colors}
    photo.refine(parts, [[k] for k in colors], poses)
    return poses, {k: int(parts[k][3]) for k in colors}


def scales_to_bounds(scales, sides):
    # The lab console can load the policy without exposing scripts/joint_units.py.
    # Prefer the active console's bounds and otherwise use the course v2 table.
    try:
        from joint_units import SINGLE_LIMITS_DEG
    except ModuleNotFoundError as exc:
        if exc.name != "joint_units":
            raise
        SINGLE_LIMITS_DEG = getattr(
            sys.modules.get("policy_adapter"), "SINGLE_LIMITS_DEG",
            [[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163], [-10, 100]],
        )
    deg = np.asarray(SINGLE_LIMITS_DEG, dtype=float)
    if deg.shape != (6, 2) or not np.isfinite(deg).all() or (deg[:, 0] >= deg[:, 1]).any():
        raise ValueError("Invalid console joint limits")

    limits = []
    for side in sides:
        v = np.asarray(scales.get(side, ()), dtype=float)
        if (
            v.shape != (6,)
            or not np.isfinite(v).all()
            or (v <= 0).any()
            or not np.isclose(v[5], 1)
        ):
            raise ValueError("Invalid joint calibration")
        lo, hi = deg.T / v
        limits.append(
            (np.maximum(lo + 0.0001, [-100] * 5 + [0]), np.minimum(hi - 0.0001, 100))
        )
    return limits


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
        self.limits = None
        self.reset()

    def reset(self):
        self.task = None
        if not self.dual:
            self.limits = None
        self.home = None
        self.active = 0
        self.skills = []
        self.stopped = False
        self.last = None
        self.started = None
        self.calls = 0
        self.retimed = False
        self.finished_at = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        if self.started is not None:
            raise ValueError("Reset before changing calibration")
        self.limits = scales_to_bounds(scales, self.sides)

    def begin(self, q, front):
        if self.task == "lift" and self.limits is None:
            self.limits = scales_to_bounds({"right_arm": LIFT_SCALE}, self.sides)
        if not self.normalized or not self.limits:
            raise ValueError("Select normalized mode and supply v2 calibration")
        self.home = self.last = q.copy()
        poses, hues = grasp_input(front, "R" if self.task == "lift" else "RG")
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
            skill = rl_motor.Skill(
                move, self.slots(q), [None, self.limits[0]], MODEL, hues["R"]
            )
            if not stacking:
                skill.clearance = 1
            self.skills.append(skill)
            return
        tables = estimate(front)
        for color, arm, xy in ORDER:
            src = poses[color][:4]
            m = dict(color=color, arm=arm, src=src, dst=[*xy, 0, src[3]], on=None)
            skill = SortSkill(m, self.home, self.limits, MODEL, hues[color], tables)
            self.skills.append(skill)

    @property
    def current(self):
        return self.skills[self.active] if self.active < len(self.skills) else None

    @staticmethod
    def slots(q):
        return np.concatenate((np.zeros(6, "f"), q))

    def single_step(self, skill, q, obs):
        images = {}
        if skill.wrist_required():
            images["right_wrist"] = obs["images"]["wrist"]
        cmd = skill.step(self.slots(q), {"images": images, "state": obs["state"]})
        if cmd is None:
            if self.task == "lift":
                raise ValueError("Lift ended without a confirmed hold")
            self.active += 1
            return self.last.copy()
        # Stop at the last sample of the learned lift. Never enter transport
        # or release while the requested operation is HOLD HIGH.
        if (
            self.task == "lift"
            and skill.contact == 1
            and skill.axis[2] == 4
            and not skill.queue
        ):
            self.active += 1
        # Keep the gripper clear of the tower instead of folding through the table workspace.
        if (self.task == "stack" and skill.contact == 2 and skill.axis[2] == 4
                and skill.axis[3] == 2 and not skill.queue):
            self.active += 1
        return cmd[skill.section].copy()

    def state(self, obs):
        task = PROMPTS.get(obs.get("prompt"))
        if task is None or (task == "sort") != self.dual:
            raise ValueError("Unknown prompt or incorrect arm count")
        if self.task is not None and self.task != task:
            raise ValueError("Reset before switching tasks")
        self.task = task
        q = np.concatenate([obs["state"][k] for k in self.sides]).astype("f")
        if (
            q.shape != self.rate.shape
            or not np.isfinite(q).all()
            or abs(q).max() > 100.01
            or min(q[5::6]) < 0
        ):
            raise ValueError("Invalid arm state")
        if self.last is not None and np.any(abs(q - self.last) > self.max_error):
            raise ValueError("Tracking mismatch")
        return q

    def dual_step(self, skill, q, obs):
        a = skill.step(q, obs)
        y = self.last.copy()
        if a is None:
            self.active += 1
        else:
            y[skill.section] = a[skill.section]
            if skill.arm == 1 and skill.contact == 2 and skill.axis[0] < 5:
                # Couple the waiting arm's home interpolation to the right
                # arm's learned RETRACT, after it has left the shared area.
                start = self.skills[0].wait
                prog = (5 - skill.axis[0] - min(1, len(skill.queue) / 8.0)) / 5
                aim = start + (self.home[:6] - start) * motor.smooth(prog)
                y[:6] += np.clip(aim - y[:6], -RATE, RATE)
        return y

    def step(self, obs, q):
        if self.home is None:
            self.begin(q, obs["images"]["front"])
        skill = self.current
        if skill.wrist_required():
            key = ("left_wrist", "right_wrist")[skill.arm] if self.dual else "wrist"
            frame = obs["images"].get(key)
            if (
                not isinstance(frame, np.ndarray)
                or frame.shape != (480, 640, 3)
                or frame.dtype != np.uint8
            ):
                raise ValueError("Missing or invalid RGB frame: " + key)
        y = (
            self.dual_step(skill, q, obs)
            if self.dual
            else self.single_step(skill, q, obs)
        )
        if not np.isfinite(y).all() or np.any(abs(y - self.last) > self.rate + 1e-4):
            raise ValueError("Invalid joint step")
        for i, (low, high) in enumerate(self.limits):
            u = y[i * 6 : i * 6 + 6]
            if np.any(u < low - 1e-4) or np.any(u > high + 1e-4):
                raise ValueError("Outside calibrated command limits")
        return y

    def get_action(self, observation):
        return self.timed_step(observation, time.monotonic)

    def timed_step(self, obs, clock):
        now = clock()
        if self.started is None:
            self.started = now
        if self.stopped:
            raise ValueError("Policy stopped. Reset before continuing.")
        try:
            q = self.state(obs)
            if self.finished_at is not None:
                return self.last.copy()
            seconds = now - self.started
            if seconds >= LIMIT_S:
                raise ValueError("Motion command deadline reached")
            if self.dual and seconds >= 2 and self.calls / seconds < 19.5:
                self.retimed = True
                for skill in self.skills:
                    skill.slow_bus = True
            y = self.step(obs, q)
            self.calls += 1
            elapsed = clock() - self.started
            if elapsed >= LIMIT_S:
                raise ValueError("Motion command deadline reached")
            self.last = y.copy()
            if self.current is None:
                self.finished_at = elapsed
            return y
        except Exception:
            self.stopped = True
            raise

    get_actions = get_action
