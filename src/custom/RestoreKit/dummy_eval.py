"""A separate v2 dual-arm submission. One physical target per observation."""

import importlib.util
import sys
from pathlib import Path
from dataclasses import dataclass
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    __name__ + "_restore", ROOT / "__init__.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
session = importlib.import_module(mod.__name__ + ".session")
motor = importlib.import_module(mod.__name__ + ".motor")
photo = importlib.import_module(mod.__name__ + ".photo")
plan = importlib.import_module(mod.__name__ + ".plan")


@dataclass
class DummyPolicyConfig:
    policy_type: str = "dual_arm"
    action_horizon: int = 1


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type != "dual_arm":
            raise ValueError("Photo restoration needs both arms. Select Sort.")
        self.normalized = False
        self.limits = []
        self.dir = session.folder()
        f = self.dir / "ready.json"
        if not f.exists():
            raise ValueError("Capture target, shuffle and preview first.")
        ticket = json.loads(f.read_text())
        if (
            not ticket.get("target")
            or ticket.get("policy", "legacy") != session.policy_id()
            or session.digest(self.dir / "goal.png") != ticket["target"]
            or session.digest(self.dir / "before.png") != ticket["before"]
        ):
            raise ValueError("Reconfirm the two photos.")
        self.goal, _ = photo.decode(session.read(self.dir / "goal.png"))
        self.expected, _ = photo.decode(
            session.read(self.dir / "before.png"), self.goal["poses"]
        )
        session.fuse(self.expected)
        self.reset()

    def reset(self, **kwargs):
        self.home = None
        self.move = None
        self.stage = 0
        self.transfers = 0
        self.last = None
        self.ended = False
        self.fault = None
        self.history = []
        self.prev = None
        self.moved = None
        self.lower = None
        self.skill_path = session.skill_path()
        self.first_time = None
        self.tick = 0

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        from joint_units import SINGLE_LIMITS_DEG

        self.limits = []
        for name in ("left_arm", "right_arm"):
            v = np.asarray(scales[name])
            if (
                v.shape != (6,)
                or not np.isfinite(v).all()
                or (v <= 0).any()
                or not np.isclose(v[5], 1.0)
            ):
                raise ValueError("Bad calibration")
            lo, hi = SINGLE_LIMITS_DEG.T / v
            self.limits.append(
                (
                    np.maximum(lo + 0.0001, [-100] * 5 + [0]),
                    np.minimum(hi - 0.0001, 100),
                )
            )

    def log(self, event, **args):
        msg = dict(event=event, tick=self.tick, transfers=self.transfers, **args)
        self.history.append(msg)
        (self.dir / "run.json").write_text(json.dumps(self.history, indent=2))
        (self.dir / "status.txt").write_text(event, encoding="utf8")

    def receive(self, obs):
        if not self.normalized or len(self.limits) != 2:
            raise ValueError("v2 Normalized must be enabled")
        if obs.get("prompt") not in ("sort the cubes by color", "sort"):
            raise ValueError("Select Sort")
        for key in ("front", "left_wrist", "right_wrist"):
            img = obs["images"][key]
            if (
                img.shape != (480, 640, 3)
                or img.dtype != np.uint8
                or np.ptp(img[::20, ::20].max(2)) < 4
            ):
                raise ValueError("Camera invalid: " + key)
        q = np.array([obs["state"][k] for k in ("left_arm", "right_arm")], np.float32)
        if (
            q.shape != (2, 6)
            or not np.isfinite(q).all()
            or abs(q).max() > 100.01
            or q[:, 5].min() < 0
        ):
            raise ValueError("Need calibrated left and right measurements")
        return q.ravel()

    def next_move(self, obs):
        frame = obs["images"]["front"]
        live, img = photo.decode(frame, self.goal["poses"])
        if self.prev is not None:
            for key, prior in self.prev["poses"].items():
                if key == self.moved:
                    continue
                now = live["poses"][key]
                if (
                    prior[2] != now[2]
                    or np.linalg.norm(np.subtract(prior[:2], now[:2])) > 12
                ):
                    raise ValueError(
                        "Unexpected motion of "
                        + key
                        + ". Check blocks before continuing."
                    )
        session.fuse(
            live, update=True, expected=self.expected if self.prev is None else None
        )
        session.save(
            self.dir / f"view{self.transfers:02}.png", photo.overlay(live, img)
        )
        tokens = []
        try:
            move = session.decide(live, self.goal, tokens)
        except ValueError:
            self.log("REJECTED", live=live, tokens=tokens)
            raise
        self.log("OBSERVE", live=live, next=move, tokens=tokens)
        if move is None:
            missing = [
                k
                for k in self.goal["marks"]
                if photo.mark_turn(live, self.goal, k) is None
            ]
            if missing:
                self.log("VERIFY - inspect top marks: " + ", ".join(missing))
            else:
                self.log("RESTORED")
            self.ended = True
            return
        if self.prev is not None and session.matches(live, self.prev):
            # Preview tolerates 9 degrees of drift. A small, successful in-place
            # correction can fall inside that tolerance while meeting its target.
            now = live["poses"][self.moved]
            old = self.prev["poses"][self.moved]
            dst = self.destination
            corrected = (
                now[2] == dst[2]
                and np.linalg.norm(np.subtract(now[:2], dst[:2])) < plan.POS
                and abs(photo.wrap(old[3] - dst[3])) > plan.ANGLE
                and abs(photo.wrap(now[3] - dst[3])) < 3
                and move["color"] != self.moved
            )
            if not corrected:
                raise ValueError("No visible progress. Verify grasp and registration.")
        if self.transfers >= 2 or time.monotonic() - self.first_time > 19:
            self.log(
                "PAUSED - preview the current scene and continue after console finishes"
            )
            self.ended = True
            return
        self.prev = live
        self.moved = move["color"]
        self.destination = move["dst"]
        self.move = move
        if self.skill_path:
            module = importlib.import_module(mod.__name__ + ".rl_motor")
            self.lower = module.Skill(
                move, self.home, self.limits, self.skill_path, live["hue"][self.moved]
            )
            self.stage = 0
            self.log("LOWER_RL", move=move)
            return
        self.commands, self.marks = motor.trajectory(move, self.home, self.limits)
        self.log("PICK " + move["color"], move=move, steps=len(self.commands))
        self.stage = 0

    def rl_step(self, obs, q):
        if self.move is None:
            self.next_move(obs)
        if self.ended:
            return self.last.copy()
        y = self.lower.step(q, obs)
        if y is None:
            self.transfers += 1
            self.log("LOWER_DONE", motion=self.lower.trace, steps=self.lower.ticks)
            self.lower = None
            self.move = None
            self.stage = 0
            return self.last.copy()
        self.last = y.copy()
        self.stage += 1
        self.tick += 1
        return self.last

    def step(self, obs):
        q = self.receive(obs)
        if self.home is None:
            self.home = q.copy()
            self.last = q.copy()
            self.first_time = time.monotonic()
        if np.any(np.abs(q - self.last) > np.tile([26, 39, 38, 28, 27, 37], 2)):
            raise ValueError("Tracking mismatch. Stop and inspect arms.")
        if self.ended:
            return self.last.copy()
        if self.skill_path:
            return self.rl_step(obs, q)
        if self.move is not None:
            if self.stage in self.marks:
                where = self.marks[self.stage]
                if where in ("picked", "hover"):
                    result = motor.check_grip(
                        obs, self.move, self.prev["hue"][self.move["color"]]
                    )
                    self.log(
                        ("STACK" if self.move["on"] else "PLACE")
                        if where == "picked"
                        else "RELEASE",
                        grip=result,
                    )
                else:
                    self.log("RETREAT")
            if self.stage == len(self.commands):
                self.transfers += 1
                self.move = None
        if self.move is None:
            self.next_move(obs)
        if self.ended:
            return self.last.copy()
        self.last = self.commands[self.stage].copy()
        self.stage += 1
        self.tick += 1
        return self.last

    def get_action(self, observation):
        if self.fault is not None:
            raise RuntimeError("Reset required: " + self.fault)
        try:
            return self.step(observation)[None, :]
        except Exception as exc:
            self.fault = str(exc)
            self.log(
                "HALTED", error=str(exc), motion=self.lower.trace if self.lower else []
            )
            raise

    get_actions = get_action
