"""Multitask behavioural cloning. Inputs use the aligned, fine-tuned front-camera pose model."""

from pathlib import Path
from functools import lru_cache
import importlib.util
import sys
import numpy as np

spec = importlib.util.spec_from_file_location(
    __name__ + "_vision", Path(__file__).with_name("dummy_eval.py")
)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)
DummyPolicyConfig = base.DummyPolicyConfig
TASKS = ("lift", "stack", "sort")


def features(t, poses):
    values = []
    for color in "RG":
        if color not in poses:
            values.extend([0.0] * 6)
            continue
        x, y, _, angle = poses[color]
        # Task-space descriptors in the course frame. No device scaling here.
        a = x - base._sort.PAN_X_MM
        b = y - (base._sort.LEFT_BASE_Y_MM if t == "sort" and color == "G" else 0.0)
        values.extend(
            [
                x,
                y,
                np.hypot(a, b),
                np.arctan2(b, a),
                np.sin(np.deg2rad(4 * angle)),
                np.cos(np.deg2rad(4 * angle)),
            ]
        )
    return np.array(values, dtype="f")


@lru_cache(1)
def weights():
    with np.load(Path(__file__).with_name("imitation.npz"), allow_pickle=False) as f:
        return dict(f)


def predict(task, values, initial, params=None):
    p = weights() if params is None else params
    heads = {"lift": (0,), "stack": (1,), "sort": (2, 3)}[task]
    seq = []
    for arm, h in enumerate(heads):
        key = str(h) + "_"
        z = values.copy()
        if h == 2:
            z[:6] = 0
        if h == 3:
            z[6:] = 0
        z = (z - p[key + "center"]) / p[key + "std"]
        for k in range(3):
            z = z @ p[key + "w" + str(k)] + p[key + "b" + str(k)]
            if k < 2:
                z = z / (1 + np.exp(-np.clip(z, -60, 60)))
        # Linear input weights on the observed reset state are fitted together
        # with the image-conditioned trajectory. No feedback gate or re-calibration.
        obs = initial[arm * 6 : arm * 6 + 6]
        seq.append(
            p[key + "mean"]
            + p[key + "sigma"] * z.reshape(-1, 6)
            + (obs - p[key + "home"]) * p[key + "state_w"]
        )
    return np.concatenate(seq, axis=-1)


def resample(knots, initial, steps):
    # Interpolate from the actual startup observation. Use the same per-frame
    # motion rates as the existing v2 policy. Never wait for a sensor to settle.
    track = np.vstack((initial, knots))
    n = len(knots)
    speeds = np.tile(base.RATE, len(initial) // 6)
    dt = np.full(n, float(steps) / (n - 1))
    dt[0] = 1.0
    delta = np.max(np.abs(np.diff(track, axis=0)) / speeds, axis=1)
    ticks = np.r_[0.0, np.cumsum(np.maximum(dt, delta))]
    times = np.r_[np.arange(1, ticks[-1]), ticks[-1]]
    return np.stack([np.interp(times, ticks, y) for y in track.T], axis=1).astype("f")


class DummyPolicy:
    def __init__(self, config):
        self.sides = base.ARMS if config.policy_type == "dual_arm" else base.ARMS[1:]
        self.reset()

    def reset(self):
        self.task = None
        self.cursor = 0
        self.finished_at = None
        self.path = None

    def enable_normalized(self):
        self.normalized = True

    def get_action(self, obs):
        if self.path is None:
            t = self.task = base.PROMPTS[obs["prompt"]]
            self.poses, _ = base.grasp_input(
                obs["images"]["front"], "R" if t == "lift" else "RG", t
            )
            self.features = features(t, self.poses)
            initial = np.concatenate([obs["state"][s] for s in self.sides])
            q = predict(t, self.features, initial)
            # Demonstration labels already use native Normalized units. The
            # console retains its calibrated joint limits and all safety checks.
            # Dataset action domain only. No assumption about local encoder spans.
            q = np.clip(q, np.tile([-100.0] * 5 + [0.0], len(self.sides)), 100.0)
            self.path = resample(q, initial, weights()["steps"][TASKS.index(t)])
        if self.cursor == len(self.path):
            return self.path[-1].copy()
        action = self.path[self.cursor].copy()
        self.cursor += 1
        if self.cursor == len(self.path):
            self.finished_at = self.cursor
        return action
