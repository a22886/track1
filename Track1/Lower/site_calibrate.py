"""Operator-selected v2 Normalized commissioning test. No grasping.

Stack tests the right pan. Sort tests left, then right. Check readiness
only inspects the scene. Run policy requests a 30-degree pan and return.
Clear the swept volume on both sides, including the fingers near the desk.
Do not run unattended. This file never writes motor calibration or opens a bus.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np


def _load_camera():
    spec = importlib.util.spec_from_file_location(
        __name__ + "_camera", Path(__file__).with_name("policy_camera.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module


camera = _load_camera()
DummyPolicyConfig = camera.DummyPolicyConfig

# Each command is generated only after the next observation. No action queue.
AMP_DEG = 30.0
DIRECTION = {"left_arm": -1.0, "right_arm": 1.0}
SETTLE = 12
RAMP = 132
REST = 24
LENGTH = SETTLE + 2 * (RAMP + REST)
# Ramp up and down over twelve samples, max 0.25 degree per v2 tick.
_k = np.arange(RAMP)
_speed = np.minimum(1.0, np.minimum(_k + 0.5, RAMP - _k - 0.5) / 12.0)
_angle = AMP_DEG * np.cumsum(_speed) / _speed.sum()


def pulse(tick):
    t = tick - SETTLE
    if t < 0:
        return 0.0
    if t < RAMP:
        return float(_angle[t])
    t -= RAMP + REST
    if t < 0:
        return AMP_DEG
    if t < RAMP:
        return AMP_DEG - float(_angle[t])
    return 0.0


class DummyPolicy:
    def __init__(self, config):
        self.sides = (
            ("left_arm", "right_arm")
            if config.policy_type == "dual_arm"
            else ("right_arm",)
        )
        self.reset()

    def reset(self):
        self.normalized = False
        self.scales = {}
        self.start = None
        self.failed = False
        self.done = False
        self.index = 0
        self.tick = 0

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = {s: np.asarray(scales[s], float).copy() for s in self.sides}

    def _write(self):
        if self.file is None:
            return
        try:
            camera.save_json(self.file, self.report)
        except OSError as e:
            print("Probe log unavailable, using terminal output:", e, flush=True)
            self.file = None

    def _begin(self, obs, state):
        task = camera.base.PROMPTS[obs["prompt"]]
        if not self.normalized or task not in ("stack", "sort") or not self.scales:
            raise ValueError(
                "Select Normalized and Stack (right) or Sort (both) for the 30 degree test. Lift has no v2 scale."
            )
        scales = np.asarray([self.scales[k] for k in self.sides])
        if (
            scales.shape != state.shape
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
        ):
            raise ValueError("Invalid v2 scaling. No test started.")
        self.scale = scales
        self.start = state.copy()
        pan = state[:, 0]
        end = (
            pan + AMP_DEG * np.array([DIRECTION[k] for k in self.sides]) / scales[:, 0]
        )
        if (
            not np.isfinite(state).all()
            or np.any(np.abs(end) > 100)
            or np.any(np.abs(end * scales[:, 0]) > 110)
            or np.any(np.abs(state) > 100.001)
            or np.any(state[:, 5] < 0)
        ):
            raise ValueError("Probe would exceed the calibrated range.")
        try:
            self.file = camera.report_dir() / (task + "-probe.json")
        except OSError:
            self.file = None
        self.report = dict(
            task=task,
            time=time.time(),
            phase="preview",
            joint="shoulder_pan",
            requested_deg={k: DIRECTION[k] * AMP_DEG for k in self.sides},
            arms={},
            samples=[],
        )
        self._write()
        # The visual preview is independent of the pan command; a failed
        # localization can never be used to compute a motion.
        try:
            _, info = camera.register(obs["images"]["front"])
            self.report["camera"] = info
        except (ValueError, KeyError, camera.cv2.error) as e:
            self.report["camera_error"] = str(e)
            print("Front grid unavailable. Joint test only:", e, flush=True)
        self._write()
        print(
            "TEST ONLY: clear the tabletop. Run pans 30 deg and returns. Log:",
            self.file or "terminal only",
            flush=True,
        )

    def _abort(self, reason):
        self.failed = True
        self.report.update(phase="stopped", reason=reason)
        self._write()
        raise ValueError("Pan test stopped: " + reason)

    def _summarize(self, side):
        rows = [r for r in self.report["samples"] if r["arm"] == side]
        deg = np.array([r["observed_deg"] for r in rows])
        baseline = float(np.median(deg[:SETTLE]))
        plateau = float(np.median(deg[SETTLE + RAMP + REST - 8 : SETTLE + RAMP + REST]))
        returned = float(np.median(deg[-8:]))
        travel = plateau - baseline
        ret = returned - baseline
        scale = float(self.scale[self.index, 0])
        requested = AMP_DEG * DIRECTION[side]
        # Indicative response from encoder readback only. Never apply the
        # estimate as a motor bias or change the follower's saved calibration.
        stats = dict(
            v2_degrees_per_unit=scale,
            requested_native_delta=requested / scale,
            measured_deg=round(travel, 3),
            return_error_deg=round(ret, 3),
            response_ratio=round(travel / requested, 4),
            baseline_jitter_deg=round(float(np.ptp(deg[:SETTLE])), 3),
        )
        self.report["arms"][side] = stats
        print(
            f"{side} requested {requested:+.2f} deg, read back {travel:+.3f} deg, return error {ret:+.3f} deg",
            flush=True,
        )
        # Report the actual result without a pass/fail tolerance on travel.
        self._write()

    def get_action(self, observation):
        if self.failed:
            raise ValueError("Reset the probe after an error.")
        state = np.stack([observation["state"][s] for s in self.sides]).astype(float)
        if self.start is None:
            self._begin(observation, state)
        if self.done:
            return self.start.ravel().copy()
        if self.tick == LENGTH:
            self._summarize(self.sides[self.index])
            self.index += 1
            self.tick = 0
            if self.index == len(self.sides):
                self.report.update(phase="finished", finished=time.time())
                self._write()
                self.done = True
                return self.start.ravel().copy()
        side = self.sides[self.index]
        delta = (state - self.start) * self.scale
        sign = DIRECTION[side]
        prior = np.zeros(len(self.sides))
        prior[self.index] = sign * pulse(self.tick - 1)
        # Test-only envelope. Stop requesting new targets when a joint
        # stalls, reverses or moves unexpectedly. Never extrapolate a bias.
        if (
            not np.isfinite(delta).all()
            or np.max(np.abs(delta[:, 0] - prior)) > 5.0
            or np.max(np.abs(delta[:, 1:5])) > 3.5
            or not -1.5 <= sign * delta[self.index, 0] <= AMP_DEG + 1.5
            or any(
                abs(delta[i, 0]) > 2 for i in range(len(self.sides)) if i != self.index
            )
        ):
            self.report["last_observed_delta_deg"] = (
                np.round(delta[:, :5], 3).tolist() if np.isfinite(delta).all() else None
            )
            self._abort(
                "unexpected motion or tracking loss. Review "
                + (str(self.file) if self.file else "the console")
            )
        target = self.start.copy()
        amount = sign * pulse(self.tick)
        target[self.index, 0] += amount / self.scale[self.index, 0]
        self.report["samples"].append(
            dict(
                arm=side,
                tick=self.tick,
                requested_deg=round(amount, 3),
                observed_deg=round(float(delta[self.index, 0]), 4),
                requested_native=round(float(target[self.index, 0]), 5),
                observed_native=round(float(state[self.index, 0]), 5),
            )
        )
        if self.tick == 1:
            self.report["phase"] = "running"
        if self.tick in (1, SETTLE + RAMP, SETTLE + RAMP + REST, LENGTH - 1):
            self._write()
        self.tick += 1
        return target.ravel()
