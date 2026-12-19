"""Task-specific entries for the unmodified v2 Normalized adapter.

10 runs a separate empty-table encoder probe. The other entries never probe,
change the console calibration, or wait for a measured position.
"""

import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    __name__ + "_camera", Path(__file__).with_name("policy_camera.py")
)
camera = importlib.util.module_from_spec(spec)
spec.loader.exec_module(camera)
DummyPolicyConfig = camera.DummyPolicyConfig

SIDES = ("left_arm", "right_arm")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LIMITS = np.array([[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163]], float)
MAX_TRIM = 1.0  # degrees, only for a repeatable error in the tested direction
MAX_AGE = 12 * 3600
# v2's command-line simulation and live runs must never share a profile.
MODE = (
    "simulation"
    if any("--simulate".startswith(a) and a.startswith("--sim") for a in sys.argv)
    else "live"
)


def local_reports(create=True):
    # This is a shared workstation. Keep even the previews inside this project.
    path = Path(__file__).resolve().parents[2] / "outputs" / "track1_site"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# camera is private to this entry, never the console's camera module.
camera.report_dir = local_reports


def profile_path():
    return local_reports(False) / f"joint-response-{MODE}.json"


def stroke(side):
    sign = -1 if side == "left_arm" else 1
    return np.array([30 * sign, 30, -38, -24, 30 * sign], float)


def sweep(side):
    """Relative angles. Lift first, sweep out, retrace, then lower."""
    zero = np.zeros(5)
    raised = np.array([0, 0, -8, 0, 0], float)
    end = stroke(side)
    half = (raised + end) / 2
    path = []
    windows = {}
    last = zero
    for name, goal, n, rest in [
        ("start", zero, 0, 12),
        ("raise", raised, 32, 0),
        ("out", half, 56, 16),
        ("peak", end, 56, 24),
        ("back", half, 56, 16),
        ("lower", raised, 56, 0),
        ("return", zero, 32, 20),
    ]:
        if n:
            t = np.arange(n) + 0.5
            weights = np.minimum(1, np.minimum(t, n - t) / 5).cumsum()
            path.extend(last + (goal - last) * (weights / weights[-1])[:, None])
        if rest:
            path.extend([goal] * rest)
            windows[name] = slice(len(path) - 8, len(path))
        last = goal
    return np.array(path), windows


def estimate(side, measured):
    """Median plateau displacements in degrees, relative to the first read."""
    a = np.array(
        [measured[k] for k in ("start", "out", "peak", "back", "return")], float
    )
    if a.shape != (5, 5) or not np.isfinite(a).all() or np.max(abs(a)) > 100:
        raise ValueError("invalid samples")
    start, out, peak, back, home = a - a[0]
    end = stroke(side)
    mid = (end + np.array([0, 0, -8, 0, 0])) / 2
    gain = peak / end
    # Reject uncertain measurements per joint, never block the task.
    valid = (
        (abs(home) < 0.45)
        & (abs(out - back) < 0.5)
        & (abs((out + back) * 0.5 - mid * gain) < 0.5)
        & (abs(end - peak) > 0.25)
        & (abs(gain - 1) < 0.06)
    )
    return np.where(
        valid, np.clip(end / np.maximum(gain, 0.9) - end, -MAX_TRIM, MAX_TRIM), 0.0
    )


class CalibrateOnce:
    """Choose Sort, Normalized. Use only on a clear, supervised workbench."""

    def __init__(self, config):
        self.reset()

    def reset(self):
        self.normalized = False
        self.scales = {}
        self.tick = 0
        self.finished = False

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = scales

    def _begin(self, obs):
        if not self.normalized or camera.base.PROMPTS.get(obs["prompt"]) != "sort":
            raise ValueError(
                "For 10_Calibrate_Once select Sort + Normalized. Clear both arms and table."
            )
        self.scale = np.array([self.scales[s][:5] for s in SIDES], float)
        self.home = np.array([obs["state"][s] for s in SIDES], float)
        if (
            not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
            or not np.isfinite(self.home).all()
        ):
            raise ValueError("Invalid v2 readings.")
        left, self.windows = sweep(SIDES[0])
        right, _ = sweep(SIDES[1])
        self.length = len(left)
        self.plan = np.zeros((2 * self.length, 2, 5))
        self.plan[: self.length, 0] = left
        self.plan[self.length :, 1] = right
        self.measured = np.empty_like(self.plan)
        target = self.home[:, :5] + self.plan / self.scale
        deg = target * self.scale
        if (
            np.any(abs(target) > 100)
            or np.any(deg < LIMITS[:, 0])
            or np.any(deg > LIMITS[:, 1])
        ):
            raise ValueError(
                "Probe outside v2 limits. Reset both arms before calibration."
            )
        self.report = dict(
            version=1,
            mode=MODE,
            host=platform.node(),
            joints=JOINTS,
            status="running",
            arms={},
        )
        self.file = profile_path()
        print(
            "10: Empty table only. Run moves left then right, then returns. File:",
            self.file,
            flush=True,
        )

    def _finish(self):
        for i, side in enumerate(SIDES):
            rows = self.measured[i * self.length : (i + 1) * self.length, i]
            medians = {
                k: np.median(rows[span], axis=0).tolist()
                for k, span in self.windows.items()
            }
            trim = estimate(side, medians)
            self.report["arms"][side] = dict(
                scale=self.scale[i].tolist(),
                requested_deg=stroke(side).tolist(),
                measured_deg=medians,
                correction_deg=trim.tolist(),
                start_native=self.home[i, :5].tolist(),
            )
            print(side, "peak correction (deg):", trim.round(3), flush=True)
        self.report.update(status="complete", time=time.time())
        self.finished = True
        try:
            camera.save_json(self.file, self.report)
        except (OSError, ValueError) as exc:
            print("10: results not saved, use Direct:", exc, flush=True)
        else:
            print("10: calibration saved", self.file, flush=True)

    def get_action(self, observation):
        if self.tick == 0:
            self._begin(observation)
        if self.finished:
            return self.home.ravel().copy()
        if self.tick == 1:
            # Readiness only asks for row zero. Invalidate old results before motion.
            # Do not move if the session cannot invalidate an old profile.
            local_reports()
            camera.save_json(self.file, self.report)
        if self.tick:
            state = np.array([observation["state"][s][:5] for s in SIDES], float)
            delta = (state - self.home[:, :5]) * self.scale
            if not np.isfinite(delta).all():
                raise ValueError("Invalid v2 readings.")
            self.measured[self.tick - 1] = delta
        if self.tick == len(self.plan):
            self._finish()
            return self.home.ravel().copy()
        action = self.home.copy()
        action[:, :5] += self.plan[self.tick] / self.scale
        self.tick += 1
        return action.ravel()


def read_profile(sides, scales):
    """Local session only. Recompute from measurements, not the displayed trim."""
    result = {}
    try:
        path = profile_path()
        if not path.is_file():
            print("Direct fallback: no joint profile", flush=True)
            return {}
        report = json.loads(path.read_text(encoding="utf-8"))
        if (
            report["version"] != 1
            or report["status"] != "complete"
            or report["mode"] != MODE
            or report["host"] != platform.node()
            or report["joints"] != list(JOINTS)
            or not 0 <= time.time() - float(report["time"]) <= MAX_AGE
        ):
            raise ValueError("incomplete, different host/mode or over 12h old")
        for s in sides:
            arm = report["arms"][s]
            scale = np.array(arm["scale"], float)
            if (
                scale.shape != (5,)
                or not np.isfinite(scale).all()
                or np.any(scale < 0.01)
                or np.any(scale > 1.80001)
                or not np.array_equal(arm["requested_deg"], stroke(s))
                or (s in scales and not np.allclose(scale, scales[s][:5], rtol=1e-6))
            ):
                raise ValueError("v2 joint scale or probe mismatch")
            trim = estimate(s, arm["measured_deg"])
            result[s] = (scale, trim)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        IndexError,
        RecursionError,
    ) as exc:
        print("Direct fallback (no usable joint profile):", exc, flush=True)
        return {}
    print(
        "Using",
        path,
        "correction deg:",
        {s: t.round(3).tolist() for s, (_, t) in result.items()},
        flush=True,
    )
    return result


def task_policy(task, calibrated):
    class Task(camera.DummyPolicy):
        def _prepare(self, obs):
            if camera.base.PROMPTS.get(obs["prompt"]) != task:
                raise ValueError(f"Select {task.title()} for this policy file.")
            super()._prepare(obs)
            self.origin = self.last.copy().reshape(-1, 6)
            self.profile = read_profile(self.sides, self.scales) if calibrated else {}

        def get_actions(self, observation):
            raw = super().get_actions(observation)
            if not self.profile:
                return raw
            # Work on a copy: neither the nominal route nor its final hold
            # accumulates corrections. The gripper is always passed through.
            result = raw.copy()
            rows = result.reshape(-1, len(self.sides), 6)
            for i, s in enumerate(self.sides):
                scale, trim = self.profile[s]
                if not np.any(trim):
                    continue
                joints = rows[:, i, :5]
                delta = (joints - self.origin[i, :5]) * scale
                fraction = np.clip(delta / stroke(s), 0, 1)
                adjustment = fraction * trim / scale
                low = np.maximum(-100, LIMITS[:, 0] / scale) + 1e-4
                high = np.minimum(100, LIMITS[:, 1] / scale) - 1e-4
                joints += np.clip(
                    adjustment,
                    np.minimum(low - joints, 0),
                    np.maximum(high - joints, 0),
                )
            return result

    return Task
