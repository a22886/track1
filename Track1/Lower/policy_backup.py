"""v2 entry for supervised poses and deterministic, feedback-paced transfers.

Uses the shared vision, joint and Sort regressors. No Q inference, policy
checkpoint, new device driver or direct motor access is required here.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path
import numpy as np


def _shared():
    # The console imports an arbitrary file, without a package or sys.path entry.
    path = Path(__file__).resolve().with_name("dummy_eval.py")
    name = "_track1_shared_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


core = _shared()
DummyPolicyConfig = core.DummyPolicyConfig


def _stages(task, arm):
    # Name, (extension, transfer, height, aperture), samples, dwell.
    yield "reach", (5, 0, 4, 2), 57, 2
    yield "approach", (5, 0, 1, 2), 24, 0
    yield "pick", (5, 0, 0, 2), 9, 3
    yield "close", (5, 0, 0, 0), 20, 4
    yield "raise", (5, 0, 4, 0), 34, 2
    if task == "lift":
        return
    yield "carry", (5, 6, 4, 0), 52, 2
    yield "lower", (5, 6, 1, 0), 24, 0
    yield "place", (5, 6, 0, 0), 10, 3
    yield "release", (5, 6, 0, 2), 20, 3
    yield "clear", (5, 6, 4, 2), 32, 0
    if task == "sort" and arm == 0:
        yield "park", (0, 6, 4, 2), 52, 2


def _segment(sk, goal, count):
    # Re-evaluate the next segment at each landmark, using the latest
    # measured approach correction and the current image-derived pickup.
    path = sk.joint_map(np.linspace(sk.axis, goal, count + 1)[1:])
    path = np.vstack([sk.last, path])
    if sk.ticks == 0:
        length = np.r_[0, np.cumsum(abs(np.diff(path[:, :5], axis=0)).max(1))]
        start = min(length[-1], 4.4)
        t = np.r_[
            np.linspace(0, start, 9), np.linspace(start, length[-1], count - 7)[1:]
        ]
        path = np.column_stack([np.interp(t, length, joint) for joint in path.T])
    steps = np.maximum(
        1, np.ceil((abs(np.diff(path, axis=0)) / core.RATE).max(1)).astype(int)
    )
    for a, b, n in zip(path, path[1:], steps):
        for j in range(1, n + 1):
            yield a + (b - a) * (j / n)


class DummyPolicy(core.DummyPolicy):
    def begin(self, q, front):
        super().begin(q, front)
        self.routes = [list(_stages(self.task, sk.arm)) for sk in self.skills]

    def advance(self, q, images):
        sk = self.current
        g = sk.guard
        g.observe(q[sk.section] if self.dual else q)
        if sk.ticks >= core.rl_motor.START_FRAMES and not g.started:
            if not g.progress(sk.last[:5] - sk.h[:5]):
                g.pause(sk.arm, sk.last, "no sustained startup motion")
                return self.last.copy()
            g.started = True
            g.resume()
        if not sk.queue:
            route = self.routes[self.active]
            previous = sk.trace[-1]["cmd"] if sk.trace else None
            if previous in ("close", "raise"):
                if not g.check_jaw(sk, images):
                    g.pause(sk.arm, sk.last, "gripper did not close")
                    return self.last.copy()
                sk.phase = 1
                if previous == "raise":
                    self.grasps[sk.m["color"]] = g.grip
            if previous == "release":
                sk.phase = 2
            if not route:
                self.active += 1
                return self.last.copy()
            name, goal, n, dwell = route[0]
            if self.task == "stack" and name in ("pick", "place"):
                correction = g.trim(sk.last, sk.phase)
                if correction is None:
                    g.pause(sk.arm, sk.last, "waiting for stable feedback")
                    return self.last.copy()
                sk.correction = correction
                g.resume()
            route.pop(0)
            sk.trace.append(dict(tick=sk.ticks, cmd=name))
            sk.queue.extend(_segment(sk, goal, n))
            sk.axis = np.array(goal)
            sk.queue.extend([sk.queue[-1]] * dwell)
        if g.started and g.ahead(sk.last, sk.queue[0], core.RATE):
            g.pause(sk.arm, sk.last, "waiting for joint feedback")
            return self.last.copy()
        g.resume()
        sk.ticks += 1
        sk.last = sk.queue.popleft()
        y = self.last.copy()
        y[sk.section if self.dual else slice(None)] = sk.last
        return y
