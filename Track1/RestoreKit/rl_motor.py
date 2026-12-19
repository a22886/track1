"""Online task-space Q control. There is no whole-transfer trajectory here."""

from collections import deque

import numpy as np

from . import motor
from .photo import wrap
from ..layout import BLOCK_MM


RATE = np.array([3.5, 6, 6, 3.5, 3, 5])
START_FRAMES = 8


class Skill:
    def __init__(self, move, home, limits, path):
        self.path = path
        self.m = move
        self.arm = move["arm"]
        self.section = slice(6 * self.arm, 6 * self.arm + 6)
        self.home = home.copy()
        self.h = home[self.section].astype(float)
        self.bounds = limits[self.arm]
        self.src = np.array(move["src"])
        self.dst = np.array(move["dst"])
        self.yaw = wrap(self.src[3])
        self.turn = wrap(self.dst[3] - self.yaw)
        self.a = self.src[:2] / 1000 + motor.offset(-0.019, self.yaw)
        self.b = self.dst[:2] / 1000 + motor.offset(-0.009, self.yaw + self.turn)
        self.floor = np.array(
            [
                0.110 + BLOCK_MM / 1000 * self.src[2],
                0.115 + BLOCK_MM / 1000 * self.dst[2],
            ]
        )
        self.correction = np.zeros(3)
        self.trimmed = set()
        self.is_sort = False
        self.closed, self.open = motor.command(
            np.array([[0.0] * 5 + [0.045], [0.0] * 5 + [0.73]]), self.arm
        )[:, 5]
        self.high = 0.192 if max(self.src[2], self.dst[2]) >= 2 else 0.182
        self.clearance = int(max(self.src[2], self.dst[2]) >= 1)
        self.axis = np.array([0, 0, 4, 2], int)
        self.phase = 0
        self.last = self.h.copy()
        self.queue = deque()
        self.ticks = 0
        self.trace = []

    def joint_map(self, coords):
        # Calibrated coordinates shared by all actions. Inputs may change in
        # either direction. The stored kinematic regressor is independent of Q.
        deploy, u, lift, jaw = (coords / np.array([5, 6, 4, 2])).T
        z = self.floor[0] + u * (self.floor[1] - self.floor[0])
        z += lift * (self.high - z)
        q = motor.joints(self.a + (self.b - self.a) * u[:, None], z, self.arm)
        q[:, 4] += np.deg2rad(self.yaw + u * self.turn)
        q[:, 5] = 0.045 + 0.685 * jaw
        target = motor.command(q, self.arm)
        target[:, 1:4] += self.correction
        # The calibrated parked posture folds the wrist below the working
        # plane. Nonlinear base coordinates provide clearance near the stand.
        f = motor.smooth(deploy)
        cmd = self.h + f[:, None] * (target - self.h)
        cmd[:, 0] = self.h[0] + motor.smooth((deploy - 0.27) / 0.73) * (
            target[:, 0] - self.h[0]
        )
        cmd[:, 3] -= 29 * np.sin(np.pi * f)
        bounded = np.clip(cmd, *self.bounds)
        # A free-space wrist pose can saturate at the v2 limit. Interpolate
        # to the bounded pose and use that same endpoint on the next step.
        if not np.isfinite(cmd).all():
            raise ValueError("Nonfinite joint target")
        return bounded

    def interpolate(self, index, goal):
        n = (8, 8, 8, 9)[index // 2]
        if self.m["on"] and index == 0 and goal[0] == 5:
            alpha = 1.0 - np.linspace(1, 0, 17)[1:] ** 3
        else:
            alpha = np.arange(1, n + 1) / n
        segment = self.joint_map(self.axis + alpha[:, None] * (goal - self.axis))
        path = np.vstack([self.last, segment])
        if self.ticks == 0:
            # Resample the initial curve by distance to avoid sub-tick starts.
            distance = np.max(np.abs(np.diff(path[:, :5], axis=0)), axis=1)
            t = np.r_[0, np.cumsum(distance)]
            if t[-1] > 0:
                # Give every task the same gentle start, including the
                # longer first Sort segment. Keep the endpoint unchanged.
                start = min(t[-1], 0.55 * START_FRAMES)
                grid = np.linspace(0, start, START_FRAMES + 1)
                rest = int(np.ceil((t[-1] - start) / 2))
                if rest:
                    grid = np.r_[grid, np.linspace(start, t[-1], rest + 1)[1:]]
                path = np.stack([np.interp(grid, t, col) for col in path.T], axis=1)
        rows = []
        for start, end in zip(path, path[1:]):
            count = max(1, int(np.ceil(np.max(abs(end - start) / RATE))))
            rows.extend(
                start + (end - start) * (j / count) for j in range(1, count + 1)
            )
        return rows

    def step(self, measured, images):
        from . import skill_q

        if not self.queue:
            if self.axis[3] == 0 and self.phase == 0:
                self.phase = 1
            elif self.phase == 1 and self.axis[3] > 0:
                self.phase = 2
            state = [*self.axis.tolist(), self.phase, self.clearance]
            index, _ = skill_q.select(state, self.path)
            if (
                self.m["on"]
                and index == 5
                and self.axis[2] == 1
                and self.phase not in self.trimmed
            ):
                self.correction = np.clip(self.last[1:4] - measured[1:4], -4, 4)
                self.trimmed.add(self.phase)
            self.trace.append(
                dict(tick=self.ticks, state=state, cmd=skill_q.NAMES[index])
            )
            if index == 9:
                return None
            goal = self.axis + skill_q.DELTA[index]
            if (goal < 0).any() or (goal >= skill_q.SHAPE[:4]).any():
                raise ValueError("Lower motion outside workspace")
            rows = self.interpolate(index, goal)
            self.queue.extend(rows)
            if self.m["on"] and self.axis[2] == 2 and goal[2] == 1:
                self.queue.extend([rows[-1]] * 12)
            self.axis = goal
        self.last = self.queue.popleft()
        self.ticks += 1
        return self.last.copy()
