"""Online task-space Q control. There is no whole-transfer trajectory here."""

from collections import deque

import numpy as np

from . import motor, skill_q
from .photo import wrap


class Skill:
    def __init__(self, move, home, limits, path, hue):
        self.path = path
        self.m = move
        self.arm = move["arm"]
        self.hue = hue
        self.section = slice(6 * self.arm, 6 * self.arm + 6)
        self.home = home.copy()
        self.h = home[self.section].astype(float)
        self.bounds = limits[self.arm]
        self.src = np.array(move["src"])
        self.dst = np.array(move["dst"])
        self.yaw = wrap(self.src[3])
        self.turn = move.get("mark_turn")
        if self.turn is None:
            self.turn = wrap(self.dst[3] - self.yaw)
        else:
            # The square has four equivalent grasp normals.
            normals = self.yaw + 90 * np.arange(-2, 3)
            self.yaw = normals[
                np.argmin(np.maximum(abs(normals), abs(normals + self.turn)))
            ]
        self.a = self.src[:2] / 1000 + motor.offset(-0.019, self.yaw)
        self.b = self.dst[:2] / 1000 + motor.offset(-0.009, self.yaw + self.turn)
        self.floor = np.array([0.110 + 0.03 * self.src[2], 0.112 + 0.03 * self.dst[2]])
        self.high = 0.192 if max(self.src[2], self.dst[2]) >= 2 else 0.182
        self.clearance = int(max(self.src[2], self.dst[2]) >= 1)
        self.axis = np.array([0, 0, 4, 2], int)
        self.contact = 0
        self.last = self.h.copy()
        self.queue = deque()
        self.ticks = 0
        self.trace = []
        self.scale, self.offset = motor.mapping(self.arm)

    def wrist_required(self):
        return not self.queue and self.axis[3] == 0 and self.axis[0] == 5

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
        # The calibrated parked posture folds the wrist below the working
        # plane. Nonlinear base coordinates provide clearance near the stand.
        f = motor.smooth(deploy)
        cmd = self.h + f[:, None] * (target - self.h)
        cmd[:, 0] = self.h[0] + motor.smooth((deploy - 0.27) / 0.73) * (
            target[:, 0] - self.h[0]
        )
        cmd[:, 3] -= 29 * np.sin(np.pi * f)
        bounded = np.clip(cmd, *self.bounds)
        if not np.isfinite(cmd).all() or np.max(abs(bounded - cmd)) > 6:
            raise ValueError("RL joint target exceeds calibrated range")
        if np.any(
            (np.max(abs(bounded - cmd), 1) > 1) & (lift < 0.16) & (deploy > 0.98)
        ):
            raise ValueError("RL contact pose outside joint limits")
        return bounded

    def interpolate(self, index, goal):
        if index == 8:
            return [self.last.copy()] * 4
        # A single short servo interval, never the rest of the skill.
        n = (8, 8, 8, 9)[index // 2]
        alpha = np.arange(1, n + 1) / n
        segment = self.joint_map(self.axis + alpha[:, None] * (goal - self.axis))
        rows = []
        prev = self.last
        for row in segment:
            k = max(1, int(np.ceil(np.max(abs(row - prev) / [3.5, 6, 6, 3.5, 3, 5]))))
            rows.extend(prev + (row - prev) * (i / k) for i in range(1, k + 1))
            prev = row
        return rows

    def step(self, q, obs):
        if not self.queue:
            if len(self.trace) >= 95 or self.ticks >= 530:
                raise ValueError("Lower policy exceeded control budget")
            # Read the arm and jaw after each short command. Contact is
            # measured, never taken from a planned tick or from cube truth.
            measured = q[self.section]
            # Compare encoder feedback to the predicted servo response. The
            # normalized drive setpoint includes a calibrated static bias.
            r = self.last * self.scale + self.offset
            a, b = r[1], r[1] + r[2]
            basis = np.array([1, np.sin(b), np.cos(b) - 1, np.sin(a), np.cos(a) - 1])
            expected = self.last + np.clip(motor.W["servo"] @ basis, -6, 6)
            diff = abs(measured - expected)
            gap = float(diff[:5].max())
            rad = float(measured[5] * self.scale[-1] + self.offset[-1])
            lag = gap > 2.6 or (self.axis[2] == 0 and gap > 0.85)
            if self.axis[0] == 5 and self.axis[3] > 0 and diff[5] > 1.35:
                lag = True
            grip = None
            if self.wrist_required():
                if rad > 0.32:
                    lag = True
                else:
                    grip = motor.check_grip(obs, self.m, self.hue)
                    self.contact = 1
            elif self.contact == 1 and self.axis[3] > 0 and rad > 0.30:
                self.contact = 2
            state = [*self.axis.tolist(), self.contact, self.clearance, int(lag)]
            index, values = skill_q.select(state, self.path)
            self.trace.append(
                dict(
                    tick=self.ticks,
                    state=state,
                    cmd=skill_q.NAMES[index],
                    q=values.round(5).tolist(),
                    error=round(gap, 4),
                    jaw=round(rad, 4),
                    grip=grip,
                )
            )
            if index == 9:
                if self.contact != 2 or self.axis[0] != 0 or gap > 3.0:
                    raise ValueError("Premature lower DONE")
                return None
            goal = self.axis + skill_q.DELTA[index]
            if (goal < 0).any() or (goal >= skill_q.SHAPE[:4]).any():
                raise ValueError("Lower motion outside workspace")
            self.queue.extend(self.interpolate(index, goal))
            self.axis = goal
        self.last = self.queue.popleft()
        self.ticks += 1
        y = self.home.copy()
        y[self.section] = self.last
        return y
