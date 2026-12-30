"""Vectorized task dynamics. Only called AFTER a policy samples an action."""

import numpy as np
import torch as t

from RestoreKit.actor_input import (
    PARK,
    PIXELS,
    PLACE,
    RELEASE,
    STOP,
    dist,
    encode,
    reach_bits,
)


def scenes(n, count, seed, train=False):
    """No teacher, success filter, plans, or action labels in the reset set."""
    r = np.random.default_rng(seed)
    # Variable numbers and arrangements in each workspace.
    sides = np.broadcast_to(np.arange(n) < n // 2, (count, n)).copy()
    sides[: count // 2] = r.random((count // 2, n)) < 0.5
    if n > 3:
        sides[: count // 2, :2] = [False, True]

    def sample():
        x = np.zeros((count, n, 4), "f")
        for j in range(n):
            left = np.ones(count, bool)
            for _ in range(150):
                k = np.where(left)[0]
                if not len(k):
                    break
                p = r.uniform([131, -65], [258, 158], (len(k), 2))
                p[:, 1] = np.where(sides[k, j], 300 - p[:, 1], p[:, 1])
                ok = reach_bits(p)[np.arange(len(k)), (~sides[k, j]).astype(int)]
                ok &= np.all(dist(p[:, None], x[k, :j]) > 72**2, 1)
                x[k[ok], j, :2] = p[ok]
                left[k[ok]] = False
            if left.any():
                x[left, j] = x[left, 0]
                x[left, j, 2] = 1 + x[left, :, 2].max(1)
        return x

    a, b = sample(), sample()
    ix = np.arange(count)

    def stack(x, rate):
        for j in range(1, n):
            i = r.integers(0, j, count)
            valid = (sides[ix, i] == sides[:, j]) & (x[ix, i, 2] < 2)
            valid &= np.all(
                (dist(x[ix, i, None], x) > 100) | (x[:, :, 2] <= x[ix, i, None, 2]), 1
            )
            k = ix[valid & (r.random(count) < rate)]
            x[k, j, :] = x[k, i[k], :]
            x[k, j, 2] += 1

    stack(a, 0.27)
    stack(b, 0.54)
    # Mix in exact permutations, occupied goals, in-place rotations, and
    # partial completions to give short episodes at every curriculum level.
    k = ix[::7]
    a[k] = b[k]
    a[k, 0], a[k, 1] = b[k, 1], b[k, 0]
    k = ix[1::7]
    a[k] = b[k]
    k = ix[2::7]
    a[k] = b[k]
    k = ix[3::7]
    b[k] = a[k]
    b[k, 0, :2] += r.uniform(-18, 18, (len(k), 2))
    # A small fraction of genuine cross-arm tasks.
    k = ix[4::11]
    a[k] = a[k, ::-1]
    a[:, :, 3] = r.uniform(-42, 42, (count, n))
    a[1::7, :, 3] = 0
    a[2::7, 1:, 3] = 0
    a[3::7, :, 3] = 0
    # Some trajectories start with a visible quarter-turn difference.
    a[5::7, :, 3] += 90
    # Short tasks with an existing base. Coordinates are sampled independently,
    # with no action data. These scenes increase the frequency of stacked goals.
    if train:
        lim = count // 2 if n == 2 else count // 3
        k = ix[:lim]
        vals = r.uniform([151, -46], [229, 35], (len(k), 2))
        other = vals.copy()
        other[:, 1] += r.uniform(76, 103, len(k))
        if n > 2:
            a[k, 2:] = b[k, 2:]
        side = r.random(len(k)) < 0.5
        for layout in (vals, other):
            layout[side, 1] = 300 - layout[side, 1]
        a[k, 0, :2] = b[k, 0, :2] = b[k, 1, :2] = vals
        a[k, 1, :2] = other
        b[k, 0, 2] = a[k, 0, 2] = a[k, 1, 2] = 0
        b[k, 1, 2] = 1
        a[k, 0, 3] = 0
        if n > 2:
            # Reject intersections introduced by mixing independent columns.
            good = np.all(
                (dist(a[k, 2:], vals[:, None]) > 71**2)
                & (dist(a[k, 2:], other[:, None]) > 71**2),
                1,
            )
            a[k[~good]] = a[lim : lim * 2][~good]
            b[k[~good]] = b[lim : lim * 2][~good]
    pad = np.zeros((count, 2, 6, 4), "f")
    pad[:, :, :, 2] = -1
    order = r.random((count, n)).argsort(1)
    pad[:, :, :n] = np.stack([x[ix[:, None], order] for x in (a, b)], 1)
    return t.from_numpy(pad)


class World:
    def __init__(self, b, bank, horizon=38):
        self.visibility = None
        self.horizon = horizon
        self.bank = bank
        self.b = b
        self.dev = bank.device
        self.i = t.arange(b, device=self.dev)
        self.ids = t.arange(6, device=self.dev)[None, :]
        self.grid = t.as_tensor(PIXELS, device=self.dev)
        self.reset()

    def reset(self):
        self.s, self.g = self.fresh().unbind(1)
        self.h, self.arm, self.aim = [t.full_like(self.i, -1) for _ in range(3)]
        self.dst = t.zeros_like(self.s[:, 0])
        self.tick = self.i * 0

    def fresh(self):
        return self.bank[t.randint(len(self.bank), (self.b,), device=self.dev)]

    def obs(self):
        return encode(
            self.s, self.g, self.h, self.arm, self.aim, self.grid, self.ids, t
        )

    def step(self, act, pix):
        s, g, h, arm, aim = self.s, self.g, self.h, self.arm, self.aim
        ix = self.i
        ids = self.ids
        j = act % 6
        top = s[ix, j]
        held = h.clip(0, 5)
        src = s[ix, held]
        goal = g[ix, held]
        real = s[:, :, 2] >= 0

        def matched(x, y):
            return (dist(x, y) < 36) & (x[..., 2] == y[..., 2]) & (x[..., 3].abs() <= 8)

        done = ((~real) | matched(s, g)).all(1)
        free = (
            (dist(s, top[:, None, :]) > 12**2) | (s[:, :, 2] <= top[:, None, 2])
        ).all(1)
        pick = (act < 12) & (h < 0) & (top[:, 2] >= 0) & free
        pick &= reach_bits(top, t)[ix, (act // 6).clip(0, 1)]
        stop = (act == STOP) & done & (h < 0)
        release = (act == RELEASE) & (aim >= 0) & (h >= 0)
        stack = (act >= 12) & (act < 18)
        togoal = act == PLACE
        park = act == PARK
        xy = t.where(
            stack[:, None],
            top[:, :2],
            t.where(park[:, None], self.grid[pix], goal[:, :2]),
        )
        z = t.where(stack, top[:, 2] + 1, 0.0)
        new = t.cat((xy, z[:, None], t.zeros_like(z[:, None])), 1)
        support = stack[:, None] & (dist(s, top[:, None]) < 12**2)
        space = (
            (dist(s, xy[:, None]) >= 69**2) | support | (~real) | (ids == h[:, None])
        ).all(1)
        ok = reach_bits(xy, t)[ix, arm.clip(0, 1)] & space
        aim_now = (
            (h >= 0)
            & (aim < 0)
            & ok
            & (
                (stack & free & (top[:, 2] >= 0) & (top[:, 2] < 2) & (j != h))
                | togoal
                | park
            )
        )
        valid = pick | stop | release | aim_now
        delta = matched(self.dst, goal).float() - matched(src, goal).float()
        reward = (
            t.where(valid, -0.035, -0.55) + release * (2.5 * delta - 0.08) + stop * 3.0
        )
        # Optional sensor feedback from rendered frames. No change to logits,
        # action availability or transition proposals. An unobserved release
        # ends the episode as it would with the file adapter.
        lost = t.zeros_like(stop)
        if self.visibility is not None:
            lost = release & (aim == PARK) & self.blind
            reward = reward - 3 * lost
            self.blind = t.where(
                aim_now,
                t.rand(self.b, device=self.dev) >= self.visibility[pix],
                self.blind,
            )
        self.tick = self.tick + 1
        end = (self.tick >= self.horizon) | stop | lost
        self.tick = t.where(end, 0, self.tick)
        self.h = t.where(end | release, -1, t.where(pick, j, h))
        self.arm = t.where(end | release, -1, t.where(pick, act // 6, arm))
        self.aim = t.where(end | release, -1, t.where(aim_now, act, aim))
        moved = t.where(
            (release[:, None] & (ids == h[:, None]))[:, :, None], self.dst[:, None], s
        )
        self.dst = t.where(aim_now[:, None], new, self.dst)
        fresh = self.fresh()
        self.s = t.where(end[:, None, None], fresh[:, 0], moved)
        self.g = t.where(end[:, None, None], fresh[:, 1], g)
        return reward, end, stop, valid, release
