"""Observations shared by the vectorized learner and the NumPy deployment.
The actor sees all six slots and every pixel of the table, including occupied
and out-of-reach pixels. No legal-action mask, transition model or best move.
"""

import numpy as np

# The last action has an additional spatial output, in table coordinates (mm).
PLACE, RELEASE, STOP, PARK = range(18, 22)
PIXELS = np.array(
    [(x, y) for x in range(130, 261, 26) for y in range(-65, 391, 26)], "f"
)


def reach_bits(p, xp=np):
    x, y = p[..., 0], p[..., 1]

    def single(v):
        return (
            (x >= 120)
            & (x <= 270)
            & (y >= -98)
            & (y <= 422)
            & ((x - 58) ** 2 + v * v >= 100**2)
            & ((x - 48) ** 2 + v * v <= 220**2)
            & (abs(v) < 2.19 * (x - 58))
        )

    return xp.stack([single(y - 300), single(y)], -1)


def dist(a, b):
    d = a[..., :2] - b[..., :2]
    return d[..., 0] ** 2 + d[..., 1] ** 2


def encode(s, g, held, arm, aim, grid, ids, xp=np):
    """Positions are x, y, level, yaw error; absent slots have level -1."""

    def cat(xs):
        return xp.stack([v * 1.0 for v in xs], -1)

    def nearest(d):
        return xp.amin(d, -1)

    def cap(d):
        return d.clip(0, 1)

    def at(x):
        return (x * (ids == held[:, None])).sum(-1)

    h, z = s[:, :, 2], g[:, :, 2]
    exists = h >= 0
    taken = ids == held[:, None]
    other = (ids[:, None, :] != ids[:, :, None]) & exists[:, None, :]
    ss = dist(s[:, :, None, :], s[:, None, :, :]) + 1e6 * (~other)
    gg = dist(g[:, :, None, :], g[:, None, :, :]) + 1e6 * (~other)
    gs = dist(g[:, :, None, :], s[:, None, :, :]) + 1e6 * (~other)
    selfgap = dist(s, g)
    rs, rg = reach_bits(s, xp), reach_bits(g, xp)
    context = cat([held >= 0, arm == 0, arm == 1, aim >= 0])
    # Geometric channels only. The network learns what these distances mean.
    obj = cat(
        [
            exists,
            (s[:, :, 0] - 195) / 75,
            (s[:, :, 1] - 150) / 240,
            h,
            (g[:, :, 0] - 195) / 75,
            (g[:, :, 1] - 150) / 240,
            z,
            z - h,
            cap(selfgap / 90),
            cap(selfgap / 5000),
            cap(abs(s[:, :, 3]) / 12),
            rs[:, :, 0],
            rs[:, :, 1],
            rg[:, :, 0],
            rg[:, :, 1],
            taken,
            cap(nearest(ss) / 6400),
            cap(nearest(gg) / 6400),
            cap(nearest(gs) / 6400),
            cap(nearest(gs) / 225),
            cap(nearest(ss + 1e6 * (h[:, None, :] <= h[:, :, None])) / 400),
            cap(nearest(gg + 1e6 * (z[:, None, :] <= z[:, :, None])) / 400),
            cap((dist(s, ((g * taken[:, :, None]).sum(1))[:, None, :])) / 400),
            at(z)[:, None] - h,
            cap(nearest(gs + 1e6 * (h[:, None, :] >= z[:, :, None])) / 400),
            cap(
                nearest(dist(s[:, :, None, :], g[:, None, :, :]) + 1e6 * (~other))
                / 6400
            ),
        ]
    )
    px = grid[None, :, :] + s[:, :1, :2] * 0
    pr = reach_bits(px, xp)
    a = nearest(dist(px[:, :, None, :], s[:, None, :, :]) + 1e6 * (~exists[:, None, :]))
    b = nearest(dist(px[:, :, None, :], g[:, None, :, :]) + 1e6 * (~exists[:, None, :]))
    raster = cat(
        [
            (px[:, :, 0] - 195) / 75,
            (px[:, :, 1] - 150) / 240,
            pr[:, :, 0],
            pr[:, :, 1],
            cap(a / 9000),
            cap(b / 9000),
            cap(a / 4500),
            cap(b / 4500),
        ]
    )
    return obj, context, raster
