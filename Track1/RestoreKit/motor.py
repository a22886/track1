"""SO101 motion regressor with a native position readout."""

import numpy as np
from .photo import W
from ..layout import pan_origin


def smooth(u):
    t = np.clip(u, 0.0, 1.0)
    return t**3 * (10 + t * (-15 + 6 * t))


def joints(xy, z, arm):
    dx, dy = (xy - pan_origin(arm)).T
    r = np.hypot(dx, dy)
    if np.any(r > 0.244) or np.any(r < 0.078):
        raise ValueError("Outside trained arm range")
    x = (r - 0.18) / 0.07
    y = (z - 0.145) / 0.04
    basis = np.column_stack(
        [x ** (k - i) * y**i for k in range(9) for i in range(k + 1)]
        + [np.arctan2(dy, dx)]
    )
    return basis @ W["motion"]


# Geometry and Sort demonstrations use the published course coordinate frame.
# These are data conversions only. Console inputs/outputs go through the v2
# scale hook, or the v2 degree interface, at the policy boundary.
LO, HI = W["course_ranges"].transpose(2, 0, 1)
PER_UNIT = (HI - LO) * (2 * np.pi / 4096) / np.array([200] * 5 + [100])
ZERO = (LO - 2048) * (2 * np.pi / 4096) + PER_UNIT * np.array([100] * 5 + [0])
DEGREES = (HI - LO) * (360 / 4095 / 200)
DEGREES[:, 5] = 1.0


def command(q, arm):
    return (q - ZERO[arm]) / PER_UNIT[arm]


def posture(samples, arm):
    return samples * PER_UNIT[arm] + ZERO[arm]


def offset(x, theta):
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    return np.array([x * c - 0.0002 * s, x * s + 0.0002 * c])
