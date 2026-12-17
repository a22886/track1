"""SO101 motion regressor with a native position readout."""

import numpy as np
from .photo import W


def smooth(u):
    t = np.clip(u, 0.0, 1.0)
    return t**3 * (10 + t * (-15 + 6 * t))


def joints(xy, z, arm):
    dx, dy = xy[:, 0] - 0.0388353, xy[:, 1] - 0.30 * (1 - arm)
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


def command(q, arm, observation=None):
    """Predict native actions. Stack also observes the approach to the grasp."""
    result = np.column_stack([q, np.ones(len(q))]) @ W["pose_head"][arm]
    if observation is not None:
        sent, measured = observation
        x, y = sent[1:3] / 20
        r, s = np.clip((measured[1:3] - sent[1:3]) / 4, -1, 1)
        context = np.array([r, s, r * x, r * y, s * x, s * y, r * r, r * s, s * s])
        a, b = q[:, 1], q[:, 2]
        features = np.column_stack(
            [a ** (d - i) * b**i for d in range(4) for i in range(d + 1)]
        )
        pred = np.einsum("ni,j,ijk->nk", features, context, W["action_head"])
        result[:, 1:4] += np.clip(pred, -4, 4)
    return result


def posture(samples, arm):
    """Decode only the Sort network's own latent posture features."""
    return np.column_stack([samples, np.ones(len(samples))]) @ W["sort_head"][arm]


def offset(x, theta):
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    return np.array([x * c - 0.0002 * s, x * s + 0.0002 * c])
