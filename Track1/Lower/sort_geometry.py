"""Batched SO-101 wrist projection derived from the course URDF, in metres."""

import numpy as np
from ..RestoreKit import motor
from ..layout import pan_origin


def project(xy, z, pitch, roll, arm, limits, dx=0.019):
    # Solve the planar elbow triangle at each requested height. The network
    # fixes the jaw roll and preferred wrist pitch. Decrease pitch only as
    # needed to satisfy mechanical reach and calibrated command limits.
    c = np.asarray(pitch)[:, None] - np.deg2rad(np.arange(0.0, 47.0, 0.25))
    d = np.asarray(roll)[:, None] - 0.048682
    z = np.asarray(z)[:, None]
    ca, sa = np.cos(c), np.sin(c)
    x, y = xy - pan_origin(arm)
    local = dx * np.cos(d) + 0.0002 * np.sin(d)
    lateral = -0.000177 + dx * np.sin(d) - 0.0002 * np.cos(d)
    radius = np.sqrt(x * x + y * y - lateral * lateral)
    pan = np.arctan2(lateral, radius) - np.arctan2(y, x)
    x1 = radius - 0.0303992 - 0.1551 * ca - local * sa
    z1 = z - 0.1166 + 0.1551 * sa - local * ca
    l1 = np.hypot(0.028, 0.11257)
    l2 = np.hypot(0.1349, 0.0052)
    a = np.arctan2(0.11257, 0.028)
    b = np.arctan2(0.0052, 0.1349)
    cosine = (x1 * x1 + z1 * z1 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    delta = np.arccos(np.clip(cosine, -1, 1))
    shoulder = (
        a - np.arctan2(z1, x1) - np.arctan2(l2 * np.sin(delta), l1 + l2 * np.cos(delta))
    )
    elbow = delta - a + b
    q = np.stack(
        np.broadcast_arrays(
            pan, shoulder, elbow, c - shoulder - elbow, d + 0.048682, 0.68
        ),
        axis=-1,
    )
    cmd = motor.command(q.reshape(-1, 6), arm).reshape(q.shape)
    ok = (
        (abs(cosine) < 0.9995)
        & (cmd > limits[0] + 0.1).all(2)
        & (cmd < limits[1] - 0.1).all(2)
    )
    if not ok.any(1).all():
        raise ValueError("Unreachable Sort grasp")
    return cmd[np.arange(len(cmd)), ok.argmax(1)]
