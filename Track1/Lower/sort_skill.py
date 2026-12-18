"""RGB-conditioned Sort grasp and drop poses for the existing online Q policy."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..RestoreKit import rl_motor, motor
from ..sort_polar import image_latents
from ..sort_rgb import MissingCube as MissingCube, blocks, orientations
from .sort_geometry import project
from ..layout import LEFT_BASE_Y_MM, PAN_X_MM, SORT_GOALS as SORT_GOALS, pan_origin

READOUT = Path(__file__).resolve().parents[1] / "Multitask.npz"


@lru_cache(1)
def weights():
    with np.load(READOUT, allow_pickle=False) as f:
        return {k: f[k] for k in ("goal_std", "camera", "bank", "trajectory", "basis")}


def estimate(front):
    """Read only pose landmarks from the trained Sort motion basis."""
    w = weights()
    uv = blocks(front)
    code = image_latents(w["camera"], w["bank"], uv, orientations(front))
    x = np.zeros_like(w["goal_std"])
    x[2] = 1
    x[-66:] = code
    x /= w["goal_std"]
    rank = len(w["basis"])
    tables = []
    for arm in range(2):
        # Extract the wrist parking pose and the vertical strip over the pickup.
        # The two examples in the training data start 213 samples apart.
        cols = np.r_[35, 65:90] + 213 * arm
        chunk, idx = divmod(cols, 16)
        coeff = x @ w["trajectory"][np.unique(chunk), :, arm * rank : (arm + 1) * rank]
        q = (coeff @ w["basis"]).reshape(-1, 16, 6)[
            np.searchsorted(np.unique(chunk), chunk), idx
        ]
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite Sort pose")
        tables.append(q.astype(float))
    return tables


class SortSkill(rl_motor.Skill):
    """Use the same Q inputs, actions and speed limits."""

    def __init__(self, move, home, limits, path, tables):
        super().__init__(move, home, limits, path)
        if (self.arm, move["color"]) not in ((0, "G"), (1, "R")):
            raise ValueError("Expected left green, right red")
        self.is_sort = True
        self.clearance = 1
        q = tables[self.arm]
        self.park = q[0]
        self.wait = self.park.copy()
        if self.arm == 0:
            # Tuck the upper arm back over its base, away from red near y=300.
            self.wait[0] = -70
            self.wait[1:4] += [-36, 28, -10]
        self.heights = 1 - motor.smooth(np.linspace(0, 1, 25))
        raw = motor.posture(q[1:26], self.arm)
        # The fixed finger would pass through the shoulder at short radius.
        radius = np.linalg.norm(self.src[:2] / 1000 - pan_origin(self.arm))
        if radius < 0.124 and abs(raw[-1, 4]) < np.deg2rad(66):
            equivalent = raw[:, 4] + np.pi / 2
            rotated = raw.copy()
            rotated[:, 4] = equivalent
            units = motor.command(rotated, self.arm)[:, 4]
            if (units > self.bounds[0][4] + 0.2).all() and (
                units < self.bounds[1][4] - 0.2
            ).all():
                raw[:, 4] = equivalent
        if radius > 0.277:
            # Limit closing across two corners. Keep the learned wrist mode
            # for reach and correct only large in-plane errors.
            d = raw[-1, 4] - 0.048682
            direction = np.arctan2(
                self.src[1] - LEFT_BASE_Y_MM * (1 - self.arm), self.src[0] - PAN_X_MM
            )
            axis = d + direction - np.arcsin(0.019 * np.sin(d) / radius)
            err = (self.src[3] - np.rad2deg(axis) + 45) % 90 - 45
            raw[:, 4] += np.deg2rad(np.clip(err - np.clip(err, -16, 16), -19, 19))
        # In the corner near the opposite shoulder use an adjacent pair
        # of faces. This keeps the wrist housing clear of the parked arm.
        near_left_base = (
            np.hypot(self.src[0] - PAN_X_MM, self.src[1] - LEFT_BASE_Y_MM) < 115
        )
        if self.arm == 1 and near_left_base and raw[-1, 4] < -np.pi / 4:
            raw[:, 4] += np.pi / 2
        start = raw[-1, 1:4].sum()
        tilt = max(0, np.pi / 2 - start)
        z0 = 0.0164 + 0.012 * np.sin(tilt)
        pitch = np.minimum(raw[:, 1:4].sum(1), np.pi / 2)
        self.source = project(
            self.src[:2] / 1000,
            z0 + (0.078 - z0) * self.heights,
            pitch,
            raw[:, 4],
            self.arm,
            self.bounds,
        )[:, :5]
        goal = motor.joints(
            np.tile(self.dst[:2] / 1000 + motor.offset(-0.009, 0), (25, 1)),
            (0.119 + 0.020 * np.sin(tilt))
            + (0.053 - 0.020 * np.sin(tilt)) * self.heights,
            self.arm,
        )
        self.target = motor.command(goal, self.arm)[:, :5]
        jaw = goal[:2].copy()
        jaw[:, 5] = [0.68, 0.045]
        self.open, self.closed = motor.command(jaw, self.arm)[:, 5]

    def vertical(self, poses, z):
        return np.stack(
            [np.interp(z, self.heights[::-1], p[::-1]) for p in poses.T], axis=1
        )

    def joint_map(self, coords):
        deploy, u, z, jaw = (coords / [5, 6, 4, 2]).T
        src = self.vertical(self.source, z)
        dst = self.vertical(self.target, z)
        # A diagonal cube contacts both fingers earlier. Leave clearance
        # at half-close without changing either endpoint.
        aperture = jaw + 0.08 * 4 * jaw * (1 - jaw)
        aim = np.c_[
            src + (dst - src) * u[:, None],
            self.closed + (self.open - self.closed) * aperture,
        ]
        a = motor.smooth(deploy / 0.44)
        b = motor.smooth((deploy - 0.44) / 0.56)
        cmd = (
            self.h + (self.park - self.h) * a[:, None] + (aim - self.park) * b[:, None]
        )
        if self.arm == 0:
            cmd += (self.wait - self.h) * (u * (1 - a))[:, None]
        bounded = np.clip(cmd, *self.bounds)
        if not np.isfinite(cmd).all():
            raise ValueError("Nonfinite Sort joint target")
        if np.any((np.max(abs(bounded - cmd), 1) > 1) & (z < 0.16) & (deploy > 0.98)):
            raise ValueError("Sort contact pose outside limits")
        return bounded
