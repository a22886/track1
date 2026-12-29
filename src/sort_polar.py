"""RGB -> per-arm latent action features for an equivariant Sort ACT readout.

Inference uses a fitted image calibration and locally weighted regression in two
coordinates. The output is a vector of PCA scores, not a pose or a motion plan.
The two arms share a fit in polar coordinates about their pan axes.
"""

import numpy as np


def camera_features(pixels, yaw):
    u, v = ((np.asarray(pixels, float) - [320, 240]) / 240).T
    s, c = np.sin(np.deg2rad(4 * yaw)), np.cos(np.deg2rad(4 * yaw))
    return np.stack(
        (
            np.ones_like(u),
            u,
            v,
            u * u,
            u * v,
            v * v,
            u**3,
            u * u * v,
            u * v * v,
            v**3,
            s,
            c,
            u * s,
            v * s,
            u * c,
            v * c,
            s * c,
            s * s,
        ),
        -1,
    )


def polar(xy):
    """Millimetres, arm order left (green), right (red)."""
    x, y = np.moveaxis(xy - [[38.835, 300.0], [38.835, 0.0]], -1, 0)
    return np.hypot(x, y), np.rad2deg(np.arctan2(y, x))


def local_regression(x, y, k=36):
    """Second order moving least squares. x contains dimensionless offsets."""
    d = (x**2).sum(1)
    take = np.argsort(d)[:k]
    u, v = x[take].T
    mat = np.stack((np.ones_like(u), u, v, u * u, u * v, v * v), 1)
    w = np.exp(-2.5 * d[take] / max(0.35, d[take[-1]]))
    wt = mat.T * w
    ridge = np.diag([1.0e-9, 1.0e-5, 1.0e-5, 0.001, 0.001, 0.001])
    return np.linalg.solve(wt @ mat + ridge, wt @ y[take])[0]


def regress(bank, r, angle, neighbour=None, near_left=False):
    """Use one supported wrist mode at a time to avoid averaging opposite jaws."""
    radius, axis, tilted = bank[:, :3].T
    a = (angle + 45) % 90 - 45
    if r < 286:
        # Canonical radial feature for vertical grasps. The 9 mm offset is
        # the jaw centre from the training gripper.
        candidates = a + np.array([-90.0, 0.0, 90.0])
        # Near the base, the short-reach demonstrations use positive roll.
        if r < 99:
            candidates = [np.clip(90.0 + a, 76.0, 123.0)]
        choices = []
        for rot in candidates:
            reach = r - 9 * np.cos(np.deg2rad(rot))
            if reach > 277 or (abs(rot) > (123 if r < 132 else 97)):
                continue
            use = tilted == 0
            x = np.stack(((radius[use] - reach) / 18, (axis[use] - rot) / 23), 1)
            dist = np.partition((x * x).sum(1), 7)[7]
            penalty = 0.0001 * rot**2
            # Avoid sparsely demonstrated wrist modes at both ends of the reach.
            if (r >= 132 and rot > 85) or (r < 132 and rot < -12):
                penalty += 3.0
            # Keep the moving jaw from sweeping into the other cube.
            if neighbour is not None:
                alignment = np.cos(np.deg2rad(rot - neighbour))
                penalty += 5 * alignment**2 + 1.5 * alignment
            choices.append((dist + penalty, x, bank[use, 3:], rot))
        if choices:
            _, x, y, rot = min(choices, key=lambda row: row[0])
            arc = 0.0
            if r < 142 and rot > 70:
                # Development rollouts showed contact with the fixed finger
                # during descent on short positive-roll picks. Add 5 mm of
                # clearance along the selected closing direction in the image
                # calibration frame, then re-evaluate the same regression.
                dx = r - 5 * np.cos(np.deg2rad(rot))
                dy = -5 * np.sin(np.deg2rad(rot))
                arc = np.rad2deg(np.arctan2(dy, dx))
                corrected = rot - arc
                reach = np.hypot(dx, dy) - 9 * np.cos(np.deg2rad(corrected))
                x = np.stack(
                    ((radius[use] - reach) / 18, (axis[use] - corrected) / 23), 1
                )
            return local_regression(x, y, k=12 if r < 99 else 36), arc
    # A third, shallow-tilt mode avoids the opposite shoulder at the near edge.
    if near_left and r < 295 and abs(a) < 22:
        use = tilted == 2
        x = np.stack(((radius[use] - r) / 7, (axis[use] - a) / 16), 1)
        return local_regression(x, bank[use, 3:], k=18), 0.0
    sign = 1 if a < 0 else -1
    # A tilted positive-roll reach at the far edge can hit the parked arm.
    if near_left and sign == 1:
        sign, a = -1, -a
    use = tilted == sign
    x = np.stack(((radius[use] - r) / 18, (axis[use] - a) / 12), 1)
    return local_regression(x, bank[use, 3:], k=22), 0.0


def image_latents(camera, bank, uv, yaw):
    """The first camera frame is in red/green order."""
    estimated = camera_features(uv, yaw) @ camera
    xy = estimated[:, :2]
    yaw = yaw - estimated[:, 2]
    r, angle = polar(xy[::-1])
    delta = xy[0] - xy[1]
    features = []
    for i, (radius, theta, y) in enumerate(zip(r, angle, yaw[::-1])):
        neighbour = None
        if i == 0 and np.linalg.norm(delta) < 78:
            neighbour = np.rad2deg(np.arctan2(delta[1], delta[0])) - theta
        code, arc = regress(
            bank,
            radius,
            y - theta,
            neighbour,
            i == 1 and xy[0, 1] > 262 and xy[0, 0] < 200,
        )
        features.append(np.r_[theta + arc, code])
    return np.concatenate(features)
