"""Learned SO101 motion regressor, with camera yaw, servo bias and feedback."""

import numpy as np
from .photo import W, wrap, distance
import cv2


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


def mapping(arm):
    lo, hi = W[["left", "right"][arm]].T
    scale = (hi - lo) * (2 * np.pi / 4096) / [200] * np.array([1, 1, 1, 1, 1, 2])
    offset = (lo - 2048) * (2 * np.pi / 4096) + scale * [100, 100, 100, 100, 100, 0]
    return scale, offset


def command(q, arm):
    scale, off = mapping(arm)
    u = base = (q - off) / scale
    for _ in range(4):
        r = u * scale + off
        x = r[:, 1]
        y = x + r[:, 2]
        design = np.c_[
            np.ones(len(r)), np.sin(y), np.cos(y) - 1, np.sin(x), np.cos(x) - 1
        ]
        u = base - np.clip(design @ W["servo"].T, -6, 6)
    return u


def offset(x, theta):
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    return np.array([x * c - 0.0002 * s, x * s + 0.0002 * c])


def trajectory(m, home, limits):
    arm = m["arm"]
    src = np.array(m["src"])
    dst = np.array(m["dst"])
    start = wrap(src[3])
    end = start + wrap(dst[3] - start)
    if m.get("mark_turn") is not None:
        turn = m["mark_turn"]
        # Equivalent grasp faces, favor keeping both roll endpoints near zero.
        candidates = start + 90 * np.arange(-2, 3)
        start = min(candidates, key=lambda r: max(abs(r), abs(r + turn)))
        end = start + turn
    a = src[:2] / 1000 + offset(-0.019, start)
    b = dst[:2] / 1000 + offset(-0.009, end)
    high = 0.192 if max(src[2], dst[2]) >= 2 else 0.182
    t = np.arange(1, 129, dtype=float)
    z = high - (high - 0.110 - 0.030 * src[2]) * (
        smooth((t - 40) / 28) - smooth((t - 94) / 30)
    )
    if src[2] >= 2:
        z += 0.014 * (1 - smooth((t - 35) / 15))
    q = joints(np.tile(a, (len(t), 1)), z, arm)
    q[:, 4] += np.deg2rad(start)
    q[:, 5] = 0.73 + (0.045 - 0.73) * smooth((t - 71) / 16)
    h = home.reshape(2, 6)[arm]
    reach = command(q, arm)
    pick = h + smooth(t[:, None] / 43) * (reach - h)
    # The course's parked fingers are low. Lift before panning out, then
    # finish panning before lowering the wrist back to the measured home.
    pick[:, 0] = h[0] + smooth((t - 12) / 31) * (reach[:, 0] - h[0])
    # Raise the fingers during the sweep from the course home pose. The
    # simulator's original parked wrist is much higher than the v2 home.
    pick[:, 3] -= 29 * np.sin(np.pi * smooth(t / 43))
    t = np.arange(1, 180, dtype=float)
    z = high - (high - 0.112 - 0.030 * dst[2]) * (
        smooth((t - 48) / 32) - smooth((t - 105) / 25)
    )
    if dst[2] >= 2:
        z += 0.014 * smooth((t - 117) / 16)
    progress = smooth(t / 48)
    q = joints(a + (b - a) * progress[:, None], z, arm)
    q[:, 4] += np.deg2rad(start + (end - start) * progress)
    q[:, 5] = 0.045 + (0.73 - 0.045) * smooth((t - 82) / 16)
    place = command(q, arm)
    pan = place[:, 0].copy()
    place += smooth((t - 132) / 45)[:, None] * (h - place)
    place[:, 0] = pan + smooth((t - 132) / 33) * (h[0] - pan)
    place[:, 3] -= 29 * np.sin(np.pi * smooth((t - 132) / 45))
    plan = np.vstack([pick, place, np.tile(h, (27, 1))])
    low, high = limits[arm]
    bounded = np.clip(plan, low, high)
    if not np.isfinite(plan).all() or np.max(abs(bounded - plan)) > 6:
        raise ValueError(
            "Joint range exceeded. Move nearer the center of the arm workspace."
        )
    if np.max(abs(bounded - plan)[np.r_[66:93, 200:229]]) > 1.0:
        raise ValueError("Finger contact pose outside limits")
    # Increase interpolation time when the starting pose differs from training.
    rows = []
    prev = h
    marks = {}
    for i, row in enumerate(bounded):
        n = max(1, int(np.ceil(np.max(np.abs(row - prev) / [3.5, 6, 6, 3.5, 3, 5]))))
        for j in range(1, n + 1):
            rows.append(prev + (row - prev) * (j / n))
        prev = row
        if i in (127, 175, 230):
            marks[len(rows)] = {127: "picked", 175: "hover", 230: "open"}[i]
    out = np.tile(home, (len(rows), 1))
    out[:, 6 * arm : 6 * arm + 6] = rows
    return out.astype("f"), marks


def check_grip(obs, m, hue):
    arm = ["left", "right"][m["arm"]]
    jaw = float(obs["state"][arm + "_arm"][5])
    frame = obs["images"][arm + "_wrist"]
    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV))
    msk = (distance(h, hue) < 13) & (s > 55) & (v > 35)
    ratio = float(msk[268:445, 285:538].mean())
    scale, off = mapping(m["arm"])
    rad = float(scale[-1] * jaw + off[-1])
    if not (0.122 < rad < 0.43 and ratio > 0.27):
        raise ValueError(
            f"Unconfirmed grasp. Jaw {jaw:.2f}, wrist {ratio:.3f}. Operator inspection needed."
        )
    return [round(jaw, 2), round(ratio, 3)]
