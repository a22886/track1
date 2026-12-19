"""Standalone supervised waypoint policy for the TA v2 Normalized adapter.

Uses the sibling camera registration, bundled weights, and the v2 adapter.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "RestoreKit"
PROMPTS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
RATE = np.array([3.5, 6, 6, 3.5, 3, 5])


BLOCK_MM = 30.0
LEFT_BASE_Y_MM = 300.0
PAN_X_MM = 38.8353
SORT_GOALS = (("G", 0, (204.0, 385.0)), ("R", 1, (204.0, 9.0)))


def pan_origin(arm):
    return PAN_X_MM / 1000, LEFT_BASE_Y_MM * (1 - arm) / 1000


# Visual inference and board registration


@lru_cache(1)
def vision_weights():
    with np.load(KIT / "vision.npz", allow_pickle=False) as f:
        if int(f["version"]) != 1:
            raise ValueError("Unsupported visual model")
        return dict(f)


def vector(uv):
    return (np.asarray(uv, np.float32) - [327.46, 260.84]) / [72.0, 65.0]


def network(x, name, aux=None, params=None):
    p = vision_weights() if params is None else params
    x = np.ascontiguousarray(x, dtype="f")
    for i in range(3):
        key = name + str(i)
        w, b = p[key + "w"], p[key + "b"]
        n, c, h, d = x.shape
        win = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))), (4, 4), axis=(2, 3)
        )
        col = win[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5).reshape(-1, 16 * c)
        y = cv2.gemm(col, w.reshape(len(b), -1), 1, None, 0, flags=cv2.GEMM_2_T) + b
        x = np.maximum(0, y).reshape(n, h // 2, d // 2, -1).transpose(0, 3, 1, 2)
    z = x.reshape(len(x), -1)
    if aux is not None:
        z = np.concatenate([z, np.asarray(aux, dtype="f")], axis=1)
    z = np.maximum(
        0, cv2.gemm(z, p[name + "3w"], 1, None, 0, flags=cv2.GEMM_2_T) + p[name + "3b"]
    )
    return cv2.gemm(z, p[name + "4w"], 1, None, 0, flags=cv2.GEMM_2_T) + p[name + "4b"]


def softmax(logits):
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


with np.load(KIT / "weights.npz", allow_pickle=False) as d:
    W = dict(d)
Y0, X0, S, K, D = W["front"]
F = 570.2
CENTER = np.array([327.46, 260.84])
MAT = np.array([[-D, 1.0], [1.0, D]]) / np.hypot(1, D)
ORIGIN = np.array([X0, Y0])
CLASSES = {"R": 0, "O": 15, "Y": 27, "G": 62, "C": 91, "B": 115, "P": 144, "M": 164}


def wrap(y):
    return (y + 45) % 90 - 45


def project(xy, z):
    a = (np.asarray(xy) - ORIGIN) @ MAT / (F / S - np.asarray(z)[..., None])
    p = a.copy()
    for _ in range(8):
        p = a / (1 + K * (p * p).sum(-1, keepdims=True))
    return CENTER + p * F


def inverse(uv, z):
    a = (np.asarray(uv) - CENTER) / F
    return ORIGIN + ((a * (1 + K * np.sum(a * a, axis=-1, keepdims=True))) @ MAT) * (
        F / S - z
    )


def hsv_image(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
        raise ValueError("Need original RGB 640x480")
    neutral = np.percentile(rgb[::6, ::6].reshape(-1, 3), 60, axis=0)
    gains = np.clip(neutral.mean() / np.maximum(neutral, 1), 0.78, 1.28)
    lut = np.clip(np.arange(256)[:, None] * gains, 0, 255).astype("uint8")
    img = cv2.LUT(rgb, lut.reshape(256, 1, 3))
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.65), cv2.COLOR_RGB2HSV)


def detect_parts(rgb, required=None, *, pale=False):
    if pale:
        rgb = cv2.medianBlur(rgb, 5)
    h, s, v = cv2.split(hsv_image(rgb))
    masks = {
        "R": ((h <= 7) | (h >= 170)) & (s > 68) & (v > 45),
        "G": (h >= 45) & (h <= 77) & (v > 45) & ((s > 68) | ((s > 45) & (v >= 180))),
    }
    if pale:
        masks["G"] |= (h >= 45) & (h <= 77) & (s > 39) & (v > 55)
    found = {}
    for key in required or masks:
        mask = masks[key].astype(np.uint8)
        mask[:62] = 0
        mask[375:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        chosen = max(contours, key=cv2.contourArea)
        visible = np.zeros_like(mask)
        cv2.drawContours(visible, [chosen], -1, 1, cv2.FILLED)
        pts = cv2.findNonZero(visible)
        center = np.array(cv2.mean(pts)[:2])
        hue = int(np.median(h[visible.astype(bool)]))
        found[key] = (visible, center, len(pts), hue)
    return found


def visible_pose(part):
    """Estimate the tabletop pose directly, including when only part is visible."""
    pixels = cv2.findNonZero(part[0])
    hull = cv2.convexHull(pixels)
    center, _, _ = cv2.minAreaRect(hull)
    xy = inverse(np.asarray(center), BLOCK_MM * 0.5)
    # The jaw orientation is symmetric under a 90-degree rotation.
    ground = inverse(hull[:, 0, :], BLOCK_MM * 0.5)
    _, _, angle = cv2.minAreaRect(ground.astype(np.float32))
    return [float(xy[0]), float(xy[1]), 0, float(wrap(angle))]


def column_inputs(f, order):
    top = order[-1]
    m = f[top][0].copy()
    cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(m)), 1)
    mom = cv2.moments(m)
    uv = np.rint([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]]).astype(int)
    a, b = uv
    tiles = []
    for c in order:
        mask = m if c == top else f[c][0]
        patch = cv2.copyMakeBorder(mask, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)[
            b : b + 80, a : a + 80
        ]
        tiles.append(patch)
    x = []
    for j in range(len(order)):
        rest = np.zeros_like(tiles[j])
        for i, patch in enumerate(tiles):
            if i != j:
                rest |= patch
        x.append(
            [
                cv2.resize(k * 255, (40, 40), interpolation=cv2.INTER_AREA)
                for k in (tiles[j], rest)
            ]
        )
    return uv, x


def refine(f, orders, poses):
    inputs = []
    coords = []
    keys = []
    for order in orders:
        uv, x = column_inputs(f, order)
        inputs.extend(x)
        coords.extend([uv] * len(order))
        keys.extend(order)
    pred = network(np.asarray(inputs, dtype="f") / 255, "pose", vector(coords))
    info = {}
    for c, z, uv in zip(keys, pred, coords):
        lv = softmax(z[4:7])
        ht = softmax(z[7:10])
        pos = inverse(uv, BLOCK_MM * (ht.argmax() + 0.5)) + 2 * z[:2]
        info[c] = dict(
            xy=pos.tolist(),
            level=int(lv.argmax()),
            height=int(ht.argmax()) + 1,
            confidence=round(float(lv.max()), 5),
            height_confidence=round(float(ht.max()), 5),
            yaw=float(np.rad2deg(np.arctan2(z[2], z[3])) / 4),
            norm=float(np.linalg.norm(z[2:4])),
        )
    for order in orders:
        top = order[-1]
        base = poses[top]
        proposal = info[top]
        center = np.array(base[:2])
        residual = np.subtract(proposal["xy"], center)
        # The network contributes a bounded continuous refinement. A weak
        # or partly hidden face cannot veto the observed colour position.
        center += 0.32 * proposal["height_confidence"] * np.tanh(residual / 3.0) * 3.0
        for c in order:
            v = poses[c]
            p = info[c]
            p["geometry"] = v[:4].copy()
            v[:2] = center.tolist()
            delta = wrap(p["yaw"] - v[3])
            weight = 0.40 * p["norm"] / max(1.0, p["norm"])
            v[3] = float(wrap(v[3] + weight * delta))
    return info


def register(rgb):
    from importlib.util import spec_from_file_location, module_from_spec

    spec = spec_from_file_location(
        __name__ + "_view", Path(__file__).with_name("policy_camera.py")
    )
    view = module_from_spec(spec)
    spec.loader.exec_module(view)
    return view.register(rgb)[0]


def rectify(rgb, affine):
    if np.allclose(affine, np.eye(2, 3), atol=1.0e-5):
        return rgb
    return cv2.warpAffine(
        rgb,
        affine,
        (640, 480),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def grasp_input(front, colors):
    parts = detect_parts(front, required=colors)
    if "G" in colors and "G" not in parts:
        parts.update(detect_parts(front, required="G", pale=True))
    poses = {}
    for k in colors:
        if k not in parts:
            raise ValueError("Missing block: " + k)
        poses[k] = visible_pose(parts[k])
    refine(parts, [[k] for k in colors], poses)
    return poses, parts


def sort_poses(front, parts):
    # Under a color cast the unbalanced RGB threshold can miss a face the
    # white-balanced detector already verified. Reuse its measured contours.
    keep = (parts["R"][0] | parts["G"][0]).astype(bool)
    try:
        return estimate(np.where(keep[:, :, None], front, np.uint8(0)))
    except MissingCube:
        labels = np.zeros_like(front)
        labels[:, :, 0] = parts["R"][0] * 255
        labels[:, :, 1] = parts["G"][0] * 255
        return estimate(labels)


# Supervised course frame and arm regressors


def smooth(u):
    t = np.clip(u, 0.0, 1.0)
    return t**3 * (10 + t * (-15 + 6 * t))


def joints(xy, z, arm):
    dx, dy = (xy - pan_origin(arm)).T
    r = np.hypot(dx, dy)
    # Keep the polynomial inside its fitted domain.
    r = np.clip(r, 0.078, 0.244)
    x = (r - 0.18) / 0.07
    y = (z - 0.145) / 0.04
    basis = np.column_stack(
        [x ** (k - i) * y**i for k in range(9) for i in range(k + 1)]
        + [np.arctan2(dy, dx)]
    )
    return basis @ W["motion"]


# Course training coordinates. Only v2 supplies device-specific scales.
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


class MissingCube(ValueError):
    pass


def _centers(front):
    """Return [[red_u, red_v], [green_u, green_v]] from one RGB frame."""
    if (
        not isinstance(front, np.ndarray)
        or front.shape != (480, 640, 3)
        or front.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 RGB 480 x 640 x 3 image")
    r, g, b = front.astype(np.int16).transpose(2, 0, 1)
    masks = (
        ("red", (r > 70) & (r - g > 50) & (r - b > 35)),
        ("green", (g > 45) & (g - r > 20) & (g - b > 15)),
    )
    centers = []
    for name, mask in masks:
        binary = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            raise MissingCube(f"No {name} cube visible")
        contour = cv2.convexHull(max(contours, key=cv2.contourArea))
        moments = cv2.moments(contour)
        area = moments["m00"]
        if not area:
            raise MissingCube(f"Empty {name} cube region")
        centers.append([moments["m10"] / area, moments["m01"] / area])
    return np.asarray(centers, np.float32)


def blocks(front):
    """Only the front RGB image is used. Order is red, then green."""
    return _centers(front)


def orientations(front):
    """Estimate both cube yaw angles (degrees, modulo 90) from the front image.

    The front camera is close to top-down, so the minimum-area rectangle angle
    tracks the negative world yaw within ~1.5 degrees over the calibrated Sort
    workspace. The estimate is intended as an extra observation feature, not as
    a replacement for the measured joint state.
    """
    if (
        not isinstance(front, np.ndarray)
        or front.shape != (480, 640, 3)
        or front.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 RGB 480 x 640 x 3 image")
    r, g, b = front.astype(np.int16).transpose(2, 0, 1)
    masks = (
        ("red", (r > 70) & (r - g > 50) & (r - b > 35)),
        ("green", (g > 45) & (g - r > 20) & (g - b > 15)),
    )
    yaws = []
    for name, mask in masks:
        binary = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            raise MissingCube(f"No {name} cube visible")
        contour = cv2.convexHull(max(contours, key=cv2.contourArea))
        box = cv2.minAreaRect(contour)
        angle = float(box[2])
        yaws.append(((-angle + 45.0) % 90.0) - 45.0)
    return np.asarray(yaws, np.float32)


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


def project_sort(xy, z, pitch, roll, arm, limits, dx=0.019):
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
    cmd = command(q.reshape(-1, 6), arm).reshape(q.shape)
    ok = (abs(cosine) <= 1.0) & (cmd >= limits[0]).all(2) & (cmd <= limits[1]).all(2)
    if not ok.any(1).all():
        raise ValueError("Unreachable Sort grasp")
    return cmd[np.arange(len(cmd)), ok.argmax(1)]


READOUT = ROOT / "Multitask.npz"


@lru_cache(1)
def sort_weights():
    with np.load(READOUT, allow_pickle=False) as f:
        return {k: f[k] for k in ("goal_std", "camera", "bank", "trajectory", "basis")}


def estimate(front):
    """Read only pose landmarks from the trained Sort motion basis."""
    w = sort_weights()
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


# Cartesian landmarks use (extension, travel, height, aperture).
class Pick:
    def __init__(self, arm, home, bounds, src, dst):
        self.arm = arm
        self.h = home.astype(float)
        self.bounds = bounds
        self.src = np.asarray(src)
        self.dst = np.asarray(dst)
        self.yaw = wrap(self.src[3])
        self.turn = wrap(self.dst[3] - self.yaw)
        self.a = self.src[:2] / 1000 + offset(-0.019, self.yaw)
        self.b = self.dst[:2] / 1000 + offset(-0.009, self.yaw + self.turn)
        self.floor = (0.110, 0.115 + BLOCK_MM / 1000 * self.dst[2])
        self.high = 0.182
        self.offset = np.zeros(3)
        self.axis = np.array([0, 0, 4, 2])
        self.last = self.h.copy()

    def joint_map(self, coords):
        deploy, u, lift, jaw = (coords / np.array([5, 6, 4, 2])).T
        z = self.floor[0] + u * (self.floor[1] - self.floor[0])
        z += lift * (self.high - z)
        q = joints(self.a + (self.b - self.a) * u[:, None], z, self.arm)
        q[:, 4] += np.deg2rad(self.yaw + u * self.turn)
        q[:, 5] = 0.045 + 0.685 * jaw
        target = command(q, self.arm)
        target[:, 1:4] += self.offset
        # The calibrated parked posture folds the wrist below the working
        # plane. Nonlinear base coordinates provide clearance near the stand.
        f = smooth(deploy)
        cmd = self.h + f[:, None] * (target - self.h)
        cmd[:, 0] = self.h[0] + smooth((deploy - 0.27) / 0.73) * (
            target[:, 0] - self.h[0]
        )
        cmd[:, 3] -= 29 * np.sin(np.pi * f)
        bounded = np.clip(cmd, *self.bounds)
        # A free-space wrist pose can saturate at the v2 limit. Interpolate
        # to the bounded pose and use that same endpoint on the next step.
        if not np.isfinite(cmd).all():
            raise ValueError("Nonfinite joint target")
        return bounded


class SortPick(Pick):
    def __init__(self, arm, home, bounds, src, dst, tables):
        super().__init__(arm, home, bounds, src, dst)
        q = tables[self.arm]
        self.park = q[0]
        self.wait = self.park.copy()
        if self.arm == 0:
            # Tuck the upper arm back over its base, away from red near y=300.
            self.wait[0] = -70
            self.wait[1:4] += [-36, 28, -10]
        self.heights = 1 - smooth(np.linspace(0, 1, 25))
        raw = posture(q[1:26], self.arm)
        # The fixed finger would pass through the shoulder at short radius.
        radius = np.linalg.norm(self.src[:2] / 1000 - pan_origin(self.arm))
        if radius < 0.124 and abs(raw[-1, 4]) < np.deg2rad(66):
            equivalent = raw[:, 4] + np.pi / 2
            rotated = raw.copy()
            rotated[:, 4] = equivalent
            units = command(rotated, self.arm)[:, 4]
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
        self.source = project_sort(
            self.src[:2] / 1000,
            z0 + (0.078 - z0) * self.heights,
            pitch,
            raw[:, 4],
            self.arm,
            self.bounds,
        )[:, :5]
        goal = joints(
            np.tile(self.dst[:2] / 1000 + offset(-0.009, 0), (25, 1)),
            (0.119 + 0.020 * np.sin(tilt))
            + (0.053 - 0.020 * np.sin(tilt)) * self.heights,
            self.arm,
        )
        self.target = command(goal, self.arm)[:, :5]
        jaw = goal[:2].copy()
        jaw[:, 5] = [0.68, 0.045]
        self.open, self.closed = command(jaw, self.arm)[:, 5]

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
        a = smooth(deploy / 0.44)
        b = smooth((deploy - 0.44) / 0.56)
        cmd = (
            self.h + (self.park - self.h) * a[:, None] + (aim - self.park) * b[:, None]
        )
        if self.arm == 0:
            cmd += (self.wait - self.h) * (u * (1 - a))[:, None]
        bounded = np.clip(cmd, *self.bounds)
        if not np.isfinite(cmd).all():
            raise ValueError("Nonfinite Sort joint target")
        return bounded


def _stages(task, arm):
    # Name, (extension, transfer, height, aperture), samples, dwell.
    yield "reach", (5, 0, 4, 2), 57, 2
    yield "approach", (5, 0, 1, 2), 24, 0
    yield "pick", (5, 0, 0, 2), 9, 3
    yield "close", (5, 0, 0, 0), 20, 4
    yield "raise", (5, 0, 4, 0), 34, 2
    if task == "lift":
        return
    yield "carry", (5, 6, 4, 0), 52, 2
    yield "lower", (5, 6, 1, 0), 24, 0
    yield "place", (5, 6, 0, 0), 10, 3
    yield "release", (5, 6, 0, 2), 20, 3
    yield "clear", (5, 6, 4, 2), 32, 0
    if task == "sort" and arm == 0:
        yield "park", (0, 6, 4, 2), 52, 2


def _segment(sk, goal, count):
    path = sk.joint_map(np.linspace(sk.axis, goal, count + 1)[1:])
    path = np.vstack([sk.last, path])
    if sk.axis[0] == 0:
        length = np.r_[0, np.cumsum(abs(np.diff(path[:, :5], axis=0)).max(1))]
        start = min(length[-1], 4.4)
        t = np.r_[
            np.linspace(0, start, 9), np.linspace(start, length[-1], count - 7)[1:]
        ]
        path = np.column_stack([np.interp(t, length, joint) for joint in path.T])
    steps = np.maximum(
        1, np.ceil((abs(np.diff(path, axis=0)) / RATE).max(1)).astype(int)
    )
    for a, b, n in zip(path, path[1:], steps):
        for j in range(1, n + 1):
            yield a + (b - a) * (j / n)


@dataclass
class DummyPolicyConfig:
    policy_type: str = "dual_arm"


def arm_coordinates(arm, scale):
    # Use only v2's supplied conversion for moving from dataset to device
    # coordinates. Lift runs natively, as v2 does not supply its scale.
    native = np.array([[-100, 100]] * 5 + [[0, 100]], float)
    if scale is None:
        return np.ones(6), native.T
    conversion = DEGREES[arm] / scale
    degrees = np.array(
        [[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163], [0, 100]], float
    )
    feasible = np.clip(degrees / scale[:, None], native[:, 0:1], native[:, 1:2])
    feasible[:5] += [1e-4, -1e-4]
    return conversion, (feasible / conversion[:, None]).T


class DummyPolicy:
    """Run a finite list of waypoints through the unmodified v2 adapter."""

    def __init__(self, config):
        self.dual = config.policy_type == "dual_arm"
        self.sides = ("left_arm", "right_arm") if self.dual else ("right_arm",)
        self.reset()

    def reset(self):
        self.normalized = False
        self.scales = {}
        self.skills = []
        self.task = None
        self.prepared = False
        self.frames = 0
        self.finished_at = None
        self.active = 0

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = scales

    def _prepare(self, obs):
        if not self.normalized:
            raise ValueError("Select Normalized in the v2 console.")
        self.task = PROMPTS[obs["prompt"]]
        raw = obs["images"]["front"]
        front = rectify(raw, register(raw))
        locations, parts = grasp_input(front, "R" if self.task == "lift" else "RG")
        self.last = np.concatenate([obs["state"][k] for k in self.sides]).copy()
        if self.dual:
            tables = sort_poses(front, parts)
            for color, arm, xy in SORT_GOALS:
                src = locations[color][:4]
                self._add(obs, arm, src, [*xy, 0, src[3]], tables)
        else:
            src = locations["R"][:4]
            dst = [*locations["G"][:2], 1, src[3]] if self.task == "stack" else src
            self._add(obs, 1, src, dst, None)
        self.routes = [iter(_stages(self.task, s.arm)) for s in self.skills]

    def _add(self, obs, arm, src, dst, tables):
        side = ("left_arm", "right_arm")[arm]
        scale, bounds = arm_coordinates(arm, self.scales.get(side))
        home = obs["state"][side] / scale
        sk = (
            Pick(arm, home, bounds, src, dst)
            if tables is None
            else SortPick(arm, home, bounds, src, dst, tables)
        )
        sk.scale = scale
        self.skills.append(sk)

    def get_actions(self, observation):
        if not self.prepared:
            self.skills = []
            self._prepare(observation)
            self.prepared = True
        while self.active < len(self.skills):
            stage = next(self.routes[self.active], None)
            if stage is None:
                self.active += 1
                continue
            sk = self.skills[self.active]
            name, goal, n, dwell = stage
            if self.task == "stack" and name in ("pick", "place"):
                # Direct position feedback at a scheduled instant. There is
                # no acceptance threshold, retry, or wait for convergence.
                sample = observation["state"]["right_arm"] / sk.scale
                sk.offset = np.clip(sk.last[1:4] - sample[1:4], -4, 4)
            path = np.asarray(list(_segment(sk, goal, n)))
            sk.axis = np.array(goal)
            sk.last = path[-1].copy()
            if self.task == "stack" and name in ("approach", "lower"):
                dwell = 12
            count = len(path) + dwell
            rows = np.tile(self.last, (count, 1))
            section = slice(6 * sk.arm, 6 * sk.arm + 6) if self.dual else slice(None)
            rows[: len(path), section] = path * sk.scale
            rows[len(path) :] = rows[len(path) - 1]
            self.last = rows[-1].copy()
            self.frames += count
            return rows
        self.finished_at = self.frames
        return self.last.copy()
