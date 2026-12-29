"""Recover visible colored columns in the calibrated, distorted course front view."""

import cv2
import numpy as np
from pathlib import Path
from . import vision_net as vn
from ..layout import BLOCK_MM

ROOT = Path(__file__).resolve().parent
with np.load(ROOT / "weights.npz") as d:
    W = dict(d)
Y0, X0, S, K, D = W["front"]
F = 570.2
MAT = np.array([[-D, 1.0], [1.0, D]]) / np.hypot(1, D)
ORIGIN = np.array([X0, Y0])
CLASSES = {"R": 0, "O": 15, "Y": 27, "G": 62, "C": 91, "B": 115, "P": 144, "M": 164}


def wrap(y):
    return (y + 45) % 90 - 45


def ray(uv, task):
    # Intrinsic coefficients were fitted once on the training split.
    k = W["ray_" + task]
    return np.asarray(uv, dtype=float) @ k[:, :2].T + k[:, 2]


def inverse(uv, z, task):
    a = ray(uv, task)
    return ORIGIN + ((a * (1 + K * np.sum(a * a, axis=-1, keepdims=True))) @ MAT) * (
        F / S - z
    )


def hsv_image(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
        raise ValueError("Need original RGB 640x480")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def parts(rgb, required=None, *, pale=False):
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


def visible_pose(part, task):
    """Estimate the tabletop pose directly, including when only part is visible."""
    pixels = cv2.findNonZero(part[0])
    hull = cv2.convexHull(pixels)
    center, _, _ = cv2.minAreaRect(hull)
    xy = inverse(np.asarray(center), BLOCK_MM * 0.5, task)
    # The jaw orientation is symmetric under a 90-degree rotation.
    ground = inverse(hull[:, 0, :], BLOCK_MM * 0.5, task)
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


def refine(f, orders, poses, task):
    inputs = []
    coords = []
    keys = []
    for order in orders:
        uv, x = column_inputs(f, order)
        inputs.extend(x)
        coords.extend([uv] * len(order))
        keys.extend(order)
    pred = vn.network(
        np.asarray(inputs, dtype="f") / 255,
        "pose",
        ray(coords, task) * F / [72.0, 65.0],
    )
    info = {}
    for c, z, uv in zip(keys, pred, coords):
        lv = vn.softmax(z[4:7])
        ht = vn.softmax(z[7:10])
        pos = inverse(uv, BLOCK_MM * (ht.argmax() + 0.5), task) + 2 * z[:2]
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
