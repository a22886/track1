"""Overhead colour silhouettes and geometric descriptors. No task success or control tests."""

import cv2
import numpy as np


def silhouettes(rgb):
    # Red and green have the largest chromatic component in the two classes.
    # Compare to the other channels; the table is almost achromatic.
    # Use a continuous colour weight; no score or confidence threshold.
    r, g, b = cv2.split(rgb)
    return (cv2.subtract(r, cv2.max(g, b)), cv2.subtract(g, cv2.max(r, b)))


def measure(color):
    # A local patch inside a coarse colour-weighted moment. This avoids
    # directional bias from many almost-grey tabletop pixels.
    raw = cv2.multiply(color, color, dtype=cv2.CV_32F, scale=1.0 / 255**2)
    strength = raw * raw
    m = cv2.moments(strength)
    u = int(round(m["m10"] / (m["m00"] + 1e-12)))
    v = int(round(m["m01"] / (m["m00"] + 1e-12)))
    left = max(0, u - 52)
    top = max(0, v - 52)
    a = strength[top : v + 53, left : u + 53]
    # Set the scale from the visible face, keeping partial occlusion continuous.
    alpha = a / (a + 0.0001)
    p = cv2.moments(alpha)
    scale = p["m00"] + 1e-12
    x = p["m10"] / scale
    y = p["m01"] / scale
    z = complex(x, y)
    yy, xx = np.indices(alpha.shape, dtype=np.float32)
    d = (xx + 1j * yy - z) / 22
    w = alpha / scale
    second = (w * d**2).sum()
    third = (w * d**3).sum()
    fourth = (w * d**4).sum()
    return np.asarray(
        [
            left + x,
            top + y,
            p["m00"],
            second.real,
            second.imag,
            third.real,
            third.imag,
            fourth.real,
            fourth.imag,
            (w * (d.real**2 + d.imag**2)).sum(),
        ],
        dtype="f",
    )


def read(rgb):
    return np.stack([measure(c) for c in silhouettes(rgb)])
