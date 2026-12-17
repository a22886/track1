"""Locate the red and green cubes in the Sort front-camera image."""

import cv2
import numpy as np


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
        if not 420 < area < 5200:
            raise MissingCube(f"Unreliable {name} cube region ({area:.0f} pixels)")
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


def sorted_ok(front):
    """Data-quality check for a final frame: red left, green right, both visible."""
    try:
        uv = _centers(front)
    except MissingCube:
        return False
    return bool(uv[0, 0] < 150.0 and uv[1, 0] > 480.0)
