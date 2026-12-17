"""Register the four intersections from the course demonstration grid."""

import cv2
import numpy as np
from .photo import W


def register(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    src, dst = [], []
    for (x, y), tile in zip(W["anchors"], W["grid"]):
        patch = gray[y - 80 : y + 80, x - 80 : x + 80]
        match = cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(match)
        if score >= 0.60:
            src.append([x, y])
            dst.append([x + u - 48, y + v - 48])
    if len(src) < 3:
        raise ValueError("Front view: show the table grid and both central lines")
    affine, inliers = cv2.estimateAffinePartial2D(
        np.array(src, float), np.array(dst, float), ransacReprojThreshold=4.0
    )
    if (
        affine is None
        or inliers.sum() < 3
        or not 0.86 < np.linalg.det(affine[:, :2]) < 1.16
    ):
        raise ValueError("Front grid geometry inconsistent; check camera position")
    return affine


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


def wrist_evidence(image, color):
    if image is None or image.shape != (480, 640, 3):
        return False
    h, s, v = cv2.split(cv2.cvtColor(image[100:460:3, 80:560:3], cv2.COLOR_RGB2HSV))
    selected = ((h < 9) | (h >= 170)) if color == "R" else ((h >= 35) & (h <= 85))
    return float(np.mean(selected & (s > 50) & (v > 40))) > 0.02
