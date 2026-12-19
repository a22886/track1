"""Read the same grid coordinates as the direct task entries."""

import cv2
import numpy as np


def register(rgb):
    from ..Lower.policy_camera import register as register_front

    return register_front(rgb)[0]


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
