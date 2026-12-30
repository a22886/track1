"""CPU inference from the exported PyTorch convolutions. No training imports."""

from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np


@lru_cache(1)
def weights():
    with np.load(Path(__file__).with_name("vision.npz"), allow_pickle=False) as f:
        if int(f["version"]) != 1:
            raise ValueError("Unsupported visual model")
        return dict(f)


def ink_map(tile):
    # Both black and white ink reduce chroma relative to the colored plastic.
    chroma = np.ptp(tile, axis=2).astype("f")
    level = np.partition(chroma.ravel(), int(chroma.size * 0.79))[
        int(chroma.size * 0.79)
    ]
    return np.clip((1 - chroma / max(26.0, float(level)) - 0.09) * 1.28, 0, 1).astype(
        "f"
    )


def vector(uv):
    return (np.asarray(uv, np.float32) - [327.46, 260.84]) / [72.0, 65.0]


def network(x, name, aux=None, params=None):
    p = weights() if params is None else params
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


def quadrant(a, b, params=None):
    left = np.stack([np.rot90(a, k) for k in range(4)])
    right = np.broadcast_to(b, left.shape)
    z = network(np.stack([left, right, abs(left - right)], 1), "pair", params=params)
    return softmax(np.r_[z[:, 0], z[:, 1].mean()])
