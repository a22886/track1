"""Learned image pose estimator. Runtime uses only NumPy and OpenCV."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from .measure import read


@lru_cache(None)
def weights(name):
    with np.load(Path(__file__).with_name(name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def mlp(x, w, prefix):
    for i in range(3):
        x = x @ w[prefix + str(i) + "w"] + w[prefix + str(i) + "b"]
        if i < 2:
            x = np.tanh(x)
    return x


def decode(x, w):
    z = (x - w["xm"]) / w["xs"]
    prior = x[..., :2] @ w["linear"] + w["bias"]
    return mlp(z, w, "reg") * w["ys"] + prior


def estimate(rgb, task, previous=None):
    w = weights("sort" if task == "sort" else "stack")
    x = read(rgb)[: 1 if task == "lift" else 2]
    pred = decode(x, w)
    if previous is None:
        return pred
    scale = w["gate_scale"]
    delta = pred - previous
    features = np.concatenate(
        (np.tanh((x - w["xm"]) / w["xs"] * 0.3), np.log1p(np.abs(delta / scale))), -1
    )
    gate = 0.5 + 0.5 * np.tanh(mlp(features, w, "blend"))
    return previous + gate * delta
