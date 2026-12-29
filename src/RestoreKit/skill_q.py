"""Learned relative-motion policy. Compatible with a NumPy-only console."""

from functools import lru_cache
from pathlib import Path

import numpy as np

SHAPE = (6, 7, 5, 3, 3, 2)
NAMES = (
    "EXTEND",
    "RETRACT",
    "FORWARD",
    "BACK",
    "LIFT",
    "LOWER",
    "OPEN",
    "CLOSE",
    "HOLD",
    "DONE",
)
DELTA = np.vstack([np.eye(4, dtype=int), -np.eye(4, dtype=int)])[
    np.array([0, 4, 1, 5, 2, 6, 3, 7])
]
DELTA = np.vstack((DELTA, np.zeros((2, 4), int)))


def code(state):
    return np.ravel_multi_index(tuple(state.T), SHAPE)


def inputs(state):
    return np.concatenate(
        [np.eye(n, dtype="f")[state[:, i]] for i, n in enumerate(SHAPE)], axis=1
    )


@lru_cache(3)
def weights(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def predict(w, state):
    x = inputs(state)
    for i in range(3):
        x = x @ w[f"net.{2 * i}.weight"].T + w[f"net.{2 * i}.bias"]
        if i != 2:
            x = x / (1.0 + np.exp(np.clip(-x, -60, 60)))
    return x


def select(state, path):
    w = weights(Path(path))
    values = predict(w, np.asarray(state, dtype=int)[None])[0]
    if not np.isfinite(values).all():
        raise ValueError("Invalid lower Q output")
    # HOLD leaves the discrete input unchanged forever. Select the
    # highest-valued action which actually advances the state, or DONE.
    xyz = np.asarray(state[:4]) + DELTA
    valid = ((xyz >= 0) & (xyz < SHAPE[:4])).all(axis=1)
    valid[NAMES.index("HOLD")] = False
    return int(np.argmax(np.where(valid, values, -np.inf))), values
