"""Unmasked autoregressive actor. No plan proposal, search, ranking or retry."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .actor_input import PARK, PIXELS, PLACE, RELEASE, STOP, dist, encode, reach_bits
from .photo import mark_turn, wrap


@lru_cache(maxsize=2)
def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def logits(w, obs):
    def layer(name, x):
        x = x.astype("f")
        y = x @ w[name + ".0.weight"].T + w[name + ".0.bias"]
        y = y / (1 + np.exp(np.clip(-y, -70, 70)))
        return y @ w[name + ".2.weight"].T + w[name + ".2.bias"]

    def add(a, b):
        return np.concatenate(
            [a, np.broadcast_to(b[:, None], a.shape[:2] + (b.shape[-1],))], -1
        )

    obj, c, img = obs
    f = layer("obj", add(obj, c))
    pool = f.max(1)
    scene = np.concatenate([pool, c], 1)
    tokens = layer("local", add(f, pool)).transpose(0, 2, 1).reshape(len(f), -1)
    return np.concatenate([tokens, layer("global_head", scene)], 1), layer(
        "xy", add(img, c)
    )[:, :, 0]


def observation(live, goal):
    keys = sorted(goal["poses"])
    if sorted(live["poses"]) != keys or not 2 <= len(keys) <= 6:
        raise ValueError("PPO requires 2-6 matching, visible colors")

    def positions(scene):
        x = np.zeros((1, 6, 4), "f")
        x[0, :, 2] = -1
        x[0, : len(keys)] = [scene["poses"][k][:4] for k in keys]
        if not np.isfinite(x).all():
            raise ValueError("Invalid perception")
        return x

    s, g = positions(live), positions(goal)
    turns = [mark_turn(live, goal, k) for k in keys]
    for i, k in enumerate(keys):
        if abs((live["hue"][k] - goal["hue"][k] + 90) % 180 - 90) > 11:
            raise ValueError("Color changed: " + k)
        s[0, i, 3] = turns[i] if turns[i] is not None else wrap(g[0, i, 3] - s[0, i, 3])
    g[0, :, 3] = 0
    return s, g, keys, turns


def generate(w, s, g):
    """Run until the model terminates the command with RELEASE or STOP.
    The only state between tokens is the gripper, object and aim register.
    Invalid token sequences are rejected, never edited or resampled.
    """
    h = arm = aim = -1
    trace = []
    for _ in range(3):
        obs = encode(
            s,
            g,
            np.array([h]),
            np.array([arm]),
            np.array([aim]),
            PIXELS,
            np.arange(6)[None],
        )
        u, v = logits(w, obs)
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Invalid policy logits")
        a = int(u[0].argmax())
        entry = dict(id=a, logits=u[0].round(5).tolist())
        if a == PARK:
            entry.update(pixel=int(v[0].argmax()), pixel_logits=v[0].round(5).tolist())
        trace.append(entry)
        if a in (STOP, RELEASE):
            break
        if a < 12:
            h, arm = a % 6, a // 6
        else:
            aim = a
    return trace


def interpret(trace, live, goal, s, g, keys, turns):
    """Validate the single output. Rejection never falls through to a planner."""
    codes = [r["id"] for r in trace]

    def reject(reason):
        raise ValueError(f"PPO {codes} halted: {reason}")

    if codes == [STOP]:
        if np.any(
            (dist(s, g) >= 36) | (s[:, :, 2] != g[:, :, 2]) | (abs(s[:, :, 3]) > 8)
        ):
            reject("premature STOP")
        return None
    if (
        len(codes) != 3
        or codes[0] >= 12
        or codes[1] not in (*range(12, 19), PARK)
        or codes[2] != RELEASE
    ):
        reject("invalid instruction sequence")
    arm, i = divmod(codes[0], 6)
    if i >= len(keys):
        reject("missing object")
    c = keys[i]
    a = np.array([live["poses"][k][:4] for k in keys])
    src = a[i]
    if np.any((dist(a, src) < 144) & (a[:, 2] > src[2])):
        reject("covered object")
    on = None
    dst = np.array(goal["poses"][c][:4], float)
    dst[2] = 0
    if codes[1] == PARK:
        dst[:2] = PIXELS[trace[1]["pixel"]]
    elif codes[1] != PLACE:
        j = codes[1] - 12
        if j >= len(keys) or j == i:
            reject("invalid support")
        on = keys[j]
        dst[:3] = a[j, :3] + [0, 0, 1]
    if dst[2] > 2 or not (reach_bits(src)[arm] and reach_bits(dst)[arm]):
        reject("outside workspace")
    gap = dist(a, dst)
    neighbors = np.arange(len(keys)) != i
    if on is not None:
        if np.any((gap < 144) & (a[:, 2] >= dst[2])):
            reject("covered support")
        neighbors &= gap >= 144
    if np.any((gap < 69**2) & neighbors):
        reject("insufficient lateral clearance")
    v = dst[:2] - src[:2]
    diff = a[:, :2] - src[:2]
    t = np.clip(diff @ v / max(1.0, v @ v), 0, 1)
    if np.any(
        (np.linalg.norm(diff - t[:, None] * v, axis=1) < 46)
        & (a[:, 2] >= 2)
        & (np.arange(len(a)) != i)
    ):
        reject("third tier in path")
    trace[0]["token"] = "PICK " + ["LEFT ", "RIGHT "][arm] + c
    trace[1]["token"] = (
        "STACK " + on
        if on
        else ("PARK %d %d" % tuple(dst[:2]) if codes[1] == PARK else "PLACE_GOAL")
    )
    trace[2]["token"] = "RELEASE"
    return dict(
        color=c,
        arm=arm,
        src=src.tolist(),
        dst=dst.tolist(),
        on=on,
        mark_turn=turns[i],
        actor="PPO",
        tokens=trace,
    )


def decide(live, goal, path, record=None):
    s, g, keys, turns = observation(live, goal)
    trace = generate(load(Path(path)), s, g)
    if record is not None:
        record.extend(trace)
    if trace[0]["id"] == STOP:
        trace[0]["token"] = "STOP"
    return interpret(trace, live, goal, s, g, keys, turns)
