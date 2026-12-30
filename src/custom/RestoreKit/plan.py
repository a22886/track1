"""Feasible transfers scored with the trained Atomic Q network, in NumPy."""

import numpy as np
from .photo import W, wrap, mark_turn

POS = 6.0
ANGLE = 8.0


def sq(a, b):
    return np.sum((a[..., :2] - b[..., :2]) ** 2, axis=-1)


def reach(p, margin=0.0):
    x, y = p[..., 0], p[..., 1]

    def arm(d):
        return (
            (x >= 120 + margin)
            & (x <= 270 - margin)
            & (y >= -98 + margin)
            & (y <= 422 - margin)
            & ((x - 58) ** 2 + d * d >= (100 + margin) ** 2)
            & ((x - 48) ** 2 + d * d <= (220 - margin) ** 2)
            & (np.abs(d) < 2.19 * (x - 58) - 2.41 * margin)
        )

    return arm(y - 300).astype(int) + 2 * arm(y).astype(int)


def features(s, g, mark_wrong=None):
    h = s[..., 2]
    gh = g[..., 2]
    col = sq(s[:, :, None], s[:, None]) < 12**2
    tgt = sq(g[:, :, None], g[:, None]) < 12**2
    cover = col & (h[:, None, :] > h[:, :, None])
    above = cover.any(2)
    need = tgt & (gh[:, None, :] < gh[:, :, None])
    d = sq(s, g)
    aligned = d < POS**2
    same = aligned & (h == gh) & (abs(wrap(s[..., 3] - g[..., 3])) <= ANGLE)
    if mark_wrong is not None:
        same &= ~mark_wrong
    correct = same & ~(need & ~same[:, None, :]).any(2)
    wrong = ~correct
    rs, rg = reach(s), reach(g)
    crossing = (rs & rg) == 0
    pending = (need & ~correct[:, None, :]).any(-1)
    obstacle = (sq(g[:, :, None], s[:, None]) < 64**2) & ~need
    eye = np.eye(h.shape[1], dtype=bool)
    blocked = (obstacle & ~eye).any(-1)
    ready = ~blocked & ~pending
    hand = (rs == 3) & wrong
    loose = wrong & ~above
    conflict = obstacle & wrong[:, None, :] & ~eye
    masks = [
        np.ones_like(wrong),
        wrong,
        correct,
        above,
        above & wrong,
        crossing,
        crossing & loose,
        hand,
        hand & ~above,
        ready & loose,
        ready & loose & ~crossing,
        pending & wrong,
        blocked & wrong,
        conflict.any(1),
        gh > 0,
        h >= 2,
        (h >= 2) & wrong,
        aligned & wrong,
        (h != gh) & wrong,
        cover.any(1) & wrong,
        (rg == 3) & wrong,
        (cover & crossing[:, :, None]).any(1),
        (conflict & wrong[:, :, None]).any(1),
        np.clip(d / 100000, 0, 1) * wrong,
    ]
    return np.stack([m.sum(-1) for m in masks], axis=1).astype("f"), correct, above


def linear(x, name):
    return x @ W["q" + name + ".weight"].T + W["q" + name + ".bias"]


def silu(x):
    return x / (1.0 + np.exp(np.clip(-x, -80, 80)))


def scores(f):
    z = silu(linear(silu(linear(f, "trunk.0")), "trunk.2"))
    return linear(z, "base") + 0.22 * linear(z, "offset")


def array(scene, keys):
    return np.array([scene["poses"][k][:4] for k in keys], float)


def validate(scene):
    keys = sorted(scene["poses"])
    a = array(scene, keys)
    if not np.isfinite(a).all() or not 2 <= len(a) <= 6:
        raise ValueError("Need visible blocks")
    for i, k in enumerate(keys):
        if not reach(a[i]):
            raise ValueError(f"{k} outside shared calibration. Move inward and retake.")
        near = sq(a, a[i])
        if np.any((near > 12**2) & (near < 64**2)):
            raise ValueError("Leave 65 mm between different towers")
    return a


def decide(live, goal):
    keys = sorted(goal["poses"])
    if sorted(live["poses"]) != keys:
        raise ValueError("Missing or extra colors")
    g = validate(goal)
    s = validate(live)
    for c in keys:
        if abs((live["hue"][c] - goal["hue"][c] + 90) % 180 - 90) > 11:
            raise ValueError("Color changed: " + c)
    turns = {c: mark_turn(live, goal, c) for c in keys}
    mark_wrong = np.array(
        [turns[c] is not None and abs(turns[c]) > ANGLE for c in keys]
    )
    _, correct, above = features(s[None], g[None], mark_wrong[None])
    ok, above = correct[0], above[0]
    if ok.all():
        return None
    # Resampled landing space, including the narrow handover area. Only choose
    # reachable, free endpoints, with no sweep over a neighboring third tier.
    rng = np.random.default_rng(71329)
    pts = rng.uniform([132, -45], [253, 345], (1800, 2))
    pts[:96] = rng.uniform([137, 100], [192, 200], (96, 2))
    # Keep a temporary landing reachable even with perception and release error.
    pts = pts[(reach(pts) > 0) & (reach(pts, margin=5.0) == reach(pts))]
    all_pts = pts
    pts = pts[
        (reach(pts) > 0)
        & (np.min(sq(pts[:, None], s), axis=1) > 69**2)
        & (np.min(sq(pts[:, None], g), axis=1) > 66**2)
    ]
    samples = []
    for zone in [3, 1, 2]:
        pool = pts[reach(pts) == zone]
        if len(pool):
            samples.extend(pool[:4])
    states = []
    choices = []
    for i, c in enumerate(keys):
        if above[i] or ok[i]:
            continue
        dst = []
        if g[i, 2] == 0:
            if all(j == i or sq(g[i], p) >= 64**2 for j, p in enumerate(s)):
                dst.append((g[i].copy(), None))
        else:
            j = next(
                (
                    j
                    for j, z in enumerate(g)
                    if z[2] == g[i, 2] - 1 and sq(g[i], z) < 12**2
                ),
                None,
            )
            if (
                j is not None
                and ok[j]
                and all(
                    index == i or p[2] <= s[j, 2] or sq(p, s[j]) > 12**2
                    for index, p in enumerate(s)
                )
            ):
                dst.append((np.r_[s[j, :2], g[i, 2:]], keys[j]))
        for pt in samples:
            dst.append((np.r_[pt, 0, g[i, 3]], None))
        # A dense layout may have no full-size buffer. A short move can
        # vacate the needed clearance while overlapping its own old footprint.
        if not samples or not any(reach(p) & reach(s[i]) for p in samples):
            other = np.arange(len(s)) != i
            spare = all_pts[
                ((reach(all_pts) & reach(s[i])) > 0)
                & (sq(all_pts, s[i]) > 18**2)
                & (np.min(sq(all_pts[:, None], s[other]), axis=1) > 70**2)
                & (np.min(sq(all_pts[:, None], g[other]), axis=1) > 70**2)
            ]
            if len(spare):
                pt = spare[np.argmin(sq(spare, g[i]))]
                dst.append((np.r_[pt, 0, g[i, 3]], None))
        for dest, on in dst:
            # Leave room for the observed residual after opening the fingers.
            # The support column is the only exception to lateral clearance.
            gap = sq(s, dest)
            support = (gap < 12**2) if on is not None else np.zeros(len(s), bool)
            if np.any((gap < 69**2) & ~support & (np.arange(len(s)) != i)):
                continue
            shared = int(reach(dest) & reach(s[i]))
            if not shared:
                continue
            v = dest[:2] - s[i, :2]
            delta = s[:, :2] - s[i, :2]
            t = np.clip(delta @ v / max(1, float(v @ v)), 0, 1)
            if np.any(
                (np.linalg.norm(delta - t[:, None] * v, axis=1) < 46)
                & (s[:, 2] >= 2)
                & (np.arange(len(s)) != i)
            ):
                continue
            after = s.copy()
            after[i] = dest
            states.append(after)
            arms = [a for a in range(2) if shared & (1 << a)]
            arm = min(
                arms,
                key=lambda a: abs(s[i, 1] - 300 * (1 - a))
                + abs(dest[1] - 300 * (1 - a)),
            )
            choices.append(
                dict(
                    color=c,
                    arm=arm,
                    src=s[i].tolist(),
                    dst=dest.tolist(),
                    on=on,
                    mark_turn=turns[c],
                )
            )
    if not states:
        raise ValueError(
            "No clear reachable transfer. Spread the loose blocks before retrying."
        )
    a = np.stack(states)
    remaining = np.tile(mark_wrong, (len(a), 1))
    remaining[np.arange(len(a)), [keys.index(m["color"]) for m in choices]] = False
    f, _, _ = features(a, np.broadcast_to(g, a.shape), remaining)
    q = scores(f)
    values = (
        q[:, 0] + q[np.arange(len(a)), [2 if x["on"] else 1 for x in choices]] + q[:, 3]
    )
    best = int(np.argmax(values))
    return dict(**choices[best], q=q[best].round(4).tolist(), choices=len(choices))
