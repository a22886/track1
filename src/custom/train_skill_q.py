"""Off-policy Q learning in a contact/clearance simulator and neural Q compression.
No demonstration actions, precomputed action sequence, or legal-action mask.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from RestoreKit.skill_q import DELTA, NAMES, SHAPE, code, inputs, predict


def interact(s, a, rng):
    # Independent axes for the base deployment, translation along the
    # observed displacement, height above the contact plane, and aperture.
    xyz = s[:, :4] + DELTA[a]
    d, x, z, g = xyz.T
    contact, obstacle, lag = s[:, 4:].T
    beyond = ((xyz < 0) | (xyz >= SHAPE[:4])).any(1)
    moving = a < 8
    sideways = a < 4
    down = a == 5
    holding = contact == 1
    # A swept volume intersects the neighbouring stack or the parked arm.
    impact = (sideways & (z < np.where(a < 2, 4, 3 + obstacle))) | ((a < 2) & holding)
    # The free fingers need space to straddle the object.
    impact |= down & (z == 0) & (g < 2) & (~holding)
    impact |= down & (d != 5)
    impact |= (a == 4) & (z == 1) & (g != 2) & (~holding)
    impact |= (a == 7) & (g == 0) & (z == 0) & (contact == 2)
    # Measured lag can require more than one control interval to settle.
    invalid = beyond | impact | (lag.astype(bool) & moving)
    grasp = (a == 7) & (g == 0) & (z == 0) & (x == 0) & (d == 5) & (contact == 0)
    opening = holding & (g > 0)
    placed = opening & (x == 6) & (z == 0) & (d == 5)
    drop = opening & (~placed)
    failed = drop | invalid
    solved = (a == 9) & (contact == 2) & (d == 0) & (lag == 0)
    # No reward for following a specified sequence. Credit physical events,
    # penalise impacts, premature stops, lost payload and elapsed control time.
    reward = np.full(len(s), -0.042, dtype="f")
    reward += 1.5 * grasp + 2.0 * placed + 5.0 * solved
    reward = np.where(failed | ((a == 9) & (~solved)), -2.5, reward)
    done = failed | (a == 9)
    after = s.copy()
    after[:, :4] = np.clip(xyz, 0, np.subtract(SHAPE[:4], 1))
    after[:, 4] = np.where(grasp, 1, np.where(placed, 2, contact))
    prob = np.where(a == 8, 0.08, np.where(sideways, 0.12, 0.06))
    after[:, 6] = rng.random(len(s)) < prob
    return after, reward, done, solved


def test(policy, seed, n=256, perturb=False):
    rng = np.random.default_rng(seed)
    s = np.tile([0, 0, 4, 2, 0, 0, 0], (n, 1))
    s[:, 5] = np.arange(n) % 2
    if perturb:
        s[:, 3] = rng.integers(0, 3, n)
        s[:, 1] = rng.integers(0, 7, n)
        s[:, 6] = rng.integers(0, 2, n)
    live = np.ones(n, bool)
    success = np.zeros(n, bool)
    totals = np.zeros(n)
    for _ in range(95):
        a = policy(s)
        s, r, done, ok = interact(s, a, rng)
        totals += live * r
        success |= live & ok
        live &= ~done
        if not live.any():
            break
    return round(float(success.mean()), 6), round(float(totals.mean()), 5)


def train(a):
    import torch as t
    from torch import nn

    t.set_num_threads(3)
    t.manual_seed(a.seed)
    begin = time.perf_counter()
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(a.seed)
    all_s = np.array(list(np.ndindex(SHAPE)))
    # Exploring starts throughout the workspace, including mid-transport.
    valid = ~((all_s[:, 4] == 1) & ((all_s[:, 0] != 5) | (all_s[:, 3] != 0)))
    states = all_s[valid]
    q = np.zeros((len(all_s), len(NAMES)), "f")
    count = np.zeros_like(q)
    log = []
    print("states", len(states))
    for i in range(a.steps + 1):
        if i % 50 == 0 or i == a.steps:

            def policy(s):
                return q[code(s)].argmax(1)

            nominal = test(policy, 9104)
            perturbed = test(policy, 9148, perturb=True)
            z = dict(
                iteration=i,
                interactions=i * len(states),
                success=nominal[0],
                reward=nominal[1],
                shifted=perturbed[0],
                coverage=float((count[valid] > 0).mean()),
                q_norm=float(np.linalg.norm(q)),
                seconds=round(time.perf_counter() - begin, 3),
            )
            if i % 200 == 0:
                print(z, flush=True)
            log.append(z)
        if i == a.steps:
            break
        # One stochastic off-policy transition from every exploring start.
        action = rng.integers(len(NAMES), size=len(states))
        nxt, r, terminal, _ = interact(states, action, rng)
        k = code(states), action
        count[k] += 1
        alpha = 0.8 / (1 + count[k] * 0.017)
        target = r + a.gamma * (~terminal) * q[code(nxt)].max(1)
        q[k] += alpha * (target - q[k])
    with (out / "learning.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0])
        writer.writeheader()
        writer.writerows(log)
    np.savez_compressed(out / "critic.npz", Q=q, counts=count)
    features = t.from_numpy(inputs(states))
    values = t.from_numpy(q[valid])
    best = values.argmax(1)
    model = nn.Sequential(
        nn.Linear(sum(SHAPE), 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, len(NAMES)),
    )
    opt = t.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0001)
    hist = []
    for i in range(a.fit + 1):
        if i % 100 == 0 or i == a.fit:
            w = {"net." + k: v.detach().numpy() for k, v in model.state_dict().items()}
            with t.no_grad():
                preds = model(features)
                err = float((preds - values).square().mean().sqrt())
                agree = float((preds.argmax(1) == best).float().mean())
            table = np.zeros_like(q)
            table[valid] = predict(w, states)

            def pi(s):
                return table[code(s)].argmax(1)

            res = dict(
                update=i,
                rmse=err,
                match=agree,
                nominal=test(pi, 8214)[0],
                shifted=test(pi, 8215, perturb=True)[0],
            )
            hist.append(res)
            if i % 500 == 0:
                print(res)
            if i == a.fit:
                break
        idx = t.randint(len(values), (512,))
        pred = model(features[idx])
        # Distill action ordering as well as the return using only the learned Q values.
        loss = (
            pred - values[idx]
        ).square().mean() + 0.11 * nn.functional.cross_entropy(6 * pred, best[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (a.fit // 2, a.fit * 4 // 5):
            for group in opt.param_groups:
                group["lr"] *= 0.28
    np.savez_compressed(out / "skill.npz", **w)
    summary = dict(
        seed=a.seed,
        gamma=a.gamma,
        steps=a.steps,
        fit=a.fit,
        samples=len(states) * a.steps,
        parameters=sum(p.numel() for p in model.parameters()),
        final=log[-1],
        compression=hist,
        torch=str(t.__version__),
        seconds=time.perf_counter() - begin,
    )
    (out / "train.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=79613)
    p.add_argument("--steps", type=int, default=1900)
    p.add_argument("--fit", type=int, default=4200)
    p.add_argument("--gamma", type=float, default=0.976)
    p.add_argument("--out", type=Path, default=Path("Lower"))
    train(p.parse_args())
