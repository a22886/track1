"""Held-out, unsolved scenes. Fail at the first invalid token. No retries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch as t

from direct_train import ActorCritic
from direct_world import World, dist, reach_bits, scenes
from RestoreKit.direct import logits


def heldout(n, size, seed):
    a = scenes(n, size * 5, seed).numpy()
    valid = np.ones(len(a), bool)
    for x in [a[:, 0, :n], a[:, 1, :n]]:
        h = x[:, :, 2]
        d = dist(x[:, :, None, :], x[:, None, :, :])
        valid &= reach_bits(x).any(-1).all(1)
        valid &= ((d < 1) | (d >= 69**2)).all((1, 2))
        valid &= (h <= 2).all(1)
        valid &= (
            (h == 0) | ((d < 1) & (h[:, :, None] == h[:, None, :] + 1)).any(2)
        ).all(1)
        valid &= (((d < 1) & (h[:, :, None] == h[:, None, :])).sum(2) == 1).all(1)
    s, g = a[:, 0], a[:, 1]
    valid &= (
        (dist(s, g) >= 36) | (abs(s[:, :, 3]) > 8) | (s[:, :, 2] != g[:, :, 2])
    ).any(1)
    bank = t.from_numpy(a[valid][:size])
    assert len(bank) == size
    return bank


@t.no_grad()
def test(weights, bank, readability):
    w = World(len(bank), bank, horizon=40)
    w.s, w.g = bank.unbind(1)
    t.manual_seed(8883)
    w.visibility = readability
    w.blind = t.zeros_like(w.i, dtype=t.bool)
    net = ActorCritic()
    net.load_state_dict({k: t.from_numpy(v) for k, v in weights.items()})
    active = t.ones(len(bank), dtype=t.bool)
    counts = dict(success=0, invalid=0, invisible=0)
    maxdiff = 0
    for k in range(31):
        o = w.obs()
        u, v, _ = net(o)
        if k < 3:
            u2, v2 = logits(weights, [z.numpy() for z in o])
            maxdiff = max(
                maxdiff,
                float(abs(u.numpy() - u2).max()),
                float(abs(v.numpy() - v2).max()),
            )
            assert maxdiff < 0.001
        action = u.argmax(1)
        _, end, stop, valid, _ = w.step(action, v.argmax(1))
        bad = ~valid
        counts["invalid"] += int((active & bad).sum())
        counts["success"] += int((active & stop).sum())
        counts["invisible"] += int((active & end & (~stop)).sum())
        active &= ~(end | bad)
    counts.update(timeout=int(active.sum()))
    assert sum(counts.values()) == len(bank)
    return dict(**counts, max_logit_error=maxdiff)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--visibility", type=Path, default=Path("Direct/visibility.json"))
    args = p.parse_args()
    t.set_num_threads(3)
    read = t.tensor(
        [np.mean(d["observed"]) for d in json.loads(args.visibility.read_text())]
    )
    bank = {n: heldout(n, 512, 804213 + n) for n in range(2, 7)}
    data = dict(trials_per_size=512, seed_base=804213, limit=31, models={})
    for m in args.models:
        with np.load(m) as f:
            result = {n: test(dict(f), b, read) for n, b in bank.items()}
        print(m.name, [v["success"] for v in result.values()])
        data["models"][m.name] = dict(
            sha256=hashlib.sha256(m.read_bytes()).hexdigest(), sizes=result
        )
    args.out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
