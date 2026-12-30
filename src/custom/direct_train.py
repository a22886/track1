"""On-policy PPO. No demonstrations, teacher actions, search, afterstates or action masks."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch as t
from torch import nn

from direct_world import PARK, World, scenes


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()

        def chain(*widths):
            layers = []
            for i, (a, b) in enumerate(zip(widths, widths[1:])):
                if i:
                    layers.append(nn.SiLU())
                layers.append(nn.Linear(a, b))
            return nn.Sequential(*layers)

        self.obj = chain(30, 64, 48)
        self.local = chain(96, 64, 3)
        self.global_head = chain(52, 64, 4)
        self.critic = chain(52, 96, 64, 1)
        self.xy = chain(12, 16, 1)

    def forward(self, obs):
        obj, c, img = obs

        def add(a, b):
            return t.cat([a, b[:, None].expand(-1, a.shape[1], -1)], -1)

        f = self.obj(add(obj, c))
        pool = f.amax(1)
        scene = t.cat([pool, c], -1)
        tokens = self.local(add(f, pool)).transpose(1, 2).flatten(1)
        cmd = t.cat([tokens, self.global_head(scene)], -1)
        return cmd, self.xy(add(img, c)).squeeze(-1), self.critic(scene).squeeze(1)


def distribution(logits):
    lp = logits.log_softmax(1)
    return lp, -(lp.exp() * lp).sum(1)


def choose(z):
    return (z - t.empty_like(z).exponential_().log()).argmax(1)


def prob(lp, action):
    return lp.gather(1, action[:, None]).squeeze(1)


def rollout_step(agent, w):
    obs = w.obs()
    u, v, value = agent(obs)
    a, p = choose(u), choose(v)
    log = prob(u.log_softmax(1), a) + (a == PARK) * prob(v.log_softmax(1), p)
    reward, end, success, legal, drop = w.step(a, p)
    return (*obs, a, p, log, value, reward, end, success, legal, drop)


def update(agent, opt, x, ent):
    a, p, log, adv, ret = x[3:]
    u, v, value = agent(x[:3])
    lp, e = distribution(u)
    pp, f = distribution(v)
    ratio = (prob(lp, a) + (a == PARK) * prob(pp, p) - log).exp()
    gain = t.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv).mean()
    entropy = (e + lp[:, PARK].exp() * f).mean()
    mse = (value - ret).square().mean()
    loss = -gain + 0.35 * mse - ent * entropy
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
    opt.step()
    return t.stack([gain.detach(), entropy.detach(), mse.detach(), grad])


@t.no_grad()
def evaluate(model, bank, sz=512):
    w = World(sz, bank, 36)
    w.s, w.g = bank[:sz].unbind(1)
    ok = t.zeros_like(w.i, dtype=t.bool)
    illegal = ok.clone()
    for i in range(28):
        a, p, _ = model(w.obs())
        r, end, stop, valid, drop = w.step(a.argmax(1), p.argmax(1))
        illegal |= (~valid) & (~ok)
        ok |= stop & (~illegal)
    return [float(ok.float().mean()), float(illegal.float().mean())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=91821)
    ap.add_argument("--steps", type=int, default=1100)
    ap.add_argument("--batch", type=int, default=768)
    ap.add_argument("--lr", type=float, default=0.0024)
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--towers", action="store_true")
    ap.add_argument("--visibility", type=Path)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    t.set_num_threads(4)
    t.manual_seed(a.seed)
    dev = a.device
    t.set_float32_matmul_precision("high")
    model = ActorCritic().to(dev)
    if a.resume:
        model.load_state_dict(
            {k: t.from_numpy(v) for k, v in np.load(a.resume).items()}
        )
    opt = t.optim.AdamW(model.parameters(), lr=a.lr, eps=1e-5, weight_decay=0.0001)
    ref = nn.utils.parameters_to_vector(model.parameters()).detach()
    conf = dict(
        settings=vars(a),
        model=str(model),
        torch=str(t.__version__),
        device=t.cuda.get_device_name() if dev == "cuda" else dev,
        params=ref.numel(),
        gamma=0.97,
        gae=0.94,
        clip=0.2,
        optimizer="AdamW",
        minibatches=4,
    )
    (a.out / "params.json").write_text(json.dumps(conf, default=str, indent=2))

    def save(i):
        np.savez_compressed(
            a.out / f"{i:04}.npz",
            **{k: x.cpu().numpy() for k, x in model.state_dict().items()},
        )

    save(0)
    begin = time.time()
    train = [scenes(i, 8192, a.seed + i, a.towers).to(dev) for i in range(2, 7)]
    test = [scenes(i, 1024, a.seed + 20000 + i).to(dev) for i in range(2, 7)]
    w = World(a.batch, t.cat(train, 0))
    if a.visibility:
        samples = json.loads(a.visibility.read_text())
        assert np.array_equal(w.grid.cpu().numpy(), [[p["x"], p["y"]] for p in samples])
        w.visibility = t.tensor([np.mean(p["observed"]) for p in samples], device=dev)
        w.blind = t.zeros_like(w.i, dtype=t.bool)
    log = open(a.out / "progress.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(
        "iter samples seconds level reward solved_per_step valid releases entropy critic_mse delta_l2 eval2 eval3 eval4 eval5 eval6".split()
    )
    print("bank ready", time.time() - begin)
    last = None
    for i in range(a.steps + 1):
        progress = i / a.steps
        level = min(6, 2 + int(progress * 10)) if not a.resume else 6
        if i == 0 or level != last:
            w.bank = t.cat(train[: level - 1] + [train[level - 2]] * 2, 0)
            w.reset()
        last = level
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - 0.85 * progress)
        if i % 50 == 0 or i == a.steps:
            vals = [round(evaluate(model, b)[0], 4) for b in test]
            delta = float(
                (
                    nn.utils.parameters_to_vector(model.parameters()).detach() - ref
                ).norm()
            )
            print(i, "eval", vals, "time", round(time.time() - begin, 1), flush=True)
            if i:
                save(i)
        if i == a.steps:
            writer.writerow(
                [
                    i,
                    i * a.n * a.batch,
                    round(time.time() - begin, 2),
                    level,
                    *([""] * 6),
                    delta,
                    *vals,
                ]
            )
            break
        with t.no_grad():
            trajectory = [rollout_step(model, w) for _ in range(a.n)]
            data = [t.stack(z) for z in zip(*trajectory)]
            _, _, nxt = model(w.obs())
            _, _, _, _, _, _, base, r, end, suc, legal, drop = data
            adv = t.zeros_like(r)
            carry = 0
            for j in range(a.n - 1, -1, -1):
                carry = r[j] - base[j] + 0.97 * (~end[j]) * (nxt + 0.94 * carry)
                adv[j] = carry
                nxt = base[j]
            x = [
                y.flatten(0, 1)
                for y in data[:6]
                + [(adv - adv.mean()) / (adv.std() + 1e-6), base + adv]
            ]
        for _ in range(a.epoch):
            for idx in t.randperm(len(x[0]), device=dev).chunk(4):
                stats = update(
                    model,
                    opt,
                    [v.index_select(0, idx) for v in x],
                    0.027 - 0.023 * progress,
                )
        if i % 10 == 0:
            m = t.stack(
                [
                    r.mean(),
                    suc.float().mean(),
                    legal.float().mean(),
                    drop.float().mean(),
                    stats[1],
                    stats[2],
                ]
            ).tolist()
            writer.writerow(
                [
                    i,
                    (i + 1) * a.n * a.batch,
                    round(time.time() - begin, 2),
                    level,
                    *m,
                    delta,
                    *vals,
                ]
            )
            log.flush()
            if i % 50 == 0:
                print("stats", np.round(m, 3))
    log.close()


if __name__ == "__main__":
    main()
