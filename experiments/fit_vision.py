"""Fit the simulation-only vision heads from rendered training pairs."""

from pathlib import Path
import sys
import argparse
import json
import numpy as np
import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from sim_policy.vision import decode, mlp  # noqa: E402


def pack(net, prefix, w):
    for i, layer in enumerate([net[0], net[2], net[4]]):
        w[prefix + str(i) + "w"] = layer.weight.detach().numpy().T
        w[prefix + str(i) + "b"] = layer.bias.detach().numpy()


def layer(n, width):
    return nn.Sequential(
        nn.Linear(n, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, 3),
    )


def train_model(task, args):
    d = np.load(args.samples / (task + ".npz"))
    n = (len(d["xy"]) * 4 // 5) * 2
    src = d["start"].reshape(-1, 10).astype("f")
    nxt = d["later"].reshape(-1, 10).astype("f")
    truth = (d["xy"].reshape(-1, 3) * [1, 1, 180 / np.pi]).astype("f")
    z = src[:n]
    xm = np.median(z, axis=0)
    xs = (np.percentile(abs(z - xm), 75, axis=0) + 1e-6).astype("f")
    design = np.column_stack((z[:, :2], np.ones(n)))
    reg = np.linalg.lstsq(design, truth[:n], rcond=None)[0].astype("f")
    prior = src[:, :2] @ reg[:2] + reg[-1]
    residual = truth - prior
    ys = np.percentile(abs(residual[:n]), 75, axis=0).astype("f")
    w = dict(xm=xm, xs=xs, ys=ys, linear=reg[:2], bias=reg[-1])
    trainx = torch.tensor((src - xm) / xs)
    trainy = torch.tensor(residual / ys)
    net = layer(10, 96)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-4)
    epochs = 280
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    for ep in range(epochs):
        for rows in torch.randperm(n).split(256):
            err = net(trainx[rows]) - trainy[rows]
            loss = (err.square() + 0.001).sqrt().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
    pack(net, "reg", w)
    first = decode(src, w)
    later = decode(nxt, w)

    def scores(q):
        ab = np.abs(q[n:] - truth[n:])
        return np.round(np.percentile(ab, [50, 90, 99], axis=0), 4).tolist()

    print(
        task, "clear error", scores(first), "occluded error", scores(later), flush=True
    )
    # Learn how much to update from new observations. Train on both actual
    # prediction errors and perturbed histories with changed object positions.
    scale = np.sqrt(np.mean((first[:n] - truth[:n]) ** 2, 0)).clip(0.01)
    w["gate_scale"] = scale
    feat0 = torch.tensor(np.tanh((nxt - xm) / xs * 0.3))
    feat1 = torch.tensor(np.tanh((src - xm) / xs * 0.3))
    baseerr = torch.tensor((first - truth) / scale)
    after = torch.tensor((later - truth) / scale)
    net = layer(13, 48)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    epochs = 100
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    for ep in range(epochs):
        for ids in torch.randperm(n).split(320):
            init = baseerr[ids] + torch.randn(len(ids), 3) * torch.rand(len(ids), 1) * 4
            choose = torch.rand(len(ids), 1) < 0.25
            current = torch.where(choose, baseerr[ids], after[ids])
            f = torch.where(choose, feat1[ids], feat0[ids])
            diff = current - init
            gate = 0.5 + 0.5 * torch.tanh(
                net(torch.cat((f, torch.log1p(abs(diff))), 1))
            )
            loss = (init + gate * diff).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
    pack(net, "blend", w)
    delta = later - first
    feats = np.concatenate((feat0.numpy(), np.log1p(abs(delta / scale))), axis=-1)
    fused = first + (0.5 + 0.5 * np.tanh(mlp(feats, w, "blend"))) * delta
    print(task, "updated estimate", scores(fused), flush=True)
    np.savez_compressed(args.out / (task + ".npz"), **w)
    return dict(
        scene=task,
        train_layouts=n // 2,
        validation_layouts=len(src) // 2 - n // 2,
        percentiles=[50, 90, 99],
        units=["mm", "mm", "degrees"],
        initial=scores(first),
        occluded_unfused=scores(later),
        occluded_fused=scores(fused),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, default=root / "sim_policy")
    p.add_argument("--task", choices=["stack", "sort", "both"], default="both")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for t, seed in [("stack", 2904), ("sort", 2905)]:
        if args.task not in ("both", t):
            continue
        torch.manual_seed(seed)
        report = train_model(t, args)
        (args.out / (t + "-fit.json")).write_text(json.dumps(report, indent=2))
