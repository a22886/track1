"""Train the shape and relative face orientation models, export CPU weights."""

import time
import json
import argparse
import copy
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from RestoreKit.vision_net import network
from vision_data import FONTS, ALPH


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        pose = name == "pose"
        ch = [2, 16, 32, 48] if pose else [3, 12, 24, 32]
        self.body = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(i, j, 4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(j),
                    nn.ReLU(),
                )
                for i, j in zip(ch, ch[1:])
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(ch[-1] * 25 + 2 if pose else ch[-1] * 16, 96 if pose else 48),
            nn.ReLU(),
            nn.Linear(96 if pose else 48, 10 if pose else 2),
        )

    def forward(self, x, u=None):
        z = self.body(x).flatten(1)
        if u is not None:
            z = torch.cat((z, u), dim=1)
        return self.head(z)


def batch_pairs(x):
    a = torch.stack([torch.rot90(x[:, 0], k, (-2, -1)) for k in range(4)], dim=1)
    b = x[:, 1:2].expand_as(a)
    return torch.stack([a, b, abs(a - b)], 2).flatten(0, 1)


def combine(z):
    p = z.reshape(-1, 4, 2)
    return torch.cat((p[:, :, 0], p[:, :, 1].mean(dim=1, keepdim=True)), 1)


def predict(model, x, u):
    if u is None:
        return combine(model(batch_pairs(x)))
    return model(x, u)


def lossfn(y, t, name):
    if name == "pair":
        return F.cross_entropy(y, t)
    tilt = ((y[:, 2:4] - t[:, 2:4]) ** 2).sum(dim=1)
    top = t[:, 4] == t[:, 5]
    return (
        0.6 * F.smooth_l1_loss(y[:, :2], t[:, :2], beta=0.22)
        + (torch.where(top, 1.25, 0.6) * tilt).mean()
        + 0.24 * F.cross_entropy(y[:, 4:7], t[:, 4].long())
        + 0.24 * F.cross_entropy(y[:, 7:], t[:, 5].long())
    )


def load(cache, name, k, device):
    with np.load(cache / f"{name}{k}.npz") as f:
        x = torch.from_numpy(f["x"]).to(device)
        u = torch.from_numpy(f["u"]).to(device) if name == "pose" else None
        t = torch.from_numpy(f["y"]).to(device)
    return x, u, t


@torch.no_grad()
def evaluate(net, data, name):
    x, u, t = data
    net.eval()
    outputs = []
    for i in range(0, len(x), 256):
        outputs.append(
            predict(
                net, x[i : i + 256].float() / 255, None if u is None else u[i : i + 256]
            )
        )
    o = torch.cat(outputs)
    m = {"val_loss": float(lossfn(o, t, name))}
    if name == "pair":
        valid = t < 4
        m["top1"] = float((o.argmax(1) == t).float().mean())
        m["turn_acc"] = float((o[valid].argmax(1) == t[valid]).float().mean())
        m["reject_acc"] = float((o[~valid].argmax(1) == 4).float().mean())
    else:

        def angle(x):
            return torch.atan2(x[:, 2], x[:, 3]) * 45 / np.pi

        err = abs((angle(t) - angle(o) + 45) % 90 - 45)
        top = t[:, 4] == t[:, 5]
        m["xy_mm"] = float((2 * (o[:, :2] - t[:, :2])).norm(dim=1).mean())
        m["top_deg"] = float(err[top].mean())
        m["covered_deg"] = float(err[~top].mean())
        m["level_acc"] = float((o[:, 4:7].argmax(1) == t[:, 4]).float().mean())
        m["height_acc"] = float((o[:, 7:].argmax(1) == t[:, 5]).float().mean())
    return {k: round(v, 6) for k, v in m.items()}


def export(net, name, x, u):
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    net = copy.deepcopy(net).cpu().eval()
    params = {}
    for i, layer in enumerate(
        [fuse_conv_bn_eval(a, b) for a, b, _ in net.body] + [net.head[0], net.head[2]]
    ):
        params[name + str(i) + "w"] = layer.weight.detach().numpy()
        params[name + str(i) + "b"] = layer.bias.detach().numpy()
    with torch.no_grad():
        x = x[:32].cpu().float() / 255
        if u is None:
            x = batch_pairs(x)
        else:
            u = u[:32].cpu()
        ref = net(x, u).numpy()
        test = network(x.numpy(), name, None if u is None else u.numpy(), params)
        err = float(np.max(abs(test - ref)))
        if not err < 0.0002:
            raise ValueError(f"Export disagrees {err}")
    return params, err


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(exist_ok=True, parents=True)
    meta = dict(
        seed=a.seed,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(0) if device == "cuda" else device,
        cache_seed=a.data_seed,
        batch=a.batch,
        epochs=a.epochs,
        lr=a.lr,
        weight_decay=0.0003,
        fonts=FONTS,
        alphabets=ALPH,
        optimizer="AdamW",
        schedule="OneCycleLR",
        history={},
    )
    log = a.out / "train.json"
    d = {"version": np.int32(1)}
    for name in ("pose", "pair"):
        t0 = time.time()
        x, u, y = load(a.cache, name, 0, device)
        valid = load(a.cache, name, 1, device)
        net = Net(name).to(device)
        params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(
            net.parameters(), lr=a.lr, weight_decay=0.0003, fused=device == "cuda"
        )
        steps = (len(x) + a.batch - 1) // a.batch
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, a.lr, total_steps=a.epochs * steps, pct_start=0.12
        )
        baseline = evaluate(net, valid, name)
        print(name, params, "initial", baseline, flush=True)
        rec = meta["history"][name] = dict(
            params=params,
            n_train=len(x),
            n_valid=len(valid[0]),
            initial=baseline,
            curve=[],
        )
        best = float("inf")
        for epoch in range(1, a.epochs + 1):
            net.train()
            total = torch.tensor(0.0, device=device)
            for idx in torch.randperm(len(x), device=device).split(a.batch):
                opt.zero_grad(set_to_none=True)
                o = predict(net, x[idx].float() / 255, None if u is None else u[idx])
                loss = lossfn(o, y[idx], name)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
                opt.step()
                sch.step()
                total += loss.detach() * len(idx)
            stats = evaluate(net, valid, name)
            row = dict(
                epoch=epoch,
                seconds=round(time.time() - t0, 2),
                lr=sch.get_last_lr()[0],
                train_loss=round(float(total) / len(x), 6),
                **stats,
            )
            rec["curve"].append(row)
            if stats["val_loss"] < best:
                best = stats["val_loss"]
                rec["best"] = row
                torch.save(net.state_dict(), a.out / f"{name}.pt")
            log.write_text(json.dumps(meta, indent=2))
            print(name, row, flush=True)
        net.load_state_dict(
            torch.load(a.out / f"{name}.pt", map_location=device, weights_only=True)
        )
        w, err = export(net, name, valid[0], valid[1])
        rec["max_export_diff"] = err
        d.update(w)
        np.savez_compressed(a.out / f"{name}_export.npz", **w)
    target = a.out / "vision.npz"
    np.savez_compressed(target, **d)
    meta["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    meta["seconds"] = sum(r["curve"][-1]["seconds"] for r in meta["history"].values())
    log.write_text(json.dumps(meta, indent=2))
    print("DONE", meta["sha256"], meta["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("Vision"))
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--data-seed", type=int, default=271217)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0025)
    train(p.parse_args())
