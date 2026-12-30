"""Paired, held-out RGB evaluation and independent tests of exported CPU heads."""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from RestoreKit import photo, session, vision_net as vn
from vision_data import poses, pairs, FONTS, ALPH, symbol
from physics.noise import Sensors

KEYS = "RGBYPC"


def render(root, n, seed):
    from restore_bench import print_faces, HOME
    from physics.table import Table
    from physics.table import arrange
    from physics.table import yaw_truth

    t = Table(6)
    t.initial = HOME.copy()
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        size = 3 + i % 4
        folder = root / f"{i:03}"
        folder.mkdir(exist_ok=True, parents=True)
        chars = r.choice(list(ALPH[2]), size, replace=False)
        art = {
            k: symbol(r, FONTS[2][(i + j) % 3], v)
            for j, (k, v) in enumerate(zip(KEYS, chars))
        }
        noise = ("clean", "mild", "normal")[i % 3]
        sensor = Sensors(noise, seed + i)
        doc = dict(i=i, letters="".join(chars), noise=noise)
        order = r.permutation(size)
        for view in ("overview", "goal"):
            base = np.array(
                [
                    [189, -35, 0],
                    [207, 97, 0],
                    [212, 203, 0],
                    [204, 343, 0],
                    [135, 156, 0],
                    [143, 239, 0],
                ],
                float,
            )
            if view == "goal":
                base[:4] = [[193, 20, 0], [193, 20, 1], [201, 304, 0], [201, 304, 1]]
                base[4:] = [[141, 112, 0], [151, 212, 0]]
            for xy in np.unique(base[:, :2], axis=0):
                base[np.all(base[:, :2] == xy, axis=1), :2] += r.uniform(-9, 9, 2)
            p = base[:size][order]
            yaw = r.uniform(-180, 180, size)
            arrange(t, p, yaw)
            im = t.trial.observation()["images"]["front"]
            im = sensor.snap(print_faces(im, t, art), view)
            session.save(folder / (view + ".png"), im)
            actual = yaw_truth(t)
            doc[view] = {
                c: [
                    *map(float, t.cubes[j].pose.p[:2] * 1000),
                    int(p[j, 2]),
                    float(actual[j]),
                ]
                for j, c in enumerate(KEYS[:size])
            }
        rows.append(doc)
        print(i, noise, doc["letters"], flush=True)
    (root / "frames.json").write_text(json.dumps(rows, indent=2))


def top(s, c):
    return not any(
        v[2] > s[c][2] and np.linalg.norm(np.subtract(v[:2], s[c][:2])) < 12
        for v in s.values()
    )


def evaluate(root, out):
    rows = json.loads((root / "frames.json").read_text())
    ans = {}
    for learned in [False, True]:
        rec = []
        count = 0
        for row in rows:
            folder = root / f"{row['i']:03}"
            scenes = {}
            pred = {}
            for view in ("overview", "goal"):
                truth = row[view]
                try:
                    x = photo.decode(
                        session.read(folder / (view + ".png")), learned=learned
                    )[0]
                    if set(x["poses"]) != set(truth):
                        raise ValueError("inventory mismatch")
                    pred[view] = x
                    scenes[view] = dict(
                        ok=True,
                        xy=[
                            float(np.linalg.norm(np.subtract(x["poses"][c][:2], p[:2])))
                            for c, p in truth.items()
                        ],
                        layer=[x["poses"][c][2] == p[2] for c, p in truth.items()],
                        angle=[
                            float(abs(photo.wrap(x["poses"][c][3] - p[3])))
                            for c, p in truth.items()
                        ],
                    )
                except ValueError as exc:
                    scenes[view] = dict(ok=False, error=str(exc))
            errors = {}
            for c, v in row["goal"].items():
                if not top(row["goal"], c):
                    continue
                count += 1
                turn = (
                    photo.mark_turn(pred["overview"], pred["goal"], c)
                    if len(pred) == 2
                    else None
                )
                errors[c] = (
                    None
                    if turn is None
                    else round(
                        float(
                            abs((turn - v[3] + row["overview"][c][3] + 180) % 360 - 180)
                        ),
                        3,
                    )
                )
            rec.append(
                dict(
                    i=row["i"],
                    noise=row["noise"],
                    letters=row["letters"],
                    scenes=scenes,
                    turn_error_deg=errors,
                )
            )
        frames = [v for ep in rec for v in ep["scenes"].values() if v["ok"]]
        errors = [
            v for ep in rec for v in ep["turn_error_deg"].values() if v is not None
        ]
        metrics = {
            k: float(np.mean([a for z in frames for a in z[k]]))
            for k in ["xy", "layer", "angle"]
        }
        result = dict(
            total_frames=len(rows) * 2,
            accepted_frames=len(frames),
            **metrics,
            total_visible=count,
            decisions=len(errors),
            correct_8deg=sum(v <= 8 for v in errors),
            wrong_over_8deg=sum(v > 8 for v in errors),
            skipped=count - len(errors),
            errors_over_45deg=sum(v > 45 for v in errors),
        )
        print("learned", learned, result)
        ans["learned" if learned else "classic"] = dict(metrics=result, records=rec)
    out.write_text(json.dumps(ans, indent=2))


def test_heads(path, seed):
    x, u, y = poses(4000, seed)
    o = np.concatenate(
        [
            vn.network(x[i : i + 128].astype("f") / 255, "pose", u[i : i + 128])
            for i in range(0, len(x), 128)
        ]
    )
    diff = np.linalg.norm((o[:, :2] - y[:, :2]) * 2, axis=1)

    def angle(v):
        return np.rad2deg(np.arctan2(v[:, 2], v[:, 3])) / 4

    error = abs(photo.wrap(angle(o) - angle(y)))
    upper = y[:, 4] == y[:, 5]
    shape = dict(
        n=len(x),
        xy_mm=float(diff.mean()),
        level_acc=float(np.mean(o[:, 4:7].argmax(1) == y[:, 4])),
        top_deg=float(error[upper].mean()),
        covered_deg=float(error[~upper].mean()),
    )
    print(shape)
    x, y = pairs(4000, seed + 1, 2)
    results = []
    for i in range(0, len(x), 48):
        z = x[i : i + 48].astype("f") / 255
        left = np.stack([np.rot90(z[:, 0], k, axes=(1, 2)) for k in range(4)], 1)
        right = np.broadcast_to(z[:, 1:2], left.shape)
        raw = vn.network(
            np.stack([left, right, abs(left - right)], 2).reshape(-1, 3, 32, 32), "pair"
        ).reshape(-1, 4, 2)
        results.extend(vn.softmax(np.c_[raw[:, :, 0], raw[:, :, 1].mean(1)]))
    probs = np.asarray(results)
    valid = y < 4
    cls = probs.argmax(1)
    # Raw neural classification at 0.90, prior to the separate image and
    # physical-turn checks in photo.mark_turn.
    used = (cls != 4) & (probs.max(1) >= 0.90)
    pair = dict(
        n=len(y),
        valid=int(valid.sum()),
        fonts=FONTS[2],
        top1=float((cls == y).mean()),
        valid_acc=float((cls[valid] == y[valid]).mean()),
        confident=int(used.sum()),
        correct_confident=int(((cls == y) & used).sum()),
        wrong_confident=int(((cls != y) & used).sum()),
        rejected_negative=int((~used & ~valid).sum()),
    )
    print(pair)
    path.write_text(json.dumps(dict(seed=seed, shape=shape, pair=pair), indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(2)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["render", "evaluate", "heads"])
    p.add_argument("cache", type=Path)
    p.add_argument("--seed", type=int, default=459791)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--out", type=Path, default=Path("Vision"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.mode == "render":
        render(a.cache, a.count, a.seed)
    if a.mode == "evaluate":
        evaluate(a.cache, a.out / "rgb.json")
    if a.mode == "heads":
        test_heads(a.out / "heads.json", a.seed)
