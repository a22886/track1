"""Generate labelled training views inside a separate simulator scene only."""

import argparse
from pathlib import Path
import sys
import numpy as np
import cv2
import time

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "simulation")]
from track1_gym.world import sample, World, sapien, to_rad  # noqa: E402
from sim_policy.measure import read  # noqa: E402


def collect(t, opts):
    rng = np.random.default_rng(opts.seed)
    world = World(t, sample(rng, t), True)
    qs = np.stack([a.get_qpos() for a in world.robots.values()])
    pool = []
    for f in sorted(opts.teacher.glob(t + "-*.npz")):
        with np.load(f) as d:
            a = d["actions"][: 620 if t == "sort" else 271]
            pool.extend(a)
    pool = np.array(pool)
    labels = []
    observed = []
    others = []
    start = time.monotonic()
    for i in range(opts.n):
        layout = sample(rng, t)
        # Pose randomization only for these independent supervised still images.
        for k, (x, y, r) in layout.items():
            world.cubes[k].set_pose(
                sapien.Pose([x, y, 0.015], [np.cos(r / 2), 0, 0, np.sin(r / 2)])
            )
        q = np.array(pool[rng.integers(len(pool))]).reshape(-1, 6)
        for occ in range(2):
            for j, (key, arm) in enumerate(world.robots.items()):
                arm.set_qpos(qs[j] if occ == 0 else to_rad(key, q[j]))
            rgb = world.images(front_only=True)["front"]
            meas = read(rgb)
            (observed if occ == 0 else others).append(meas)
        labels.append(np.stack(list(layout.values())) * [1000, 1000, 1])
        if (i + 1) % 250 == 0:
            print(t, i + 1, round(time.monotonic() - start, 1), flush=True)
    np.savez(
        opts.out / (t + ".npz"),
        xy=np.asarray(labels),
        start=np.asarray(observed),
        later=np.asarray(others),
    )
    world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=49831)
    p.add_argument("--n", type=int, default=2500)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for t in ["stack", "sort"]:
        collect(t, a)
