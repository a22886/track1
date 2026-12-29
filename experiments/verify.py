"""Audit a packaged evaluation. No inference, cameras or hardware required.

A fresh CPU scene consumes every action, including timeout tails. Compare all
observations, contact outcomes, block positions and rewards to the saved data.
"""

from pathlib import Path
import argparse
import hashlib
import json
import gymnasium as gym
import numpy as np
from physics_eval import ROOT, track1_gym, dump

SETS = {
    "policy": (7000, 50),
    "same": (100, 20),
    "still": (100, 20),
    "act": (100, 20),
    "full": (7000, 1),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(task, env, folder, seed):
    prefix = folder / (task + "-" + str(seed))
    row = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as f:
        data = dict(f)
    assert task == row["task"] and seed == row["seed"] == int(data["seed"])
    if "manifest" in row and folder.name == "act":
        for k, d in row["manifest"].items():
            if k != "v2_adapter":
                assert digest(ROOT / "Team13_E2E" / k) == d
    if "observation_steps" in data:
        frames = data["observation_steps"]
        assert (
            len(frames) == row["queries"]
            and frames[0] == 0
            and np.all(np.diff(frames) > 0)
        )
        assert len(set(data["frame_hash"])) == row["distinct_views"]
        if folder.name == "still":
            assert row["distinct_views"] == 1
        else:
            assert row["distinct_views"] > 1
    states = []
    pos = []
    heights = []
    rew = []
    obs, initial = env.reset(seed=seed)
    for c, v in row["initial_xy_yaw"].items():
        np.testing.assert_allclose(v, initial["initial_xy_yaw"][c], rtol=0, atol=1e-10)

    def state(o):
        return np.concatenate([o["state"][k] for k in env.unwrapped.arms])

    states.append(state(obs))
    assert data["actions"].shape == (row["steps"], env.action_space.shape[0])
    assert np.isfinite(data["raw"]).all()
    np.testing.assert_array_equal(
        data["actions"],
        np.clip(data["raw"], env.action_space.low, env.action_space.high),
    )
    limited = 0
    for i, a in enumerate(data["actions"]):
        obs, r, term, trunc, info = env.step(a)
        limited += info["joint_limited"]
        states.append(state(obs))
        pos.append(list(info["positions_m"].values()))
        heights.append(list(info["bottom_m"].values()))
        rew.append(r)
        assert (term or trunc) == (i == row["steps"] - 1), (prefix, i)
        assert info["is_success"] == term == bool(r)
    assert term == row["success"] == row["terminated"] == bool(data["terminated"])
    assert trunc == row["truncated"] == bool(data["truncated"]) and term != trunc
    assert term or i + 1 == env.unwrapped.horizon == 1350
    assert limited == row["urdf_limited_steps"]
    assert (
        info["grasped_by"] == row["final"]["grasped_by"]
        and info["stable_frames"] == row["final"]["stable_frames"]
    )
    if task == "sort":
        assert info["inside"] == row["final"]["inside"]
    np.testing.assert_array_equal(rew, data["rewards"])
    np.testing.assert_allclose(states, data["states"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(pos, data["positions_m"], atol=1e-5, rtol=0)
    np.testing.assert_allclose(heights, data["bottom_m"], atol=1e-5, rtol=0)
    for k, v in row["final"]["positions_m"].items():
        np.testing.assert_allclose(info["positions_m"][k], v, atol=1e-5, rtol=0)
    return row["steps"], int(term)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", choices=list(SETS), default=["policy"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    results = {}
    recording = json.loads((ROOT / "reports" / "manifest.json").read_text())["v2"][
        "policy_adapter.py"
    ]
    for name in args.sets:
        folder = ROOT / "results" / name
        manifest = folder / "manifest.json"
        if manifest.is_file():
            for part, val in json.loads(manifest.read_text()).items():
                if part == "frozen":
                    assert val == (name == "still")
                elif part == "v2_adapter":
                    assert val == recording
                else:
                    assert digest(ROOT / part) == val, part
        start, n = SETS[name]
        results[name] = {}
        for task, id_ in track1_gym.IDS.items():
            assert len(list(folder.glob(task + "-*.json"))) == n
            with gym.make(id_, obs_mode="proprio") as env:
                rows = [
                    check(task, env, folder, seed) for seed in range(start, start + n)
                ]
            summary = dict(
                episodes=n,
                steps=sum(x[0] for x in rows),
                successes=sum(x[1] for x in rows),
            )
            results[name][task] = summary
            print(name, task, summary, flush=True)
    if args.out:
        dump(args.out, results)


if __name__ == "__main__":
    main()
