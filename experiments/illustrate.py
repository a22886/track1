"""Export selected success and failure states from the saved policy trajectories."""

import json
import numpy as np
import cv2
import gymnasium as gym
from physics_eval import ROOT, track1_gym
from views import camera, capture


def snapshot(task, seed, source="policy"):
    if source == "policy":
        loc = ROOT / "results" / source
        record = json.loads((loc / f"{task}-{seed}.json").read_text())
    else:
        loc = ROOT / "simulation" / "evaluation"
        record = next(
            r
            for r in json.loads((loc / f"{task}.json").read_text())["runs"]
            if r["seed"] == seed
        )
        loc = loc / "trajectories"
    with np.load(loc / f"{task}-{seed}.npz") as trace:
        commands = trace["actions"]
    with gym.make(
        track1_gym.IDS[task], render_mode="rgb_array", obs_mode="proprio"
    ) as env:
        env.reset(seed=seed)
        w = env.unwrapped.world
        for a in commands:
            _, _, done, timeout, info = env.step(a)
        assert (done or timeout) and done == record["success"]
        dual = task == "sort"
        for k, v in info["positions_m"].items():
            np.testing.assert_allclose(
                v, record["final"]["positions_m"][k], atol=1e-5, rtol=0
            )
        center = info["positions_m"]["red"].copy()
        center[2] = 0.052
        eye = center + np.array([0.35, -0.20 if seed != 7036 else 0.20, 0.138])
        cam = camera(
            w,
            [0.68, -0.12, 0.29] if dual else eye,
            [0.16, 0.178, 0.059] if dual else center,
            35 if dual else 31,
            (864, 552),
        )
        pic = capture(w, cam)
        del cam
        ok, data = cv2.imencode(".png", pic[:, :, ::-1])
        assert ok
        (ROOT / "demo" / f"{source}-{task}-{seed}.png").write_bytes(data.tobytes())
        print(task, seed, done, flush=True)


if __name__ == "__main__":
    for t in track1_gym.IDS:
        snapshot(t, 7000)
    for t, s in (("stack", 7029), ("stack", 7036), ("stack", 7046), ("sort", 7006)):
        snapshot(t, s)
    teacher = json.loads((ROOT / "simulation" / "evaluation" / "lift.json").read_text())
    snapshot(
        "lift",
        next(r["seed"] for r in teacher["runs"] if not r["success"]),
        "collector",
    )
