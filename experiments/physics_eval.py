"""Full Gymnasium closed-loop evaluation. Policy inputs are only RGB, q and the task prompt."""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation"))
import track1_gym  # noqa: E402
from track1_gym.policy import load_file  # noqa: E402


def serial(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def dump(file, data):
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(data, default=serial, indent=1) + "\n", encoding="utf8")
    temp.replace(file)


def make_predictor(file, scripts, task):
    if scripts:
        sys.path.insert(0, str(scripts.resolve()))
        from policy_adapter import PolicyFileAdapter

        adapter = PolicyFileAdapter(file)
        adapter.reset(task_name=task, normalized=True)

        def step(obs):
            return adapter.get_action(
                {
                    "images": obs["images"],
                    "task": {"name": task, "prompt": obs["prompt"]},
                    "state": obs["state"],
                },
                strict=True,
            )

        return step
    api = load_file(file)
    model = api.DummyPolicy(
        config=api.DummyPolicyConfig(
            policy_type="dual_arm" if task == "sort" else "single_arm"
        )
    )
    model.reset()
    if callable(getattr(model, "enable_normalized", None)):
        model.enable_normalized()
    pending = iter(())

    def step(obs):
        nonlocal pending
        row = next(pending, None)
        if row is None:
            inputs = {**obs, "state": dict(obs["state"], arm=obs["state"]["right_arm"])}
            fn = getattr(model, "get_action", None) or model.get_actions
            result = np.asarray(fn(inputs), dtype=np.float32)
            if result.ndim == 1:
                return result
            pending = iter(result)
            row = next(pending)
        return row

    return step


def episode(env, file, task, seed, opts, folder):
    tic = time.perf_counter()
    predict = make_predictor(file, opts.scripts, task)
    obs, start = env.reset(seed=seed)
    names = list(obs["state"])
    colors = list(start["positions_m"])

    def state(o):
        return np.concatenate([o["state"][k] for k in names])

    states = [state(obs)]
    raw = []
    act = []
    heights = []
    pos = []
    r = []
    latency = []
    limited = []
    inside = []
    tag = f"{task}-{seed}"
    frames = {}

    def capture(label):
        if opts.snapshots:
            for name, pic in obs["images"].items():
                frames[label + "-" + name] = pic.copy()

    capture("start")
    while True:
        before = time.perf_counter()
        cmd = np.asarray(predict(obs), dtype=np.float32)
        latency.append(time.perf_counter() - before)
        assert cmd.shape == env.action_space.shape and np.isfinite(cmd).all()
        # Saturate to exactly the declared Gym action domain. No target or object correction.
        action = np.clip(cmd, env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, info = env.step(action)
        assert bool(reward) == info["is_success"] == terminated
        assert env.observation_space.contains(obs)
        states.append(state(obs))
        raw.append(cmd.copy())
        act.append(action)
        r.append(reward)
        limited.append(info["joint_limited"])
        pos.append(np.stack([info["positions_m"][k] for k in colors]))
        heights.append([info["bottom_m"][k] for k in colors])
        inside.append([info.get("inside", {}).get(k, False) for k in colors])
        if len(act) in (33, 120, 270, 600):
            capture(str(len(act)))
        if terminated or truncated:
            break
    assert terminated != truncated and (terminated or len(act) == env.unwrapped.horizon)
    capture("end")
    for label, im in frames.items():
        ok, data = cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        (folder / (tag + "-" + label + ".jpg")).write_bytes(data.tobytes())
    raw, act, heights = np.array(raw), np.array(act), np.array(heights)
    np.savez_compressed(
        folder / (tag + ".npz"),
        seed=seed,
        raw=raw,
        actions=act,
        states=np.asarray(states),
        rewards=np.asarray(r, dtype="f"),
        positions_m=np.asarray(pos),
        bottom_m=heights,
        terminated=terminated,
        truncated=truncated,
        inside=inside,
    )
    changes = np.max(abs(np.diff(act, axis=0)), axis=1)
    return dict(
        task=task,
        seed=seed,
        steps=len(act),
        success=terminated,
        terminated=terminated,
        truncated=truncated,
        initial_xy_yaw=start["initial_xy_yaw"],
        final=info,
        highest_bottom_m=dict(zip(colors, heights.max(0))),
        gym_clipped_steps=int((act != raw).any(1).sum()),
        urdf_limited_steps=int(sum(limited)),
        action_span=np.ptp(act, axis=0),
        step2_change=changes[0],
        step33_change=changes[31] if len(changes) > 31 else None,
        inference_ms=np.percentile(latency, [50, 95, 99]) * 1e3,
        wall_s=round(time.perf_counter() - tic, 3),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--policy", type=Path, default=ROOT / "sim_policy" / "06_Gym_RGB_Q.py"
    )
    p.add_argument(
        "--scripts",
        type=Path,
        help="Optional path to the unmodified v2 scripts directory",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=[*track1_gym.IDS, "all"], default="all")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--snapshots", action="store_true")
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()
    cv2.setNumThreads(opts.threads)
    file = opts.policy.resolve()
    manifest = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [file, *file.parent.glob("*.onnx"), *file.parent.glob("*.json")]
    }
    if opts.scripts:
        manifest["v2_adapter"] = hashlib.sha256(
            (opts.scripts / "policy_adapter.py").read_bytes()
        ).hexdigest()
    folder = opts.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        (t, gym.make(name, obs_mode="rgb"))
        for t, name in track1_gym.IDS.items()
        if opts.task in ("all", t)
    ]
    try:
        for seed in range(opts.seed, opts.seed + opts.episodes):
            for t, env in jobs:
                path = folder / f"{t}-{seed}.json"
                if opts.resume and path.exists():
                    record = json.loads(path.read_text())
                    assert (
                        record["manifest"] == manifest
                        and path.with_suffix(".npz").exists()
                    )
                    continue
                row = episode(env, file, t, seed, opts, folder)
                row["manifest"] = manifest
                dump(path, row)
                print(
                    t,
                    seed,
                    row["steps"],
                    row["success"],
                    "mm",
                    np.round(
                        1000 * np.array(list(row["highest_bottom_m"].values())), 1
                    ),
                    "clips",
                    row["gym_clipped_steps"],
                    "wall_s",
                    row["wall_s"],
                    flush=True,
                )
    finally:
        for t, env in jobs:
            env.close()


if __name__ == "__main__":
    main()
