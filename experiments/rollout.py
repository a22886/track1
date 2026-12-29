"""Run the segment policy in Gym. Render the current front image at every decision.

The environment is stepped on *every* command, including the settling period.
Only the evaluation code below the policy call can see the seed, info or reward.
"""

import argparse
import hashlib
from pathlib import Path
import json
import time
import sys
import operator
import cv2
import numpy as np
import gymnasium as gym

from physics_eval import ROOT, dump, track1_gym, load_file


def fingerprint(scripts):
    result = {}
    for d in ["sim_policy", "Track1", "simulation/track1_gym"]:
        for f in sorted((ROOT / d).rglob("*")):
            if f.suffix in (".py", ".npz", ".urdf", ".stl") and "convex" not in f.name:
                result[f.relative_to(ROOT).as_posix()] = hashlib.sha256(
                    f.read_bytes()
                ).hexdigest()
    if scripts:
        result["v2_adapter"] = hashlib.sha256(
            (scripts / "policy_adapter.py").read_bytes()
        ).hexdigest()
    return result


def run(env, task, seed, adapter, api, opt, out):
    tic = time.perf_counter()
    if adapter:
        adapter.reset(task_name=task, normalized=True)
        policy = adapter.policy
    else:
        policy = api.DummyPolicy(
            api.DummyPolicyConfig(
                policy_type="dual_arm" if task == "sort" else "single_arm"
            )
        )
        policy.reset()
        policy.enable_normalized()
    obs, start = env.reset(seed=seed)
    colors = list(start["positions_m"])

    def q(o):
        return np.concatenate([o["state"][k] for k in env.unwrapped.arms])

    states = [q(obs)]
    positions = []
    heights = []
    rewards = []
    actions = []
    limits = []
    raw = []
    pending = iter(())
    frames = []
    estimates = []
    rgb_crc = []
    ms = []
    img = None
    while True:
        remaining = operator.length_hint(adapter.actions if adapter else pending)
        query = remaining == 0 and policy.finished_at is None
        if query:
            if not opt.frozen or img is None:
                img = env.render()
            frames.append(len(actions))
            rgb_crc.append(hashlib.blake2s(img.data, digest_size=8).hexdigest())
        before = time.perf_counter()
        if adapter:
            cmd = adapter.get_action(
                dict(
                    images={"front": img},
                    state=obs["state"],
                    task=dict(name=task, prompt=obs["prompt"]),
                ),
                strict=True,
            )
        else:
            cmd = next(pending, None)
            if cmd is None:
                result = policy.get_actions(
                    dict(
                        images={"front": img},
                        prompt=obs["prompt"],
                        state=dict(obs["state"], arm=obs["state"]["right_arm"]),
                    )
                )
                pending = iter(
                    np.array(result, dtype=np.float32).reshape(
                        -1, env.action_space.shape[0]
                    )
                )
                cmd = next(pending)
        if query:
            ms.append((time.perf_counter() - before) * 1e3)
            estimates.append(policy.estimate.copy())
        assert np.isfinite(cmd).all() and cmd.shape == env.action_space.shape
        action = np.clip(cmd, env.action_space.low, env.action_space.high)
        obs, rew, term, trunc, info = env.step(action)
        assert env.observation_space.contains(obs) and term == info[
            "is_success"
        ] == bool(rew)
        raw.append(cmd.copy())
        actions.append(action)
        states.append(q(obs))
        limits.append(info["joint_limited"])
        rewards.append(rew)
        positions.append([info["positions_m"][k] for k in colors])
        heights.append([info["bottom_m"][k] for k in colors])
        if term or trunc:
            break
    assert term != trunc and (term or len(actions) == env.unwrapped.horizon)
    assert len(frames) == policy.queries
    xy = np.asarray(estimates)
    raw = np.asarray(raw)
    actions = np.asarray(actions)
    heights = np.asarray(heights)
    np.savez_compressed(
        out.with_suffix(".npz"),
        seed=seed,
        raw=raw,
        actions=actions,
        states=states,
        rewards=np.asarray(rewards, dtype="f"),
        terminated=term,
        truncated=trunc,
        positions_m=positions,
        bottom_m=heights,
        observation_steps=frames,
        estimated_xy_yaw=xy,
        frame_hash=rgb_crc,
    )
    return dict(
        seed=seed,
        task=task,
        steps=len(actions),
        success=term,
        terminated=term,
        truncated=trunc,
        initial_xy_yaw=start["initial_xy_yaw"],
        final=info,
        highest_bottom_m=dict(zip(colors, heights.max(0))),
        gym_clipped_steps=int((raw != actions).any(1).sum()),
        urdf_limited_steps=int(sum(limits)),
        policy_end_step=policy.finished_at,
        queries=policy.queries,
        distinct_views=len(set(rgb_crc)),
        initial_estimate=xy[0],
        final_estimate=xy[-1],
        max_visual_update=np.max(abs(xy - xy[0]), 0),
        inference_ms=np.percentile(ms, [50, 95, 99]),
        wall_s=round(time.perf_counter() - tic, 3),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scripts", type=Path, help="Original v2 scripts folder (optional)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=[*track1_gym.IDS, "all"], default="all")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--frozen",
        action="store_true",
        help="Ablation only: replace all RGB inputs by the reset frame.",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = fingerprint(args.scripts)
    manifest["frozen"] = args.frozen
    mf = args.out / "manifest.json"
    if mf.exists():
        assert json.loads(mf.read_text()) == manifest
    else:
        dump(mf, manifest)
    path = ROOT / "sim_policy" / "06_Gym_RGB_Q.py"
    if args.scripts:
        sys.path.insert(0, str(args.scripts.resolve()))
        from policy_adapter import PolicyFileAdapter

        adapter = PolicyFileAdapter(path)
        api = None
    else:
        api = load_file(path)
        adapter = None
    for task, id_ in track1_gym.IDS.items():
        if args.task not in ("all", task):
            continue
        results = []
        with gym.make(id_, obs_mode="proprio", render_mode="rgb_array") as env:
            for seed in range(args.seed, args.seed + args.episodes):
                out = args.out / (task + "-" + str(seed) + ".json")
                if args.resume and out.exists() and out.with_suffix(".npz").exists():
                    row = json.loads(out.read_text())
                else:
                    row = run(env, task, seed, adapter, api, args, out)
                    dump(out, row)
                print(
                    task,
                    seed,
                    row["steps"],
                    row["success"],
                    row["queries"],
                    row["distinct_views"],
                    row["wall_s"],
                    flush=True,
                )
                results.append(int(row["success"]))
        print("Summary", task, sum(results), len(results), flush=True)


if __name__ == "__main__":
    main()
