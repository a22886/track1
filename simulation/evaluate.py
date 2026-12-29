"""Seeded closed-loop physics benchmark. No ground-truth poses enter the controller."""

import argparse
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import cv2
import track1_gym
from track1_gym.policy import benchmark_policy, load_file, Policy

DEFAULT = (
    Path(__file__).resolve().parents[1] / "Track1" / "Tasks" / "02_RL_All_Tasks.py"
)


def serial(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def run(env, module, task, seed, mode="benchmark", record=False):
    obs, initial = env.reset(seed=seed)
    start = env.render()
    dual = task == "sort"
    if mode == "benchmark":
        model = benchmark_policy(module, dual)
    elif mode == "raw":
        model = Policy(module, dual)
    hold = np.concatenate([obs["state"][key] for key in env.unwrapped.arms])
    action = hold
    trace = []
    peak = -1.0
    frames = {}
    limited = 0
    fault = None
    while True:
        if mode != "idle" and fault is None:
            if "images" not in obs:
                obs = dict(obs, images={"front": start})
            try:
                action = model(obs)
            except (ValueError, RuntimeError) as exc:
                # Count the failure. Hold the last valid target until the real timeout.
                fault = f"{type(exc).__name__} {exc}"
        if record:
            trace.append(action.copy())
        obs, reward, terminated, truncated, info = env.step(action)
        limited += int(info["joint_limited"])
        peak = max(peak, info["bottom_m"]["red"])
        if "pickup" not in frames and info["bottom_m"]["red"] > 0.035:
            frames["pickup"] = env.render()
        assert env.observation_space.contains(obs) and env.action_space.contains(action)
        if terminated or truncated:
            break
    frames["start"] = start
    frames["end"] = env.render()
    assert bool(reward) == terminated == info["is_success"]
    assert terminated != truncated
    row = dict(
        task=task,
        seed=seed,
        success=bool(terminated and fault is None),
        steps=info["elapsed_steps"],
        terminated=terminated,
        truncated=truncated,
        reward=reward,
        policy_error=fault,
        limited_steps=limited,
        highest_red_bottom_m=round(peak, 6),
        initial_xy_yaw=initial["initial_xy_yaw"],
        final=info,
    )
    return row, frames, np.asarray(trace)


def save_case(folder, row, frames):
    tag = f"{row['task']}-{'success' if row['success'] else 'timeout'}"
    for k, frame in frames.items():
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        assert ok
        (folder / (tag + "-" + k + ".jpg")).write_bytes(buf.tobytes())
    row["example"] = tag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=[*track1_gym.IDS, "all"], default="all")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--mode", choices=["benchmark", "raw", "idle"], default="benchmark"
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=DEFAULT,
        help="Supply another v2 entry with --mode raw.",
    )
    parser.add_argument("--full-rgb", action="store_true")
    parser.add_argument(
        "--traces",
        action="store_true",
        help="Save per-step action arrays for deterministic replay",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.mode == "benchmark" and args.policy != DEFAULT:
        parser.error("Use --mode raw for a custom submission")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.traces:
        (args.out / "trajectories").mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    module = load_file(args.policy) if args.mode != "idle" else None
    for task, name in track1_gym.IDS.items():
        if args.task not in ("all", task):
            continue
        env = gym.make(
            name,
            obs_mode="rgb" if args.full_rgb else "proprio",
            render_mode="rgb_array",
        )
        rows = []
        seen = set()
        try:
            for seed in range(args.seed, args.seed + args.episodes):
                row, frames, trace = run(
                    env, module, task, seed, args.mode, args.traces
                )
                if args.traces:
                    np.savez_compressed(
                        args.out / "trajectories" / f"{task}-{seed}.npz", actions=trace
                    )
                if row["success"] not in seen:
                    save_case(args.out, row, frames)
                    seen.add(row["success"])
                rows.append(row)
                print(
                    task,
                    seed,
                    row["success"],
                    row["steps"],
                    row["policy_error"] or "",
                    flush=True,
                )
        finally:
            env.close()
        wins = sum(r["success"] for r in rows)
        report = dict(
            id=name,
            mode=args.mode,
            full_rgb=args.full_rgb,
            seed=args.seed,
            policy=args.policy.name if module else None,
            episodes=len(rows),
            successes=wins,
            success_rate=wins / len(rows),
            runs=rows,
        )
        (args.out / (task + ".json")).write_text(
            json.dumps(report, default=serial, indent=1) + "\n", encoding="utf-8"
        )
        print(name, wins, "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
