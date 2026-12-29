"""Check saved joint actions against a fresh physics scene and optionally save transitions."""

import argparse
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from track1_gym import IDS


def replay(folder, out=None):
    stats = {}
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
    for task, env_id in IDS.items():
        env = gym.make(env_id, obs_mode="proprio")
        report = json.loads((folder / f"{task}.json").read_text())
        assert report["id"] == env_id and report["episodes"] == len(report["runs"])
        count = wins = 0
        try:
            for run in report["runs"]:
                seed = run["seed"]
                trace = folder / "trajectories" / f"{task}-{seed}.npz"
                with np.load(trace, allow_pickle=False) as f:
                    data = dict(f)
                actions = data["actions"]
                assert len(actions) == run["steps"]
                obs, _ = env.reset(seed=seed)

                def read(obs):
                    return np.concatenate(
                        [obs["state"][key] for key in env.unwrapped.arms]
                    )

                states = [read(obs)]
                rewards = []
                for i, a in enumerate(actions):
                    obs, reward, done, timeout, info = env.step(a)
                    states.append(read(obs))
                    rewards.append(reward)
                    assert (done or timeout) == (i == len(actions) - 1), (task, seed, i)
                assert done == run["terminated"] and timeout == run["truncated"]
                assert info["is_success"] == run["success"] and sum(rewards) == float(
                    done
                )
                for name, value in run["final"]["positions_m"].items():
                    np.testing.assert_allclose(
                        info["positions_m"][name], value, rtol=0, atol=1e-5
                    )
                if "states" in data:
                    assert int(data["seed"]) == seed
                    assert (
                        bool(data["terminated"]) == done
                        and bool(data["truncated"]) == timeout
                    )
                    np.testing.assert_array_equal(data["rewards"], rewards)
                    np.testing.assert_allclose(
                        data["states"], np.stack(states), rtol=0, atol=1e-4
                    )
                if out is not None:
                    np.savez_compressed(
                        out / f"{task}-{seed}.npz",
                        seed=seed,
                        actions=actions,
                        states=np.stack(states),
                        rewards=np.array(rewards, "f"),
                        terminated=done,
                        truncated=timeout,
                    )
                count += 1
                wins += int(done)
        finally:
            env.close()
        assert wins == report["successes"]
        stats[task] = dict(replayed=count, successes=wins)
        print(task, stats[task], flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    replay(a.folder, a.out)
