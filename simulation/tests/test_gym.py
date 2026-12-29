"""Run with python -m unittest discover -s tests -v. No hardware access."""

import unittest
from pathlib import Path
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from track1_gym import IDS
from track1_gym.goals import inside
from track1_gym.world import ZONES, sample, HALF, RATE
from track1_gym.policy import load_file, benchmark_policy


class Contract(unittest.TestCase):
    def test_gymnasium(self):
        for task, name in IDS.items():
            for mode in ["rgb", "proprio"]:
                with self.subTest(task=task, mode=mode):
                    with gym.make(name, obs_mode=mode) as env:
                        check_env(env.unwrapped)
                        self.assertEqual(
                            env.action_space.shape, (12 if task == "sort" else 6,)
                        )
                        o, _ = env.reset(seed=7)
                        self.assertTrue(env.observation_space.contains(o))
                        self.assertEqual(
                            set(o),
                            {"prompt", "state", "images"}
                            if mode == "rgb"
                            else {"state", "prompt"},
                        )
                        if mode == "rgb":
                            self.assertEqual(
                                set(o["images"]),
                                {"front", "left_wrist", "right_wrist"}
                                if task == "sort"
                                else {"wrist", "front"},
                            )

    def test_start_distribution(self):
        for task in IDS:
            zone = ZONES["mixed" if task == "sort" else "red"]
            for seed in range(1000):
                cubes = sample(np.random.default_rng(seed), task)
                self.assertEqual(
                    set(cubes), {"red"} if task == "lift" else {"red", "green"}
                )
                for x, y, yaw in cubes.values():
                    self.assertLessEqual(abs(yaw), np.pi / 6)
                    dx = HALF * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
                    self.assertTrue(
                        zone[0] <= x - dx < x + dx <= zone[1]
                        and zone[2] <= y - dx < y + dx <= zone[3]
                    )
                if "green" in cubes:
                    self.assertGreaterEqual(
                        np.linalg.norm(cubes["green"][:2] - cubes["red"][:2]), 0.06
                    )

    def test_repeat_and_timeout(self):
        for name in IDS.values():
            with gym.make(name, obs_mode="proprio", horizon=12) as env:
                env.action_space.seed(1)
                actions = [env.action_space.sample() for _ in range(12)]
                paths = []
                for _ in range(2):
                    o, start = env.reset(seed=42)
                    path = []
                    for i, cmd in enumerate(actions):
                        obs, reward, terminated, truncated, info = env.step(cmd)
                        self.assertTrue(env.observation_space.contains(obs))
                        self.assertEqual(
                            (reward, terminated, truncated), (0.0, False, i == 11)
                        )
                        path.append(
                            np.concatenate(
                                [*obs["state"].values(), *info["positions_m"].values()]
                            )
                        )
                    paths.append(np.stack(path))
                    with self.assertRaises(gym.error.ResetNeeded):
                        env.step(actions[0])
                np.testing.assert_allclose(*paths, rtol=0, atol=1e-6)
                _, other = env.reset(seed=43)
                self.assertFalse(
                    np.allclose(
                        start["initial_xy_yaw"]["red"], other["initial_xy_yaw"]["red"]
                    )
                )
                for bad in [
                    np.full(env.action_space.shape, np.nan),
                    np.zeros(5),
                    np.ones_like(actions[0]) * 101,
                ]:
                    with self.assertRaises(ValueError):
                        env.step(bad)

    def test_render_and_close(self):
        for name in IDS.values():
            env = gym.make(name, render_mode="rgb_array")
            obs, _ = env.reset(seed=111)
            pic = env.render()
            self.assertEqual(pic.shape, (480, 640, 3))
            self.assertGreater(pic.std(), 5.0)
            np.testing.assert_array_equal(pic, obs["images"]["front"])
            pic[:] = 0
            self.assertGreater(env.render().std(), 5.0)
            for k, image in obs["images"].items():
                self.assertGreater(image.std(), 1.0, k)
            env.close()
            env.close()

    def test_idle_is_never_success(self):
        for name in IDS.values():
            with gym.make(name, obs_mode="proprio") as env:
                obs, _ = env.reset(seed=90)
                cmd = np.concatenate([obs["state"][k] for k in env.unwrapped.arms])
                for i in range(45 * RATE):
                    _, reward, done, timeout, info = env.step(cmd)
                    self.assertEqual(
                        (reward, done, timeout), (0.0, False, i == 45 * RATE - 1)
                    )
                self.assertEqual(info["elapsed_s"], 45.0)

    def test_full_footprint_required(self):
        zone = ZONES["red"]
        m = np.eye(4)
        m[:3, 3] = [zone[0] + 0.017, 0.002, 0.015]
        self.assertTrue(inside(m, zone))
        m[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        self.assertFalse(inside(m, zone))
        self.assertFalse(inside(m, ZONES["green"]))

    def test_benchmark_success(self):
        entry = Path(__file__).resolve().parents[2] / "Track1/Tasks/02_RL_All_Tasks.py"
        api = load_file(entry)
        for task, name in IDS.items():
            with gym.make(name, obs_mode="proprio", render_mode="rgb_array") as env:
                obs, _ = env.reset(seed=100)
                policy = benchmark_policy(api, task == "sort")
                front = env.render()
                previous = 0
                for _ in range(env.unwrapped.horizon):
                    obs["images"] = {"front": front}
                    cmd = policy(obs)
                    obs, reward, done, timeout, info = env.step(cmd)
                    self.assertEqual(float(done), reward)
                    if done or timeout:
                        break
                    previous = info["stable_frames"]
                self.assertTrue(done and not timeout, (task, info))
                self.assertTrue(info["is_success"])
                if task == "lift":
                    self.assertGreaterEqual(info["bottom_m"]["red"], 0.05)
                    self.assertIn("right_arm", info["gripping"]["red"])
                else:
                    self.assertEqual(previous, RATE - 1)
                    self.assertTrue(
                        info["released"] and info["quiet"] and info["supported"]
                    )
                    if task == "stack":
                        self.assertLessEqual(info["center_error_m"], 0.005)
                    else:
                        self.assertTrue(
                            all(info["inside"].values()) and info["both_arms"]
                        )


if __name__ == "__main__":
    unittest.main()
