"""Gymnasium interface for the three course SO-101 benchmarks."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from .world import ARM_LOW, ARM_HIGH, RATE, World, sample
from .goals import Goal

PROMPTS = {
    "lift": "lift the cube",
    "stack": "stack the red cube on the green cube",
    "sort": "sort the cubes by color",
}


class Track1Env(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": RATE}

    def __init__(self, task, *, obs_mode="rgb", render_mode=None, horizon=45 * RATE):
        super().__init__()
        if task not in PROMPTS:
            raise ValueError(task)
        if obs_mode not in ("rgb", "proprio"):
            raise ValueError(obs_mode)
        if render_mode not in (None, "rgb_array"):
            raise ValueError(render_mode)
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("Expected a positive horizon")
        self.task = task
        self.horizon = horizon
        self.obs_mode = obs_mode
        self.render_mode = render_mode
        self.prompt = PROMPTS[task]
        self.arms = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
        self.views = (
            ("front", "left_wrist", "right_wrist")
            if task == "sort"
            else ("front", "wrist")
        )
        self.action_space = spaces.Box(
            np.tile(ARM_LOW, len(self.arms)),
            np.tile(ARM_HIGH, len(self.arms)),
            dtype=np.float32,
        )
        # Actual joint readback can be slightly outside the command domain.
        spec = {
            "state": spaces.Dict(
                {arm: spaces.Box(-150.0, 150.0, (6,), np.float32) for arm in self.arms}
            ),
            "prompt": spaces.Text(
                min_length=1, max_length=64, charset="abcdefghijklmnopqrstuvwxyz "
            ),
        }
        if obs_mode == "rgb":
            spec["images"] = spaces.Dict(
                {k: spaces.Box(0, 255, (480, 640, 3), np.uint8) for k in self.views}
            )
        self.observation_space = spaces.Dict(spec)
        self.world = None
        self._done = True
        self._rgb = None

    def _observe(self):
        obs = {"state": self.world.state(), "prompt": self.prompt}
        if self.obs_mode == "rgb":
            obs["images"] = self.world.images()
            self._rgb = obs["images"]["front"].copy()
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        layout = sample(self.np_random, self.task)
        # Fresh physics scene resets the solver's contact cache as well as velocities.
        self.world = World(
            self.task, layout, self.obs_mode == "rgb" or self.render_mode == "rgb_array"
        )
        self.goal = Goal(self.world)
        self.elapsed = 0
        self._done = False
        info = self.goal.measure(self.world)
        info.update(
            initial_xy_yaw=layout, elapsed_steps=0, elapsed_s=0.0, success=False
        )
        return self._observe(), info

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError(f"Expected finite targets in {self.action_space}")
        bounded = self.world.apply(action)
        self.elapsed += 1
        self._rgb = None
        info = self.goal.measure(self.world)
        success = info["is_success"]
        timeout = self.elapsed >= self.horizon and not success
        self._done = success or timeout
        info.update(
            success=success,
            elapsed_steps=self.elapsed,
            elapsed_s=self.elapsed / RATE,
            joint_limited=bounded,
            reason="success" if success else ("timeout" if timeout else "running"),
        )
        return self._observe(), float(success), success, timeout, info

    def render(self):
        if self.render_mode is None:
            return None
        if self.world is None:
            raise gym.error.ResetNeeded("Call reset() before rendering")
        if self._rgb is None:
            self._rgb = self.world.images(front_only=True)["front"]
        return self._rgb.copy()

    def close(self):
        if self.world is not None:
            self.world.close()
            self.world = None
        self._done = True
        self._rgb = None
