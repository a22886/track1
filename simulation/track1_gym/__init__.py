"""Register the three Gymnasium environments on import."""

from gymnasium.envs.registration import register
from .env import Track1Env, PROMPTS

IDS = {task: "Track1-" + task.title() + "-v0" for task in PROMPTS}
for task, name in IDS.items():
    register(id=name, entry_point="track1_gym.env:Track1Env", kwargs={"task": task})

__all__ = ["Track1Env", "IDS"]
