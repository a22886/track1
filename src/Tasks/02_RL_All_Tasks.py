"""All tasks. Enable v2 Align views, Match lighting and Normalized."""

import importlib.util
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location(
    __name__ + "_policy",
    Path(__file__).resolve().parents[1] / "Lower" / "policy_rl_relaxed.py",
)
implementation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = implementation
spec.loader.exec_module(implementation)
DummyPolicyConfig = implementation.DummyPolicyConfig
DummyPolicy = implementation.DummyPolicy
