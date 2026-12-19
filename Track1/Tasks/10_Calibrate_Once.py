"""Sort + Normalized. Empty table. Both arms move in turn and return. Run once."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    __name__ + "_entry", Path(__file__).resolve().parents[1] / "Lower" / "task_entry.py"
)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
DummyPolicyConfig = entry.DummyPolicyConfig
DummyPolicy = entry.CalibrateOnce
