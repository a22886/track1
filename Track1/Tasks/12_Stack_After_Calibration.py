"""Stack + Normalized. Read the last on-site calibration or run direct."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    __name__ + "_entry", Path(__file__).resolve().parents[1] / "Lower" / "task_entry.py"
)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
DummyPolicyConfig = entry.DummyPolicyConfig
DummyPolicy = entry.task_policy("stack", calibrated=True)
