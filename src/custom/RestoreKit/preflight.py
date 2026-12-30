"""Check camera decoding and the actual v2 adapter on saved frames. No device access."""

import argparse
import os
from pathlib import Path
import tempfile
import time
import numpy as np
from restore_console import HERE, session, snapshot, load_v2


def require(value, what):
    if not value:
        raise RuntimeError(what)


def rejected(test, what):
    try:
        test()
    except (ValueError, RuntimeError) as exc:
        require(what.lower() in str(exc).lower(), f"{what}: unexpected error {exc}")
        print("Rejected as expected:", exc)
    else:
        raise RuntimeError("Expected rejection: " + what)


def run(console):
    rc = load_v2(console)
    print("v2 |", rc.RATE, "Hz |", rc.TASK_RUN_SECONDS, "s |", rc.JOINTS)
    from policy_adapter import PolicyFileAdapter
    from robot_console import normalized_scale, TASKS, GUI_IMPORT_ERROR, Controller

    require(not GUI_IMPORT_ERROR, str(GUI_IMPORT_ERROR))
    from console_simulation import SIMULATED_SPANS, ConsoleSimulation

    inputs = [
        session.read(HERE / "demo" / f"{x}.png") for x in ("goal", "shuffled", "finish")
    ]
    target, before, finish = inputs
    adapter = PolicyFileAdapter(HERE / "dummy_eval.py")

    def start():
        adapter.reset("sort", normalized=True)
        adapter.set_normalized_scales(
            {k: normalized_scale(v) for k, v in SIMULATED_SPANS.items()}
        )

    home = {
        k: np.array(v) / normalized_scale(SIMULATED_SPANS[k])
        for k, v in TASKS["sort"].homes.items()
    }

    def observe(frame):
        # Only the first decision is requested. No grasp is attempted here.
        return dict(
            images=dict(front=frame, left_wrist=before, right_wrist=before),
            state=home,
            task=dict(prompt=TASKS["sort"].prompt),
        )

    rejected(start, "capture target")
    rejected(lambda: snapshot("goal", target, 5), "Expected 5")
    goal, _ = snapshot("goal", target, 6)
    require(
        len(goal.get("vision", {})) == 6, "Vision model did not process all six blocks"
    )
    require(
        all(goal["vision"][k]["level"] == v[2] for k, v in goal["poses"].items()),
        "Neural layer check failed",
    )
    print("PASS | trained pose network, six blocks")
    require(
        sum(v[2] == 1 for v in goal["poses"].values()) == 2, "Two top blocks required"
    )
    print("Target", sorted(goal["poses"]))
    rejected(lambda: snapshot("now", np.zeros_like(before), 6), "grid")
    _, proposal = snapshot("now", before, 6)
    require(proposal is not None, "No first move")

    class TestFrames:
        def get(self, key):
            return time.monotonic(), before[:, :, ::-1].copy()

    controller = Controller(
        {},
        TestFrames(),
        submission=HERE / "dummy_eval.py",
        simulation=ConsoleSimulation(HERE / "demo"),
    )
    controller.set_simulation_task("sort")
    print("Virtual followers only |", controller.execute("check", "sort"))
    require(
        not any(v.bus.enabled for v in controller.simulation.followers.values()),
        "Unexpected torque in check",
    )
    for role in ("front", "left_wrist", "right_wrist"):
        start()
        obs = observe(before)
        obs["images"][role] = np.zeros_like(before)
        rejected(lambda: adapter.get_action(obs), "Camera invalid: " + role)
    for side in home:
        start()
        obs = observe(before)
        obs["state"] = {k: v.copy() for k, v in home.items()}
        obs["state"][side][0] = float("nan")
        rejected(lambda: adapter.get_action(obs), "measurements")
    start()
    rejected(
        lambda: adapter.set_normalized_scales({k: np.zeros(6) for k in home}),
        "Bad calibration",
    )
    adapter.reset("sort", normalized=False)
    rejected(lambda: adapter.get_action(observe(before)), "Normalized")
    start()
    rejected(lambda: adapter.get_action(observe(finish)), "changed after preview")
    start()
    cmd = adapter.get_action(observe(before))
    require(cmd.shape == (12,) and np.isfinite(cmd).all(), "Invalid controller output")
    require(adapter.policy.move["color"] == proposal["color"], "Inconsistent action")
    if session.skill_path():
        require(
            adapter.policy.lower is not None and len(adapter.policy.lower.trace) == 1,
            "No Q control",
        )
        require(
            not hasattr(adapter.policy, "commands"),
            "Unexpected sequence from legacy controller",
        )
        print("Lower RL | first output", adapter.policy.lower.trace[0]["cmd"])
    print("First pick", proposal["color"], "| dual arm output", cmd.shape)
    _, proposal = snapshot("now", finish, 6)
    require(proposal is None, "Final photo was not recognized")
    start()
    adapter.get_action(observe(finish))
    require(
        adapter.policy.ended and adapter.policy.history[-1]["event"] == "RESTORED",
        "Goal not recognized",
    )
    session.save(session.folder() / "goal.png", before)
    rejected(start, "Reconfirm")
    mark_goal = session.read(HERE / "demo" / "mark_goal.png")
    mark_now = session.read(HERE / "demo" / "mark_now.png")
    snapshot("goal", mark_goal, 3)
    rejected(lambda: snapshot("now", before, 3), "visible")
    _, proposal = snapshot("now", mark_now, 3)
    require(
        proposal and proposal["color"] == "G" and abs(proposal["mark_turn"] - 90) < 4,
        "Quarter-turn test failed",
    )
    start()
    rejected(lambda: adapter.get_action(observe(mark_goal)), "changed after preview")
    print("PASS | 90 degree change on the same footprint detected.")
    print("PASS | camera files, v2 adapter, rejection tests, finish. No hardware used.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", required=True, type=Path)
    parser.add_argument("--ppo", action="store_true")
    parser.add_argument("--lower-rl", action="store_true")
    args = parser.parse_args()
    if args.lower_rl:
        os.environ["TRACK1_SKILL_Q"] = str(HERE / "skill.npz")
    else:
        os.environ.pop("TRACK1_SKILL_Q", None)
    if args.ppo or args.lower_rl:
        os.environ["TRACK1_PPO"] = str(HERE / "actor.npz")
        print("PPO", session.policy_id())
    else:
        os.environ.pop("TRACK1_PPO", None)
    with tempfile.TemporaryDirectory(prefix="track1-offline-") as path:
        os.environ["RESTORE_SESSION"] = path
        try:
            run(args.console)
        except (ValueError, ImportError) as exc:
            parser.error(str(exc))
