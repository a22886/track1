"""Record actual two-level decisions, robot and cube poses in the v2 benchmark."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def record(root, scripts):
    import restore_bench as sim
    from RestoreKit import skill_q

    frames = []
    actions = []
    ink = {}

    def observe(t, event, detail):
        q = np.concatenate([arm.get_qpos() for arm in t.robots])
        boxes = np.concatenate([np.r_[c.pose.p, c.pose.q] for c in t.cubes])
        frames.append(np.r_[q, boxes])
        if event == "goal":
            ink.update(detail)
        if event != "tick":
            return
        policy, launch, target = detail
        if policy.stage == 1:
            actions.append(
                dict(start=len(frames) - 1, move=policy.move, launch=launch + 1)
            )
        if policy.move is None:
            log = policy.history[-1]
            assert log["event"] == "LOWER_DONE"
            e = actions[-1]
            e["end"] = len(frames) - 1
            e["steps"] = log["steps"]
            e["motion"] = log["motion"]
            assert e["end"] - e["start"] == e["steps"]

    a = SimpleNamespace(
        scripts=scripts,
        ppo=Path("RestoreKit/actor.npz"),
        lower_rl=Path("RestoreKit/skill.npz"),
        case="wide",
        console_home=True,
        noise="mild",
        seed=67243,
        novel=True,
        letters=True,
        trace=False,
        out=root,
        runs=8,
    )
    sim.main(a, observer=observe)
    report = json.loads((root / "wide" / "report.json").read_text())
    assert report["success"] and report["commands"] == len(frames) - 3
    assert report["launches"][-1][-2]["tokens"][0]["token"] == "STOP"
    for e in actions:
        for row in e["motion"]:
            i, q = skill_q.select(row["state"], a.lower_rl)
            assert skill_q.NAMES[i] == row["cmd"]
            assert np.allclose(q, row["q"], atol=0.00002)
    np.savez_compressed(root / "poses.npz", poses=np.stack(frames), **ink)
    out = {k: v for k, v in report.items() if k not in ("launches", "seconds")}
    out.update(actions=actions, stop=report["launches"][-1][-2]["tokens"])
    (root / "commands.json").write_text(json.dumps(out, indent=1))
    print(len(actions), sum(len(v["motion"]) for v in actions), "decisions verified")


def render(root):
    import vision_render as vr

    vr.W, vr.H = 1120, 700
    camera = vr.Camera(root)
    for j, e in enumerate(camera.targets):
        for i in range(e["start"], e["end"] + 1, 2):
            camera.action(j, i)
        if e["steps"] % 2:
            camera.action(j, e["end"])
        print("rendered", j + 1)
    for name, index in (("goal", 0), ("finish", -1)):
        for j in range(72):
            u = j / 71 - 0.5
            camera.sample(
                index,
                [0.64, 0.154 + u * 0.11, 0.409 + u * 0.018],
                [0.162, 0.15, 0.055],
                f"{name}{j:03}",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--scripts", type=Path)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    if args.scripts:
        record(args.output, args.scripts)
    if args.render:
        render(args.output)
