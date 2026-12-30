"""Verify real policy outputs on the v2 simulation logs, including failures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from RestoreKit import skill_q


def check(root, out):
    weights = Path("RestoreKit/skill.npz")
    key = "+".join(
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path("RestoreKit/actor.npz"), weights)
    )
    old = {r["case"]: r for r in json.loads(Path("Direct/sapien.json").read_text())}
    results = []
    for group, cases, seed, noise in [
        ("check2", "trio four five wide swap mark six", 67243, "mild"),
        ("stress", "trio swap wide", 58513, "normal"),
    ]:
        for c in cases.split():
            doc = json.loads((root / group / c / "report.json").read_text())
            assert (
                doc["policy"] == key
                and doc["case"] == c
                and doc["seed"] == seed
                and doc["noise"] == noise
            )
            result = {
                k: v
                for k, v in doc.items()
                if k not in ("launches", "seconds", "policy")
            }
            if group == "check2":
                base = old[c]
                assert all(
                    doc[k] == base[k]
                    for k in (
                        "source",
                        "target",
                        "source_yaw",
                        "target_yaw",
                        "noise",
                        "seed",
                    )
                )
                result["previous"] = dict(
                    success=base["success"],
                    commands=base["commands"],
                    max_mm=max(base["mm"]),
                )
            motions = []
            for run in doc["launches"]:
                move = None
                for row in run:
                    event = row["event"]
                    assert not event.startswith("PICK ")
                    if event == "LOWER_RL":
                        assert move is None
                        move = row["move"]
                        assert move["actor"] == "PPO"
                        assert all(
                            int(np.argmax(t["logits"])) == t["id"]
                            for t in move["tokens"]
                        )
                    if event == "LOWER_DONE" or (
                        event == "HALTED" and row.get("motion")
                    ):
                        trace = row["motion"]
                        q = skill_q.predict(
                            skill_q.weights(weights),
                            np.array([v["state"] for v in trace]),
                        )
                        assert np.allclose(
                            q, np.array([v["q"] for v in trace]), atol=0.00004
                        )
                        assert all(
                            skill_q.NAMES[i] == t["cmd"]
                            for i, t in zip(q.argmax(1), trace)
                        )
                        if event == "LOWER_DONE":
                            assert (
                                trace[-1]["cmd"] == "DONE"
                                and trace[-1]["tick"] == row["steps"]
                            )
                            assert any(x["grip"] is not None for x in trace)
                        motions.append(
                            dict(
                                upper=[x["token"] for x in move["tokens"]],
                                decisions=len(trace),
                                controller_ticks=row.get("steps"),
                                grip_checks=sum(x["grip"] is not None for x in trace),
                                lower=[x["cmd"] for x in trace],
                            )
                        )
                        move = None
                    if event == "HALTED":
                        result["error"] = row["error"]
            if doc["success"]:
                assert len(doc["stable"]) == 30 and all(doc["stable"])
                assert doc["launches"][-1][-1]["event"] == "RESTORED"
                assert doc["launches"][-1][-2]["tokens"][0]["token"] == "STOP"
            result["motions"] = motions
            result["decisions"] = sum(v["decisions"] for v in motions)
            results.append(result)
            print(
                noise,
                c,
                result["success"],
                doc["commands"],
                len(motions),
                result["decisions"],
                result.get("error", ""),
            )
    out.mkdir(exist_ok=True, parents=True)
    (out / "joint_tests.json").write_text(
        json.dumps(dict(policy=key, runs=results), indent=1)
    )
    print("passed", sum(int(d["success"]) for d in results), "of", len(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("Lower"))
    args = p.parse_args()
    check(args.root, args.out)
