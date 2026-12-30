"""Offline regression tests for the direct-actor path. No robot or simulator."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from RestoreKit import direct, photo, plan, session

ROOT = Path(__file__).resolve().parent
ACTOR = ROOT / "RestoreKit" / "actor.npz"
DATA = ROOT / "Direct"


class DirectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.goal, _ = photo.decode(session.read(DATA / "goal.png"))
        cls.live, _ = photo.decode(
            session.read(DATA / "shuffled.png"), cls.goal["poses"]
        )
        cls.finish, _ = photo.decode(
            session.read(DATA / "finish.png"), cls.goal["poses"]
        )

    def test_ppo_does_not_call_planner(self):
        with (
            patch.dict(os.environ, TRACK1_PPO=str(ACTOR)),
            patch.object(
                plan, "decide", side_effect=AssertionError("No planner allowed")
            ),
            patch.object(
                plan, "features", side_effect=AssertionError("No afterstates")
            ),
        ):
            m = session.decide(self.live, self.goal)
            self.assertEqual(
                [z["token"] for z in m["tokens"]],
                ["PICK RIGHT R", "PLACE_GOAL", "RELEASE"],
            )
            trace = []
            self.assertIsNone(session.decide(self.finish, self.goal, trace))
            self.assertEqual(trace[0]["token"], "STOP")

    def test_reject_without_retry(self):
        with (
            patch.dict(os.environ, TRACK1_PPO=str(ACTOR)),
            patch.object(
                plan, "decide", side_effect=AssertionError("Fallback detected")
            ),
        ):
            for invalid in ([20], [0, 0, 0], [0, 12, 19], [19], [10, 18, 20]):
                with patch.object(
                    direct, "generate", return_value=[dict(id=i) for i in invalid]
                ) as gen:
                    with self.assertRaisesRegex(ValueError, "halted"):
                        session.decide(self.live, self.goal)
                    gen.assert_called_once()

    def test_replay_logits(self):
        for filename, weights in [
            ("commands.json", ACTOR),
            ("demo-300.json", DATA / "0300.npz"),
        ]:
            report = json.loads((DATA / filename).read_text())
            self.assertEqual(
                report["actor_sha256"], hashlib.sha256(weights.read_bytes()).hexdigest()
            )
            for action in report["actions"]:
                rows = action["move"]["tokens"]
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertEqual(row["id"], int(np.argmax(row["logits"])))
                    if "pixel" in row:
                        self.assertEqual(
                            row["pixel"], int(np.argmax(row["pixel_logits"]))
                        )
            self.assertEqual(int(np.argmax(report["stop"][0]["logits"])), 20)


if __name__ == "__main__":
    unittest.main()
