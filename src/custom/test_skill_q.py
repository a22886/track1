"""Offline tests for online feedback, reward learning and the dual controller."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from RestoreKit import motor, session, skill_q
from RestoreKit.rl_motor import Skill
from train_skill_q import test as evaluate

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "RestoreKit" / "skill.npz"


def control():
    move = dict(color="R", arm=1, src=[191, -42, 0, -26], dst=[201, 30, 0, 0], on=None)
    home = np.array(
        [
            -3.86,
            -89.84,
            94.21,
            70.75,
            -1.21,
            14.37,
            7.85,
            -85.80,
            91.90,
            67.21,
            2.0,
            22.48,
        ],
        dtype="f",
    )
    limits = [(np.array([-100] * 5 + [0]), np.ones(6) * 100)] * 2
    return Skill(move, home, limits, WEIGHTS, 1.0)


class TestSkill(unittest.TestCase):
    def test_no_trajectory_and_feedback(self):
        with patch.object(
            motor, "trajectory", side_effect=AssertionError("Old path used")
        ):
            a = control()
            normal = a.step(a.home.copy(), {})
            self.assertEqual(a.trace[0]["cmd"], "EXTEND")
            self.assertLess(len(a.queue), 30)
            self.assertTrue(np.array_equal(normal[:6], a.home[:6]))
            b = control()
            delayed = b.home.copy()
            delayed[6] += 6.0
            cmd = b.step(delayed, {})
            self.assertEqual(b.trace[0]["cmd"], "HOLD")
            self.assertTrue(np.array_equal(cmd, b.home))

    def test_no_silent_advance_when_wrist_is_empty(self):
        a = control()
        a.axis = np.array([5, 0, 0, 0])
        measured = a.home.copy()
        measured[-1] = (0.2 - a.offset[-1]) / a.scale[-1]
        obs = dict(
            state=dict(right_arm=measured[6:]),
            images=dict(right_wrist=np.zeros((480, 640, 3), np.uint8)),
        )
        with self.assertRaisesRegex(ValueError, "Unconfirmed grasp"):
            a.step(measured, obs)
        self.assertFalse(a.queue)

    def test_bad_output_is_rejected(self):
        for action in [9, 1]:
            a = control()
            with patch.object(
                skill_q, "select", return_value=(action, np.zeros(10))
            ) as fn:
                with self.assertRaisesRegex(ValueError, "Premature|outside"):
                    a.step(a.home.copy(), {})
                fn.assert_called_once()
                self.assertFalse(a.queue)

    def test_unseen_delay_patterns(self):
        w = skill_q.weights(WEIGHTS)

        def policy(s):
            return skill_q.predict(w, s).argmax(1)

        for i in [0, 1]:
            success, _ = evaluate(policy, 821177 + i, n=1024, perturb=bool(i))
            self.assertGreater(success, 0.99)

    def test_no_legacy_fallback(self):
        with patch.dict(os.environ, TRACK1_PPO="", TRACK1_SKILL_Q=str(WEIGHTS)):
            with self.assertRaisesRegex(ValueError, "requires"):
                session.policy_id()

    def test_recorded_trace(self):
        d = json.loads((HERE / "Lower" / "decisions.json").read_text())
        count = 0
        for e in d["actions"]:
            trace = e["motion"]
            scores = skill_q.predict(
                skill_q.weights(WEIGHTS), np.array([v["state"] for v in trace])
            )
            self.assertEqual(
                [v["cmd"] for v in trace], [skill_q.NAMES[i] for i in scores.argmax(1)]
            )
            self.assertTrue(
                np.allclose(scores, np.array([v["q"] for v in trace]), atol=0.00004)
            )
            count += len(trace)
        self.assertEqual(count, 360)


if __name__ == "__main__":
    unittest.main()
