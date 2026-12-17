"""Feedback for one active arm. Never infer a reached pose from a plant model."""

from collections import deque
from time import monotonic
import numpy as np
from .board import wrist_evidence


class Feedback:
    def __init__(self):
        self.clock = monotonic
        self.samples = deque(maxlen=7)
        self.origin = None
        self.started = False
        self.since = None
        self.reason = None
        self.wait = self.total_wait = self.longest_wait = 0
        self.peak_delay = 0.0
        self.sample_start = None
        self.sample_goal = None
        self.wrist = deque(maxlen=5)
        self.grip = "not checked"

    def observe(self, measured):
        self.samples.append(measured.copy())
        if self.origin is None and len(self.samples) == 3:
            self.origin = np.median(self.samples, axis=0)

    def progress(self, requested):
        # One combined displacement along the requested motion. Two out
        # of three samples reject a single jump; ignore the gripper.
        length = np.linalg.norm(requested)
        if length < 1:
            return True
        delta = np.array(self.samples)[-3:, :5] - self.origin[:5]
        return (
            np.count_nonzero(delta @ (requested / length) >= min(0.8, 0.15 * length))
            >= 2
        )

    def pause(self, arm, last, reason):
        now = self.clock()
        if self.since is None:
            self.since = now
        elapsed = now - self.since
        self.reason = reason
        if elapsed >= 1.2:
            side = ("left", "right")[arm]
            raise ValueError(
                f"{side} arm: {reason} for {elapsed:.2f}s. Check console limits and feedback. Last request {last.round(2).tolist()}, observed {self.samples[-1].astype(float).round(2).tolist()} (model units)."
            )
        self.wait += 1
        self.longest_wait = max(self.longest_wait, self.wait)
        self.total_wait += 1
        if reason != "waiting for stable feedback":
            self.peak_delay = max(elapsed, self.peak_delay)
        return last.copy()

    def resume(self):
        self.wait = 0
        self.reason = None
        self.since = None

    def ahead(self, last, candidate, rate):
        measured = self.samples[-1][:5]
        gap = np.abs(last[:5] - measured)
        future = np.abs(candidate[:5] - measured)
        # A joint already at a bounded target never needs to catch up.
        # Other joints moving cannot mask a completely stalled joint.
        stalled = (gap > 7) & (np.ptp(np.asarray(self.samples)[:, :5], axis=0) < 0.55)
        return bool(
            np.any((future > gap + 1.0e-4) & ((future > 4.5 * rate[:5]) | stalled))
        )

    def trim(self, target, key):
        # One bounded correction per approach from *settled* observations.
        # Never reuse the previous approach sample or a learned servo bias.
        if key != self.sample_goal:
            self.sample_goal = key
            self.sample_start = self.clock()
        elapsed = self.clock() - self.sample_start
        window = np.asarray(self.samples)[-5:, 1:4]
        stationary = np.max(np.abs(window[-2:].mean(0) - window[:2].mean(0))) < 0.45
        if elapsed < min(0.85, 0.25 + self.peak_delay) or (
            not stationary and elapsed < 1.0
        ):
            return None
        if not stationary:
            return np.zeros(3)
        errors = target[1:4] - window
        delta = np.median(errors, axis=0)
        stable = (np.sign(errors) == np.sign(delta)).sum(axis=0) >= 4
        return np.where(stable & (np.abs(delta) > 0.35), np.clip(delta, -4, 4), 0.0)

    def check_jaw(self, skill, images):
        # Only insist on evidence of closure here. A moving jaw alone
        # does not establish a successful grasp.
        key = ("left_wrist", "right_wrist")[skill.arm] if skill.is_sort else "wrist"
        self.wrist.append(wrist_evidence(images.get(key), skill.m["color"]))
        opening = float(np.median(np.asarray(self.samples)[-3:, 5]))
        if opening > skill.closed + 0.7 * (skill.open - skill.closed):
            self.grip = "no closing motion"
            return False
        jaw_contact = opening > skill.closed + 1.0
        seen = sum(self.wrist) >= 2
        self.grip = (
            "contact and color"
            if jaw_contact and seen
            else "contact only"
            if jaw_contact
            else "color only"
            if seen
            else "unconfirmed"
        )
        return True
