"""Spectator cameras for the recorded Dual-RL episode. No policy inputs are changed."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_render as vr  # noqa: E402
from demo_samples import SAMPLES  # noqa: E402


def smooth(t):
    y = np.clip(t, 0, 1)
    return (3 - 2 * y) * y * y


def views(root, folder, preview):
    vr.W, vr.H = 1440, 960
    v = vr.Camera(root, folder)

    def take(k, focus, distance, pitch, turn, name):
        t = np.deg2rad(turn)
        p = np.deg2rad(pitch)
        eye = np.array(focus) + distance * np.array(
            [np.cos(t) * np.cos(p), np.sin(t) * np.cos(p), np.sin(p)]
        )
        v.sample(k, eye, focus, name)

    for tag, k in [("goal", 0), ("initial", 1), ("result", -1)]:
        samples = [
            r[1]
            for r in SAMPLES
            if r[0] == "title" and tag == ("result" if r[2] else "goal")
        ]
        for j in samples if preview else range(108):
            f = j / 107
            take(
                k,
                [0.175, 0.15, 0.055],
                0.61 - 0.028 * smooth(f),
                38 + 8 * f,
                8 * f - 4,
                f"{tag}{j:03}",
            )
        print(tag, flush=True)

    specs = [
        (0.522, 39, -6, 0.69),
        (0.403, 32, 20, 0.89),
        (0.39, 28, -32, 0.91),
        (0.41, 36, 29, 0.9),
        (0.4, 36, 16, 0.88),
        (0.342, 42, -6, 0.94),
    ]
    for j, e in enumerate(v.targets):
        m = e["move"]
        goal = np.array(m["dst"][:2]) / 1000
        start = np.array(m["src"][:2]) / 1000
        mid = (goal + start) * 0.5
        traj = [x["tick"] for x in e["motion"] if x["cmd"] == "FORWARD"]
        distance, pitch, turn, track = specs[j]
        ticks = (
            [r[2] for r in SAMPLES if r[0] == "move" and r[1] == j]
            if preview
            else range(0, e["steps"] + 1, 1 if j == 5 else 2)
        )
        for tick in ticks:
            u = tick / e["steps"]
            flight = smooth((tick - traj[0] + 35) / (traj[-1] - traj[0] + 75))
            focus = start * (1 - flight) + goal * flight
            focus = focus * 0.75 + mid * 0.25
            focus = focus * track + np.array([0.176, 0.15]) * (1 - track)
            z = 0.049 + 0.017 * np.sin(np.pi * u) + 0.012 * (j >= 4)
            pull = smooth((tick - 310) / 84) + 1 - smooth(tick / 88)
            if j == 5:
                pitch = (
                    38 + 7 * smooth((tick - 126) / 92) - 13 * smooth((tick - 220) / 86)
                )
                z = 0.047 + 0.029 * np.sin(np.pi * u)
            take(
                e["start"] + tick,
                [*focus, z],
                distance + 0.06 * pull,
                pitch,
                turn + 12 * (u - 0.5),
                f"{j}-{tick:03}",
            )
        if not preview and j < 5 and e["steps"] % 2:
            take(
                e["end"],
                [*focus, z],
                distance + 0.06 * pull,
                pitch,
                turn + 12 * (u - 0.5),
                f"{j}-{e['steps']:03}",
            )
        print(j, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    views(a.root, a.folder, a.preview)
