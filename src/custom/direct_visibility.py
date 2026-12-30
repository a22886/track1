"""Measure reacquisition with the actual simulated front camera and v2 parked arms."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from physics.table import arrange
from RestoreKit import photo
from RestoreKit.actor_input import PIXELS
from physics.table import Table


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "recording", type=Path, help="poses.npz from a v2 console-home recording"
    )
    p.add_argument("out", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(2)
    t = Table(2)
    arrange(t, [[191, 60, 0], [187, 240, 0]], [0, 0])
    q = np.load(a.recording)["poses"][1, :12].reshape(2, 6)
    for arm, vals in zip(t.robots, q):
        arm.set_qpos(vals)
    data = []
    for x, y in PIXELS:
        keep = []
        for yaw in [0, 22, 44]:
            t.spawn("R", np.array([x, y]) / 1000, 0, yaw)
            t.spawn("G", np.array([190, 275 if y < 150 else 25]) / 1000, 0, 0)
            t.world.scene.update_render()
            im = t.trial.observation()["images"]["front"]
            try:
                r = photo.decode(im)[0]["poses"]["R"]
                ok = (
                    np.linalg.norm(np.subtract(r[:2], [x, y])) < 6
                    and abs(photo.wrap(r[3] - yaw)) < 8
                )
            except (ValueError, KeyError):
                ok = False
            keep.append(int(ok))
        data.append(dict(x=int(x), y=int(y), observed=keep))
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2))
    print(np.array([sum(row["observed"]) for row in data]).reshape(6, 18))


if __name__ == "__main__":
    main()
