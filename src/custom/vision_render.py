"""SAPIEN camera replay. Every robot and block transform is a recorded physics sample."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from physics.robot import look_at, sapien
from physics.world import camera_rgb
from physics.table import Table

KEYS = "RGBYPC"
W, H = 1440, 900


class Camera:
    def __init__(self, root, folder=None):
        self.root = root
        self.data = dict(np.load(root / "poses.npz"))
        self.frames = self.data.pop("poses")
        self.n = (self.frames.shape[1] - 12) // 7
        self.scene = Table(self.n)
        self.cam = self.scene.world.scene.add_camera(
            "Decision replay", W, H, np.deg2rad(31), 0.01, 10
        )
        trace = (
            "decisions.json"
            if root.resolve() == Path(__file__).resolve().parent / "Lower"
            else "commands.json"
        )
        self.targets = json.loads((root / trace).read_text())["actions"]
        self.out = folder if folder is not None else root / "renders"
        self.out.mkdir(exist_ok=True, parents=True)

    def sample(self, i, eye, center, name):
        row = self.frames[i]
        for robot, q in zip(self.scene.robots, row[:12].reshape(2, 6)):
            robot.set_qpos(q)
        for cube, v in zip(self.scene.cubes, row[12:].reshape(self.n, 7)):
            cube.pose = sapien.Pose(v[:3], v[3:])
        self.cam.set_local_pose(look_at(eye, center))
        self.scene.world.scene.update_render()
        im = camera_rgb(self.cam)
        p = self.cam.get_intrinsic_matrix() @ self.cam.get_extrinsic_matrix()[:3]
        depth = -self.cam.get_picture("Position")[:, :, 2]

        def project(points):
            q = points @ p[:, :3].T + p[:, 3]
            return q[:, :2] / q[:, 2:], q[:, 2]

        # The same top ink masks as in the camera test, with depth occlusion.
        local = (
            np.array([[-15, -15, 15], [-15, 15, 15], [15, 15, 15], [15, -15, 15]])
            * 0.001
        )
        for c, cube in zip(KEYS, self.scene.cubes):
            mat = cube.pose.to_transformation_matrix()
            xy, z = project(local @ mat[:3, :3].T + mat[:3, 3])
            u, v = np.maximum(0, np.floor(xy.min(0)).astype(int))
            r, b = np.minimum([W, H], np.ceil(xy.max(0)).astype(int))
            if r <= u or b <= v:
                continue
            warp = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [39, 0], [39, 39], [0, 39]]),
                np.float32(xy - [u, v]),
            )
            alpha = (
                cv2.warpPerspective(self.data[c], warp, (r - u, b - v)).astype("f")
                / 255
            )
            iz = np.linalg.lstsq(np.c_[xy - [u, v], np.ones(4)], 1 / z, rcond=None)[0]
            yy, xx = np.ogrid[: b - v, : r - u]
            top = 1 / (xx * iz[0] + yy * iz[1] + iz[2])
            alpha *= abs(depth[v:b, u:r] - top) < 0.0017
            a = alpha[:, :, None]
            target = im[v:b, u:r]
            target[:] = (target * (1 - a) + a * (17 if c in "YC" else 246)).astype(
                np.uint8
            )
        cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            self.out / (name + ".jpg")
        )

    def action(self, j, i):
        e = self.targets[j]
        m = e["move"]
        frac = (i - e["start"]) / e["steps"]
        mid = (m["src"][1] + m["dst"][1]) / 2000
        mid = 0.6 * mid + 0.4 * 0.15
        # Alternate full rig and close angled views. Pan only the spectator camera.
        angle = [0.16, -0.28, 0.14, 0.32, -0.38, 0.18, -0.12, 0.33, -0.25][
            j % 9
        ] + 0.115 * (frac - 0.5)
        tight = j in [1, 3, 4, 6, 8]
        center = np.array(
            [
                0.156 if tight else 0.140,
                mid if tight else 0.154,
                0.080 if tight else 0.091,
            ]
        )
        elev = (0.83 if j in [1, 3, 4, 7] else 0.56) + 0.05 * np.sin(frac * np.pi)
        d = 0.523 if tight else 0.73
        delta = d * np.array(
            [np.cos(angle) * np.cos(elev), np.sin(angle) * np.cos(elev), np.sin(elev)]
        )
        self.sample(i, center + delta, center, f"{i:05}")

    def run(self, preview):
        for j, e in enumerate(self.targets):
            seq = (
                range(e["start"], e["end"] + 1, 2)
                if not preview
                else [e["start"] + q for q in [0, 84, 140, 188, 265]]
            )
            for i in seq:
                self.action(j, i)
            print("rendered", j, flush=True)
        for n, i in [("goal", 0), ("start", 1), ("end", -1)]:
            for j in [0] if preview else range(96):
                a = j / 95 - 0.5
                self.sample(
                    i,
                    [0.65, 0.151 + 0.115 * a, 0.41 + 0.02 * a],
                    [0.161, 0.155, 0.055],
                    f"{n}{j:03}",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    Camera(a.root).run(a.preview)
