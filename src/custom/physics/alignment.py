"""Lift real-to-sim calibration. Rendering and joint dynamics only, no controller logic."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .robot import sapien

DEFAULT = Path(__file__).with_name("alignment")


def load(folder=DEFAULT):
    with (folder / "lift.json").open(encoding="utf8") as f:
        params = json.load(f)
    if params["fit_episodes"] != list(range(40)):
        raise ValueError("Expected calibration from the 40 training episodes")
    return params


class Servo:
    """Approximate command transport, load bias and the original PhysX drive in series."""

    def __init__(self, mapping, params):
        self.map = mapping
        fitted = np.asarray(params["servo"])
        self.delay = fitted[:, 0]
        self.bias = fitted[:, 1:]
        self.i = np.arange(6)
        self.n = np.floor(self.delay).astype(int)
        self.mix = self.delay - self.n
        self.history = np.zeros((2 + max(self.n), 6))
        self.ready = False

    def step(self, action):
        q = action * self.map.gain + self.map.offset
        t = q[1] + q[2]
        basis = [1, np.sin(t), np.cos(t) - 1, np.sin(q[1]), np.cos(q[1]) - 1]
        target = action + np.clip(self.bias @ basis, -6, 6)
        if not self.ready:
            self.history[:] = target
            self.ready = True
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = target
        delayed = (1 - self.mix) * self.history[
            self.n, self.i
        ] + self.mix * self.history[self.n + 1, self.i]
        return self.map.target(delayed)


def align(cameras, robot, params, folder=DEFAULT):
    # The course camera_link remains the mount. Apply a fitted optical transform,
    # without altering the URDF, collisions, object poses or camera resolution.
    y0, x0, scale, k, d = params["front"]
    M = np.eye(4)
    M[:3, :3] = [[0, d, -1], [0, -1, -d], [-1, 0, 0]]
    M[:3, 1:] /= np.hypot(d, 1)
    M[:3, 3] = np.array([x0, y0, 570.2 / scale]) * 0.001
    cameras.front.set_local_pose(sapien.Pose(M))
    y, x = np.indices((480, 640), np.float32)
    dx, dy = (x - 327.46) / 570.2174, (y - 260.84) / 570.1797
    w = cameras.front.get_intrinsic_matrix()[0, 0] * (1 + k * (dx * dx + dy * dy))
    cameras.map = cv2.convertMaps(
        (320 + dx * w).astype("f"), (240 + dy * w).astype("f"), cv2.CV_16SC2
    )
    pars = params["wrist"]
    M[:3, :3] = Rotation.from_euler(
        "xyz", pars[3:6], degrees=True
    ).as_matrix() @ np.array([[0.0, -1, 0], [0.0, 0.0, 1], [-1.0, 0.0, 0]])
    M[:3, 3] = np.array(pars[:3]) * 0.001
    links = {
        link.name: link.entity_pose.to_transformation_matrix() for link in robot.links
    }
    correction = np.linalg.inv(links["camera_link"]) @ links["gripper_link"] @ M
    cameras.wrist.set_local_pose(sapien.Pose(correction))
    # Static tabletop from training frames. No object or hand masks go to the policy.
    bg = cv2.imdecode(
        np.fromfile(folder / "table.png", dtype=np.uint8), cv2.IMREAD_COLOR
    )
    cameras.table = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    cameras.static_ids = [
        e.per_scene_id
        for e in cameras.scene.entities
        if e.name in ("Table", "ACT board visuals")
    ]


def appearance(cameras, front, wrist):
    # Replace only *static* surfaces. Robot and block stay live in SAPIEN.
    raw = cameras.front.get_picture("Segmentation")[:, :, 1]
    static = np.zeros(raw.shape, bool)
    for static_id in cameras.static_ids:
        static |= raw == static_id
    mask = cv2.remap(
        static.astype(np.uint8),
        *cameras.map,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )
    front = cv2.convertScaleAbs(front, alpha=0.90, beta=6)
    cv2.copyTo(cameras.table, mask, front)
    front = cv2.GaussianBlur(front, (5, 5), 0.82)
    # Match shallow focus and warm white balance, retain the wrist's live view.
    wrist = cv2.resize(wrist, (160, 120), interpolation=cv2.INTER_AREA)
    wrist = cv2.GaussianBlur(wrist, (7, 7), 1.24)
    wrist = cv2.transform(
        wrist, np.array([[1.05, 0, 0, 6], [0, 0.98, 0, 4], [0, 0, 0.95, 6]], np.float32)
    )
    return front, cv2.resize(wrist, (640, 480), interpolation=cv2.INTER_LINEAR)
