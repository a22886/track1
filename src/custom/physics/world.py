"""Dual-arm rigid-body scene and front/wrist views, independent of the policy."""

import os
from pathlib import Path
import numpy as np
from . import robot as lift
from .robot import ArmKinematics, build, sapien


HZ = lift.HZ

BASE_Y = 0.10

LEFT = 0

RIGHT = 1

GREEN = "Green cube (3 cm)"

MIXED = ((0.19, -0.05), (0.24, 0.05))

TARGET = {"red": (0.215, -0.19), "green": (0.215, 0.19)}

HOME = {"red": (0.185, -0.19), "green": (0.185, 0.19)}

ZONES = {
    "red": (0.16, 0.28, -0.27, -0.11),
    "green": (0.16, 0.28, 0.11, 0.27),
}

LOW, HIGH, PARK = 0.109, 0.15, 0.176


def sample(rng, spread=30.0, gap=0.05):
    for _ in range(10000):
        red, green = rng.uniform(
            [MIXED[0][0], MIXED[0][1]], [MIXED[1][0], MIXED[1][1]], size=(2, 2)
        )
        if np.linalg.norm(red - green) >= gap:
            return red, green, rng.uniform(-spread, spread, 2)
    raise RuntimeError("Invalid Sort position sampler")


def camera_rgb(camera):
    camera.take_picture()
    return np.clip(camera.get_picture("Color")[:, :, :3] * 255, 0, 255).astype(np.uint8)


class World:
    def __init__(self):
        # The repository includes simplified meshes. The original course
        # SO101 folder can be selected for replay of the archived benchmark.
        default = Path(__file__).resolve().parents[3] / "simulation/track1_gym/robot"
        urdf = Path(os.environ.get("TRACK1_SO101", default)) / "so101.urdf"
        scene, right, red, right_wrist, overview = build(
            urdf, prepare_robot=lift.jaw_collisions, cube_xy=TARGET["red"]
        )
        self.scene = scene
        self.overview = overview
        scene.set_timestep(1 / HZ)
        self.right = right
        self.right.set_root_pose(sapien.Pose([0.0, -BASE_Y, 0.0]))
        self.right_wrist = right_wrist
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        builder = loader.load_file_as_articulation_builder(str(urdf))
        lift.jaw_collisions(builder)
        self.left = builder.build()
        if self.left is None or self.left.dof != 6:
            raise RuntimeError("Expected the six driven joints of the left SO-101")
        self.left.set_root_pose(sapien.Pose([0.0, BASE_Y, 0.0]))
        camera_link = next(
            link for link in self.left.links if link.name == "camera_link"
        )
        self.left_wrist = scene.add_mounted_camera(
            "Left wrist",
            camera_link.entity,
            sapien.Pose(),
            640,
            480,
            np.deg2rad(50),
            0.01,
            10,
        )
        self.red = red
        cube_builder = scene.create_actor_builder()
        cube_builder.add_box_visual(
            half_size=[0.015] * 3, material=[0.014, 0.59, 0.044]
        )
        cube_builder.add_box_collision(half_size=[0.015] * 3)
        cube_builder.initial_pose = sapien.Pose([*TARGET["green"], 0.01505])
        self.green = cube_builder.build(name=GREEN)
        self.bodies = [
            cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            for cube in (self.red, self.green)
        ]
        for robot in (self.left, self.right):
            for shape in robot.links:
                for collision in shape.collision_shapes:
                    collision.contact_offset = 0.0005
            for i, joint in enumerate(robot.active_joints):
                if i == 5:
                    joint.set_drive_properties(
                        stiffness=1.6, damping=0.045, force_limit=0.28
                    )
                else:
                    joint.set_drive_properties(
                        stiffness=42, damping=1.5, force_limit=3.0
                    )
            robot.solver_position_iterations = 24
            robot.solver_velocity_iterations = 6
        for body in self.bodies:
            body.solver_position_iterations = 24
            body.solver_velocity_iterations = 6
            for shape in body.collision_shapes:
                shape.physical_material = sapien.physx.PhysxMaterial(0.7, 0.6, 0.0)
                shape.contact_offset = 0.0005
        self._make_target_visuals()
        self.front = scene.add_camera("Sort front", 640, 480, np.deg2rad(50), 0.01, 10)
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
        pose[:3, 3] = [0.20, 0.0, 0.55]
        self.front.set_local_pose(sapien.Pose(pose))
        self.home = {
            side: self.solve(side, *HOME[color], PARK)
            for side, color in ((LEFT, "green"), (RIGHT, "red"))
        }
        self.models = {
            side: ArmKinematics(robot)
            for side, robot in ((LEFT, self.left), (RIGHT, self.right))
        }
        self.gripper = {
            robot: next(link for link in robot.links if link.name == lift.FIXED)
            for robot in (self.left, self.right)
        }
        self.reset(*sample(np.random.default_rng(0)), offsets=None, settle=False)

    def _make_target_visuals(self):
        builder = self.scene.create_actor_builder()

        def mat(x0, x1, y0, y1, color, z=0.00018):
            builder.add_box_visual(
                pose=sapien.Pose([(x0 + x1) / 2, (y0 + y1) / 2, z]),
                half_size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.00005],
                material=color,
            )

        mat(0.16, 0.28, -0.27, -0.11, [0.84, 0.56, 0.56])
        mat(0.16, 0.28, 0.11, 0.27, [0.56, 0.80, 0.59])
        mat(0.17, 0.27, -0.10, 0.10, [0.67, 0.68, 0.70], z=0.00016)
        for y in (-0.105, 0.105):
            mat(0.16, 0.28, y - 0.002, y + 0.002, [0.02, 0.02, 0.025], z=0.00022)
        builder.build_static(name="Sort target zones")

    def solve(self, side, x, y, z, guess=None, mask=None, yaw=0.0):
        robot = self.left if side == LEFT else self.right
        base_y = BASE_Y if side == LEFT else -BASE_Y
        model = self.models[side] if hasattr(self, "models") else ArmKinematics(robot)
        index = next(link.index for link in robot.links if link.name == lift.FIXED)
        initial = (
            np.array([0.0, -0.24, 0.30, 1.38, 0.0, lift.OPEN])
            if guess is None
            else guess
        )
        angle = float(yaw) / 2
        rotated = np.array(
            [
                np.cos(2 * angle) * -0.009 - np.sin(2 * angle) * 0.0002,
                np.sin(2 * angle) * -0.009 + np.cos(2 * angle) * 0.0002,
            ]
        )
        q, ok, error = model.compute_inverse_kinematics(
            index,
            sapien.Pose(
                [x + rotated[0], y - base_y + rotated[1], z],
                [np.cos(angle), 0.0, 0.0, np.sin(angle)],
            ),
            initial,
            np.ones(6) if mask is None else mask,
            100,
        )
        if not ok:
            raise ValueError(
                f"Unreachable {side} gripper pose {(x, y, z)} error={error:.6f}"
            )
        return q

    def reset(self, red, green, yaws, offsets=None, settle=True):
        initial = np.stack([self.home[LEFT], self.home[RIGHT]])
        if offsets is not None:
            initial = np.clip(
                initial + np.deg2rad(np.asarray(offsets, dtype=np.float32)),
                self.left.get_qlimits()[:, 0],
                self.left.get_qlimits()[:, 1],
            ).astype(np.float32)
        for robot, q in zip((self.left, self.right), initial):
            robot.set_qpos(q)
            robot.set_qvel(np.zeros_like(q))
            lift.command(robot, q)
        for cube, body, xy, yaw in zip(
            (self.red, self.green), self.bodies, (red, green), yaws
        ):
            angle = np.deg2rad(yaw) / 2
            cube.pose = sapien.Pose(
                [*xy, 0.01505], [np.cos(angle), 0, 0, np.sin(angle)]
            )
            body.set_linear_velocity(np.zeros(3))
            body.set_angular_velocity(np.zeros(3))
            body.wake_up()
        if settle:
            for _ in range(HZ // 2):
                self.step()
        self.start = np.array([cube.pose.p for cube in (self.red, self.green)])
        drift = float(np.linalg.norm(self.start[:, :2] - [red, green], axis=1).max())
        return drift <= 0.0005

    def step(self):
        for robot in (self.left, self.right):
            robot.set_qf(
                robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
            )
        self.scene.step()

    def observe(self):
        self.scene.update_render()
        return {
            "images": {
                "front": camera_rgb(self.front),
                "left_wrist": camera_rgb(self.left_wrist),
                "right_wrist": camera_rgb(self.right_wrist),
            },
            "state": {
                "left_arm": self.left.get_qpos().astype(np.float32),
                "right_arm": self.right.get_qpos().astype(np.float32),
            },
        }


class Cameras:
    def __init__(self, scene, wrist):
        import cv2

        self.scene, self.wrist = scene, wrist
        self.table = None
        self.jitter = None
        # Front footage in the course Lift data is overhead. The right arm
        # projects toward the upper left and world +X runs down the image.
        self.front = scene.add_camera(
            "ACT front", 640, 480, np.deg2rad(73.63), 0.01, 10
        )
        mat = np.eye(4)
        mat[:3, :3] = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
        mat[:3, 3] = [0.241, 0.182, 0.407]
        self.front.set_local_pose(sapien.Pose(mat))
        # Approximate radial distortion, retaining monotonic projection near the edges.
        y, x = np.indices((480, 640), np.float32)
        dx, dy = (x - 327.46) / 570.2174, (y - 260.84) / 570.1797
        r2 = dx * dx + dy * dy
        f = self.front.get_intrinsic_matrix()[0, 0]
        scale = f * (1 + 0.7354 * r2)
        self.map = cv2.convertMaps(320 + dx * scale, 240 + dy * scale, cv2.CV_16SC2)
        # Visual-only board and markings. No extra collision bodies.
        board = scene.create_actor_builder()

        def band(x, y, z, w, h, color):
            board.add_box_visual(
                pose=sapien.Pose([x, y, z]), half_size=[w, h, 0.00005], material=color
            )

        band(0.2, 0.15, -0.0002, 0.68, 0.8, [0.76, 0.74, 0.73])
        for entity in scene.entities:
            if entity.name == "Table":
                for component in entity.components:
                    for shape in getattr(component, "render_shapes", []):
                        shape.material.base_color = [0.76, 0.74, 0.73, 1.0]
        ink = [0.012, 0.012, 0.018]
        for y in [-0.093, 0.111, 0.293, 0.477]:
            band(0.199, y, 0.00012, 0.10, 0.009, ink)
        for x in [0.109, 0.299]:
            band(x, 0.192, 0.00018, 0.009, 0.294, ink)
        board.initial_pose = sapien.Pose()
        board.build_static(name="ACT board visuals")

    def read(self):
        import cv2

        self.scene.update_render()

        def camera_rgb(cam):
            cam.take_picture()
            color = cam.get_picture("Color")[:, :, :3]
            return cv2.convertScaleAbs(np.ascontiguousarray(color), alpha=255)

        front = cv2.remap(
            camera_rgb(self.front),
            *self.map,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        hand = camera_rgb(self.wrist)
        if self.table is not None:
            from .alignment import appearance

            front, hand = appearance(self, front, hand)
        if self.jitter:

            def change(im, dx, dy, gain, bias):
                transform = np.float32([[1, 0, dx], [0, 1, dy]])
                moved = cv2.warpAffine(
                    im, transform, (640, 480), borderMode=cv2.BORDER_REPLICATE
                )
                return cv2.convertScaleAbs(moved, alpha=gain, beta=bias)

            front, hand = [change(im, *p) for im, p in zip((front, hand), self.jitter)]
        return front, hand
