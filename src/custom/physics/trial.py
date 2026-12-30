"""Isolated version of the original dual-arm 30 Hz trial loop."""

from pathlib import Path
import cv2
import numpy as np
from . import alignment as real_alignment, robot as lift
from .robot import sapien
from .world import Cameras, World, LEFT, RIGHT, camera_rgb

HERE = Path(__file__).resolve().parent


FPS = 30

LEFT_BASE_Y = 0.30

RIGHT_BASE_Y = 0.0

ZONES = {
    "red": (0.118, 0.290, -0.084, 0.102),
    "green": (0.118, 0.290, 0.302, 0.468),
}


def wrist_look(wrist):
    wrist = cv2.resize(wrist, (160, 120), interpolation=cv2.INTER_AREA)
    wrist = cv2.GaussianBlur(wrist, (7, 7), 1.24)
    wrist = cv2.transform(
        wrist, np.array([[1.05, 0, 0, 6], [0, 0.98, 0, 4], [0, 0, 0.95, 6]], np.float32)
    )
    return cv2.resize(wrist, (640, 480), interpolation=cv2.INTER_LINEAR)


class JointMap:
    def __init__(self, robot, side):
        # The exported ranges match the source calibration files exactly.
        with np.load(HERE.parent / "RestoreKit/weights.npz") as weights:
            low, high = weights[side].T
        self.gain = (high - low) * (2 * np.pi / 4096) / [200, 200, 200, 200, 200, 100]
        self.offset = (low - 2048) * (2 * np.pi / 4096) + self.gain * [
            100,
            100,
            100,
            100,
            100,
            0,
        ]
        # The course arm calibration ranges are wider than the nominal URDF
        # stops for several joints (especially shoulder_lift and the gripper).
        # The recorded Sort actions reach those wider real-robot positions, so
        # keep the simulated articulation inside the same hardware range.
        units_lo = np.array([-100, -100, -100, -100, -100, 0], dtype=np.float32)
        units_hi = np.array([100, 100, 100, 100, 100, 100], dtype=np.float32)
        self.lo = units_lo * self.gain + self.offset
        self.hi = units_hi * self.gain + self.offset
        for joint, lo, hi in zip(robot.active_joints, self.lo, self.hi):
            joint.set_limits([float(lo), float(hi)])

    def state(self, q):
        return ((q - self.offset) / self.gain).astype(np.float32)

    def target(self, action):
        return np.clip(action * self.gain + self.offset, self.lo, self.hi).astype(
            np.float32
        )


def inside_target(xy, color):
    x0, x1, y0, y1 = ZONES[color]
    return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)


def resting(cube):
    pose = cube.pose.to_transformation_matrix()
    body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    return bool(
        pose[2, 2] > 0.995
        and abs(lift.clearance(cube)) < 0.001
        and np.linalg.norm(body.linear_velocity) < 0.008
        and np.linalg.norm(body.angular_velocity) < 0.25
    )


class SortACTTrial:
    def __init__(
        self, world, cams, maps, policy, case, initial_units, servo_params=None
    ):
        self.world = world
        self.cams = cams
        self.maps = maps
        self.policy = policy
        self.servo = (
            {
                side: real_alignment.Servo(maps[side], servo_params)
                for side in (LEFT, RIGHT)
            }
            if servo_params is not None
            else None
        )
        self.case = [*case[0], *case[1], *case[2]]
        self.error = None
        red, green, yaws = case
        # Setting the two arms to the mean first-frame state of the training
        # demonstrations, rather than the scripted IK home above the target areas.
        self.initial_q = {
            LEFT: maps[LEFT].target(initial_units[:6]),
            RIGHT: maps[RIGHT].target(initial_units[6:]),
        }
        for robot, q in (
            (world.left, self.initial_q[LEFT]),
            (world.right, self.initial_q[RIGHT]),
        ):
            robot.set_qpos(q)
            robot.set_qvel(np.zeros_like(q))
            lift.command(robot, q)
        for cube, body, xy, yaw in zip(
            (world.red, world.green), world.bodies, (red, green), yaws
        ):
            angle = np.deg2rad(yaw) / 2
            cube.pose = sapien.Pose(
                [*xy, 0.01505], [np.cos(angle), 0, 0, np.sin(angle)]
            )
            body.set_linear_velocity(np.zeros(3))
            body.set_angular_velocity(np.zeros(3))
            body.wake_up()
        for _ in range(lift.HZ // 2):
            world.step()
        self.start = np.array([cube.pose.p for cube in (world.red, world.green)])
        drift = float(np.linalg.norm(self.start[:, :2] - [red, green], axis=1).max())
        if drift > 0.0005:
            self.error = f"initialization drift {drift * 1000:.3f} mm"
        self.policy.reset()
        self.t = 0
        self.queries = 0
        self.streak = 0
        self.peak = {"red": 0.0, "green": 0.0}
        self.clipped = 0
        self.queue = []
        self.free = {"red": False, "green": False}
        self.inside = {"red": False, "green": False}
        self.ever = False
        self.trace = []
        self.action_ranges = []

    def observation(self):
        front, right_wrist = self.cams.read()
        left_wrist = wrist_look(camera_rgb(self.world.left_wrist))
        images = {"front": front, "left_wrist": left_wrist, "right_wrist": right_wrist}
        state = np.concatenate(
            (
                self.maps[LEFT].state(self.world.left.get_qpos()),
                self.maps[RIGHT].state(self.world.right.get_qpos()),
            )
        )
        return {
            "images": images,
            "state": {"left_arm": state[:6], "right_arm": state[6:]},
        }

    def measure(self):
        world = self.world
        red, green = world.red, world.green
        force_red = lift.forces(world.scene, red)
        force_green = lift.forces(world.scene, green)
        self.peak["red"] = max(self.peak["red"], lift.clearance(red))
        self.peak["green"] = max(self.peak["green"], lift.clearance(green))
        self.free = {
            "red": all(v < 1e-4 for name, v in force_red.items() if name != "Table"),
            "green": all(
                v < 1e-4 for name, v in force_green.items() if name != "Table"
            ),
        }
        self.inside = {
            "red": inside_target(red.pose.p[:2], "red"),
            "green": inside_target(green.pose.p[:2], "green"),
        }
        ok = (
            self.free["red"]
            and self.free["green"]
            and force_red["Table"] > 0.05
            and force_green["Table"] > 0.05
            and resting(red)
            and resting(green)
            and self.inside["red"]
            and self.inside["green"]
        )
        self.streak = self.streak + 1 if ok else 0
        self.ever |= self.streak >= FPS

    def advance(self):
        if self.error is not None:
            return False
        if not self.queue:
            self.queue.extend(self.policy.get_actions(self.observation()))
            self.queries += 1
        action = self.queue.pop(0)
        self.action_ranges.append(float(np.max(np.abs(action))))
        for side, robot, map_, target_units in (
            (LEFT, self.world.left, self.maps[LEFT], action[:6]),
            (RIGHT, self.world.right, self.maps[RIGHT], action[6:]),
        ):
            direct = map_.target(target_units)
            self.clipped += int(
                np.any(map_.state(direct) - target_units > 1e-4)
                or np.any(map_.state(direct) - target_units < -1e-4)
            )
            q = self.servo[side].step(target_units) if self.servo else direct
            lift.command(robot, q)
        for _ in range(lift.HZ // FPS):
            self.world.step()
        self.t += 1
        self.measure()
        return True


def build_scene():
    """Build the calibrated dual-arm scene and its real-aligned cameras."""
    world = World()
    for entity in list(world.scene.entities):
        if entity.name == "Sort target zones":
            world.scene.remove_actor(entity)
    world.left.set_root_pose(sapien.Pose([0.0, LEFT_BASE_Y, 0.0]))
    world.right.set_root_pose(sapien.Pose([0.0, RIGHT_BASE_Y, 0.0]))
    # The Lift table model ends at y=0.36 m, but the calibrated Sort target
    # cells extend to y=0.47 m. Add the missing tabletop so cubes can rest in
    # the outer target cells; the fitted real table image still masks it.
    extension = world.scene.create_actor_builder()
    extension.add_box_collision(half_size=[0.34, 0.07, 0.018])
    extension.add_box_visual(half_size=[0.34, 0.07, 0.018], material=[0.46, 0.53, 0.58])
    extension.initial_pose = sapien.Pose([0.15, 0.43, -0.018])
    # Keep the same actor name so success checks treat this as table support.
    extension.build_static(name="Table")
    cams = Cameras(world.scene, world.right_wrist)
    params = real_alignment.load()
    real_alignment.align(cams, world.right, params)
    world.left_wrist.set_local_pose(world.right_wrist.get_local_pose())
    maps = {
        LEFT: JointMap(world.left, "left"),
        RIGHT: JointMap(world.right, "right"),
    }
    initial_units = np.load(HERE / "initial_state.npy").astype(np.float32)
    return world, cams, params, maps, initial_units
