"""Free cubes, reset and task evaluation. Ground truth is used only by the simulator."""

import numpy as np
from . import robot as lift
from .robot import sapien
from .world import camera_rgb
from .trial import build_scene, SortACTTrial

KEYS = "RGBYPC"

TOL = 6.0


class Scene:
    def __init__(self):
        self.world, self.cams, self.params, self.maps, self.initial = build_scene()
        # A fixed, oblique RGB camera keeps the lower block visible in a stack.
        self.cam = self.world.scene.add_camera(
            "Demo", 640, 480, np.deg2rad(45), 0.01, 10
        )
        mat = np.eye(4)
        a = np.deg2rad(46)
        mat[:3, :3] = [
            [-np.cos(a), 0, -np.sin(a)],
            [0, -1, 0],
            [-np.sin(a), 0, np.cos(a)],
        ]
        mat[:3, 3] = [0.2 + 0.595 * np.cos(a), 0.15, 0.015 + 0.595 * np.sin(a)]
        self.cam.set_local_pose(sapien.Pose(mat))
        self.robots = [self.world.left, self.world.right]
        self.cubes = [self.world.red, self.world.green]

    def rgb(self):
        self.world.scene.update_render()
        return camera_rgb(self.cam)

    def wrist(self, arm):
        return self.trial.observation()["images"][("left_wrist", "right_wrist")[arm]]

    def reset(self, xy, yaws):
        self.trial = SortACTTrial(
            self.world,
            self.cams,
            self.maps,
            NoPolicy(),
            (*xy, yaws),
            self.initial,
            self.params,
        )
        if self.trial.error:
            raise RuntimeError(self.trial.error)
        self.home = np.array([self.trial.initial_q[a] for a in range(2)])
        self.last = self.home.copy()

    def run(self, arm, rad, record=None):
        # Invert the calibrated static bias only. Delays, drives and contacts
        # remain in the original simulator loop, including the idle arm.
        q = np.tile(self.last.reshape(1, 12), (len(rad), 1))
        q[:, 6 * arm : 6 * arm + 6] = rad
        self.last[arm] = rad[-1]
        actions = []
        bias = np.array(self.params["servo"])[:, 1:]
        for side in range(2):
            m = self.maps[side]
            target = m.state(q[:, 6 * side : 6 * side + 6])
            a = target
            for _ in range(4):
                r = a * m.gain + m.offset
                ang = r[:, 1] + r[:, 2]
                x = np.c_[
                    np.ones(len(r)),
                    np.sin(ang),
                    np.cos(ang) - 1,
                    np.sin(r[:, 1]),
                    np.cos(r[:, 1]) - 1,
                ]
                a = target - np.clip(x @ bias.T, -6, 6)
            actions.append(a)
        self.trial.queue.extend(np.hstack(actions))
        while self.trial.queue:
            if not self.trial.advance():
                raise RuntimeError(self.trial.error)
            if record is not None:
                record(self)


class NoPolicy:
    def reset(self):
        pass

    def get_actions(self, *args):
        raise RuntimeError("No automatic actions")


PAINT = [
    [0.025, 0.105, 0.87],
    [0.96, 0.62, 0.018],
    [0.63, 0.035, 0.67],
    [0.012, 0.63, 0.75],
]


class Table(Scene):
    def __init__(self, count):
        super().__init__()
        self.count = count
        # Park both jaws above the third tier before crossing the work area.
        # The original Sort reset places the right fingertip 15 mm above the table.
        self.initial = np.concatenate(
            [
                self.maps[i].state(np.array([0.0, -1.70, 1.30, 0.31, 0.045, 0.30]))
                for i in (0, 1)
            ]
        )
        self.bodies = list(self.world.bodies)
        for key, paint in zip(KEYS[2:count], PAINT):
            b = self.world.scene.create_actor_builder()
            b.add_box_visual(half_size=[0.015] * 3, material=paint)
            b.add_box_collision(half_size=[0.015] * 3)
            b.initial_pose = sapien.Pose([0.32, 0.02 + 0.055 * len(self.cubes), 0.0151])
            cube = b.build(name="Tower " + key)
            body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            body.solver_position_iterations = 24
            body.solver_velocity_iterations = 6
            for shape in body.collision_shapes:
                shape.physical_material = sapien.physx.PhysxMaterial(0.7, 0.6, 0)
                shape.contact_offset = 0.0005
            self.cubes.append(cube)
            self.bodies.append(body)

    def spawn(self, key, xy, level, yaw):
        k = KEYS.index(key)
        a = np.deg2rad(yaw) * 0.5
        self.cubes[k].pose = sapien.Pose(
            [*xy, 0.01505 + level * 0.03005], [np.cos(a), 0, 0, np.sin(a)]
        )
        self.bodies[k].set_linear_velocity(np.zeros(3))
        self.bodies[k].set_angular_velocity(np.zeros(3))
        self.bodies[k].wake_up()


def home_pause(scene, record=None):
    scene.run(0, np.tile(scene.home[0], (38, 1)), record)


def wrap(x):
    return (x + 45.0) % 90.0 - 45.0


def arrange(t, world, yaw, training=False):
    if not training:
        t.reset(np.array([[0.27, 0.25], [0.27, 0.01]]), [0, 0])
    for c, (x, y, k), angle in zip(KEYS, world, yaw):
        t.spawn(c, np.array([x, y]) / 1000, int(k), float(angle))
    for j, c in enumerate(KEYS[len(world) : t.count]):
        t.spawn(c, [-1.0, -0.8 + j * 0.08], 0, 0)
    if not training:
        for _ in range(120):
            t.world.step()
        home_pause(t)


def yaw_truth(t):
    rot = np.stack([c.pose.to_transformation_matrix() for c in t.cubes])
    return np.rad2deg(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])).astype(float)


def check(t, goal):
    """Only evaluation reads hidden coordinates and contact forces."""
    err = []
    stable = True
    for i, (x, y, k) in enumerate(goal):
        cube = t.cubes[i]
        body = t.bodies[i]
        p = cube.pose.p * 1000
        delta = np.linalg.norm(p[:2] - [x, y])
        err.append(float(delta))
        support = "Table"
        if k:
            j = int(np.argmin(np.linalg.norm(goal - [x, y, k - 1], axis=1)))
            support = t.cubes[j].name
            stable &= np.linalg.norm(p[:2] - 1000 * t.cubes[j].pose.p[:2]) <= 5
        f = lift.forces(t.world.scene, cube)
        stable &= bool(
            delta <= TOL
            and abs(p[2] - 15 - k * 30) < 1.5
            and f.get(support, 0) > 0.04
            and f[lift.FIXED] < 0.0001
            and f[lift.MOVING] < 0.0001
            and cube.pose.to_transformation_matrix()[2, 2] > 0.995
            and np.linalg.norm(body.linear_velocity) < 0.008
            and np.linalg.norm(body.angular_velocity) < 0.25
        )
    return bool(stable), np.round(err, 3).tolist()
