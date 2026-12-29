"""SAPIEN tabletop, SO-101 actuators, wrist cameras and independently simulated cubes."""

from pathlib import Path
import warnings
import numpy as np

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="pinnochio package is not installed.*")
    import sapien

PX = sapien.physx
HZ = 480
RATE = 30
SIDE = 0.03
HALF = SIDE / 2
# +X away from the operator, +Y to the operator's left. Origin at right base.
SPACING = 0.362
ZONES = {
    "red": (0.118, 0.282, -0.081, 0.085),
    "mixed": (0.118, 0.282, 0.103, 0.259),
    "green": (0.118, 0.282, 0.277, 0.443),
}
FINGERS = ("gripper_link", "moving_jaw_so101_v1_link")
NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_LOW = np.array([-100] * 5 + [0], np.float32)
ARM_HIGH = np.full(6, 100, np.float32)
RANGES = {
    "left_arm": [
        [688, 3261],
        [818, 3200],
        [853, 3055],
        [889, 3269],
        [112, 3979],
        [1613, 3386],
    ],
    "right_arm": [
        [724, 3312],
        [825, 3217],
        [870, 3108],
        [855, 3249],
        [155, 3988],
        [1581, 3410],
    ],
}
HOME = {
    "right_arm": [5.0, -85.0, 84.0, 68.0, 4.0, 23.0],
    "left_arm": [-4.0, -87.0, 84.0, 69.0, -2.0, 20.0],
}


def calibration(arm):
    low, high = np.array(RANGES[arm]).T
    gain = (high - low) * (2 * np.pi / 4096) / (ARM_HIGH - ARM_LOW)
    return (low - 2048) * (2 * np.pi / 4096) - gain * ARM_LOW, gain


def units(arm, q):
    zero, gain = calibration(arm)
    return ((np.asarray(q) - zero) / gain).astype(np.float32)


def to_rad(arm, u):
    zero, gain = calibration(arm)
    return (zero + np.asarray(u) * gain).astype(np.float32)


def sample(rng, task):
    # An inset allows for all four corners, including at 45 degrees.
    x0, x1, y0, y1 = ZONES["mixed" if task == "sort" else "red"]
    colors = ("red",) if task == "lift" else ("red", "green")
    poses = {}
    for color in colors:
        for _ in range(1000):
            xy = rng.uniform([x0 + 0.022, y0 + 0.022], [x1 - 0.022, y1 - 0.022])
            if not poses or np.linalg.norm(xy - poses["red"][:2]) >= 0.060:
                poses[color] = np.r_[xy, rng.uniform(-np.pi / 6, np.pi / 6)]
                break
        else:
            raise RuntimeError("Could not place distinct cubes")
    return poses


def fingers(builder):
    # Compound collision shapes from the original project. A single convex
    # hull would fill the open space between finger, motor and camera mount.
    links = {b.name: b for b in builder.link_builders}
    fixed, moving = [links[k] for k in FINGERS]
    fixed.collision_records[:] = [
        c for c in fixed.collision_records if "Wrist_Cam_Mount" not in c.filename
    ]
    moving.collision_records.clear()
    pad = PX.PhysxMaterial(1.0, 0.85, 0.0)

    def box(link, center, size):
        link.add_box_collision(
            pose=sapien.Pose(np.array(center) * 0.001),
            half_size=np.array(size) * 0.0005,
            material=pad,
        )

    box(fixed, (-2, -45, -30), (57, 49, 7))
    box(fixed, (-25, 0, -23), (19, 39, 38))
    box(fixed, (-21, 0, -53), (15, 17, 25))
    box(fixed, (-17, 0, -75), (10.8, 14, 20))
    box(fixed, (-13.9, 0, -90), (8, 11, 10))
    box(fixed, (-10.9, 0, -99.5), (6, 8, 9))
    box(moving, (0, -4, 18.9), (18, 24, 44))
    box(moving, (0, -29, 18.9), (16, 28, 18))
    box(moving, (-2, -52, 18.9), (12.6, 14, 20))
    box(moving, (-6.3, -66.6, 18.9), (8, 11, 10))
    box(moving, (-9.3, -76.6, 18.9), (6, 8, 10))


def command(robot, q):
    for j, value in zip(robot.active_joints, q):
        j.set_drive_target(float(value))


class World:
    def __init__(self, task, layout, visual):
        self.task = task
        self.visual = visual
        self.scene = scene = (
            sapien.Scene() if visual else sapien.Scene([PX.PhysxCpuSystem()])
        )
        scene.set_timestep(1 / HZ)
        self.robots = {}
        self.cameras = {}
        self.cubes = {}
        self.bodies = {}
        self._table()
        arms = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
        for arm in arms:
            self._arm(arm)
        for name, (x, y, yaw) in layout.items():
            b = scene.create_actor_builder()
            if visual:
                color = [0.85, 0.012, 0.012] if name == "red" else [0.014, 0.59, 0.044]
                b.add_box_visual(half_size=[HALF] * 3, material=color)
            b.add_box_collision(
                half_size=[HALF] * 3, material=PX.PhysxMaterial(0.7, 0.6, 0.0)
            )
            b.initial_pose = sapien.Pose(
                [x, y, HALF + 0.00005], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            )
            actor = b.build(name=name)
            body = actor.find_component_by_type(PX.PhysxRigidDynamicComponent)
            body.solver_position_iterations = 24
            body.solver_velocity_iterations = 6
            for c in body.collision_shapes:
                c.contact_offset = 0.0005
            self.cubes[name] = actor
            self.bodies[name] = body
        if visual:
            self._camera()
        self.advance(HZ // 4)

    def _table(self):
        # Usable 60 cm section plus the adjacent 58.2 cm strip.
        b = self.scene.create_actor_builder()
        pose = sapien.Pose([0.25, -0.110, -0.018])
        b.add_box_collision(pose=pose, half_size=[0.30, 0.591, 0.018])
        if self.visual:
            b.add_box_visual(
                pose=pose, half_size=[0.30, 0.591, 0.018], material=[0.76, 0.74, 0.73]
            )

            def band(x, y, hx, hy):
                b.add_box_visual(
                    pose=sapien.Pose([x, y, 0.0001]),
                    half_size=[hx, hy, 0.00008],
                    material=[0.008, 0.008, 0.012],
                )

            for x in (0.109, 0.291):
                band(x, 0.181, 0.009, 0.280)
            for y in (-0.090, 0.094, 0.268, 0.452):
                band(0.200, y, 0.082, 0.009)
            band(0.25, -0.110, 0.300, 0.009)
            for y in (0.094, 0.268):
                band(0.025, y, 0.075, 0.009)
        b.build_static(name="table")

    def _arm(self, arm):
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        model = "so101.urdf" if self.visual else "physics.urdf"
        builder = loader.load_file_as_articulation_builder(
            str(Path(__file__).parent / "robot" / model)
        )
        fingers(builder)
        robot = builder.build()
        if tuple(j.name for j in robot.active_joints) != NAMES:
            raise RuntimeError("SO-101 joint order changed")
        robot.set_root_pose(
            sapien.Pose([0.0, SPACING if arm == "left_arm" else 0.0, 0.0])
        )
        robot.solver_position_iterations = 24
        robot.solver_velocity_iterations = 6
        for link in robot.links:
            for c in link.collision_shapes:
                c.contact_offset = 0.0005
        for i, j in enumerate(robot.active_joints):
            if i == 5:
                j.set_drive_properties(stiffness=1.6, damping=0.045, force_limit=0.28)
            else:
                j.set_drive_properties(stiffness=42, damping=1.5, force_limit=3.0)
        q = np.clip(to_rad(arm, HOME[arm]), *robot.get_qlimits().T)
        robot.set_qpos(q)
        robot.set_qvel(np.zeros(6, np.float32))
        command(robot, q)
        self.robots[arm] = robot
        if self.visual:
            key = arm.replace("_arm", "_wrist") if self.task == "sort" else "wrist"
            link = next(link for link in robot.links if link.name == "camera_link")
            # Optical frame from the existing simulated wrist calibration.
            optical = np.array(
                [
                    [0.5847848, 0.0333285, 0.8105035, 0.0318089],
                    [0.0790823, -0.9967385, -0.0160718, -0.0055601],
                    [0.8073244, 0.0734951, -0.5855134, -0.0654435],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            self.cameras[key] = self.scene.add_mounted_camera(
                key,
                link.entity,
                sapien.Pose(optical),
                640,
                480,
                np.deg2rad(50),
                0.01,
                3.0,
            )

    def _camera(self):
        s = self.scene
        s.set_ambient_light([0.51, 0.51, 0.52])
        s.add_directional_light(
            [0.5, 0.7, -1],
            [1.65, 1.55, 1.45],
            shadow=True,
            shadow_scale=0.65,
            shadow_map_size=1024,
        )
        s.add_directional_light([-1, -0.5, -0.4], [0.6, 0.7, 0.85])
        camera = s.add_camera("front", 640, 480, np.deg2rad(73.63), 0.01, 3.0)
        # Project the simulated front camera into the task's reference image.
        # Parameters are frozen camera intrinsics, never a live image alignment.
        mat = np.eye(4)
        d = -0.0216294
        mat[:3, :3] = [[0, d, -1], [0, -1, -d], [-1, 0, 0]]
        mat[:3, 1:] /= np.hypot(d, 1)
        mat[:3, 3] = [0.250216, 0.167412, 0.40395]
        camera.set_local_pose(sapien.Pose(mat))
        self.cameras["front"] = camera
        y, x = np.indices((480, 640), dtype=np.float32)
        if self.task == "sort":
            u = 0.0017496474 * x + 0.00003814695 * y - 0.513969
            v = -0.00002153393 * x + 0.00174685226 * y - 0.48326958
        else:
            u = (x - 327.46) / 570.2
            v = (y - 260.84) / 570.2
        f = camera.get_intrinsic_matrix()[0, 0] * (1 + 0.65086254 * (u * u + v * v))
        self.map = (
            np.rint(240 + v * f).astype(int).clip(0, 479),
            np.rint(320 + u * f).astype(int).clip(0, 639),
        )

    def images(self, front_only=False):
        self.scene.update_render()
        cameras = {
            k: v for k, v in self.cameras.items() if k == "front" or not front_only
        }
        for c in cameras.values():
            c.take_picture()
        output = {}
        for key, c in cameras.items():
            rgb = c.get_picture("Color")[..., :3]
            if key == "front":
                rgb = rgb[self.map]
            output[key] = (rgb * 255).clip(0, 255).astype(np.uint8)
        return output

    def state(self):
        return {name: units(name, arm.get_qpos()) for name, arm in self.robots.items()}

    def advance(self, n=HZ // RATE):
        for _ in range(n):
            for r in self.robots.values():
                r.set_qf(
                    r.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
                )
            self.scene.step()

    def apply(self, action):
        clipped = False
        for (name, arm), v in zip(self.robots.items(), action.reshape(-1, 6)):
            q = to_rad(name, v)
            limited = np.clip(q, *arm.get_qlimits().T)
            clipped |= bool(np.any(np.abs(limited - q) > 1e-5))
            command(arm, limited)
        self.advance()
        return clipped

    def close(self):
        self.cameras.clear()
        self.cubes.clear()
        self.robots.clear()
        self.bodies.clear()
        self.scene.clear()
        self.scene = None
