"""Camera, contact and kinematics helpers from the SO-101 training scene."""

from math import sin, cos
import warnings
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from transforms3d.quaternions import mat2quat

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="pinnochio package is not installed.*", category=UserWarning
    )
    import sapien


def look_at(eye, target):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    return sapien.Pose(eye, mat2quat(np.column_stack([forward, left, up])))


def build(urdf, *, prepare_robot=None, cube_xy=(0.232, 0)):
    if not urdf.is_file():
        raise FileNotFoundError(
            f"SO-101 model missing: {urdf}. Check the SO101 model directory."
        )
    scene = sapien.Scene()
    scene.set_timestep(1 / 240)
    scene.set_ambient_light([0.42, 0.45, 0.50])
    scene.add_directional_light(
        [0.5, 0.7, -1],
        [1.65, 1.55, 1.45],
        shadow=True,
        shadow_scale=0.65,
        shadow_map_size=2048,
    )
    scene.add_directional_light([-1, -0.5, -0.4], [0.6, 0.7, 0.85])
    table = scene.create_actor_builder()
    table.add_box_collision(half_size=[0.34, 0.36, 0.018])
    table.add_box_visual(half_size=[0.34, 0.36, 0.018], material=[0.46, 0.53, 0.58])
    table.initial_pose = sapien.Pose([0.15, 0, -0.018])
    table.build_static(name="Table")

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    if prepare_robot is None:
        robot = loader.load(str(urdf))
    else:
        builder = loader.load_file_as_articulation_builder(str(urdf))
        prepare_robot(builder)
        robot = builder.build()
    if robot is None or robot.dof != 6:
        raise RuntimeError("Expected the six driven joints of the course SO-101.")
    target = np.array([0, -0.24, 0.30, 1.38, 0, 0.72], dtype=np.float32)
    robot.set_qpos(target)
    for joint, angle in zip(robot.active_joints, target):
        joint.set_drive_properties(stiffness=12, damping=0.9, force_limit=5)
        joint.set_drive_target(float(angle))

    cube_builder = scene.create_actor_builder()
    cube_builder.add_box_visual(half_size=[0.015] * 3, material=[0.85, 0.01, 0.01])
    cube_builder.add_box_collision(half_size=[0.015] * 3)
    cube_builder.initial_pose = sapien.Pose([*cube_xy, 0.041])
    cube = cube_builder.build(name="Red cube (3 cm)")
    link = next(x for x in robot.links if x.name == "camera_link")
    wrist = scene.add_mounted_camera(
        "Wrist", link.entity, sapien.Pose(), 640, 480, np.deg2rad(50), 0.01, 10
    )
    overview = scene.add_camera("Overview", 960, 640, np.deg2rad(38), 0.01, 10)
    overview.set_local_pose(look_at([0.42, -0.48, 0.35], [0.13, 0, 0.126]))
    return scene, robot, cube, wrist, overview


HZ = 480

FIXED = "gripper_link"

MOVING = "moving_jaw_so101_v1_link"

OPEN = 0.64


def jaw_collisions(builder):
    """Approximate the stepped STL fingers with compound boxes, in millimetres.

    The default single convex hull of the camera mount bridges the open space
    between the fixed fingertip and the motor. Keep the original visual meshes.
    """
    links = {link.name: link for link in builder.link_builders}
    fixed, moving = links[FIXED], links[MOVING]
    pad = sapien.physx.PhysxMaterial(1.0, 0.85, 0.0)

    def box(link, center, size):
        link.add_box_collision(
            pose=sapien.Pose(np.array(center) * 0.001),
            half_size=np.array(size) * 0.0005,
            material=pad,
        )

    (mount,) = [c for c in fixed.collision_records if "Wrist_Cam_Mount" in c.filename]
    fixed.collision_records.remove(mount)
    # Camera support, finger base, shank and the three inner steps.
    box(fixed, (-2, -45, -30), (57, 49, 7))
    box(fixed, (-25, 0, -23), (19, 39, 38))
    box(fixed, (-21, 0, -53), (15, 17, 25))
    box(fixed, (-17, 0, -75), (10.8, 14, 20))
    box(fixed, (-13.9, 0, -90), (8, 11, 10))
    box(fixed, (-10.9, 0, -99.5), (6, 8, 9))
    # Moving jaw coordinates have local -Y along the finger, Z across its width.
    moving.collision_records.clear()
    box(moving, (0, -4, 18.9), (18, 24, 44))
    box(moving, (0, -29, 18.9), (16, 28, 18))
    box(moving, (-2, -52, 18.9), (12.6, 14, 20))
    box(moving, (-6.3, -66.6, 18.9), (8, 11, 10))
    box(moving, (-9.3, -76.6, 18.9), (6, 8, 10))


def command(robot, q):
    for joint, value in zip(robot.active_joints, q):
        joint.set_drive_target(float(value))


def forces(scene, cube):
    result = {FIXED: 0.0, MOVING: 0.0, "Table": 0.0}
    for c in scene.get_contacts():
        a, b = [body.entity for body in c.bodies]
        if a != cube and b != cube:
            continue
        name = (b if a == cube else a).name
        result[name] = result.get(name, 0) + sum(
            abs(float(np.dot(p.impulse, p.normal))) * HZ for p in c.points
        )
    return result


def clearance(cube):
    # Projection of a rotated box onto world Z, including all eight corners.
    pose = cube.pose.to_transformation_matrix()
    return float(pose[2, 3] - 0.015 * np.abs(pose[2, :3]).sum())


class ArmKinematics:
    """Evaluate trial poses without moving any links in the live PhysX scene."""

    def __init__(self, robot):
        self.limits = robot.get_qlimits().astype(float)
        self.joints = []
        self.affects = [np.zeros(robot.dof, dtype=bool)]
        active = {
            joint.child_link.index: i for i, joint in enumerate(robot.active_joints)
        }
        for link in robot.links:
            joint = link.joint
            if joint.parent_link is None:
                continue
            if joint.type != "fixed" and not joint.type.startswith("revolute"):
                raise ValueError(f"Unexpected SO-101 joint type: {joint.type}")
            # A link can only be moved by the joints on its path to the base.
            used = self.affects[joint.parent_link.index].copy()
            if link.index in active:
                used[active[link.index]] = True
            self.affects.append(used)
            self.joints.append(
                (
                    joint.parent_link.index,
                    active.get(link.index),
                    joint.pose_in_parent.to_transformation_matrix().astype(float),
                    joint.pose_in_child.inv().to_transformation_matrix().astype(float),
                )
            )
        self.compute_forward_kinematics(robot.get_qpos())

    def _poses(self, q):
        poses = [np.eye(4)]
        for parent, index, origin, offset in self.joints:
            pose = poses[parent] @ origin
            if index is not None:
                # PhysX represents revolute motion around each joint frame's X axis.
                c, s = cos(q[index]), sin(q[index])
                pose[:, 1:3] = pose[:, 1:3] @ [[c, -s], [s, c]]
            poses.append(pose @ offset)
        return poses

    def compute_forward_kinematics(self, q):
        self.poses = self._poses(q)

    def get_link_pose(self, index):
        return sapien.Pose(self.poses[index].astype(np.float32))

    def compute_inverse_kinematics(
        self, link_index, pose, initial_qpos, active_qmask, max_iterations
    ):
        target = pose.to_transformation_matrix().astype(float)
        q = np.asarray(initial_qpos, dtype=float).copy()
        mask = np.asarray(active_qmask, dtype=bool) & self.affects[link_index]

        def residual(values):
            q[mask] = values
            current = self._poses(q)[link_index]
            delta = target[:3, :3].T @ current[:3, :3]
            return np.r_[
                current[:3, 3] - target[:3, 3], Rotation.from_matrix(delta).as_rotvec()
            ]

        if mask.any():
            lo, hi = self.limits[mask].T
            fit = least_squares(
                residual,
                np.clip(q[mask], lo, hi),
                bounds=(lo, hi),
                max_nfev=max_iterations,
                gtol=1e-10,
            )
            q[mask] = fit.x
        error = np.linalg.norm(residual(q[mask]))
        return q.astype(np.float32), error < 1e-4, error
