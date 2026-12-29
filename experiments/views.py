"""Auxiliary SAPIEN camera for demonstration replays only. Not a policy input."""

import numpy as np
from track1_gym.world import sapien


def camera(world, eye, target, vertical=36, size=(928, 600)):
    x = np.subtract(target, eye)
    x /= np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    y /= np.linalg.norm(y)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, y, np.cross(x, y)])
    m[:3, 3] = eye
    cam = world.scene.add_camera("replay", *size, np.deg2rad(vertical), 0.01, 3.0)
    cam.set_local_pose(sapien.Pose(m))
    return cam


def capture(world, cam):
    world.scene.update_render()
    cam.take_picture()
    return (cam.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)
