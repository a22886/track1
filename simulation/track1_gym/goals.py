"""Task predicates on measured poses, velocities and PhysX contacts."""

import numpy as np
from .world import HALF, SIDE, FINGERS, RATE, ZONES


def box_extent(matrix):
    """Half extents of a rotated cube along world axes."""
    return HALF * np.abs(matrix[:3, :3]).sum(1)


def inside(matrix, zone):
    x0, x1, y0, y1 = zone
    x, y = matrix[:2, 3]
    dx, dy = box_extent(matrix)[:2]
    return bool(x0 <= x - dx and x + dx <= x1 and y0 <= y - dy and y + dy <= y1)


def stable(body):
    return bool(
        np.linalg.norm(body.linear_velocity) < 0.008
        and np.linalg.norm(body.angular_velocity) < 0.25
    )


class Goal:
    def __init__(self, w):
        self.hands = {
            arm: {link.name: link.entity.per_scene_id for link in robot.links}
            for arm, robot in w.robots.items()
        }
        self.all_links = {i for links in self.hands.values() for i in links.values()}
        self.grasps = {k: set() for k in w.cubes}
        self.streak = 0
        self.table = next(e.per_scene_id for e in w.scene.entities if e.name == "table")

    def measure(self, w):
        touching = {k: set() for k in w.cubes}
        for c in w.scene.get_contacts():
            if not any(pt.separation <= 0.0001 for pt in c.points):
                continue
            a, b = [body.entity for body in c.bodies]
            if a.name in touching:
                touching[a.name].add(b.per_scene_id)
            if b.name in touching:
                touching[b.name].add(a.per_scene_id)
        transforms = {k: c.pose.to_transformation_matrix() for k, c in w.cubes.items()}
        bottoms = {k: float(m[2, 3] - box_extent(m)[2]) for k, m in transforms.items()}
        grip = {
            k: [
                arm
                for arm, links in self.hands.items()
                if all(links[f] in adjacent for f in FINGERS)
            ]
            for k, adjacent in touching.items()
        }
        for k, arms in grip.items():
            if bottoms[k] > 0.001:
                self.grasps[k].update(arms)
        released = not any(self.all_links & others for others in touching.values())
        quiet = all(stable(b) for b in w.bodies.values())
        result = dict(
            bottom_m=bottoms,
            positions_m={k: m[:3, 3].copy() for k, m in transforms.items()},
            grasped_by={k: sorted(arms) for k, arms in self.grasps.items()},
            gripping=grip,
            released=released,
            quiet=quiet,
        )
        if w.task == "lift":
            ok = "right_arm" in grip["red"] and bottoms["red"] >= 0.05
        elif w.task == "stack":
            r, g = transforms["red"], transforms["green"]
            gap = float(np.linalg.norm(r[:2, 3] - g[:2, 3]))
            supported = (
                self.table in touching["green"]
                and w.cubes["green"].per_scene_id in touching["red"]
                and abs(float(r[2, 3] - g[2, 3]) - SIDE) < 0.002
                and abs(bottoms["green"]) < 0.001
            )
            result.update(center_error_m=gap, supported=bool(supported))
            ok = (
                "right_arm" in self.grasps["red"]
                and gap <= 0.005
                and supported
                and released
                and quiet
            )
        else:
            zones = {k: inside(m, ZONES[k]) for k, m in transforms.items()}
            supported = all(
                self.table in touching[k] and abs(bottoms[k]) < 0.001 for k in touching
            )
            both = (
                all(self.grasps.values()) and len(set.union(*self.grasps.values())) == 2
            )
            result.update(inside=zones, supported=bool(supported), both_arms=bool(both))
            ok = both and all(zones.values()) and supported and released and quiet
        self.streak = self.streak + 1 if ok else 0
        result.update(
            stable_frames=self.streak,
            is_success=bool(self.streak >= (1 if w.task == "lift" else RATE)),
        )
        return result
