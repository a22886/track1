"""Run the real v2 file adapter on a course-aligned SAPIEN table. No devices."""

import argparse
import sys
import json
import os
import time
from pathlib import Path
import numpy as np
import cv2
from RestoreKit import session, photo
from physics.table import Table, arrange, check, wrap, yaw_truth
from physics.noise import Sensors

ROOT = Path(__file__).resolve().parent
KEYS = "RGBYPC"
HOME = np.array(
    [-4.34, -93.55, 91.68, 70.69, -2.18, 14.37, 8.83, -87.42, 89.96, 70.31, 3.6, 22.48]
)
CASES = {
    "wide": (
        [
            [200, -36, 0],
            [185, 107, 0],
            [205, 338, 0],
            [181, 198, 0],
            [245, 52, 0],
            [246, 257, 0],
        ],
        [
            [166, 22, 0],
            [166, 22, 1],
            [166, 286, 0],
            [166, 286, 1],
            [247, -33, 0],
            [245, 338, 0],
        ],
    ),
    "mark": (
        [[201, 30, 0], [201, 30, 1], [205, 300, 0]],
        [[201, 30, 0], [201, 30, 1], [205, 300, 0]],
    ),
    "trio": (
        [[191, -42, 0], [205, 105, 0], [211, 226, 0]],
        [[201, 30, 0], [201, 30, 1], [205, 300, 0]],
    ),
    "four": (
        [[191, -42, 0], [205, 105, 0], [210, 204, 0], [201, 345, 0]],
        [[201, 30, 0], [201, 30, 1], [202, 275, 0], [202, 275, 1]],
    ),
    "five": (
        [[191, -42, 0], [205, 105, 0], [210, 204, 0], [201, 345, 0], [139, 156, 0]],
        [[201, 30, 0], [201, 30, 1], [202, 275, 0], [202, 275, 1], [139, 156, 0]],
    ),
    "six": (
        [
            [191, -42, 0],
            [205, 105, 0],
            [210, 204, 0],
            [201, 345, 0],
            [139, 156, 0],
            [151, 235, 0],
        ],
        [
            [201, 30, 0],
            [201, 30, 1],
            [202, 275, 0],
            [202, 275, 1],
            [149, 132, 0],
            [147, 212, 0],
        ],
    ),
    "swap": (
        [[201, 30, 0], [201, 30, 1], [205, 300, 0]],
        [[201, 30, 1], [201, 30, 0], [205, 300, 0]],
    ),
}


def print_faces(rgb, t, artwork=None):
    out = rgb.copy()
    # Render a synthetic glyph onto each physical top face using its 3D
    # corners, before inference. No detector output or canonical angle is used.
    masks = photo.parts(rgb)
    for key, cube in zip(KEYS, t.cubes):
        if key not in masks:
            continue
        mask = masks[key][0]
        ink = np.zeros((96, 96), np.uint8)
        label = "AB7K9N"[KEYS.index(key)]
        if artwork is None:
            cv2.putText(
                ink, label, (19, 77), cv2.FONT_HERSHEY_DUPLEX, 2.5, 255, 7, cv2.LINE_AA
            )
        else:
            ink = cv2.resize(artwork[key], (96, 96))
        transform = cube.pose.to_transformation_matrix()
        local = np.array([[-15, -15, 15], [-15, 15, 15], [15, 15, 15], [15, -15, 15]])
        xyz = local @ transform[:3, :3].T + transform[:3, 3] * 1000
        corners = photo.project(xyz[:, :2], xyz[:, 2]).astype("float32")
        h = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [95, 0], [95, 95], [0, 95]]), corners
        )
        ink = cv2.warpPerspective(ink, h, (640, 480))
        alpha = (ink * mask).astype(float)[:, :, None] / 255
        out = (out * (1 - alpha) + alpha * (241 if key not in "YC" else 22)).astype(
            np.uint8
        )
    return out


def main(a, observer=None):
    if getattr(a, "lower_rl", None):
        if not getattr(a, "ppo", None):
            raise ValueError("--lower-rl requires --ppo")
        os.environ["TRACK1_SKILL_Q"] = str(a.lower_rl.resolve())
    else:
        os.environ.pop("TRACK1_SKILL_Q", None)
    if getattr(a, "ppo", None):
        os.environ["TRACK1_PPO"] = str(a.ppo.resolve())
    else:
        os.environ.pop("TRACK1_PPO", None)
    sys.path.insert(0, str(a.scripts.resolve()))
    from policy_adapter import PolicyFileAdapter
    import ast

    tree = ast.parse((a.scripts / "console_simulation.py").read_text(encoding="utf8"))
    SIMULATED_SPANS = next(
        ast.literal_eval(z.value)
        for z in tree.body
        if isinstance(z, ast.Assign) and z.targets[0].id == "SIMULATED_SPANS"
    )
    from robot_console import normalized_scale, TASKS

    out = a.out / a.case
    out.mkdir(exist_ok=True, parents=True)
    os.environ["RESTORE_SESSION"] = str(out.resolve())
    cv2.setNumThreads(2)
    t0 = time.time()
    src, tgt = map(lambda x: np.array(x, float), CASES[a.case])
    n = len(src)
    t = Table(n)
    t.initial = (
        HOME.copy()
        if not a.console_home
        else np.concatenate(
            [
                np.asarray(v) / normalized_scale(SIMULATED_SPANS[k])
                for k, v in TASKS["sort"].homes.items()
            ]
        )
    )
    sy = np.array([-26, 12, 37, -15, -3, 16][:n], float)
    gy = np.array([0, 45, -14, 31, -3, 16][:n], float)
    if a.case == "swap":
        sy = np.array([0, 45, -14.0])
    if a.case == "mark":
        sy = np.array([0, -45, -14.0])
    sensors = Sensors(a.noise, a.seed)
    artwork = None
    if a.novel:
        from vision_data import symbol, FONTS

        r = np.random.default_rng(a.seed)
        artwork = {
            c: symbol(r, FONTS[2][i % 3], label)
            for i, (c, label) in enumerate(zip(KEYS, "LGQFUR"))
        }
        # New continuous coordinates and asymmetric letters. Keep support centers aligned.
        for layout in [src, tgt]:
            for xy in np.unique(layout[:, :2], axis=0):
                layout[np.all(layout[:, :2] == xy, axis=1), :2] += r.uniform(-3, 3, 2)
        if a.case == "mark":
            src = tgt.copy()
        else:
            sy += r.uniform(-7, 7, n)
            gy += r.uniform(-6, 6, n)
            gy[1] += 90

    def front(stream="overview"):
        im = t.trial.observation()["images"]["front"]
        if a.letters:
            im = print_faces(im, t, artwork)
        return sensors.snap(im, stream)

    arrange(t, tgt, gy)
    try:
        goal = session.capture(front("goal"))
    except ValueError as exc:
        # Count rejected target observations in the test denominator.
        refusal = dict(
            case=a.case,
            success=False,
            stage="capture",
            error=str(exc),
            seed=a.seed,
            noise=a.noise,
            commands=0,
            policy=session.policy_id(),
            launches=[],
            letters=a.letters,
            novel=a.novel,
            console_home=a.console_home,
        )
        (out / "report.json").write_text(json.dumps(refusal, indent=2))
        print("RESULT", a.case, False, "capture", str(exc))
        raise SystemExit(1) from exc
    if observer:
        observer(t, "goal", artwork)
    session.save(out / "demonstration.png", session.read(out / "goal.png"))
    print("goal", goal["poses"])
    arrange(t, src, sy)
    if observer:
        observer(t, "start", None)
    adapter = PolicyFileAdapter(ROOT / "RestoreKit" / "dummy_eval.py")
    launches = []
    totals = 0

    def actuate(y):
        t.trial.queue.append(y)
        if not t.trial.advance():
            raise RuntimeError(t.trial.error)

    def state():
        return {
            k: t.maps[i].state(t.robots[i].get_qpos())
            for i, k in enumerate(["left_arm", "right_arm"])
        }

    stopped = False
    y = t.initial.copy()
    for j in range(a.runs):
        last = front()
        session.save(out / f"preview{j:02}.png", last)
        scene, move = session.prepare(last)
        if j == 0:
            session.save(out / "shuffled.png", last)
        print("preview", j, move and {k: v for k, v in move.items() if k != "tokens"})
        adapter.reset("sort", normalized=True)
        adapter.set_normalized_scales(
            {k: normalized_scale(v) for k, v in SIMULATED_SPANS.items()}
        )
        p = adapter.policy
        launches.append(p.history)
        images = t.trial.observation()["images"]
        if a.trace:
            frames = {}
            previous = {}
            readings = []
            targets = []
        for tick in range(980):
            if not p.move or (not p.skill_path and p.stage == len(p.commands)):
                images["front"] = front()
            if p.move and (
                p.lower.wrist_required() if p.skill_path else p.stage in p.marks
            ):
                key = ["left_wrist", "right_wrist"][p.move["arm"]]
                images[key] = sensors.snap(t.wrist(p.move["arm"]), key)
            obs = dict(
                images=images, state=state(), task=dict(prompt=TASKS["sort"].prompt)
            )
            try:
                y = adapter.get_action(obs)
            except Exception as exc:
                print("halted", str(exc))
                break
            if p.ended:
                if a.trace:
                    frames["front_" + str(tick)] = images["front"]
                    readings.append(np.concatenate(list(obs["state"].values())))
                    targets.append(y)
                break
            if a.trace:
                for role, frame in images.items():
                    if previous.get(role) is not frame:
                        frames[role + "_" + str(tick)] = frame.copy()
                        previous[role] = frame
                readings.append(np.concatenate(list(obs["state"].values())))
                targets.append(y)
            if p.stage == 1:
                print(
                    "start",
                    p.move["color"],
                    p.move["arm"],
                    p.move["src"],
                    p.move["dst"],
                )
            actuate(y)
            if observer:
                observer(t, "tick", (p, j, y))
            totals += 1
            if p.move is None if p.skill_path else p.stage == len(p.commands):
                print(
                    "released",
                    np.round([b.pose.p * 1000 for b in t.cubes], 1).tolist(),
                    yaw_truth(t).round(1),
                )
        if p.fault:
            break
        if a.trace:
            np.savez_compressed(
                out / f"trace{j}.npz", readings=readings, targets=targets, **frames
            )
        if p.history[-1]["event"] == "RESTORED":
            stopped = True
            break
        if not p.ended:
            raise ValueError("Run did not end")
    checks = []
    for _ in range(30):
        actuate(y)
        valid, mm = check(t, tgt)
        degrees = abs(wrap(yaw_truth(t) - gy))
        checks.append(bool(valid and degrees.max() <= 8))
    session.save(out / "finish.png", front())
    if observer:
        observer(t, "finish", None)
    top = [
        i
        for i, z in enumerate(tgt)
        if not any(v[2] > z[2] and np.linalg.norm(v[:2] - z[:2]) < 12 for v in tgt)
    ]
    err = abs((yaw_truth(t) - gy + 180) % 360 - 180)
    glyphs = {KEYS[i]: round(float(err[i]), 3) for i in top} if a.letters else {}
    report = dict(
        case=a.case,
        policy=session.policy_id(),
        success=stopped and all(checks) and max(glyphs.values(), default=0) <= 8,
        visible_mark_deg=glyphs,
        commands=totals,
        seconds=time.time() - t0,
        mm=mm,
        degrees=degrees.round(3).tolist(),
        letters=a.letters,
        noise=a.noise,
        seed=a.seed,
        stable=checks,
        launches=launches,
        console_home=a.console_home,
        novel=a.novel,
        source=src.tolist(),
        target=tgt.tolist(),
        source_yaw=sy.tolist(),
        target_yaw=gy.tolist(),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("RESULT", a.case, report["success"], mm, glyphs, round(time.time() - t0, 1))
    if not report["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scripts", type=Path)
    p.add_argument(
        "--lower-rl", type=Path, help="Enable online Q control with this weight file"
    )
    p.add_argument(
        "--ppo",
        type=Path,
        help="Select a PPO checkpoint instead of the original planner",
    )
    p.add_argument("--case", choices=list(CASES), default="trio")
    p.add_argument("--letters", action="store_true")
    p.add_argument(
        "--trace",
        action="store_true",
        help="Save the RGB, measured joints and targets for offline v2 replay.",
    )
    p.add_argument(
        "--novel",
        action="store_true",
        help="Held-out fonts, jittered layout and angles",
    )
    p.add_argument("--console-home", action="store_true")
    p.add_argument("--noise", default="clean")
    p.add_argument("--seed", type=int, default=9157)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "RestoreTests")
    args = p.parse_args()
    if args.novel:
        args.letters = True
    main(args)
