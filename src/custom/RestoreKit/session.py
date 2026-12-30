"""Session files hold the camera photographs, not a scene supplied by a planner."""

import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np
from .photo import decode, overlay, wrap, mark_turn
from .plan import validate


def actor_path():
    return os.environ.get("TRACK1_PPO", "")


def skill_path():
    return os.environ.get("TRACK1_SKILL_Q", "")


def policy_id():
    upper = digest(Path(actor_path())) if actor_path() else "legacy"
    if skill_path():
        if not actor_path():
            raise ValueError("Lower RL requires the direct PPO policy")
        return upper + "+" + digest(Path(skill_path()))
    return upper


def decide(live, goal, record=None):
    if actor_path():
        from .direct import decide as infer

        return infer(live, goal, actor_path(), record)
    from .plan import decide as legacy

    return legacy(live, goal)


def folder():
    if not os.environ.get("RESTORE_SESSION"):
        raise ValueError("Start with restore_console.py and capture the goal first.")
    return Path(os.environ["RESTORE_SESSION"])


def read(path):
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unreadable camera frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save(path, img):
    buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reset_ticket():
    path = folder() / "ready.json"
    if path.exists():
        path.write_text("{}", encoding="utf8")


def capture(front):
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    reset_ticket()
    (d / "visible.json").write_text("{}")
    goal, img = decode(front)
    validate(goal)
    save(d / "goal.png", front)
    save(d / "target_view.png", overlay(goal, img))
    (d / "target_summary.json").write_text(json.dumps(goal, indent=2))
    return goal


def fuse(live, *, update=False, expected=None):
    # Remember the last clear color silhouette, only within this goal session.
    # Never copy a goal angle to the observation.
    d = folder()
    p = d / "visible.json"
    history = json.loads(p.read_text()) if p.exists() else {}
    poses = live["poses"]
    for key, v in poses.items():
        above = [
            c
            for c, w in poses.items()
            if w[2] > v[2] and np.linalg.norm(np.subtract(v[:2], w[:2])) < 12
        ]
        if not above:
            history[key] = list(v)
        elif key in history:
            old = history[key]
            if (
                old[2] == v[2]
                and np.linalg.norm(np.subtract(v[:2], old[:2])) < 5
                and abs(wrap(v[3] - old[3])) < 16
            ):
                v[3] = wrap(old[3] + 0.15 * wrap(v[3] - old[3]))
            else:
                history.pop(key)
    if expected is not None and not matches(live, expected):
        raise ValueError("Scene changed after preview. Check the blocks again.")
    if update:
        p.write_text(json.dumps(history))
    return live


def prepare(front):
    d = folder()
    reset_ticket()
    goal, _ = decode(read(d / "goal.png"))
    live, img = decode(front, goal["poses"])
    fuse(live)
    move = decide(live, goal)
    save(d / "before.png", front)
    save(d / "current_view.png", overlay(live, img))
    doc = dict(
        policy=policy_id(),
        target=digest(d / "goal.png"),
        before=digest(d / "before.png"),
        current=live,
        proposal=move,
    )
    (d / "ready.json").write_text(json.dumps(doc, indent=2))
    return live, move


def matches(a, b):
    if set(a["poses"]) != set(b["poses"]):
        return False
    for c, v in a["poses"].items():
        w = b["poses"][c]
        if (
            v[2] != w[2]
            or np.linalg.norm(np.array(v[:2]) - w[:2]) > 5
            or abs(wrap(v[3] - w[3])) > 9
        ):
            return False
        turn = mark_turn(a, b, c)
        if turn is not None and abs(turn) > 10:
            return False
    return True
