"""Render the three seed-7000 Gym trajectories, with a separate presentation camera."""

import argparse
import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import gymnasium as gym
from PIL import Image, ImageFont, ImageDraw
from physics_eval import ROOT, track1_gym
from views import camera, capture

BASE = ROOT / "results" / "policy"
PAPER = "#F2F4EE"
INK = "#102941"
ACC = "#007462"
MUTED = "#506476"
ORANGE = "#AE442C"
PAD = "#D3DFDB"
NAMES = {"lift": "抬起红块", "stack": "红块叠到绿块上", "sort": "双臂按颜色分拣"}
CAP = {
    "lift": "红块底面离桌至少 50 mm",
    "stack": "居中叠放，松爪后稳定 30 帧",
    "sort": "两块完全入格，松爪后稳定 30 帧",
}


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        os.environ.get(
            "BASIC_FONT_BOLD" if bold else "BASIC_FONT",
            "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        ),
        size,
    )


def label(d, x, y, text, size, color=INK, bold=False, align="lm"):
    f = font(size, bold)
    d.text((x, y), text, font=f, fill=color, anchor=align)


def heading(d, i, t):
    label(d, 32, 30, "SO-101     /     TRACK 1      +      SAPIEN  3", 17, ACC, True)
    label(
        d, 1246, 30, "物理仿真     /     1×     /     种子 7000", 17, MUTED, False, "rm"
    )
    label(d, 30, 76, f"{i:02d}    {t.title()}    {NAMES[t]}", 36, INK, True)
    label(d, 1246, 79, CAP[t], 23, INK, True, "rm")


def preview(frame, front, t, i, n, q, info, final):
    canvas = Image.new("RGB", (1280, 720), PAPER)
    d = ImageDraw.Draw(canvas)
    heading(d, list(NAMES).index(t) + 1, t)
    canvas.paste(Image.fromarray(frame), (32, 119))
    canvas.paste(
        Image.fromarray(front).resize((320, 240), Image.Resampling.LANCZOS), (928, 119)
    )
    d.rectangle((928, 359, 1247, 406), fill=INK)
    label(d, 944, 382, "策略前视图", 19, "white", True)
    label(d, 1231, 382, "第 " + str(q) + " 次观测", 18, "#99E3C7", False, "rm")
    if t == "lift":
        lines = [
            ("当前离桌高度", f"{max(0, 1000 * info['bottom_m']['red']):.1f} mm"),
            ("右夹爪双指接触", "是" if info["gripping"]["red"] else "否"),
        ]
    elif t == "stack":
        lines = [
            ("水平中心偏差", f"{1000 * info['center_error_m']:.1f} mm"),
            ("连续稳定帧数", f"{info['stable_frames']} / 30"),
        ]
    else:
        lines = [
            ("完全进入目标区", str(sum(info["inside"].values())) + " / 2"),
            ("连续稳定帧数", f"{info['stable_frames']} / 30"),
        ]
    for j, (k, v) in enumerate(lines):
        y = 444 + j * 68
        label(d, 928, y, k, 19, MUTED)
        label(d, 1246, y, v, 23, INK, True, "rm")
        d.line((928, y + 34, 1247, y + 34), fill="#B9CAC9", width=1)
    label(
        d, 928, 596, "任务完成" if final else "执行中", 29, ACC if final else INK, True
    )
    label(d, 1246, 596, f"{i / 30:05.2f} s", 25, ACC if final else INK, True, "rm")
    label(d, 928, 648, "控制步数", 18, MUTED)
    label(d, 1246, 648, f"{i:04d}  /  1350", 18, MUTED, True, "rm")
    d.rectangle((32, 686, 1247, 692), fill=PAD)
    d.rectangle(
        (32, 686, 32 + round((list(NAMES).index(t) + i / n) * 1215 / 3), 692), fill=ACC
    )
    return canvas


def results():
    card = Image.new("RGB", (1280, 720), PAPER)
    d = ImageDraw.Draw(card)
    label(d, 58, 61, "TRACK 1     /     SO-101      +      SAPIEN  3", 18, ACC, True)
    label(d, 56, 142, "三项基础任务的仿真成功率", 47, INK, True)
    label(
        d,
        58,
        209,
        "每项 50 局，使用相同的 7000–7049 号种子。每局限时 45 秒。",
        25,
        MUTED,
    )
    for i, t in enumerate(NAMES):
        rows = [
            json.loads((BASE / (t + "-" + str(s) + ".json")).read_text())
            for s in range(7000, 7050)
        ]
        wins = sum(int(a["success"]) for a in rows)
        y = 312 + i * 98
        label(d, 58, y, t.title(), 32, INK, True)
        label(d, 253, y, f"{wins} / 50", 24, MUTED)
        for j, row in enumerate(rows):
            x = 405 + 14 * j
            d.rectangle(
                (x, y - 19, x + 10, y + 19), fill=ACC if row["success"] else ORANGE
            )
        label(d, 1220, y, f"{wins * 2}%", 35, INK, True, "rm")
    d.rectangle((58, 596, 76, 614), fill=ACC)
    label(d, 92, 604, "成功", 20)
    d.rectangle((182, 596, 200, 614), fill=ORANGE)
    label(d, 216, 604, "超时", 20)
    label(
        d,
        58,
        657,
        "策略输入为前视 RGB、任务指令和初始关节读数。以上数据仅来自仿真。",
        21,
        MUTED,
    )
    return card


def episode(task, out, frame):
    prefix = task + "-7000"
    rec = json.loads((BASE / (prefix + ".json")).read_text())
    assert rec["success"]
    with np.load(BASE / (prefix + ".npz")) as fs:
        acts = fs["actions"]
        pts = fs["observation_steps"]
        hashes = fs["frame_hash"]
        positions = fs["positions_m"]
    with gym.make(
        track1_gym.IDS[task], obs_mode="proprio", render_mode="rgb_array"
    ) as env:
        obs, info = env.reset(seed=7000)
        world = env.unwrapped.world
        dual = task == "sort"
        cam = camera(
            world,
            [0.68, -0.12, 0.29] if dual else [0.56, -0.30, 0.23],
            [0.16, 0.178, 0.059] if dual else [0.16, 0.01, 0.06],
            35 if dual else 33,
            (864, 552),
        )
        q = 0
        for i in range(len(acts) + 1):
            if i > 0:
                obs, rew, term, trunc, info = env.step(acts[i - 1])
                assert term == (i == len(acts)) and not trunc
                np.testing.assert_allclose(
                    np.stack(list(info["positions_m"].values())),
                    positions[i - 1],
                    atol=1e-5,
                    rtol=0,
                )
            if q < len(pts) and i == pts[q]:
                front = env.render()
                assert (
                    hashlib.blake2s(front.data, digest_size=8).hexdigest() == hashes[q]
                ), (task, i)
                q += 1
            pic = capture(world, cam)
            final = i == len(acts)
            board = preview(pic, front, task, i, len(acts), q, info, final)
            if i in [0, min(116, len(acts)), len(acts)]:
                board.save(out / (task + "-" + str(i) + ".png"))
            frame(board, 28 if final else 1)
        assert q == len(pts)
        del cam
        print(task, len(acts), q, "frames matched", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--out", type=Path, default=ROOT / "demo")
    p.add_argument("--tasks", nargs="+", default=list(NAMES))
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    path = a.out / "SO101-Basics.mp4"
    proc = subprocess.Popen(
        [
            a.ffmpeg,
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-framerate",
            "30",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )

    def frame(im, num):
        proc.stdin.write(im.tobytes() * num)

    try:
        for t in a.tasks:
            episode(t, a.out, frame)
        if not a.preview:
            card = results()
            card.save(a.out / "scores.png")
            for _ in range(120):
                frame(card, 1)
    finally:
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == "__main__":
    main()
