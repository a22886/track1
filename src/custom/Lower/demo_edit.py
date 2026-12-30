"""Edit the recorded 6-block rollout. Local only. Use demo_views.py for the camera pass."""

import argparse
import csv
import hashlib
import json
import sys
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo_samples import SAMPLES  # noqa: E402
from film_tools import ARM, FPS, NAME, encode, face, soundtrack, FONT  # noqa: E402

INK = "#101831"
PAPER = "#F5F6F2"
ACC = "#DDF651"
BLUE = "#224CE4"
LIGHT = "#A7BADA"
RULE = "#33425E"
STEEL = "#536078"
WHITE = "#FFFFFF"
SKY = "#83DCFF"
HUE = dict(
    zip("RGBYPC", ("#FF7165", "#59E495", "#77A6FF", "#FFD344", "#D79CFF", "#51DBED"))
)
LETTERS = dict(zip("RGBYPC", "LGQFUR"))
ZH = dict(
    EXTEND="伸出",
    RETRACT="收回",
    FORWARD="移向落点",
    BACK="移回抓取点",
    LOWER="下降",
    LIFT="抬升",
    CLOSE="合拢",
    OPEN="张开",
    HOLD="等待",
    DONE="完成",
)
W, H = 1920, 1080


@lru_cache(None)
def mono(size):
    return ImageFont.truetype(str(FONT / "CascadiaMono.ttf"), size)


def txt(d, x, y, s, size=32, c=INK, b=610, a="lm", m=False):
    f = mono(size) if m else face(size, b)
    d.text((x, y), str(s), fill=c, font=f, anchor=a)


def box(d, x, y, w, h, c, r=0):
    if r:
        d.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=r, fill=c)
    else:
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=c)


def tag(d, x, y, s, fg=INK, bg=ACC, width=155):
    box(d, x, y, width, 49, bg, 8)
    txt(d, x + width / 2, y + 23, s, 25, fg, 790, "mm")


def logo(d, x, y, invert=False):
    a = WHITE if invert else INK
    for j, col in enumerate([a, a, ACC if invert else BLUE]):
        k = x + j * 15
        d.polygon(
            [(k, y + 15), (k + 11, y - 15), (k + 22, y - 15), (k + 11, y + 15)],
            fill=col,
        )
    txt(d, x + 73, y, "SO-101", 34, a, 850)


def canvas(bg):
    im = Image.new("RGB", (W, H), bg)
    return im, ImageDraw.Draw(im)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2 * x)


def still(path):
    return Image.open(path).convert("RGB")


def rgb(path, wh):
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    if bgr is None:
        raise ValueError(path)
    return Image.fromarray(
        cv2.cvtColor(
            cv2.resize(bgr, wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
    )


def crop(p, w, h):
    return still(p).crop((0, 42, 640, 369)).resize((w, h), Image.Resampling.LANCZOS)


def main(root, frames, out, preview):
    cv2.setNumThreads(2)
    archived = root.resolve() == (ROOT / "Lower").resolve()
    data = json.loads(
        (root / ("decisions.json" if archived else "commands.json")).read_text()
    )
    assert data == json.loads((ROOT / "Lower/decisions.json").read_text())
    assert data["policy"] == "+".join(
        hashlib.sha256((ROOT / f"RestoreKit/{k}.npz").read_bytes()).hexdigest()
        for k in ("actor", "skill")
    )
    assert data["success"] and all(data["stable"])
    acts = data["actions"]
    ticks = [[z["tick"] for z in e["motion"]] for e in acts]
    assert len(acts) == 6 and data["stop"][0]["token"] == "STOP"
    table = list(csv.DictReader((ROOT / "Lower/learning.csv").open()))
    tr = json.loads((ROOT / "Lower/train.json").read_text())
    assert all(
        int(np.argmax(t["logits"])) == t["id"]
        for e in acts
        for t in e["move"]["tokens"]
    )
    count = sum(len(e["motion"]) for e in acts)
    for e in acts:
        assert e["motion"][-1]["cmd"] == "DONE"

    def snapshot(name):
        if archived:
            folder = root if name == "finish" else ROOT / "Direct"
        else:
            folder = root / "wide"
        return folder / (name + ".png")

    goal = crop(snapshot("goal"), 462, 236)

    @lru_cache(4)
    def front(which):
        return crop(snapshot(which), 878, 449)

    @lru_cache(2)
    def cover(end):
        im, d = canvas(INK)
        box(d, 0, 0, 642, H, INK)
        logo(d, 52, 77, True)
        txt(d, 52, 178, "双层强化学习    /    SAPIEN 仿真", 30, LIGHT, 600)
        if not end:
            txt(d, 46, 380, "看一张照片", 86, WHITE, 900)
            txt(d, 46, 504, "复原六块积木", 82, ACC, 900)
            txt(d, 52, 677, "两只机械臂，六个带字母的方块。", 31, WHITE, 540)
            txt(d, 52, 738, "连叠放的角度也要还原。", 31, WHITE, 540)
            for j, c in enumerate("RGBYPC"):
                box(d, 54 + j * 75, 936, 60, 60, HUE[c], 9)
                txt(d, 84 + j * 75, 963, LETTERS[c], 38, INK, 820, "mm")
        else:
            txt(d, 48, 336, "复原完成", 87, WHITE, 900)
            tag(d, 52, 441, "STOP", INK, ACC, 124)
            txt(d, 201, 465, "上层主动停止", 34, WHITE, 690)
            for j, (a, b) in enumerate(
                [
                    ("抓放次数", "6 次"),
                    ("上层指令", "19 条"),
                    ("下层决策", f"{count} 次"),
                    ("稳定性检查", "30 / 30 步"),
                ]
            ):
                y = 652 + j * 97
                box(d, 52, y - 46, 515, 2, RULE)
                txt(d, 52, y, a, 29, LIGHT, 550)
                txt(d, 566, y, b, 37, WHITE, 750, "rm")
        return im

    @lru_cache(2)
    def compare(end):
        im, d = canvas(PAPER)
        logo(d, 60, 72)
        txt(
            d,
            1860,
            72,
            "仿真前视相机     /     轻度噪声     /     原画面裁切",
            26,
            STEEL,
            560,
            "rm",
        )
        box(d, 60, 128, 1800, 2, "#CBD1DB")
        txt(
            d,
            58,
            216,
            "对照目标照片，检查位置和朝向" if end else "先拍下目标，再把积木打乱",
            64,
            INK,
            840,
        )
        for k, (key, desc) in enumerate(
            [
                ("goal", "目标照片"),
                ("finish", "复原后") if end else ("shuffled", "打乱后"),
            ]
        ):
            x = 60 + 922 * k
            tag(d, x, 304, desc, WHITE, BLUE if k else INK, 169)
            im.paste(front(key), (x, 381))
        if end:
            for j, (a, b) in enumerate(
                [
                    ("最大位置误差", f"{max(data['mm']):.2f} mm"),
                    (
                        "可见字母最大角度误差",
                        f"{max(data['visible_mark_deg'].values()):.2f}°",
                    ),
                    ("连续稳定检查", "30 / 30"),
                ]
            ):
                x = [65, 640, 1370][j]
                txt(d, x, 910, a, 29, STEEL, 560)
                txt(d, x, 988, b, 53, BLUE, 800)
        else:
            txt(d, 60, 943, "绿块在红块上，黄块在蓝块上。", 38, INK, 660)
            txt(d, 982, 943, "复原时，每次放下积木都要重新拍照。", 36, INK, 660)
        return im

    @lru_cache(1)
    def learning():
        im, d = canvas(INK)
        logo(d, 62, 72, True)
        txt(d, 1856, 71, "训练记录     /     简化抓放环境", 27, LIGHT, 550, "rm")
        box(d, 62, 125, 1796, 2, RULE)
        txt(d, 59, 215, "上层决定搬哪块，下层学习怎么动", 63, WHITE, 840)
        for k, (a, b, s, t) in enumerate(
            [
                (
                    "上层   PPO",
                    "下达指令",
                    "选择手臂、积木和落点。",
                    "每次抓放后，重新观察再决定。",
                ),
                (
                    "下层   Q-learning",
                    "控制短动作",
                    "根据关节和夹爪反馈选择动作。",
                    "控制器负责关节换算、插值与限速。",
                ),
            ]
        ):
            y = 350 + k * 315
            tag(d, 64, y, a, INK, ACC if k == 0 else SKY, 200 if not k else 269)
            txt(d, 65, y + 110, b, 46, WHITE, 780)
            txt(d, 66, y + 182, s, 31, LIGHT, 510)
            txt(d, 66, y + 235, t, 31, LIGHT, 510)
        box(d, 779, 347, 2, 589, RULE)
        txt(d, 855, 380, "下层从零训练", 38, WHITE, 730)
        txt(d, 1856, 380, f"{tr['steps']:,} 轮", 36, ACC, 760, "rm")
        txt(d, 855, 468, "前 250 轮的平均累计奖励", 27, LIGHT, 570)
        txt(d, 1856, 468, "每 50 轮测试 256 局", 24, LIGHT, 510, "rm")
        for j in [-4, 0, 4, 8]:
            y = 798 - j * 21
            box(d, 926, y, 895, 2, RULE)
            txt(d, 902, y, str(j), 23, LIGHT, 500, "rm", True)
        for j in range(6):
            txt(d, 949 + 166 * j, 927, str(j * 50), 24, LIGHT, 500, "mm", True)
        txt(d, 854, 1000, "共 984.2 万次单步交互，无示范动作。", 30, SKY, 660)
        return im

    def curve(k):
        im = learning().copy()
        d = ImageDraw.Draw(im)
        pts = [
            (949 + j * 166, 798 - float(row["reward"]) * 21)
            for j, row in enumerate(table[:6])
        ]
        f = 5 * smooth((k - 6) / 99)
        for j, (x, y) in enumerate(pts):
            if j > f:
                break
            if j < 5:
                u = min(f - j, 1)
                x1, y1 = pts[j + 1]
                d.line((x, y, x + u * (x1 - x), y + u * (y1 - y)), fill=ACC, width=6)
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=ACC)
            txt(
                d,
                x,
                y - 37,
                f"{float(table[j]['reward']):.2f}",
                25,
                WHITE,
                620,
                "mm",
                True,
            )
        return im

    @lru_cache(8)
    def track(j, upper):
        e = acts[j]
        m = e["move"]
        c = m["color"]
        im, d = canvas(INK)
        # The raw actions always stay visible next to the simulation.
        x = 1409
        txt(d, x, 65, "上层指令", 30, LIGHT, 620)
        txt(d, 1873, 65, "PPO", 30, ACC, 700, "rm", True)
        box(d, x, 113, 462, 2, RULE)
        box(d, x, 158, 70, 70, HUE[c], 12)
        txt(d, x + 35, 190, LETTERS[c], 44, INK, 870, "mm")
        txt(d, x + 93, 189, ARM[m["arm"]] + "抓" + NAME[c] + "块", 46, WHITE, 790)
        target = "叠到" + NAME[m["on"]] + "块上" if m["on"] else "放回目标位置"
        txt(d, x, 279, target, 41, HUE[c], 750)
        txt(d, x, 330, f"颜色代码 {c}    /    顶面字母 {LETTERS[c]}", 23, LIGHT, 540)
        for r, (token, meaning) in enumerate(
            zip(m["tokens"], ["抓起", "叠放" if m["on"] else "落位", "松开"])
        ):
            y = 394 + r * 87
            now = upper == r
            if now:
                box(d, x - 8, y - 34, 476, 70, ACC, 9)
            s = INK if now else LIGHT
            txt(d, x + 10, y, token["token"], 30, s, 700, "lm", True)
            txt(d, x + 443, y, meaning, 27, s, 700, "rm")
        box(d, x, 649, 462, 2, RULE)
        txt(d, x, 708, "目标照片", 27, WHITE, 700)
        txt(d, 1872, 708, "前视相机", 24, LIGHT, 540, "rm")
        im.paste(goal, (x, 763))
        for k, t in enumerate(acts):
            b = t["move"]["color"]
            box(d, x + 79 * k, 1028, 65, 8, HUE[b] if k <= j else RULE, 3)
        box(d, 0, 912, 1368, 168, PAPER)
        tag(d, 38, 940, "下层 Q", WHITE, BLUE, 127)
        txt(d, 192, 962, "最近运动", 26, STEEL, 590)
        txt(d, 781, 964, "决策", 26, STEEL, 540)
        txt(d, 1075, 964, "累计等待", 26, STEEL, 540)
        box(d, 38, 1017, 1285, 12, "#DAE0EA", 3)
        return im

    @lru_cache(28)
    def panel(j, k, speed):
        e = acts[j]
        logs = e["motion"]
        t = logs[k]
        part = logs[: k + 1]
        moving = next((s["cmd"] for s in reversed(part) if s["cmd"] != "HOLD"), "HOLD")
        upper = (
            2
            if any(s["cmd"] == "OPEN" for s in part)
            else 1
            if any(s["cmd"] == "FORWARD" for s in part)
            else 0
        )
        if moving in ("RETRACT", "DONE"):
            upper = 3
        im = track(j, upper).copy()
        d = ImageDraw.Draw(im)
        txt(d, 332, 958, ZH[moving], 38, INK, 810)
        txt(d, 531, 961, moving, 29, BLUE, 680, "lm", True)
        txt(d, 868, 963, f"{k + 1:02} / {len(logs):02}", 31, INK, 700, "lm", True)
        txt(d, 1225, 963, f"{sum(r['cmd'] == 'HOLD' for r in part)} 次", 29, INK, 710)
        L = 1285 / len(logs)
        for i, row in enumerate(part):
            box(
                d,
                int(38 + i * L),
                1017,
                int(L - 2),
                12,
                BLUE if row["cmd"] != "HOLD" else "#8795AD",
                2,
            )
        txt(d, 38, 1053, "蓝色表示运动或完成，灰色表示等待。", 20, STEEL, 520)
        if t["state"][4] == 1:
            txt(d, 1325, 1052, "腕部与夹爪已确认夹持", 21, BLUE, 680, "rm")
        elif t["state"][4] == 2:
            txt(d, 1325, 1052, "夹爪已松开", 21, STEEL, 590, "rm")
        else:
            txt(d, 1325, 1052, "等待确认夹持", 21, STEEL, 590, "rm")
        return im

    def action(j, tick, note=None):
        e = acts[j]
        index = bisect_right(ticks[j], tick) - 1
        im = panel(j, index, 1 if j == 5 else 2).copy()
        im.paste(rgb(frames / f"{j}-{tick:03}.jpg", (1368, 912)), (0, 0))
        d = ImageDraw.Draw(im)
        box(d, 32, 32, 370, 60, INK, 10)
        txt(d, 53, 60, f"0{j + 1} / 06", 27, ACC, 770, "lm", True)
        txt(d, 202, 60, f"第 {e['launch']} 轮控制", 25, WHITE, 620)
        speed = "定格" if note is not None else "原速" if j == 5 else "2×"
        box(d, 1035, 32, 301, 60, INK, 10)
        txt(d, 1185, 60, "SAPIEN 仿真    /    " + speed, 25, WHITE, 590, "mm")
        if j == 5 and tick in range(189, 291) and note is None:
            box(d, 35, 765, 526, 101, INK, 12)
            txt(d, 63, 814, "视觉估计转角", 29, WHITE, 630)
            txt(d, 526, 812, f"{e['move']['mark_turn']:+.1f}°", 42, ACC, 790, "rm")
        if note is not None:
            rr = e["motion"][index]
            msg = {
                "HOLD": "关节还没到位，下层选择等待。",
                "CLOSE": "4 个控制帧后，夹爪开始合拢。",
                "LIFT": "腕部相机和夹爪确认握稳，开始抬升。",
            }
            assert rr["cmd"] == note
            box(d, 34, 122, 1300, 197, INK, 16)
            box(d, 175, 932, 576, 62, PAPER)
            txt(d, 192, 962, "本次决策", 26, STEEL, 590)
            txt(d, 332, 958, ZH[note], 38, INK, 810)
            txt(d, 531, 961, note, 29, BLUE, 680, "lm", True)
            tag(d, 62, 146, note, INK, ACC, 160)
            txt(d, 253, 168, msg[note], 37, WHITE, 710)
            if note == "LIFT":
                sub = (
                    f"夹爪开度   {rr['jaw']:.3f} rad       /       腕部画面已识别到绿色"
                )
            else:
                sub = f"最大关节跟踪误差    {rr['error']:.2f}  （归一化单位）"
            txt(d, 63, 255, sub, 29, LIGHT, 520)
        return im

    spans = []

    def append(kind, rows):
        spans.extend((kind, *r) for r in rows)

    append("title", [(i, False) for i in range(108)])
    append("photo", [(False,)] * 125)
    append("learn", [(i,) for i in range(168)])
    fx = []
    for j, e in enumerate(acts):
        tstart = len(spans)
        step = 1 if j == 5 else 2
        for k in range(0, e["steps"] + 1, step):
            spans.append(("move", j, k, None))
            if j == 5 and k in (114, 118, 140):
                extra, cmd = {114: (65, "HOLD"), 118: (56, "CLOSE"), 140: (60, "LIFT")}[
                    k
                ]
                spans.extend([("move", j, k, cmd)] * extra)
                fx.append((len(spans) - extra) / FPS)
            if any(
                v["tick"] in range(k, k + step) and v["cmd"] == "OPEN"
                for v in e["motion"]
            ):
                fx.append(len(spans) / FPS)
        spans.extend([("move", j, e["steps"], None)] * 8)
        print(j, tstart, len(spans), flush=True)
    append("title", [(i, True) for i in range(108)])
    append("photo", [(True,)] * 151)

    def frame(entry):
        tagname, *args = entry
        if tagname == "title":
            k, end = args
            im = cover(end).copy()
            shot = "result" if end else "goal"
            image = rgb(frames / f"{shot}{k:03}.jpg", (1278, 852))
            im.paste(image, (642, 116))
            d = ImageDraw.Draw(im)
            txt(d, 682, 58, "复原结果" if end else "目标摆法", 25, LIGHT, 570)
            txt(
                d,
                1863,
                58,
                "06   /   06" if end else "目标照片复原",
                23,
                WHITE,
                520,
                "rm",
            )
            txt(d, 1864, 1021, "桌面场景    /    仿真回放", 25, LIGHT, 550, "rm")
            return im
        if tagname == "photo":
            return compare(args[0])
        if tagname == "learn":
            return curve(args[0])
        return action(*args)

    def all_frames():
        last = None
        prev = None
        for k, r in enumerate(spans):
            if r == prev:
                im = last
            else:
                im = frame(r)
            # Short dissolves only between chapters. Never interpolate robot poses.
            if prev and prev[0] != r[0]:
                start = k
                freeze = last
            if k == 0:
                start = -100
            if k - start < 9:
                yield Image.blend(freeze, im, float(smooth((k - start + 1) / 9)))
            elif k >= len(spans) - 15:
                yield Image.blend(
                    im,
                    Image.new("RGB", (W, H), INK),
                    float(smooth((k - len(spans) + 16) / 15)),
                )
            else:
                yield im
            last = im
            prev = r

    print("frames", len(spans), "duration", len(spans) / FPS, flush=True)
    if preview:
        for i, item in enumerate(SAMPLES):
            frame(item).save(frames / f"check{i}.jpg", quality=96)
        return
    for r in spans:
        if r[0] == "move":
            assert (frames / f"{r[1]}-{r[2]:03}.jpg").exists(), r
    encode(out, len(spans), soundtrack(len(spans) / FPS, fx), all_frames())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("renders", type=Path)
    p.add_argument(
        "--output", type=Path, default=ROOT / "Lower" / "SO101-Photo-Restoration-v2.mp4"
    )
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    main(a.root, a.renders, a.output, a.preview)
