"""Add goal capture and preview to v2. Uses only the console's existing camera feed."""

import argparse
import inspect
import sys
import os
from pathlib import Path
import time
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from RestoreKit import session  # noqa: E402
from RestoreKit.photo import mark_turn  # noqa: E402


def load_v2(console):
    scripts = console.resolve() / "scripts"
    if not (scripts / "robot_console.py").is_file():
        raise ValueError(
            "Pass the robot_console directory containing scripts/robot_console.py."
        )
    if not (scripts / "joint_units.py").is_file():
        raise ValueError(
            "This console lacks v2 joint units. Use track1_robot_console_v2.zip with Normalized enabled. The older degree-only console is incompatible."
        )
    sys.path.insert(0, str(scripts))
    import robot_console as rc
    import policy_adapter as pa
    from joint_units import SINGLE_LIMITS_DEG

    expected = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
    task = rc.TASKS.get("sort")
    if (
        any(Path(m.__file__).resolve().parent != scripts for m in (rc, pa))
        or not hasattr(rc, "normalized_scale")
        or not hasattr(pa.PolicyFileAdapter, "set_normalized_scales")
        or "normalized" not in inspect.signature(pa.PolicyFileAdapter.reset).parameters
        or task is None
        or list(task.homes) != ["left_arm", "right_arm"]
        or task.prompt != "sort the cubes by color"
        or task.camera_roles != {k: k for k in ("front", "left_wrist", "right_wrist")}
        or tuple(rc.JOINTS) != expected
        or SINGLE_LIMITS_DEG.shape != (6, 2)
        or rc.RATE != 30
        or getattr(rc, "TASK_RUN_SECONDS", 0) != 45
    ):
        raise ValueError(
            "Unexpected robot console interface. Check the v2 version, task, units and camera mapping."
        )
    if rc.GUI_IMPORT_ERROR:
        raise ValueError(rc.GUI_IMPORT_ERROR)
    return rc


def describe(s):
    return "  ".join(
        f"{c}   L{v[2] + 1}   {v[3]:+.1f}°" for c, v in sorted(s["poses"].items())
    )


def snapshot(which, img, count):
    if which == "goal":
        result = session.capture(img)
        move = None
    else:
        result, move = session.prepare(img)
    if len(result["poses"]) != count:
        session.reset_ticket()
        raise ValueError(
            f"Expected {count} blocks, saw {len(result['poses'])}. Show a visible edge of each color."
        )
    return result, move


class PhotoWindow:
    def __init__(self, console):
        self.host = console
        self.root = console.root
        self.top = tk.Toplevel(self.root)
        self.top.title("Photo restoration  |  目标照片复原")
        self.top.configure(bg="#102030")
        self.top.protocol("WM_DELETE_WINDOW", self.top.withdraw)
        self.top.bind("<Escape>", lambda _: self.host.stop())
        self.count = tk.IntVar(value=3)
        self.goal = False
        self.reference = None
        self.views = {}
        self.last_text = ""
        self.info = tk.StringVar(value="先选积木总数，摆好目标并移开双手，再拍照。")
        box = tk.Frame(self.top, bg="#102030", padx=20, pady=18)
        box.pack(fill="both", expand=True)

        def title(where, text, size, color="#f1f6f9"):
            return tk.Label(
                where,
                text=text,
                bg="#102030",
                fg=color,
                font=("TkDefaultFont", size, "bold"),
                anchor="w",
            )

        mode = "PPO 直接指令" if session.actor_path() else "旧版候选排序"
        if session.skill_path():
            mode = "双层强化学习 · PPO + Q"
        title(box, "目标照片复原    /    SO-101    ·    " + mode, 18).pack(fill="x")
        line = tk.Frame(box, bg="#102030")
        line.pack(fill="x", pady=12)
        title(line, "积木数", 11).pack(side="left")
        self.selector = ttk.Combobox(
            line,
            textvariable=self.count,
            values=[2, 3, 4, 5, 6],
            width=4,
            state="readonly",
        )
        self.selector.pack(side="left", padx=10)
        self.selector.bind("<<ComboboxSelected>>", lambda _: self.invalidate())
        self.shoot = ttk.Button(
            line, text="1    拍目标照片", command=lambda: self.take("goal")
        )
        self.shoot.pack(side="left", padx=5)
        self.preview = ttk.Button(
            line, text="2    拍打乱后的场景 / 继续", command=lambda: self.take("now")
        )
        self.preview.pack(side="left", padx=5)
        title(line, "Esc 停止", 11, "#f4a28b").pack(side="right")
        self.captions = {}
        frames = tk.Frame(box, bg="#102030")
        frames.pack()
        for i, (key, label) in enumerate([("goal", "目标照片"), ("now", "现场照片")]):
            area = tk.Frame(frames, bg="#102030")
            area.grid(row=0, column=i, padx=(0 if not i else 12, 0))
            title(area, label, 11, "#c6ed8f").pack(anchor="w", pady=(0, 6))
            self.views[key] = tk.Canvas(
                area, width=400, height=300, bg="#1b3044", highlightthickness=0
            )
            self.views[key].pack()
            self.captions[key] = tk.Label(
                area,
                text="",
                bg="#102030",
                fg="#dbeaf5",
                wraplength=395,
                justify="left",
                height=3,
            )
            self.captions[key].pack(fill="x")
        tk.Label(
            box,
            textvariable=self.info,
            bg="#102030",
            fg="#e7f995",
            justify="left",
            anchor="w",
            wraplength=808,
            font=("TkDefaultFont", 11, "bold"),
        ).pack(fill="x")
        title(
            box,
            "回主窗口检查相机、标定与初始姿态。按 Check 后由现场人员确认是否 Run。",
            10,
            "#bdceda",
        ).pack(fill="x", pady=(10, 0))
        tk.Label(
            box,
            text=str(session.folder()),
            bg="#102030",
            fg="#a0adc0",
            anchor="w",
            wraplength=807,
        ).pack(fill="x")
        self.hidden = False
        self.update()

    def invalidate(self):
        self.goal = False
        self.reference = None
        self.host.ready = False
        session.reset_ticket()
        self.host.refresh()
        for k, v in self.views.items():
            v.delete("all")
            self.captions[k].configure(text="")
        self.info.set("积木数已变更，请重新拍目标照片。")

    def update(self):
        if self.host.closing:
            return
        disabled = (
            self.host.busy
            or self.host.changing_ports
            or self.host.controller.gate.latched.is_set()
        )
        self.shoot.configure(state="disabled" if disabled else "normal")
        self.preview.configure(
            state="disabled" if disabled or not self.goal else "normal"
        )
        self.selector.configure(state="disabled" if disabled else "readonly")
        path = session.folder() / "status.txt"
        if (self.host.busy or self.hidden) and path.exists():
            try:
                text = path.read_text(encoding="utf8")
            except OSError:
                text = ""
            if text and text != self.last_text:
                self.last_text = text
                self.info.set(text)
        if self.host.busy and self.top.winfo_viewable():
            self.top.withdraw()
            self.hidden = True
        if not self.host.busy and self.hidden:
            self.hidden = False
            if self.last_text.startswith(("PAUSED", "HALTED", "RESTORED", "VERIFY")):
                self.top.deiconify()
        self.root.after(180, self.update)

    def take(self, which):
        h = self.host
        if h.busy or h.changing_ports or h.controller.gate.latched.is_set():
            return
        h.ready = False
        h.refresh()
        session.reset_ticket()
        try:
            if h.task.get() != "sort" or not h.normalized.get():
                raise ValueError("Choose Sort and Normalized in v2.")
            if h.ports_pending or h.policy_file_pending:
                raise ValueError("Apply settings first.")
            if (
                which == "goal"
                and self.goal
                and not messagebox.askyesno(
                    "新目标",
                    "替换目标照片？如需继续上一轮，请选第二个按钮。",
                    parent=self.top,
                )
            ):
                return
            frame = h.controller.images("sort")["front"]
            if which == "goal":
                self.invalidate()
            result, move = snapshot(which, frame, self.count.get())
            if which == "goal":
                self.goal = True
                self.reference = result
            file = "target_view.png" if which == "goal" else "current_view.png"
            view = self.views[which]
            view.delete("all")
            view.img = ImageTk.PhotoImage(
                Image.open(session.folder() / file).resize(
                    (400, 300), Image.Resampling.LANCZOS
                )
            )
            view.create_image(0, 0, image=view.img, anchor="nw")
            self.captions[which].configure(text=describe(result))
            if which == "goal":
                self.info.set(
                    "目标已保存。识别到顶面印字的颜色 "
                    + ("、".join(sorted(result["marks"])) or "无")
                    + "。核对颜色、层级和朝向。确认设备停止且现场允许操作后再打乱，随后按 2。"
                )
            else:
                turns = {
                    c: mark_turn(result, self.reference, c)
                    for c in sorted(self.reference["marks"])
                }
                notice = (
                    "顶面图案预计转角  "
                    + "   ".join(
                        f"{k} {turn:+.0f}°" if turn is not None else k + " 待确认"
                        for k, turn in turns.items()
                    )
                    if turns
                    else "未识别到目标顶面图案，仅校验方块轮廓。"
                )
                action = (
                    (
                        "有顶面未确认，请核对或重拍。"
                        if None in turns.values()
                        else "已识别的位置和角度在容差内。无需运行。"
                    )
                    if move is None
                    else (
                        f"预计先抓 {move['color']}。核对标注后回主窗口 Check 和 Run。下一轮按 2 继续。"
                    )
                )
                self.info.set(action + "\n" + notice)
            self.last_text = ""
        except Exception as exc:
            self.info.set("拍摄未通过  /  " + str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--console", type=Path, required=True, help="v2 robot_console directory"
    )
    p.add_argument(
        "--simulate",
        action="store_true",
        help="Use course recordings, never real devices",
    )
    p.add_argument("--recordings", type=Path)
    p.add_argument(
        "--ppo",
        action="store_true",
        help="Use the direct neural policy, with no planner fallback",
    )
    p.add_argument(
        "--lower-rl",
        action="store_true",
        help="Direct PPO with learned task-space Q control",
    )
    p.add_argument("--out", type=Path, default=Path.home() / "track1_photos")
    args = p.parse_args()
    if args.lower_rl:
        os.environ["TRACK1_SKILL_Q"] = str(HERE / "skill.npz")
    else:
        os.environ.pop("TRACK1_SKILL_Q", None)
    if args.ppo or args.lower_rl:
        os.environ["TRACK1_PPO"] = str(HERE / "actor.npz")
    else:
        os.environ.pop("TRACK1_PPO", None)
    scripts = args.console.resolve() / "scripts"
    try:
        rc = load_v2(args.console)
    except (ImportError, ValueError) as exc:
        p.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["RESTORE_SESSION"] = tempfile.mkdtemp(
        prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=args.out.resolve()
    )

    class WithCapture(rc.Console):
        def __init__(self, root, controller):
            super().__init__(root, controller)
            self.task.set("sort")
            self.select_task()
            self.photos = PhotoWindow(self)
            ttk.Button(
                self.stop_button.master,
                text="目标照片 / Photos  F8",
                command=self.show_photos,
            ).pack(side="right", padx=5)
            root.bind("<F8>", lambda _: self.show_photos())

        def show_photos(self):
            self.photos.top.deiconify()
            self.photos.top.lift()

        def start(self, operation):
            if operation in ("check", "run") and (
                self.task.get() != "sort"
                or not self.normalized.get()
                or self.controller.submission != HERE / "dummy_eval.py"
            ):
                self.ready = False
                self.status.set(
                    "Photo restore requires Sort, Normalized, and RestoreKit/dummy_eval.py."
                )
                self.refresh()
                return
            super().start(operation)

    rc.Console = WithCapture
    sys.argv = [str(scripts / "robot_console.py"), str(HERE / "dummy_eval.py")]
    if args.simulate:
        sys.argv += ["--simulate"]
    if args.recordings:
        if not args.simulate:
            p.error("--recordings requires --simulate")
        sys.argv += ["--recordings", str(args.recordings.resolve())]
    return rc.main()


if __name__ == "__main__":
    raise SystemExit(main())
