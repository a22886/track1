"""SO-101 v2 Normalized policy with per-run Front camera registration.

Uses the frame supplied by the console. This module never opens cameras or
motor ports. The reference points are the four inner black tape junctions.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def _sibling(name):
    spec = importlib.util.spec_from_file_location(
        __name__ + "_" + name, Path(__file__).with_name(name + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return mod


base = _sibling("policy_backup")
DummyPolicyConfig = base.DummyPolicyConfig
ANCHORS = base.W["anchors"].astype(float)
TILES = base.W["grid"]
# Course coordinates map to the actual 640x480 image (not GUI preview pixels).
DESIGN = np.column_stack([ANCHORS, np.ones(4)])


def _fit(points, scores):
    good = scores >= 0.60
    if good.sum() < 3:
        return None
    if good.all():
        a = np.linalg.lstsq(DESIGN, points, rcond=None)[0].T
    else:
        # A partially hidden junction is optional only for a similarity
        # transform supported by all three other landmarks.
        a, _ = cv2.estimateAffinePartial2D(
            ANCHORS[good], points[good], method=cv2.LMEDS
        )
        if a is None:
            return None
    residual = np.linalg.norm(DESIGN @ a.T - points, axis=1)
    size = np.linalg.svd(a[:, :2], compute_uv=False)
    if (
        a[0, 0] <= 0
        or a[1, 1] <= 0
        or np.linalg.det(a[:, :2]) <= 0
        or size[0] > 1.42
        or size[-1] < 0.54
        or size[0] / size[-1] > 1.23
        or abs(a[1, 0]) + abs(a[0, 1]) > 0.58
        or residual[good].max() > (7.5 if good.all() else 3.5)
    ):
        return None
    return a, residual, good


def _wide_register(rgb):
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Front must be a 640x480 RGB frame from v2.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    best = None
    # Match two crosses above two T-junctions. Restrict by orientation, not
    # the previous camera's crop or a fixed search radius around a pixel.
    for half in (16, 12, 19, 10, 14, 17, 21):
        scores = []
        pts = []
        for i, tile in enumerate(TILES):
            x0, x1 = (0, 190) if i % 2 == 0 else (116, 320)
            y0, y1 = (0, 116) if i < 2 else (75, 240)
            t = cv2.resize(tile, (2 * half, 2 * half), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(small[y0:y1, x0:x1], t, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(res)
            scores.append(score)
            pts.append([2 * (u + x0 + half), 2 * (v + y0 + half)])
        pts = np.array(pts, float)
        scores = np.array(scores)
        fit = _fit(pts, scores)
        if fit is None:
            continue
        a, err, good = fit
        merit = scores[good].sum() - 0.014 * err[good].sum()
        if best is None or merit > best[0]:
            best = merit, a, pts, scores
        if merit > 3.84:
            break
    if best is None:
        raise ValueError(
            "Front: show the two inner tape crosses and two lower T-junctions. Check camera orientation and crop."
        )
    _, a, pts, scores = best
    # Re-sample only four small windows at full resolution, in the
    # orientation/scale just measured. Do not repeatedly warp the entire RGB.
    for i, (anchor, tile) in enumerate(zip(ANCHORS, TILES)):
        origin = a @ np.r_[anchor, 1.0]
        m = np.c_[a[:, :2], origin - a[:, :2] @ np.array([45.0, 45.0])]
        patch = cv2.warpAffine(
            gray,
            m,
            (90, 90),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        res = cv2.matchTemplate(patch, tile, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        pts[i] = origin + a[:, :2] @ np.array([x - 13.0, y - 13.0])
        scores[i] = score
    fit = _fit(pts, scores)
    if fit is None:
        raise ValueError(
            "Front: inconsistent table geometry. Show the entire central cell."
        )
    a, err, good = fit
    info = dict(
        method="multiscale",
        reference_to_front=a.tolist(),
        reference_pixels=ANCHORS.tolist(),
        measured_pixels=pts.tolist(),
        scores=scores.round(3).tolist(),
        used=int(good.sum()),
        residual_px=round(float(err[good].max()), 2),
    )
    return a, info


def register(rgb):
    try:
        return _wide_register(rgb)
    except (ValueError, cv2.error) as first_error:
        # The original narrow search can still resolve a course view when
        # clutter outside the grid has attracted a global template match.
        try:
            a = base.register(rgb)
        except (ValueError, cv2.error):
            raise first_error from None
        return a, dict(
            method="local",
            reference_to_front=a.tolist(),
            reference_pixels=ANCHORS.tolist(),
            projected_pixels=(DESIGN @ a.T).tolist(),
        )


def locate(raw, task):
    matrix, info = register(raw)
    img = cv2.warpAffine(
        raw,
        matrix,
        (640, 480),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(204, 204, 204),
    )
    colors = "R" if task == "lift" else "RG"
    # The shared detector fits the external contour; white or black glyphs
    # inside the paint never vote for a color or displace the centroid.
    info["contrast_retry"] = False
    try:
        locations, parts = base.grasp_input(img, colors)
    except ValueError:
        # In a washed-out scene the tape may be warm and the paint pale.
        # Remove weak chroma in shadows and restore contrast in the light.
        hsv = base.hsv_image(cv2.medianBlur(img, 3))
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        light = np.percentile(val[::6, ::6], 60)
        sat[(val < 0.56 * light) & (sat < 116)] = 0
        sat[:] = np.minimum(255, sat.astype(float) * 1.25)
        val[:] = np.minimum(
            255, val.astype(float) * np.clip(185 / max(1, light), 1, 1.6)
        )
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        locations, parts = base.grasp_input(img, colors)
        info["contrast_retry"] = True
    info["blocks"] = {
        k: dict(
            front_pixel=(matrix @ np.r_[parts[k][1], 1.0]).round(1).tolist(),
            xy_mm=np.round(locations[k][:2], 2).tolist(),
            yaw_deg=round(locations[k][3], 2),
            hue=int(parts[k][3]),
            fit=locations[k][4],
        )
        for k in colors
    }
    return img, locations, parts, info


def report_dir():
    path = Path.cwd() / "outputs" / "track1_site"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def inspect_front(raw, task):
    result = {"task": task, "time": time.time()}
    canvas = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    try:
        img, locations, parts, info = locate(raw, task)
        result.update(info)
        for i, pt in enumerate(info.get("measured_pixels") or info["projected_pixels"]):
            if info["method"] == "local" or info["scores"][i] >= 0.60:
                cv2.drawMarker(
                    canvas,
                    tuple(np.rint(pt).astype(int)),
                    (0, 218, 255),
                    cv2.MARKER_DIAMOND
                    if info["method"] == "local"
                    else cv2.MARKER_CROSS,
                    22,
                    2,
                    cv2.LINE_AA,
                )
        for k, block in info["blocks"].items():
            p = tuple(np.rint(block["front_pixel"]).astype(int))
            cv2.drawMarker(
                canvas, p, (255, 255, 255), cv2.MARKER_CROSS, 17, 2, cv2.LINE_AA
            )
            cv2.circle(canvas, p, 14, (255, 220, 0), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                k,
                (p[0] - 8, p[1] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )
        label = "  ".join(f"{k} {v['xy_mm']} mm" for k, v in info["blocks"].items())
        cv2.rectangle(canvas, (0, 445), (640, 480), (27, 29, 33), -1)
        cv2.putText(
            canvas,
            label,
            (10, 469),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        print(f"Front {task}: {info['method']}, {label}", flush=True)
        return img, locations, parts, info
    except ValueError as e:
        result["error"] = str(e)
        cv2.putText(
            canvas,
            "NO TARGET - check Front",
            (16, 462),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 220),
            2,
            cv2.LINE_AA,
        )
        raise
    finally:
        try:
            folder = report_dir()
            save_json(folder / (task + "-camera.json"), result)
            (folder / (task + "-front.jpg")).write_bytes(
                cv2.imencode(".jpg", canvas)[1].tobytes()
            )
        except (OSError, cv2.error) as e:
            print("Front diagnostics unavailable:", e, flush=True)


class DummyPolicy(base.DummyPolicy):
    def _prepare(self, obs):
        if not self.normalized:
            raise ValueError("Select Normalized in the v2 console.")
        self.task = base.PROMPTS[obs["prompt"]]
        front, locations, parts, self.calibration = inspect_front(
            obs["images"]["front"], self.task
        )
        self.last = np.concatenate([obs["state"][k] for k in self.sides]).copy()
        if self.dual:
            tables = base.sort_poses(front, parts)
            for color, arm, xy in base.SORT_GOALS:
                src = locations[color][:4]
                self._add(obs, arm, src, [*xy, 0, src[3]], tables)
        else:
            src = locations["R"][:4]
            dst = [*locations["G"][:2], 1, src[3]] if self.task == "stack" else src
            self._add(obs, 1, src, dst, None)
        self.routes = [iter(base._stages(self.task, s.arm)) for s in self.skills]
