"""Recover visible colored columns in the calibrated, distorted course front view."""

import cv2
import base64
from functools import lru_cache
import numpy as np
from pathlib import Path
from .s2r_camera import register, rectify
from . import vision_net as vn

ROOT = Path(__file__).resolve().parent
with np.load(ROOT / "weights.npz") as d:
    W = dict(d)
Y0, X0, S, K, D = W["front"]
F = 570.2
CENTER = np.array([327.46, 260.84])
MAT = np.array([[-D, 1.0], [1.0, D]]) / np.hypot(1, D)
ORIGIN = np.array([X0, Y0])
CLASSES = {"R": 0, "O": 15, "Y": 27, "G": 62, "C": 91, "B": 115, "P": 144, "M": 164}


def wrap(y):
    return (y + 45) % 90 - 45


def project(xy, z):
    a = (np.asarray(xy) - ORIGIN) @ MAT / (F / S - np.asarray(z)[..., None])
    p = a.copy()
    for _ in range(8):
        p = a / (1 + K * (p * p).sum(-1, keepdims=True))
    return CENTER + p * F


def inverse(uv, z):
    a = (np.asarray(uv) - CENTER) / F
    return ORIGIN + ((a * (1 + K * np.sum(a * a, axis=-1, keepdims=True))) @ MAT) * (
        F / S - z
    )


def hsv_image(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
        raise ValueError("Need original RGB 640x480")
    neutral = np.percentile(rgb[::6, ::6].reshape(-1, 3), 60, axis=0)
    if neutral.min() < 55:
        raise ValueError("Front view too dark")
    gains = np.clip(neutral.mean() / neutral, 0.78, 1.28)
    lut = np.clip(np.arange(256)[:, None] * gains, 0, 255).astype("uint8")
    img = cv2.LUT(rgb, lut.reshape(256, 1, 3))
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.65), cv2.COLOR_RGB2HSV)


def distance(h, h0):
    return abs((h.astype(np.int16) - int(h0) + 90) % 180 - 90)


def parts(rgb):
    h, s, v = cv2.split(hsv_image(rgb))
    valid = (s > 68) & (v > 45)
    valid[:62] = False
    valid[375:] = False
    # Find peaks from saturated pixels. White and dark lettering are not part of the color vote.
    hist = np.bincount(h[valid], minlength=180)
    window = np.sum([np.roll(hist, k) for k in range(-4, 5)], axis=0)
    peaks = []
    for j in np.argsort(-window):
        if window[j] < 140:
            break
        if all(abs((int(j) - k + 90) % 180 - 90) >= 12 for k in peaks):
            group = np.arange(int(j) - 5, int(j) + 6)
            if hist[group % 180].sum() < 120:
                continue
            mid = int(round(np.average(group, weights=hist[group % 180]))) % 180
            if all(abs((mid - k + 90) % 180 - 90) >= 11 for k in peaks):
                peaks.append(mid)
    if not peaks:
        raise ValueError("No saturated blocks")
    d = np.stack([distance(h, k) for k in peaks])
    closest = d.argmin(0)
    found = {}
    for idx, hue in enumerate(peaks):
        key = min(CLASSES, key=lambda k: abs((CLASSES[k] - hue + 90) % 180 - 90))
        m = (valid & (closest == idx) & (d[idx] <= 10)).astype("uint8")
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c for c in cs if cv2.contourArea(c) > 65]
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        x, y, w, hgt = cv2.boundingRect(c)
        if w > 86 or hgt > 86 or x < 3 or x + w > 637:
            raise ValueError("Ambiguous edge or background: " + key)
        if w < 5 or hgt < 5:
            continue
        nearby = []
        for item in cs:
            if item is c:
                continue
            xx, yy, ww, hh = cv2.boundingRect(item)
            if (
                abs(xx + ww * 0.5 - x - w * 0.5) < 65
                and abs(yy + hh * 0.5 - y - hgt * 0.5) < 65
            ):
                nearby.append(item)
            elif cv2.contourArea(item) > 300:
                raise ValueError("Two blocks with the same color: " + key)
        mask = np.zeros((480, 640), np.uint8)
        cv2.drawContours(mask, [c, *nearby], -1, 1, cv2.FILLED)
        area = mask.sum()
        if area < 144:
            continue
        # Dark table stripes can have high relative saturation after JPEG.
        # Require actual chroma on part of the candidate, not on the printing.
        roi = np.s_[y : y + hgt, x : x + w]
        pixels = rgb[roi][(mask[roi] & m[roi]) > 0]
        if len(pixels) == 0 or np.count_nonzero(
            np.ptp(pixels, axis=1) >= 26
        ) < 0.25 * len(pixels):
            continue
        if key in found:
            raise ValueError("Cannot separate similar colors: " + key)
        u = cv2.moments(mask)
        found[key] = (mask, np.array([u["m10"], u["m01"]]) / u["m00"], area, hue)
    return found


def polygon(xy, k, yaws):
    a = np.deg2rad(np.asarray(yaws).reshape(-1, 1) + np.arange(4) * 90 + 45)
    p = np.stack([np.cos(a), np.sin(a)], -1) * (15 * np.sqrt(2)) + xy
    return np.concatenate([project(p, 30 * k), project(p, 30 * (k + 1))], 1)


def shape(poly, off):
    return cv2.convexHull(np.rint((poly - off) * 4).astype(np.int32))


def fit_column(f, keys):
    # The top silhouette determines the center. Compare lower contours with
    # projections after subtracting the silhouettes of higher blocks.
    top = keys[-1]
    ht = len(keys) - 1
    _, uv, _, _ = f[top]
    off = np.rint(uv).astype(int) - 64

    def crop(img):
        pad = cv2.copyMakeBorder(img, 64, 64, 64, 64, cv2.BORDER_CONSTANT, value=0)
        u, v = off + 64
        return pad[v : v + 128, u : u + 128]

    def render(poly):
        m = np.zeros((128, 128), np.uint8)
        cv2.fillConvexPoly(m, shape(poly, off), 1, shift=2)
        return m

    cover = np.zeros((128, 128), np.uint8)
    out = {}
    for k in reversed(range(len(keys))):
        name = keys[k]
        m = crop(f[name][0])
        if k == ht:
            hull = cv2.convexHull(cv2.findNonZero(m))
            cv2.fillConvexPoly(m, hull, 1)
            uv0 = np.array(cv2.mean(cv2.findNonZero(m))[:2]) + off
            xy = inverse(uv0, 30 * k + 15)
        score = -1.0
        nz = int(m.sum())
        best = None
        for level in range(2):
            angles = (
                np.arange(-45, 45, 3)
                if level == 0
                else best[0] + np.arange(-3, 3.01, 0.5)
            )
            polys = polygon(xy, k, angles)
            for deg, poly in zip(angles, polys):
                full = render(poly)
                part = full & (1 - cover)
                count = cv2.countNonZero(part)
                if count < 75:
                    continue
                val = 2 * cv2.countNonZero(part & m) / (count + nz)
                if val > score:
                    score = val
                    best = (deg, full, part)
            if best is None:
                raise ValueError("Hidden block " + name)
            if level == 0 and k == ht:
                estimate = np.array(cv2.mean(cv2.findNonZero(best[1]))[:2]) + off
                xy += inverse(uv0, 30 * k + 15) - inverse(estimate, 30 * k + 15)
                score = -1
        if score < (0.84 if k == ht else 0.51):
            raise ValueError(
                f"{name} contour unreliable ({score:.2f}). Separate blocks or move tower away from image center."
            )
        cover |= best[1]
        out[name] = [
            float(xy[0]),
            float(xy[1]),
            k,
            float(wrap(best[0])),
            round(score, 3),
        ]
    return out


def face_tile(img, pose):
    """Warp only a visible top face into a canonical square. No OCR or identity labels."""
    x, y, k, yaw, _ = pose
    pts = polygon([x, y], k, [yaw])[0, [6, 5, 4, 7]].astype("float32")
    mat = cv2.getPerspectiveTransform(
        pts, np.float32([[0, 0], [47, 0], [47, 47], [0, 47]])
    )
    return cv2.warpPerspective(img, mat, (48, 48))


def face_mark(img, pose):
    tile = face_tile(img, pose)[5:-5, 5:-5]
    _, s, v = cv2.split(cv2.cvtColor(tile, cv2.COLOR_RGB2HSV))
    ink = (s < np.percentile(s, 78) * 0.62) | (v < np.percentile(v, 67) * 0.49)
    if not 0.045 < ink.mean() < 0.55:
        return None
    return base64.b64encode(np.packbits(ink).tobytes()).decode("ascii")


def classic_turn(live, goal, key):
    """Target change in degrees for a clearly matching visible glyph, else None."""
    if not all(key in view.get("marks", {}) for view in (live, goal)):
        return None
    a, b = [
        np.unpackbits(
            np.frombuffer(base64.b64decode(view["marks"][key]), dtype="uint8")
        )[: 38**2]
        .reshape(38, 38)
        .astype("float32")
        for view in (live, goal)
    ]
    scores = [
        float(
            cv2.matchTemplate(np.pad(np.rot90(a, j), 2), b, cv2.TM_CCOEFF_NORMED).max()
        )
        for j in range(4)
    ]
    j = int(np.argmax(scores))
    diff = goal["poses"][key][3] - live["poses"][key][3] + 90 * j
    turn = (diff + 180) % 360 - 180
    if scores[j] < 0.60:
        return None
    if scores[j] - sorted(scores)[-2] < 0.055:
        # Two nearly equal, opposite matches can still distinguish horizontal
        # from vertical lettering. Don't request a half turn on that evidence.
        if (
            max(scores[j - 1], scores[(j + 1) % 4]) > scores[j] - 0.15
            or abs(turn) > 120
        ):
            return None
        if scores[j] - scores[(j + 2) % 4] < 0.015:
            return (diff + 90) % 180 - 90
    return turn


@lru_cache(128)
def pair_probs(a, b):
    fields = [
        np.frombuffer(base64.b64decode(x), np.uint8).reshape(32, 32).astype("f") / 255
        for x in (a, b)
    ]
    return vn.quadrant(*fields)


@lru_cache(128)
def supports_rotation(a, b, q):
    x, y = [
        np.frombuffer(base64.b64decode(v), np.uint8).reshape(32, 32) for v in (a, b)
    ]
    scores = [
        cv2.matchTemplate(np.pad(np.rot90(x, j), 4), y, cv2.TM_CCOEFF_NORMED).max()
        for j in range(4)
    ]
    return scores[q] >= 0.80 and scores[q] - max(scores[:q] + scores[q + 1 :]) >= 0.05


def mark_turn(live, goal, key):
    if "vision" not in live and "vision" not in goal:
        return classic_turn(live, goal, key)
    if not all(key in v["marks"] for v in (live, goal)):
        return None
    p = pair_probs(live["marks"][key], goal["marks"][key])
    q = int(p.argmax())
    if q == 4 or p[q] < 0.80:
        return None
    diff = goal["poses"][key][3] - live["poses"][key][3]
    turn = float((diff + 90 * q + 180) % 360 - 180)
    # Ambiguous strokes and nearly symmetric letters must not trigger a
    # speculative half-turn, especially on noisy intermediate surfaces.
    if (p[q] < 0.90 or abs(turn) > 140) and not supports_rotation(
        live["marks"][key], goal["marks"][key], q
    ):
        return None
    return turn


def column_inputs(f, order):
    top = order[-1]
    m = f[top][0].copy()
    cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(m)), 1)
    mom = cv2.moments(m)
    uv = np.rint([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]]).astype(int)
    a, b = uv
    tiles = []
    for c in order:
        mask = m if c == top else f[c][0]
        patch = cv2.copyMakeBorder(mask, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)[
            b : b + 80, a : a + 80
        ]
        tiles.append(patch)
    x = []
    for j in range(len(order)):
        rest = np.zeros_like(tiles[j])
        for i, patch in enumerate(tiles):
            if i != j:
                rest |= patch
        x.append(
            [
                cv2.resize(k * 255, (40, 40), interpolation=cv2.INTER_AREA)
                for k in (tiles[j], rest)
            ]
        )
    return uv, x


def refine(f, orders, poses):
    inputs = []
    coords = []
    keys = []
    for order in orders:
        uv, x = column_inputs(f, order)
        inputs.extend(x)
        coords.extend([uv] * len(order))
        keys.extend(order)
    pred = vn.network(np.asarray(inputs, dtype="f") / 255, "pose", vn.vector(coords))
    info = {}
    for c, z, uv in zip(keys, pred, coords):
        lv = vn.softmax(z[4:7])
        ht = vn.softmax(z[7:10])
        pos = inverse(uv, 30 * ht.argmax() + 15) + 2 * z[:2]
        info[c] = dict(
            xy=pos.tolist(),
            level=int(lv.argmax()),
            height=int(ht.argmax()) + 1,
            confidence=round(float(lv.max()), 5),
            height_confidence=round(float(ht.max()), 5),
            yaw=float(np.rad2deg(np.arctan2(z[2], z[3])) / 4),
            norm=float(np.linalg.norm(z[2:4])),
        )
    for order in orders:
        top = order[-1]
        base = poses[top]
        proposal = info[top]
        center = np.array(base[:2])
        if (
            proposal["height"] == len(order)
            and proposal["level"] == len(order) - 1
            and proposal["height_confidence"] > 0.7
        ):
            residual = np.subtract(proposal["xy"], center)
            if np.linalg.norm(residual) < 3.0:
                center += 0.32 * residual
        for c in order:
            v = poses[c]
            p = info[c]
            p["geometry"] = v[:4].copy()
            v[:2] = center.tolist()
            # A disagreement about the support hierarchy is unsafe for grasp height.
            if (p["level"] != v[2] and p["confidence"] > 0.985) or (
                p["height"] != len(order) and p["height_confidence"] > 0.985
            ):
                raise ValueError(
                    "Uncertain stack level for " + c + ". Show more of each color."
                )
            delta = wrap(p["yaw"] - v[3])
            if p["level"] == v[2] and p["norm"] > 0.64 and abs(delta) < 12:
                v[3] = float(wrap(v[3] + delta * (0.40 if c == top else 0.20)))
    return info


def decode(rgb, expected=None, warp=True, learned=True):
    if warp:
        tf, gain, corr = register(W["board"], rgb)
        img = rectify(rgb, tf, gain)
    else:
        img = rgb
        corr = 1.0
    f = parts(img)
    if expected is not None and set(f) != set(expected):
        raise ValueError(
            "Need " + "".join(sorted(expected)) + " / visible " + "".join(sorted(f))
        )
    if not 2 <= len(f) <= 6:
        raise ValueError("Need 2 to 6 distinct, visible colors. Seen " + "".join(f))
    # Join only close fragments. Vertically aligned cubes look displaced radially
    # because the perspective center is behind the camera, not on the table.
    groups = []
    for c in f:
        near = [
            g for g in groups if any(np.linalg.norm(f[c][1] - f[j][1]) < 48 for j in g)
        ]
        if not near:
            groups.append([c])
        else:
            for g in near:
                groups.remove(g)
            groups.append([c] + sum(near, []))
    poses = {}
    marks = {}
    orders = []
    for group in groups:
        if len(group) > 3:
            raise ValueError("Crowded layout")
        top = max(group, key=lambda j: f[j][2])
        other = sorted(
            (c for c in group if c != top),
            key=lambda j: np.linalg.norm(f[j][1] - CENTER),
        )
        orders.append(other + [top])
        poses.update(fit_column(f, orders[-1]))
    extra = {}
    if learned:
        extra["vision"] = refine(f, orders, poses)
    for order in orders:
        top = order[-1]
        if learned:
            face = cv2.resize(
                face_tile(img, poses[top]), (40, 40), interpolation=cv2.INTER_AREA
            )
            ink = vn.ink_map(face[4:-4, 4:-4])
            mark = None
            if 0.022 < float((ink > 0.4).mean()) < 0.66:
                mark = base64.b64encode(
                    np.rint(255 * ink).astype(np.uint8).tobytes()
                ).decode("ascii")
        else:
            mark = face_mark(img, poses[top])
        if mark:
            marks[top] = mark
    return dict(
        poses=poses,
        hue={c: int(f[c][3]) for c in f},
        marks=marks,
        correlation=round(corr, 4),
        **extra,
    ), img


def overlay(result, img):
    out = img.copy()
    for c, (x, y, k, deg, score) in result["poses"].items():
        poly = np.rint(polygon([x, y], k, [deg])[0, 4:]).astype("int32")
        cv2.polylines(out, [poly], True, (245, 246, 139), 1, cv2.LINE_AA)
        u, v = poly.mean(0).astype(int)
        label = f"{c} L{k + 1} {deg:+.1f}"
        pt = (max(1, min(u - 40, 532)), v + 44 - 82 * (k == 1) + 30 * (k == 2))
        for color, size in [((15, 25, 38), 3), ((255, 255, 255), 1)]:
            cv2.putText(
                out, label, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, size, cv2.LINE_AA
            )
    return out
