"""Recover visible colored columns in the calibrated, distorted course front view."""

import cv2
import numpy as np
from pathlib import Path
from . import vision_net as vn
from ..layout import BLOCK_MM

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


def parts(rgb, required=None, *, pale=False):
    if pale:
        rgb = cv2.medianBlur(rgb, 5)
    h, s, v = cv2.split(hsv_image(rgb))
    # In bright recordings the green paint can be pale while the tabletop
    # is nearly white. Require actual green chroma before collecting it.
    pale_green = (h >= 45) & (h <= 77) & (s > 45) & (v >= 180)
    valid = ((s > 68) | pale_green) & (v > 45)
    if pale:
        # The same paint can drop below the bright-pixel cutoff in shade.
        # Keep the hue, chroma, uniqueness and projected shape tests.
        valid |= (h >= 45) & (h <= 77) & (s > 39) & (v > 55)
    valid[:62] = False
    valid[375:] = False
    if required is not None:
        # Course tasks use red and green. Ignore unrelated hues *before*
        # making peaks, testing contours, or raising ambiguity errors.
        wanted = np.zeros_like(valid)
        if "R" in required:
            wanted |= (h <= 7) | (h >= 170)
        if "G" in required:
            wanted |= (h >= 45) & (h <= 77)
        valid &= wanted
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
        if required is not None:
            return {}
        raise ValueError("No saturated blocks")
    d = np.stack([distance(h, k) for k in peaks])
    closest = d.argmin(0)
    found = {}
    for idx, hue in enumerate(peaks):
        key = min(CLASSES, key=lambda k: abs((CLASSES[k] - hue + 90) % 180 - 90))
        if required is not None and key not in required:
            continue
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
            # Nearby hue peaks can be two shades of one painted block.
            old = found[key]
            if np.linalg.norm(np.array([x + w * 0.5, y + hgt * 0.5]) - old[1]) < 50:
                mask = cv2.bitwise_or(old[0], mask)
                area = mask.sum()
            elif area < 0.25 * old[2]:
                continue
            elif old[2] >= 0.25 * area:
                raise ValueError("Two separate candidates for " + key)
        u = cv2.moments(mask)
        found[key] = (mask, np.array([u["m10"], u["m01"]]) / u["m00"], area, hue)
    return found


def polygon(xy, k, yaws):
    a = np.deg2rad(np.asarray(yaws).reshape(-1, 1) + np.arange(4) * 90 + 45)
    p = np.stack([np.cos(a), np.sin(a)], -1) * (BLOCK_MM / np.sqrt(2)) + xy
    return np.concatenate([project(p, BLOCK_MM * k), project(p, BLOCK_MM * (k + 1))], 1)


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
            xy = inverse(uv0, BLOCK_MM * (k + 0.5))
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
                xy += inverse(uv0, BLOCK_MM * (k + 0.5)) - inverse(
                    estimate, BLOCK_MM * (k + 0.5)
                )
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


def green_outline(rgb, part):
    """Fit only visible paint when a differently colored patch hides an edge."""
    mask, center, area, hue = part
    if area < 700:
        return part
    off = np.rint(center).astype(int) - 64
    x, y = off
    if x < 0 or y < 0 or x + 128 > 640 or y + 128 > 480:
        return part
    roi = np.s_[y : y + 128, x : x + 128]
    h, s, v = cv2.split(cv2.cvtColor(rgb[roi], cv2.COLOR_RGB2HSV))
    # Exclude orange foreground from the fit, never count it as green evidence.
    hidden = ((h >= 9) & (h <= 25) & (s > 110) & (v > 95)).astype("uint8")
    hidden = cv2.morphologyEx(hidden, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Ignore the bleed at the edge of a compressed image. Include small
    # separated paint fragments on the other side of the occlusion.
    hidden = cv2.dilate(hidden, np.ones((5, 5), np.uint8))
    gh, gs, gv = cv2.split(hsv_image(cv2.medianBlur(rgb, 5))[roi])
    candidate = ((gh >= 45) & (gh <= 77) & (gs > 36) & (gv > 55)).astype("uint8")
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    seen = (mask[roi] | candidate) & (1 - hidden)
    if cv2.countNonZero(cv2.dilate(seen, np.ones((11, 11), np.uint8)) & hidden) < 70:
        return part
    xy = inverse(center, BLOCK_MM / 2)
    best = 0.0
    for poly in polygon(xy, 0, np.arange(-45, 45, 3)):
        patch = np.zeros((88, 88), np.uint8)
        cv2.fillConvexPoly(patch, shape(poly, off + 20), 1, shift=2)
        overlap = cv2.matchTemplate(seen, patch, cv2.TM_CCORR)
        covered = cv2.matchTemplate(hidden, patch, cv2.TM_CCORR)
        size = cv2.countNonZero(patch)
        score = 2 * overlap / (cv2.countNonZero(seen) + size - covered)
        _, val, _, (i, j) = cv2.minMaxLoc(score)
        if val > best and overlap[j, i] >= 0.39 * size and covered[j, i] >= 0.08 * size:
            best = val
            fill = np.zeros_like(hidden)
            fill[j : j + 88, i : i + 88] = patch
    if best < 0.87:
        return part
    result = mask.copy()
    result[roi] |= fill & (hidden | seen)
    uv = np.array(cv2.mean(cv2.findNonZero(result))[:2])
    if np.linalg.norm(uv - center) > 16:
        return part
    return result, uv, cv2.countNonZero(result), hue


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
        pos = inverse(uv, BLOCK_MM * (ht.argmax() + 0.5)) + 2 * z[:2]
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
