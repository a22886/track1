"""Procedural supervised labels for the calibrated Track 1 vision heads."""

from pathlib import Path
import argparse
import os
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from RestoreKit import photo
from RestoreKit.vision_net import vector, ink_map

FONTS = [
    [
        "arialbd",
        "arial",
        "timesbd",
        "calibrib",
        "comicbd",
        "consolab",
        "courbd",
        "impact",
        "segoeui",
        "trebuc",
        "tahomabd",
        "bahnschrift",
    ],
    ["georgiab", "verdanab"],
    ["GOTHICB", "cambriab", "trebucbi"],
]
ALPH = ["ABCDEFJKLMPRTUVWY2345679", "ABCDEFJKLMPRTUVWY2345679", "ABCFGLPQRU7"]
FONTDIR = Path(os.environ.get("TRACK1_FONTS", "C:/Windows/Fonts"))


@lru_cache(None)
def glyph(font, c):
    canvas = Image.new("L", (180, 180))
    f = ImageFont.truetype(str(FONTDIR / (font + ".ttf")), 108)
    ImageDraw.Draw(canvas).text((90, 90), c, font=f, anchor="mm", fill=255)
    return np.asarray(canvas.crop(canvas.getbbox()))


def symbol(r, font, c):
    g = glyph(font, c)
    w, h = np.maximum(
        3, np.round(np.array(g.shape[::-1]) * r.uniform(21, 32) / max(g.shape))
    ).astype(int)
    x, y = (
        (40 - w) // 2 + int(r.integers(-2, 3)),
        (40 - h) // 2 + int(r.integers(-2, 3)),
    )
    img = np.zeros((40, 40), np.uint8)
    img[y : y + h, x : x + w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    if r.random() < 0.25:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    return img


def exposed(r, mask, paint, ink, hard):
    # Independent exposure, sub-pixel offsets, blur, clipping and partial occlusion.
    mat = cv2.getRotationMatrix2D(
        (19.5, 19.5), float(np.clip(r.normal(0, 3.1), -9, 9)), r.uniform(0.94, 1.06)
    )
    mat[:, 2] += r.normal(0, 1.25, 2).clip(-3, 3)
    mat[0, 1] += r.uniform(-0.04, 0.04)
    x = cv2.warpAffine(mask, mat, (40, 40)).astype("f")[:, :, None] / 255
    rgb = (paint + (ink - paint) * x).astype("f")
    if r.random() < (0.32 if hard else 0.16):
        xy = tuple(int(i) for i in r.integers(1, 39, 2))
        cv2.circle(
            rgb,
            xy,
            int(r.integers(2, 7)),
            tuple(float(i) for i in (paint if r.random() < 0.6 else np.full(3, 235))),
            -1,
        )
    rgb = cv2.GaussianBlur(rgb, (0, 0), float(r.uniform(0.4, 1.75 if hard else 1.3)))
    rgb *= r.uniform(0.56, 1.23) * r.uniform(0.86, 1.14, 3).astype("f")
    rgb += r.standard_normal(rgb.shape, dtype=np.float32) * r.uniform(
        1, 8 if hard else 5
    )
    rgb = np.clip(rgb, 0, 255).astype("uint8")
    if r.random() < 0.45:
        sz = int(r.integers(22, 36))
        rgb = cv2.resize(
            cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA), (40, 40)
        )
    return rgb[4:-4, 4:-4].copy()


def pairs(n, seed, split, raw=False):
    r = np.random.default_rng(seed)
    x = np.empty((n, 2, 32, 32, 3) if raw else (n, 2, 32, 32), np.uint8)
    labels = np.empty(n, np.int64)
    for i in range(n):
        font = r.choice(FONTS[split])
        c = r.choice(list(ALPH[split]))
        mask = symbol(r, font, str(c))
        target = int(r.integers(4))
        qa = int(r.integers(4))
        qb = (qa + target) % 4
        hsv = np.array(
            [[[r.integers(180), r.integers(136, 255), r.integers(125, 255)]]], np.uint8
        )
        paint = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype("f")
        ink = float(r.uniform(3, 36) if r.random() < 0.5 else r.uniform(220, 255))
        am = np.rot90(mask, qa).copy()
        bm = np.rot90(mask, qb).copy()
        neg = r.random()
        if neg < 0.15:
            target = 4
            if neg < 0.07:
                am.fill(0)
            if neg < 0.035 or 0.07 <= neg < 0.115:
                bm.fill(0)
            if neg >= 0.115:
                other = r.choice(
                    [a for a in ALPH[split] if a != c and {a, c} != {"6", "9"}]
                )
                bm = np.rot90(symbol(r, font, str(other)), qb).copy()
        hard = r.random() < 0.48
        for j, m in enumerate((am, bm)):
            frame = exposed(r, m, paint, ink, hard)
            x[i, j] = frame if raw else np.rint(255 * ink_map(frame)).astype("uint8")
        labels[i] = target
    return x, labels


def poses(n, seed):
    r = np.random.default_rng(seed)
    # Perspective projection of 30 mm columns, sampled at continuous positions.
    xy = r.uniform([122, -52], [267, 369], (n, 2))
    yaw = r.uniform(-45, 45, (n, 3))
    height = r.choice([1, 2, 3], size=n, p=[0.42, 0.42, 0.16])
    a = np.deg2rad(yaw[:, :, None] + np.arange(4) * 90 + 45)
    corners = (
        xy[:, None, None, :] + np.stack([np.cos(a), np.sin(a)], -1) * np.sqrt(2) * 15
    )
    zb = 30 * np.arange(3)[None, :, None]
    full = np.concatenate(
        [photo.project(corners, zb), photo.project(corners, zb + 30)], axis=2
    )
    off = np.rint(full[np.arange(n), height - 1].mean(1)).astype(int) - 56
    origin = (full - off[:, None, None, :] + r.normal(0, 0.24, (n, 3, 1, 2))) * 4
    origin += r.normal(0, 0.85, origin.shape)
    origin = np.rint(origin).astype("int32")
    x = np.empty((n, 2, 40, 40), "uint8")
    uv = np.empty((n, 2))
    info = np.empty((n, 4), "f")
    ker = np.ones((3, 3), "uint8")
    masks = np.empty((3, 112, 112), np.uint8)
    for i, ht in enumerate(height):
        masks.fill(0)
        h = ht - 1
        for k in range(ht):
            cv2.fillConvexPoly(masks[k], cv2.convexHull(origin[i, k]), 255, shift=2)
            op = r.random()
            if op < 0.15:
                masks[k] = cv2.erode(masks[k], ker)
            elif op < 0.38:
                masks[k] = cv2.dilate(masks[k], ker)
            if r.random() < 0.22:
                xy0 = tuple(int(j) for j in r.integers(27, 86, 2))
                cv2.circle(masks[k], xy0, int(r.integers(2, 8)), 0, -1)
            for lower in range(k):
                masks[lower][masks[k] > 0] = 0
        top = masks[h]
        cv2.fillConvexPoly(top, cv2.convexHull(cv2.findNonZero(top)), 255)
        mom = cv2.moments(top)
        mid = np.rint([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]]).astype(int)
        uv[i] = mid + off[i]
        xx, yy = mid - 40
        cut = masks[:, yy : yy + 80, xx : xx + 80]
        valid = [k for k in range(ht) if np.count_nonzero(cut[k]) >= 144]
        k = int(r.choice(valid)) if r.random() > 0.18 else h
        x[i, 0] = cv2.resize(cut[k], (40, 40), interpolation=cv2.INTER_AREA)
        x[i, 1] = cv2.resize(
            np.maximum(cut[(k + 1) % 3], cut[(k + 2) % 3]),
            (40, 40),
            interpolation=cv2.INTER_AREA,
        )
        th = np.deg2rad(4 * yaw[i, k])
        info[i] = [np.sin(th), np.cos(th), k, h]
    baseline = photo.inverse(uv, 30 * (height[:, None] - 1) + 15)
    labels = np.c_[(xy - baseline) / 2, info].astype("f")
    return x, vector(uv).astype("f"), labels


def generate(cache, n, m, base):
    cv2.setNumThreads(1)
    cache.mkdir(parents=True, exist_ok=True)
    for split, count in enumerate([n, m]):
        print("pose crops", split, count, flush=True)
        p, u, t = poses(count, base + 2 * split)
        np.savez(cache / f"pose{split}.npz", x=p, u=u, y=t)
        print("paired crops", split, count, flush=True)
        x, y = pairs(count, base + 2 * split + 1, split)
        np.savez(cache / f"pair{split}.npz", x=x, y=y)
    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--train", type=int, default=40000)
    parser.add_argument("--val", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=271217)
    opts = parser.parse_args()
    generate(opts.cache, opts.train, opts.val, opts.seed)
