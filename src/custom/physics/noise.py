"""Optical perturbations applied to simulated frames before inference."""

from functools import lru_cache
import cv2
import numpy as np

PROFILES = {
    "clean": None,
    "mild": (
        (0.45, 0.95),
        (1, 3),
        (0.80, 1.0),
        (1.0, 3.0),
        (0.82, 1.08),
        0.04,
        (0.94, 1.09),
        (78, 94),
        0.10,
    ),
    "normal": (
        (0.85, 1.65),
        (2, 5),
        (0.55, 0.8),
        (3.0, 8.0),
        (0.64, 1.12),
        0.10,
        (0.85, 1.18),
        (52, 82),
        0.24,
    ),
    "stress": (
        (1.6, 2.8),
        (4, 9),
        (0.35, 0.60),
        (7.0, 15.0),
        (0.42, 1.05),
        0.17,
        (0.75, 1.35),
        (28, 55),
        0.40,
    ),
}

STREAMS = ("goal", "overview", "left_wrist", "right_wrist")


@lru_cache(4)
def radial(h, w):
    v, u = np.ogrid[-1 : 1 : complex(0, h), -1 : 1 : complex(0, w)]
    return np.float32(0.5 * (u * u + v * v))


def settings(level, seed, stream):
    if level == "clean":
        return dict(level=level)
    r = np.random.default_rng([seed, STREAMS.index(stream), 207])
    blur, motion, scale, noise, light, tint, gamma, jpeg, vig = PROFILES[level]
    return dict(
        level=level,
        sigma=r.uniform(*blur),
        motion_px=int(r.integers(motion[0], motion[1] + 1)),
        scale=r.uniform(*scale),
        read_sd=r.uniform(*noise),
        exposure=r.uniform(*light),
        gain=(1 + r.uniform(-tint, tint, 3)).tolist(),
        gamma=r.uniform(*gamma),
        quality=int(r.integers(jpeg[0], jpeg[1] + 1)),
        vignette=r.uniform(0.04, vig),
    )


def degrade(rgb, spec, seed, stream, index):
    """Stable lens/lighting per stream. Fresh sensor noise and small exposure drift per frame."""
    if spec["level"] == "clean":
        return rgb
    rng = np.random.default_rng([seed, STREAMS.index(stream), index, 9317])
    h, w = rgb.shape[:2]
    a = cv2.GaussianBlur(rgb, (0, 0), spec["sigma"])
    length = spec["motion_px"]
    if length > 1:
        angle = rng.uniform(0, np.pi)
        radius = length // 2
        filt = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
        dx, dy = round(radius * np.cos(angle)), round(radius * np.sin(angle))
        cv2.line(filt, (radius - dx, radius - dy), (radius + dx, radius + dy), 1.0)
        a = cv2.filter2D(a, -1, filt / filt.sum())
    a = cv2.resize(
        a,
        (round(w * spec["scale"]), round(h * spec["scale"])),
        interpolation=cv2.INTER_AREA,
    )
    light = spec["exposure"] * rng.uniform(0.96, 1.04)
    lut = np.clip(
        255 * (np.arange(256)[:, None] / 255) ** spec["gamma"] * light * spec["gain"],
        0,
        255,
    ).astype("uint8")
    a = cv2.LUT(a, lut.reshape(256, 1, 3)).astype(np.float32)
    a *= 1 - spec["vignette"] * radial(*a.shape[:2])[:, :, None]
    a += rng.standard_normal(a.shape, dtype=np.float32) * spec["read_sd"]
    a = np.clip(a, 0, 255).astype(np.uint8)
    # OpenCV encodes BGR. Always return RGB to the controller.
    ok, packet = cv2.imencode(
        ".jpg",
        cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, spec["quality"]],
    )
    if not ok:
        raise RuntimeError("JPEG camera simulation failed")
    a = cv2.cvtColor(cv2.imdecode(packet, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


class Sensors:
    def __init__(self, level, seed):
        self.level = level
        self.seed = seed
        self.specs = {name: settings(level, seed, name) for name in STREAMS}
        self.counts = {name: 0 for name in STREAMS}

    def snap(self, frame, stream):
        i = self.counts[stream]
        self.counts[stream] += 1
        return degrade(frame, self.specs[stream], self.seed, stream, i)

    def record(self):
        return dict(
            profile=self.level, seed=self.seed, streams=self.specs, counts=self.counts
        )
