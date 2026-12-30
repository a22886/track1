"""Typography, original synthetic soundtrack and 1080p encoding for the demo."""

import os
from fractions import Fraction
from pathlib import Path
from functools import lru_cache
import av
import numpy as np
from PIL import ImageFont

FONT = Path(os.environ.get("TRACK1_FONTS", "C:/Windows/Fonts"))


KEYS = "RGBYPC"

NAME = dict(zip(KEYS, ("红", "绿", "蓝", "黄", "紫", "青")))

ARM = ("左臂", "右臂")

W, H = 1920, 1080

FPS = 30

RATE = 48000


@lru_cache(None)
def face(size, weight):
    f = ImageFont.truetype(str(FONT / "NotoSansSC-VF.ttf"), size)
    f.set_variation_by_axes([weight])
    return f


def soundtrack(seconds, chimes):
    """Original synthesized mallets, soft bass and percussive ticks."""
    size = round(seconds * RATE)
    buf = np.zeros((2, size), np.float32)
    rng = np.random.default_rng(311)

    def note(start, midi, length, vol, pan=0, kind="keys"):
        k = int(RATE * start)
        end = min(size, k + int(RATE * length))
        if end <= k:
            return
        t = np.arange(end - k) / RATE
        phase = t * 2 * np.pi * 440 * 2 ** ((midi - 69) / 12)
        if kind == "keys":
            sig = (
                np.sin(phase + 0.22 * np.exp(-t * 5) * np.sin(phase * 2))
                + 0.17 * np.sin(phase * 2.001)
                + 0.055 * np.sin(phase * 3.99)
            )
            sig *= np.exp(-t * 3.7 / length) * (1 - np.exp(-t * 110))
        elif kind == "pad":
            sig = (np.sin(phase) + 0.45 * np.sin(phase * 1.003)) * np.sin(
                np.pi * t / length
            ) ** 2
        elif kind == "kick":
            sig = (
                np.sin(2 * np.pi * (52 * t + 1.85 * (1 - np.exp(-t * 41))))
                * np.exp(-t * 17)
                * (1 - np.exp(-t * 240))
            )
        else:
            sig = (
                np.diff(rng.normal(0, 1, len(t) + 1))
                * np.exp(-50 * t)
                * (1 - np.exp(-t * 1000))
            )
        sig *= vol * np.minimum(1.0, (length - t) * 100)
        buf[:, k:end] += np.stack(((1 - pan) * sig, (1 + pan) * sig))

    beat = 0.585
    chords = [
        (38, [57, 61, 64, 66]),
        (35, [54, 57, 62, 66]),
        (31, [55, 59, 62, 69]),
        (33, [57, 59, 64, 66]),
    ]
    for bar in range(int(seconds / (beat * 4)) + 1):
        s = bar * 4 * beat
        low, chord = chords[bar % 4]
        for j, m in enumerate(chord):
            note(s, m, 4.8 * beat, 0.033, (j - 1.5) * 0.23, "pad")
        note(s, low, 2.8 * beat, 0.126)
        if s > 2 and s < seconds - 3:
            note(s + beat * 2.5, low + 12, 1.12 * beat, 0.061)
            for step in (0, 2):
                note(s + beat * step, 0, 0.36, 0.138, 0, "kick")
            for step in [0.5, 1.5, 2.5, 3.5]:
                note(s + beat * step, 0, 0.15, 0.013, (-1) ** int(step) * 0.28, "tick")
        for i, j in enumerate(([1, 2, 0, 3, 1, 2], [0, 3, 2, 1, 2, 0])[bar % 2]):
            if i == 4 and bar % 3:
                continue
            note(
                s + beat * [0, 0.75, 1.5, 2, 2.75, 3.5][i],
                chord[j] + 12,
                1.03,
                0.066 if i in (0, 3) else 0.038,
                0.26 * (-1) ** i,
            )
    for i, t in enumerate(chimes):
        note(t, [81, 78, 76, 74][i % 4], 0.40, 0.047, 0.08)
    for k in (62, 69, 74, 78):
        note(seconds - 3 + (k - 62) * 0.011, k, 2.65, 0.075)
    buf[:, int(RATE * 0.16) :] += 0.14 * buf[::-1, : -int(RATE * 0.16)].copy()
    fade = np.minimum(
        np.minimum(
            np.arange(size) / (RATE * 0.3), np.arange(size)[::-1] / (RATE * 1.5)
        ),
        1.0,
    )
    return (buf * fade * 0.74 / max(np.abs(buf).max(), 0.001)).astype(np.float32)


def encode(output, count, sound, frames):
    sink = av.open(str(output), "w", options={"movflags": "+faststart"})
    video = sink.add_stream("libx264", rate=FPS)
    video.width = W
    video.height = H
    video.pix_fmt = "yuv420p"
    video.options = {"crf": "17", "preset": "veryfast", "threads": "4", "g": "60"}
    if sound is not None:
        audio = sink.add_stream("aac", rate=RATE)
        audio.layout = "stereo"
        audio.bit_rate = 160000
    cursor = 0

    def send(img):
        nonlocal cursor
        frame = av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")
        frame.pts = cursor
        frame.time_base = Fraction(1, FPS)
        for packet in video.encode(frame):
            sink.mux(packet)
        if sound is not None:
            start = cursor * (RATE // FPS)
            part = np.ascontiguousarray(sound[:, start : start + RATE // FPS])
            af = av.AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
            af.sample_rate = RATE
            af.pts = start
            af.time_base = Fraction(1, RATE)
            for packet in audio.encode(af):
                sink.mux(packet)
        cursor += 1

    for img in frames:
        send(img)
    assert cursor == count
    for packet in video.encode():
        sink.mux(packet)
    if sound is not None:
        for packet in audio.encode():
            sink.mux(packet)
    sink.close()
