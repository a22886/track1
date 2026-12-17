"""Recover camera alignment from the two light/dark grid axes in RGB. No simulator calls."""

import cv2
import numpy as np

W, H = 640, 480


def ink(gray):
    # The high-intensity reference uses the white work surface, not the blocks.
    scale = max(50.0, float(np.percentile(gray[::5, ::5], 82)))
    return np.clip((0.68 - gray.astype("f") / scale) * 2.6, 0.0, 1.0), scale


def thumbnail(x, factor):
    return cv2.resize(x, (W // factor, H // factor), interpolation=cv2.INTER_AREA)


def project(matrix, points):
    return cv2.perspectiveTransform(np.asarray(points, "f").reshape(1, -1, 2), matrix)[
        0
    ]


def coarse(template, image):
    # Search over angle and scale before optimizing subpixel alignment. Only
    # the central area, where both grid axes are visible, votes for the shift.
    t = thumbnail(template, 5)
    m = thumbnail(image, 5)
    padded = cv2.copyMakeBorder(m, 20, 20, 22, 22, cv2.BORDER_CONSTANT, value=0)
    best = -1
    for angle in (-5.0, -2.5, 0.0, 2.5, 5.0):
        for ratio in (0.965, 1.0, 1.035):
            affine = cv2.getRotationMatrix2D((64, 48), angle, ratio)
            patch = cv2.warpAffine(t, affine, (128, 96))[8:78, 25:109]
            corr = cv2.matchTemplate(padded, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(corr[10:47, 29:66])
            if score > best:
                affine[:, 2] += [x + 29 - 25 - 22, y + 10 - 8 - 20]
                affine[:, 2] *= 5
                transform = np.vstack([affine, [0.0, 0.0, 1.0]])
                best = score
    return transform, best


def register(template, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    t, white_ref = ink(template)
    x, white = ink(gray)
    # Remove red and green payloads from the alignment objective.
    rgb = frame.astype(np.int16)
    chroma = rgb.max(2) - rgb.min(2)
    x[chroma > 36] = 0
    transform, score = coarse(t, x)
    if score < 0.35:
        raise ValueError("Table grid unavailable")
    for factor, blur, steps in ((4, 5, 25), (2, 3, 15)):
        scale = np.diag([factor, factor, 1.0])
        init = np.linalg.inv(scale) @ transform @ scale
        a, b = thumbnail(t, factor), thumbnail(x, factor)
        try:
            rho, refined = cv2.findTransformECC(
                a,
                b,
                init.astype("f"),
                cv2.MOTION_HOMOGRAPHY,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, steps, 1.0e-6),
                None,
                blur,
            )
        except cv2.error as exc:
            raise ValueError("Grid registration failed") from exc
        transform = scale @ refined @ np.linalg.inv(scale)
    corners = [[0, 0], [640, 0], [640, 480], [0, 480]]
    displacement = np.linalg.norm(project(transform, corners) - corners, axis=1)
    if not np.isfinite(displacement).all() or displacement.max() > 200 or rho < 0.52:
        raise ValueError("Unreliable grid geometry")
    if displacement.max() < 1.2:
        transform = np.eye(3)
    return transform, float(np.clip(white_ref / white, 0.63, 1.65)), float(rho)


def rectify(image, warp, brightness):
    out = cv2.warpPerspective(
        image,
        warp,
        (W, H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(195, 195, 195),
    )
    if abs(brightness - 1) > 0.04:
        out = cv2.convertScaleAbs(out, alpha=brightness)
    return out
