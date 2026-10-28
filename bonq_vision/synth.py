"""Synthetic top-down test scenes: grass/dirt background, the red target circle, black decoy
circles and red distractors that must NOT be detected (square, ring, long rectangle).

    python -m bonq_vision.synth -o data/scene.jpg --altitude 30 --hfov 102

Ground-truth target centre is printed, so the red-circle detector can be checked without a field.
"""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np

RED = (30, 30, 200)      # BGR, a slightly dull red like a painted tarp
BLACK = (20, 20, 20)


def background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Low-frequency grass/dirt texture with pixel noise."""
    base = np.zeros((h, w, 3), np.float32)
    for scale, amp in ((64, 40), (16, 20), (4, 10)):
        n = rng.normal(0, 1, (h // scale + 2, w // scale + 2, 1)).astype(np.float32)
        base += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None] * amp
    grass = np.array([60, 110, 80], np.float32)  # BGR
    img = grass + base * np.array([0.6, 1.0, 0.8], np.float32) + rng.normal(0, 6, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def scene(w: int = 1280, h: int = 720, target_px: float = 60, tilt: float = 1.0, seed: int = 0,
          decoys: int = 6, distractors: bool = True) -> tuple[np.ndarray, tuple[float, float]]:
    """Return (image, target_centre). `tilt` < 1 squashes circles vertically (oblique view)."""
    rng = np.random.default_rng(seed)
    img = background(h, w, rng)
    r = target_px / 2
    taken: list[tuple[float, float, float]] = []

    def place(rad: float) -> tuple[int, int] | None:
        for _ in range(500):
            x, y = rng.uniform(rad + 10, w - rad - 10), rng.uniform(rad + 10, h - rad - 10)
            if all(math.hypot(x - a, y - b) > rad + c + 15 for a, b, c in taken):
                taken.append((x, y, rad))
                return int(x), int(y)
        return None

    def circle(c, rad, color):
        if c is None:  # no room left: skip this decoy
            return
        cv2.ellipse(img, c, (max(1, int(rad)), max(1, int(rad * tilt))), 0, 0, 360, color, -1, cv2.LINE_AA)

    target = place(r * 1.1)
    if target is None:
        raise RuntimeError("target does not fit in the frame")
    circle(target, r, RED)
    for _ in range(decoys):
        circle(place(r * 1.1), r * rng.uniform(0.8, 1.2), BLACK)
    if distractors:
        s = int(r * 1.6)
        if p := place(s * 0.8):                                                                   # red square
            cv2.rectangle(img, (p[0] - s // 2, p[1] - s // 2), (p[0] + s // 2, p[1] + s // 2), RED, -1)
        if p := place(r * 1.1):                                                                   # red ring
            cv2.circle(img, p, int(r), RED, max(2, int(r * 0.35)), cv2.LINE_AA)
        if p := place(r * 1.6):                                                                   # red "car"
            cv2.rectangle(img, (p[0] - int(r * 1.5), p[1] - int(r * 0.4)),
                          (p[0] + int(r * 1.5), p[1] + int(r * 0.4)), RED, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)  # lens softness
    return img, (float(target[0]), float(target[1]))


def target_px_at(altitude_m: float, hfov_deg: float, width_px: int, diameter_m: float = 1.0) -> float:
    return diameter_m * (width_px / 2) / (altitude_m * math.tan(math.radians(hfov_deg) / 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default="scene.jpg")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--altitude", type=float, default=20, help="m above the target (sets its pixel size)")
    ap.add_argument("--hfov", type=float, default=102)
    ap.add_argument("--diameter", type=float, default=1.0)
    ap.add_argument("--tilt", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    px = target_px_at(a.altitude, a.hfov, a.width, a.diameter)
    img, c = scene(a.width, a.height, px, a.tilt, a.seed)
    cv2.imwrite(a.output, img)
    print(f"{a.output}: target {px:.1f} px at {a.altitude} m, centre ({c[0]:.0f}, {c[1]:.0f})")
