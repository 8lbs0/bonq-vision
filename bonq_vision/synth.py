"""Synthetic top-down test scenes: grass/dirt background, the red target circle, black decoy
circles and red distractors that must NOT be detected (square, ring, long rectangle).

    python -m bonq_vision.synth -o data/scene.jpg --altitude 30 --hfov 102          # one scene
    python -m bonq_vision.synth --dataset data/synth_eval --n 600                     # labelled set

A dataset is written in YOLO format (images/*.jpg + labels/*.txt, class 0 = red_circle) plus
meta.json with each image's altitude / target size / tilt / occlusion, so `bonq-vision eval` can
score mAP and IoU and break results down by range. Synthetic numbers are an upper bound: label
real flight frames in the same format before quoting them as field performance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

RED = (30, 30, 200)      # BGR, a slightly dull red like a painted tarp
BLACK = (20, 20, 20)


def background(h: int, w: int, rng: np.random.Generator, tint=(60, 110, 80)) -> np.ndarray:
    """Low-frequency grass/dirt texture with pixel noise."""
    base = np.zeros((h, w, 3), np.float32)
    for scale, amp in ((64, 40), (16, 20), (4, 10)):
        n = rng.normal(0, 1, (h // scale + 2, w // scale + 2, 1)).astype(np.float32)
        base += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None] * amp
    img = np.array(tint, np.float32) + base * np.array([0.6, 1.0, 0.8], np.float32) + rng.normal(0, 6, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def scene(w: int = 1280, h: int = 720, target_px: float = 60, tilt: float = 1.0, seed: int = 0,
          decoys: int = 6, distractors: bool = True, target: bool = True, occlude: bool = False,
          tint=(60, 110, 80)) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Return (image, target_centre or None). `tilt` < 1 squashes circles vertically (oblique view).
    `occlude` lays finger-like bars over ~20-25% of the target's rim."""
    rng = np.random.default_rng(seed)
    img = background(h, w, rng, tint)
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

    centre = None
    if target:
        centre = place(r * 1.1)
        if centre is None:
            raise RuntimeError("target does not fit in the frame")
        circle(centre, r, RED)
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
    if occlude and centre is not None:
        bw = max(2, int(r * 0.2))
        for k in range(3):
            x = int(centre[0] + r * 0.1 + k * bw * 1.5)
            cv2.rectangle(img, (x, int(centre[1] - r * tilt - 10)), (x + bw, int(centre[1] - r * tilt * 0.55)),
                          (150, 170, 200), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)  # lens softness
    return img, (None if centre is None else (float(centre[0]), float(centre[1])))


def photometric(img: np.ndarray, rng: np.random.Generator, sat=(0.75, 1.1), val=(0.6, 1.3),
                noise=(2, 8)) -> np.ndarray:
    """Lighting/haze jitter: scale saturation and brightness, add sensor noise."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(*sat)
    hsv[..., 2] *= rng.uniform(*val)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    out += rng.normal(0, rng.uniform(*noise), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def target_px_at(altitude_m: float, hfov_deg: float, width_px: int, diameter_m: float = 1.0) -> float:
    return diameter_m * (width_px / 2) / (altitude_m * math.tan(math.radians(hfov_deg) / 2))


def make_dataset(out: str | Path, n: int = 600, seed: int = 0, width: int = 1280, height: int = 720,
                 hfov: float = 102, diameter: float = 1.0, altitude=(8, 90), tilt=(0.6, 1.0),
                 p_occlude: float = 0.2, p_negative: float = 0.15) -> Path:
    """Randomised labelled set. Altitude is drawn uniformly in 1/altitude (i.e. uniform target size
    in pixels) so near and far targets are equally represented."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tints = [(60, 110, 80), (50, 95, 70), (70, 120, 110), (60, 100, 120)]  # grass ... dry dirt (BGR)
    meta = {}
    for i in range(n):
        alt = 1 / rng.uniform(1 / altitude[1], 1 / altitude[0])
        px = target_px_at(alt, hfov, width, diameter)
        t = float(rng.uniform(*tilt))
        has_target = rng.random() >= p_negative
        occ = bool(has_target and rng.random() < p_occlude)
        img, c = scene(width, height, px, t, seed=seed * 100000 + i, target=has_target, occlude=occ,
                       tint=tints[int(rng.integers(len(tints)))])
        img = photometric(img, rng)
        name = f"{i:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(out / "labels" / f"{name}.txt", "w") as f:
            if c is not None:
                # the drawn ellipse uses int() axes, so label with exactly what was rendered
                bw, bh = 2 * max(1, int(px / 2)), 2 * max(1, int(px / 2 * t))
                f.write(f"0 {c[0] / width:.6f} {c[1] / height:.6f} {bw / width:.6f} {bh / height:.6f}\n")
        meta[name] = {"altitude_m": round(alt, 1), "target_px": round(px, 1) if has_target else None,
                      "tilt": round(t, 2), "occluded": occ, "negative": not has_target}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images\nval: images\nnames:\n  0: red_circle\n")
    return out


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
    ap.add_argument("--dataset", help="write a labelled YOLO-format dataset to this directory instead")
    ap.add_argument("--n", type=int, default=600, help="dataset size")
    a = ap.parse_args()
    if a.dataset:
        d = make_dataset(a.dataset, a.n, a.seed, a.width, a.height, a.hfov, a.diameter)
        print(f"{a.n} images -> {d}")
    else:
        px = target_px_at(a.altitude, a.hfov, a.width, a.diameter)
        img, c = scene(a.width, a.height, px, a.tilt, a.seed)
        if not cv2.imwrite(a.output, img):
            raise SystemExit(f"could not write {a.output} (does its directory exist?)")
        print(f"{a.output}: target {px:.1f} px at {a.altitude} m, centre ({c[0]:.0f}, {c[1]:.0f})")
