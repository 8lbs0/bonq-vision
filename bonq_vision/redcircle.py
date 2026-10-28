"""Classical detector for the mission target: a large filled red circle among black decoy circles.

No neural net: colour rejects the black decoys outright, and shape tests reject red things that
are not a filled circle (vehicles, roofs, rings, squares). Runs in a few ms on the Pi at full
capture resolution, so small far-away targets are not lost to a 640 px resize.

Coarse to fine, because shape is unknowable when the target is only a few pixels wide:

  red_candidate  (class 1)  any compact red blob below `confirm_px` across -> "red over there, go look"
  red_circle     (class 0)  blob >= `confirm_px` that passes the shape tests -> the target

Blobs >= `confirm_px` that fail the shape tests are dropped: we are close enough to know it's not it.
Edge error (hull-fit, 70th pct) measured on synthetic scenes from 16 px up: circles <= 0.057, red
squares/bars >= 0.113; a real lid with fingers over ~25% of its rim: 0.038. Limit 0.08.

Shape tests per red blob:
  1. fit an ellipse (a circle seen off-nadir is an ellipse)
  2. edge error: how far contour points stray from that ellipse  -> rejects squares / irregular blobs
  3. fill: fraction of the ellipse that is red                   -> rejects rings and crescents
  4. axis ratio: minor / major                                   -> rejects long thin red things
  5. isolation: little other red just outside the blob           -> rejects fragments of big red things

With the target diameter and camera HFOV known, each detection also carries a slant-range estimate
and the bearing off the optical axis, for steering toward it. If altitude is known too (rangefinder /
FC, set `detector.altitude_m`), blobs whose size doesn't match the target at that height are dropped.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .detector import Detection

CONFIRMED, CANDIDATE = 0, 1


def _ellipse_residual(pts: np.ndarray, ell) -> np.ndarray:
    """|normalised radius - 1| of each point w.r.t. a cv2.fitEllipse result (0 = exactly on the rim)."""
    (cx, cy), (ax1, ax2), angle = ell
    p = pts - (cx, cy)
    t = math.radians(angle)
    u = p[:, 0] * math.cos(t) + p[:, 1] * math.sin(t)
    v = -p[:, 0] * math.sin(t) + p[:, 1] * math.cos(t)
    return np.abs(np.sqrt((u / max(ax1 / 2, 1e-6)) ** 2 + (v / max(ax2 / 2, 1e-6)) ** 2) - 1)


class RedCircleDetector:
    names = {CONFIRMED: "red_circle", CANDIDATE: "red_candidate"}
    imgsz = None
    path = "red-circle (classical)"

    def __init__(self, min_diameter_px: float = 4, confirm_px: float = 14, min_fill: float = 0.85,
                 max_edge_err: float = 0.08, min_axis_ratio: float = 0.4,
                 hue_range: tuple[int, int] = (-10, 5), s_min: int = 60, v_min: int = 50, a_min: int = 155,
                 diameter_m: float | None = 1.0, hfov_deg: float | None = None,
                 altitude_m: float | None = None, size_tol: float = 1.6, max_context_red: float = 0.5,
                 max_det: int = 5, refits: int = 2, split_margin: float = 12):
        self.min_diameter_px, self.confirm_px = min_diameter_px, confirm_px
        self.min_fill, self.max_edge_err, self.min_axis_ratio = min_fill, max_edge_err, min_axis_ratio
        self.hue_range, self.s_min, self.v_min, self.a_min = hue_range, s_min, v_min, a_min
        self.diameter_m, self.hfov_deg = diameter_m, hfov_deg
        self.altitude_m, self.size_tol, self.max_det = altitude_m, size_tol, max_det
        self.max_context_red, self.refits, self.split_margin = max_context_red, refits, split_margin
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_mask = None
        self.last_ms = 0.0

    # Colour test = Lab a* (red-green axis) AND a hue window. Measured on 475 labelled webcam frames:
    # a* >= 155 keeps 99% of target pixels and 0.003% of everything else (skin, couch, clothing);
    # the old HSV rule S >= 140 kept only 50% of the target, so the blob came out ragged and failed
    # the shape tests. S >= 60 stays only as a guard against grey pixels.
    def mask(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # OpenCV hue is 0-179 and red wraps around 0, so threshold both ends. The window is lopsided:
        # brown/orange dirt sits at +6..+10 (synthetic eval: it merged into the target and broke its
        # shape), while real red plastic under the webcam leans magenta (-9..-1).
        neg, pos = self.hue_range
        lo = cv2.inRange(hsv, (0, self.s_min, self.v_min), (pos, 255, 255))
        hi = cv2.inRange(hsv, (180 + neg, self.s_min, self.v_min), (179, 255, 255))
        a = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 1]
        m = (lo | hi) & cv2.inRange(a, self.a_min, 255)
        if self.split_margin:
            m = self._split_by_redness(m, a)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel_open)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel_close)

    def _split_by_redness(self, m: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Warm light can push skin over a_min, so the hand holding the target joins its blob. Skin
        (a* ~157-165 in both recorded sessions) is still clearly less red than the target (median
        173-187), so if a blob's a* values form two groups whose means differ by >= split_margin
        (Otsu), keep only the redder group."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < 60:
                continue
            x, y, w, h = stats[k, :4]
            sel = labels[y:y + h, x:x + w] == k
            vals = a[y:y + h, x:x + w][sel]
            t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            hi_vals, lo_vals = vals[vals > t], vals[vals <= t]
            if (len(hi_vals) >= 0.25 * len(vals) and len(lo_vals)
                    and hi_vals.mean() - lo_vals.mean() >= self.split_margin):
                # Keep the redder group plus a 2 px margin: every target's own soft rim reads less red
                # (blends with the background), and trimming it would shrink small targets.
                core = (sel & (a[y:y + h, x:x + w] > t)).astype(np.uint8)
                keep = cv2.dilate(core, self._kernel_close) > 0
                m[y:y + h, x:x + w][sel & ~keep] = 0
        return m

    def _isolated(self, mask, contour, cx, cy, major) -> bool:
        """False if a thin ring just outside the blob holds as much red as the blob itself: it is a
        fragment of something bigger split by print, glare or seams (a red box with white line art),
        not the target. The ring is at most 10 px wide, so separate red objects nearby don't count."""
        h, w = mask.shape
        reach = major / 2 + min(max(6.0, 0.25 * major), 10.0)
        x0, y0 = max(int(cx - reach), 0), max(int(cy - reach), 0)
        x1, y1 = min(int(cx + reach) + 1, w), min(int(cy + reach) + 1, h)
        own = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(own, [contour - (x0, y0)], -1, 255, -1)
        win = mask[y0:y1, x0:x1]
        other = np.count_nonzero(win & ~own)
        return other <= self.max_context_red * max(np.count_nonzero(own), 1)

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        mask = self.mask(frame)
        self.last_mask = mask
        h, w = frame.shape[:2]
        f_px = (w / 2) / math.tan(math.radians(self.hfov_deg) / 2) if self.hfov_deg else None
        expected_px = (f_px * self.diameter_m / self.altitude_m
                       if f_px and self.diameter_m and self.altitude_m else None)
        min_area = math.pi * (self.min_diameter_px / 2) ** 2 * 0.7

        dets = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) < 5 or cv2.contourArea(c) < min_area:
                continue
            # Fit to the convex hull: notches (fingers, glare, a strap across the target) pull a
            # direct fit inward, while the hull keeps the true rim.
            hull = cv2.convexHull(c)
            pts_all = c.reshape(-1, 2).astype(np.float32)
            ell = cv2.fitEllipse(hull if len(hull) >= 5 else c)
            # Robust refit: drop the worst-fitting 30% of rim points (finger bumps, notches, a lid's
            # side wall) and fit again, twice. Squares stay squares: their corners are 30%+ of the rim.
            for _ in range(self.refits):
                res = _ellipse_residual(pts_all, ell)
                keep = pts_all[res <= np.percentile(res, 70)]
                if len(keep) >= 5:
                    ell = cv2.fitEllipse(keep)
            (cx, cy), (ax1, ax2), angle = ell
            major, minor = max(ax1, ax2), min(ax1, ax2)
            if minor / major < self.min_axis_ratio:
                continue
            # major axis is the true diameter even when the circle is viewed obliquely
            if expected_px and not (expected_px / self.size_tol <= major <= expected_px * self.size_tol):
                continue
            if not self._isolated(mask, c, cx, cy, major):
                continue

            # Edge error: normalised radius of each contour point in the ellipse's frame should be 1.
            # 70th percentile, so up to ~30% of the rim can be occluded without failing.
            edge_err = float(np.percentile(_ellipse_residual(pts_all, ell), 70))

            # Fill: red fraction inside the fitted ellipse, measured in a local ROI.
            x0, y0 = max(int(cx - major / 2) - 2, 0), max(int(cy - major / 2) - 2, 0)
            x1, y1 = min(int(cx + major / 2) + 3, w), min(int(cy + major / 2) + 3, h)
            ell_mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.ellipse(ell_mask, ((cx - x0, cy - y0), (ax1, ax2), angle), 255, -1)
            inside = ell_mask > 0
            fill = float((mask[y0:y1, x0:x1][inside] > 0).mean()) if inside.any() else 0.0

            shape_ok = edge_err <= self.max_edge_err and fill >= self.min_fill
            # Tier by the blob's full extent: the trimmed refit runs ~1 px small on tiny blobs, which
            # would demote a just-big-enough target to a candidate.
            _, _, bw, bh = cv2.boundingRect(c)
            if max(bw, bh, major) >= self.confirm_px:
                if not shape_ok:
                    continue  # big enough to judge, and it's not a filled circle
                cls, score = CONFIRMED, fill * (1 - edge_err) * (minor / major) ** 0.25
            else:
                # too small to judge shape: report it, ranked below anything confirmed
                cls, score = CANDIDATE, 0.5 * fill

            info = {"diameter_px": round(major, 1), "axis_ratio": round(minor / major, 2),
                    "fill": round(fill, 2), "edge_err": round(edge_err, 3)}
            if f_px:
                info["bearing_deg"] = [round(math.degrees(math.atan((cx - w / 2) / f_px)), 2),
                                       round(math.degrees(math.atan((cy - h / 2) / f_px)), 2)]
                if self.diameter_m:
                    info["range_m"] = round(f_px * self.diameter_m / major, 1)
            # axis-aligned bounding box of the rotated ellipse (tight box -> honest IoU when tilted)
            a, b, t = ax1 / 2, ax2 / 2, math.radians(angle)
            hw = math.sqrt((a * math.cos(t)) ** 2 + (b * math.sin(t)) ** 2)
            hh = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2)
            dets.append(Detection(cx - hw, cy - hh, cx + hw, cy + hh, score, cls, self.names[cls], info))

        dets.sort(key=lambda d: (d.class_id, -d.score))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets[: self.max_det]
