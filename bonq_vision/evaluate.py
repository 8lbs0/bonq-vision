"""Detection metrics against a labelled set: IoU, precision/recall, AP / mAP (COCO-style).

    bonq-vision eval --data data/synth_eval -m red --hfov 102
    bonq-vision eval --data data/real_lid -m red              # real frames labelled in YOLO format

Dataset = YOLO layout: images/*.jpg and labels/*.txt ("class cx cy w h", normalised). Roboflow,
CVAT and Label Studio all export this. An optional meta.json (written by bonq_vision.synth) adds
per-image altitude / target size so results can be broken down by range.

Definitions (same as COCO / Ultralytics, single class "red_circle"):
  IoU         area(pred ∩ gt) / area(pred ∪ gt) for axis-aligned boxes
  match       predictions sorted by score, each greedily takes the unmatched GT with the highest
              IoU >= threshold; anything else is a false positive
  AP@t        area under the precision-recall curve at IoU threshold t, 101-point interpolation
  mAP@0.5     AP at IoU 0.5 (with one class, mAP = AP)
  mAP@.5:.95  mean AP over IoU 0.50, 0.55, ..., 0.95
  mean IoU    average IoU of true positives at IoU >= 0.5
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
SIZE_BINS = [(0, 8), (8, 14), (14, 25), (25, 50), (50, 1e9)]  # target diameter in px


@dataclass
class Sample:
    name: str
    image: Path
    gt: np.ndarray       # (n, 4) x1 y1 x2 y2 px
    meta: dict


def load_yolo(root: str | Path, class_id: int = 0) -> list[Sample]:
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
    samples = []
    for img in sorted((root / "images").glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        h, w = cv2.imread(str(img), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
        h, w = h * 2, w * 2
        lab = root / "labels" / f"{img.stem}.txt"
        boxes = []
        if lab.exists():
            for line in lab.read_text().split("\n"):
                p = line.split()
                if len(p) == 5 and int(p[0]) == class_id:
                    cx, cy, bw, bh = (float(v) for v in p[1:])
                    boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        samples.append(Sample(img.stem, img, np.array(boxes, np.float64).reshape(-1, 4), meta.get(img.stem, {})))
    return samples


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n,4) x (m,4) -> (n,m) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, thr: float):
    """Greedy COCO matching. Returns (tp flags per prediction, IoU of each match or 0)."""
    order = np.argsort(-scores, kind="stable")
    ious = iou_matrix(pred, gt)
    taken = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred), bool)
    tp_iou = np.zeros(len(pred))
    for i in order:
        if len(gt) == 0:
            break
        cand = np.where(~taken, ious[i], -1)
        j = int(cand.argmax())
        if cand[j] >= thr:
            taken[j], tp[i], tp_iou[i] = True, True, ious[i, j]
    return tp, tp_iou


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tps = np.cumsum(tp[order])
    fps = np.cumsum(~tp[order])
    recall = tps / n_gt
    precision = tps / np.maximum(tps + fps, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # monotone envelope
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(recall, r, side="left")
        ap += precision[k] if k < len(precision) else 0.0
    return ap / 101


def run_detector(detector, samples: list[Sample], keep=None):
    """Run once, cache predictions: list of (boxes (n,4), scores (n,), class_ids (n,))."""
    preds, times = [], []
    for s in samples:
        img = cv2.imread(str(s.image))
        t0 = time.perf_counter()
        dets = detector(img)
        times.append((time.perf_counter() - t0) * 1000)
        preds.append((np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], np.float64).reshape(-1, 4),
                      np.array([d.score for d in dets], np.float64),
                      np.array([d.class_id for d in dets], int)))
    return preds, float(np.mean(times)) if times else 0.0


def score(samples: list[Sample], preds, keep_classes=None, subset=None) -> dict:
    """Metrics over `subset` (indices) using predictions whose class is in `keep_classes`."""
    idx = range(len(samples)) if subset is None else subset
    all_scores = {t: [] for t in IOU_THRESHOLDS}
    all_tp = {t: [] for t in IOU_THRESHOLDS}
    n_gt, n_img, n_neg, fp_neg, ious = 0, 0, 0, 0, []
    for i in idx:
        s = samples[i]
        boxes, sc, cls = preds[i]
        if keep_classes is not None:
            m = np.isin(cls, keep_classes)
            boxes, sc = boxes[m], sc[m]
        n_gt += len(s.gt)
        n_img += 1
        if len(s.gt) == 0:
            n_neg += 1
            fp_neg += len(boxes)
        for t in IOU_THRESHOLDS:
            tp, tp_iou = match(boxes, sc, s.gt, t)
            all_scores[t].append(sc)
            all_tp[t].append(tp)
            if t == 0.5:
                ious.extend(tp_iou[tp].tolist())
    ap = {t: average_precision(np.concatenate(all_scores[t]) if all_scores[t] else np.zeros(0),
                               np.concatenate(all_tp[t]) if all_tp[t] else np.zeros(0, bool), n_gt)
          for t in IOU_THRESHOLDS}
    tp50 = int(sum(t.sum() for t in all_tp[0.5]))
    n_pred = int(sum(len(x) for x in all_scores[0.5]))
    return {
        "images": n_img, "targets": n_gt, "predictions": n_pred,
        "precision": tp50 / n_pred if n_pred else float("nan"),
        "recall": tp50 / n_gt if n_gt else float("nan"),
        "mAP50": ap[0.5], "mAP50_95": float(np.nanmean(list(ap.values()))) if n_gt else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "neg_images": n_neg, "fp_per_neg_image": fp_neg / n_neg if n_neg else float("nan"),
    }


def evaluate(detector, samples: list[Sample], rows: dict[str, list[int] | None]) -> dict:
    """rows: name -> predicted class ids that count (None = all). Adds per-size breakdown when meta exists."""
    preds, ms = run_detector(detector, samples)
    out = {"mean_ms_per_image": ms, "overall": {k: score(samples, preds, v) for k, v in rows.items()},
           "_curves": {k: curves(samples, preds, v) for k, v in rows.items()}}
    if any(s.meta.get("target_px") for s in samples):
        out["by_size"] = {}
        for lo, hi in SIZE_BINS:
            sub = [i for i, s in enumerate(samples) if s.meta.get("target_px") and lo <= s.meta["target_px"] < hi]
            if sub:
                label = f"{lo}-{hi if hi < 1e9 else 'inf'} px"
                out["by_size"][label] = {k: score(samples, preds, v, sub) for k, v in rows.items()}
    # Every boolean meta flag (occluded, backlit, edge_on, ...) gets its own subset; "clean" = images
    # with no flag set, plus the target-free images (so false positives still count there).
    tags = sorted({k for s in samples for k, v in s.meta.items() if v is True and k not in ("negative", "hand_labelled")})
    if tags:
        out["by_tag"] = {}
        for t in tags:
            sub = [i for i, s in enumerate(samples) if s.meta.get(t) is True]
            out["by_tag"][t] = {k: score(samples, preds, v, sub) for k, v in rows.items()}
        clean = [i for i, s in enumerate(samples) if not any(s.meta.get(t) is True for t in tags)]
        out["by_tag"]["clean (no tags)"] = {k: score(samples, preds, v, clean) for k, v in rows.items()}
    return out


def curves(samples: list[Sample], preds, keep_classes=None) -> dict:
    """Data behind the standard plots: PR curve and F1-vs-confidence at IoU 0.5, AP per IoU
    threshold, IoU of each true positive, and confusion counts (target vs background)."""
    n_gt = sum(len(s.gt) for s in samples)
    ap_by_iou, scores, tps, ious = {}, None, None, []
    for t in IOU_THRESHOLDS:
        s_t, tp_t = [], []
        for s, (boxes, sc, cls) in zip(samples, preds):
            if keep_classes is not None:
                m = np.isin(cls, keep_classes)
                boxes, sc = boxes[m], sc[m]
            tp, tp_iou = match(boxes, sc, s.gt, t)
            s_t.append(sc)
            tp_t.append(tp)
            if t == 0.5:
                ious.extend(tp_iou[tp].tolist())
        s_t, tp_t = np.concatenate(s_t), np.concatenate(tp_t).astype(bool)
        ap_by_iou[float(t)] = average_precision(s_t, tp_t, n_gt)
        if t == 0.5:
            scores, tps = s_t, tp_t
    order = np.argsort(-scores, kind="stable")
    sc_sorted, tp_sorted = scores[order], tps[order]
    ctp, cfp = np.cumsum(tp_sorted), np.cumsum(~tp_sorted)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    n_tp = int(tps.sum())
    return {"pr": (recall, precision), "f1_conf": (sc_sorted, f1), "ap_by_iou": ap_by_iou,
            "tp_iou": np.array(ious), "confusion": {"tp": n_tp, "fn": n_gt - n_tp, "fp": int((~tps).sum())}}


def _f(x, pct=False):
    if x != x:  # nan
        return "  -  "
    return f"{x * 100:5.1f}%" if pct else f"{x:.3f}"


def report(res: dict) -> str:
    lines = [f"mean detector time {res['mean_ms_per_image']:.1f} ms/image", ""]
    hdr = f"{'':38s} {'imgs':>5s} {'tgts':>5s} {'P':>6s} {'R':>6s} {'mAP50':>6s} {'mAP50-95':>8s} {'mIoU':>6s} {'FP/neg':>7s}"

    def row(name, m):
        return (f"{name:38s} {m['images']:5d} {m['targets']:5d} {_f(m['precision'], True):>6s} "
                f"{_f(m['recall'], True):>6s} {_f(m['mAP50']):>6s} {_f(m['mAP50_95']):>8s} "
                f"{_f(m['mean_iou']):>6s} {_f(m['fp_per_neg_image']):>7s}")

    lines += [hdr]
    for k, m in res["overall"].items():
        lines.append(row(k, m))
    if "by_size" in res:
        lines += ["", "by target diameter in image (102 deg HFOV, 1280 px: 52 px = 10 m, 14 px = 37 m, 8 px = 65 m)", hdr]
        for size, rows in res["by_size"].items():
            for k, m in rows.items():
                lines.append(row(f"{size:>11s} {k}", m))
    if "by_tag" in res:
        lines += ["", "by condition tag", hdr]
        for tag, rows in res["by_tag"].items():
            for k, m in rows.items():
                lines.append(row(f"{tag[:14]:>14s} {k}", m))
    return "\n".join(lines)
