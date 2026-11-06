"""YOLO inference without PyTorch.

The Pi has 1 GB of RAM, so it never loads torch/ultralytics. Models are trained on a
laptop (see training/) and exported to ONNX or NCNN; this module does letterboxing,
runs the network and decodes the raw YOLOv8/YOLO11 head itself.

Raw head output is (1, 4 + num_classes, num_anchors): rows 0-3 are cx, cy, w, h in
letterboxed input pixels, the remaining rows are per-class scores (already sigmoid'd).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    label: str
    info: dict = field(default_factory=dict)  # detector-specific extras, e.g. range_m for the red circle

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def as_dict(self) -> dict:
        return {"box": [round(v, 1) for v in (self.x1, self.y1, self.x2, self.y2)],
                "score": round(self.score, 3), "class_id": self.class_id, "label": self.label, **self.info}


def letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to `size` (h, w) with grey, like Ultralytics."""
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (th - nh) // 2, (tw - nw) // 2
    out = np.full((th, tw, 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (left, top)


def decode(raw: np.ndarray, conf: float, iou: float, ratio: float, pad: tuple[int, int],
           orig_shape: tuple[int, int], max_det: int = 100) -> list[tuple]:
    """Raw head output -> [(x1, y1, x2, y2, score, cls)] in original-image pixels."""
    pred = raw.reshape(raw.shape[-2], raw.shape[-1]).T  # (anchors, 4 + nc)
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(cls)), cls]
    keep = scores >= conf
    if not keep.any():
        return []
    boxes, scores, cls = pred[keep, :4], scores[keep], cls[keep]

    # cx,cy,w,h -> x,y,w,h for NMS, class-aware so overlapping objects of different classes survive.
    xywh = boxes.copy()
    xywh[:, 0] -= xywh[:, 2] / 2
    xywh[:, 1] -= xywh[:, 3] / 2
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), cls.tolist(), conf, iou)
    idx = np.array(idx, dtype=int).reshape(-1)[:max_det]

    h, w = orig_shape
    out = []
    for i in idx:
        x, y, bw, bh = xywh[i]
        x1 = np.clip((x - pad[0]) / ratio, 0, w)
        y1 = np.clip((y - pad[1]) / ratio, 0, h)
        x2 = np.clip((x + bw - pad[0]) / ratio, 0, w)
        y2 = np.clip((y + bh - pad[1]) / ratio, 0, h)
        out.append((float(x1), float(y1), float(x2), float(y2), float(scores[i]), int(cls[i])))
    return out


class _OnnxBackend:
    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0]
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else None
        shape = self.input.shape  # [1, 3, H, W]; may be symbolic if exported dynamic
        imgsz = ast.literal_eval(meta["imgsz"]) if "imgsz" in meta else None
        self.imgsz = tuple(imgsz) if imgsz else (int(shape[2]), int(shape[3]))

    def __call__(self, blob):
        return self.sess.run(None, {self.input.name: blob})[0]


class _NcnnBackend:
    """Ultralytics NCNN export directory: model.ncnn.param, model.ncnn.bin, metadata.yaml."""

    def __init__(self, path: Path, threads: int):
        import ncnn
        import yaml

        self.ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = threads
        self.net.load_param(str(path / "model.ncnn.param"))
        self.net.load_model(str(path / "model.ncnn.bin"))
        meta = yaml.safe_load((path / "metadata.yaml").read_text())
        self.names = meta.get("names")
        self.imgsz = tuple(meta.get("imgsz", (640, 640)))

    def __call__(self, blob):
        ex = self.net.create_extractor()
        ex.input("in0", self.ncnn.Mat(blob[0]).clone())
        _, out = ex.extract("out0")
        return np.array(out)[None]


class YoloDetector:
    def __init__(self, model: str | Path, conf: float = 0.25, iou: float = 0.45,
                 threads: int = 4, classes: list[int] | None = None):
        path = Path(model)
        if path.is_dir() or path.name.endswith("_ncnn_model"):
            self.backend = _NcnnBackend(path, threads)
        elif path.suffix == ".onnx":
            self.backend = _OnnxBackend(path, threads)
        else:
            raise ValueError(f"unsupported model {model}: expected .onnx file or *_ncnn_model dir")
        self.path = path
        self.names = {int(k): v for k, v in (self.backend.names or {}).items()}
        self.imgsz = self.backend.imgsz
        self.conf, self.iou, self.classes = conf, iou, classes
        self.last_ms = 0.0

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        img, ratio, pad = letterbox(frame, self.imgsz)
        blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        raw = self.backend(blob)
        if self.names and raw.shape[-2] != 4 + len(self.names):
            # e.g. an end-to-end (NMS-free) export is (1, max_det, 6): decoding it as (4 + nc, anchors)
            # would produce garbage boxes without an error.
            raise RuntimeError(f"model output {raw.shape} is not (1, 4 + {len(self.names)} classes, anchors): "
                               "export a standard YOLOv8/YOLO11 head (see training/export.py)")
        dets = [
            Detection(*d[:5], d[5], self.names.get(d[5], str(d[5])))
            for d in decode(raw, self.conf, self.iou, ratio, pad, frame.shape[:2])
            if self.classes is None or d[5] in self.classes
        ]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets


def _color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def draw(frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
    for d in dets:
        c = _color(d.class_id)
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, c, 2)
        text = f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), c, -1)
        cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame
