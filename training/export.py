"""Export YOLO weights to the formats the Pi runs (ONNX + NCNN).

    python training/export.py yolo11n.pt                       # stock COCO model
    python training/export.py training/runs/visdrone-yolo11n/weights/best.pt --name visdrone-yolo11n

Output lands in training/runs/<name>/export/, ready to scp into ~/bonq-vision/models/ on the Pi.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

RUNS = Path(__file__).resolve().parent / "runs"


def export(weights: str, name: str, imgsz: int = 640, formats=("onnx", "ncnn")) -> Path:
    out = RUNS / name / "export"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    for fmt in formats:
        # batch 1, static shape, no NMS in-graph: bonq_vision.detector decodes the raw head itself.
        produced = Path(model.export(format=fmt, imgsz=imgsz, simplify=True) if fmt == "onnx"
                        else model.export(format=fmt, imgsz=imgsz))
        dest = out / (f"{name}.onnx" if fmt == "onnx" else f"{name}_ncnn_model")
        if dest.exists():
            shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
        shutil.move(str(produced), dest)
        print(f"-> {dest}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--name", help="defaults to the weights file stem")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--formats", nargs="+", default=["onnx", "ncnn"])
    a = ap.parse_args()
    export(a.weights, a.name or Path(a.weights).stem, a.imgsz, a.formats)
