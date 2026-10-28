"""Train a YOLO11 detector on the laptop GPU, then export it for the Pi.

    python training/train.py                                   # VisDrone, yolo11n, 30 epochs
    python training/train.py --data coco8.yaml --epochs 3 --name smoke   # 1-minute pipeline check
    python training/train.py --data path/to/our_target.yaml --name target-v1

`--data` takes any Ultralytics dataset yaml. Built-ins (VisDrone.yaml, coco8.yaml, ...) are
downloaded on first use into training/datasets/.
"""

import argparse
from pathlib import Path

import ultralytics.data.utils
from ultralytics import YOLO, settings

from export import RUNS, export

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="VisDrone.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="16 fits an 8 GB laptop GPU at 640 for yolo11n")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="visdrone-yolo11n")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    # Ultralytics resolves DATASETS_DIR at import time, so updating settings alone only helps the next run.
    datasets = HERE / "datasets"
    settings.update({"datasets_dir": str(datasets)})
    ultralytics.data.utils.DATASETS_DIR = datasets
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                project=str(RUNS), name=a.name, exist_ok=True, device=0, plots=True)
    best = RUNS / a.name / "weights" / "best.pt"
    metrics = YOLO(best).val(data=a.data, imgsz=a.imgsz, project=str(RUNS), name=f"{a.name}-val", exist_ok=True)
    print(f"mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    if not a.no_export:
        export(str(best), a.name, a.imgsz)


if __name__ == "__main__":
    main()
