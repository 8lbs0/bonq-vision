"""Train a YOLO11 detector on the laptop GPU, then export it for the Pi.

    python training/train.py --data coco8.yaml --epochs 3 --name smoke   # 1-minute pipeline check
    python training/train.py --data path/to/our_target.yaml --name target-v1

`--data` takes any Ultralytics dataset yaml. Built-ins (coco8.yaml, VisDrone.yaml, ...) are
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
    ap.add_argument("--data", required=True, help="dataset yaml, e.g. coco8.yaml or our own")
    ap.add_argument("--model", default="yolo11n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="16 fits an 8 GB laptop GPU at 640 for yolo11n")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default=None,
                    help="GPU index (0), several (0,1) or cpu; default: GPU 0 if CUDA is available, else cpu")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    if a.device is None:
        import torch

        a.device = 0 if torch.cuda.is_available() else "cpu"
        if a.device == "cpu":
            print("no CUDA GPU found: training on the CPU (slow); pass --device to choose")

    # Built-in datasets download into training/datasets/. Ultralytics keeps datasets_dir in a per-user
    # settings file shared by every project, so it is set only for this run and put back afterwards.
    # (It also resolves DATASETS_DIR at import time, hence the module attribute.)
    datasets = HERE / "datasets"
    previous = settings.get("datasets_dir")
    settings.update({"datasets_dir": str(datasets)})
    ultralytics.data.utils.DATASETS_DIR = datasets
    try:
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                    project=str(RUNS), name=a.name, exist_ok=True, device=a.device, plots=True)
        best = RUNS / a.name / "weights" / "best.pt"
        metrics = YOLO(best).val(data=a.data, imgsz=a.imgsz, device=a.device, project=str(RUNS),
                                 name=f"{a.name}-val", exist_ok=True)
    finally:
        if previous is not None:
            settings.update({"datasets_dir": previous})
    print(f"mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    if not a.no_export:
        export(str(best), a.name, a.imgsz)


if __name__ == "__main__":
    main()
