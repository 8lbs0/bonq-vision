# models/

Exported detectors live here on the Pi (not committed - copy them with `scp`).

| file | what |
|---|---|
| `yolo11n.onnx` / `yolo11n_ncnn_model/` | stock COCO YOLO11n, 80 classes. Good for desk tests with a webcam (people, cups, phones). |
| `visdrone-yolo11n/` | YOLO11n fine-tuned on VisDrone (aerial people/vehicles), trained by `training/train.py`. |

Produce them on the laptop with `training/train.py` or `training/export.py`, then:

    scp -r training/runs/<name>/export/* lb@bonq.local:~/bonq-vision/models/
