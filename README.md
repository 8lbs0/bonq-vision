# bonq-vision

Companion-computer vision for the BONQ UAS. This repo is the software that lives on the
Raspberry Pi 5 (`lb@bonq.local`), plus the laptop scripts that train the models it runs.

```
bonq_vision/      runs on the Pi
  camera.py       USB (V4L2), Pi CSI camera (Picamera2) and video-file sources, one interface
  redcircle.py    mission target detector: red circle among black decoys (classical CV, no NN)
  synth.py        synthetic top-down target scenes + labelled datasets for testing without a field
  evaluate.py     mAP / IoU / precision / recall (COCO-style); plots.py draws the standard plots
  detector.py     YOLO inference via NCNN or ONNX Runtime - no PyTorch on the Pi (1 GB RAM)
  stream.py       MJPEG server: watch the Pi's camera + boxes in a browser
  cli.py          the `bonq-vision` command
scripts/setup_pi.sh   re-runnable setup for a fresh Raspberry Pi OS Lite install
systemd/              optional boot service
training/         runs on the laptop GPU: train.py, export.py
models/           exported models (on the Pi only, not committed)
tests/
```

**Docs:** [startup procedure](docs/STARTUP.md) · [evaluation: mAP / IoU / plots](docs/EVALUATION.md)

## Mission target: red circle

The target is a ~1 m filled red circle surrounded by black decoy circles. `-m red` selects a
classical colour + shape detector (`bonq_vision/redcircle.py`); no training needed.

- Black decoys are rejected by colour, at any range.
- Coarse to fine: a red blob < 14 px across is a **`red_candidate`** ("red over there, go look");
  once it is >= 14 px it either passes the shape tests and becomes **`red_circle`**, or it is
  dropped (red square, ring, vehicle...).
- With `--hfov` (and `--target-diameter`, default 1 m) each detection carries `range_m` and
  `bearing_deg` [x, y] off the optical axis, for steering.
- Optional altitude gate (`RedCircleDetector(altitude_m=...)`, fed from rangefinder/FC later):
  drops red things the wrong size for a 1 m circle at that height.

Target size with the Camera Module 3 Wide (102 deg HFOV) at 1280 px wide:

| altitude | 10 m | 20 m | 37 m | 50 m | 80 m |
|---|---|---|---|---|---|
| circle, px | 52 | 26 | 14 (confirm) | 10 | 6.5 (candidate) |

```bash
bonq-vision run -m red --show-mask                 # webcam; mask thumbnail top-right for tuning
bonq-vision run -s csi -m red --hfov 102           # Camera Module 3 Wide
python -m bonq_vision.synth -o data/scene.jpg --altitude 40   # synthetic scene to test against
bonq-vision bench -m red -s data/scene.jpg

# mAP / IoU / precision / recall + plots against a labelled set (synthetic or real, YOLO format)
python -m bonq_vision.synth --dataset data/synth_eval --n 600 --seed 1
bonq-vision eval -m red --hfov 102 --data data/synth_eval --plots docs/eval
```

Synthetic results: precision 99.5%, mAP50 0.800, mAP50-95 0.749, mean IoU 0.95, zero false
detections on target-free images - details and plots in [docs/EVALUATION.md](docs/EVALUATION.md).

Colour limits (`hue_range`, `s_min`, `v_min`) are set for a saturated red tarp; check the mask
outdoors in sun and shade with the real target before trusting them.

## YOLO pipeline (optional)

Not needed for the red circle; kept in case a learned detector is wanted later.

```
laptop (RTX 4070)                               Pi 5
training/train.py --data X.yaml                 bonq-vision run --model models/<name>_ncnn_model
  -> best.pt -> export.py -> .onnx + _ncnn_model   camera -> letterbox -> YOLO -> NMS -> boxes
  -> scp to ~/bonq-vision/models/                   -> MJPEG stream :8080, JSONL detection log
```

## On the Pi

```bash
bonq-vision probe                                  # is the USB camera seen? what modes?
bonq-vision snap -o test.jpg                       # one frame
bonq-vision run                                    # camera only, stream at http://bonq.local:8080
bonq-vision run -m models/yolo11n_ncnn_model       # + COCO detector (desk test: people, cups, phones)
bonq-vision bench -m models/yolo11n_ncnn_model     # inference speed, random frames
bonq-vision bench -m models/yolo11n.onnx --source 0  # ...or real camera frames
bonq-vision capture --every 0.5 -o data/raw        # collect images to label for our own target
bonq-vision record --seconds 30 -o data/clip.mp4
bonq-vision run -s data/clip.mp4 -m ...            # replay a recording through the detector
```

`--source` takes `0` / `/dev/video0` (USB), `csi` (Camera Module 3 once the 22-to-15 pin cable
arrives), or a video/image path. Default capture is 1280x720 @ 30 MJPG.

Run it at boot: edit `ExecStart` in `/etc/systemd/system/bonq-vision.service`, then
`sudo systemctl enable --now bonq-vision` and `journalctl -u bonq-vision -f`.

### Fresh Pi

Flash Raspberry Pi OS Lite 64-bit (trixie) with hostname `BONQ`, user `lb`, SSH on. Then:

```bash
git clone <this repo> ~/bonq-vision     # or push from the laptop, see below
cd ~/bonq-vision && ./scripts/setup_pi.sh && sudo reboot
```

The script installs OpenCV/NumPy/Picamera2 from apt, a venv (`.venv`, with system site packages)
holding ONNX Runtime, NCNN and pymavlink, links `bonq-vision` into `/usr/local/bin`, enables
UART0 (GPIO14/15, for MAVLink to the flight controller) and I2C, and installs the systemd unit.

## Laptop: train and deploy

```powershell
python -m venv $HOME\venvs\bonq-train
~\venvs\bonq-train\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
~\venvs\bonq-train\Scripts\pip install -r training\requirements.txt

~\venvs\bonq-train\Scripts\python training\train.py --data coco8.yaml --epochs 3 --name smoke   # 1-min check
~\venvs\bonq-train\Scripts\python training\export.py yolo11n.pt                                 # stock COCO
scp -r training\runs\<name>\export\* lb@bonq.local:~/bonq-vision/models/
```

For our own target: collect frames with `bonq-vision capture`, label them (Roboflow, CVAT or
Label Studio, YOLO format), write a dataset yaml (`path`, `train`, `val`, `names`) and pass it as
`--data`.

## Code changes: laptop -> Pi

The Pi's checkout accepts pushes straight into its working tree
(`receive.denyCurrentBranch=updateInstead`), so no GitHub is needed:

```powershell
git remote add pi lb@bonq.local:bonq-vision     # once
git push pi main                                # Pi's ~/bonq-vision now matches
```

Set up an SSH key (`ssh-keygen`, then append `~/.ssh/id_ed25519.pub` to the Pi's
`~/.ssh/authorized_keys`) to stop typing the password.

## Notes

- Flight-controller UART is **`/dev/ttyAMA0`** (GPIO14 TX / GPIO15 RX, pins 8/10). On the Pi 5
  `/dev/serial0` points at the 3-pin debug header (`ttyAMA10`), not the GPIO pins.

- Pi 5 CPU. Detector defaults to 3 threads so capture and stream encoding keep a core. NCNN is ~2x
  faster than ONNX Runtime here (yolo11n @640: 89 ms vs 173 ms); `bench` both after any model change.
- Mission requirement from the trade study: process at 1280x720 for detection range. Default
  model input is 640, which shrinks a 720p frame 2x - for small targets at altitude, train and
  export at `--imgsz 960`/`1280` or tile the frame, and check fps with `bench`.
- The Pi 5 needs the Active Cooler under sustained inference; watch `vcgencmd measure_temp`
  and `vcgencmd get_throttled`.
