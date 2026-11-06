"""bonq-vision command line.

    bonq-vision probe                          list cameras and the modes they support
    bonq-vision snap -o test.jpg               grab one frame
    bonq-vision capture --every 1 -o data/raw  save frames for building a dataset
    bonq-vision record --seconds 30 -o a.mp4   record video
    bonq-vision run --model models/yolo11n.onnx   detect + stream to http://bonq.local:8080
    bonq-vision run -m red --hfov 102 --show-mask  mission target (red circle) with range/bearing
    bonq-vision bench --model models/yolo11n.onnx  inference latency on the Pi CPU
    bonq-vision eval -m red --hfov 102 --data data/synth_eval   mAP / IoU on a labelled set
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import LatestFrame, open_camera


def _add_camera_args(p: argparse.ArgumentParser):
    p.add_argument("-s", "--source", default="0",
                   help="camera index, /dev/videoN, 'csi' for the Pi camera, or a video/image file (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--rotate", type=int, choices=(0, 180), default=0, help="180 for a camera mounted upside down")
    p.add_argument("--focus", choices=("auto", "inf"), default="auto",
                   help="CSI camera: 'inf' locks the lens at infinity (flight); default autofocus")
    p.add_argument("--exposure", choices=("normal", "short"), default="normal",
                   help="CSI camera: 'short' prefers short shutter times (less motion blur in flight)")


def _open(args):
    return open_camera(args.source, args.width, args.height, args.fps, args.rotate,
                       focus=getattr(args, "focus", "auto"), exposure=getattr(args, "exposure", "normal"))


def _add_model_args(p: argparse.ArgumentParser, required: bool):
    p.add_argument("-m", "--model", required=required,
                   help=".onnx file, *_ncnn_model directory, or 'red' for the classical red-circle target detector")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--threads", type=int, default=3, help="3 leaves a core for capture + JPEG encode")
    p.add_argument("--classes", type=int, nargs="*", help="only keep these class ids")
    p.add_argument("--target-diameter", type=float, default=1.0, help="red circle diameter in m (for range)")
    p.add_argument("--hfov", type=float,
                   help="camera horizontal FOV in degrees, enables range/bearing (Camera Module 3 Wide: 102)")


def _detector(args):
    if args.model == "red":
        from .redcircle import RedCircleDetector

        return RedCircleDetector(diameter_m=args.target_diameter, hfov_deg=args.hfov)
    from .detector import YoloDetector

    return YoloDetector(args.model, conf=args.conf, iou=args.iou, threads=args.threads, classes=args.classes)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class _Publisher:
    """One UDP JSON datagram per processed frame, detections or not (silence = vision down).
    Format v1 is the contract with bonq-autonomy (bonq_autonomy/vision.py documents it)."""

    def __init__(self, target: str, hfov: float | None):
        import math
        import socket

        host, port = target.rsplit(":", 1)
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tan_half = math.tan(math.radians(hfov) / 2) if hfov else None

    @staticmethod
    def _locate(d: dict, w: int, h: int, f_px: float) -> dict:
        """Bearing (and apparent size) from the box, for detectors that don't add their own (YOLO):
        bonq-autonomy can only place detections that carry bearing_deg."""
        import math

        x1, y1, x2, y2 = d["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        d.setdefault("bearing_deg", [round(math.degrees(math.atan((cx - w / 2) / f_px)), 2),
                                     round(math.degrees(math.atan((cy - h / 2) / f_px)), 2)])
        d.setdefault("diameter_px", round(max(x2 - x1, y2 - y1), 1))
        return d

    def send(self, t_cap: float, seq: int, frame, dets, infer_ms: float):
        h, w = frame.shape[:2]
        f_px = (w / 2) / self.tan_half if self.tan_half else None
        dets = [d.as_dict() for d in dets]
        if f_px:
            dets = [self._locate(d, w, h, f_px) for d in dets]
        msg = {"v": 1, "t_mono": round(t_cap, 4), "seq": seq, "w": w, "h": h,
               "f_px": round(f_px, 2) if f_px else None,
               "infer_ms": round(infer_ms, 1), "detections": dets}
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.addr)
        except OSError:
            pass  # nobody listening yet is fine


def cmd_probe(args):
    if not shutil.which("v4l2-ctl"):
        sys.exit("v4l2-ctl not found: sudo apt install v4l-utils")
    print(subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True).stdout)
    # The Pi 5 exposes many ISP/codec nodes (/dev/video19+); only UVC capture devices matter here.
    for dev in sorted(Path("/dev").glob("video*"), key=lambda p: int(p.name[5:])):
        info = subprocess.run(["v4l2-ctl", "-d", str(dev), "--all"], capture_output=True, text=True).stdout
        if "uvcvideo" not in info or "Video Capture" not in info.split("Device Caps")[-1]:
            continue
        name = next((ln.split(":", 1)[1].strip() for ln in info.splitlines() if "Card type" in ln), "?")
        print(f"== {dev}  {name}")
        print(subprocess.run(["v4l2-ctl", "-d", str(dev), "--list-formats-ext"],
                             capture_output=True, text=True).stdout)
    if shutil.which("rpicam-hello"):
        out = subprocess.run(["rpicam-hello", "--list-cameras"], capture_output=True, text=True)
        print("== CSI cameras\n" + (out.stdout or out.stderr).strip())


def _imwrite(path, img, params=()) -> None:
    if not cv2.imwrite(str(path), img, list(params)):
        sys.exit(f"could not write {path} (does its directory exist?)")


def cmd_snap(args):
    with _open(args) as cam:
        frame = None
        for _ in range(args.warmup + 1):  # first frames are often dark while auto-exposure settles
            frame = cam.read()
        if frame is None:
            sys.exit("camera returned no frame")
    out = args.output or f"snap_{_stamp()}.jpg"
    _imwrite(out, frame)
    print(f"{out}  {frame.shape[1]}x{frame.shape[0]}")


def cmd_capture(args):
    out = Path(args.output) / _stamp()
    out.mkdir(parents=True, exist_ok=True)
    reader = LatestFrame(_open(args))
    n, seq = 0, 0
    try:
        while args.count == 0 or n < args.count:
            try:
                seq, frame = reader.get(seq)
            except TimeoutError as e:
                sys.exit(f"\n{e}")
            _imwrite(out / f"{_stamp()}_{n:05d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
            print(f"\r{n} frames -> {out}", end="", flush=True)
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        print()


def cmd_record(args):
    cam = _open(args)
    out = args.output or f"rec_{_stamp()}.mp4"
    fps = getattr(cam, "fps", 0) or args.fps
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam.width, cam.height))
    t_end = time.monotonic() + args.seconds if args.seconds else float("inf")
    n = 0
    try:
        while time.monotonic() < t_end:
            frame = cam.read()
            if frame is None:
                break
            writer.write(frame)
            n += 1
    except KeyboardInterrupt:
        pass
    finally:
        writer.release()
        cam.close()
    print(f"{out}: {n} frames at {cam.width}x{cam.height}")


def cmd_run(args):
    from .detector import draw
    from .stream import FrameHub, serve

    det = _detector(args) if args.model else None
    reader = LatestFrame(_open(args))
    hub = None
    if not args.no_stream:
        hub = FrameHub(quality=args.jpeg_quality)
        serve(hub, port=args.port)
        print(f"streaming on http://{_hostname()}.local:{args.port}/")
    log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)   # data/ is not in git
        log = open(args.log, "a")
    writer = None
    pub = _Publisher(args.publish, args.hfov) if args.publish else None
    if pub:
        print(f"publishing detections to udp://{args.publish}")

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    save_dir = Path(args.save_raw) if args.save_raw else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"saving a raw frame every {args.save_every}s to {save_dir}")
    next_save, n_saved = 0.0, 0

    seq, n, t0, loop_fps = 0, 0, time.monotonic(), 0.0
    t_frame = time.monotonic()
    while not stop:
        try:
            seq, frame, t_cap = reader.get_stamped(seq)
        except TimeoutError as e:
            stalled = time.monotonic() - t_frame
            print(f"camera stalled for {stalled:.0f} s: {e}", file=sys.stderr, flush=True)
            if args.stall_exit and stalled >= args.stall_exit:
                # Exit non-zero so systemd restarts us and the camera is opened afresh; looping here
                # forever would leave vision dead for the rest of the flight.
                reader.close()
                sys.exit(f"camera dead for {stalled:.0f} s: exiting so the service restarts it")
            continue
        t_frame = time.monotonic()
        frame = frame.copy()
        now = time.monotonic()
        if save_dir and now >= next_save:  # raw frame, before any overlay: usable as labelling data
            cv2.imwrite(str(save_dir / f"{_stamp()}_{seq:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            next_save, n_saved = now + args.save_every, n_saved + 1
        dets = det(frame) if det else []
        if pub:
            pub.send(t_cap, seq, frame, dets, det.last_ms if det else 0.0)
        n += 1
        now = time.monotonic()
        if now - t0 >= 1.0:
            loop_fps, t0, n = n / (now - t0), now, 0
        stats = {"t": round(time.time(), 3), "frame": seq, "loop_fps": round(loop_fps, 1), "saved": n_saved,
                 "capture_fps": round(reader.capture_fps, 1),
                 "infer_ms": round(det.last_ms, 1) if det else None,
                 "detections": [d.as_dict() for d in dets]}
        if log and dets:
            log.write(json.dumps(stats) + "\n")
        if hub or args.record:
            if args.show_mask and getattr(det, "last_mask", None) is not None:
                # quarter-size threshold mask in the top-right corner, for tuning colour limits live
                h, w = frame.shape[:2]
                thumb = cv2.resize(det.last_mask, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
                frame[:h // 4, w - w // 4:] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
            draw(frame, dets)
            cv2.putText(frame, f"{loop_fps:.1f} fps" + (f"  {det.last_ms:.0f} ms" if det else ""),
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        if hub:
            hub.publish(frame, stats)
        if args.record and loop_fps > 0:  # after the first second: record at the rate frames really come
            if writer is None:
                h, w = frame.shape[:2]
                Path(args.record).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), round(loop_fps, 1), (w, h))
            writer.write(frame)
        if args.print:
            print(json.dumps(stats), flush=True)

    reader.close()
    if writer:
        writer.release()
    if log:
        log.close()


def cmd_bench(args):
    det = _detector(args)
    if args.source == "random":
        frames = [np.random.randint(0, 255, (args.height, args.width, 3), np.uint8)]
    else:
        with _open(args) as cam:
            frames = [cam.read() for _ in range(5)]
            frames = [f for f in frames if f is not None]
    for _ in range(args.warmup):
        det(frames[0])
    times, counts = [], []
    for i in range(args.n):
        dets = det(frames[i % len(frames)])
        times.append(det.last_ms)
        counts.append(len(dets))
    t = np.array(times)
    print(f"model {det.path}  input {det.imgsz}  threads {args.threads}  frame {frames[0].shape[1]}x{frames[0].shape[0]}")
    print(f"latency ms: mean {t.mean():.1f}  p50 {np.percentile(t, 50):.1f}  p95 {np.percentile(t, 95):.1f}"
          f"  -> {1000 / t.mean():.1f} fps   (mean {np.mean(counts):.1f} detections/frame)")


def cmd_eval(args):
    from .evaluate import evaluate, load_yolo, report

    det = _detector(args)
    samples = load_yolo(args.data)
    if args.max_images:
        samples = samples[: args.max_images]
    if args.model == "red":
        from .redcircle import CANDIDATE, CONFIRMED

        rows = {"confirmed only": [CONFIRMED], "confirmed + candidates": [CONFIRMED, CANDIDATE]}
    else:
        rows = {"all detections": None}
    res = evaluate(det, samples, rows)
    print(f"dataset {args.data}  model {det.path}")
    print()
    print(report(res))
    crv = res.pop("_curves")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))
    if args.plots:
        from .plots import plot_all

        for p in plot_all(crv, res.get("by_size"), args.plots, title=Path(args.data).name):
            print(f"plot -> {p}")


def _hostname() -> str:
    import socket

    return socket.gethostname()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bonq-vision", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="list cameras and supported modes").set_defaults(fn=cmd_probe)

    p = sub.add_parser("snap", help="save one frame")
    _add_camera_args(p)
    p.add_argument("-o", "--output")
    p.add_argument("--warmup", type=int, default=10)
    p.set_defaults(fn=cmd_snap)

    p = sub.add_parser("capture", help="save frames at an interval (dataset collection)")
    _add_camera_args(p)
    p.add_argument("-o", "--output", default="data/raw")
    p.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    p.add_argument("--count", type=int, default=0, help="stop after N frames (0 = until Ctrl-C)")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("record", help="record video")
    _add_camera_args(p)
    p.add_argument("-o", "--output")
    p.add_argument("--seconds", type=float, default=0, help="0 = until Ctrl-C")
    p.set_defaults(fn=cmd_record)

    p = sub.add_parser("run", help="live detection with browser stream")
    _add_camera_args(p)
    _add_model_args(p, required=False)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=70)
    p.add_argument("--log", help="append detections as JSON lines to this file")
    p.add_argument("--record", help="also write the annotated video to this .mp4")
    p.add_argument("--print", action="store_true", help="print per-frame JSON to stdout")
    p.add_argument("--show-mask", action="store_true", help="overlay the red-circle colour mask in the stream")
    p.add_argument("--save-raw", help="while running, save raw (un-annotated) frames here, e.g. for labelling")
    p.add_argument("--save-every", type=float, default=0.5, help="seconds between --save-raw frames")
    p.add_argument("--publish", metavar="HOST:PORT",
                   help="send each frame's detections as UDP JSON (bonq-autonomy listens on 127.0.0.1:14600); "
                        "needs --hfov")
    p.add_argument("--stall-exit", type=float, default=15.0,
                   help="exit (non-zero) after this many seconds without a camera frame, so systemd restarts it (0 = never)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("bench", help="measure inference speed")
    _add_camera_args(p)
    _add_model_args(p, required=True)
    p.set_defaults(source="random")
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("eval", help="mAP / IoU / precision / recall against a labelled YOLO-format set")
    _add_model_args(p, required=True)
    p.add_argument("--data", required=True, help="dir with images/ and labels/ (see bonq_vision.synth --dataset)")
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--json", help="also write full results here")
    p.add_argument("--plots", help="write PR / F1 / AP-vs-IoU / IoU / confusion / size plots to this dir")
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    if getattr(args, "publish", None) and not args.hfov:
        # Without the field of view there are no bearings, and bonq-autonomy drops every detection.
        ap.error("--publish needs --hfov (the camera's horizontal field of view, measured for the "
                 "capture mode in use: 102 for the Camera Module 3 Wide at 16:9)")
    args.fn(args)


if __name__ == "__main__":
    main()
