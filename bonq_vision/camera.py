"""Camera sources behind one interface.

Every source returns BGR uint8 frames so the rest of the pipeline is OpenCV-native.

    usb / V4L2   "0", "/dev/video0"      -> V4L2Camera  (USB webcams, prototyping)
    Pi CSI       "csi", "picam"          -> PiCamera    (Camera Module 3 Wide via Picamera2)
    file         "clip.mp4", "img.jpg"   -> FileCamera  (replay recorded flights)

USB webcams queue several frames internally, so a slow detector ends up working on
stale images. LatestFrame runs the capture in a thread and only ever hands out the
newest frame.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np


class Camera:
    width: int
    height: int

    def read(self) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class V4L2Camera(Camera):
    def __init__(self, device: int | str = 0, width: int = 1280, height: int = 720,
                 fps: int = 30, fourcc: str = "MJPG"):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open V4L2 device {device!r} (is a USB camera plugged in? try `bonq-vision probe`)")
        # FOURCC must be set before the size: most webcams only reach 720p/30 in MJPG, YUYV tops out far lower.
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class PiCamera(Camera):
    """CSI camera (Camera Module 3 Wide). Needs python3-picamera2 from apt."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        from picamera2 import Picamera2  # imported lazily: only present on the Pi

        self.cam = Picamera2()
        # Picamera2's "RGB888" is BGR byte order in memory, i.e. what OpenCV expects.
        cfg = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps},
            buffer_count=2,
        )
        self.cam.configure(cfg)
        self.cam.start()
        self.width, self.height = width, height
        self.fps = fps

    def read(self):
        return self.cam.capture_array("main")

    def close(self):
        self.cam.stop()
        self.cam.close()


class FileCamera(Camera):
    """Replays a video (optionally looping) or serves a single still forever."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, path: str, loop: bool = True, realtime: bool = True):
        self.path = path
        self.still = None
        if Path(path).suffix.lower() in self.IMAGE_EXTS:
            self.still = cv2.imread(path)
            if self.still is None:
                raise RuntimeError(f"could not read image {path}")
            self.height, self.width = self.still.shape[:2]
            self.fps = 0
            return
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open video {path}")
        self.loop, self.realtime = loop, realtime
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self._next = time.monotonic()

    def read(self):
        if self.still is not None:
            return self.still.copy()
        if self.realtime:
            delay = self._next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next = max(self._next, time.monotonic()) + 1 / self.fps
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        if self.still is None:
            self.cap.release()


def open_camera(source: str = "0", width: int = 1280, height: int = 720, fps: int = 30) -> Camera:
    s = str(source)
    if s.lower() in ("csi", "picam", "picamera"):
        return PiCamera(width, height, fps)
    if s.isdigit():
        return V4L2Camera(int(s), width, height, fps)
    if s.startswith("/dev/video"):
        return V4L2Camera(s, width, height, fps)
    return FileCamera(s)


class LatestFrame:
    """Background reader that keeps only the newest frame from a camera."""

    def __init__(self, camera: Camera):
        self.camera = camera
        self._frame = None
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self.capture_fps = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        t0, n = time.monotonic(), 0
        while not self._stop.is_set():
            frame = self.camera.read()
            if frame is None:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            n += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self.capture_fps, t0, n = n / (now - t0), now, 0

    def get(self, after_seq: int = 0, timeout: float = 5.0) -> tuple[int, np.ndarray]:
        """Block until a frame newer than `after_seq` exists, then return (seq, frame)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout):
                raise TimeoutError("camera produced no frames")
            return self._seq, self._frame

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.camera.close()
