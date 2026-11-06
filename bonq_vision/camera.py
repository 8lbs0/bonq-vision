"""Camera sources behind one interface.

Every source returns BGR uint8 frames so the rest of the pipeline is OpenCV-native.

    usb / V4L2   "0", "/dev/video0"      -> V4L2Camera  (USB webcams, prototyping)
    Pi CSI       "csi", "picam"          -> PiCamera    (Camera Module 3 Wide via Picamera2)
    file         "clip.mp4", "img.jpg"   -> FileCamera  (replay recorded flights)

USB webcams queue several frames internally, so a slow detector ends up working on
stale images. LatestFrame runs the capture in a thread and only ever hands out the
newest frame, stamped with the time it was captured: for the CSI camera the sensor's own
timestamp (mid-exposure), otherwise the moment it reached Python.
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
    last_t: float | None = None   # time.monotonic() at which the last frame was exposed, if the source knows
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
    """CSI camera (Camera Module 3 Wide). Needs python3-picamera2 from apt.

    focus "inf": autofocus off, lens at infinity - for flight (10-80 m), where hunting autofocus
    would blur frames; the Wide's hyperfocal distance is short, so a target at 2 m is still sharp.
    exposure "short": the auto-exposure mode that prefers short shutter times (less motion blur)."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30, focus: str = "auto",
                 exposure: str = "normal"):
        from picamera2 import Picamera2  # imported lazily: only present on the Pi

        self.cam = Picamera2()
        # Left to itself Picamera2 picks the sensor mode nearest the output size; on the IMX708 that
        # is 1536x864, a centre crop (3072 of 4608 px wide) that narrows the Wide's 102 deg HFOV to
        # ~79 deg and breaks --hfov range/bearing. Pin the smallest full-field mode that is big enough.
        self.sensor_mode = self._full_fov_mode(width, height, fps)
        # Picamera2's "RGB888" is BGR byte order in memory, i.e. what OpenCV expects.
        cfg = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            sensor={"output_size": self.sensor_mode["size"], "bit_depth": self.sensor_mode["bit_depth"]}
            if self.sensor_mode else {},
            controls={"FrameRate": fps},
            buffer_count=2,
        )
        self.cam.configure(cfg)
        self.cam.start()
        self.width, self.height = width, height
        self.fps = fps
        self._set_controls(focus, exposure)

    def _set_controls(self, focus: str, exposure: str):
        try:
            from libcamera import controls
        except ImportError:
            return
        ctl = {}
        if focus == "inf":
            ctl |= {"AfMode": controls.AfModeEnum.Manual, "LensPosition": 0.0}
        if exposure == "short":
            ctl["AeExposureMode"] = controls.AeExposureModeEnum.Short
        if ctl:
            try:
                self.cam.set_controls(ctl)
            except Exception as e:  # noqa: BLE001 - e.g. a fixed-focus module has no AfMode
                print(f"camera controls {sorted(ctl)} not applied: {e}", flush=True)

    def _full_fov_mode(self, width: int, height: int, fps: int) -> dict | None:
        modes = self.cam.sensor_modes
        if not modes:
            return None
        full_w = max(m["crop_limits"][2] for m in modes)
        full = [m for m in modes if m["crop_limits"][2] >= full_w and m["size"][0] >= width
                and m["size"][1] >= height]
        if not full:
            return None
        fast = [m for m in full if m["fps"] >= fps] or full
        return min(fast, key=lambda m: m["size"][0] * m["size"][1])

    def read(self):
        req = self.cam.capture_request()
        try:
            frame = req.make_array("main")   # a copy: safe after the request is released
            md = req.get_metadata()
        finally:
            req.release()
        self.last_t = self._exposure_time(md)
        return frame

    @staticmethod
    def _exposure_time(md: dict) -> float | None:
        """SensorTimestamp (start of exposure, CLOCK_BOOTTIME ns) + half the exposure, on the
        time.monotonic() clock that bonq-autonomy matches poses against. None if implausible."""
        ts = md.get("SensorTimestamp")
        if not ts:
            return None
        now = time.monotonic()
        boot_minus_mono = time.clock_gettime(time.CLOCK_BOOTTIME) - now
        t = ts / 1e9 - boot_minus_mono + md.get("ExposureTime", 0) / 2e6
        return t if now - 1.0 < t <= now + 0.005 else None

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
            time.sleep(1 / 30)  # a still has no frame rate of its own: don't spin a core copying it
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


class RotatedCamera(Camera):
    """Turns every frame 180 degrees, for a camera mounted upside down. Done before detection, so
    boxes and bearings come out in the aircraft's frame (image top = towards the nose)."""

    def __init__(self, camera: Camera):
        self.camera = camera
        self.width, self.height = camera.width, camera.height
        self.fps = getattr(camera, "fps", 0)

    def read(self):
        frame = self.camera.read()
        return None if frame is None else cv2.rotate(frame, cv2.ROTATE_180)

    @property
    def last_t(self):
        return self.camera.last_t

    def close(self):
        self.camera.close()


def open_camera(source: str = "0", width: int = 1280, height: int = 720, fps: int = 30, rotate: int = 0,
                focus: str = "auto", exposure: str = "normal") -> Camera:
    s = str(source)
    if s.lower() in ("csi", "picam", "picamera"):
        cam = PiCamera(width, height, fps, focus=focus, exposure=exposure)
    elif s.isdigit():
        cam = V4L2Camera(int(s), width, height, fps)
    elif s.startswith("/dev/video"):
        cam = V4L2Camera(s, width, height, fps)
    else:
        cam = FileCamera(s)
    if rotate not in (0, 180):
        raise ValueError("rotate must be 0 or 180")
    return RotatedCamera(cam) if rotate == 180 else cam


class LatestFrame:
    """Background reader that keeps only the newest frame from a camera. A camera that raises (a
    libcamera error, a USB camera unplugged) doesn't kill the thread: the error is kept in
    `self.error` and reading is retried; callers decide when a stall is fatal."""

    def __init__(self, camera: Camera):
        self.camera = camera
        self.error: str | None = None
        self._frame = None
        self._seq = 0
        self._t = 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self.capture_fps = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        t0, n = time.monotonic(), 0
        while not self._stop.is_set():
            try:
                frame = self.camera.read()
            except Exception as e:  # noqa: BLE001
                self.error = repr(e)
                time.sleep(0.2)
                continue
            if frame is None:
                time.sleep(0.01)
                continue
            self.error = None
            t = getattr(self.camera, "last_t", None) or time.monotonic()
            with self._cond:
                self._frame, self._t = frame, t
                self._seq += 1
                self._cond.notify_all()
            n += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self.capture_fps, t0, n = n / (now - t0), now, 0

    def get(self, after_seq: int = 0, timeout: float = 5.0) -> tuple[int, np.ndarray]:
        """Block until a frame newer than `after_seq` exists, then return (seq, frame)."""
        seq, frame, _ = self.get_stamped(after_seq, timeout)
        return seq, frame

    def get_stamped(self, after_seq: int = 0, timeout: float = 5.0) -> tuple[int, np.ndarray, float]:
        """Like get(), plus the time.monotonic() at which the frame arrived from the camera."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after_seq, timeout):
                raise TimeoutError("camera produced no frames" + (f" ({self.error})" if self.error else ""))
            return self._seq, self._frame, self._t

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.camera.close()
