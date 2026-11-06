"""The publisher contract with bonq-autonomy and the camera reader's failure handling."""

import json
import math
import socket
import time

import numpy as np
import pytest

from bonq_vision import cli
from bonq_vision.camera import Camera, LatestFrame
from bonq_vision.detector import Detection


def _receive(pub_target_port, send):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", pub_target_port))
        rx.settimeout(2)
        send()
        return json.loads(rx.recvfrom(65535)[0])


def test_publisher_adds_bearings_for_detectors_without_them():
    """YOLO detections carry only a box: autonomy drops anything without bearing_deg."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    pub = cli._Publisher(f"127.0.0.1:{port}", hfov=90)
    frame = np.zeros((720, 1280, 3), np.uint8)
    det = Detection(940, 335, 980, 385, 0.8, 0, "red_circle")         # centre (960, 360): 320 px right
    msg = _receive(port, lambda: pub.send(5.0, 1, frame, [det], 3.0))
    d = msg["detections"][0]
    assert msg["f_px"] == pytest.approx(640.0)
    assert d["bearing_deg"][0] == pytest.approx(math.degrees(math.atan(320 / 640)), abs=0.01)
    assert d["bearing_deg"][1] == pytest.approx(0.0, abs=0.01)
    assert d["diameter_px"] == pytest.approx(50.0)


def test_publish_without_hfov_is_refused(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "-s", "x.jpg", "-m", "red", "--publish", "127.0.0.1:14600"])
    assert "--publish needs --hfov" in capsys.readouterr().err


class _Flaky(Camera):
    width, height = 4, 4

    def __init__(self):
        self.calls = 0

    def read(self):
        self.calls += 1
        if self.calls <= 3:
            raise RuntimeError("libcamera: dequeue failed")
        time.sleep(0.01)
        return np.zeros((4, 4, 3), np.uint8)


def test_latest_frame_survives_camera_exceptions():
    r = LatestFrame(_Flaky())
    try:
        seq, frame, t = r.get_stamped(0, timeout=3)
        assert seq >= 1 and frame.shape == (4, 4, 3) and r.error is None
    finally:
        r.close()


class _Dead(Camera):
    width, height = 4, 4

    def read(self):
        raise OSError("camera unplugged")


def test_latest_frame_reports_why_it_stalled():
    r = LatestFrame(_Dead())
    try:
        with pytest.raises(TimeoutError, match="camera unplugged"):
            r.get_stamped(0, timeout=0.5)
    finally:
        r.close()


class _Stamped(Camera):
    width, height = 4, 4

    def read(self):
        time.sleep(0.01)
        self.last_t = time.monotonic() - 0.05      # exposed 50 ms before it reached us
        return np.zeros((4, 4, 3), np.uint8)


def test_latest_frame_uses_the_sensor_timestamp():
    r = LatestFrame(_Stamped())
    try:
        _, _, t = r.get_stamped(0, timeout=2)
        assert time.monotonic() - t >= 0.05
    finally:
        r.close()


def test_sensor_timestamp_conversion_rejects_nonsense():
    from bonq_vision.camera import PiCamera

    if not hasattr(time, "CLOCK_BOOTTIME"):
        pytest.skip("CLOCK_BOOTTIME is Linux-only")
    now_boot_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    t = PiCamera._exposure_time({"SensorTimestamp": now_boot_ns - 30_000_000, "ExposureTime": 10_000})
    assert t is not None and 0.02 < time.monotonic() - t < 0.1
    assert PiCamera._exposure_time({"SensorTimestamp": 1}) is None
    assert PiCamera._exposure_time({}) is None
