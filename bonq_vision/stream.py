"""Tiny MJPEG-over-HTTP server so you can watch what the Pi sees from a laptop browser.

    http://bonq.local:8080/            viewer page
    http://bonq.local:8080/stream.mjpg raw MJPEG (works in VLC / OpenCV too)
    http://bonq.local:8080/snapshot.jpg
    http://bonq.local:8080/stats       JSON: fps, inference ms, latest detections
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>BONQ vision</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}
img{display:block;max-width:100%;margin:0 auto}#s{padding:8px 16px;font-family:monospace}</style></head>
<body><img src="/stream.mjpg"><div id="s"></div>
<script>setInterval(async()=>{const s=document.getElementById('s');try{const r=await fetch('/stats');const j=await r.json();
const age=j.t?Date.now()/1000-j.t:null;s.style.color=age!=null&&age>3?'#ff5d5d':'';
s.textContent=(age!=null&&age>3?'STALE: no new frame for '+age.toFixed(0)+' s  ':'')+JSON.stringify(j)}
catch(e){s.style.color='#ff5d5d';s.textContent='no connection to the Pi'}},1000)</script></body></html>"""


class FrameHub:
    """Holds the latest encoded frame plus a stats dict; publishers call publish()."""

    def __init__(self, quality: int = 75):
        self.quality = quality
        self._jpeg = None
        self._seq = 0
        self._cond = threading.Condition()
        self.stats: dict = {}

    def publish(self, frame, stats: dict | None = None):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            if stats is not None:
                self.stats = stats
            self._cond.notify_all()

    def wait(self, after_seq: int, timeout: float = 5.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq, timeout)
            return self._seq, self._jpeg


def _handler(hub: FrameHub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/stats":
                self._send(json.dumps(hub.stats).encode(), "application/json")
            elif path == "/snapshot.jpg":
                _, jpeg = hub.wait(0)
                if jpeg is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "no frame yet")
                else:
                    self._send(jpeg, "image/jpeg")
            elif path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        seq, jpeg = hub.wait(seq)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def serve(hub: FrameHub, host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    """Start the server on a daemon thread and return it."""
    server = ThreadingHTTPServer((host, port), _handler(hub))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
