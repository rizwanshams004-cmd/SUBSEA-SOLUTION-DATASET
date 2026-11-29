"""Video acquisition: one interface for every camera the surface station can be connected to.

    VideoSource.frames() -> iterator of Frame(image BGR, t (s since start), index, wall_time)

Implementations
  FileSource     a recorded video, optionally paced in real time (this is the VIRTUAL ROV camera:
                 real underwater footage replayed as if it were live)
  WebcamSource   a local USB / built-in camera (device index)
  StreamSource   a network stream, e.g. the ROV's Raspberry Pi camera over the tether:
                 "rtsp://192.168.2.2:8554/cam", "udp://0.0.0.0:5600" (GStreamer/FFmpeg URL)
The physical ROV (Raspberry Pi 4 camera on tethered Ethernet, proposal section 8) is a StreamSource; nothing
else in the pipeline changes when the virtual camera is replaced by the real one.

Timestamps: for files, t comes from the container's presentation time (CAP_PROP_POS_MSEC), so variable frame
rate video keeps its true timing; for live sources, t is the arrival time measured with a monotonic clock.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    t: float            # seconds since the start of the source
    index: int
    wall_time: float    # time.time() when the frame was delivered


class VideoSource:
    kind = "abstract"

    def __init__(self, spec, max_width: int | None = None):
        self.spec = spec
        self.max_width = max_width
        self.cap: cv2.VideoCapture | None = None

    def _open(self) -> cv2.VideoCapture:
        raise NotImplementedError

    def info(self) -> dict:
        cap = self.cap = self.cap or self._open()      # kept open: frames() continues with it
        return {"kind": self.kind, "spec": str(self.spec), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "nominal_fps": float(cap.get(cv2.CAP_PROP_FPS)),
                "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}

    def _resize(self, img: np.ndarray) -> np.ndarray:
        if self.max_width and img.shape[1] > self.max_width:
            h = round(img.shape[0] * self.max_width / img.shape[1])
            img = cv2.resize(img, (self.max_width, h), interpolation=cv2.INTER_AREA)
        return img

    def frames(self) -> Iterator[Frame]:
        self.cap = self.cap or self._open()
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {self.kind} source {self.spec!r}")
        t0, i = time.monotonic(), 0
        try:
            while True:
                ok, img = self.cap.read()
                if not ok:
                    return
                yield Frame(self._resize(img), self._t(t0), i, time.time())
                i += 1
        finally:
            self.close()

    def _t(self, t0: float) -> float:
        return time.monotonic() - t0

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FileSource(VideoSource):
    """Recorded video. realtime=True paces delivery by the presentation timestamps (virtual live camera);
    start_s skips into the video; stride keeps every n-th frame (preview at lower load)."""
    kind = "file"

    def __init__(self, path: str | Path, realtime: bool = False, start_s: float = 0.0, stride: int = 1,
                 max_width: int | None = None):
        super().__init__(Path(path), max_width)
        self.realtime, self.start_s, self.stride = realtime, start_s, max(1, stride)

    def _open(self):
        cap = cv2.VideoCapture(str(self.spec))
        if self.start_s:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000)
        return cap

    def frames(self) -> Iterator[Frame]:
        self.cap = self.cap or self._open()
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {self.spec}")
        wall0, i, n = time.monotonic(), 0, 0
        try:
            while True:
                ok = self.cap.grab()
                if not ok:
                    return
                if n % self.stride:
                    n += 1
                    continue
                n += 1
                ok, img = self.cap.retrieve()
                if not ok:
                    return
                t = max(0.0, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - self.start_s)
                if self.realtime:
                    lag = t - (time.monotonic() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                yield Frame(self._resize(img), t, i, time.time())
                i += 1
        finally:
            self.close()


class WebcamSource(VideoSource):
    kind = "webcam"

    def _open(self):
        return cv2.VideoCapture(int(self.spec), cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)


class StreamSource(VideoSource):
    kind = "stream"

    def _open(self):
        return cv2.VideoCapture(str(self.spec), cv2.CAP_FFMPEG)


def open_source(spec: str, **kw) -> VideoSource:
    """'0' -> webcam 0; 'rtsp://…', 'udp://…', 'http://…' -> stream; anything else -> file."""
    if spec.isdigit():
        return WebcamSource(spec, kw.get("max_width"))
    if "://" in spec:
        return StreamSource(spec, kw.get("max_width"))
    return FileSource(spec, **kw)
