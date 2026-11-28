"""FFmpeg/ffprobe based video access.

Why FFmpeg instead of cv2.VideoCapture:
* ffprobe exposes the exact presentation timestamp (PTS) of every frame, the
  time base, colour metadata and non-video streams (audio / telemetry).
* cv2.CAP_PROP_POS_MSEC is unreliable for variable-frame-rate files and
  OpenCV may silently drop or duplicate frames depending on the backend.
* Decoding through a raw pipe gives native-resolution frames with no extra
  compression, which is required before any enhancement test.

Requires FFmpeg >= 5.1 on PATH (uses -fps_mode passthrough).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np


class FFmpegError(RuntimeError):
    pass


def _require(tool: str) -> str:
    exe = shutil.which(tool)
    if exe is None:
        raise FFmpegError(f"'{tool}' not found on PATH. Install FFmpeg >= 5.1.")
    return exe


def _run_json(args: list[str]) -> dict:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"{' '.join(args[:3])} failed: {proc.stderr.strip()[:2000]}")
    return json.loads(proc.stdout or "{}")


def probe(path: str | Path) -> dict:
    """Full container + stream description (raw ffprobe JSON)."""
    return _run_json([_require("ffprobe"), "-v", "error", "-show_format", "-show_streams",
                      "-of", "json", str(path)])


def _fraction(text: str | None) -> Fraction | None:
    if not text or text in ("0/0", "N/A"):
        return None
    try:
        f = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    return f if f > 0 else None


def _float(text) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


@dataclass
class VideoInfo:
    width: int
    height: int
    codec: str
    pix_fmt: str
    time_base: str
    avg_frame_rate: float | None
    r_frame_rate: float | None
    nb_frames: int | None
    duration_s: float | None
    rotation_deg: float
    stream_index: int


def summarize(probe_json: dict) -> tuple[VideoInfo, dict]:
    """Normalised summary of the first video stream plus a list of other streams."""
    streams = probe_json.get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"
             and not s.get("disposition", {}).get("attached_pic")]
    if not video:
        raise FFmpegError("No video stream found")
    v = video[0]
    rotation = 0.0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = float(sd["rotation"])
    if "rotate" in v.get("tags", {}):
        rotation = float(v["tags"]["rotate"])
    afr, rfr = _fraction(v.get("avg_frame_rate")), _fraction(v.get("r_frame_rate"))
    fmt = probe_json.get("format", {})
    nb = v.get("nb_frames")
    info = VideoInfo(
        width=int(v["width"]), height=int(v["height"]),
        codec=v.get("codec_name", "?"), pix_fmt=v.get("pix_fmt", "?"),
        time_base=v.get("time_base", "?"),
        avg_frame_rate=float(afr) if afr else None,
        r_frame_rate=float(rfr) if rfr else None,
        nb_frames=int(nb) if nb and str(nb).isdigit() else None,
        duration_s=_float(v.get("duration")) or _float(fmt.get("duration")),
        rotation_deg=rotation, stream_index=int(v["index"]),
    )
    summary = {
        "video": {
            **info.__dict__,
            "profile": v.get("profile"),
            "bit_rate": v.get("bit_rate"),
            "color_space": v.get("color_space"),
            "color_transfer": v.get("color_transfer"),
            "color_primaries": v.get("color_primaries"),
            "color_range": v.get("color_range"),
            "field_order": v.get("field_order"),
            "tags": v.get("tags", {}),
        },
        "other_streams": [
            {"index": s.get("index"), "codec_type": s.get("codec_type"),
             "codec_name": s.get("codec_name"), "codec_tag_string": s.get("codec_tag_string"),
             "tags": s.get("tags", {})}
            for s in streams if s is not v
        ],
        "format": {
            "format_name": fmt.get("format_name"),
            "duration_s": _float(fmt.get("duration")),
            "size_bytes": int(fmt["size"]) if fmt.get("size") else None,
            "bit_rate": fmt.get("bit_rate"),
            "tags": fmt.get("tags", {}),
        },
    }
    return info, summary


def frame_index(path: str | Path, stream_index: int) -> list[dict]:
    """Per-frame timing table, produced by decoding every frame with ffprobe.

    Returns one row per decoded frame in decode-output (presentation) order:
    frame_idx, pts, pts_time, duration_time, key_frame, pict_type.
    """
    data = _run_json([
        _require("ffprobe"), "-v", "error", "-select_streams", str(stream_index),
        "-show_frames", "-show_entries",
        "frame=best_effort_timestamp,best_effort_timestamp_time,pts,pts_time,"
        "duration_time,pkt_duration_time,key_frame,pict_type",
        "-of", "json", str(path),
    ])
    rows = []
    for i, fr in enumerate(data.get("frames", [])):
        pts = fr.get("pts", fr.get("best_effort_timestamp"))
        pts_time = _float(fr.get("pts_time")) if fr.get("pts_time") not in (None, "N/A") \
            else _float(fr.get("best_effort_timestamp_time"))
        rows.append({
            "frame_idx": i,
            "pts": int(pts) if pts not in (None, "N/A") else None,
            "pts_time": pts_time,
            "duration_time": _float(fr.get("duration_time")) or _float(fr.get("pkt_duration_time")),
            "key_frame": int(fr.get("key_frame", 0) or 0),
            "pict_type": fr.get("pict_type", "?"),
        })
    return rows


class VideoDecoder:
    """Iterate native-resolution BGR uint8 frames through an FFmpeg raw pipe.

    -noautorotate : frames are returned exactly as stored (rotation is recorded
                    in the metadata instead of silently applied).
    -fps_mode passthrough : no frame dropping/duplication to force a constant rate.
    """

    def __init__(self, path: str | Path, width: int, height: int, stream_index: int = 0):
        self.path, self.width, self.height = str(path), width, height
        self.stream_index = stream_index
        self.frame_bytes = width * height * 3

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        cmd = [_require("ffmpeg"), "-v", "error", "-nostdin", "-noautorotate",
               "-i", self.path, "-map", f"0:{self.stream_index}",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=self.frame_bytes * 2)
        idx = 0
        try:
            while True:
                buf = proc.stdout.read(self.frame_bytes)
                if not buf:
                    break
                if len(buf) != self.frame_bytes:
                    raise FFmpegError(f"Truncated frame {idx}: {len(buf)} of {self.frame_bytes} bytes")
                yield idx, np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
                idx += 1
        finally:
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
            code = proc.wait()
            if code not in (0, None) and idx == 0:
                raise FFmpegError(f"ffmpeg decode failed: {err.strip()[:2000]}")


class VideoWriter:
    """Write BGR uint8 frames through an FFmpeg pipe.

    Default codec FFV1 (lossless): exported clip branches are bit-exact copies
    of the decoded frames, so no extra compression enters the comparison.
    The true source timestamps are kept in a sidecar CSV, not in the container.
    """

    def __init__(self, path: str | Path, width: int, height: int, fps: float,
                 codec: str = "ffv1"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        codec_args = {
            "ffv1": ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"],
            "h264_preview": ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"],
        }[codec]
        cmd = [_require("ffmpeg"), "-v", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.6f}", "-i", "-", *codec_args, str(self.path)]
        self.shape = (height, width, 3)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Expected {self.shape} uint8, got {frame.shape} {frame.dtype}")
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        self.proc.stderr.close()
        if self.proc.wait() != 0:
            raise FFmpegError(f"ffmpeg encode failed: {err.strip()[:2000]}")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
