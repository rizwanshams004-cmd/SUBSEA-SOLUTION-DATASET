"""Record what the surface station receives: video segments + per-frame timestamps + telemetry, then hand
each finished segment to Stage A (evidence copy, SHA-256, manifest) like any recorded inspection video.

    uwinspect acquire --source D:\\...\\vessel1\\2.mkv --virtual --seconds 60 --out D:\\FYP\\workspace\\acquired
    uwinspect acquire --source rtsp://192.168.2.2:8554/cam --seconds 600 --segment 120     (physical ROV)

A segment is written as <name>.mp4 (frames at their measured times, constant output rate), <name>_frames.csv
(index, t, wall time, telemetry) and <name>.json (source, sizes, dropped/late frames). Recording never
modifies the source; frame timing statistics make gaps visible instead of hiding them.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .sources import VideoSource
from .telemetry import SimulatedTelemetry


def record(src: VideoSource, out_dir: Path, seconds: float, segment_s: float = 120.0, fps_out: float | None = None,
           telemetry=None, name: str = "segment", progress=print) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tel = telemetry
    if fps_out is None:              # keep the source's rate, so the recording plays at the right speed
        fps = src.info().get("nominal_fps") or 0
        fps_out = fps if 1 <= fps <= 120 else 25.0
    segs: list[Path] = []
    writer = rows = seg_path = None
    seg_start, k = 0.0, 0

    def close():
        nonlocal writer
        if writer is None:
            return
        writer.release()
        ts = np.array([r["t"] for r in rows])
        gaps = np.diff(ts) if len(ts) > 1 else np.array([])
        med = float(np.median(gaps)) if len(gaps) else float("nan")
        meta = {"source": src.info() if src.cap is not None else {"spec": str(src.spec), "kind": src.kind},
                "frames": len(rows), "t_first": float(ts[0]) if len(ts) else None,
                "t_last": float(ts[-1]) if len(ts) else None, "median_frame_interval_s": med,
                "gaps_over_3x_median": int((gaps > 3 * med).sum()) if len(gaps) else 0,
                "telemetry": "simulated" if isinstance(tel, SimulatedTelemetry) else ("mavlink" if tel else "none")}
        seg_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with open(seg_path.with_name(seg_path.stem + "_frames.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        segs.append(seg_path)
        progress(f"  segment {seg_path.name}: {len(rows)} frames, gaps {meta['gaps_over_3x_median']}")
        writer = None

    for f in src.frames():
        if f.t > seconds:
            break
        if writer is None or f.t - seg_start >= segment_s:
            close()
            seg_start = f.t
            seg_path = out_dir / f"{name}_{k:03d}.mp4"
            k += 1
            h, w = f.image.shape[:2]
            writer = cv2.VideoWriter(str(seg_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
            rows = []
        writer.write(f.image)
        row = {"index": f.index, "t": round(f.t, 4), "wall_time": round(f.wall_time, 4)}
        if tel is not None:
            s = tel.at(f.t) if isinstance(tel, SimulatedTelemetry) else tel.poll()
            row.update({k2: v for k2, v in s.row().items() if k2 != "t"})
        rows.append(row)
    close()
    return segs
