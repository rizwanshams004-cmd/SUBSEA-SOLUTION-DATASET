"""Stage A - Video ingestion and evidence preservation.

Implements the approach report, Stage A:
 1. copy the recording into a read-only original/ folder (never overwritten)
 2. read codec, resolution, frame rate, duration, time base, colour format and
    any audio / telemetry streams with ffprobe
 3. create a unique inspection ID and a file hash of the source
 4. index every decoded frame with its source frame number and PTS
 5. write a JSON manifest describing the video and the processing step

Acceptance checks (all recorded in the manifest):
 * the copied original has the same hash as the source
 * decoded frame count agrees with container metadata (when it is stored)
 * decoded duration agrees with metadata duration
 * timestamps are strictly increasing (every frame is traceable)
"""
from __future__ import annotations

import csv
import os
import shutil
import stat
from datetime import datetime
from pathlib import Path

import numpy as np

from . import video_io
from .config import PipelineConfig
from .provenance import Manifest, check, file_hash, utc_now, write_json

SUBDIRS = ("original", "metadata", "clips", "selected", "annotations",
           "roi_pairs", "metrics", "manifests")


def ingest(source: str | Path, workspace: str | Path, cfg: PipelineConfig | None = None,
           inspection_id: str | None = None) -> Path:
    cfg = cfg or PipelineConfig()
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    started = utc_now()
    algo = cfg.ingest.hash_algorithm

    src_hash = file_hash(source, algo)
    if inspection_id is None:
        inspection_id = f"insp_{datetime.now():%Y%m%d_%H%M%S}_{src_hash[:8]}"
    root = Path(workspace).resolve() / inspection_id
    if root.exists():
        raise FileExistsError(f"{root} already exists; inspections are never overwritten")
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True)

    # 1. evidence copy ---------------------------------------------------------
    original = root / "original" / source.name
    shutil.copy2(source, original)
    copy_hash = file_hash(original, algo)
    if cfg.ingest.make_original_read_only:
        os.chmod(original, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)

    # 2. metadata ---------------------------------------------------------------
    raw_probe = video_io.probe(original)
    info, summary = video_io.summarize(raw_probe)
    write_json(root / "metadata" / "ffprobe_raw.json", raw_probe)
    write_json(root / "metadata" / "source.json", {
        "inspection_id": inspection_id,
        "source_path_at_ingest": str(source),
        "original_relpath": original.relative_to(root).as_posix(),
        "hash_algorithm": algo,
        "hash": src_hash,
        "size_bytes": original.stat().st_size,
        **summary,
        "note": "'original' = decoded, unenhanced camera frames; not sensor RAW "
                "unless the camera records a RAW format.",
    })

    # 4. frame / timestamp index ----------------------------------------------
    rows = video_io.frame_index(original, info.stream_index)
    index_path = root / "metadata" / "frame_index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["frame_idx"])
        writer.writeheader()
        writer.writerows(rows)

    checks, timing = _acceptance_checks(rows, info, src_hash, copy_hash, cfg)
    write_json(root / "metadata" / "timing.json", timing)

    # 5. manifest ---------------------------------------------------------------
    manifest = Manifest(root)
    manifest.set_source(filename=source.name, original_relpath=original.relative_to(root).as_posix(),
                        hash_algorithm=algo, hash=src_hash, size_bytes=original.stat().st_size,
                        width=info.width, height=info.height, codec=info.codec,
                        frame_count=len(rows))
    manifest.add_step(
        "stage_a_ingest", params={"ingest": cfg.to_dict()["ingest"]},
        outputs=[original, root / "metadata/source.json", root / "metadata/ffprobe_raw.json",
                 index_path, root / "metadata/timing.json"],
        checks=checks, started_utc=started,
        notes="Original copied byte-for-byte and set read-only. No resizing or re-encoding.",
    )
    return root


def _acceptance_checks(rows, info, src_hash, copy_hash, cfg):
    checks = [check("original_hash_matches_source", src_hash == copy_hash,
                    "hash of evidence copy equals hash of the source file",
                    source_hash=src_hash, copy_hash=copy_hash)]
    n = len(rows)
    checks.append(check("frames_decoded", n > 0, f"{n} frames decoded", frame_count=n))
    if info.nb_frames is not None:
        checks.append(check("frame_count_matches_metadata", n == info.nb_frames,
                            "decoded frames vs container nb_frames",
                            decoded=n, metadata=info.nb_frames))
    else:
        checks.append(check("frame_count_matches_metadata", True,
                            "container does not store nb_frames; skipped", decoded=n))

    pts = np.array([r["pts_time"] for r in rows if r["pts_time"] is not None], float)
    monotonic = pts.size == n and bool(np.all(np.diff(pts) > 0))
    checks.append(check("timestamps_strictly_increasing", monotonic,
                        "every frame has a unique, increasing PTS",
                        frames_with_pts=int(pts.size)))
    timing: dict = {"frame_count": n}
    if pts.size >= 2:
        dt = np.diff(pts)
        period = float(np.median(dt))
        decoded_duration = float(pts[-1] - pts[0] + period)
        cv = float(np.std(dt) / np.mean(dt)) if np.mean(dt) > 0 else 0.0
        timing.update({
            "first_pts_time": float(pts[0]), "last_pts_time": float(pts[-1]),
            "median_frame_period_s": period, "estimated_fps": 1.0 / period if period else None,
            "decoded_duration_s": decoded_duration,
            "frame_interval_cv": cv,
            "variable_frame_rate": cv > 0.01,
            "max_gap_s": float(dt.max()), "gaps_over_2x_period": int(np.sum(dt > 2 * period)),
        })
        if info.duration_s:
            tol = cfg.ingest.duration_tolerance_s + period
            diff = abs(decoded_duration - info.duration_s)
            checks.append(check("duration_matches_metadata", diff <= tol,
                                "decoded duration vs metadata duration",
                                decoded_s=decoded_duration, metadata_s=info.duration_s,
                                tolerance_s=tol))
        checks.append(check("no_dropped_frame_gaps", timing["gaps_over_2x_period"] == 0,
                            "frame intervals larger than 2x median indicate dropped frames",
                            gaps=timing["gaps_over_2x_period"]))
    return checks, timing


def verify(inspection_root: str | Path) -> dict:
    """Re-hash the evidence copy and compare with the hash stored at ingest."""
    from .provenance import read_json
    root = Path(inspection_root)
    src = read_json(root / "metadata" / "source.json")
    current = file_hash(root / src["original_relpath"], src["hash_algorithm"])
    return {"inspection_id": src["inspection_id"], "stored_hash": src["hash"],
            "current_hash": current, "unchanged": current == src["hash"]}
