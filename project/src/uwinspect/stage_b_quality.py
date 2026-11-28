"""Stage B - Clip formation and quality analysis.

Single decoding pass over the evidence copy:
  per frame   : focus, exposure, clipping, colour cast, contrast, noise, haze proxy,
                UCIQE (every frame), UIQM (every N frames)
  frame pairs : histogram distance, SSIM, mean absolute difference, Farneback
                motion, exact-duplicate digest
then: clip formation -> flags -> clip summaries -> keyframe selection, and a
second pass that exports keyframes (lossless PNG, native resolution) and,
optionally, each clip's original branch as lossless FFV1 video.

Duplicates and bad frames are FLAGGED, never deleted (evidence is preserved).
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import video_io
from .config import PipelineConfig
from .provenance import Manifest, check, file_hash, read_json, utc_now, write_json
from .quality import indicators as ind
from .quality import segmentation as seg
from .quality import temporal as tmp
from .quality import uw_metrics as uw


def _load_index(root: Path) -> list[dict]:
    with open(root / "metadata" / "frame_index.csv", encoding="utf-8") as fh:
        return [{"frame_idx": int(r["frame_idx"]),
                 "pts_time": float(r["pts_time"]) if r["pts_time"] else None,
                 "pts": int(r["pts"]) if r["pts"] else None}
                for r in csv.DictReader(fh)]


def measure_frames(root: Path, cfg: PipelineConfig,
                   progress: Callable[[int, int], None] | None = None) -> tuple[list[dict], dict]:
    src = read_json(root / "metadata" / "source.json")
    v = src["video"]
    index = _load_index(root)
    a = cfg.analysis
    dec = video_io.VideoDecoder(root / src["original_relpath"], v["width"], v["height"],
                                v["stream_index"])
    rows: list[dict] = []
    prev_gray = prev_hist = prev_digest = None
    t0 = time.perf_counter()
    for idx, frame in dec:
        small = ind.resize_to_width(frame, a.analysis_width)
        r: dict = {"frame_idx": idx,
                   "pts_time": index[idx]["pts_time"] if idx < len(index) else None}
        r.update(ind.frame_indicators(frame, small, a))
        r.update(uw.uciqe(small))
        if idx % a.uiqm_every_n == 0:
            r.update(uw.uiqm(small, block=a.uiqm_block, alpha=a.uiqm_alpha))
        gray = cv2.cvtColor(ind.resize_to_width(small, a.motion_width), cv2.COLOR_BGR2GRAY)
        hist = tmp.hsv_histogram(small)
        digest = tmp.frame_digest(frame)
        if prev_gray is None:
            r.update(hist_dist=math.nan, ssim_prev=math.nan, struct_prev=math.nan, mad_prev=math.nan,
                     motion_global=math.nan, motion_residual_p90=math.nan, exact_duplicate=False)
        else:
            r["hist_dist"] = tmp.histogram_distance(prev_hist, hist)
            r["ssim_prev"] = tmp.ssim(prev_gray, gray)
            r["struct_prev"] = tmp.ssim_structure(prev_gray, gray)
            r["mad_prev"] = float(np.abs(gray.astype(np.int16) - prev_gray).mean())
            r.update(tmp.flow_stats(prev_gray, gray))
            r["exact_duplicate"] = digest == prev_digest
        rows.append(r)
        prev_gray, prev_hist, prev_digest = gray, hist, digest
        if progress and idx % 50 == 0:
            progress(idx + 1, len(index))
    elapsed = time.perf_counter() - t0
    stats = {"frames_decoded": len(rows), "frames_indexed": len(index),
             "seconds": elapsed, "frames_per_second": len(rows) / elapsed if elapsed else None}
    return rows, stats


def analyze(inspection_root: str | Path, cfg: PipelineConfig | None = None,
            export_raw_clips: bool = False,
            progress: Callable[[int, int], None] | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    root = Path(inspection_root).resolve()
    started = utc_now()
    src = read_json(root / "metadata" / "source.json")
    timing = read_json(root / "metadata" / "timing.json")
    fps = timing.get("estimated_fps") or src["video"].get("avg_frame_rate") or 30.0

    rows, stats = measure_frames(root, cfg, progress)
    clips = seg.form_clips(rows, fps, cfg.segmentation)
    seg.apply_flags(rows, clips, cfg.flags)
    summaries = [seg.summarize_clip(rows, c, cfg.flags) for c in clips]
    for s in summaries:
        s["keyframes"] = seg.select_keyframes(rows, s, cfg.keyframes.per_clip)

    # outputs -------------------------------------------------------------------
    metrics_csv = root / "metrics" / "frame_quality.csv"
    _write_rows(metrics_csv, rows)
    outputs: list[Path] = [metrics_csv]
    exports = _export_pass(root, src, rows, summaries, fps, cfg, export_raw_clips)
    for s in summaries:
        s["keyframe_files"] = exports["keyframes"].get(s["clip_id"], [])
        s["raw_branch"] = exports["raw"].get(s["clip_id"], {
            "type": "reference", "source": src["original_relpath"],
            "frames": [s["context_start_frame"], s["context_end_frame"]],
            "note": "original branch = frame range of the evidence copy (no duplication)"})
        clip_json = root / "clips" / s["clip_id"] / "clip.json"
        write_json(clip_json, s)
        outputs.append(clip_json)
    clips_json = root / "clips" / "clips.json"
    write_json(clips_json, {"fps": fps, "n_frames": len(rows), "clips": summaries})
    outputs.insert(1, clips_json)
    outputs += exports["files"]

    # acceptance checks ---------------------------------------------------------
    covered = np.zeros(len(rows), int)
    for c in clips:
        covered[c["start_frame"]:c["end_frame"]] += 1
    integrity = file_hash(root / src["original_relpath"], src["hash_algorithm"]) == src["hash"]
    checks = [
        check("decoded_count_matches_index", stats["frames_decoded"] == stats["frames_indexed"],
              "Stage B decode vs Stage A ffprobe frame index", **stats),
        check("every_frame_in_exactly_one_clip", bool(np.all(covered == 1)),
              "clip cores partition the video", n_clips=len(clips)),
        check("keyframes_traceable", all(rows[k]["pts_time"] is not None
                                         for s in summaries for k in s["keyframes"]),
              "every keyframe has a source frame number and timestamp"),
        check("original_unchanged", integrity, "evidence hash unchanged after analysis"),
    ]
    Manifest(root).add_step(
        "stage_b_quality",
        params={k: cfg.to_dict()[k] for k in ("analysis", "flags", "segmentation", "keyframes")}
        | {"export_raw_clips": export_raw_clips},
        outputs=outputs, checks=checks, started_utc=started,
        notes="Indicators on a downscaled analysis copy; exports at native resolution. "
              "Condition labels and branch hints are initial rules pending Stage E validation.")
    return {"root": str(root), "stats": stats, "clips": summaries, "checks": checks}


def _write_rows(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _export_pass(root, src, rows, summaries, fps, cfg, export_raw) -> dict:
    """Second decode: keyframe PNGs (lossless) and optional FFV1 raw clip branches."""
    v = src["video"]
    want_kf = {k: s["clip_id"] for s in summaries for k in s["keyframes"]} \
        if cfg.keyframes.export_png else {}
    result = {"keyframes": {}, "raw": {}, "files": []}
    if not want_kf and not export_raw:
        return result
    writers: dict[str, tuple[video_io.VideoWriter, list]] = {}
    dec = video_io.VideoDecoder(root / src["original_relpath"], v["width"], v["height"],
                                v["stream_index"])
    for idx, frame in dec:
        if idx in want_kf:
            cid = want_kf[idx]
            t = rows[idx]["pts_time"]
            name = f"f{idx:07d}_t{t:.3f}.png" if t is not None else f"f{idx:07d}.png"
            path = root / "clips" / cid / "keyframes" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frame)  # PNG = lossless, native resolution
            result["keyframes"].setdefault(cid, []).append(path.relative_to(root).as_posix())
            result["files"].append(path)
        if export_raw:
            for s in summaries:
                cid = s["clip_id"]
                if s["context_start_frame"] <= idx < s["context_end_frame"]:
                    if cid not in writers:
                        out = root / "clips" / cid / "raw" / "clip.mkv"
                        writers[cid] = (video_io.VideoWriter(out, v["width"], v["height"], fps), [])
                    writers[cid][0].write(frame)
                    writers[cid][1].append(idx)
                elif cid in writers and idx >= s["context_end_frame"]:
                    _close_raw(root, writers.pop(cid), cid, rows, s, result)
    for cid, wr in list(writers.items()):
        _close_raw(root, wr, cid, rows, next(s for s in summaries if s["clip_id"] == cid), result)
    return result


def _close_raw(root, writer_and_frames, cid, rows, s, result) -> None:
    writer, frames = writer_and_frames
    writer.close()
    sidecar = root / "clips" / cid / "raw" / "frames.csv"
    with open(sidecar, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_frame", "source_frame", "pts_time", "is_context"])
        for j, src_idx in enumerate(frames):
            ctx = not (s["start_frame"] <= src_idx < s["end_frame"])
            w.writerow([j, src_idx, rows[src_idx]["pts_time"], int(ctx)])
    result["raw"][cid] = {"type": "ffv1_lossless", "video": writer.path.relative_to(root).as_posix(),
                          "frames_csv": sidecar.relative_to(root).as_posix(),
                          "frames": [frames[0], frames[-1] + 1]}
    result["files"] += [writer.path, sidecar]
