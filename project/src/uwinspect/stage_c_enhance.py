"""Stage C - Selective video enhancement.

For every clip from Stage B:
  1. clip-level colour statistics: per-frame linear-light channel means ->
     bounded grey-world gains -> zero-phase temporal smoothing inside the clip
  2. every AVAILABLE branch processes the clip (core + context frames)
  3. safety checks per branch: structure, edge recall, new clipping, extra flicker
  4. preliminary selection: follow the Stage B hint, take the first branch that
     passes every check, otherwise fall back towards 'original'
Unavailable branches (deep models without official code/weights) are recorded
with the reason, never silently skipped.

The selection here is preliminary. Stage E makes the final, evidence-based choice.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import video_io
from .config import PipelineConfig
from .enhance import checks as chk
from .enhance.branches import ClipContext, all_branches
from .enhance.colour import channel_means_linear, greyworld_gains, smooth_gains
from .enhance.windowing import SlidingWindow
from .provenance import Manifest, check, file_hash, read_json, utc_now, write_json
from .quality.indicators import resize_to_width
from .quality.uw_metrics import uciqe, uiqm

from .enhance.selector import PREFERENCE  # single source of truth for the selection rule


def enhance(inspection_root: str | Path, cfg: PipelineConfig | None = None,
            branch_names: list[str] | None = None, clip_ids: list[str] | None = None,
            progress: Callable[[str], None] | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    ec = cfg.enhance
    root = Path(inspection_root).resolve()
    started = utc_now()
    say = progress or (lambda msg: None)
    src = read_json(root / "metadata" / "source.json")
    table = read_json(root / "clips" / "clips.json")
    fps, clips = table["fps"], table["clips"]
    if clip_ids:
        clips = [c for c in clips if c["clip_id"] in clip_ids]
    v = src["video"]
    video_path = root / src["original_relpath"]

    branches = [b for b in all_branches(ec) if not branch_names or b.name in branch_names]
    availability = {b.name: b.available() for b in branches}
    active = [b for b in branches if availability[b.name][0]]
    say(f"branches available: {[b.name for b in active]}; "
        f"unavailable: {[n for n, (ok, _) in availability.items() if not ok]}")

    # pass 1: colour statistics --------------------------------------------------
    t0 = time.perf_counter()
    means = []
    for idx, frame in video_io.VideoDecoder(video_path, v["width"], v["height"], v["stream_index"]):
        means.append(channel_means_linear(resize_to_width(frame, 480), ec.wb_trim_percent))
    means = np.array(means)
    say(f"pass 1 (colour statistics) {len(means)} frames in {time.perf_counter() - t0:.1f}s")

    contexts, states = {}, {}
    for c in clips:
        a, b = c["context_start_frame"], c["context_end_frame"]
        raw, notes = [], set()
        for i in range(a, b):
            g, n = greyworld_gains(means[i], ec)
            raw.append(g)
            notes.update(n)
        raw = np.array(raw)
        smooth = smooth_gains(raw, fps, ec.gain_smoothing_s)
        noise = c["median"].get("noise_sigma") or 0.0
        ctx = ClipContext(c["clip_id"], fps, (a, b), smooth, sorted(notes), noise,
                          {"raw_gains": raw})
        contexts[c["clip_id"]] = ctx
        for br in active:
            states[(c["clip_id"], br.name)] = br.prepare(ctx)

    # pass 2: apply branches ---------------------------------------------------------
    t0 = time.perf_counter()
    writers: dict[tuple[str, str], video_io.VideoWriter] = {}
    lab_series = {(c["clip_id"], b.name): [] for c in clips for b in active}
    orig_lab = {c["clip_id"]: [] for c in clips}
    kf_metrics: dict[tuple[str, str], list[dict]] = {k: [] for k in lab_series}
    kf_files: dict[tuple[str, str], list[str]] = {k: [] for k in lab_series}
    kf_set = {c["clip_id"]: set(c["keyframes"]) for c in clips}
    frames_done = {k: 0 for k in lab_series}
    timing = {b.name: 0.0 for b in active}
    windows: dict[tuple[str, str], SlidingWindow] = {
        (c["clip_id"], b.name): SlidingWindow(b.window // 2)
        for c in clips for b in active if getattr(b, "window", 1) > 1}

    def emit(c, br, idx, frame, out):
        """Record one enhanced frame (frames arrive in order per clip and branch)."""
        cid, key = c["clip_id"], (c["clip_id"], br.name)
        frames_done[key] += 1
        if ec.store == "full" and br.name != "original":
            if key not in writers:
                writers[key] = video_io.VideoWriter(
                    root / "clips" / cid / br.name / "clip.mkv", v["width"], v["height"], fps)
            writers[key].write(out)
        if c["start_frame"] <= idx < c["end_frame"]:
            lab_series[key].append(chk.mean_lab(resize_to_width(out, 240)))
        if idx in kf_set[cid]:
            kf_files[key].append(_save_keyframe(root, cid, br.name, idx, out))
            kf_metrics[key].append(_keyframe_metrics(resize_to_width(frame, cfg.analysis.analysis_width),
                                                     frame, out, cfg, idx))

    def run_window(c, br, items):
        key = (c["clip_id"], br.name)
        for src_idx, centre, frames in items:
            t1 = time.perf_counter()
            out = br.apply_window(frames, states[key])
            timing[br.name] += time.perf_counter() - t1
            emit(c, br, src_idx, centre, out)

    for idx, frame in video_io.VideoDecoder(video_path, v["width"], v["height"], v["stream_index"]):
        owners = [c for c in clips if c["context_start_frame"] <= idx < c["context_end_frame"]]
        if not owners:
            continue
        for c in owners:
            cid = c["clip_id"]
            if c["start_frame"] <= idx < c["end_frame"]:
                orig_lab[cid].append(chk.mean_lab(resize_to_width(frame, 240)))
            for br in active:
                key = (cid, br.name)
                if key in windows:  # video model: needs neighbouring frames
                    run_window(c, br, windows[key].push(idx, frame))
                    continue
                t1 = time.perf_counter()
                out = br.apply(frame, idx - c["context_start_frame"], states[key])
                timing[br.name] += time.perf_counter() - t1
                emit(c, br, idx, frame, out)
            if idx == c["context_end_frame"] - 1:
                for br in active:
                    if (cid, br.name) in windows:
                        run_window(c, br, windows[(cid, br.name)].flush())
                    w = writers.pop((cid, br.name), None)
                    if w:
                        w.close()
        if idx % 50 == 0:
            say(f"pass 2 frame {idx}")
    for w in writers.values():
        w.close()
    say(f"pass 2 (enhancement) done in {time.perf_counter() - t0:.1f}s")

    # summaries, checks, selection ---------------------------------------------------
    results = []
    for c in clips:
        cid = c["clip_id"]
        ctx = contexts[cid]
        _write_gains(root / "clips" / cid / "gains.csv", ctx)
        branch_rows = {}
        for br in branches:
            ok, why = availability[br.name]
            row = {"branch": br.name, "available": ok, "unavailable_reason": why,
                   "description": br.describe()}
            if ok:
                key = (cid, br.name)
                km = kf_metrics[key]
                summ = {m: float(np.mean([k[m] for k in km])) if km else None
                        for m in ("structure", "edge_recall", "new_edge_ratio", "new_clipping",
                                  "uciqe", "uiqm")}
                summ.update(chk.extra_flicker(np.array(orig_lab[cid]), np.array(lab_series[key])))
                passed, fails = chk.judge(summ, cfg.safety) if km else (False, ["no keyframes"])
                row.update(metrics=summ, keyframe_metrics=km, keyframes=kf_files[key],
                           passed=passed, failures=fails, frames_processed=frames_done[key])
                if ec.store == "full" and br.name != "original":
                    row["video"] = f"clips/{cid}/{br.name}/clip.mkv"
                elif br.name == "original":
                    row["video"] = src["original_relpath"] + \
                        f"#frames={c['context_start_frame']}-{c['context_end_frame']}"
            branch_rows[br.name] = row
            write_json(root / "clips" / cid / br.name / "branch.json", row)
        selection = _select(c, branch_rows)
        write_json(root / "clips" / cid / "selection.json", selection)
        results.append({"clip": c, "context": {"gain_notes": ctx.gain_notes,
                                               "noise_sigma": ctx.noise_sigma},
                        "branches": branch_rows, "selection": selection})

    write_json(root / "selected" / "selection.json", {
        "note": "Preliminary Stage C selection; final choice is made in Stage E.",
        "clips": [{"clip_id": r["clip"]["clip_id"], **r["selection"]} for r in results]})

    from .report import build_stage_c_report
    say("building visual report")
    report_files = build_stage_c_report(root, results, active, cfg, fps)

    # manifest ------------------------------------------------------------------------
    expected = {(c["clip_id"], b.name): c["context_end_frame"] - c["context_start_frame"]
                for c in clips for b in active}
    checks = [
        check("every_branch_processed_every_frame",
              all(frames_done[k] == n for k, n in expected.items()),
              "frames processed per (clip, branch) equals clip context length"),
        check("every_clip_has_selection", all("selected_branch" in r["selection"] for r in results),
              "each clip has a selected branch or keeps the original"),
        check("original_unchanged",
              file_hash(video_path, src["hash_algorithm"]) == src["hash"],
              "evidence hash unchanged after enhancement"),
    ]
    ms_per_frame = {n: 1000 * t / max(1, sum(v_ for (c_, b_), v_ in frames_done.items() if b_ == n))
                    for n, t in timing.items()}
    outputs = [root / "selected" / "selection.json", *report_files]
    for r in results:
        cid = r["clip"]["clip_id"]
        outputs += [root / "clips" / cid / "selection.json", root / "clips" / cid / "gains.csv"]
        for name, row in r["branches"].items():
            outputs.append(root / "clips" / cid / name / "branch.json")
            if row.get("video", "").endswith(".mkv"):
                outputs.append(root / row["video"])
    Manifest(root).add_step(
        "stage_c_enhance",
        params={"enhance": cfg.to_dict()["enhance"], "safety": cfg.to_dict()["safety"],
                "branches_requested": [b.name for b in branches],
                "availability": {k: {"available": a, "reason": r} for k, (a, r) in availability.items()},
                "preference": PREFERENCE},
        outputs=outputs, checks=checks, started_utc=started,
        notes="Selection is preliminary; final selection in Stage E.")
    return {"root": str(root), "results": results, "checks": checks,
            "ms_per_frame": ms_per_frame, "report": str(root / "report" / "stage_c_report.html")}


def _select(clip: dict, rows: dict) -> dict:
    hint = clip["initial_branch_hint"]
    trace = []
    for name in PREFERENCE[hint]:
        row = rows.get(name)
        if row is None:
            trace.append(f"{name}: not requested")
        elif not row["available"]:
            trace.append(f"{name}: unavailable ({row['unavailable_reason']})")
        elif not row["passed"]:
            trace.append(f"{name}: rejected ({'; '.join(row['failures'])})")
        else:
            trace.append(f"{name}: accepted")
            # approach: if every enhancement candidate was rejected and we fall back to
            # the original, a human must review the clip
            fell_back = name == "original" and any(": rejected" in t for t in trace)
            return {"selected_branch": name, "hint": hint, "trace": trace,
                    "needs_human_review": hint.endswith("human_review") or fell_back}
    return {"selected_branch": "original", "hint": hint, "trace": trace + ["fallback: original"],
            "needs_human_review": True}


def _save_keyframe(root: Path, cid: str, branch: str, idx: int, img: np.ndarray) -> str:
    path = root / "clips" / cid / branch / "keyframes" / f"f{idx:07d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path.relative_to(root).as_posix()


def _keyframe_metrics(small_o, frame, out, cfg, idx) -> dict:
    small_e = resize_to_width(out, cfg.analysis.analysis_width)
    m = {"frame": idx, "structure": chk.structure_similarity(small_o, small_e)}
    m.update(chk.edge_stats(small_o, small_e))
    m["new_clipping"] = max(0.0, chk.clipped_fraction(out) - chk.clipped_fraction(frame))
    m["uciqe"] = uciqe(small_e)["uciqe"]
    m["uiqm"] = uiqm(small_e, cfg.analysis.uiqm_block, cfg.analysis.uiqm_alpha)["uiqm"]
    return m


def _write_gains(path: Path, ctx: ClipContext) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ctx.extra["raw_gains"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source_frame", "raw_gain_b", "raw_gain_g", "raw_gain_r",
                    "gain_b", "gain_g", "gain_r"])
        for j, (r, s) in enumerate(zip(raw, ctx.gains)):
            w.writerow([ctx.frame_range[0] + j, *np.round(r, 5), *np.round(s, 5)])
