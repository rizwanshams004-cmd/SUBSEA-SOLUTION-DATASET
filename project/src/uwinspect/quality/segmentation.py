"""Clip formation, per-frame flags, clip summaries and keyframe selection.

Clips must contain frames from one scene and one water condition so that a
video enhancement model (UVE-Net, UnDIVE) or clip-level colour statistics are
not mixed across unrelated content (approach report, Stage B).

Boundaries are created by
  * hard cuts  : histogram jump above an ADAPTIVE threshold (local median +
                 k * MAD, robust to slow lighting change) AND low SSIM;
  * drift      : mean CIELab (a,b) moved more than `drift_cast_delta` from the
                 clip's reference colour (gradual water-condition change);
  * max length : keeps clips short enough for windowed video models.
Each clip also stores `overlap_frames` of context on both sides so windowed
video models do not lose temporal context at boundaries.
"""
from __future__ import annotations

import math

import numpy as np

MAD_TO_SIGMA = 1.4826


def find_hard_cuts(hist_dist: np.ndarray, struct_prev: np.ndarray, cfg) -> list[int]:
    """Cut = colour/brightness distribution jumps (histogram, adaptive threshold)
    AND image structure is no longer the same (SSIM structure term). The second
    condition rejects lighting changes (e.g. an LED switching), where the
    histogram jumps but the structure stays the same."""
    n = len(hist_dist)
    d = np.nan_to_num(hist_dist, nan=0.0)
    # nan = both frames textureless: structure cannot veto, the histogram decides
    s = np.nan_to_num(struct_prev, nan=0.0)
    cuts: list[int] = []
    for i in range(1, n):
        lo, hi = max(1, i - cfg.cut_window), min(n, i + cfg.cut_window + 1)
        neigh = np.concatenate([d[lo:i], d[i + 1:hi]])
        if neigh.size == 0:
            continue
        med = float(np.median(neigh))
        mad = float(np.median(np.abs(neigh - med))) * MAD_TO_SIGMA
        thr = max(cfg.cut_min_distance, med + cfg.cut_adaptive_k * mad)
        if d[i] > thr and s[i] < cfg.cut_structure_max:
            if not cuts or i - cuts[-1] > 1:
                cuts.append(i)
    return cuts


def form_clips(rows: list[dict], fps: float, cfg) -> list[dict]:
    n = len(rows)
    if n == 0:
        return []
    hist = np.array([r["hist_dist"] for r in rows], float)
    struct = np.array([r["struct_prev"] for r in rows], float)
    a = np.array([r["mean_a"] for r in rows], float)
    b = np.array([r["mean_b"] for r in rows], float)
    min_len = max(1, round(cfg.min_clip_s * fps))
    max_len = max(min_len + 1, round(cfg.max_clip_s * fps))

    cuts = find_hard_cuts(hist, struct, cfg)
    hard = [0, *cuts, n]
    pieces: list[tuple[int, int, str]] = []
    for h_start, h_end in zip(hard[:-1], hard[1:]):
        reason = "start" if h_start == 0 else "hard_cut"
        sub: list[tuple[int, int, str]] = []
        start = h_start
        ref = _ref_colour(a, b, start, h_end)
        for i in range(h_start + 1, h_end):
            length = i - start
            drift = math.hypot(a[i] - ref[0], b[i] - ref[1])
            split = None
            if length >= max_len:
                split = "max_length"
            elif drift > cfg.drift_cast_delta and length >= min_len and h_end - i >= min_len:
                split = "colour_drift"
            if split:
                sub.append((start, i, reason))
                start, reason = i, split
                ref = _ref_colour(a, b, start, h_end)
        sub.append((start, h_end, reason))
        # a too-short tail created by drift/max-length splitting is merged back;
        # short segments bounded by hard cuts are kept (merging would mix scenes)
        if len(sub) > 1 and sub[-1][1] - sub[-1][0] < min_len:
            last = sub.pop()
            prev = sub.pop()
            sub.append((prev[0], last[1], prev[2]))
        pieces.extend(sub)

    clips = []
    for k, (s, e, why) in enumerate(pieces, start=1):
        clips.append({
            "clip_id": f"clip_{k:04d}",
            "start_frame": s, "end_frame": e,  # core range, end exclusive
            "context_start_frame": max(0, s - cfg.overlap_frames),
            "context_end_frame": min(n, e + cfg.overlap_frames),
            "start_reason": why,
            "n_frames": e - s,
            "t_start_s": rows[s]["pts_time"], "t_end_s": rows[e - 1]["pts_time"],
            "short": (e - s) < min_len,
        })
    return clips


def _ref_colour(a: np.ndarray, b: np.ndarray, start: int, end: int, k: int = 5) -> tuple[float, float]:
    sl = slice(start, min(end, start + k))
    return float(np.median(a[sl])), float(np.median(b[sl]))


FLAG_NAMES = ("blurred", "underexposed", "overexposed", "clipped", "cast_moderate",
              "cast_strong", "low_contrast", "noisy", "hazy", "duplicate", "high_motion")


def apply_flags(rows: list[dict], clips: list[dict], cfg) -> None:
    """Add boolean flag columns in place. Blur is judged RELATIVE to the clip
    median (two focus operators must agree), because absolute focus values depend
    on scene content, contrast and noise (Pertuz et al. 2013)."""
    for clip in clips:
        sl = range(clip["start_frame"], clip["end_frame"])
        med_t = float(np.median([rows[i]["focus_tenengrad"] for i in sl])) or 1e-9
        med_l = float(np.median([rows[i]["focus_lapv"] for i in sl])) or 1e-9
        for i in sl:
            r = rows[i]
            r["focus_rel"] = r["focus_tenengrad"] / med_t
            r["blurred"] = (r["focus_tenengrad"] < cfg.blur_relative * med_t
                            and r["focus_lapv"] < cfg.blur_relative * med_l)
            r["clip_id"] = clip["clip_id"]
    for r in rows:
        r["underexposed"] = r["mean_l"] < cfg.dark_mean_l or r["dark_frac"] > cfg.dark_fraction
        r["overexposed"] = r["bright_frac"] > cfg.bright_fraction
        r["clipped"] = max(r["clip_high_frac"], r["clip_low_frac"]) > cfg.clipped_fraction
        r["cast_strong"] = r["cast_strength"] >= cfg.cast_strong
        r["cast_moderate"] = cfg.cast_moderate <= r["cast_strength"] < cfg.cast_strong
        r["low_contrast"] = r["rms_contrast"] < cfg.low_contrast_rms
        r["noisy"] = r["noise_sigma"] > cfg.noise_sigma
        r["hazy"] = (r["udcp_mean"] > cfg.haze_udcp
                     and r["percentile_contrast"] < cfg.haze_max_contrast)
        r["duplicate"] = bool(r["exact_duplicate"]) or (
            r["ssim_prev"] >= cfg.duplicate_ssim and r["mad_prev"] <= cfg.duplicate_mad)
        r["high_motion"] = (r["motion_global"] or 0.0) > cfg.high_motion


SUMMARY_KEYS = ("mean_l", "rms_contrast", "local_contrast", "cast_strength", "cast_hue_deg",
                "red_ratio", "udcp_mean", "black_level", "noise_sigma", "focus_tenengrad",
                "motion_global", "motion_residual_p90", "uciqe", "uiqm")


def summarize_clip(rows: list[dict], clip: dict, flag_cfg) -> dict:
    from .indicators import cast_label
    sel = rows[clip["start_frame"]:clip["end_frame"]]
    med = {}
    for key in SUMMARY_KEYS:
        vals = np.array([r.get(key, np.nan) for r in sel], float)
        vals = vals[np.isfinite(vals)]
        med[key] = float(np.median(vals)) if vals.size else None
    frac = {f: float(np.mean([bool(r[f]) for r in sel])) for f in FLAG_NAMES}
    mean_a = float(np.median([r["mean_a"] for r in sel]))
    mean_b = float(np.median([r["mean_b"] for r in sel]))
    cast = cast_label(mean_a, mean_b, flag_cfg.cast_moderate)

    reasons = []
    capture_bad = frac["underexposed"] + frac["overexposed"]
    if capture_bad > 0.5 or frac["blurred"] > 0.5:
        condition = "poor_capture"
        reasons.append("majority of frames under/over-exposed or blurred")
    else:
        strong = frac["cast_strong"] > 0.5
        weak_vis = frac["low_contrast"] > 0.5 or frac["hazy"] > 0.5
        moderate = (frac["cast_moderate"] + frac["cast_strong"]) > 0.5
        if strong and weak_vis:
            condition = "strong_degradation"
            reasons.append(f"strong {cast} cast with low contrast / haze")
        elif moderate or weak_vis:
            condition = "moderate_degradation"
            if moderate:
                reasons.append(f"{cast} colour cast")
            if frac["low_contrast"] > 0.5:
                reasons.append("low contrast")
            if frac["hazy"] > 0.5:
                reasons.append("haze/backscatter proxy high")
        else:
            condition = "clear"
            reasons.append("no dominant degradation flag")
    # Initial hypothesis taken from the approach report's production table.
    # It is NOT a decision: Stage E must confirm it on benchmark clips.
    hint = {"clear": "original", "moderate_degradation": "conservative",
            "strong_degradation": "uvenet", "poor_capture": "original+human_review"}[condition]
    return {**clip, "median": med, "flag_fraction": frac, "dominant_cast": cast,
            "condition": condition, "condition_reasons": reasons,
            "initial_branch_hint": hint}


def select_keyframes(rows: list[dict], clip: dict, per_clip: int) -> list[int]:
    """Sharpest usable frame in each of `per_clip` equal temporal bins."""
    s, e = clip["start_frame"], clip["end_frame"]
    edges = np.linspace(s, e, per_clip + 1).round().astype(int)
    chosen = []
    bad = ("duplicate", "underexposed", "overexposed", "blurred")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        idx = [i for i in range(lo, hi) if not any(rows[i][f] for f in bad)]
        if not idx:
            idx = [i for i in range(lo, hi) if not rows[i]["duplicate"]] or list(range(lo, hi))
        chosen.append(max(idx, key=lambda i: rows[i]["focus_tenengrad"]))
    return sorted(set(chosen))
