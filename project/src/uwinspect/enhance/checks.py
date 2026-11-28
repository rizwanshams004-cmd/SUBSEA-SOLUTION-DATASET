"""Quick safety checks for a candidate branch (Stage C). Stage E adds RAFT-aligned
temporal error, feature matching and detection metrics; these checks only catch
the obvious failures early.

structure     SSIM *structure* term s = (sxy + C3)/(sx sy + C3), Wang et al. (2004).
              It ignores brightness and contrast changes (which enhancement is
              SUPPOSED to make) and drops when texture is destroyed, smeared or
              invented. 1.0 = same structure.
edge_recall   fraction of the original's Canny edges that still exist (within
              1 px) after enhancement. Low = cracks or boundaries were lost.
new_edges     enhanced-only edges / original edges. Not automatically bad: it
              can be revealed detail or amplified noise. Reported, judged in Stage E.
clipping      extra fraction of pixels pushed to pure black/white (lost detail).
flicker       extra frame-to-frame change of mean L and mean (a,b) that is NOT
              present in the original video: the branch itself is flickering.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def structure_similarity(orig: np.ndarray, enh: np.ndarray) -> float:
    """Texture-aware structure term over the ORIGINAL's textured windows.
    A completely flat original has nothing to preserve -> 1.0."""
    import math
    from ..quality.temporal import ssim_structure
    s = ssim_structure(_gray(orig), _gray(enh), mode="ref")
    return 1.0 if math.isnan(s) else s


def _canny_auto(gray_u8: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray_u8, (5, 5), 1.0)
    med = float(np.median(blurred))
    return cv2.Canny(blurred, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)) or 1)


def edge_stats(orig: np.ndarray, enh: np.ndarray) -> dict[str, float]:
    eo = _canny_auto(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)) > 0
    ee = _canny_auto(cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)) > 0
    k = np.ones((3, 3), np.uint8)
    ee_d = cv2.dilate(ee.astype(np.uint8), k) > 0
    eo_d = cv2.dilate(eo.astype(np.uint8), k) > 0
    n_o = int(eo.sum())
    recall = float((eo & ee_d).sum() / n_o) if n_o else 1.0
    new = float((ee & ~eo_d).sum() / max(n_o, 1))
    return {"edge_recall": recall, "new_edge_ratio": new, "edges_original": n_o}


def clipped_fraction(bgr: np.ndarray) -> float:
    return float(((bgr <= 1) | (bgr >= 254)).any(axis=2).mean())


def mean_lab(bgr_small: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr_small.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return lab.reshape(-1, 3).mean(0)


def extra_flicker(orig_lab: np.ndarray, enh_lab: np.ndarray) -> dict[str, float]:
    """orig_lab / enh_lab: (N,3) per-frame mean Lab. Returns the mean extra change."""
    if len(orig_lab) < 2:
        return {"extra_flicker_l": 0.0, "extra_flicker_ab": 0.0}
    do, de = np.diff(orig_lab, axis=0), np.diff(enh_lab, axis=0)
    extra = np.abs(de - do)
    return {"extra_flicker_l": float(extra[:, 0].mean()),
            "extra_flicker_ab": float(np.hypot(extra[:, 1], extra[:, 2]).mean())}


def judge(summary: dict, cfg) -> tuple[bool, list[str]]:
    """Apply SafetyConfig limits. Returns (passed, reasons for failure)."""
    fails = []
    if summary["structure"] < cfg.min_structure:
        fails.append(f"structure {summary['structure']:.3f} < {cfg.min_structure}")
    if summary["edge_recall"] < cfg.min_edge_recall:
        fails.append(f"edge recall {summary['edge_recall']:.3f} < {cfg.min_edge_recall}")
    if summary["new_clipping"] > cfg.max_new_clipping:
        fails.append(f"new clipping {summary['new_clipping']:.3f} > {cfg.max_new_clipping}")
    if summary["extra_flicker_l"] > cfg.max_extra_flicker_l:
        fails.append(f"brightness flicker {summary['extra_flicker_l']:.2f} > {cfg.max_extra_flicker_l}")
    if summary["extra_flicker_ab"] > cfg.max_extra_flicker_ab:
        fails.append(f"colour flicker {summary['extra_flicker_ab']:.2f} > {cfg.max_extra_flicker_ab}")
    return not fails, fails
