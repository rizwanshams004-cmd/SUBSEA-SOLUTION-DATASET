"""Frame-to-frame measurements: similarity, histogram change and motion.

SSIM    Wang, Bovik, Sheikh & Simoncelli (2004), IEEE TIP 13(4). Gaussian
        window sigma=1.5, K1=0.01, K2=0.03, as in the paper.
Hist    Bhattacharyya distance between normalised HSV histograms; the usual
        basis of shot-boundary detection.
Motion  Farneback (2003) dense optical flow. It is used here only for coarse
        motion statistics during clip formation. The temporal-stability
        evaluation of enhanced video (Stage E) will use RAFT (Teed & Deng 2020).
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np


def ssim(x: np.ndarray, y: np.ndarray, data_range: float = 255.0) -> float:
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    blur = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)  # noqa: E731
    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    num = (2 * mx * my + c1) * (2 * sxy + c2)
    den = (mx * mx + my * my + c1) * (sxx + syy + c2)
    return float((num / den).mean())


def ssim_structure(x: np.ndarray, y: np.ndarray, mode: str = "union",
                   data_range: float = 255.0) -> float:
    """Texture-aware SSIM structure term (Wang et al. 2004: s = (sxy + C3)/(sx sy + C3)).

    Invariant to brightness and contrast changes. Used (a) to tell a scene cut
    from a lighting change and (b) to check that enhancement keeps texture.

    Problem found during validation: in FLAT windows (local variance < C3) the
    constant C3 dominates and s -> 1 whatever the content, so hazy, textureless
    underwater frames look 'structurally identical' to anything (a real cut
    scored 0.55-0.80). Therefore only windows with real texture are scored:
      textured in both                    -> s
      textured in one only (texture lost
      or appeared)                        -> 0
      flat in both                        -> excluded
    mode "union": windows textured in x OR y (cut detection)
    mode "ref"  : windows textured in x (the reference/original). Texture newly
                  revealed by enhancement is not penalised here; it is reported
                  separately as new_edge_ratio.
    Returns nan if fewer than 0.5 % of windows are textured.
    """
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    c3 = (0.03 * data_range) ** 2 / 2
    blur = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)  # noqa: E731
    mx, my = blur(x), blur(y)
    vx = np.maximum(blur(x * x) - mx * mx, 0)
    vy = np.maximum(blur(y * y) - my * my, 0)
    sxy = blur(x * y) - mx * my
    s = (sxy + c3) / (np.sqrt(vx * vy) + c3)
    tx, ty = vx > c3, vy > c3
    both = tx & ty
    # "texture lost/appeared" only when one side is CLEARLY textured (var > 4*C3,
    # i.e. sigma > 2*sqrt(C3)) and the other is flat; borderline windows are
    # skipped so that a global brightness/contrast change (lighting) is not
    # mistaken for lost texture (found in validation: 40 % dimming -> 0.32).
    lost = (vx > 4 * c3) & ~ty
    gained = (vy > 4 * c3) & ~tx
    include = both | lost | (gained if mode == "union" else False)
    if include.mean() < 0.005:
        return float("nan")
    return float(np.where(both, s, 0.0)[include].mean())


def hsv_histogram(bgr_u8: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).ravel()
    return np.concatenate([hs / max(hs.sum(), 1), v / max(v.sum(), 1)]).astype(np.float32)


def histogram_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    n = 256  # 16x16 HS part, then 32-bin V part
    d_hs = cv2.compareHist(h1[:n], h2[:n], cv2.HISTCMP_BHATTACHARYYA)
    d_v = cv2.compareHist(h1[n:], h2[n:], cv2.HISTCMP_BHATTACHARYYA)
    return float(0.5 * (d_hs + d_v))


def flow_stats(prev_gray: np.ndarray, gray: np.ndarray) -> dict[str, float]:
    """Global (camera) motion and residual (local, e.g. plume/bubble) motion,
    both as a fraction of the frame width per frame."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, pyr_scale=0.5, levels=3,
                                        winsize=15, iterations=3, poly_n=5, poly_sigma=1.2,
                                        flags=0)
    w = gray.shape[1]
    med = np.median(flow.reshape(-1, 2), axis=0)
    global_mag = float(np.hypot(*med)) / w
    residual = np.hypot(flow[..., 0] - med[0], flow[..., 1] - med[1])
    return {"motion_global": global_mag,
            "motion_residual_p90": float(np.percentile(residual, 90)) / w}


def frame_digest(frame: np.ndarray) -> str:
    return hashlib.blake2b(frame.tobytes(), digest_size=16).hexdigest()
