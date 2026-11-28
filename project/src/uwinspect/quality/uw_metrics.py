"""No-reference underwater image quality metrics: UCIQE and UIQM.

These are SUPPORTING measurements only. UIEB (Li et al. 2020), Ucolor (Li et al.
2021), Saleem et al. (2026) and Awad et al. (2026) all report that higher
UCIQE/UIQM does not reliably mean better perceived quality or better detection.

UCIQE - Yang & Sowmya (2015), IEEE TIP 24(12), Eq. (14):
    UCIQE = c1*sigma_c + c2*con_l + c3*mu_s,  c = (0.4680, 0.2745, 0.2576)
    sigma_c : std of CIELab chroma C = sqrt(a^2 + b^2)
    con_l   : top 1 % minus bottom 1 % of luminance
    mu_s    : mean saturation; the paper defers to Hasler & Suesstrunk, where
              saturation = C / L.
    Implementation choice (documented because ports differ): L, C scaled by
    1/100 so all three terms are O(1); pixels with L < 1 (of 100) are excluded
    from mu_s to avoid division blow-up in black regions.
    Absolute values are NOT comparable with numbers from other codebases; only
    compare methods scored by this same function.

UIQM - Panetta, Gao & Agaian (2016), IEEE JOE 41(3), Eqs. (1)-(10):
    UIQM  = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM
    UICM  = -0.0268*sqrt(mu_RG^2 + mu_YB^2) + 0.1586*sqrt(s2_RG + s2_YB)
            asymmetric alpha-trimmed mean, alpha_L = alpha_R = 0.1
    UISM  = sum_c lambda_c * EME(Sobel_c * channel_c),  lambda = (0.299, 0.587, 0.114)
    UIConM= logAMEE of intensity. Follows the widely used reference port
            (FUnIE-GAN uqim_utils): -1/(k1 k2) * sum m*log(m), m = (max-min)/(max+min)
            on blocks of the RGB image. The PLIP operators of the paper are
            approximated by ordinary arithmetic, as in that port.
    Coefficients verified against the paper (p. 544-545).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

UCIQE_C = (0.4680, 0.2745, 0.2576)
UIQM_C = (0.0282, 0.2953, 3.5753)


def uciqe(bgr_u8: np.ndarray) -> dict[str, float]:
    lab = cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L = lab[..., 0] / 100.0
    C = np.hypot(lab[..., 1], lab[..., 2]) / 100.0
    sigma_c = float(C.std())
    p1, p99 = np.percentile(L, [1, 99])
    con_l = float(p99 - p1)
    valid = L > 0.01
    mu_s = float((C[valid] / L[valid]).mean()) if valid.any() else 0.0
    score = UCIQE_C[0] * sigma_c + UCIQE_C[1] * con_l + UCIQE_C[2] * mu_s
    return {"uciqe": score, "uciqe_sigma_c": sigma_c, "uciqe_con_l": con_l, "uciqe_mu_s": mu_s}


def _alpha_trimmed_mean(x: np.ndarray, alpha_l: float, alpha_r: float) -> float:
    x = np.sort(x.ravel())
    k = x.size
    tl, tr = math.ceil(alpha_l * k), math.floor(alpha_r * k)
    return float(x[tl:k - tr].mean())


def uicm(rgb: np.ndarray, alpha: float = 0.1) -> float:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = (r + g) / 2.0 - b
    mu_rg, mu_yb = _alpha_trimmed_mean(rg, alpha, alpha), _alpha_trimmed_mean(yb, alpha, alpha)
    s2_rg, s2_yb = float(np.mean((rg - mu_rg) ** 2)), float(np.mean((yb - mu_yb) ** 2))
    return -0.0268 * math.hypot(mu_rg, mu_yb) + 0.1586 * math.sqrt(s2_rg + s2_yb)


def _blocks(x: np.ndarray, block: int) -> np.ndarray:
    """Crop to a multiple of block and reshape to (k2, k1, block, block[, C])."""
    k2, k1 = x.shape[0] // block, x.shape[1] // block
    x = x[:k2 * block, :k1 * block]
    shape = (k2, block, k1, block) + x.shape[2:]
    return x.reshape(shape).swapaxes(1, 2)


def eme(channel: np.ndarray, block: int) -> float:
    blk = _blocks(channel, block)
    mx, mn = blk.max(axis=(2, 3)), blk.min(axis=(2, 3))
    ok = (mn > 0) & (mx > 0)
    k = blk.shape[0] * blk.shape[1]
    return float(2.0 / k * np.log(mx[ok] / mn[ok]).sum())


def uism(rgb: np.ndarray, block: int) -> float:
    lambdas = (0.299, 0.587, 0.114)
    total = 0.0
    for c, lam in enumerate(lambdas):
        ch = rgb[..., c]
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.hypot(gx, gy) * ch  # "grayscale edge map": edges weighted by the image
        total += lam * eme(edge, block)
    return total


def uiconm(rgb: np.ndarray, block: int) -> float:
    blk = _blocks(rgb, block)
    mx, mn = blk.max(axis=(2, 3, 4)), blk.min(axis=(2, 3, 4))
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    m = top[ok] / bot[ok]
    k = blk.shape[0] * blk.shape[1]
    return float(-1.0 / k * (m * np.log(m)).sum())


def uiqm(bgr_u8: np.ndarray, block: int = 10, alpha: float = 0.1) -> dict[str, float]:
    rgb = bgr_u8[..., ::-1].astype(np.float32)  # 0-255 scale, as in the reference port
    a, b, c = uicm(rgb, alpha), uism(rgb, block), uiconm(rgb, block)
    return {"uiqm": UIQM_C[0] * a + UIQM_C[1] * b + UIQM_C[2] * c,
            "uiqm_uicm": a, "uiqm_uism": b, "uiqm_uiconm": c}
