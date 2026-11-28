"""Per-frame technical quality indicators (Stage B).

Each indicator is a *measurement*, not a verdict. Thresholds that turn
measurements into flags live in config.FlagConfig and are applied in flags.py.

References
----------
Focus    Pertuz, Puig & Garcia (2013), Pattern Recognition 46(5):1415-1432.
         LAPV (variance of Laplacian) and TENG (Tenengrad) are among the most
         robust operators in their comparison; neither is trusted alone, and
         both are later normalised per clip.
Noise    Immerkaer (1996), "Fast noise variance estimation", CVIU 64(2):300-302.
Haze     He, Sun & Tang (2009) dark channel prior; underwater variant (G,B only)
         Drews et al. (2013) UDCP. Used only as a haze/backscatter *proxy*.
Colour   CIELab mean (a,b): magnitude = cast strength, angle = cast hue.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def to_lab(bgr_u8: np.ndarray) -> np.ndarray:
    """CIELab in physical units: L in [0,100], a,b approx [-128,127].

    OpenCV's uint8 Lab is rescaled (L*255/100, a+128, b+128); converting a
    float32 image in [0,1] avoids that pitfall.
    """
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


# --- focus ----------------------------------------------------------------------
def focus_lapv(gray_f32: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_f32, cv2.CV_32F, ksize=3).var())


def focus_tenengrad(gray_f32: np.ndarray) -> float:
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


# --- noise ----------------------------------------------------------------------
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma_immerkaer(gray_f32: np.ndarray) -> float:
    """Gaussian noise sigma (input scale) - Immerkaer (1996), Eq. (5).

    Texture also responds to the operator, so on textured surfaces this is an
    upper bound; it is most reliable on smooth regions (water, painted steel).
    """
    h, w = gray_f32.shape
    if h < 3 or w < 3:
        return float("nan")
    conv = cv2.filter2D(gray_f32, cv2.CV_32F, _IMMERKAER)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2.0) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def centre_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size, h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


# --- haze / backscatter proxy --------------------------------------------------------
def underwater_dark_channel(bgr_f01: np.ndarray, patch: int) -> float:
    """Mean of the UDCP dark channel: min over (G,B) then a patch-wise minimum.

    The red channel is excluded because it is absorbed underwater (Drews 2013),
    which would make every frame look 'haze-free' with the standard DCP.
    """
    gb_min = np.minimum(bgr_f01[..., 0], bgr_f01[..., 1])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return float(cv2.erode(gb_min, kernel).mean())


# --- colour cast -------------------------------------------------------------------
def cast_label(mean_a: float, mean_b: float, moderate: float) -> str:
    """Name the dominant cast from the CIELab hue angle of the mean (a,b)."""
    if math.hypot(mean_a, mean_b) < moderate:
        return "neutral"
    hue = math.degrees(math.atan2(mean_b, mean_a)) % 360.0
    if hue < 60 or hue >= 330:
        return "red_magenta"
    if hue < 120:
        return "yellow"
    if hue < 165:
        return "green"
    if hue < 255:
        return "cyan_blue_green"
    return "blue"


def frame_indicators(frame_bgr: np.ndarray, small: np.ndarray, cfg) -> dict[str, float]:
    """Measure one frame.

    frame_bgr : native-resolution frame (clipping and noise are measured here)
    small     : analysis copy, resize_to_width(frame_bgr, cfg.analysis_width)
    cfg       : AnalysisConfig
    """
    out: dict[str, float] = {}

    # clipping on the native frame (downscaling would hide isolated clipped pixels)
    b, g, r = cv2.split(frame_bgr)
    n_px = b.size
    mn = cv2.min(cv2.min(b, g), r)   # any channel <= clip_low  <=>  min <= clip_low
    mx = cv2.max(cv2.max(b, g), r)   # any channel >= clip_high <=>  max >= clip_high
    out["clip_low_frac"] = cv2.countNonZero(cv2.compare(mn, cfg.clip_low, cv2.CMP_LE)) / n_px
    out["clip_high_frac"] = cv2.countNonZero(cv2.compare(mx, cfg.clip_high, cv2.CMP_GE)) / n_px
    # noise on a native centre crop (downscaling averages noise away)
    crop = cv2.cvtColor(centre_crop(frame_bgr, cfg.noise_crop), cv2.COLOR_BGR2GRAY)
    out["noise_sigma"] = noise_sigma_immerkaer(crop.astype(np.float32))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out["focus_lapv"] = focus_lapv(gray)
    out["focus_tenengrad"] = focus_tenengrad(gray)

    lab = to_lab(small)
    L = lab[..., 0] / 100.0
    a, b = lab[..., 1], lab[..., 2]
    out["mean_l"] = float(L.mean())
    out["dark_frac"] = float((L < cfg.dark_level).mean())
    out["bright_frac"] = float((L > cfg.bright_level).mean())
    out["rms_contrast"] = float(L.std())
    p1, p99 = np.percentile(L, [1, 99])
    out["percentile_contrast"] = float(p99 - p1)
    out["black_level"] = float(p1)  # lifted by backscatter veil
    k = cfg.local_contrast_win
    mu = cv2.boxFilter(L, -1, (k, k))
    var = np.maximum(cv2.boxFilter(L * L, -1, (k, k)) - mu * mu, 0)
    out["local_contrast"] = float(np.sqrt(var).mean())

    ma, mb = float(a.mean()), float(b.mean())
    out["mean_a"], out["mean_b"] = ma, mb
    out["cast_strength"] = math.hypot(ma, mb)
    out["cast_hue_deg"] = math.degrees(math.atan2(mb, ma)) % 360.0

    f01 = small.astype(np.float32) / 255.0
    mean_b_, mean_g, mean_r = (float(f01[..., i].mean()) for i in range(3))
    out["mean_r"], out["mean_g"], out["mean_b_chan"] = mean_r, mean_g, mean_b_
    out["red_ratio"] = mean_r / max((mean_g + mean_b_) / 2.0, 1e-6)
    out["udcp_mean"] = underwater_dark_channel(f01, cfg.dark_channel_patch)
    return out
