"""Clip-level colour correction with temporal smoothing.

Method: grey-world white balance (Buchsbaum 1980), the white-balance input used
by Ancuti et al. (2012), applied as a von Kries diagonal gain.

Design decisions (each one is a safeguard from the approach report):
1. Gains are computed and applied in LINEAR light. A diagonal (von Kries)
   correction models a change of illuminant, which acts on linear sensor
   values, not on gamma-encoded sRGB values.
2. Robust statistics: trimmed channel means, so highlights, LED hotspots and
   black areas do not dominate the estimate.
3. Luminance is preserved: the gains change colour, not overall brightness.
4. Bounded gains: every gain is clamped to [min_gain, max_gain]. If the red
   channel is almost empty (strong absorption), its gain is capped lower,
   because amplifying a near-zero channel mostly amplifies noise.
5. Temporal stability: gains are measured per frame, then smoothed over time
   with a zero-phase Gaussian (offline, so no lag) within each clip. Colours do
   not jump between frames, but slow changes of water colour are still followed.
6. Fast application: the whole chain decode -> gain -> encode is one 256-entry
   lookup table per channel.
"""
from __future__ import annotations

import numpy as np
import cv2

LUMA = np.array([0.0722, 0.7152, 0.2126])  # Rec.709 weights in B, G, R order


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_DECODE_LUT = srgb_to_linear(np.arange(256) / 255.0)
_DECODE_LUT32 = _DECODE_LUT.astype(np.float32)
_ENCODE_BITS = 4096  # 12-bit linear index: worst-case error < 1 sRGB level
_ENCODE_LUT = np.round(linear_to_srgb(np.arange(_ENCODE_BITS) / (_ENCODE_BITS - 1)) * 255).astype(np.uint8)


def encode_u8(lin: np.ndarray) -> np.ndarray:
    """Linear [0,1] -> sRGB uint8 through a 4096-entry table (fast)."""
    idx = np.clip(lin * (_ENCODE_BITS - 1) + 0.5, 0, _ENCODE_BITS - 1).astype(np.int32)
    return _ENCODE_LUT[idx]


def channel_means_linear(small_bgr: np.ndarray, trim_percent: float) -> np.ndarray:
    """Trimmed mean of each channel in linear light (B, G, R)."""
    lin = _DECODE_LUT[small_bgr]  # fast decode through a table
    out = np.empty(3)
    for c in range(3):
        v = lin[..., c].ravel()
        lo, hi = np.percentile(v, [trim_percent, 100 - trim_percent])
        sel = v[(v >= lo) & (v <= hi)]
        out[c] = sel.mean() if sel.size else v.mean()
    return out


def greyworld_gains(means_bgr: np.ndarray, cfg) -> tuple[np.ndarray, list[str]]:
    """Bounded, luminance-preserving grey-world gains. Returns (gains, notes)."""
    notes: list[str] = []
    m = np.maximum(means_bgr, 1e-6)
    gains = m.mean() / m                       # grey world: equalise channel means
    gains = gains ** cfg.wb_strength           # partial correction if strength < 1
    gains *= (LUMA @ m) / (LUMA @ (m * gains))  # keep luminance unchanged
    red_cap = cfg.wb_max_gain
    if means_bgr[2] < cfg.red_min_signal:
        red_cap = min(red_cap, cfg.red_unreliable_max_gain)
        notes.append("red channel unreliable: gain capped")
    caps = np.array([cfg.wb_max_gain, cfg.wb_max_gain, red_cap])
    clamped = np.clip(gains, cfg.wb_min_gain, caps)
    if np.any(clamped != gains):
        notes.append("gain clamped to safety limits")
    return clamped, notes


def smooth_gains(gains: np.ndarray, fps: float, sigma_s: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing of an (N,3) gain series in the log domain."""
    n = len(gains)
    sigma = sigma_s * fps
    if n < 3 or sigma <= 0:
        return gains.copy()
    radius = int(min(3 * sigma, n - 1))
    t = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    logg = np.log(gains)
    padded = np.pad(logg, ((radius, radius), (0, 0)), mode="reflect")
    out = np.stack([np.convolve(padded[:, c], k, mode="valid") for c in range(3)], axis=1)
    return np.exp(out)


def gain_luts(gains_bgr: np.ndarray) -> list[np.ndarray]:
    return [np.round(linear_to_srgb(_DECODE_LUT * g) * 255).astype(np.uint8) for g in gains_bgr]


def apply_gains(frame_bgr: np.ndarray, gains_bgr: np.ndarray) -> np.ndarray:
    luts = gain_luts(gains_bgr)
    chans = cv2.split(frame_bgr)
    return cv2.merge([cv2.LUT(ch, lut) for ch, lut in zip(chans, luts)])
