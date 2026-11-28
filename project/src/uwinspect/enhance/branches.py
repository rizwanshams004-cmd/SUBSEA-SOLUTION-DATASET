"""Stage C candidate branches.

Every branch has the same two-step interface:
  prepare(clip_ctx) -> state   clip-level decisions (computed once per clip)
  apply(frame, i, state)       enhance one native-resolution frame
so the runner can treat a classical method and a deep video model alike.

Branches
  original              Candidate 0. Unchanged decoded frame: a valid result, not a failure.
  conservative          Candidate 1. Bounded linear-light grey world -> noise-adaptive
                        bilateral denoise -> CLAHE on luminance only.
  conservative_fusion   Candidate 1 (optional part). Ancuti et al. (2012) multiscale
                        fusion of the colour-corrected and the contrast-enhanced inputs.
  ucolor, uvenet, undive  Candidates 2-4. Adapters wait for the official code and weights
                        (see deep.py); they report why they are unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .colour import apply_gains


@dataclass
class ClipContext:
    clip_id: str
    fps: float
    frame_range: tuple[int, int]        # context range [start, end)
    gains: np.ndarray                   # (N, 3) smoothed linear-light gains for that range
    gain_notes: list[str]
    noise_sigma: float                  # clip median from Stage B (native resolution)
    extra: dict = field(default_factory=dict)


class Branch:
    name = "base"
    version = "1"
    window = 1  # >1: video model, receives (t-r ... t+r) through apply_window()

    def __init__(self, cfg):
        self.cfg = cfg

    def available(self) -> tuple[bool, str]:
        return True, ""

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version}

    def prepare(self, ctx: ClipContext) -> dict:
        return {"ctx": ctx}

    def apply(self, frame: np.ndarray, local_idx: int, state: dict) -> np.ndarray:
        raise NotImplementedError

    def enhance_image(self, img: np.ndarray) -> np.ndarray:
        """Enhance ONE still image (Stage E paired benchmarks).

        The 'clip' is the image itself: colour gains come from this image only (no
        temporal smoothing) and noise is measured on it. Video models receive a
        single frame (t = 1), as in UVE-Net's official test configuration."""
        state = self.prepare(image_context(img, self.cfg))
        if self.window > 1:
            return self.apply_window([img], state)
        return self.apply(img, 0, state)


def image_context(img: np.ndarray, cfg) -> "ClipContext":
    from ..quality.indicators import centre_crop, noise_sigma_immerkaer, resize_to_width
    from .colour import channel_means_linear, greyworld_gains
    gains, notes = greyworld_gains(channel_means_linear(resize_to_width(img, 480), cfg.wb_trim_percent), cfg)
    gray = cv2.cvtColor(centre_crop(img, 512), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return ClipContext("image", 1.0, (0, 1), gains[None], notes, noise_sigma_immerkaer(gray))


class OriginalBranch(Branch):
    name = "original"

    def apply(self, frame, local_idx, state):
        return frame


# --- conservative --------------------------------------------------------------------
def _L_from_Y(Y):
    return np.where(Y > 216 / 24389, 116 * np.cbrt(Y) - 16, Y * 24389 / 27)


def _Y_from_L(L):
    return np.where(L > 8, ((L + 16) / 116) ** 3, L * 27 / 24389)


def clahe_luminance(bgr: np.ndarray, clip_limit: float, tiles: int, strength: float) -> np.ndarray:
    """CLAHE (Zuiderveld 1994) on lightness only, chromaticity exactly preserved.

    1. linear RGB -> luminance Y -> CIE lightness L (perceptually uniform)
    2. CLAHE mapping computed on 8-bit L, as the method is defined. (OpenCV's
       16-bit CLAHE divides the clip limit by 65536 bins, which effectively
       removes the contrast limit: found in validation.) Only the CHANGE of L
       is used, applied to the precise float L.
    3. new luminance Y' -> every pixel's linear R, G, B are scaled by the same
       factor Y'/Y. A common scale keeps hue and saturation unchanged, and a dim
       channel (red underwater) stays dim instead of being clipped to 0.
       Changing L in Lab while keeping (a, b) clipped 28-31 % of the red channel
       on a deep-blue scene in validation.
    4. highlights: a smooth tone-mapping shoulder above 0.85 compresses the
       brightest channel towards 1 instead of capping it. A hard cap created a
       plateau at 255 (6 % of pixels in validation), i.e. flattened highlight detail.
    """
    from .colour import _DECODE_LUT32, LUMA, encode_u8
    lin = _DECODE_LUT32[bgr]                                # (H, W, 3) linear, B G R
    Y = lin @ LUMA.astype(np.float32)
    L = _L_from_Y(Y)
    L8 = np.clip(np.round(L * 2.55), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    delta = (clahe.apply(L8).astype(np.float32) - L8) / np.float32(2.55)
    Y_new = _Y_from_L(np.clip(L + np.float32(strength) * delta, 0, 100))
    ratio = Y_new / np.maximum(Y, 1e-6)
    peak = np.maximum(lin.max(axis=2), 1e-6)
    target = peak * ratio                        # brightest channel after scaling
    knee = np.float32(0.85)
    over = target > knee
    shoulder = knee + (1 - knee) * np.tanh((target - knee) / (1 - knee))
    target = np.where(over, shoulder, target)
    ratio = target / peak
    return encode_u8(lin * ratio[..., None].astype(np.float32))


def bilateral(bgr: np.ndarray, noise_sigma: float, cfg) -> np.ndarray:
    return cv2.bilateralFilter(bgr, cfg.denoise_diameter,
                               sigmaColor=cfg.denoise_sigma_color_k * noise_sigma,
                               sigmaSpace=cfg.denoise_diameter / 2.0)


class ConservativeBranch(Branch):
    name = "conservative"
    version = "1"

    def describe(self):
        c = self.cfg
        return {**super().describe(), "steps": [
            f"grey-world gains in linear light, clamp [{c.wb_min_gain}, {c.wb_max_gain}], "
            f"temporal sigma {c.gain_smoothing_s}s",
            f"bilateral d={c.denoise_diameter}, sigmaColor={c.denoise_sigma_color_k}*noise, "
            f"only if noise > {c.denoise_min_sigma}",
            f"CLAHE on L, clip {c.clahe_clip_limit}, tiles {c.clahe_tiles}, strength {c.clahe_strength}"]}

    def prepare(self, ctx):
        denoise = ctx.noise_sigma > self.cfg.denoise_min_sigma
        return {"ctx": ctx, "denoise": denoise}

    def colour(self, frame, local_idx, state):
        return apply_gains(frame, state["ctx"].gains[local_idx])

    def contrast(self, wb, state):
        x = bilateral(wb, state["ctx"].noise_sigma, self.cfg) if state["denoise"] else wb
        return clahe_luminance(x, self.cfg.clahe_clip_limit, self.cfg.clahe_tiles,
                               self.cfg.clahe_strength)

    def apply(self, frame, local_idx, state):
        return self.contrast(self.colour(frame, local_idx, state), state)


# --- Ancuti fusion -------------------------------------------------------------------
_BINOMIAL = np.array([1, 4, 6, 4, 1], np.float32) / 16.0


def _weights(bgr_f: np.ndarray, exp_sigma: float) -> np.ndarray:
    """Ancuti et al. (2012) weight maps, computed on luminance.

    laplacian contrast  |Laplacian(L)|            global contrast / edges
    local contrast      |L - binomial_lowpass(L)|  local variation
    saliency            ||mean(Lab) - blur(Lab)||  Achanta et al. (2009)
    exposedness         exp(-(L-0.5)^2 / 2 s^2)    well-exposed pixels, s = 0.25
    Each map is scaled to [0,1] before summing (implementation choice: the raw
    maps have very different units, saliency would otherwise dominate).
    """
    lab = cv2.cvtColor(bgr_f, cv2.COLOR_BGR2LAB)
    L = lab[..., 0] / 100.0
    w_lap = np.abs(cv2.Laplacian(L, cv2.CV_32F, ksize=3))
    w_lc = np.abs(L - cv2.sepFilter2D(L, cv2.CV_32F, _BINOMIAL, _BINOMIAL))
    blur = cv2.GaussianBlur(lab, (5, 5), 0)
    w_sal = np.linalg.norm(blur - lab.reshape(-1, 3).mean(0), axis=2)
    w_exp = np.exp(-((L - 0.5) ** 2) / (2 * exp_sigma ** 2))
    norm = lambda w: w / (w.max() + 1e-6)  # noqa: E731
    return norm(w_lap) + norm(w_lc) + norm(w_sal) + norm(w_exp)


def _gauss_pyr(img, levels):
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img, levels):
    g = _gauss_pyr(img, levels)
    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
           for i in range(levels - 1)]
    return lap + [g[-1]]


def fuse(inputs: list[np.ndarray], weights: list[np.ndarray], levels: int) -> np.ndarray:
    """Multiscale blending: R_l = sum_k G_l{W_k} * L_l{I_k}, then collapse (Eq. 7)."""
    h, w = inputs[0].shape[:2]
    levels = max(1, min(levels, int(np.log2(min(h, w))) - 3))
    total = np.sum(weights, axis=0) + 1e-6
    wn = [wk / total for wk in weights]
    fused = None
    for img, wk in zip(inputs, wn):
        lp = _lap_pyr(img, levels)
        gp = _gauss_pyr(wk, levels)
        contrib = [l_ * g_[..., None] for l_, g_ in zip(lp, gp)]
        fused = contrib if fused is None else [f + c for f, c in zip(fused, contrib)]
    out = fused[-1]
    for lev in reversed(fused[:-1]):
        out = cv2.pyrUp(out, dstsize=(lev.shape[1], lev.shape[0])) + lev
    return out


class FusionBranch(ConservativeBranch):
    """Ancuti et al. (2012). Input 1 = colour-corrected frame, input 2 = denoised +
    CLAHE version of input 1. Deviation from the paper, recorded for the thesis:
    the white balance uses the clip-smoothed gains (temporal stability) instead of
    per-frame grey world, and the temporal bilateral filter is replaced by the
    noise-adaptive spatial bilateral of the conservative branch."""
    name = "conservative_fusion"
    version = "1"

    def describe(self):
        return {"name": self.name, "version": self.version,
                "method": "Ancuti et al. 2012 multiscale fusion",
                "inputs": ["white-balanced", "white-balanced + denoise + CLAHE(L)"],
                "weights": ["laplacian", "local_contrast", "saliency", "exposedness"],
                "levels": self.cfg.fusion_levels}

    def apply(self, frame, local_idx, state):
        wb = self.colour(frame, local_idx, state)
        ce = self.contrast(wb, state)
        ins = [wb.astype(np.float32) / 255.0, ce.astype(np.float32) / 255.0]
        ws = [_weights(x, self.cfg.fusion_exposedness_sigma) for x in ins]
        out = fuse(ins, ws, self.cfg.fusion_levels)
        return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def all_branches(cfg) -> list[Branch]:
    from .deep import DEEP_BRANCHES
    return [OriginalBranch(cfg), ConservativeBranch(cfg), FusionBranch(cfg),
            *[b(cfg) for b in DEEP_BRANCHES]]
