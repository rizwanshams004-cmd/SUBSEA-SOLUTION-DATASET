"""Pipeline configuration.

Every numeric threshold lives here (never hard-coded in the algorithms) so that
(1) the exact settings of every run are written to the manifest, and
(2) thresholds can be re-calibrated per dive / water type, as recommended by
    Pertuz et al. (2013) for focus measures, instead of trusting one fixed value.

Values marked "initial" are starting points to be calibrated in Stage E on real
footage; they are not claimed to be optimal.
"""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class IngestConfig:
    hash_algorithm: str = "sha256"
    make_original_read_only: bool = True
    # Acceptance check: |duration(metadata) - duration(decoded timestamps)| <= tolerance.
    # One frame period is added to this tolerance automatically.
    duration_tolerance_s: float = 0.05


@dataclass
class AnalysisConfig:
    # Indicators are computed on a downscaled *analysis copy* so that values are
    # comparable across cameras with different resolutions. Outputs (keyframes,
    # clips) are always exported at native resolution.
    analysis_width: int = 960
    motion_width: int = 480
    # UIQM is O(N log N) per frame (sorting); compute it every N frames.
    uiqm_every_n: int = 10
    uiqm_block: int = 10          # block size used by the widely used reference port
    uiqm_alpha: float = 0.1       # Panetta et al. 2016: alpha_L = alpha_R = 0.1
    noise_crop: int = 512         # native-resolution centre crop for noise estimation
    clip_low: int = 2             # 8-bit value considered clipped black
    clip_high: int = 253          # 8-bit value considered clipped white
    dark_level: float = 0.05      # luminance (0-1) below which a pixel is "dark"
    bright_level: float = 0.98    # luminance (0-1) above which a pixel is "bright"
    dark_channel_patch: int = 15  # He et al. 2009 / Drews et al. 2013 patch size
    local_contrast_win: int = 15


@dataclass
class FlagConfig:
    """Initial per-frame flag thresholds (to be calibrated in Stage E)."""
    blur_relative: float = 0.5        # focus < 0.5 x clip median focus -> blurred
    dark_mean_l: float = 0.20         # mean CIELab L/100 below this -> underexposed
    dark_fraction: float = 0.50       # or > 50 % of pixels dark
    bright_fraction: float = 0.10     # > 10 % of pixels near white -> overexposed
    clipped_fraction: float = 0.02    # > 2 % pixels with a clipped channel
    cast_moderate: float = 8.0        # |mean(a,b)| in CIELab units
    cast_strong: float = 18.0
    low_contrast_rms: float = 0.10    # std of L/100
    noise_sigma: float = 4.0          # Immerkaer sigma on 8-bit scale
    haze_udcp: float = 0.35           # mean underwater dark channel (0-1)
    # Haze (I = J t + A(1 - t)) lifts the dark channel AND compresses contrast.
    # A bright, low-saturation man-made surface (e.g. grey paint) also has a high
    # dark channel but keeps its contrast, so both conditions are required.
    haze_max_contrast: float = 0.50   # percentile contrast (p99 - p1 of L/100)
    duplicate_ssim: float = 0.995
    duplicate_mad: float = 0.5        # mean abs difference, 8-bit units
    high_motion: float = 0.02         # median flow per frame as fraction of width


@dataclass
class SegmentationConfig:
    """Clip formation (scene / viewpoint / water-condition changes)."""
    cut_min_distance: float = 0.30    # Bhattacharyya histogram distance floor
    cut_adaptive_k: float = 8.0       # threshold = median + k * MAD of local window
    cut_window: int = 30              # frames on each side for the local statistics
    # a cut also needs the texture-aware SSIM structure term to be low.
    # Measured: real cuts 0.00-0.05, same scene during a pan 0.64-0.72.
    # (Full SSIM failed on hazy footage: 0.605 across a real cut.)
    cut_structure_max: float = 0.30
    drift_cast_delta: float = 10.0    # split when mean (a,b) drifts this far from clip start
    min_clip_s: float = 1.0
    max_clip_s: float = 10.0
    overlap_frames: int = 4           # context frames kept at each boundary


@dataclass
class KeyframeConfig:
    per_clip: int = 3
    export_png: bool = True


@dataclass
class EnhanceConfig:
    """Stage C candidate branches. All values are bounded on purpose ('conservative')."""
    # colour correction (grey-world in LINEAR light, luminance preserved)
    wb_strength: float = 1.0          # 0 = no correction, 1 = full grey-world
    wb_max_gain: float = 2.0          # safety cap for any channel
    wb_min_gain: float = 0.5
    red_min_signal: float = 0.01      # linear mean below this -> red channel unreliable
    red_unreliable_max_gain: float = 1.3
    wb_trim_percent: float = 5.0      # robust (trimmed) channel means
    gain_smoothing_s: float = 1.0     # temporal Gaussian sigma for the gains (offline, zero lag)
    # edge-preserving denoise (bilateral, Tomasi & Manduchi 1998), noise-adaptive
    denoise_min_sigma: float = 2.0    # skip denoising if Stage B noise is below this
    denoise_sigma_color_k: float = 2.0  # sigmaColor = k * measured noise sigma
    denoise_diameter: int = 5
    # CLAHE on luminance only (Zuiderveld 1994)
    clahe_clip_limit: float = 2.0
    clahe_tiles: int = 8
    clahe_strength: float = 1.0       # blend of CLAHE result with original luminance
    # Ancuti et al. (2012) multiscale fusion
    fusion_levels: int = 5
    fusion_exposedness_sigma: float = 0.25
    # storage of enhanced clips: "full" (FFV1 lossless video) or "keyframes"
    store: str = "full"


@dataclass
class SafetyConfig:
    """Initial acceptance limits for a candidate branch (calibrated in Stage E)."""
    min_structure: float = 0.80       # SSIM structure term vs original (contrast-invariant)
    min_edge_recall: float = 0.80     # original edges still present after enhancement
    max_new_clipping: float = 0.01    # extra fraction of clipped pixels
    max_extra_flicker_l: float = 0.50  # extra frame-to-frame brightness change (L units)
    max_extra_flicker_ab: float = 0.50  # extra frame-to-frame colour change (a,b units)


@dataclass
class PipelineConfig:
    ingest: IngestConfig = field(default_factory=IngestConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    flags: FlagConfig = field(default_factory=FlagConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    keyframes: KeyframeConfig = field(default_factory=KeyframeConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        cfg = cls()
        for section, values in data.items():
            if not hasattr(cfg, section):
                raise KeyError(f"Unknown config section [{section}]")
            target = getattr(cfg, section)
            for key, value in values.items():
                if not hasattr(target, key):
                    raise KeyError(f"Unknown config key [{section}].{key}")
                setattr(target, key, type(getattr(target, key))(value))
        return cfg

    @classmethod
    def load(cls, path: str | Path | None) -> "PipelineConfig":
        if path is None:
            return cls()
        with open(path, "rb") as fh:
            return cls.from_dict(tomllib.load(fh))
