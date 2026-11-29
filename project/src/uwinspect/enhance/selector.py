"""The SELECTIVE enhancement rule from the approach report, as one reusable component.

    condition (Stage B indicators)  ->  ordered candidate list (production table)
    -> try each candidate -> safety checks -> first candidate that passes wins
    -> if none passes: keep the ORIGINAL and flag for human review

Production table (approach report, "Development Selection and Production Selection"):
    already clear                       -> keep original
    moderate cast / low contrast        -> UVE-Net-s (v2; v1 used the conservative branch, see PREFERENCE)
    strong but familiar degradation     -> UVE-Net
    no candidate passes the checks      -> original + human review
(The 'unfamiliar water type -> UnDIVE' row needs a familiarity measure that does
not exist yet; UnDIVE is therefore only a fallback inside the strong-degradation list.)

Used by Stage C (whole clips, with the temporal flicker check) and, through
`SelectiveBranch`, by Stage E and the detector study (single images: there is no
temporal check for a still image, and blur cannot be judged relative to a clip).
"""
from __future__ import annotations

import math

import numpy as np

from .branches import Branch
from . import checks as chk

PREFERENCE = {
    "original": ["original"],
    # v2 (30 Nov 2026): 'moderate' images go to UVE-Net-s first. Chosen on the LSUI VALIDATION split
    # (enhance/rule_study.py, rule V4): better than v1 on PSNR, SSIM, LPIPS and CIEDE2000 there; tested once:
    # LSUI test 18.26 -> 19.94 dB, UIEB test 18.08 -> 19.41 dB. v1 was ["conservative", "conservative_fusion", "original"].
    "conservative": ["uvenet_s", "conservative_fusion", "conservative", "original"],
    "uvenet": ["uvenet", "uvenet_s", "undive", "conservative_fusion", "conservative", "original"],
    "original+human_review": ["original"],
}


def image_condition(img: np.ndarray, cfg) -> dict:
    """Stage B condition for ONE image: same indicators, flags and rules as for a clip."""
    from ..quality import indicators as ind
    from ..quality import segmentation as seg
    from ..quality.uw_metrics import uciqe
    small = ind.resize_to_width(img, cfg.analysis.analysis_width)
    r = {"frame_idx": 0, "pts_time": 0.0, **ind.frame_indicators(img, small, cfg.analysis), **uciqe(small),
         "hist_dist": math.nan, "ssim_prev": math.nan, "struct_prev": math.nan, "mad_prev": math.nan,
         "motion_global": math.nan, "motion_residual_p90": math.nan, "exact_duplicate": False}
    clip = {"clip_id": "image", "start_frame": 0, "end_frame": 1, "context_start_frame": 0,
            "context_end_frame": 1, "start_reason": "image", "n_frames": 1, "t_start_s": 0.0,
            "t_end_s": 0.0, "short": False}
    seg.apply_flags([r], [clip], cfg.flags)
    r["blurred"] = False  # relative blur is undefined for a single image
    s = seg.summarize_clip([r], clip, cfg.flags)
    return {"condition": s["condition"], "hint": s["initial_branch_hint"],
            "reasons": s["condition_reasons"], "cast": s["dominant_cast"]}


def select_for_image(img: np.ndarray, branches: dict[str, Branch], cfg) -> tuple[np.ndarray, dict]:
    cond = image_condition(img, cfg)
    trace = []
    for name in PREFERENCE[cond["hint"]]:
        if name == "original":
            rejected = any(": rejected" in t for t in trace)
            trace.append("original: kept" + (" (all candidates rejected)" if rejected else ""))
            # approach: "no candidate passes checks -> keep original and request human review"
            return img, {**cond, "selected": "original", "trace": trace,
                         "needs_human_review": cond["hint"].endswith("human_review") or rejected}
        br = branches.get(name)
        if br is None:
            trace.append(f"{name}: not available")
            continue
        out = br.enhance_image(img)
        summ = {"structure": chk.structure_similarity(img, out),
                "edge_recall": chk.edge_stats(img, out)["edge_recall"],
                "new_clipping": max(0.0, chk.clipped_fraction(out) - chk.clipped_fraction(img)),
                "extra_flicker_l": 0.0, "extra_flicker_ab": 0.0}  # no temporal check for stills
        ok, fails = chk.judge(summ, cfg.safety)
        if ok:
            trace.append(f"{name}: accepted")
            return out, {**cond, "selected": name, "trace": trace, "needs_human_review": False,
                         "checks": summ}
        trace.append(f"{name}: rejected ({'; '.join(fails)})")
    return img, {**cond, "selected": "original", "trace": trace + ["fallback: original"],
                 "needs_human_review": True}


class SelectiveBranch(Branch):
    """'selective' as a branch: per image, the approach's selection rule picks the output.
    The last decision is kept in `self.last_decision` for logging."""
    name = "selective"
    version = "2"

    def __init__(self, cfg, pipeline_cfg, candidates: list[Branch]):
        super().__init__(cfg)
        self.pipeline_cfg = pipeline_cfg
        self.candidates = {b.name: b for b in candidates if b.name != "original" and b.available()[0]}
        self.last_decision: dict = {}

    def describe(self):
        return {"name": self.name, "version": self.version, "rule": PREFERENCE,
                "candidates": sorted(self.candidates)}

    def enhance_image(self, img):
        out, self.last_decision = select_for_image(img, self.candidates, self.pipeline_cfg)
        return out
