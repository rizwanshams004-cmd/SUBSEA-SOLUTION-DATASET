# Enhancement, detection and 3D reconstruction: how they relate (30 Nov 2026)

One question across three studies: **where in the inspection pipeline does underwater image enhancement
help?** All numbers come from real underwater data, with leakage-safe splits where training is involved.

| Use of the enhanced frames | Study | Result | Evidence |
|---|---|---|---|
| **Look of the image** (colour, contrast vs reference) | LSUI val → test, UIEB test | UVE-Net best (LSUI test 20.42 dB vs 17.68 original); selective v2 19.94 dB at ~1/3 of the time | `RESULTS_SELECTIVE_RULE.md` |
| **Defect detection, enhancement at inference** (detector trained on raw frames) | G1 on grouped LIACi val, 4 versions of the same images, paired bootstrap | **No benefit.** Conservative significantly *hurts* corrosion (recall 0.14 → 0.07, Δ −0.08 [−0.13, −0.03]; precision −0.17 [−0.28, −0.06]); UVE-Net not significantly different from original for any class | table below |
| **Defect detection, trained and tested on enhanced frames** | earlier R-regimes (official split, potentially optimistic) | every always-enhance model was below the raw-image model (0.350) | `EXPERIMENTAL_REPORT.md` §5 |
| — same, leakage-safe | G8 (queued) | pending | — |
| **3D reconstruction** (structure-from-motion) | 5 real ROV segments, same keyframe times, 3 versions | **Helps on difficult footage**: vessel2/2 31 → 35 keyframes registered, 2 models → 1, 4.7× points; vessel2/3 failed on original, 5 keyframes with conservative; never hurt registration | `PLATFORM.md` |

## Detection at inference: G1 on grouped validation images (239 images)

Recall and precision are at mask IoU ≥ 0.5, one-to-one matching; Δ is the paired difference to the original
images, with 95 % bootstrap intervals over images (2 000 resamples). "selective" = the earlier rule v1 images.

| version | mask mAP50-95 (all) | corrosion AP / recall (Δ, CI) | paint peel | marine growth | defect |
|---|---|---|---|---|---|
| original | 0.239 | 0.037 / 0.14 | 0.138 / 0.38 | 0.085 / 0.21 | 0.092 / 0.27 |
| conservative | 0.215 | 0.016 / 0.07 (−0.08, [−0.13, −0.03]) | 0.117 / 0.34 (−0.04, [−0.09, −0.00]) | 0.077 / 0.24 (+0.03, [+0.01, +0.07]) | 0.080 / 0.18 (−0.09, [−0.19, +0.00]) |
| selective (v1) | 0.234 | 0.029 / 0.10 (−0.04, [−0.09, +0.00]) | 0.135 / 0.37 (−0.01, [−0.03, +0.00]) | 0.080 / 0.21 (+0.00, [−0.01, +0.02]) | 0.095 / 0.27 (+0.00) |
| UVE-Net | 0.227 | 0.037 / 0.13 (−0.01, [−0.05, +0.03]) | 0.127 / 0.35 (−0.03, [−0.08, +0.01]) | 0.078 / 0.19 (−0.02, [−0.06, +0.01]) | 0.098 / 0.27 (+0.00) |

The defect class has only 11 validation instances; its intervals are wide or degenerate.

## What this means for the platform (implemented in `platform/pipeline.py`)

1. **Detect on the original frames.** Enhancement changes the colour statistics the detector learned. For
   rust, whose cue is colour, the classical correction removes exactly that cue.
2. **Reconstruct from enhanced frames.** More contrast gives more stable SIFT matches, and registration is a
   geometric task that does not depend on true colour.
3. **Show enhanced frames to the human inspector** (dashboard, report evidence) when that helps them see.
   It is a presentation choice, kept separate from the automated measurements.

This is the thesis's main enhancement result: enhancement is useful, but for geometry and for people, not
for colour-based defect detection by a model trained on raw imagery. G8 tests the remaining option (training
on enhanced images) on the leakage-safe split.

Limitations: one detector (seed 0), one validation split with few scenes for some classes; only 5
reconstruction segments, without ground-truth geometry; the deep branches were not part of the
reconstruction study (they need the GPU, which was training).
