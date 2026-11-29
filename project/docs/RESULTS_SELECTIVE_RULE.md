# Selective enhancement rule: redesign on validation data (30 Nov 2026)

Script: `uwinspect rule-study` (`src/uwinspect/enhance/rule_study.py`); numbers from
`D:\FYP\workspace\stage_e\rule_study.json`. Design data: **LSUI validation 400** (`configs/splits/lsui_val_400_seed1.txt`,
disjoint from the LSUI test 400). Each rule is replayed on the per-image tables of the paired benchmark (every
branch is deterministic, so a rule's output on an image is exactly the branch it picks). Safety checks are the
same as in the pipeline. The selection rule was fixed before any validation result was seen: drop rules with
mean new clipping > 0.005, then take the best mean rank over PSNR, SSIM, LPIPS and CIEDE2000; on a tie (< 0.25
rank), the faster rule wins.

## Validation (LSUI val 400)

| rule | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CIEDE2000 ↓ | new clipping | ms/img | mean rank | est. extra flicker* |
|---|---|---|---|---|---|---|---|---|
| V0 selective v1 (old table) | 18.16 | 0.783 | 0.324 | 14.86 | 0.0011 | 53 | 7.0 | 0.0073 |
| V1 always UVE-Net | **20.20** | **0.822** | **0.298** | **11.87** | 0.0002 | 179 | **1.25** | 0.0024 |
| V2 always UVE-Net-s | 19.76 | 0.791 | 0.306 | 12.76 | 0.0002 | 26 | 5.25 | 0.0024 |
| V3 always fusion | 18.57 | 0.808 | 0.312 | 14.60 | 0.0037 | 64 | 5.25 | 0.0052 |
| V4 reordered (moderate → UVE-Net-s first) | 19.86 | 0.796 | 0.305 | 12.65 | 0.0001 | 50 | 3.5 | 0.0023 |
| V5 reordered + enhance "clear" too | 19.80 | 0.794 | 0.305 | 12.64 | 0.0001 | 50 | 4.0 | 0.0024 |
| V6 learned selector (5-fold CV) | 20.04 | 0.818 | 0.298 | 12.26 | 0.0001 | 144 | 1.75 | 0.0029 |

\*Extra RAFT warp error over the original on the 5 real videos, weighted by how often each branch is chosen
(an estimate: the videos were not re-run with each rule).

**Pre-registered winner: V1, always UVE-Net.** No selective rule beats the best single branch on reference
quality. The old selective rule (V0) is the worst rule tested: it sends most "moderate" images to the
conservative branch, the weakest branch on LSUI.

## Test (evaluated once)

| rule | LSUI test 400: PSNR / SSIM / LPIPS / ΔE | UIEB test 400: PSNR / SSIM / LPIPS / ΔE |
|---|---|---|
| original | 17.68 / 0.763 / 0.372 / 16.97 | 17.15 / 0.773 / 0.273 / 14.89 |
| V0 selective v1 | 18.26 / 0.792 / 0.309 / 14.77 | 18.08 / 0.828 / 0.222 / 13.15 |
| **V4 selective v2** | 19.94 / 0.802 / 0.293 / 12.64 | 19.41 / 0.814 / 0.224 / **11.98** |
| V1 always UVE-Net | **20.42** / **0.828** / **0.285** / **11.82** | **19.55** / **0.829** / 0.225 / 12.29 |
| V2 always UVE-Net-s | 19.92 / 0.798 / 0.294 / 12.67 | 19.49 / 0.811 / 0.228 / 12.00 |

V4 was chosen as the best **rule-based selective** rule on validation (better than V0 on all four metrics)
and was then evaluated once on the test sets. UIEB references are earlier methods' outputs, not ground truth.

## Decisions

1. **The production selective rule is now v2 (= V4)** (`enhance/selector.py`). It gives +1.7 dB (LSUI) and
   +1.3 dB (UIEB) over v1, uses about a third of UVE-Net's time on LSUI, and cuts the estimated flicker from
   0.0073 to 0.0023.
2. **For best image quality, always use UVE-Net.** That is the honest pre-registered result: on reference
   metrics, selection is justified only by speed (UVE-Net-s handles 77–80 % of images in V4), not by quality.
3. Earlier detector regimes trained on "selective" images (R2/R3) used **v1**. G8 re-checks enhancement for
   detection on the grouped split with v2.
