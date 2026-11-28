# Stage E results: LSUI, 400 real underwater test pairs

* Test images: fixed list `configs/splits/lsui_test_400_seed0.txt` (seed 0, from 4,218 matched LSUI pairs).
* None of the evaluated models was trained on LSUI, so these scores are free of leakage.
* References are preferred outputs of earlier enhancement methods, not ground truth.
* Hardware: GTX 1660 SUPER (6 GB). Times include pre- and post-processing.
* Reproduce: `uwinspect evaluate-paired lsui --n 400`.
  Full per-image numbers are in `DATA_ROOT/workspace/stage_e/lsui_test400/per_image.csv`.

## Key findings
1. **UVE-Net (official weights) is the best single branch**: PSNR 20.42 vs 17.68 for the original,
   colour error 11.82 vs 16.97. It beats the original on 78–87 % of images (Wilcoxon p < 1e-36).
2. **UVE-Net-s is the best speed/quality trade-off**: about 0.5 dB below UVE-Net at 23 ms per image,
   7× faster.
3. **The classical branches stay closest to the input** (structure ≥ 0.99), but correct colour
   only partly: the safety cap on the grey-world gains is deliberately conservative.
   Fusion is clearly better than conservative alone.
4. **UnDIVE again scores the highest UCIQE (0.439) but clips 18.7 % of pixels.** Its SSIM is no
   better than the original (p = 0.97). This confirms the Stage C finding on real data.
5. **No branch is best for every image.** The original is the best choice on 9–12 % of images.
   A perfect per-image selector would reach PSNR 21.93, against 20.42 for always using
   UVE-Net. This supports the approach's *selective* enhancement design.
6. **No-reference scores do not agree with the reference.** UCIQE vs SSIM gives ρ = −0.44 (more
   UCIQE = worse structure). UIQM vs LPIPS gives ρ = 0.01 (no relation). This matches papers [4], [9], [10]:
   UCIQE/UIQM must not decide.

| branch | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CIEDE2000 ↓ | UCIQE | UIQM | structure vs input | edge recall vs input | new clipping | ms/img |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 17.68 | 0.763 | 0.372 | 16.97 | 0.393 | 2.45 | 1.000 | 1.000 | 0.0000 | 6 |
| conservative | 17.18 | 0.780 | 0.320 | 15.80 | 0.371 | 2.81 | 0.991 | 0.984 | 0.0086 | 25 |
| conservative_fusion | 18.58 | 0.814 | 0.303 | 14.69 | 0.348 | 2.71 | 0.996 | 0.989 | 0.0035 | 55 |
| uvenet | 20.42 | 0.828 | 0.285 | 11.82 | 0.340 | 2.93 | 0.990 | 0.984 | 0.0009 | 153 |
| uvenet_s | 19.92 | 0.798 | 0.294 | 12.67 | 0.339 | 3.08 | 0.981 | 0.967 | 0.0003 | 23 |
| undive | 18.57 | 0.768 | 0.297 | 13.81 | 0.439 | 2.08 | 0.991 | 0.982 | 0.1870 | 628 |

95 % bootstrap confidence intervals are in `summary.csv`.

## Paired Wilcoxon test vs original (share of images where the branch is better)

| branch | PSNR | SSIM | LPIPS | CIEDE2000 |
|---|---|---|---|---|
| conservative | 48 % (p=7.1e-03) | 52 % (p=1.5e-02) | 66 % (p=7.3e-18) | 58 % (p=5.5e-05) |
| conservative_fusion | 70 % (p=3.1e-16) | 83 % (p=1.3e-41) | 76 % (p=1.1e-36) | 68 % (p=2.8e-16) |
| uvenet | 78 % (p=5.4e-37) | 87 % (p=1.4e-44) | 77 % (p=5.9e-37) | 87 % (p=6.6e-53) |
| uvenet_s | 70 % (p=2.6e-21) | 68 % (p=2.0e-15) | 73 % (p=3.9e-27) | 77 % (p=8.2e-33) |
| undive | 59 % (p=2.3e-05) | 50 % (p=9.7e-01) | 73 % (p=6.2e-27) | 69 % (p=1.4e-17) |

## Best branch per image (wins) and perfect per-image selector (oracle)

| metric | original | conservative | conservative_fusion | uvenet | uvenet_s | undive | oracle mean |
|---|---|---|---|---|---|---|---|
| psnr | 46 | 4 | 36 | 131 | 118 | 65 | 21.926 |
| ssim | 36 | 25 | 83 | 196 | 22 | 38 | 0.850 |
| lpips | 50 | 11 | 57 | 81 | 71 | 130 | 0.249 |
| ciede2000 | 38 | 12 | 33 | 147 | 90 | 80 | 10.084 |

## Do no-reference scores agree with the reference? (Spearman ρ over all outputs)

| pair | ρ | p |
|---|---|---|
| uciqe~psnr | 0.04 | 2.9e-02 |
| uciqe~ssim | -0.44 | 1.8e-111 |
| uciqe~lpips | 0.17 | 3.5e-17 |
| uciqe~ciede2000 | -0.09 | 1.2e-05 |
| uiqm~psnr | 0.21 | 1.3e-24 |
| uiqm~ssim | 0.13 | 6.6e-11 |
| uiqm~lpips | 0.01 | 6.2e-01 |
| uiqm~ciede2000 | -0.12 | 1.0e-08 |

For LPIPS and CIEDE2000 lower is better, so a *negative* ρ means agreement.
