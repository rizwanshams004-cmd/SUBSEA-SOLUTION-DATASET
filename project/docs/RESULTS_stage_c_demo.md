# Stage C results: demo video (3 clips, 270 frames, 640×480)

**Input.** Three real underwater photographs from the literature PDFs: orange pipes,
a sign plate in green water, and a deep-blue wreck. Each is turned into a 3 s clip
by a slow virtual camera pan.
**Important:** the scene content in each clip never changes, so any frame-to-frame
colour or brightness change is caused by the method. That makes this a clean flicker test.
It is **not** real ROV footage, so these numbers are not final conclusions.

**Hardware.** NVIDIA GTX 1660 SUPER (6 GB), CUDA 12.6, PyTorch 2.14.1, Windows.

## Quality and safety (mean over 3 clips; the per-clip CSV is `workspace/insp_demo/metrics/stage_c_branch_metrics.csv`)
| branch | structure | edge recall | new clipping | extra flicker L | extra flicker ab | UCIQE | UIQM | clips passed |
|---|---|---|---|---|---|---|---|---|
| original | 1.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.305 | 2.54 | 3/3 |
| conservative | 0.995 | 0.998 | 0.000 | 0.03 | 0.04 | 0.292 | 2.88 | 3/3 |
| conservative_fusion | 0.998 | 0.996 | 0.000 | 0.02 | 0.04 | 0.263 | 2.73 | 3/3 |
| UVE-Net (large) | 0.993 | 0.980 | 0.000 | 0.17 | 0.27 | 0.309 | 2.88 | 3/3 |
| UVE-Net-s | 0.993 | 0.987 | 0.000 | 0.11 | 0.26 | 0.293 | 2.94 | 3/3 |
| UnDIVE | 0.998 | 1.000 | **0.078** | 0.31 | **0.65** | **0.407** | 2.48 | **0/3** |

Limits (initial, `SafetyConfig`): structure ≥ 0.80, edge recall ≥ 0.80, new clipping ≤ 0.01,
extra flicker ≤ 0.5 (L units and ab units).

## Processing time (Stage C, per frame, 640×480)
| branch | ms / frame | ≈ frames / s | where it runs |
|---|---|---|---|
| conservative | 45 | 22 | CPU |
| conservative_fusion | 114 | 9 | CPU |
| UVE-Net (large) | 518 | 1.9 | GPU (3-frame window) |
| UVE-Net-s | 56 | 18 | GPU (3-frame window) |
| UnDIVE (incl. SlowTV depth + backscatter fit) | 874 | 1.1 | GPU + CPU (the backscatter curve fit is CPU-bound) |

The whole Stage C run took 471 s for 270 frames × 6 branches, plus the report.
At 1080p, expect roughly 4–7× longer per frame for the deep models.

## Findings
1. **Every branch preserves structure** (structure ≥ 0.99, edge recall ≥ 0.94 on every
   clip). None of them destroyed or invented texture on these scenes.
2. **UnDIVE scores the highest UCIQE (0.407) but fails the safety checks on all 3 clips.**
   Tracing the official pipeline step by step showed **both failures come from its
   backscatter-removal step**, not from the neural network:
   * **clipping:** subtracting the fitted backscatter sets **12 % of pixels to 0**
     (original: 0 %);
   * **flicker:** the backscatter is re-fitted independently on every frame, so the
     estimated water colour jitters (B∞ red 0.256 → 0.249 → 0.255).
     Frame-to-frame colour change: original 0.25 → after backscatter removal 1.36 →
     network output 1.40 → final 1.40.
   This is the strongest example so far that **a high UCIQE does not mean a safe result**.
3. **UVE-Net** gives a natural, mild dehaze, with about 6–8× more frame-to-frame colour change
   than the classical branches, still within limits. Edge recall drops to 0.94 on the
   wreck: fine railing detail is slightly smoothed.
4. **UVE-Net-s is about 9× faster than UVE-Net** with similar scores. It is the realistic
   candidate if near-real-time video enhancement is investigated later.
5. **Selection:** following the Stage B hint (moderate degradation → conservative),
   the conservative branch passed on all three clips and was selected. The deep models were
   evaluated as full candidates and are in the report for comparison.

## Limitations
* Demo input only: real stills, artificial motion. Real ROV/UVEB footage is required in Stage E.
* The flicker check is a mean-colour test. RAFT motion-aligned temporal error is Stage E work.
* UnDIVE depth: the official repository does not include the depth-saving step, so
  depth = 1/SlowTV disparity is an assumption (see `third_party/README.md`).
* Software differs from the authors' setups (PyTorch 2.14 vs 1.10–2.0; timm 1.0.31 vs 0.6.12).
  Strict weight loading shows the networks are identical. Small numerical differences
  between library versions are possible.
* Ucolor was not run (TensorFlow 1.6 / CUDA 9 / MATLAB GDCP stack).
* Thresholds are initial values, not yet calibrated.
* A possible follow-up experiment (not done, it would deviate from the official
  method): smooth UnDIVE's backscatter coefficients over time, as the
  conservative branch does with its colour gains. This would test whether the flicker
  then disappears.
