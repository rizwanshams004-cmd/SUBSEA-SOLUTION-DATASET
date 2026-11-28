# Third-party models: provenance

Only official code and official pretrained weights are used. Nothing here is
re-implemented from a paper. Downloaded on 2026-11-29; everything is stored on D:.

| Model | Paper | Repository (commit) | Weights (SHA-256) | Licence |
|---|---|---|---|---|
| UVE-Net (large) | Xie et al., CVPR 2024 | github.com/yzbouc/UVEB @ `a9c38b28` | `UVE-Net/pretrained/large_net_g.pth` (in repo) `68114f50…31bc` | MIT |
| UVE-Net (small) | same | same | `samll_net_g.pth` (in repo) `aacaa9f6…c3b` | MIT |
| UnDIVE | Srinath et al., WACV 2025 | github.com/suhas-srinath/undive @ `7fac42cb` | `UnDIVE_100.pth` `a629132d…d7f`, `DDPM_100.pth` `9f884459…4da` (official Google Drive zip `834fe9b0…ab3`, 80 MB) | **No licence file published.** Used for academic research only |
| SlowTV KBR (depth, needed by UnDIVE) | Spencer et al., ICCV 2023 | github.com/jspenmar/slowtv_monodepth @ `4e3d663a` | `kbr.ckpt` `2190baab…0433` (1.49 GB, official Dropbox link) | GPL-3.0 + Commons Clause: academic use allowed, **selling not allowed** |
| Ucolor | Li et al., TIP 2021 | github.com/Li-Chongyi/Ucolor @ `08df4811` (README only) | not downloaded | MIT (academic) |

Full hashes are in `src/uwinspect/enhance/deep.py` (`WEIGHT_HASHES`) and are
checked every time a branch is used. A changed file makes the branch unavailable.

## Verification done
| Check | Result |
|---|---|
| UVE-Net large: `load_state_dict(strict=True)` | all keys match; 4,525,254 params; `num_feat` 24 (= official config) |
| UVE-Net small: strict load | all keys match; 526,374 params; `num_feat` 12, read from the checkpoint (no official config for small) |
| UnDIVE: official `strict=False` load | **0 missing, 0 unexpected keys** (i.e. an exact match); 6,723,093 params (paper: 6.723 M) |
| SlowTV KBR: strict load | all keys match; 92,652,500 params |
| GPU | GTX 1660 SUPER, CUDA 12.6, PyTorch 2.14.1 |

## Deviations from the official setups (all recorded)
* **Software versions.** The repos target Linux, PyTorch 1.10–2.0 and Python 3.10.
  This project runs Windows, PyTorch 2.14.1 and Python 3.12. SlowTV pins `timm 0.6.12`, which
  does not run on Python 3.12; `timm 1.0.31` is used and strict loading confirms that
  every ConvNeXt weight maps to the same layer. `kornia` is pinned to 0.6.10 as in SlowTV.
* **UVE-Net** is imported without the BasicSR training framework (cupy/mmcv are not
  needed for inference). The three objects the architecture files use (a logger, a
  registry decorator, the package path) are provided as minimal stand-ins.
  It runs as a 3-frame sliding window (official training uses `num_frame: 3`) with
  reflected frames at clip boundaries, keeping the centre output.
* **SlowTV**: `pretrained=False` when building the network. The stored config says
  True, which would download ImageNet weights only to overwrite them with KBR.
* **UnDIVE depth maps**: the repository does not include the step that saves depth
  maps. Its loader expects depth (the disparity→depth line is commented out), so
  SlowTV disparity is converted with depth = 1/disparity and saved as a full-range
  16-bit PNG. This is an assumption.
* **UnDIVE backscatter removal** uses random restarts. The random seed is set to the frame
  number so results are reproducible.
* **Ucolor not run.** The official code needs TensorFlow 1.6 / Python 3.5 / CUDA 9.0,
  plus MATLAB GDCP transmission maps. That stack cannot be installed next to this
  environment, and the weights are only in the TensorFlow/MindSpore archives.
