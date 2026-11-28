# uwinspect: selective underwater video enhancement for ROV inspection

Implementation of the *Research Based Underwater Video Enhancement Approach for
ROV Inspection* (approach report, 12 Nov 2026). Offline processing first.

| Stage | Module | Status |
|---|---|---|
| A Ingestion & evidence preservation | `stage_a_ingest.py`, `video_io.py`, `provenance.py` | done, tested |
| B Clip formation & quality analysis | `stage_b_quality.py`, `quality/` | done, tested |
| C Selective enhancement | `stage_c_enhance.py`, `enhance/`, `report.py` | original, conservative, conservative_fusion, **UVE-Net, UVE-Net-s, UnDIVE (official weights, GPU)** done and tested. Ucolor not runnable (TF 1.6 stack). Provenance: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md); results: [docs/RESULTS_stage_c_demo.md](docs/RESULTS_stage_c_demo.md) |
| D Defect-region pairs | | later |
| E Validation & method selection | `stage_e/` | in progress: paired-reference evaluation on UIEB / LSUI |
| F Local interface | | later |

Plain-language explanation of every step: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Code map
```
src/uwinspect/
  paths.py            where large files live (data root, set in local_paths.toml)
  config.py           every threshold and parameter (written into each manifest)
  provenance.py       SHA-256, manifest, acceptance-check records
  video_io.py         FFmpeg decode/encode with exact timestamps
  stage_a_ingest.py   Stage A
  stage_b_quality.py  Stage B   (quality/ : indicators, UCIQE/UIQM, temporal, clips)
  stage_c_enhance.py  Stage C   (enhance/: colour, branches, deep models, checks, windowing)
  report.py           visual HTML report
  checkpoint_inspect.py  open .pth files safely without running them
  cli.py              the `uwinspect` command
scripts/              setup_third_party.py, download_datasets.py, demo builders
tests/                pytest suite (synthetic ground truth + real model checks)
docs/                 HOW_IT_WORKS.md (plain language), THIRD_PARTY.md, results
```

## Setup (Windows, PowerShell)
Requires Python ≥ 3.10 and FFmpeg ≥ 5.1 on PATH. See the repository README for the
full setup (PyTorch, official model weights, datasets, `local_paths.toml`).
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

## Usage
```powershell
.\.venv\Scripts\uwinspect.exe run dive01.mp4 --workspace workspace
.\.venv\Scripts\uwinspect.exe analyze workspace\insp_... --export-raw-clips --config configs\default.toml
.\.venv\Scripts\uwinspect.exe verify workspace\insp_...
.\.venv\Scripts\uwinspect.exe inspect-checkpoint model.pth --json report.json
```

## Output (per inspection)
```
insp_<date>_<hash8>/
  original/<video>            read-only, byte-identical evidence copy
  metadata/source.json        codec, resolution, colour format, streams, hash
  metadata/ffprobe_raw.json   untouched ffprobe output
  metadata/frame_index.csv    frame_idx, pts, pts_time, duration, key_frame, pict_type
  metadata/timing.json        fps, VFR detection, gaps (dropped frames)
  metrics/frame_quality.csv   all indicators + flags for every frame
  clips/clips.json            clip table with condition and initial branch hint
  clips/clip_0001/clip.json   summary, keyframes, original-branch reference
  clips/clip_0001/keyframes/  f<frame>_t<seconds>.png (lossless, native resolution)
  clips/clip_0001/raw/        optional FFV1 lossless clip + frames.csv (source frame, pts)
  manifests/processing.json   every step: params, software versions, output hashes, checks
```

## Stage B indicators and their basis
| Indicator | Method | Reference |
|---|---|---|
| Focus | variance of Laplacian, Tenengrad; blur judged **relative to the clip median**, both must agree | Pertuz et al. 2013 |
| Noise | Immerkær fast noise estimate on a native-resolution crop | Immerkær 1996 |
| Exposure / clipping | CIELab L statistics; clipping on the native frame | n/a |
| Colour cast | magnitude and hue angle of mean CIELab (a, b) | n/a |
| Contrast | RMS, percentile (p99 − p1) and local contrast of L | n/a |
| Haze / backscatter (proxy) | underwater dark channel (G, B) **and** low contrast | He et al. 2009; Drews et al. 2013 |
| UCIQE, UIQM | supporting only; coefficients checked against the papers | Yang & Sowmya 2015; Panetta et al. 2016 |
| Similarity / duplicates | SSIM, mean absolute difference, exact digest; flagged, never deleted | Wang et al. 2004 |
| Motion | Farneback flow: global (camera) and residual (plume / bubble) motion | Farnebäck 2003 |
| Clip boundaries | adaptive histogram cut (median + k·MAD) and low SSIM; colour drift; max length; overlap context | n/a |

## Validation findings so far (synthetic ground-truth video, `tests/`)
* Hard cuts found exactly; no false cut during a slow pan.
* Blur, duplicates and underexposure detected on the known frames (≥ 90 % / 100 % / 100 %).
* FFV1 original-branch clips are bit-identical to the decoded evidence frames.
* **UISM (UIQM sharpness) is not monotonic with blur on smooth, low-texture
  surfaces.** EME ignores blocks whose minimum is 0. Focus therefore uses LAPV and
  Tenengrad, and UISM is reported only.
* **The dark-channel haze proxy fires on clean, neutral grey surfaces.** Haze now
  also requires compressed contrast, as the formation model I = J·t + A(1 − t) implies.
* Speed: Stage B analyses 1080p at about 10 frames/s on the development laptop
  (CPU only), so a 10-minute 30 fps dive takes about 30 min. Lossless FFV1
  original-branch export costs about 0.8 MB per 1080p frame (about 14 GB for that
  dive), so it is off by default; clips reference the evidence copy instead.
* Every threshold is an initial value, to be calibrated on real footage.
