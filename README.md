# SUBSEA SOLUTION: AI-assisted underwater inspection (FYP)

Final Year Project, BS Computer Science, COMSATS University Islamabad (Attock).
A remotely operated vehicle (ROV) records video of underwater structures. This software
turns that video into **trustworthy inspection evidence**:

```
recorded ROV video
   │  Stage A  evidence preservation (read-only copy, SHA-256, every frame timestamped)
   │  Stage B  quality analysis + clip formation (focus, exposure, colour cast, haze, motion)
   │  Stage C  selective enhancement: original / classical / UVE-Net / UnDIVE + safety checks
   │  Stage E  validation on real paired datasets (PSNR, SSIM, LPIPS, colour error, structure, temporal)
   └─ Phase 7  defect detection (YOLO): original vs enhanced vs mixed-domain training
```

Core rule of the approach: **never assume enhancement is better.** The original is
always kept, and every enhanced result must prove that it keeps cracks, edges and
textures, does not flicker, and actually helps inspection.

## Repository layout
| Folder | What is inside |
|---|---|
| [`project/`](project/) | **All project code**: the `uwinspect` Python package, tests, configs, scripts, documentation. Start with [`project/README.md`](project/README.md) |
| [`resources/`](resources/) | **Everything the project is built on**: research papers (open-access PDFs plus links), the approach report, datasets list, references. Start with [`resources/README.md`](resources/README.md) |
| [`datasets/`](datasets/) | Datasets versioned in git: LSUI (paired underwater images), corrosion and rust detection sets, with download scripts and provenance logs |

Large files are **not** in git: model weights, third-party model code, downloaded
benchmarks (UIEB), outputs and training runs. They live in a local *data root*
(see "Setup").

## Setup (Windows / PowerShell; Linux works the same)
```powershell
git clone https://github.com/rizwanshams004-cmd/SUBSEA-SOLUTION-DATASET
cd SUBSEA-SOLUTION-DATASET\project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# PyTorch with CUDA (pick the build for your GPU driver: https://pytorch.org)
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Choose where large files go: create `project/local_paths.toml`
```toml
[paths]
data_root = "D:/FYP"      # any folder with ~10 GB free
```
Then fetch the official models and the benchmark datasets (pinned commits, SHA-256 checked):
```powershell
.\.venv\Scripts\python.exe scripts\setup_third_party.py     # UVE-Net, UnDIVE, SlowTV (~1.6 GB)
.\.venv\Scripts\python.exe scripts\download_datasets.py uieb # UIEB (~1.5 GB)
.\.venv\Scripts\python.exe -m pytest -q                      # everything should pass
```

## Status
| Part | Status |
|---|---|
| Stage A: ingestion, evidence integrity | ✅ done, tested |
| Stage B: quality analysis, clips, keyframes | ✅ done, tested |
| Stage C: original, conservative, Ancuti fusion, UVE-Net (+small), UnDIVE | ✅ done, tested; Ucolor not runnable (TensorFlow 1.6 stack) |
| Stage E: paired-reference evaluation | ✅ LSUI 400 pairs incl. selective rule ([results](project/docs/RESULTS_stage_e_lsui.md)); ✅ RAFT temporal test on 5 real videos; 🔄 UIEB running |
| Phase 7: defect segmentation on LIACi (original / enhanced / mixed / control / selective) | ✅ 7 models trained and cross-evaluated (one seed each; official LIACi split, **potentially optimistic** because neighbouring video frames leak into the test set; leakage-safe re-run in progress, see `project/docs/DATASET_SURVEY.md`); findings, severity and P1–P3 ranking |
| Everything else the proposal promised | see the audit below |
| Stage F: local dashboard (`uwinspect dashboard` → http://localhost:8501) | ✅ first version: all stages, live training, CPU detection demo, datasets, results |
| Stage D (ROI annotation) | ⏳ next |

## Proposal audit and roadmap
What the approved proposal promised, what is complete / partial / missing (verified against code and results),
and the phased plan for the rest: [`project/docs/PROPOSAL_AUDIT_AND_ROADMAP.md`](project/docs/PROPOSAL_AUDIT_AND_ROADMAP.md).

## Working together
* `main` always passes `pytest`. Pull before you start: `git pull`.
* Never commit weights, datasets downloaded by scripts, `local_paths.toml`, or outputs.
  `.gitignore` already covers them.
* New algorithm = new module + test + an entry in `project/docs/HOW_IT_WORKS.md`.
