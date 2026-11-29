# Reproducing every result (for Jawad and the team)

Everything large (about 15 GB) goes to one **data folder** that you choose. Nothing large goes into git.
Tested on Windows 11, Python 3.12, NVIDIA GTX 1660 SUPER 6 GB, CUDA 12.6 build of PyTorch.

## 0. Requirements
* Python 3.10+ (3.12 used), Git, Git LFS, FFmpeg ≥ 5.1 on PATH
* NVIDIA GPU with ≥ 6 GB (a CPU works for Stages A–C classical branches, but deep models and training are very slow)
* WinRAR (UnRAR) or 7-Zip, only to unpack UIEB
* About 15 GB free on the drive of your data folder

## 1. Get the code
```powershell
git clone https://github.com/rizwanshams004-cmd/SUBSEA-SOLUTION-DATASET
cd SUBSEA-SOLUTION-DATASET
git checkout image-processing-pipeline        # results under review live on this branch
cd project
```

## 2. Choose the data folder
Create `project/local_paths.toml` (it is git-ignored):
```toml
[paths]
data_root = "D:/FYP"     # weights, datasets, outputs, caches all go here
```
Optional but recommended on a small C: drive: keep pip's cache there too:
```powershell
New-Item -ItemType Directory -Force D:\FYP\.cache\pip | Out-Null
$env:PIP_CACHE_DIR = "D:\FYP\.cache\pip"; $env:TEMP = "D:\FYP\.cache\tmp"; $env:TMP = $env:TEMP
```

## 3. Python environment
```powershell
python -m venv D:\FYP\.venv
D:\FYP\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
D:\FYP\.venv\Scripts\python.exe -m pip install -e ".[dev]"
D:\FYP\.venv\Scripts\python.exe -m pip install einops scipy scikit-image tqdm torchsummary matplotlib "kornia==0.6.10" timm rich torchmetrics pandas scikit-learn lpips ultralytics gdown
```
Why these: `einops` (UVE-Net), `scipy`/`scikit-image` (UnDIVE, metrics), `kornia 0.6.10` + `timm`
(SlowTV, pinned as by its authors), `lpips` (Stage E), `ultralytics` (detector), `gdown` (Drive folders).

## 4. Official models (pinned commits, SHA-256 checked)
```powershell
D:\FYP\.venv\Scripts\python.exe scripts\setup_third_party.py          # UVE-Net, UnDIVE, SlowTV (~1.6 GB)
```

## 5. Datasets
LSUI and the corrosion sets are already in the repository (`../datasets`). Download the rest:
```powershell
D:\FYP\.venv\Scripts\python.exe scripts\download_datasets.py liaci          # 1.0 GB, CC BY-NC-SA 4.0
D:\FYP\.venv\Scripts\python.exe scripts\download_datasets.py uve38k_part1   # 2.7 GB, real video
D:\FYP\.venv\Scripts\python.exe scripts\download_datasets.py uieb           # 1.5 GB, NEVER commit (licence)
```
If UIEB says "quota exceeded", Google Drive's daily limit was hit; run it again the next day.

## 6. Check the installation
```powershell
D:\FYP\.venv\Scripts\python.exe -m pytest -q      # tests skip automatically when data/weights are missing
```

## 7. Run the experiments
| Result | Command | Time (GTX 1660 SUPER) |
|---|---|---|
| Stage A–C on any video | `uwinspect run VIDEO --workspace D:\FYP\workspace` then `uwinspect enhance D:\FYP\workspace\<id>` | ~3 s/frame with all deep branches at 640 px |
| Stage E on LSUI (400 pairs) | `uwinspect evaluate-paired lsui --n 400` | ~35 min |
| LIACi datasets | `uwinspect detector prepare --variant conservative` (and `selective`, `uvenet`) | 7–40 min each |
| One detector regime | `uwinspect detector train --regime R1_original --epochs 40` | ~1 h (R3/R4: ~2 h) |
| Cross-evaluation + pictures | `uwinspect detector report` | ~10 min |
| Temporal study (real video) | `python scripts\run_temporal_study.py` | ~1–2 h |
| **Everything, in report order** | `powershell -ExecutionPolicy Bypass -File scripts\run_full_study.ps1 -Uwinspect D:\FYP\.venv\Scripts\uwinspect.exe` | ~12 h |
| Rebuild the report | `python scripts\build_report.py` | seconds |
| **Dashboard** (all stages, live training, detection demo) | `uwinspect dashboard` → open **http://localhost:8501** | starts in ~5 s; CPU only, safe during training |

(`uwinspect` = `D:\FYP\.venv\Scripts\uwinspect.exe`.)

## 8. Where the outputs are
```
D:\FYP\workspace\stage_e\lsui_test400\        summary.md, per_image.csv, examples\, selective_decisions.csv
D:\FYP\workspace\stage_e\temporal_uve38k\     summary.md, all_rows.csv
D:\FYP\workspace\uve38k_<video>\              Stage A–C outputs + metrics\temporal_structure.csv
D:\FYP\workspace\detection\datasets\          LIACi in YOLO format (original / conservative / selective / uvenet)
D:\FYP\runs\detector\<run>\                   weights\best.pt + last.pt, results.csv, results.png,
                                              MaskPR_curve.png, confusion_matrix.png, eval.json, predictions\
D:\FYP\runs\detector\cross_eval.md            every model × every test version
project\docs\EXPERIMENTAL_REPORT.md            the assembled report (in git)
```

## 9. Known pitfalls
* **GPU memory on Windows:** the driver silently spills to system RAM, which makes training 4× slower. The code caps
  PyTorch at 92 % of the card (`detection/train.py`). Do not run two GPU jobs at the same time.
* **Ultralytics disables mixed precision on GTX 16xx cards.** This is expected and makes training slower.
* **Never commit** `local_paths.toml`, weights, UIEB, LIACi, or anything under the data folder.
* **Power cuts.** The study is restart-safe: finished runs are skipped, an interrupted training run
  resumes from its last epoch (`weights/last.pt`), and the temporal study redoes only an unfinished video.
  To restart automatically after a reboot, install a logon task (current user, no admin):
  `powershell -ExecutionPolicy Bypass -File scripts\resume_after_reboot.ps1 -Install`
  It starts the dashboard, restarts the study if it is unfinished and not running, logs to
  `D:\FYP\.cache\resume_after_reboot.log`, and removes itself once the study has finished.
  Remove it by hand with `-Uninstall`. Note: it runs when you **log in**; the PC must also power on
  after a cut (BIOS setting "Restore on AC power loss" = Power On), and Windows must log in.
