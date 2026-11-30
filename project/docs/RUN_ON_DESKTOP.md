# Running and editing the code on the project desktop (GPU)

The desktop already has everything installed: code, trained models, datasets and the Python environment.
Open **PowerShell** and run the commands below one at a time.

## 1. Go to the project and get the latest code

```powershell
cd D:\FYP\SUBSEA-SOLUTION-DATASET
git checkout image-processing-pipeline
git pull
cd project
```

Work only on the `image-processing-pipeline` branch. Do not merge into `main` until the results are reviewed.

## 2. Run the corrosion demo (YOLO model G1 on the GPU)

```powershell
D:\FYP\.venv\Scripts\python.exe scripts\demo_g1_corrosion.py
```

You should see output like this:

```
device: NVIDIA GeForce GTX 1660 SUPER
21 images with G1 corrosion detections; top 6 written to D:\FYP\workspace\demo (20 s)
image_1765.jpg 0.905
...
```

The result images are in `D:\FYP\workspace\demo\`: `g1_corrosion_demo.jpg` holds all six, and `_1` to `_6` are single
images. In each one, the left side is the original image with the expert's corrosion outline in green. The right side is
the model's prediction: a red mask and box with the confidence score. The number after each name is how well the
prediction overlaps the expert outline (1.0 = perfect).

If training is using the GPU, add `--cpu`. It takes about 80 s instead of 20 s.

## 3. Open the dashboard

```powershell
D:\FYP\.venv\Scripts\uwinspect.exe dashboard
```

Then open http://localhost:8501 in a browser. The dashboard runs its models on the CPU, so it never competes with training.

## 4. Other useful commands

```powershell
D:\FYP\.venv\Scripts\uwinspect.exe --help
```
Lists every command.

```powershell
D:\FYP\.venv\Scripts\uwinspect.exe models
```
Lists the trained models and how well each was validated.

```powershell
D:\FYP\.venv\Scripts\python.exe -m pytest tests -q
```
Runs the tests. Run them before committing.

## 5. Where to make changes

| What | File |
|---|---|
| Corrosion demo | `scripts/demo_g1_corrosion.py` |
| Dashboard pages | `src/uwinspect/dashboard/app.py` |
| Severity, risk, recommendations | `src/uwinspect/platform/assessment.py`, `recommendations.py` |
| PDF report | `src/uwinspect/platform/report_pdf.py` |
| Full video inspection pipeline | `src/uwinspect/platform/pipeline.py` |
| Which models are used | `src/uwinspect/platform/models.py` |
| Training experiments | `src/uwinspect/detection/experiments.py`, `scripts/run_*_study.py` |
| Progress tracker | `docs/MASTER_TRACKER.md` |

After a change, commit and push it:

```powershell
git add -A
git commit -m "Describe the change"
git push
```

## 6. Working on your own laptop (for example, on the dashboard's look)

You need Python 3.11 or newer, and Git. The download is about 2.7 GB, because the repository includes some datasets.

```powershell
git clone -b image-processing-pipeline https://github.com/rizwanshams004-cmd/SUBSEA-SOLUTION-DATASET.git
cd SUBSEA-SOLUTION-DATASET\project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\uwinspect.exe dashboard
```

All 17 dashboard pages open on a laptop without the trained models or prepared data (checked). Pages that need data
say "not produced yet" instead of showing results. That is enough to change layout, colours and text.
* **Colours, fonts, headings, cards:** `src/uwinspect/dashboard/style.py` holds the whole theme.
* **Page content and layout:** `src/uwinspect/dashboard/app.py` has one `page_...()` function per page, and the menu is
  `st.navigation` at the bottom.
* **Data loading:** `src/uwinspect/dashboard/data.py`.

Streamlit reloads the page when you save a file (choose "Always rerun" in the browser). Push the changes to the same
branch, and they can be pulled on the desktop to see them with the real results.

## 7. Rules (please keep them)

* **One GPU job at a time.** The GTX 1660 SUPER has 6 GB. Check with `nvidia-smi` first. Automatic training is paused
  while the file `D:\FYP\.cache\PAUSE_TRAINING` exists.
* **Keep big files on D:.** C: is almost full.
* **Never commit** model weights (`*.pt`), datasets, `outputs/`, `local_paths.toml` or any UIEB image. `.gitignore`
  already excludes most of them; check `git status` before committing.
* **Keep test data for the final check only.** Choose models on the validation split, never on the test split.
