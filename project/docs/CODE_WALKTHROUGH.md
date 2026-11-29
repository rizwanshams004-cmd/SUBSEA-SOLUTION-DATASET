# Code walkthrough: what happens when you run a command

Read this with the code open next to it. Paths are relative to `project/`.

## 1. Every command starts in `src/uwinspect/cli.py`
`uwinspect.exe` is a small launcher (created by `pip install -e .`, see `pyproject.toml`)
that calls `main()` in `cli.py`. `main()` reads the words you typed and sends you to
the right module:

| You type | `cli.py` calls | Module |
|---|---|---|
| `uwinspect run video.mp4` | `ingest()` then `analyze()` | `stage_a_ingest.py`, `stage_b_quality.py` |
| `uwinspect enhance <inspection>` | `enhance()` | `stage_c_enhance.py` |
| `uwinspect evaluate-paired lsui` | `evaluate_paired()` | `stage_e/paired_eval.py` |
| `uwinspect detector prepare` | `liaci.build()` | `detection/liaci.py` |
| `uwinspect detector train` | `train_regime()` | `detection/train.py` |
| `uwinspect detector report` | `cross_evaluate()`, `visualise()` | `detection/report.py` |
| `uwinspect dashboard` | starts Streamlit | `dashboard/app.py` |

## 2. Where do files go? `src/uwinspect/paths.py`
Code lives in git; big files do not. `paths.py` reads `local_paths.toml`
(`data_root = "D:/FYP"`) and defines:
`WORKSPACE` (inspection outputs), `RUNS` (training runs), `DATA` (downloaded datasets),
`THIRD_PARTY` (official models), `CACHE`. Every other module imports these names,
so changing one line in `local_paths.toml` moves everything.

## 3. Following one training run, step by step
Command: `uwinspect detector train --regime R1_original --epochs 40`

1. **`cli.py`** sees `detector train` and calls
   `train_regime("R1_original", "conservative", "yolo11s-seg.pt", 40, ...)`.
2. **`detection/train.py: train_regime()`**
   * looks up the regime in `REGIMES`: R1 = train on `original`, validate on `original`;
   * builds the run name `R1_original_conservative_yolo11s-seg_s0`;
   * skips it if it already finished (`eval.json` exists), cleans it if it was interrupted;
   * writes a data file with `liaci.regime_yaml()` that says which image folders to use;
   * calls Ultralytics: `YOLO(model).train(data=..., epochs=40, batch=8, ...)`.
3. **Ultralytics (the YOLO library) does the epochs.** For each epoch it:
   * shows the model every training image once (progress bar `x/155` = batches of 8 images),
     computes the **losses** (how wrong it was) and adjusts the network to be less wrong;
   * then measures **precision, recall, mAP** on the 137 validation images;
   * **appends one row to `runs/detector/<run>/results.csv`**  ← *this is where epochs show up*;
   * saves `weights/last.pt` and, if this epoch is the best so far, `weights/best.pt`.
4. After the last epoch, **`train_regime()`** calls **`evaluate()`** twice: the best model on the
   **original** test images and on the **enhanced** test images (191 each). The scores go to
   `runs/detector/<run>/eval.json`.

### Where you can SEE the epochs
| Place | What it shows |
|---|---|
| `runs/detector/<run>/results.csv` | the raw numbers, one row per epoch (open in Excel) |
| `python scripts/watch_training.py` | the same rows, printed live, readable |
| dashboard → *Detector training (live)* | the same rows as curves, refreshed every 30 s |
| `D:\FYP\.cache\full_study.log` | the raw Ultralytics console output (progress bars) |
| `runs/detector/<run>/results.png` | Ultralytics' own curves, written at the end |

### What the numbers mean
| Column | Meaning | Good direction |
|---|---|---|
| `train/seg_loss` | how wrong the predicted outlines are | down |
| `train/cls_loss` | how wrong the class names are | down |
| `train/box_loss` | how wrong the boxes are | down |
| `metrics/precision(M)` | of all predicted outlines, the share that are real defects | up |
| `metrics/recall(M)` | of all real defects, the share that were found | up |
| `metrics/mAP50(M)` | overlap score with a loose threshold (50 %) | up |
| `metrics/mAP50-95(M)` | overlap score averaged over strict thresholds: **the main number** | up |
`(M)` = masks (outlines), `(B)` = boxes.

## 4. Where the dataset comes from: `detection/liaci.py`
* `splits()` reads the LIACi authors' `train_test_split.csv`: 1,370 train (we keep 10 % for
  validation) and 191 test images.
* `yolo_labels()` converts each expert polygon into a YOLO line
  `class x1 y1 x2 y2 ...` (coordinates divided by image width/height).
* `build(variant)` writes `images/` + `labels/`. For `original` it only links the files;
  for `conservative`, `uvenet` or `selective` it runs the enhancement on every image first.

## 5. Where enhancement decisions are made: `enhance/selector.py`
`select_for_image(img)`:
1. `image_condition()` measures the image (Stage B indicators) → condition, e.g. `clear`
   or `moderate_degradation`;
2. `PREFERENCE[condition]` gives the order in which to try methods (the approach's table);
3. each method's output is checked by `enhance/checks.py` (structure kept? edges kept? clipping?);
4. the first method that passes is used, otherwise the original + "human review".

## 6. Practice on your own
```powershell
cd D:\FYP\SUBSEA-SOLUTION-DATASET\project
D:\FYP\.venv\Scripts\python.exe scripts\practice_train_cpu.py   # your own tiny training, CPU, ~5 min
D:\FYP\.venv\Scripts\python.exe scripts\watch_training.py       # follow the real study live
```
Good exercises: open `results.csv` of the practice run in Excel; change `epochs=3` to `5` in
`practice_train_cpu.py` and compare; put a `print()` in `select_for_image()` and run
`uwinspect evaluate-paired lsui --n 5` to watch decisions happen.
