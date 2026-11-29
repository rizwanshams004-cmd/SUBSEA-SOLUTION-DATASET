"""Watch detector training live: one readable line per finished epoch.

    python scripts/watch_training.py            # follows every run, Ctrl+C to stop

WHERE DO EPOCHS COME FROM?
  Ultralytics (the YOLO library) appends ONE ROW to
      <data root>/runs/detector/<run name>/results.csv
  at the end of every epoch: losses on the training images, then precision,
  recall and mAP measured on the validation images. This script just re-reads
  those files every few seconds and prints any new rows. It does not touch the
  GPU, so it is safe while training runs.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import RUNS  # noqa: E402  (where training runs are saved)

# results.csv column -> short name printed here
COLUMNS = {
    "train/seg_loss": "seg_loss",           # how wrong the predicted outlines are (lower = better)
    "train/cls_loss": "cls_loss",           # how wrong the class names are       (lower = better)
    "metrics/precision(M)": "precision",    # of the predicted outlines, share that are correct
    "metrics/recall(M)": "recall",          # of the true defects, share that were found
    "metrics/mAP50(M)": "mAP50",            # outline overlap score, loose (50 %) threshold
    "metrics/mAP50-95(M)": "mAP50-95",      # same, averaged over strict thresholds = main number
}


def total_epochs(run: Path) -> str:
    for line in (run / "args.yaml").read_text(encoding="utf-8").splitlines() if (run / "args.yaml").is_file() else []:
        if line.startswith("epochs:"):
            return line.split(":", 1)[1].strip()
    return "?"


def main() -> None:
    seen: dict[str, int] = {}          # run name -> how many epochs already printed
    print(f"Watching {RUNS / 'detector'}  (Ctrl+C to stop)\n")
    header = f"{'run':42s} {'epoch':>7s} {'min':>5s} " + " ".join(f"{v:>9s}" for v in COLUMNS.values())
    print(header)
    print("-" * len(header))
    while True:
        for run in sorted((RUNS / "detector").glob("R*")):
            f = run / "results.csv"
            if not f.is_file():
                continue
            with open(f, encoding="utf-8") as fh:
                rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
            for r in rows[seen.get(run.name, 0):]:
                vals = " ".join(f"{float(r[c]):9.3f}" for c in COLUMNS)
                print(f"{run.name:42s} {r['epoch']:>3s}/{total_epochs(run):<3s} "
                      f"{float(r['time']) / 60:5.0f} {vals}", flush=True)
            seen[run.name] = len(rows)
        time.sleep(10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
