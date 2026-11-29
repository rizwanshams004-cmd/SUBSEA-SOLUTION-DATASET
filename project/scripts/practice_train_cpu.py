"""PRACTICE run: train a tiny defect-segmentation model yourself, on the CPU, in a few minutes.

    python scripts/practice_train_cpu.py

It is the SAME code path as the real study (same dataset files, same YOLO calls),
only much smaller, so you can watch every step and every epoch:
  real study : 1,233 training images, 640 px, 40 epochs, YOLO11s, GPU  -> ~1 hour per run
  this script:    40 training images, 320 px,  3 epochs, YOLO11n, CPU  -> a few minutes
The numbers it reaches are meaningless (far too little training); the point is to SEE
how training works. It runs on the CPU, so it does not disturb training on the GPU.
Output goes to <data root>/runs/practice/ (not into git).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # STEP 0: hide the GPU (the real study is using it)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.detection.liaci import CLASSES, OUT  # noqa: E402
from uwinspect.paths import RUNS, use_data_drive_for_caches  # noqa: E402


def main() -> None:
    use_data_drive_for_caches()             # caches on D:, not C:

    # STEP 1: the dataset. 'liaci_original' was created by `uwinspect detector prepare`:
    #   images/train/*.jpg  +  labels/train/*.txt  (one line per defect outline:
    #   "<class number> x1 y1 x2 y2 ..." with coordinates between 0 and 1)
    src = OUT / "liaci_original"
    train_imgs = sorted((src / "images" / "train").glob("*.jpg"))[:40]
    val_imgs = sorted((src / "images" / "val").glob("*.jpg"))[:15]
    print(f"STEP 1  dataset: {src}\n        using {len(train_imgs)} train and {len(val_imgs)} val images")
    first_label = src / "labels" / "train" / (train_imgs[0].stem + ".txt")
    line = first_label.read_text().splitlines()[0].split()
    print(f"        example label line: class {line[0]} = {CLASSES[int(line[0])]}, "
          f"{(len(line) - 1) // 2} outline points")

    # STEP 2: a small data file telling YOLO where the images are (YOLO finds the labels
    # itself: same path with 'images' replaced by 'labels').
    work = RUNS / "practice"
    work.mkdir(parents=True, exist_ok=True)
    for name, imgs in (("train.txt", train_imgs), ("val.txt", val_imgs)):
        (work / name).write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")
    data_yaml = work / "data.yaml"
    data_yaml.write_text(f"train: {(work / 'train.txt').as_posix()}\nval: {(work / 'val.txt').as_posix()}\n"
                         f"nc: {len(CLASSES)}\nnames: [{', '.join(CLASSES)}]\n", encoding="utf-8")
    print(f"STEP 2  data file: {data_yaml}")

    # STEP 3: load a model that was pre-trained on everyday photos (COCO). Training
    # then only has to ADAPT it to underwater defects ("transfer learning").
    from ultralytics import YOLO
    model = YOLO("yolo11n-seg.pt")
    print("STEP 3  model: YOLO11n-seg (nano, pre-trained on COCO)")

    # STEP 4: train. Every epoch = one pass over all training images, then a check on the
    # validation images. Watch the table: losses should go DOWN, mAP should go UP.
    print("STEP 4  training (each epoch prints a progress bar, then validation scores) ...\n")
    model.train(data=str(data_yaml), epochs=3, imgsz=320, batch=8, device="cpu", workers=0,
                project=str(work), name="run", exist_ok=True, plots=True, verbose=True)

    # STEP 5: where the results are
    run = work / "run"
    print(f"\nSTEP 5  results saved in {run}")
    print(f"        results.csv  = one row per epoch (the same file the dashboard plots)")
    print(f"        weights/best.pt = the trained model")
    print("\nresults.csv:")
    print((run / "results.csv").read_text())


if __name__ == "__main__":   # needed on Windows
    main()
