"""Training regimes for the enhancement-for-detection study (Saleem 2026, Awad 2026).

             train on                     validate on   test on
R1_original  original                     original      original + enhanced
R2_enhanced  enhanced                     enhanced      enhanced + original
R3_mixed     original + enhanced          original      original + enhanced
R4_control   original + original (x2)     original      original + enhanced
R4 is the control that Saleem et al. lack: mixed training sees each image twice
per epoch, so R4 checks whether R3's gain comes from enhancement or just from
twice the training steps.

Every model is tested on BOTH test versions:
  original test  = what the detector sees if frames are NOT enhanced
  enhanced test  = what it sees if every frame IS enhanced before detection

Detector: Ultralytics YOLO11 instance segmentation (AGPL-3.0), COCO-pretrained.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..paths import CACHE, RUNS, use_data_drive_for_caches
from .liaci import CLASSES, CRITERIA, OUT, regime_yaml

REGIMES = {
    "R1_original": (["original"], "original"),
    "R2_enhanced": (["{enh}"], "{enh}"),
    "R3_mixed": (["original", "{enh}"], "original"),
    "R4_control": (["original", "original"], "original"),
}


GPU_MEMORY_FRACTION = 0.92


def _setup():
    """Caches on the data drive, and a hard cap on GPU memory.

    Why the cap: on Windows, recent NVIDIA drivers silently move GPU allocations that
    exceed the card's memory into system RAM ("sysmem fallback"). A transient 9 GB
    spike in the first batch made every later step 4x slower (1.6 s vs 0.42 s per
    batch, measured on the 6 GB GTX 1660 SUPER). With the cap, PyTorch picks
    algorithms that fit and stays on the card (peak 4.8 GB at batch 8)."""
    use_data_drive_for_caches()
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    from ultralytics import settings
    (CACHE / "ultralytics" / "weights").mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    settings.update({"runs_dir": str(RUNS), "weights_dir": str(CACHE / "ultralytics" / "weights"),
                     "datasets_dir": str(OUT)})
    os.chdir(CACHE / "ultralytics" / "weights")  # pretrained weights download here, not into the repo


def train_regime(name: str, enhancement: str = "conservative", model: str = "yolo11s-seg.pt",
                 epochs: int = 60, imgsz: int = 640, batch: int = 8, seed: int = 0,
                 patience: int = 20) -> dict:
    _setup()
    from ultralytics import YOLO
    train_v, val_v = REGIMES[name]
    train_v = [v.format(enh=enhancement) for v in train_v]
    val_v = val_v.format(enh=enhancement)
    run = f"{name}_{enhancement}_{Path(model).stem}_s{seed}"
    run_dir = RUNS / "detector" / run
    if (run_dir / "eval.json").is_file():  # already finished: restarts are safe and cheap
        print(f"{run}: already trained and evaluated, skipping")
        return json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    yaml = regime_yaml(run, train_v, val_v, val_v)
    last = run_dir / "weights" / "last.pt"
    resumed = False
    if last.is_file():
        # Interrupted (e.g. power cut): continue from the last finished epoch. last.pt holds the
        # weights, optimiser state and epoch number, so the run continues exactly where it stopped.
        try:
            print(f"{run}: resuming from {last}")
            YOLO(str(last)).train(resume=True)
            resumed = True
        except Exception as exc:  # e.g. last.pt half-written when power was lost
            print(f"{run}: resume failed ({exc}); restarting this run from scratch")
    if not resumed:
        if run_dir.exists():  # start clean (Ultralytics would append to an old results.csv)
            import shutil
            shutil.rmtree(run_dir)
        YOLO(model).train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
                          deterministic=True, patience=patience, workers=2, project=str(RUNS / "detector"),
                          name=run, exist_ok=True, plots=True, verbose=False)
    best = RUNS / "detector" / run / "weights" / "best.pt"
    result = {"run": run, "regime": name, "enhancement": enhancement, "model": model, "epochs": epochs,
              "imgsz": imgsz, "batch": batch, "seed": seed, "train_on": train_v, "val_on": val_v,
              "test": {v: evaluate(best, v, imgsz) for v in ("original", enhancement)}}
    (RUNS / "detector" / run / "eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate(weights: Path, test_variant: str, imgsz: int = 640) -> dict:
    from ultralytics import YOLO
    yaml = regime_yaml(f"eval_{test_variant}", ["original"], test_variant, test_variant)
    r = YOLO(str(weights)).val(data=str(yaml), split="test", imgsz=imgsz, batch=8, plots=False,
                               verbose=False, project=str(RUNS / "detector" / "_eval"), name="tmp", exist_ok=True)
    per_class = {c: float(r.seg.maps[i]) for i, c in enumerate(CLASSES)}
    return {"box_map50": float(r.box.map50), "box_map50_95": float(r.box.map),
            "mask_map50": float(r.seg.map50), "mask_map50_95": float(r.seg.map),
            "mask_map50_95_criteria": sum(per_class[c] for c in CRITERIA) / len(CRITERIA),
            "mask_map50_95_per_class": per_class}


def summary_markdown() -> str:
    rows = [json.loads(p.read_text()) for p in sorted((RUNS / "detector").glob("*/eval.json"))]
    out = ["| run | train on | test: original mask mAP50 / 50-95 / criteria | test: enhanced mask mAP50 / 50-95 / criteria |",
           "|---|---|---|---|"]
    for r in rows:
        cells = []
        for v in ("original", r["enhancement"]):
            t = r["test"][v]
            cells.append(f"{t['mask_map50']:.3f} / {t['mask_map50_95']:.3f} / {t['mask_map50_95_criteria']:.3f}")
        out.append(f"| {r['run']} | {' + '.join(r['train_on'])} | {cells[0]} | {cells[1]} |")
    return "\n".join(out) + "\n\ncriteria = mean mask mAP50-95 over " + ", ".join(CRITERIA) + "\n"
