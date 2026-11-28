"""Detector study outputs: cross-evaluation, visual predictions, summary tables.

cross_evaluate()  every trained model x every test-set version that exists
                  (original, conservative, selective, uvenet, ...): mask/box mAP and
                  per-class AP -> RUNS/detector/cross_eval.json + .md
visualise()       for fixed test images: expert outlines vs predicted outlines, on the
                  image version the model is tested on -> RUNS/detector/<run>/predictions/
Training curves, confusion matrices and PR curves are written by Ultralytics into
each run folder (results.png, MaskPR_curve.png, confusion_matrix.png, ...).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..paths import RUNS
from .liaci import CLASSES, CRITERIA, OUT

COLOURS = [(255, 255, 0), (0, 165, 255), (255, 0, 255), (0, 0, 255), (0, 0, 160), (200, 200, 200),
           (0, 255, 0), (128, 0, 128), (0, 255, 255), (255, 120, 120)]


def runs() -> list[Path]:
    return sorted(p.parent.parent for p in (RUNS / "detector").glob("*/weights/best.pt") if not p.parts[-3].startswith("_"))


def test_variants() -> list[str]:
    return [p.name.removeprefix("liaci_") for p in sorted(OUT.glob("liaci_*")) if (p / "images/test").is_dir()]


def cross_evaluate(progress=print) -> dict:
    from .train import _setup, evaluate
    _setup()
    results = {}
    for run in runs():
        results[run.name] = {}
        for v in test_variants():
            results[run.name][v] = evaluate(run / "weights" / "best.pt", v)
            t = results[run.name][v]
            progress(f"{run.name:45s} test={v:13s} mask mAP50 {t['mask_map50']:.3f}  50-95 {t['mask_map50_95']:.3f}")
    (RUNS / "detector" / "cross_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (RUNS / "detector" / "cross_eval.md").write_text(cross_eval_markdown(results), encoding="utf-8")
    return results


def cross_eval_markdown(results: dict) -> str:
    variants = sorted({v for r in results.values() for v in r}, key=lambda v: (v != "original", v))
    lines = ["## Mask mAP50-95 (all 10 classes): rows = training regime, columns = test images", "",
             "| model | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    for run, r in results.items():
        lines.append(f"| {run} | " + " | ".join(f"{r[v]['mask_map50_95']:.3f}" if v in r else "–" for v in variants) + " |")
    lines += ["", "## Mask mAP50-95 on the 4 inspection criteria (paint peel, defect, corrosion, marine growth)", "",
              "| model | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    for run, r in results.items():
        lines.append(f"| {run} | " + " | ".join(f"{r[v]['mask_map50_95_criteria']:.3f}" if v in r else "–" for v in variants) + " |")
    lines += ["", "## Per-class mask AP50-95 on the ORIGINAL test images", "",
              "| model | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for run, r in results.items():
        pc = r["original"]["mask_map50_95_per_class"]
        lines.append(f"| {run} | " + " | ".join(f"{pc[c]:.3f}" for c in CLASSES) + " |")
    return "\n".join(lines) + "\n"


def _draw(img, polys, thick=2, fill=True):
    over = img.copy()
    for c, pts in polys:
        if CLASSES[c] == "ship_hull":
            cv2.polylines(img, [pts], True, COLOURS[c], thick)
            continue
        if fill:
            cv2.fillPoly(over, [pts], COLOURS[c])
        cv2.polylines(img, [pts], True, COLOURS[c], thick)
    return cv2.addWeighted(over, 0.35, img, 0.65, 0)


def visualise(run: Path, test_variant: str, images: list[str], conf: float = 0.25) -> list[Path]:
    from ultralytics import YOLO
    model = YOLO(str(run / "weights" / "best.pt"))
    out_dir = run / "predictions" / test_variant
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for name in images:
        img_path = OUT / f"liaci_{test_variant}" / "images" / "test" / name
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = []
        for line in (OUT / "liaci_original" / "labels" / "test" / (Path(name).stem + ".txt")).read_text().splitlines():
            p = line.split()
            gt.append((int(p[0]), (np.array(p[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)))
        r = model.predict(str(img_path), conf=conf, verbose=False, imgsz=640)[0]
        pred = []
        if r.masks is not None:
            for c, xy in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.xy):
                if len(xy) >= 3:
                    pred.append((c, xy.astype(np.int32)))
        left = _draw(img.copy(), gt)
        right = _draw(img.copy(), pred)
        for t, im in (("expert labels", left), (f"{run.name} on {test_variant}", right)):
            cv2.putText(im, t, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
        legend = np.zeros((44, 2 * w, 3), np.uint8)
        x = 10
        for c in (CLASSES.index(k) for k in CRITERIA):
            cv2.putText(legend, CLASSES[c], (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOURS[c], 2)
            x += 300
        grid = np.vstack([np.hstack([left, right]), legend])
        p = out_dir / f"{Path(name).stem}.jpg"
        cv2.imwrite(str(p), cv2.resize(grid, (1920, round(grid.shape[0] * 1920 / grid.shape[1]))),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(p)
    return saved


def showcase_images(n: int = 8) -> list[str]:
    """Fixed test images that contain the most inspection-criteria instances."""
    scores = []
    for f in sorted((OUT / "liaci_original" / "labels" / "test").glob("*.txt")):
        cls = [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]
        kinds = {CLASSES[c] for c in cls} & set(CRITERIA)
        scores.append((len(kinds), sum(CLASSES[c] in CRITERIA for c in cls), f.stem + ".jpg"))
    return [s[2] for s in sorted(scores, reverse=True)[:n]]
