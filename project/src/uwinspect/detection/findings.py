"""Inspection findings from a trained detector: per-defect severity and priority, per-image rust grade.

Turns segmentation masks into what an inspection client reads: a ranked list of findings.

Per FINDING (one predicted instance of an inspection class):
  area_pct  = instance area / reference area x 100
              reference area = inspected surface = union of the 'ship_hull' masks AND all other
              masks (a finding can extend past the hull outline), when the hull covers >= 5 % of
              the image; otherwise the whole image. Percentages therefore never exceed 100.
  severity  = Light (< 1 %), Moderate (1-5 %), Heavy (> 5 %)
  priority  = consequence(class) x severity -> P1 (>= 6), P2 (>= 3), P3
              consequence: defect 3, corrosion 3, paint_peel 2, marine_growth 1

Per IMAGE:
  rust_pct  = union of 'corrosion' masks / reference area x 100
  Ri grade  = ISO 4628-3 rusted-area bands: Ri0 0 %, Ri1 <= 0.05 %, Ri2 <= 0.5 %, Ri3 <= 1 %,
              Ri4 <= 8 %, Ri5 > 8 %
  computed twice: from the MODEL's masks and from the EXPERTS' masks, so grading accuracy
  can be measured (exact match and within one grade).

IMPORTANT (state this in the thesis): the thresholds and weights above are an illustrative rule
defined for this project, not a validated standard. The Ri grade is measured on image pixels,
not on calibrated surface area, so it is an approximation of ISO 4628-3, not a certified assessment.

    uwinspect detector findings --run <run folder name> --variant original
Output: RUNS/detector/<run>/findings/<variant>_instances.csv and <variant>_images.csv
Runs on the CPU (safe while the GPU trains).
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from ..paths import CACHE, RUNS
from .liaci import CLASSES, CRITERIA, OUT

CONSEQUENCE = {"defect": 3, "corrosion": 3, "paint_peel": 2, "marine_growth": 1}
SEVERITY_WEIGHT = {"Light": 1, "Moderate": 2, "Heavy": 3}
RI_BANDS = [(0.0, "Ri0"), (0.05, "Ri1"), (0.5, "Ri2"), (1.0, "Ri3"), (8.0, "Ri4")]  # upper bounds; above -> Ri5


def severity(area_pct: float) -> str:
    return "Light" if area_pct < 1 else ("Moderate" if area_pct <= 5 else "Heavy")


def priority(cls: str, sev: str) -> str:
    score = CONSEQUENCE.get(cls, 1) * SEVERITY_WEIGHT[sev]
    return "P1" if score >= 6 else ("P2" if score >= 3 else "P3")


def ri_grade(rust_pct: float) -> str:
    if rust_pct <= 0:
        return "Ri0"
    for upper, grade in RI_BANDS[1:]:
        if rust_pct <= upper:
            return grade
    return "Ri5"


def _reference_area(hull: np.ndarray) -> tuple[float, str]:
    h = float(hull.sum())
    return (h, "hull") if h >= 0.05 * hull.size else (float(hull.size), "image")


def expert_masks(name: str, shape: tuple[int, int]) -> list[tuple[str, np.ndarray]]:
    h, w = shape
    out = []
    lab = OUT / "liaci_original" / "labels" / "test" / (Path(name).stem + ".txt")
    for line in lab.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        m = np.zeros((h, w), np.uint8)
        pts = (np.array(p[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        out.append((CLASSES[int(p[0])], m.astype(bool)))
    return out


def grade_image(masks: list[tuple[str, np.ndarray]], shape) -> dict:
    hull = np.zeros(shape, bool)
    rust = np.zeros(shape, bool)
    surface = np.zeros(shape, bool)        # hull plus everything found on it
    for cls, m in masks:
        surface |= m
        if cls == "ship_hull":
            hull |= m
        elif cls == "corrosion":
            rust |= m
    # A finding can extend past the predicted hull outline, so measure against the hull UNION all
    # findings (never smaller than any single finding -> percentages stay <= 100).
    _, ref_kind = _reference_area(hull)
    ref = float(surface.sum()) if ref_kind == "hull" else float(hull.size)
    pct = 100.0 * float(rust.sum()) / ref
    return {"rust_pct": pct, "ri": ri_grade(pct), "reference": ref_kind, "ref_area": ref}


def compute(run: str, variant: str = "original", conf: float = 0.25, threads: int = 4,
            progress=print) -> Path:
    import torch
    torch.set_num_threads(threads)            # leave CPU cores for the GPU training's data loading
    from ultralytics import YOLO
    run_dir = RUNS / "detector" / run
    best = run_dir / "weights" / "best.pt"
    tmp = CACHE / "findings" / f"{run}.pt"     # copy: never read a file the trainer might rewrite
    tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, tmp)
    model = YOLO(str(tmp))
    test_dir = OUT / f"liaci_{variant}" / "images" / "test"
    names = sorted(p.name for p in test_dir.glob("*.jpg"))
    out_dir = run_dir / "findings"
    out_dir.mkdir(exist_ok=True)
    inst_rows, img_rows = [], []
    t0 = time.time()
    for k, name in enumerate(names):
        img = cv2.imread(str(test_dir / name))
        shape = img.shape[:2]
        r = model.predict(img, conf=conf, device="cpu", imgsz=640, retina_masks=True, verbose=False)[0]
        pred = []
        if r.masks is not None:
            data = r.masks.data.cpu().numpy() > 0.5
            for m, c, s, box in zip(data, r.boxes.cls.cpu().numpy().astype(int),
                                    r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                if m.shape != shape:
                    m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                pred.append((CLASSES[c], m, float(s), box))
        g_pred = grade_image([(c, m) for c, m, _, _ in pred], shape)
        g_gt = grade_image(expert_masks(name, shape), shape)
        counts = {c: 0 for c in CRITERIA}
        worst = "P3"
        n = 0
        for i, (cls, m, score, box) in enumerate(pred):
            if cls not in CRITERIA:
                continue
            pct = 100.0 * float(m.sum()) / g_pred["ref_area"]
            sev = severity(pct)
            pr = priority(cls, sev)
            worst = min(worst, pr)
            counts[cls] += 1
            n += 1
            inst_rows.append({"image": name, "finding": f"{Path(name).stem}-{i:02d}", "class": cls,
                              "confidence": round(score, 3), "area_px": int(m.sum()), "area_pct": round(pct, 3),
                              "severity": sev, "priority": pr,
                              "x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3])})
        img_rows.append({"image": name, "findings": n, **{f"n_{c}": counts[c] for c in CRITERIA},
                         "worst_priority": worst if n else "",
                         "rust_pct_model": round(g_pred["rust_pct"], 3), "ri_model": g_pred["ri"],
                         "rust_pct_expert": round(g_gt["rust_pct"], 3), "ri_expert": g_gt["ri"],
                         "reference": g_pred["reference"]})
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            progress(f"  {k + 1}/{len(names)} images, {el / (k + 1):.1f} s/image")
    for fname, rows in ((f"{variant}_instances.csv", inst_rows), (f"{variant}_images.csv", img_rows)):
        with open(out_dir / fname, "w", newline="", encoding="utf-8") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    ri = [int(r["ri_model"][2]) for r in img_rows]
    ri_gt = [int(r["ri_expert"][2]) for r in img_rows]
    summary = {"run": run, "variant": variant, "conf": conf, "images": len(img_rows), "findings": len(inst_rows),
               "ri_exact": float(np.mean(np.array(ri) == np.array(ri_gt))),
               "ri_within_1": float(np.mean(np.abs(np.array(ri) - np.array(ri_gt)) <= 1)),
               "rule": {"severity_pct": [1, 5], "consequence": CONSEQUENCE, "priority_score": [6, 3],
                        "ri_upper_bounds_pct": [b for b, _ in RI_BANDS[1:]]}}
    (out_dir / f"{variant}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    progress(f"done: {len(inst_rows)} findings on {len(img_rows)} images; Ri exact {summary['ri_exact']:.0%}, "
             f"within one grade {summary['ri_within_1']:.0%} -> {out_dir}")
    return out_dir
