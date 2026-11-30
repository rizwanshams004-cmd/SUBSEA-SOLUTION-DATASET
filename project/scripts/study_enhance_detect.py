"""Enhancement at INFERENCE time: does enhancing the frames help the leakage-safe detector? (CPU only)

    python scripts/study_enhance_detect.py      -> D:/FYP/workspace/studies/enhance_detect.json + docs table

Model: G1 (trained on ORIGINAL images of the grouped LIACi split). Data: the grouped VALIDATION images in the
versions precomputed for the earlier detection study: original, conservative, selective (rule v1), UVE-Net.
Expert labels are identical across versions (pixels change, geometry does not).
Measured:
  1. Ultralytics mask / box mAP per class on each version (aggregate)
  2. per image and inspection class: expert findings, predicted findings, matches at mask IoU >= 0.5
     -> recall and precision per version, and the PAIRED difference to 'original' with a 95 % bootstrap
        confidence interval over images (2 000 resamples, seed 0)
The question (enhancement for a detector trained on raw images) differs from G8 (detector trained on
enhanced images); both are needed for the thesis.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from uwinspect.detection.liaci import CLASSES, OUT  # noqa: E402
from uwinspect.detection.liaci_groups import CHOSEN_SEED, grouped_split, grouped_yaml  # noqa: E402
from uwinspect.paths import CACHE, PROJECT_ROOT, RUNS, WORKSPACE  # noqa: E402
from uwinspect.platform.run import ModelMasks, expert_masks  # noqa: E402

VARIANTS = ["original", "conservative", "selective", "uvenet"]
DEFECTS = ["corrosion", "paint_peel", "marine_growth", "defect"]
G1 = RUNS / "phase0" / "G1_baseline" / "weights" / "best.pt"
STUDY = WORKSPACE / "studies"


def iou(a, b):
    i = int((a & b).sum())
    return i / int((a | b).sum()) if i else 0.0


def per_image_counts(variant: str, get: ModelMasks, names: list[str]) -> dict:
    root = OUT / f"liaci_{variant}" / "images"
    where = {p.name: p for p in root.rglob("*.jpg")}
    lab_root = OUT / "liaci_original"
    lwhere = {p.stem: p for p in (lab_root / "labels").rglob("*.txt")}
    rows = {}
    for n in names:
        img = cv2.imread(str(where[n]))
        pm = get(img)
        gm = expert_masks(lwhere[Path(n).stem], img.shape[:2])
        r = {}
        for c in DEFECTS:
            P = [m for k, m, _ in pm if k == c]
            G = [m for k, m, _ in gm if k == c]
            used, match = set(), 0
            pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(P) for j, g in enumerate(G)), reverse=True)
            for v, i, j in pairs:
                if v < 0.5:
                    break
                if i in used or ("g", j) in used:
                    continue
                used |= {i, ("g", j)}
                match += 1
            r[c] = (len(G), len(P), match)
        rows[n] = r
    return rows


def boot_diff(a: dict, b: dict, c: str, which: str, n_boot: int = 2000) -> dict:
    """Paired bootstrap over images of recall (or precision) difference b - a for class c."""
    names = sorted(a)
    A = np.array([a[n][c] for n in names], float)
    B = np.array([b[n][c] for n in names], float)
    den = 0 if which == "recall" else 1
    rng = np.random.default_rng(0)

    def stat(X):
        return X[:, 2].sum() / X[:, den].sum() if X[:, den].sum() else np.nan
    d0 = stat(B) - stat(A)
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(names), len(names))
        ds.append(stat(B[idx]) - stat(A[idx]))
    ds = np.array(ds)
    ds = ds[~np.isnan(ds)]
    return {"diff": float(d0), "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))] if len(ds) else None}


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    out = STUDY / "enhance_detect.json"
    res = json.loads(out.read_text()) if out.is_file() else {"model": str(G1), "split": f"grouped seed {CHOSEN_SEED} / val",
                                                             "aggregate": {}, "counts": {}}
    from ultralytics import YOLO
    tmp = CACHE / "inspect" / "G1_study.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(G1, tmp)
    names = grouped_split(CHOSEN_SEED)["val"]
    get = ModelMasks(G1, threads=6)
    for v in VARIANTS:
        if v not in res["aggregate"]:
            r = YOLO(str(tmp)).val(data=str(grouped_yaml(v)), split="val", imgsz=640, batch=4, device="cpu",
                                   plots=False, verbose=False, project=str(STUDY / "_val"), name=v, exist_ok=True)
            res["aggregate"][v] = {"mask_map50_95": float(r.seg.map), "box_map50_95": float(r.box.map),
                                   "per_class_mask_ap50_95": {CLASSES[i]: float(r.seg.maps[i]) for i in range(len(CLASSES))}}
            out.write_text(json.dumps(res, indent=1))
        if v not in res["counts"]:
            res["counts"][v] = per_image_counts(v, get, names)
            out.write_text(json.dumps(res, indent=1))
        print(f"done {v}", flush=True)
    base = res["counts"]["original"]
    res["summary"] = {}
    for v in VARIANTS:
        cv = res["counts"][v]
        row = {}
        for c in DEFECTS:
            g, p, m = (sum(cv[n][c][k] for n in cv) for k in range(3))
            row[c] = {"expert": g, "predicted": p, "matched": m, "recall": m / g if g else None,
                      "precision": m / p if p else None}
            if v != "original":
                row[c]["recall_diff_vs_original"] = boot_diff(base, cv, c, "recall")
                row[c]["precision_diff_vs_original"] = boot_diff(base, cv, c, "precision")
        res["summary"][v] = row
    out.write_text(json.dumps(res, indent=1))
    # markdown table
    f = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    lines = ["| version | mask mAP50-95 (all) | " + " | ".join(f"{c} AP / recall@.5 (Δ, 95 % CI)" for c in DEFECTS) + " |",
             "|---|---|" + "---|" * len(DEFECTS)]
    for v in VARIANTS:
        a = res["aggregate"][v]
        cells = []
        for c in DEFECTS:
            s = res["summary"][v][c]
            ap = a["per_class_mask_ap50_95"][c]
            if v == "original":
                cells.append(f"{ap:.3f} / {f(s['recall'])}")
            else:
                d = s["recall_diff_vs_original"]
                ci = d["ci95"]
                cells.append(f"{ap:.3f} / {f(s['recall'])} ({d['diff']:+.2f}, [{ci[0]:+.2f}, {ci[1]:+.2f}])" if ci else f"{ap:.3f}")
        lines.append(f"| {v} | {a['mask_map50_95']:.3f} | " + " | ".join(cells) + " |")
    (STUDY / "enhance_detect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
