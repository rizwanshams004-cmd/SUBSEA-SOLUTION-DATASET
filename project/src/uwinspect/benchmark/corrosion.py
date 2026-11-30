"""Common underwater corrosion benchmark for models of different architectures (CPU/GPU, any framework).

Data: LIACi scene-GROUPED split (configs/splits/liaci_grouped_seed7.json): 'val' for model selection,
'test' once for the selected models. Image versions: original, conservative, uvenet (precomputed, same names).
Ground truth: LIACi polygons of class 'corrosion' (expert labels).

Prediction format (one .npz per image, written by any predictor, in any environment):
  sem     uint8 HxW at the ORIGINAL image size: 0 = no corrosion, 1..3 = corrosion (1..3 = condition state when
          the model predicts states: 1 fair, 2 poor, 3 severe; otherwise 1)
  inst    optional (N, H, ceil(W/8)) uint8 packbits of N instance masks, with 'scores' (N,)
  boxes   optional (M, 4) xyxy with 'box_scores' (M,)
  ms      inference time in ms for this image
Metrics (task-appropriate, never mixing classification and segmentation numbers):
  pixel     pooled TP/FP/FN over all pixels of the split -> IoU, F1 (Dice), precision, recall; also mean per image
  region    expert corrosion instance FOUND if >= 50 % of its pixels are predicted corrosion; predicted connected
            regions (>= 64 px) touching no expert corrosion = FALSE-POSITIVE regions
  instance  AP50, AP50-95 (COCO-style 101-point, mask IoU), for models that output scored instances
  box       AP50 against expert corrosion boxes, for models that output scored boxes (incl. instance models)
  image     corrosion present (any predicted region) vs expert: precision, recall
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..detection.liaci import CLASSES, OUT
from ..detection.liaci_groups import CHOSEN_SEED, grouped_split
from ..paths import WORKSPACE

BENCH = WORKSPACE / "benchmarks" / "corrosion"
CORR = CLASSES.index("corrosion")
MIN_FP_REGION = 64
SMALL_FRAC = 1024 / (640 * 360)      # < 32 x 32 px at a 640-px-wide 16:9 frame
LARGE_FRAC = 0.05                    # > 5 % of the frame: extensive corrosion


def images(split: str, variant: str = "original") -> list[tuple[str, Path]]:
    names = grouped_split(CHOSEN_SEED)[split]
    where = {p.name: p for p in (OUT / f"liaci_{variant}" / "images").rglob("*.jpg")}
    return [(n, where[n]) for n in names]


def write_manifest(split: str, variant: str) -> Path:
    p = BENCH / "manifests" / f"{split}_{variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([{"name": n, "path": str(q)} for n, q in images(split, variant)], indent=0))
    return p


def gt(name: str, shape) -> dict:
    """Expert masks: corrosion instances, plus presence of other classes (for condition subsets)."""
    h, w = shape
    lab = next((OUT / "liaci_original" / "labels").rglob(Path(name).stem + ".txt"))
    inst, other = [], set()
    for line in lab.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        c = int(p[0])
        if c != CORR:
            other.add(CLASSES[c])
            continue
        m = np.zeros((h, w), np.uint8)
        pts = (np.array(p[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        inst.append(m.astype(bool))
    return {"inst": inst, "union": np.any(inst, axis=0) if inst else np.zeros((h, w), bool), "other": sorted(other)}


def pred_dir(model: str, split: str, variant: str) -> Path:
    return BENCH / "predictions" / model / f"{split}_{variant}"


def save(model: str, split: str, variant: str, name: str, sem: np.ndarray, ms: float, inst=None, scores=None,
         boxes=None, box_scores=None) -> None:
    d = pred_dir(model, split, variant)
    d.mkdir(parents=True, exist_ok=True)
    kw = {"sem": sem.astype(np.uint8), "ms": np.float32(ms)}
    if inst is not None and len(inst):
        kw["inst"] = np.packbits(np.asarray(inst, bool), axis=-1)
        kw["scores"] = np.asarray(scores, np.float32)
        kw["width"] = np.int32(sem.shape[1])
    if boxes is not None and len(boxes):
        kw["boxes"] = np.asarray(boxes, np.float32)
        kw["box_scores"] = np.asarray(box_scores, np.float32)
    np.savez_compressed(d / (Path(name).stem + ".npz"), **kw)


def load(model: str, split: str, variant: str, name: str) -> dict:
    z = np.load(pred_dir(model, split, variant) / (Path(name).stem + ".npz"))
    out = {"sem": z["sem"], "ms": float(z["ms"])}
    if "inst" in z:
        out["inst"] = np.unpackbits(z["inst"], axis=-1, count=int(z["width"])).astype(bool)
        out["scores"] = z["scores"]
    if "boxes" in z:
        out["boxes"], out["box_scores"] = z["boxes"], z["box_scores"]
    return out


# ---- metrics ----------------------------------------------------------------------------------------------
def _iou(a, b):
    i = np.logical_and(a, b).sum()
    u = np.logical_or(a, b).sum()
    return float(i / u) if u else 0.0


def _box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def ap_from(matches_by_thr: dict[float, list[tuple[float, bool]]], n_gt: int) -> dict:
    """COCO-style 101-point AP from (score, is_true_positive) lists per IoU threshold."""
    res = {}
    for t, lst in matches_by_thr.items():
        if n_gt == 0:
            res[t] = None
            continue
        lst = sorted(lst, key=lambda x: -x[0])
        tp = np.cumsum([m for _, m in lst])
        fp = np.cumsum([not m for _, m in lst])
        rec = tp / n_gt if len(lst) else np.array([0.0])
        prec = tp / np.maximum(tp + fp, 1) if len(lst) else np.array([0.0])
        for i in range(len(prec) - 2, -1, -1):
            prec[i] = max(prec[i], prec[i + 1])
        ap = 0.0
        for r in np.linspace(0, 1, 101):
            k = np.searchsorted(rec, r, side="left")
            ap += prec[k] if k < len(prec) else 0.0
        res[t] = ap / 101
    return res


def _bbox(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 0, 0)


def _iou_matrix(pred_masks, gt_masks):
    """Mask IoU of every prediction with every expert instance; computed only inside overlapping boxes."""
    pb = [_bbox(m) for m in pred_masks]
    gb = [_bbox(m) for m in gt_masks]
    M = np.zeros((len(pred_masks), len(gt_masks)))
    for i, (pm, a) in enumerate(zip(pred_masks, pb)):
        for j, (gm, b) in enumerate(zip(gt_masks, gb)):
            x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            if x2 <= x1 or y2 <= y1:
                continue
            ux1, uy1, ux2, uy2 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
            P, G = pm[uy1:uy2, ux1:ux2], gm[uy1:uy2, ux1:ux2]
            inter = np.logical_and(P, G).sum()
            if inter:
                M[i, j] = inter / np.logical_or(P, G).sum()
    return M


def _match_matrix(scores, M, thr):
    """Greedy matching by descending score on a precomputed IoU matrix; returns (score, tp) per prediction."""
    used, out = set(), []
    for k in np.argsort(-np.asarray(scores)):
        row = M[k].copy() if M.size else np.zeros(0)
        for j in used:
            row[j] = 0
        j = int(row.argmax()) if len(row) else -1
        if j >= 0 and row[j] >= thr:
            used.add(j)
            out.append((float(scores[k]), True))
        else:
            out.append((float(scores[k]), False))
    return out


THRS = [round(x, 2) for x in np.arange(0.5, 0.96, 0.05)]


def image_stats(model: str, split: str, variant: str, name: str) -> dict:
    p = load(model, split, variant, name)
    sem = p["sem"] > 0
    g = gt(name, sem.shape)
    u = g["union"]
    a, b, c = int((sem & u).sum()), int((sem & ~u).sum()), int((~sem & u).sum())
    sizes = []
    for m in g["inst"]:
        frac = m.sum() / m.size
        sizes.append(("small" if frac < SMALL_FRAC else ("extensive" if frac > LARGE_FRAC else "medium"),
                      bool((sem & m).sum() >= 0.5 * m.sum())))
    n, cc, st, _ = cv2.connectedComponentsWithStats(sem.astype(np.uint8))
    fpr = sum(1 for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_FP_REGION and not (u & (cc == i)).any())
    pred_pos = any(st[i, cv2.CC_STAT_AREA] >= MIN_FP_REGION for i in range(1, n))
    r = {"tp": a, "fp": b, "fn": c, "sizes": sizes, "fp_regions": fpr, "pred_pos": pred_pos, "gt_pos": bool(g["inst"]),
         "n_inst": len(g["inst"]), "ms": p["ms"]}
    if "inst" in p:
        M = _iou_matrix(list(p["inst"]), g["inst"])
        r["inst"] = {t: _match_matrix(p["scores"], M, t) for t in THRS}
    boxes, bsc = p.get("boxes"), p.get("box_scores")
    if boxes is None and "inst" in p:
        boxes = [_bbox(m) for m in p["inst"]]
        bsc = p["scores"]
    if boxes is not None and len(boxes):
        gtb = [_bbox(m) for m in g["inst"]]
        Mb = np.array([[_box_iou(x, y) for y in gtb] for x in boxes]).reshape(len(boxes), len(gtb))
        r["box"] = _match_matrix(bsc, Mb, 0.5)
    elif p.get("boxes") is not None or "boxes" in p:
        r["box"] = []
    return r


def all_stats(model: str, split: str, variant: str) -> dict:
    """Per-image statistics, cached next to the predictions (recomputed if a prediction is newer)."""
    import pickle
    d = pred_dir(model, split, variant)
    cache = d.parent / f"_stats_{split}_{variant}.pkl"
    newest = max(f.stat().st_mtime for f in d.glob("*.npz"))
    if cache.is_file() and cache.stat().st_mtime > newest:
        return pickle.loads(cache.read_bytes())
    st = {n: image_stats(model, split, variant, n) for n, _ in images(split, variant)}
    cache.write_bytes(pickle.dumps(st))
    return st


def evaluate(model: str, split: str, variant: str, subset=None) -> dict:
    """All metrics for one model / split / image version. subset: optional set of image names."""
    st = all_stats(model, split, variant)
    rows = {n: r for n, r in st.items() if subset is None or n in subset}
    tp = sum(r["tp"] for r in rows.values()); fp = sum(r["fp"] for r in rows.values()); fn = sum(r["fn"] for r in rows.values())
    per_img_iou = [r["tp"] / (r["tp"] + r["fp"] + r["fn"]) for r in rows.values() if r["tp"] + r["fp"] + r["fn"]]
    sizes = [x for r in rows.values() for x in r["sizes"]]
    n_inst = len(sizes)
    found = sum(h for _, h in sizes)
    size_n = {k: sum(1 for b_, _ in sizes if b_ == k) for k in ("small", "medium", "extensive")}
    size_found = {k: sum(1 for b_, h in sizes if b_ == k and h) for k in size_n}
    fpr = sum(r["fp_regions"] for r in rows.values())
    it = sum(r["pred_pos"] and r["gt_pos"] for r in rows.values()); ifp = sum(r["pred_pos"] and not r["gt_pos"] for r in rows.values())
    ifn = sum((not r["pred_pos"]) and r["gt_pos"] for r in rows.values()); itn = len(rows) - it - ifp - ifn
    res = {"model": model, "split": split, "variant": variant, "images": len(rows),
           "pixel": {"iou": tp / (tp + fp + fn) if tp + fp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                     "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
                     "mean_image_iou": float(np.mean(per_img_iou)) if per_img_iou else None},
           "region": {"expert_instances": n_inst, "found_50pct": found, "recall": found / n_inst if n_inst else None,
                      "false_positive_regions": fpr, "fp_regions_per_image": fpr / max(1, len(rows)),
                      "recall_by_size": {k: {"n": size_n[k], "found": size_found[k],
                                             "recall": size_found[k] / size_n[k] if size_n[k] else None} for k in size_n}},
           "image": {"tp": it, "fp": ifp, "fn": ifn, "tn": itn, "precision": it / (it + ifp) if it + ifp else None,
                     "recall": it / (it + ifn) if it + ifn else None},
           "ms_per_image": float(np.mean([r["ms"] for r in rows.values()])) if rows else None, "per_image": rows}
    if any("inst" in r for r in rows.values()):
        aps = ap_from({t: [x for r in rows.values() for x in r.get("inst", {}).get(t, [])] for t in THRS}, n_inst)
        res["instance"] = {"ap50": aps[0.5], "ap50_95": float(np.mean([v for v in aps.values() if v is not None])) if n_inst else None}
    if any("box" in r for r in rows.values()):
        res["box"] = {"ap50": ap_from({0.5: [x for r in rows.values() for x in r.get("box", [])]}, n_inst)[0.5]}
    return res
