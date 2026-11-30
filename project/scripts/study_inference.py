"""Where G1 is weak: (A) alternative INFERENCE strategies, (B) GENERALISATION to independent hull footage. CPU only.

    python scripts/study_inference.py     -> D:/FYP/workspace/studies/inference.json, generalisation.json

A. Same model (G1), same grouped VALIDATION images, different ways of running it:
   base640  the training resolution                tta     Ultralytics test-time augmentation (flips, scales)
   full960  whole image at 960 px                 tiled   whole image + 2x2 overlapping 640-px tiles, masks merged
   Measured per inspection class: expert findings matched one-to-one at mask IoU >= 0.5 -> recall, precision,
   paired bootstrap 95 % CI of the difference to base640 over images. Choice rule (fixed now): a strategy is
   adopted only if corrosion recall rises with a CI above 0 AND corrosion precision does not fall with a CI
   below 0.
B. Generalisation: G1 on the biofouling hull-survey VALIDATION split (Mannix / Bloomfield et al.; other vessels,
   cameras, regions; never seen in training). Per image: share of the image covered by predicted marine growth
   and by predicted paint peel. Compared with the experts' image-level grades: fouling SLoF 0/1/2 and paint
   quality 1/2/3 (Spearman rho; AUROC for "any fouling", SLoF >= 1). This tests transfer without pixel labels.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from study_enhance_detect import DEFECTS, boot_diff, iou  # noqa: E402
from uwinspect.detection.liaci import OUT  # noqa: E402
from uwinspect.detection.liaci_groups import CHOSEN_SEED, grouped_split  # noqa: E402
from uwinspect.paths import CACHE, DATA, RUNS, WORKSPACE  # noqa: E402
from uwinspect.platform.run import expert_masks  # noqa: E402

G1 = RUNS / "phase0" / "G1_baseline" / "weights" / "best.pt"
STUDY = WORKSPACE / "studies"


class Predictor:
    def __init__(self, weights, threads=6):
        import shutil
        import torch
        torch.set_num_threads(threads)
        from ultralytics import YOLO
        tmp = CACHE / "inspect" / "G1_inference_study.pt"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, tmp)
        self.m = YOLO(str(tmp))

    def _run(self, img, imgsz=640, augment=False):
        r = self.m.predict(img, conf=0.25, device="cpu", imgsz=imgsz, augment=augment, retina_masks=True, verbose=False)[0]
        out = []
        if r.masks is not None:
            h, w = img.shape[:2]
            for m, c, s in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                out.append((r.names[int(c)], m, float(s)))
        return out

    def __call__(self, img, mode):
        if mode == "base640":
            return self._run(img)
        if mode == "tta":
            return self._run(img, augment=True)
        if mode == "full960":
            return self._run(img, imgsz=960)
        if mode == "tiled":
            h, w = img.shape[:2]
            out = self._run(img)
            th, tw = int(h * 0.6), int(w * 0.6)              # 2x2 tiles with 20 % overlap
            for y0 in (0, h - th):
                for x0 in (0, w - tw):
                    for c, m, s in self._run(img[y0:y0 + th, x0:x0 + tw]):
                        full = np.zeros((h, w), bool)
                        full[y0:y0 + th, x0:x0 + tw] = m
                        out.append((c, full, s))
            return merge(out)
        raise ValueError(mode)


def merge(masks, thr=0.5):
    """Mask NMS per class: keep the higher-confidence mask when two overlap with IoU >= thr."""
    keep = []
    for c, m, s in sorted(masks, key=lambda t: -t[2]):
        if all(not (k[0] == c and iou(k[1], m) >= thr) for k in keep):
            keep.append((c, m, s))
    return keep


def counts(pm, gm):
    r = {}
    for c in DEFECTS:
        P = [m for k, m, _ in pm if k == c]
        G = [m for k, m, _ in gm if k == c]
        used, match = set(), 0
        for v, i, j in sorted(((iou(p, g), i, j) for i, p in enumerate(P) for j, g in enumerate(G)), reverse=True):
            if v < 0.5:
                break
            if i in used or ("g", j) in used:
                continue
            used |= {i, ("g", j)}
            match += 1
        r[c] = (len(G), len(P), match)
    return r


def part_a(pred, res, out):
    root = OUT / "liaci_original"
    where = {p.name: p for p in (root / "images").rglob("*.jpg")}
    lab = {p.stem: p for p in (root / "labels").rglob("*.txt")}
    names = grouped_split(CHOSEN_SEED)["val"]
    res.setdefault("counts", {})
    for mode in ("base640", "tta", "full960", "tiled"):
        if mode in res["counts"]:
            continue
        rows = {}
        for n in names:
            img = cv2.imread(str(where[n]))
            rows[n] = counts(pred(img, mode), expert_masks(lab[Path(n).stem], img.shape[:2]))
        res["counts"][mode] = rows
        out.write_text(json.dumps(res, indent=1))
        print(f"A: {mode} done", flush=True)
    base = res["counts"]["base640"]
    res["summary"] = {}
    for mode, cv in res["counts"].items():
        row = {}
        for c in DEFECTS:
            g, p, m = (sum(cv[n][c][k] for n in cv) for k in range(3))
            row[c] = {"expert": g, "predicted": p, "matched": m, "recall": m / g if g else None, "precision": m / p if p else None}
            if mode != "base640":
                row[c]["recall_diff"] = boot_diff(base, cv, c, "recall")
                row[c]["precision_diff"] = boot_diff(base, cv, c, "precision")
        res["summary"][mode] = row
    adopt = []
    for mode in ("tta", "full960", "tiled"):
        s = res["summary"][mode]["corrosion"]
        if s["recall_diff"]["ci95"] and s["recall_diff"]["ci95"][0] > 0 and not (s["precision_diff"]["ci95"] and s["precision_diff"]["ci95"][1] < 0):
            adopt.append(mode)
    res["adopt"] = adopt
    out.write_text(json.dumps(res, indent=1))


def part_b(pred, out):
    from scipy.stats import spearmanr
    split = json.loads((DATA / "prepared" / "biofouling_mannix" / "split.json").read_text())["val"]
    res = json.loads(out.read_text()) if out.is_file() else {"rows": []}
    done = {r["image"] for r in res["rows"]}
    for k, r in enumerate(split):
        if r["image"] in done:
            continue
        img = cv2.imread(r["image"])
        pm = pred(img, "base640")
        area = img.shape[0] * img.shape[1]
        cov = {c: float(np.any([m for kk, m, _ in pm if kk == c], axis=0).sum() / area) if any(kk == c for kk, _, _ in pm) else 0.0
               for c in ("marine_growth", "paint_peel", "corrosion")}
        res["rows"].append({"image": r["image"], "slof": int(r["slof"][-1]), "paint_quality": r["paint_quality"],
                            "niche": r["niche"], **{f"cov_{c}": v for c, v in cov.items()},
                            "components": sorted({kk for kk, _, _ in pm if kk not in DEFECTS})})
        if k % 100 == 0:
            out.write_text(json.dumps(res))
            print(f"B: {k}/{len(split)}", flush=True)
    rows = res["rows"]
    y = np.array([x["slof"] for x in rows])
    mg = np.array([x["cov_marine_growth"] for x in rows])
    pq = np.array([x["paint_quality"] for x in rows])
    pp = np.array([x["cov_paint_peel"] for x in rows])

    def auroc(score, pos):
        o = np.argsort(score)
        rk = np.empty(len(score))
        rk[o] = np.arange(1, len(score) + 1)
        n1, n0 = pos.sum(), (~pos).sum()
        return float((rk[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
    rho, p = spearmanr(mg, y)
    rho2, p2 = spearmanr(pp, pq)
    res["summary"] = {
        "images": len(rows), "slof_counts": {int(k): int((y == k).sum()) for k in (0, 1, 2)},
        "marine_growth_coverage_vs_slof": {"spearman_rho": float(rho), "p": float(p),
                                           "auroc_any_fouling": auroc(mg, y >= 1), "auroc_heavy": auroc(mg, y == 2),
                                           "mean_coverage_by_slof": {int(k): float(mg[y == k].mean()) for k in (0, 1, 2)},
                                           "share_images_with_any_detection_by_slof": {int(k): float((mg[y == k] > 0).mean()) for k in (0, 1, 2)}},
        "paint_peel_coverage_vs_paint_quality": {"spearman_rho": float(rho2), "p": float(p2),
                                                 "mean_coverage_by_grade": {int(k): float(pp[pq == k].mean()) for k in (1, 2, 3)}}}
    out.write_text(json.dumps(res, indent=1))


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    pred = Predictor(G1)
    oa = STUDY / "inference.json"
    ra = json.loads(oa.read_text()) if oa.is_file() else {"model": str(G1), "split": f"grouped seed {CHOSEN_SEED} / val"}
    part_a(pred, ra, oa)
    print("A summary:", json.dumps({m: {c: (round(v['recall'] or 0, 3), round(v['precision'] or 0, 3)) for c, v in r.items()}
                                    for m, r in ra["summary"].items()}), "adopt:", ra["adopt"], flush=True)
    ob = STUDY / "generalisation.json"
    part_b(pred, ob)
    print("B summary:", json.dumps(json.loads(ob.read_text())["summary"], indent=1), flush=True)
    print("=== inference study done", flush=True)


if __name__ == "__main__":
    main()
