"""Visual comparison of corrosion models on benchmark images (expert outline vs every model's prediction).

    python scripts/corrosion_bench_visuals.py --split val   -> workspace/benchmarks/corrosion/visuals/*.jpg

Images are picked from the EXPERT labels only (seed 0), never by model results: 4 with extensive corrosion,
4 with only small corrosion, 2 without corrosion. A second sheet per model shows its worst image (most expert
instances missed), labelled as a failure case. Green outline = expert corrosion; red = predicted mask or box.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from corrosion_bench_report import BOX_ONLY, MODELS  # noqa: E402
from uwinspect.benchmark import corrosion as B  # noqa: E402

TILE = (360, 203)


def overlay(img, gt_union, pred, box_only, boxes=None, scores=None):
    out = img.copy()
    if not box_only:
        col = out.copy()
        col[pred > 0] = (40, 40, 235)
        out = cv2.addWeighted(col, 0.45, out, 0.55, 0)
    else:
        for (x1, y1, x2, y2), s in zip(boxes if boxes is not None else [], scores if scores is not None else []):
            if s >= 0.25:
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 235), 3)
    cs, _ = cv2.findContours(gt_union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (60, 230, 60), 3)
    return cv2.resize(out, TILE, interpolation=cv2.INTER_AREA)


def label(tile, text):
    cv2.rectangle(tile, (0, 0), (TILE[0], 22), (20, 20, 20), -1)
    cv2.putText(tile, text[:48], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    out = B.BENCH / "visuals"
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if B.pred_dir(m, a.split, "original").is_dir()]
    imgs = B.images(a.split, "original")
    info = []
    for n, p in imgs:
        h, w = cv2.imread(str(p)).shape[:2]
        g = B.gt(n, (h, w))
        fr = [m.sum() / m.size for m in g["inst"]]
        info.append((n, p, max(fr) if fr else 0.0, len(fr)))
    rnd = random.Random(0)
    ext = [x for x in info if x[2] > B.LARGE_FRAC]
    small = [x for x in info if x[3] and x[2] < B.SMALL_FRAC]
    neg = [x for x in info if not x[3]]
    pick = rnd.sample(ext, min(4, len(ext))) + rnd.sample(small, min(4, len(small))) + rnd.sample(neg, min(2, len(neg)))
    rows = []
    for n, p, _, _ in pick:
        img = cv2.imread(str(p))
        g = B.gt(n, img.shape[:2])
        row = [label(overlay(img, g["union"], np.zeros(img.shape[:2], np.uint8), True), f"{n} expert (green)")]
        for m in models:
            pr = B.load(m, a.split, "original", n)
            row.append(label(overlay(img, g["union"], pr["sem"], m in BOX_ONLY, pr.get("boxes"), pr.get("box_scores")), m))
        rows.append(np.hstack(row))
    cv2.imwrite(str(out / f"comparison_{a.split}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    # failure case per model
    fails = []
    for m in models:
        worst, wn = -1, None
        for n, p, _, k in info:
            if not k:
                continue
            pr = B.load(m, a.split, "original", n)
            img_shape = pr["sem"].shape
            g = B.gt(n, img_shape)
            missed = sum((pr["sem"] > 0)[mm].sum() < 0.5 * mm.sum() for mm in g["inst"])
            if missed > worst:
                worst, wn = missed, (n, p)
        img = cv2.imread(str(wn[1]))
        pr = B.load(m, a.split, "original", wn[0])
        g = B.gt(wn[0], img.shape[:2])
        fails.append(label(overlay(img, g["union"], pr["sem"], m in BOX_ONLY, pr.get("boxes"), pr.get("box_scores")),
                           f"FAILURE {m}: {worst} missed ({wn[0]})"))
    while len(fails) % 3:
        fails.append(np.zeros((TILE[1], TILE[0], 3), np.uint8))
    cv2.imwrite(str(out / f"failures_{a.split}.jpg"), np.vstack([np.hstack(fails[i:i + 3]) for i in range(0, len(fails), 3)]),
                [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("written", out)


if __name__ == "__main__":
    main()
