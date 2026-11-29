"""Build the project homepage's images and numbers from REAL results (CPU only).

    python website/build.py        ->  website/assets/*.jpg  +  website/data.js
    python -m http.server 8600 --directory website   ->  http://localhost:8600

Images:
  compare_<id>_{input,uvenet}.jpg   LSUI test inputs and the official UVE-Net output (run here on the CPU)
  findings.jpg                       a LIACi test image with the baseline detector's predicted masks
Numbers (data.js): LSUI Stage E means, detector test scores, findings counts. Nothing is typed in by hand.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # never use the GPU (training may be running)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from uwinspect.paths import REPO_DATASETS, RUNS, WORKSPACE, use_data_drive_for_caches  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
LSUI = REPO_DATASETS / "underwater_enhancement" / "lsui_dataset" / "LSUI"
FIND_RUN = "R1_original_conservative_yolo11s-seg_s0"
COLOURS = {"corrosion": (239, 83, 80), "defect": (243, 146, 55), "paint_peel": (245, 184, 65),
           "marine_growth": (79, 209, 165)}


def save(img_bgr, path: Path, width: int, q: int = 84) -> None:
    h, w = img_bgr.shape[:2]
    if w > width:
        img_bgr = cv2.resize(img_bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])


# Hand-picked LSUI TEST images (all in configs/splits/lsui_test_400_seed0.txt). Many LSUI images are
# stock footage carrying a "NATURE FOOTAGE" watermark; these three were checked (contrast-boosted) to
# carry none, so they can be shown publicly. 1014 shows an underwater vehicle.
PICKS = ["1014.jpg", "1062.jpg", "111.jpg"]


def comparisons() -> list[dict]:
    """Enhance the picked LSUI test images with the official UVE-Net on the CPU."""
    from uwinspect.config import PipelineConfig
    from uwinspect.enhance.deep import UVENetBranch
    per = pd.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "per_image.csv")
    piv = per.pivot(index="image", columns="branch", values="psnr")
    picks = [p for p in PICKS if p in piv.index]
    br = UVENetBranch(PipelineConfig().enhance)
    out = []
    for name in picks:
        img = cv2.imread(str(LSUI / "input" / name))
        h, w = img.shape[:2]
        if w > 960:   # keep CPU time and page weight small
            img = cv2.resize(img, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        enh = br.enhance_image(img)
        stem = Path(name).stem
        save(img, ASSETS / f"compare_{stem}_input.jpg", 1400)
        save(enh, ASSETS / f"compare_{stem}_uvenet.jpg", 1400)
        out.append({"id": stem, "psnr_in": round(float(piv.loc[name, "original"]), 2),
                    "psnr_out": round(float(piv.loc[name, "uvenet"]), 2)})
        print(f"compare {name}: PSNR {out[-1]['psnr_in']} -> {out[-1]['psnr_out']}")
    return out


def findings_image() -> dict:
    """Draw the baseline model's own predicted masks on a LIACi test image with many findings."""
    from ultralytics import YOLO
    from uwinspect.detection.liaci import CLASSES, OUT
    inst = pd.read_csv(RUNS / "detector" / FIND_RUN / "findings" / "original_instances.csv")
    counts = inst[inst["class"].isin(["corrosion", "paint_peel", "defect"])].groupby("image").size()
    name = "image_0456.jpg" if "image_0456.jpg" in counts.index else counts.idxmax()
    img = cv2.imread(str(OUT / "liaci_original" / "images" / "test" / name))
    model = YOLO(str(RUNS / "detector" / FIND_RUN / "weights" / "best.pt"))
    r = model.predict(img, conf=0.25, device="cpu", imgsz=640, verbose=False)[0]
    over, out = img.copy(), img.copy()
    for c, xy in zip(r.boxes.cls.numpy().astype(int), r.masks.xy if r.masks is not None else []):
        cls = CLASSES[c]
        if cls not in COLOURS or len(xy) < 3:
            continue
        col = COLOURS[cls][::-1]
        pts = xy.astype(np.int32)
        cv2.fillPoly(over, [pts], col)
        cv2.polylines(out, [pts], True, col, 2, cv2.LINE_AA)
    blend = cv2.addWeighted(over, 0.42, out, 0.58, 0)
    save(blend, ASSETS / "findings.jpg", 1600)
    save(img, ASSETS / "findings_raw.jpg", 1600)
    rows = inst[inst.image == name].copy()
    rows["rank"] = rows.priority.map({"P1": 1, "P2": 2, "P3": 3})
    top = rows.sort_values(["rank", "area_pct"], ascending=[True, False]).head(5)
    print(f"findings image {name}: {len(rows)} findings")
    return {"image": name, "n": int(len(rows)),
            "top": top[["finding", "class", "severity", "priority", "area_pct"]].round(2).to_dict("records")}


def numbers() -> dict:
    s = pd.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "summary.csv")
    piv = s.pivot(index="branch", columns="metric", values="mean")
    lsui = {b: {"psnr": round(float(piv.loc[b, "psnr"]), 2), "ciede": round(float(piv.loc[b, "ciede2000"]), 2),
                "ms": round(float(piv.loc[b, "ms"]))} for b in piv.index}
    models = {}
    for p in sorted((RUNS / "detector").glob("R*/eval.json")):
        e = json.loads(p.read_text())
        if e["regime"] == "R1_original":
            models["original"] = e["test"]["original"]["mask_map50_95"]
        elif e["regime"] == "R2_enhanced":
            models[e["enhancement"]] = e["test"][e["enhancement"]]["mask_map50_95"]
    inst = pd.read_csv(RUNS / "detector" / FIND_RUN / "findings" / "original_instances.csv")
    imgs = pd.read_csv(RUNS / "detector" / FIND_RUN / "findings" / "original_images.csv")
    n_models = sum(1 for _ in (RUNS / "detector").glob("R*/eval.json"))
    return {"lsui": lsui, "lsui_pairs": 400, "models": {k: round(v, 3) for k, v in models.items()},
            "n_models": n_models, "findings": int(len(inst)), "p1": int((inst.priority == "P1").sum()),
            "test_images": int(len(imgs))}


if __name__ == "__main__":
    use_data_drive_for_caches()
    ASSETS.mkdir(exist_ok=True)
    data = {"numbers": numbers(), "findings": findings_image(), "compare": comparisons()}
    (HERE / "data.js").write_text("window.SUBSEA = " + json.dumps(data, indent=1) + ";\n", encoding="utf-8")
    print(f"wrote {HERE / 'data.js'} and {len(list(ASSETS.glob('*.jpg')))} images")
