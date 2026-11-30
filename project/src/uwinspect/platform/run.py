"""Run an inspection: images -> instance masks -> component-aware assessment -> database -> evidence images.

    uwinspect inspect --images <folder or list.txt> --asset "LIACi hull (demo)" --date 2026-11-30 \
                      --model D:/FYP/runs/phase0/G1_baseline/weights/best.pt
    --model expert   uses the expert annotations instead of a model (ground-truth reference inspection)

Runs on the CPU (safe while the GPU trains). Evidence images with the masks and finding numbers drawn on
them go to WORKSPACE/inspections/<inspection id>/evidence/.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from ..paths import CACHE
from . import db as DB
from .assessment import COMPONENTS, DEFECTS, assess_image

COLORS = {"corrosion": (40, 110, 230), "paint_peel": (60, 200, 240), "marine_growth": (80, 200, 80),
          "defect": (60, 60, 235), "crack": (230, 60, 200)}           # BGR
PRIO_COLOR = {"P1": (50, 50, 230), "P2": (40, 160, 245), "P3": (170, 170, 170)}


def expert_masks(label: Path, shape) -> list[tuple[str, np.ndarray, float]]:
    from ..detection.liaci import CLASSES
    h, w = shape
    out = []
    for line in label.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        m = np.zeros((h, w), np.uint8)
        pts = (np.array(p[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
        out.append((CLASSES[int(p[0])], m.astype(bool), 1.0))
    return out


class ModelMasks:
    def __init__(self, weights: Path, conf: float = 0.25, threads: int = 4):
        import torch
        torch.set_num_threads(threads)
        from ultralytics import YOLO
        tmp = CACHE / "inspect" / f"{Path(weights).parent.parent.name}_{Path(weights).name}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, tmp)            # never read a file a running trainer may rewrite
        self.model, self.conf = YOLO(str(tmp)), conf

    def __call__(self, img: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """Instance masks as (class name, HxW bool mask, confidence). Class names come from the model itself;
        a box-only detector gives its boxes as rectangular masks."""
        r = self.model.predict(img, conf=self.conf, device="cpu", imgsz=640, retina_masks=True, verbose=False)[0]
        out = []
        h, w = img.shape[:2]
        names = r.names
        if r.masks is not None:
            for m, c, s in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy()):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                out.append((names[int(c)], m, float(s)))
        elif r.boxes is not None and len(r.boxes):
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int),
                                              r.boxes.conf.cpu().numpy()):
                m = np.zeros((h, w), bool)
                m[max(0, y1):y2, max(0, x1):x2] = True
                out.append((names[int(c)], m, float(s)))
        return out


class ModelLabel:
    """Image classifier -> (top-1 label, probability)."""

    def __init__(self, weights: Path, threads: int = 4):
        import torch
        torch.set_num_threads(threads)
        from ultralytics import YOLO
        tmp = CACHE / "inspect" / f"{Path(weights).parent.parent.name}_{Path(weights).name}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, tmp)
        self.model = YOLO(str(tmp))

    def __call__(self, img: np.ndarray) -> tuple[str, float]:
        r = self.model.predict(img, device="cpu", imgsz=224, verbose=False)[0]
        return r.names[int(r.probs.top1)], float(r.probs.top1conf)


def draw(img: np.ndarray, masks, result, finding_ids: list[int]) -> np.ndarray:
    out = img.copy()
    for cls, m, _ in masks:
        if cls in COMPONENTS and cls != "ship_hull":
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, (230, 230, 230), 1, cv2.LINE_AA)
    overlay = out.copy()
    for f in result["findings"]:
        overlay[masks[f.index][1]] = COLORS[f.defect]
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for f, fid in zip(result["findings"], finding_ids):
        x1, y1, x2, y2 = f.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), PRIO_COLOR[f.priority], 2)
        label = f"F{fid} {f.priority}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = y1 - th - 6 if y1 >= th + 6 else y1          # no room above the box: put the tag inside it
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + 6), PRIO_COLOR[f.priority], -1)
        cv2.putText(out, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run_inspection(images: list[Path], asset_name: str, date: str, model: str, split_scheme: str,
                   source: str, db_path: Path = DB.DEFAULT_DB, labels_for=None, notes: str | None = None,
                   progress=print) -> int:
    """labels_for(image path) -> expert label path, required when model == 'expert'."""
    con = DB.connect(db_path)
    aid = DB.asset(con, asset_name)
    iid = DB.inspection(con, aid, date, source, model, split_scheme, notes=notes)
    base = Path(db_path).parent / "inspections" / str(iid)     # next to the database it belongs to
    out = base / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    get = None if model == "expert" else ModelMasks(Path(model))
    t0 = time.time()
    for k, p in enumerate(images):
        img = cv2.imread(str(p))
        masks = expert_masks(labels_for(p), img.shape[:2]) if get is None else get(img)
        res = assess_image(p.name, masks)
        mid = DB.media(con, iid, p, "image", img.shape[1], img.shape[0])
        fids = DB.add_assessment(con, iid, mid, res)
        if res["findings"]:
            cv2.imwrite(str(out / p.name), draw(img, masks, res, fids), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if (k + 1) % 25 == 0:
            con.commit()
            progress(f"  {k + 1}/{len(images)} images, {(time.time() - t0) / (k + 1):.2f} s/image")
    con.commit()
    (base / "inspection.json").write_text(DB.export_json(con, iid), encoding="utf-8")
    progress(f"inspection {iid}: {len(images)} images, {time.time() - t0:.0f} s -> {base}")
    return iid


def liaci_images(split: str = "val", scheme: str = "grouped") -> tuple[list[Path], callable]:
    """Images of a LIACi split and the function giving each one's expert label file."""
    from ..detection.liaci import OUT
    root = OUT / "liaci_original"
    where = {q.name: q for q in (root / "images").rglob("*.jpg")}
    if scheme == "grouped":
        from ..detection.liaci_groups import CHOSEN_SEED, grouped_split
        names = grouped_split(CHOSEN_SEED)[split]
    else:
        names = sorted(q.name for q in (root / "images" / split).glob("*.jpg"))
    return [where[n] for n in names], lambda p: Path(str(p).replace("\\images\\", "\\labels\\").replace(
        "/images/", "/labels/")).with_suffix(".txt")
