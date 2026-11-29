"""LIACi (Waszak et al., IEEE JOE 2023) -> YOLO instance-segmentation datasets.

LIACi: 1,893 real underwater ship-inspection images, COCO polygon labels for 10
classes (4 inspection criteria + 6 ship parts). Licence CC BY-NC-SA 4.0.

Splits:
  test  = the authors' official 191 test images (train_test_split.csv)
  train = the authors' 1,370 train images minus a seeded 10 % validation subset
  the authors' 332 'not_used' images (near-duplicates, cosine similarity > 0.9)
  stay unused, exactly as in the paper.

Variants (same labels, same split, only the pixels differ):
  original      decoded JPEGs (hard links, no copy)
  <branch>      every image enhanced by a Stage C branch (e.g. 'conservative'),
                saved as JPEG quality 95 (the originals are JPEGs too)
"""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

import cv2

from ..paths import DATA, WORKSPACE

LIACI = DATA / "liaci" / "data" / "LIACi_dataset_pretty"
OUT = WORKSPACE / "detection" / "datasets"
CLASSES = ["sea_chest_grating", "paint_peel", "over_board_valve", "defect", "corrosion",
           "propeller", "anode", "bilge_keel", "marine_growth", "ship_hull"]  # COCO ids 1..10
CRITERIA = ["paint_peel", "defect", "corrosion", "marine_growth"]          # inspection findings


def splits(val_fraction: float = 0.1, seed: int = 0) -> dict[str, list[str]]:
    rows = list(csv.DictReader(open(LIACI / "train_test_split.csv", encoding="utf-8")))
    train = sorted(r["file_name"] for r in rows if r["split"] == "train")
    test = sorted(r["file_name"] for r in rows if r["split"] == "test")
    rnd = random.Random(seed)
    val = sorted(rnd.sample(train, round(len(train) * val_fraction)))
    return {"train": sorted(set(train) - set(val)), "val": val, "test": test}


def yolo_labels() -> dict[str, list[str]]:
    """COCO polygons -> YOLO-seg lines 'cls x1 y1 x2 y2 ...' (normalised).
    An instance made of several polygons becomes several lines of the same class."""
    coco = json.load(open(LIACI / "coco-labels.json", encoding="utf-8"))
    imgs = {im["id"]: im for im in coco["images"]}
    labels: dict[str, list[str]] = {im["file_name"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        im = imgs[a["image_id"]]
        w, h = im["width"], im["height"]
        segs = a["segmentation"]
        segs = json.loads(segs) if isinstance(segs, str) else segs
        for poly in segs:
            if len(poly) < 6:
                continue
            xy = [f"{min(max(v / (w if k % 2 == 0 else h), 0), 1):.6f}" for k, v in enumerate(poly)]
            labels[im["file_name"]].append(f"{a['category_id'] - 1} " + " ".join(xy))
    return labels


def build(variant: str = "original", cfg=None, val_fraction: float = 0.1, seed: int = 0,
          progress=print) -> Path:
    root = OUT / f"liaci_{variant}"
    sp = splits(val_fraction, seed)
    labels = yolo_labels()
    branch = None
    decisions = []
    if variant != "original":
        from ..config import PipelineConfig
        from ..enhance.branches import all_branches
        from ..enhance.selector import SelectiveBranch
        cfg = cfg or PipelineConfig()
        pool = all_branches(cfg.enhance)
        pool.append(SelectiveBranch(cfg.enhance, cfg, pool))
        branch = next(b for b in pool if b.name == variant)
        ok, why = branch.available()
        if not ok:
            raise RuntimeError(f"{variant}: {why}")
    n_done = 0
    for split, names in sp.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for name in names:
            src = LIACI / "images" / name
            dst = root / "images" / split / name
            if not dst.exists():
                if branch is None:
                    os.link(src, dst)  # hard link: no extra disk space
                else:
                    out = branch.enhance_image(cv2.imread(str(src)))
                    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if variant == "selective":
                        d = branch.last_decision
                        decisions.append({"split": split, "image": name, "condition": d["condition"],
                                          "selected": d["selected"], "trace": " | ".join(d["trace"])})
            (root / "labels" / split / (Path(name).stem + ".txt")).write_text(
                "\n".join(labels[name]) + ("\n" if labels[name] else ""), encoding="utf-8")
            n_done += 1
            if n_done % 200 == 0:
                progress(f"  {variant}: {n_done} images")
    write_yaml(root / "data.yaml", {"train": [str(root / "images/train")],
                                    "val": str(root / "images/val"), "test": str(root / "images/test")})
    (root / "split.json").write_text(json.dumps({k: v for k, v in sp.items()}, indent=1), encoding="utf-8")
    if decisions:
        with open(root / "selective_decisions.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(decisions[0].keys()))
            w.writeheader()
            w.writerows(decisions)
    return root


def write_yaml(path: Path, paths: dict) -> None:
    """Minimal YAML writer (Ultralytics data file). 'train' may list several folders or be a .txt list."""
    lines = ["# generated by uwinspect.detection.liaci", f"path: {path.parent.as_posix()}"]
    for key in ("train", "val", "test"):
        v = paths[key]
        if isinstance(v, list):
            lines.append(f"{key}:")
            lines += [f"  - {Path(p).as_posix()}" for p in v]
        else:
            lines.append(f"{key}: {Path(v).as_posix()}")
    lines.append(f"nc: {len(CLASSES)}")
    lines.append("names: [" + ", ".join(CLASSES) + "]")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def regime_yaml(name: str, train_variants: list[str], val_variant: str, test_variant: str) -> Path:
    """data.yaml for a training regime, e.g. mixed = train on original AND enhanced."""
    paths = {"train": [str(OUT / f"liaci_{v}" / "images/train") for v in train_variants],
             "val": str(OUT / f"liaci_{val_variant}" / "images/val"),
             "test": str(OUT / f"liaci_{test_variant}" / "images/test")}
    p = OUT / f"regime_{name}.yaml"
    write_yaml(p, paths)
    return p
