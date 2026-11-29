"""Inspect downloaded external datasets: images, corruption, duplicates, annotations, samples.

    python scripts/inspect_external.py [dataset_id ...]

For each DATA_ROOT/data/external/<id>/raw it writes <id>/inspection.json and <id>/contact_sheet.jpg:
  * image count, size distribution, unreadable files
  * exact duplicates (MD5) and near-duplicates (64-bit difference hash, Hamming distance <= 4)
  * annotation files found (COCO json, YOLO txt, mask images, VOC xml) and the class names they use
The contact sheet is for a visual check of the environment claim (underwater / tank / in-air).
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA  # noqa: E402

EXT = DATA / "external"
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def dhash(img: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def is_mask(p: Path, img: np.ndarray | None) -> bool:
    """Heuristic: label masks are single-channel-like with very few distinct values."""
    if img is None:
        return False
    small = img[::8, ::8].reshape(-1, img.shape[2] if img.ndim == 3 else 1)
    return len(np.unique(small, axis=0)) <= 12 or any(k in p.as_posix().lower() for k in ("mask", "label", "_lab", "gt"))


def inspect(dsid: str) -> dict:
    raw = EXT / dsid / "raw"
    files = [p for p in raw.rglob("*") if p.is_file()]
    imgs = [p for p in files if p.suffix.lower() in IMG]
    bad, sizes, md5s, hashes, photos, masks = [], collections.Counter(), collections.defaultdict(list), {}, [], []
    for p in imgs:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            bad.append(str(p.relative_to(raw)))
            continue
        if is_mask(p, im):
            masks.append(p)
            continue
        photos.append(p)
        h, w = im.shape[:2]
        sizes[f"{w}x{h}"] += 1
        md5s[hashlib.md5(p.read_bytes()).hexdigest()].append(p)
        hashes[p] = dhash(im)
    exact = [v for v in md5s.values() if len(v) > 1]
    # near duplicates: bucket by the top 16 bits to keep it fast, then compare Hamming distance
    near = 0
    buckets = collections.defaultdict(list)
    for p, h in hashes.items():
        buckets[h >> 48].append((p, h))
    for b in buckets.values():
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                if bin(b[i][1] ^ b[j][1]).count("1") <= 4:
                    near += 1
    ann = {"coco_json": [], "yolo_txt": 0, "voc_xml": 0, "mask_images": len(masks), "classes": collections.Counter()}
    for p in files:
        s = p.suffix.lower()
        if s == ".json":
            try:
                d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(d, dict) and "annotations" in d and "categories" in d:
                    ann["coco_json"].append(str(p.relative_to(raw)))
                    cats = {c["id"]: c["name"] for c in d["categories"]}
                    for a in d["annotations"]:
                        ann["classes"][cats.get(a.get("category_id"), "?")] += 1
            except Exception:
                pass
        elif s == ".txt" and p.stem not in ("classes", "README", "readme"):
            lines = p.read_text(errors="ignore").split("\n")
            if lines and all(len(l.split()) >= 5 and l.split()[0].isdigit() for l in lines if l.strip()):
                ann["yolo_txt"] += 1
                for l in lines:
                    if l.strip():
                        ann["classes"][f"yolo:{l.split()[0]}"] += 1
        elif s == ".xml":
            ann["voc_xml"] += 1
        elif s in (".yaml", ".yml") and "names" in p.read_text(errors="ignore"):
            ann.setdefault("yaml", []).append(str(p.relative_to(raw)))
    res = {"id": dsid, "files": len(files), "photos": len(photos), "mask_images": len(masks), "unreadable": bad[:20],
           "n_unreadable": len(bad), "exact_duplicate_groups": len(exact), "exact_duplicate_files": sum(len(v) - 1 for v in exact),
           "near_duplicate_pairs": near, "sizes_top": sizes.most_common(6),
           "annotations": {**ann, "classes": dict(ann["classes"].most_common(30))}}
    rnd = random.Random(0)
    pick = rnd.sample(photos, min(24, len(photos)))
    tiles = [cv2.resize(cv2.imread(str(p)), (240, 160), interpolation=cv2.INTER_AREA) for p in pick]
    while len(tiles) % 6:
        tiles.append(np.zeros((160, 240, 3), np.uint8))
    if tiles:
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(EXT / dsid / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (EXT / dsid / "inspection.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ids = sys.argv[1:] or sorted(p.name for p in EXT.iterdir() if (p / "raw").is_dir())
    for d in ids:
        r = inspect(d)
        print(json.dumps({k: r[k] for k in ("id", "photos", "mask_images", "n_unreadable", "exact_duplicate_files",
                                            "near_duplicate_pairs", "sizes_top")}),
              "\n   annotations:", {k: v for k, v in r["annotations"].items() if v})
