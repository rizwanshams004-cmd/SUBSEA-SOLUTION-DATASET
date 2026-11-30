"""Prepare the downloaded external datasets: de-duplicate, group, split without leakage, document.

    python scripts/prepare_external.py            # all prepared datasets
    python scripts/prepare_external.py uwcrack_zenodo

Input  DATA_ROOT/data/external/<id>/raw/   (from download_external.py)
Output DATA_ROOT/data/prepared/<id>/split.json   {"train"|"val"|"test": [{"image", "mask"|"label", "group"}]}
       DATA_ROOT/data/prepared/<id>/stats.json   counts, removed duplicates, groups, leakage check
Nothing is copied: the split lists point at the raw files, so the raw data stays the single source.

Rules (the same for every dataset, fixed before any model is trained):
  1. exact duplicates (same MD5) are removed, keeping the first file in sorted order;
  2. near-duplicates (64-bit difference hash, Hamming distance <= NEAR) are put in one GROUP, together with
     any dataset-specific grouping key (same source video, same source photo before re-tinting, ...);
  3. whole groups go to train / val / test (70/15/15 of images, seeded), never split across them;
  4. the result is checked: near-duplicate pairs across splits must be 0;
  5. for the crack sets, train images that near-duplicate a val/test image of ANOTHER crack set are dropped,
     so the sets can be combined without one set's test images leaking into another's training data.
The datasets' own official splits are NOT used where they leak (documented in docs/DATASET_SURVEY.md).
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA  # noqa: E402

EXT = DATA / "external"
PREP = DATA / "prepared"
NEAR = 6
FRAC = (0.70, 0.15, 0.15)
SEED = 0


def _imgs(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))


def _pair(img_dir: Path, ann_dir: Path, ann_ext: str) -> list[tuple[Path, Path]]:
    ann = {p.stem: p for p in ann_dir.iterdir() if p.suffix.lower() == ann_ext}
    return [(p, ann[p.stem]) for p in _imgs(img_dir) if p.stem in ann]


# --- per-dataset readers: list of (image, annotation-or-None, kind, extra grouping key, image-level label)
def r_uwcrack_zenodo():
    root = EXT / "uwcrack_zenodo/raw/wenxide_underwater crack dataset/wenxide_underwater crack dataset"
    return [(i, m, "mask", None, None) for s in ("train", "val", "test")
            for i, m in _pair(root / s / "images", root / s / "masks", ".png")]


def r_uwcrack_teng():
    root = EXT / "uwcrack_kaggle_ren/raw/Underwater_crack/under-crack-images"
    return [(i, m, "mask", None, None) for i, m in _pair(root / "images", root / "labels", ".png")]


def r_uwcrack_roboflow_tinted():
    root = EXT / "uwobjcrack_kaggle_sam/raw/datasets/raw/roboflow/Underwater Crack Detection.v11i.yolov8"
    out = []
    for s in ("train", "valid", "test"):
        for i, l in _pair(root / s / "images", root / s / "labels", ".txt"):
            src = re.match(r"(\d+)_", i.name)          # 001_agua_clara / 001_agua_turbia_gris: one source photo
            out.append((i, l, "yolo_box", f"src{src.group(1)}" if src else None, None))
    return out


def r_uwleak_zenodo():
    root = EXT / "uwleak_zenodo/raw"
    out = []
    for lab in ("leak", "noleak"):
        for i in _imgs(root / lab / lab):
            video = re.sub(r" \d+$", "", i.stem)        # "1_20180102_182103A 032" -> one tank video
            out.append((i, None, "image_label", f"video:{video}", lab))
    return out


def r_corrosion_vt_cs():
    root = EXT / ("corrosion_vt_cs/raw/Corrosion Condition State Classification/"
                  "Corrosion Condition State Classification/512x512")
    return [(i, m, "mask_cs", None, None) for s in ("Train", "Test")
            for i, m in _pair(root / s / "images_512", next((root / s).glob("mask*_512")), ".png")]


def r_corrosion_ostrava():
    root = EXT / "corrosion_ostrava/raw/corrosion-in-industrial-complexes-in-ostrava/corrosion-in-industrial-complexes-in-ostrava"
    return [(i, m, "mask", None, None) for s in ("train", "validation", "test") for i, m in _pair(root / s / "images", root / s / "masks", ".png")]


def r_hull_corrosion_mavecodd():
    root = EXT / "hull_corrosion_mavecodd/raw"
    lab = {p.name.replace("_label", ""): p for p in root.glob("*_label.jpg")}
    return [(i, lab[i.name], "mask_jpeg", None, None) for i in _imgs(root) if "_label" not in i.name and i.name in lab]


# per-dataset near-duplicate threshold (Hamming bits); None = group by the dataset key only. The leak frames are
# dark tank frames whose 64-bit hashes are almost all alike, so hashing would merge every video into one group;
# the tinted crack set re-uses each source photo several times (grouped by its number), and a loose threshold
# chains unrelated plain-concrete images together.
NEAR_BY = {"uwleak_zenodo": None, "uwcrack_roboflow_tinted": 2, "biofouling_mannix": 3}

def r_biofouling_mannix():
    """Image-level labels; one GROUP per vessel (the official split puts 20 of its 34 validation vessels
    in training as well)."""
    import csv
    root = EXT / "biofouling_mannix/raw/biofouling_dataset"
    out = []
    for r in csv.DictReader(open(root / "metadata.csv", encoding="utf-8")):
        lab = {"slof": f"SLoF{r['SLoF']}", "paint_quality": int(r["paint.quality"]), "niche": r["niche.area"],
               "vessel": f"{r['dataset.name']}:{r['vessel.id']}"}
        out.append((root / "images" / r["image.name"], None, "image_label", f"vessel:{lab['vessel']}", lab))
    return sorted(out, key=lambda t: t[0].name)


def r_dent_car_zenodo():
    root = next((EXT / "dent_car_zenodo/raw/minor-dent-detection-dataset-v1.0").glob("*"))
    return [(i, l, "yolo_box", None, None) for sp in ("train", "valid", "test")
            for i, l in _pair(root / sp / "images", root / sp / "labels", ".txt")]


READERS = {
    "uwcrack_zenodo": (r_uwcrack_zenodo, "crack", "underwater-real"),
    "uwcrack_teng": (r_uwcrack_teng, "crack", "underwater-real (mostly clear water / tank)"),
    "uwcrack_roboflow_tinted": (r_uwcrack_roboflow_tinted, "crack", "synthetic: in-air concrete re-tinted as water types"),
    "uwleak_zenodo": (r_uwleak_zenodo, "leak", "underwater-tank"),
    "corrosion_vt_cs": (r_corrosion_vt_cs, "corrosion+condition-state", "in-air (bridge steel)"),
    "corrosion_ostrava": (r_corrosion_ostrava, "corrosion", "in-air (industrial)"),
    "biofouling_mannix": (r_biofouling_mannix, "biofouling severity + paint quality", "underwater-real (in-water hull surveys)"),
    "dent_car_zenodo": (r_dent_car_zenodo, "deformation (dent)", "in-air (car body panels)"),
    "hull_corrosion_mavecodd": (r_hull_corrosion_mavecodd, "corrosion (ship hull)", "in-air (dry dock)"),
}
CRACK_SETS = ["uwcrack_zenodo", "uwcrack_teng", "uwcrack_roboflow_tinted"]


def dhash(p: Path) -> int:
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)


def _near(a: int, b: int, t: int | None = NEAR) -> bool:
    return t is not None and bin(a ^ b).count("1") <= t


def _ann_stats(kind: str, ann: Path | None) -> dict:
    if ann is None:
        return {}
    if kind == "yolo_box":
        n = sum(1 for l in ann.read_text().splitlines() if l.strip())
        return {"objects": n}
    m = cv2.imread(str(ann), cv2.IMREAD_COLOR)
    if kind == "mask_cs":     # BGR colours from the annotation guideline: fair red, poor green, severe yellow
        px = m.reshape(-1, 3)
        return {"fair": float(np.all(px == (0, 0, 128), 1).mean()), "poor": float(np.all(px == (0, 128, 0), 1).mean()),
                "severe": float(np.all(px == (0, 128, 128), 1).mean())}
    return {"positive_share": float((m.max(2) > 127).mean())}


def prepare(dsid: str) -> dict:
    reader, category, env = READERS[dsid]
    near_t = NEAR_BY.get(dsid, NEAR)
    items = reader()
    # 1. exact duplicates
    seen, keep, exact = {}, [], 0
    for it in items:
        h = hashlib.md5(it[0].read_bytes()).hexdigest()
        if h in seen:
            exact += 1
            continue
        seen[h] = it[0]
        keep.append(it)
    # 2. groups: near-duplicates + dataset key (union-find)
    hs = [dhash(it[0]) for it in keep]
    par = list(range(len(keep)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    by_key = {}
    for i, it in enumerate(keep):
        if it[3]:
            if it[3] in by_key:
                par[find(i)] = find(by_key[it[3]])
            else:
                by_key[it[3]] = i
    near_pairs = 0
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            if _near(hs[i], hs[j], near_t):
                near_pairs += 1
                par[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(len(keep)):
        groups[find(i)].append(i)
    # 3. split whole groups, largest first so the small splits are not filled by one giant group
    gl = list(groups.values())
    random.Random(SEED).shuffle(gl)
    gl.sort(key=len, reverse=True)
    n = len(keep)
    target = {"val": FRAC[1] * n, "test": FRAC[2] * n}
    got = {"train": 0, "val": 0, "test": 0}
    assign = {}
    for g in gl:
        need = max(target, key=lambda k: target[k] - got[k])
        side = need if target[need] - got[need] >= len(g) / 2 and len(g) < 0.5 * target[need] + 1 else "train"
        if got["train"] == 0 and side != "train" and len(g) > target[need]:
            side = "train"
        for i in g:
            assign[i] = side
        got[side] += len(g)
    # 4. leakage check across splits
    cross = sum(1 for i in range(len(keep)) for j in range(i + 1, len(keep))
                if assign[i] != assign[j] and _near(hs[i], hs[j], near_t))
    gid = {i: k for k, g in enumerate(groups.values()) for i in g}
    split = {k: [] for k in ("train", "val", "test")}
    stats_ann = collections.defaultdict(list)
    for i, it in enumerate(keep):
        rec = {"image": it[0].as_posix(), "group": gid[i]}
        if it[1] is not None:
            rec["mask" if it[2].startswith("mask") else "label"] = it[1].as_posix()
        if isinstance(it[4], dict):       # several image-level labels
            rec.update(it[4])
            rec["class"] = it[4]["slof"]
        elif it[4] is not None:
            rec["class"] = it[4]
        split[assign[i]].append(rec)
        for k, v in _ann_stats(it[2], it[1]).items():
            stats_ann[(assign[i], k)].append(v)
    stats = {
        "id": dsid, "category": category, "environment": env, "annotation_kind": keep[0][2] if keep else None,
        "input_items": len(items), "exact_duplicates_removed": exact, "near_duplicate_pairs": near_pairs,
        "groups": len(groups), "largest_group": max((len(g) for g in groups.values()), default=0),
        "images": {k: len(v) for k, v in split.items()},
        "groups_per_split": {k: len({r["group"] for r in v}) for k, v in split.items()},
        "near_duplicate_pairs_across_splits": cross,
        "annotation_stats": {f"{s}:{k}": round(float(np.mean(v)), 5) for (s, k), v in sorted(stats_ann.items())},
        "rules": {"near_hamming": near_t, "fractions": FRAC, "seed": SEED},
    }
    if any("class" in r for v in split.values() for r in v):
        stats["classes_per_split"] = {k: dict(collections.Counter(r["class"] for r in v)) for k, v in split.items()}
    out = PREP / dsid
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def cross_clean(ids: list[str]) -> dict:
    """Drop train images of one crack set that near-duplicate val/test images of another."""
    sp = {d: json.loads((PREP / d / "split.json").read_text()) for d in ids}
    held = [(d, dhash(Path(r["image"]))) for d in ids for s in ("val", "test") for r in sp[d][s]]
    dropped = {}
    for d in ids:
        before = len(sp[d]["train"])
        others = [h for o, h in held if o != d]
        sp[d]["train"] = [r for r, hr in ((r, dhash(Path(r["image"]))) for r in sp[d]["train"])
                          if not any(_near(hr, h) for h in others)]
        dropped[d] = before - len(sp[d]["train"])
        (PREP / d / "split.json").write_text(json.dumps(sp[d], indent=1), encoding="utf-8")
        st = json.loads((PREP / d / "stats.json").read_text())
        st["dropped_train_near_other_crack_sets_heldout"] = dropped[d]
        st["images"]["train"] = len(sp[d]["train"])
        (PREP / d / "stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return dropped


# ---- ANODE: split by inspection SESSION (rule fixed before any model was trained) ------------------------
# Every DURIUS session films the same buoy, so there is no "new asset" to hold out. The realistic question is
# re-inspection: train on the earlier dives, validate on 12 Oct, test on the LATEST dive (13 Oct) and the
# later pool session (8 Nov). The 8 Nov pool images are shipped twice (inside the 18 Sep archive as well):
# only one copy is used. The 'sample' folder is a subset and is not used.
ANODE_SESSIONS = {
    "kame_durius_2023_07_05": "train", "kame_durius_2023_07_06": "train", "kame_durius_2023_09_26": "train",
    "fifish_durius_2023-09-27_1": "train", "fifish_durius_2023-09-27_2": "train", "fifish_durius_2023-09-27_3": "train",
    "kame_cras_pool_2023-09-18/Kame_CRAS_Pool_2023-09-18/2023_09_18": "train",
    "kame_durius_2023_10_12": "val",
    "kame_durius_2023_10_13": "test", "kame_cras_pool_2023-11-08": "test",
}


def prepare_anode() -> dict:
    root = EXT / "anode_inesctec" / "raw"
    split = {"train": [], "val": [], "test": []}
    hashes = {}
    for sess, side in ANODE_SESSIONS.items():
        imgs = sorted((root / sess).rglob("images/*.png"))
        for i in imgs:
            lab = i.parent.parent / "labels" / (i.stem + ".txt")
            env = "pool (indoor)" if "pool" in sess else "sea (DURIUS buoy)"
            split[side].append({"image": i.as_posix(), "label": lab.as_posix() if lab.is_file() else None,
                                "group": sess.split("/")[0], "environment": env})
    # cross-split near-duplicate check, bucketed by the top 16 hash bits (exact pairwise is too slow for 18k)
    import collections as C
    buckets = C.defaultdict(list)
    for side, rows in split.items():
        for r in rows:
            h = dhash(Path(r["image"]))
            buckets[h >> 48].append((side, h))
    cross = sum(1 for b in buckets.values() for i in range(len(b)) for j in range(i + 1, len(b))
                if b[i][0] != b[j][0] and _near(b[i][1], b[j][1]))
    stats = {"id": "anode_inesctec", "category": "anode (CP) detection",
             "environment": "underwater-real (sea, DURIUS buoy) + indoor pool", "annotation_kind": "yolo_box",
             "rule": "split by session, chronological (see ANODE_SESSIONS)",
             "images": {k: len(v) for k, v in split.items()},
             "sessions": {k: sorted({r["group"] for r in v}) for k, v in split.items()},
             "near_duplicate_pairs_across_splits_bucketed": cross,
             "duplicates_removed": "8 Nov pool copy inside the 18 Sep archive (367 images); sample folder (15)"}
    out = PREP / "anode_inesctec"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    ids = sys.argv[1:] or list(READERS)
    if "anode_inesctec" in ids:
        ids.remove("anode_inesctec")
        print(json.dumps(prepare_anode()), flush=True)
    for d in ids:
        s = prepare(d)
        print(json.dumps({k: s[k] for k in ("id", "input_items", "exact_duplicates_removed", "near_duplicate_pairs",
                                            "groups", "largest_group", "images", "groups_per_split",
                                            "near_duplicate_pairs_across_splits")}), flush=True)
    if all(c in ids for c in CRACK_SETS):
        print("cross-set cleaning (crack):", cross_clean(CRACK_SETS))
