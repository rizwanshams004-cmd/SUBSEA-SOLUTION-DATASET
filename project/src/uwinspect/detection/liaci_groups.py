"""Leakage-safe ("grouped") LIACi splits.

Why: LIACi images are frames of ROV videos. In the authors' split, 96 % of test frames have a training
frame within +-2 frame numbers, and test images resemble their nearest training image with median cosine
similarity 0.86 (ResNet-101 features shipped with LIACi), against 0.64 for unrelated frames. Scores on
that split measure "same video, nearby frame", not "a new inspection". The YOLO26 LIACi corrosion study
(Bulnes Jimenez et al., Zenodo 10.5281/zenodo.23337632) groups frames into runs for the same reason.

How: frames are ordered by number; a new SEGMENT starts where the similarity of consecutive frames
drops below CUT (scene change). Segments that look alike (95th percentile of their cross-similarities
>= LINK, e.g. the same hull area filmed twice) are merged into one GROUP. Whole groups are then assigned to train / val / test (about 70/15/15
of images), stratified so corrosion and defect segments occur in every split. Seeded and written to
configs/splits/liaci_grouped_seed<k>.json, so the split is fixed and versioned.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import PROJECT_ROOT
from .liaci import CLASSES, LIACI, yolo_labels

CUT = 0.6
LINK = 0.85
SPLIT_DIR = PROJECT_ROOT / "configs" / "splits"


def segments(cut: float = CUT) -> dict[str, int]:
    S = pd.read_csv(LIACI / "cos_similarity.csv", index_col=0)
    names = list(S.columns)
    M = S.values.astype(float)
    M = np.where(np.isnan(M), M.T, M)
    order = sorted(range(len(names)), key=lambda i: int(names[i].split("_")[1].split(".")[0]))
    seg, g = {}, 0
    for k, i in enumerate(order):
        if k and M[order[k - 1], i] < cut:
            g += 1
        seg[names[i]] = g
    return seg


def groups(cut: float = CUT, link: float = LINK) -> dict[str, int]:
    """Segments merged by visual similarity (union-find); returns image name -> group id."""
    S = pd.read_csv(LIACI / "cos_similarity.csv", index_col=0)
    names = list(S.columns)
    M = S.values.astype(float)
    M = np.where(np.isnan(M), M.T, M)
    seg = segments(cut)
    G = sorted(set(seg.values()))
    mem = {g: [i for i, n in enumerate(names) if seg[n] == g] for g in G}
    par = list(range(len(G)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a in G:
        for b in G:
            if a < b and np.percentile(M[np.ix_(mem[a], mem[b])], 95) >= link:
                par[find(a)] = find(b)
    return {n: find(g) for n, g in seg.items()}


def grouped_split(seed: int = 0, frac=(0.70, 0.15, 0.15), exclude_not_used: bool = True) -> dict[str, list[str]]:
    path = SPLIT_DIR / f"liaci_grouped_seed{seed}.json"
    if path.is_file():
        return json.loads(path.read_text())
    import csv
    used = {r["file_name"] for r in csv.DictReader(open(LIACI / "train_test_split.csv", encoding="utf-8"))
            if not exclude_not_used or r["split"] != "not_used"}
    seg = {n: g for n, g in groups().items() if n in used}
    labels = yolo_labels()
    ci, di = CLASSES.index("corrosion"), CLASSES.index("defect")
    grp: dict[int, list[str]] = {}
    for n, g in seg.items():
        grp.setdefault(g, []).append(n)

    def has(g, c):
        return any(int(l.split()[0]) == c for n in grp[g] for l in labels[n] if l.strip())
    # strata: defect segments first (rarest), then corrosion, then the rest; round-robin by size
    strata = [[g for g in grp if has(g, di)], [g for g in grp if has(g, ci) and not has(g, di)],
              [g for g in grp if not has(g, ci) and not has(g, di)]]
    rnd = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for s in strata:
        rnd.shuffle(s)
        total = sum(len(grp[g]) for g in s)
        target = {"val": frac[1] * total, "test": frac[2] * total}
        got = {"val": 0, "test": 0}
        for g in s:
            need = max(target, key=lambda k: target[k] - got[k])
            if target[need] - got[need] > len(grp[g]) / 2:
                out[need] += grp[g]
                got[need] += len(grp[g])
            else:
                out["train"] += grp[g]
    out = {k: sorted(v) for k, v in out.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**out, "_info": {"cut": CUT, "link": LINK, "seed": seed, "groups": len(grp)}}, indent=1))
    return out


def describe(split: dict[str, list[str]]) -> dict:
    labels = yolo_labels()
    seg = groups()
    res = {}
    for k in ("train", "val", "test"):
        names = split[k]
        res[k] = {"images": len(names), "groups": len({seg[n] for n in names}),
                  **{c: sum(int(l.split()[0]) == i for n in names for l in labels[n] if l.strip())
                     for i, c in enumerate(CLASSES) if c in ("corrosion", "defect", "paint_peel", "marine_growth")}}
    tr = {seg[n] for n in split["train"]}
    res["groups_shared_train_test"] = len(tr & {seg[n] for n in split["test"]})
    return res


# The split actually used. Chosen among seeds 0-11 by a rule on LABEL COUNTS ONLY (no model was run):
# maximise the smaller number of corrosion images in val/test, subject to >= 7 defect images in each.
# Seed 7 -> val 42 / test 40 corrosion images, 7 / 9 defect images (see docs/DATASET_SURVEY.md).
CHOSEN_SEED = 7


def choose_seed(seeds=range(12), min_defect: int = 7) -> int:
    labels = yolo_labels()
    ci, di = CLASSES.index("corrosion"), CLASSES.index("defect")

    def n(names, c):
        return sum(any(int(l.split()[0]) == c for l in labels[x] if l.strip()) for x in names)
    ok = []
    for s in seeds:
        sp = grouped_split(s)
        if min(n(sp["val"], di), n(sp["test"], di)) >= min_defect:
            ok.append((min(n(sp["val"], ci), n(sp["test"], ci)), s))
    return max(ok)[1]


def grouped_yaml(variant: str = "original", seed: int = CHOSEN_SEED) -> Path:
    """Ultralytics data file for the grouped split, re-using the images of an existing LIACi variant
    (labels are found next to them, images/ -> labels/)."""
    from .liaci import OUT, write_yaml
    root = OUT / f"liaci_{variant}"
    where = {p.name: p for p in (root / "images").rglob("*.jpg")}
    sp = grouped_split(seed)
    d = OUT / f"grouped_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k in ("train", "val", "test"):
        lst = d / f"{variant}_{k}.txt"
        lst.write_text("\n".join(where[n].as_posix() for n in sp[k]) + "\n", encoding="utf-8")
        paths[k] = str(lst)
    y = d / f"{variant}.yaml"
    write_yaml(y, paths)
    return y
