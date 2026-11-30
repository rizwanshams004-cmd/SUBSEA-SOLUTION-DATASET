"""Turn the prepared external splits (D:/FYP/data/prepared/<id>/split.json) into Ultralytics datasets.

    python scripts/build_yolo_external.py            # all
    python scripts/build_yolo_external.py crack_real

Datasets built (WORKSPACE/detection/datasets/ext_<name>/, images hard-linked, so no extra disk space):
  crack_real          seg, 1 class crack   : uwcrack_zenodo + uwcrack_teng (REAL underwater); each image keeps
                                             its own dataset's split; test lists per source are written too
  crack_tinted        det, 1 class crack   : uwcrack_roboflow_tinted (SYNTHETIC tint) - pre-training only
  corrosion_inair     seg, 1 class corrosion: corrosion_vt_cs (any state) + corrosion_ostrava + mavecodd (IN-AIR)
  corrosion_states    seg, 3 classes fair/poor/severe: corrosion_vt_cs (IN-AIR, AASHTO/BIRM guideline)
  leak_tank           cls, leak / noleak   : uwleak_zenodo (TANK), split by video
Every dataset folder gets provenance.json naming the environment of each source, so real, in-air, tank
and synthetic data can never be mixed up silently.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.detection.liaci import write_yaml  # noqa: E402
from uwinspect.paths import DATA, WORKSPACE  # noqa: E402

PREP = DATA / "prepared"
OUT = WORKSPACE / "detection" / "datasets"
MIN_AREA = 12          # px; smaller blobs are annotation noise
VT_COLOURS = {0: (0, 0, 128), 1: (0, 128, 0), 2: (0, 128, 128)}     # BGR fair, poor, severe
ENV = {"uwcrack_zenodo": "underwater-real", "uwcrack_teng": "underwater-real", "uwcrack_roboflow_tinted": "synthetic-tint",
       "corrosion_vt_cs": "in-air", "corrosion_ostrava": "in-air", "hull_corrosion_mavecodd": "in-air",
       "uwleak_zenodo": "underwater-tank"}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def polygons(mask: np.ndarray) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < MIN_AREA and len(c) < 6:
            continue
        c = cv2.approxPolyDP(c, 1.0, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2))
    return out


def seg_lines(masks: dict[int, np.ndarray]) -> list[str]:
    lines = []
    for cls, m in masks.items():
        h, w = m.shape
        for poly in polygons(m):
            xy = (poly / [w, h]).clip(0, 1).flatten()
            lines.append(f"{cls} " + " ".join(f"{v:.5f}" for v in xy))
    return lines


def binary(mask_path: str, thr: int = 127) -> np.ndarray:
    m = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    return m.max(2) > thr


def vt_states(mask_path: str) -> dict[int, np.ndarray]:
    m = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    return {k: np.all(np.abs(m.astype(int) - c) <= 20, axis=2) for k, c in VT_COLOURS.items()}


def build_seg(name: str, sources: list[str], names: list[str], to_masks) -> dict:
    root = OUT / f"ext_{name}"
    stats = {"sources": {s: ENV[s] for s in sources}, "splits": {}}
    lists = {k: [] for k in ("train", "val", "test")}
    per_source_test = {}
    for s in sources:
        sp = json.loads((PREP / s / "split.json").read_text())
        for k in ("train", "val", "test"):
            for r in sp[k]:
                img = Path(r["image"])
                stem = f"{s}__{img.parent.parent.name}_{img.stem}"   # sources reuse names across their folders
                dst = root / "images" / k / f"{stem}{img.suffix.lower()}"
                link(img, dst)
                lab = root / "labels" / k / f"{stem}.txt"
                if not lab.exists():
                    lab.parent.mkdir(parents=True, exist_ok=True)
                    lab.write_text("\n".join(seg_lines(to_masks(s, r["mask"]))) + "\n", encoding="utf-8")
                lists[k].append(dst.as_posix())
                if k == "test":
                    per_source_test.setdefault(s, []).append(dst.as_posix())
    for k, v in lists.items():
        (root / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
        stats["splits"][k] = len(v)
    tests = {}
    for s, v in per_source_test.items():
        (root / f"test_{s}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
        tests[s] = str(root / f"test_{s}.txt")
    _yaml(root / "data.yaml", root, names, {k: str(root / f"{k}.txt") for k in lists})
    for s, t in tests.items():
        _yaml(root / f"test_{s}.yaml", root, names, {"train": str(root / "train.txt"), "val": t, "test": t})
    stats["per_source_test"] = {s: len(v) for s, v in per_source_test.items()}
    (root / "provenance.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _yaml(path: Path, root: Path, names: list[str], paths: dict) -> None:
    path.write_text("# generated by scripts/build_yolo_external.py\n"
                    f"path: {root.as_posix()}\n" + "".join(f"{k}: {Path(v).as_posix()}\n" for k, v in paths.items())
                    + f"nc: {len(names)}\nnames: [{', '.join(names)}]\n", encoding="utf-8")


def build_tinted() -> dict:
    root = OUT / "ext_crack_tinted"
    sp = json.loads((PREP / "uwcrack_roboflow_tinted" / "split.json").read_text())
    lists = {}
    for k in ("train", "val", "test"):
        lists[k] = []
        for r in sp[k]:
            img = Path(r["image"])
            dst = root / "images" / k / img.name
            link(img, dst)
            link(Path(r["label"]), root / "labels" / k / (img.stem + ".txt"))
            lists[k].append(dst.as_posix())
        (root / f"{k}.txt").write_text("\n".join(lists[k]) + "\n", encoding="utf-8")
    _yaml(root / "data.yaml", root, ["crack"], {k: str(root / f"{k}.txt") for k in lists})
    st = {"sources": {"uwcrack_roboflow_tinted": ENV["uwcrack_roboflow_tinted"]}, "splits": {k: len(v) for k, v in lists.items()},
          "task": "detect (boxes)"}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def build_leak() -> dict:
    root = OUT / "ext_leak_tank"
    sp = json.loads((PREP / "uwleak_zenodo" / "split.json").read_text())
    n = {}
    for k in ("train", "val", "test"):
        for r in sp[k]:
            img = Path(r["image"])
            link(img, root / k / r["class"] / img.name)
            n[f"{k}/{r['class']}"] = n.get(f"{k}/{r['class']}", 0) + 1
    groups = {Path(r["image"]).name: r["group"] for k in sp for r in sp[k]}
    (root / "groups.json").write_text(json.dumps(groups), encoding="utf-8")
    st = {"sources": {"uwleak_zenodo": ENV["uwleak_zenodo"]}, "counts": n, "task": "classify",
          "note": "split by source video; report leave-one-video-out as the main result"}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def build_unified() -> dict:
    """LIACi grouped split (10 classes, REAL underwater) + real underwater cracks as class 10."""
    from uwinspect.detection.liaci import CLASSES, OUT as LOUT
    from uwinspect.detection.liaci_groups import CHOSEN_SEED, grouped_split
    root = OUT / "ext_unified_liaci_crack"
    where = {q.name: q for q in (LOUT / "liaci_original" / "images").rglob("*.jpg")}
    sp = grouped_split(CHOSEN_SEED)
    lists = {k: [] for k in ("train", "val", "test")}
    per = {f"{src}_{k}": [] for src in ("liaci", "crack") for k in ("val", "test")}
    for k in lists:
        for n in sp[k]:
            img = where[n]
            dst = root / "images" / k / f"liaci__{n}"
            link(img, dst)
            lab = root / "labels" / k / f"liaci__{Path(n).stem}.txt"
            if not lab.exists():
                lab.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img.parent.parent.parent / "labels" / img.parent.name / (img.stem + ".txt"), lab)
            lists[k].append(dst.as_posix())
            if k != "train":
                per[f"liaci_{k}"].append(dst.as_posix())
        crack = OUT / "ext_crack_real"
        for line in (crack / f"{k}.txt").read_text().split():
            img = Path(line)
            dst = root / "images" / k / img.name
            link(img, dst)
            lab = root / "labels" / k / (img.stem + ".txt")
            if not lab.exists():
                src = crack / "labels" / k / (img.stem + ".txt")
                lines = [("10 " + l.split(" ", 1)[1]) for l in src.read_text().splitlines() if l.strip()]
                lab.write_text("\n".join(lines) + "\n", encoding="utf-8")
            lists[k].append(dst.as_posix())
            if k != "train":
                per[f"crack_{k}"].append(dst.as_posix())
    names = CLASSES + ["crack"]
    for k, v in {**lists, **per}.items():
        (root / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
    _yaml(root / "data.yaml", root, names, {k: str(root / f"{k}.txt") for k in lists})
    for src in ("liaci", "crack"):
        _yaml(root / f"eval_{src}.yaml", root, names, {"train": str(root / "train.txt"), "val": str(root / f"{src}_val.txt"),
                                                         "test": str(root / f"{src}_test.txt")})
    st = {"sources": {"liaci (grouped seed %d)" % CHOSEN_SEED: "underwater-real", "uwcrack_zenodo+teng": "underwater-real"},
          "splits": {k: len(v) for k, v in {**lists, **per}.items()}, "classes": names}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def build_fouling(label: str) -> dict:
    """Image classification folders (Ultralytics cls) from the vessel-grouped biofouling split."""
    root = OUT / f"ext_fouling_{label}"
    sp = json.loads((PREP / "biofouling_mannix" / "split.json").read_text())
    n = {}
    for k in ("train", "val", "test"):
        for r in sp[k]:
            c = r["slof"] if label == "slof" else f"paint{r['paint_quality']}"
            img = Path(r["image"])
            link(img, root / k / c / img.name)
            n[f"{k}/{c}"] = n.get(f"{k}/{c}", 0) + 1
    st = {"sources": {"biofouling_mannix": "underwater-real (in-water hull surveys)"}, "counts": n, "task": "classify",
          "note": "split by vessel (no vessel in two splits)"}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def build_anode() -> dict:
    root = OUT / "ext_anode"
    sp = json.loads((PREP / "anode_inesctec" / "split.json").read_text())
    lists = {}
    for k in ("train", "val", "test"):
        lists[k] = []
        for r in sp[k]:
            img = Path(r["image"])
            name = f"{r['group']}__{img.parent.parent.name}_{img.name}"
            dst = root / "images" / k / name
            link(img, dst)
            lab = root / "labels" / k / (Path(name).stem + ".txt")
            if not lab.exists():
                lab.parent.mkdir(parents=True, exist_ok=True)
                txt = Path(r["label"]).read_text() if r["label"] else ""
                lab.write_text("\n".join(l for l in txt.splitlines() if l.strip()) + "\n", encoding="utf-8")
            lists[k].append(dst.as_posix())
        (root / f"{k}.txt").write_text("\n".join(lists[k]) + "\n", encoding="utf-8")
    _yaml(root / "data.yaml", root, ["anode"], {k: str(root / f"{k}.txt") for k in lists})
    st = {"sources": {"anode_inesctec": "underwater-real (sea) + pool"}, "splits": {k: len(v) for k, v in lists.items()},
          "task": "detect (boxes)", "split_rule": "by session, chronological"}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def build_boxes(name: str, source: str, names: list[str], env: str) -> dict:
    """Detection dataset from a prepared split whose annotations are YOLO box files."""
    root = OUT / f"ext_{name}"
    sp = json.loads((PREP / source / "split.json").read_text())
    lists = {}
    for k in ("train", "val", "test"):
        lists[k] = []
        for r in sp[k]:
            img = Path(r["image"])
            stem = f"{img.parent.parent.name}_{img.stem}"
            dst = root / "images" / k / f"{stem}{img.suffix.lower()}"
            link(img, dst)
            link(Path(r["label"]), root / "labels" / k / f"{stem}.txt")
            lists[k].append(dst.as_posix())
        (root / f"{k}.txt").write_text("\n".join(lists[k]) + "\n", encoding="utf-8")
    _yaml(root / "data.yaml", root, names, {k: str(root / f"{k}.txt") for k in lists})
    st = {"sources": {source: env}, "splits": {k: len(v) for k, v in lists.items()}, "task": "detect (boxes)"}
    (root / "provenance.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    return st


def masks_for(source: str, mask: str) -> dict[int, np.ndarray]:
    if source == "corrosion_vt_cs":
        st = vt_states(mask)
        return {0: st[0] | st[1] | st[2]}
    m = binary(mask)
    if source == "hull_corrosion_mavecodd":       # labels saved as JPEG: remove compression speckle
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 5e-4 * m.size]
        m = np.isin(cc, keep)
    return {0: m}


BUILDERS = {
    "crack_real": lambda: build_seg("crack_real", ["uwcrack_zenodo", "uwcrack_teng"], ["crack"], masks_for),
    "crack_tinted": build_tinted,
    "corrosion_inair": lambda: build_seg("corrosion_inair", ["corrosion_vt_cs", "corrosion_ostrava", "hull_corrosion_mavecodd"],
                                         ["corrosion"], masks_for),
    "corrosion_states": lambda: build_seg("corrosion_states", ["corrosion_vt_cs"], ["fair", "poor", "severe"],
                                          lambda s, m: vt_states(m)),
    "leak_tank": build_leak,
    "unified_liaci_crack": build_unified,
    "fouling_slof": lambda: build_fouling("slof"),
    "fouling_paint": lambda: build_fouling("paint"),
    "anode": build_anode,
    "dent_car": lambda: build_boxes("dent_car", "dent_car_zenodo", ["dent"], "in-air (car body panels)"),
}

if __name__ == "__main__":
    for b in sys.argv[1:] or list(BUILDERS):
        print(b, json.dumps(BUILDERS[b]()), flush=True)
