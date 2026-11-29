"""Phase 0 detector experiments: why are corrosion and defect weak, and what helps?

Diagnosis (docs/PHASE0_RESULTS.md, section 1): the inspection classes are SMALL (55 % of corrosion
regions are < 32 px at the 640-px training input), RARE (corrosion in 132, defect in 52 of 1,233 training
images) and CONFUSED with each other (true corrosion -> corrosion 34 %, paint peel 23 %, marine growth 25 %).

Candidate fixes, each changing ONE thing against the baseline (YOLO11s-seg, 40 epochs, seed 0):
  rfs     repeat-factor sampling (Gupta et al., LVIS, CVPR 2019): image i is repeated
          r_i = max over its classes c of max(1, sqrt(t / f_c)), f_c = share of training images with c
  cls_pw  inverse-frequency class weights raised to this power (Ultralytics option)
  imgsz   input resolution (1024 instead of 640); Ultralytics keeps the nominal batch at 64 by
          gradient accumulation, so batch 4 vs 8 does not change the effective batch size

Model selection uses ONLY the validation split; the test split is used once per final model.

Two split schemes (stored in each run's config.json as "split"):
  official  the authors' test split + a seeded 10 % of their train set as val. LEAKS neighbouring video frames
            (97 % of test frames have a training frame within +-2); scores on it are POTENTIALLY OPTIMISTIC.
  grouped   scene-grouped split (liaci_groups.py, seed CHOSEN_SEED): the default from 30 Nov 2026 on.
"""
from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

from ..paths import RUNS
from .liaci import CLASSES, CRITERIA, OUT, splits, yolo_labels, write_yaml

EXP = RUNS / "phase0"


def _split_names(split: str) -> dict[str, list[str]]:
    if split == "grouped":
        from .liaci_groups import CHOSEN_SEED, grouped_split
        return grouped_split(CHOSEN_SEED)
    return splits()


def repeat_factors(t: float = 0.3, seed: int = 0, split: str = "official") -> dict[str, int]:
    """Integer repeat count per training image (stochastic rounding, seeded -> reproducible)."""
    train = _split_names(split)["train"]
    labels = yolo_labels()
    classes_in = {n: {int(l.split()[0]) for l in labels[n] if l.strip()} for n in train}
    f = {c: sum(c in s for s in classes_in.values()) / len(train) for c in range(len(CLASSES))}
    rnd = random.Random(seed)
    out = {}
    for n, cs in classes_in.items():
        r = max([1.0] + [max(1.0, math.sqrt(t / f[c])) for c in cs if f[c] > 0])
        out[n] = int(r) + (1 if rnd.random() < r - int(r) else 0)
    return out


def _eval_yaml(variant: str, split: str) -> Path:
    if split == "grouped":
        from .liaci_groups import grouped_yaml
        return grouped_yaml(variant)
    root = OUT / f"liaci_{variant}"
    y = EXP / f"_eval_{variant}.yaml"
    write_yaml(y, {"train": str(root / "images/train"), "val": str(root / "images/val"), "test": str(root / "images/test")})
    return y


def data_yaml(name: str, rfs: float | None, variant: str = "original", split: str = "official") -> Path:
    """Data file for an experiment. With RFS, 'train' is a text list in which images repeat."""
    root = OUT / f"liaci_{variant}"
    EXP.mkdir(parents=True, exist_ok=True)
    if split == "grouped":
        base = _eval_yaml(variant, split)
        if not rfs:
            return base
        where = {q.name: q for q in (root / "images").rglob("*.jpg")}
        reps = repeat_factors(rfs, split=split)
        lst = EXP / f"{name}_train.txt"
        lst.write_text("\n".join(where[n].as_posix() for n, k in sorted(reps.items()) for _ in range(k)) + "\n",
                       encoding="utf-8")
        y = EXP / f"{name}.yaml"
        d = base.parent
        write_yaml(y, {"train": str(lst), "val": str(d / f"{variant}_val.txt"), "test": str(d / f"{variant}_test.txt")})
        return y
    if rfs:
        rep = repeat_factors(rfs)
        lst = EXP / f"{name}_train.txt"
        lines = [str((root / "images" / "train" / n).as_posix()) for n, k in sorted(rep.items()) for _ in range(k)]
        lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        train = str(lst)
    else:
        train = str(root / "images" / "train")
    y = EXP / f"{name}.yaml"
    write_yaml(y, {"train": train, "val": str(root / "images" / "val"), "test": str(root / "images" / "test")})
    return y


def run_dir(name: str) -> Path:
    return EXP / name


def train(name: str, imgsz: int = 640, batch: int = 8, cls_pw: float = 0.0, rfs: float | None = None,
          epochs: int = 40, seed: int = 0, model: str = "yolo11s-seg.pt", variant: str = "original",
          split: str = "grouped") -> Path:
    from .train import _setup
    _setup()
    from ultralytics import YOLO
    d = run_dir(name)
    if (d / "weights" / "best.pt").is_file() and (d / "done.json").is_file():
        print(f"{name}: already trained, skipping")
        return d
    last = d / "weights" / "last.pt"
    if last.is_file():
        try:
            print(f"{name}: resuming from {last}")
            YOLO(str(last)).train(resume=True)
            (d / "done.json").write_text("{}")
            return d
        except Exception as exc:
            print(f"{name}: resume failed ({exc}); restarting")
    if d.exists():
        shutil.rmtree(d)
    y = data_yaml(name, rfs, variant, split)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"imgsz": imgsz, "batch": batch, "cls_pw": cls_pw, "rfs": rfs, "epochs": epochs, "seed": seed,
           "model": model, "variant": variant, "split": split}
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    YOLO(model).train(data=str(y), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed, deterministic=True,
                      cls_pw=cls_pw, patience=100, workers=2, project=str(EXP), name=name, exist_ok=True,
                      plots=True, verbose=False)
    (d / "config.json").write_text(json.dumps(cfg, indent=2))   # Ultralytics may have recreated the folder
    (d / "done.json").write_text("{}")
    return d


def evaluate(name: str, split: str, imgsz: int | None = None, variant: str | None = None) -> dict:
    """Per-class mask/box AP, precision, recall, F1, confusion matrix and speed of an experiment's best.pt on
    'val' or 'test' of the run's own split scheme. Cached in <run>/eval_<split>.json."""
    from .train import _setup
    _setup()
    from ultralytics import YOLO
    d = run_dir(name)
    out = d / f"eval_{split}.json"
    if out.is_file():
        return json.loads(out.read_text())
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() else {}
    imgsz = imgsz or cfg.get("imgsz", 640)
    variant = variant or cfg.get("variant", "original")
    scheme = cfg.get("split", "official")
    y = _eval_yaml(variant, scheme)
    r = YOLO(str(d / "weights" / "best.pt")).val(data=str(y), split=split, imgsz=imgsz, batch=4, plots=False,
                                                verbose=False, project=str(EXP / "_eval"), name="tmp", exist_ok=True)
    per = {c: float(r.seg.maps[i]) for i, c in enumerate(CLASSES)}
    idx = [int(i) for i in r.seg.ap_class_index]
    pc = {}
    for k, i in enumerate(idx):
        p_, r_ = float(r.seg.p[k]), float(r.seg.r[k])
        pc[CLASSES[i]] = {"mask_ap50_95": float(r.seg.all_ap[k].mean()), "mask_ap50": float(r.seg.all_ap[k][0]),
                          "box_ap50_95": float(r.box.all_ap[k].mean()), "precision": p_, "recall": r_,
                          "f1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0}
    res = {"name": name, "split": split, "split_scheme": scheme, "potentially_optimistic": scheme == "official",
           "imgsz": imgsz, "variant": variant,
           "mask_map50_95": float(r.seg.map), "mask_map50": float(r.seg.map50), "box_map50_95": float(r.box.map),
           "criteria_mask_map50_95": sum(per[c] for c in CRITERIA) / len(CRITERIA), "per_class": per,
           "per_class_detail": pc, "classes_absent_from_split": [c for i, c in enumerate(CLASSES) if i not in idx],
           "confusion_matrix": {"labels": CLASSES + ["background"],
                                "matrix": r.confusion_matrix.matrix.astype(int).tolist()},
           "speed_ms_per_image": {k: float(v) for k, v in r.speed.items()}}
    out.write_text(json.dumps(res, indent=2))
    return res


# pre-registered decision rule (written before seeing any validation result)
MIN_GAIN = 0.005


def decide_combination(base: dict, cands: dict[str, dict]) -> dict:
    """Which single changes helped on VALIDATION (criteria mAP gain >= MIN_GAIN)?"""
    helped = {k: v["criteria_mask_map50_95"] - base["criteria_mask_map50_95"] for k, v in cands.items()}
    return {"gains": helped, "keep": [k for k, g in helped.items() if g >= MIN_GAIN]}
