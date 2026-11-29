"""Training and evaluation on the prepared external datasets (scripts/build_yolo_external.py).

Restart-safe like experiments.train: a finished run is skipped, an interrupted one resumes from last.pt.
Runs go to RUNS/ext/<name>/ with config.json (incl. the data environment) and eval_<split>.json.

Experiments (docs/DATASET_SURVEY.md section 6):
  G3a corrosion_inair pre-training (IN-AIR)   -> G3b fine-tune on LIACi grouped from G3a (sequential transfer)
  G4a crack_real from COCO                      G4b crack_real from the LIACi G1 model (underwater transfer)
  G4c detector trained on TINTED cracks only, tested on REAL crack boxes (synthetic -> real gap)
  G5  leak / no-leak classifier, leave-one-video-out (11 folds)
  G6  corrosion condition states fair / poor / severe (IN-AIR, AASHTO/BIRM guideline labels)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..paths import RUNS, WORKSPACE

EXT = RUNS / "ext"
DS = WORKSPACE / "detection" / "datasets"


def _done(d: Path) -> bool:
    return (d / "weights" / "best.pt").is_file() and (d / "done.json").is_file()


def train(name: str, data: Path | str, model: str = "yolo11s-seg.pt", epochs: int = 40, imgsz: int = 640,
          batch: int = 8, seed: int = 0, environment: str = "", **kw) -> Path:
    from .train import _setup
    _setup()
    from ultralytics import YOLO
    d = EXT / name
    if _done(d):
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
    d.mkdir(parents=True)
    cfg = {"data": str(data), "model": str(model), "epochs": epochs, "imgsz": imgsz, "batch": batch, "seed": seed,
           "environment": environment, **kw}
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    YOLO(str(model)).train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed, deterministic=True,
                           patience=100, workers=2, project=str(EXT), name=name, exist_ok=True, plots=True,
                           verbose=False, **kw)
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    (d / "done.json").write_text("{}")
    return d


def evaluate(name: str, data: Path | str, split: str = "val", tag: str | None = None, imgsz: int = 640) -> dict:
    """Detection / segmentation metrics per class on a data file's split. Cached as eval_<tag or split>.json."""
    from .train import _setup
    _setup()
    from ultralytics import YOLO
    d = EXT / name
    out = d / f"eval_{tag or split}.json"
    if out.is_file():
        return json.loads(out.read_text())
    m = YOLO(str(d / "weights" / "best.pt"))
    r = m.val(data=str(data), split=split, imgsz=imgsz, batch=4, plots=False, verbose=False,
              project=str(EXT / "_eval"), name="tmp", exist_ok=True)
    names = r.names
    res = {"name": name, "data": str(data), "split": split, "speed_ms_per_image": {k: float(v) for k, v in r.speed.items()}}
    for kind in ("box", "seg"):
        mt = getattr(r, kind, None)
        if mt is None or not hasattr(mt, "map"):
            continue
        per = {}
        for k, i in enumerate(mt.ap_class_index):
            p_, r_ = float(mt.p[k]), float(mt.r[k])
            per[names[int(i)]] = {"ap50_95": float(mt.all_ap[k].mean()), "ap50": float(mt.all_ap[k][0]),
                                  "precision": p_, "recall": r_, "f1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0}
        res[kind] = {"map50_95": float(mt.map), "map50": float(mt.map50), "per_class": per}
    out.write_text(json.dumps(res, indent=2))
    return res


# ---- leak classifier: leave-one-video-out --------------------------------------------------------------
def leak_lovo(epochs: int = 15, imgsz: int = 224, model: str = "yolo11n-cls.pt") -> dict:
    """Leave-one-video-out: for each of the tank videos, train on the others, test on its frames.
    Model choices are fixed in advance (no tuning on the held-out video)."""
    import os
    import numpy as np
    root = DS / "ext_leak_tank"
    groups = json.loads((root / "groups.json").read_text())
    frames = {p.name: (p, p.parent.name) for p in root.rglob("*.jpg")}
    vids = sorted(set(groups.values()))
    summary_p = EXT / "G5_leak_lovo" / "lovo.json"
    res = json.loads(summary_p.read_text()) if summary_p.is_file() else {"folds": {}}
    for v in vids:
        key = str(v)
        if key in res["folds"]:
            continue
        fold = EXT / "G5_leak_lovo" / f"fold_{v}" / "data"
        for n, (p, cls) in frames.items():
            sp = "val" if groups[n] == v else "train"
            dst = fold / sp / cls / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                os.link(p, dst)
        for sp in ("train", "val"):
            for cls in ("leak", "noleak"):
                (fold / sp / cls).mkdir(parents=True, exist_ok=True)
        name = f"G5_leak_lovo/fold_{v}/run"
        train(name, fold, model=model, epochs=epochs, imgsz=imgsz, batch=32, environment="underwater-tank")
        from ultralytics import YOLO
        m = YOLO(str(EXT / name / "weights" / "best.pt"))
        y, yhat = [], []
        for cls in ("leak", "noleak"):
            for p in sorted((fold / "val" / cls).glob("*.jpg")):
                pr = m.predict(str(p), imgsz=imgsz, verbose=False)[0]
                y.append(cls)
                yhat.append(pr.names[int(pr.probs.top1)])
        y, yhat = np.array(y), np.array(yhat)
        tp = int(((y == "leak") & (yhat == "leak")).sum())
        res["folds"][key] = {"frames": len(y), "leak_frames": int((y == "leak").sum()), "tp": tp,
                             "fp": int(((y == "noleak") & (yhat == "leak")).sum()),
                             "fn": int(((y == "leak") & (yhat == "noleak")).sum()),
                             "tn": int(((y == "noleak") & (yhat == "noleak")).sum()),
                             "accuracy": float((y == yhat).mean())}
        summary_p.parent.mkdir(parents=True, exist_ok=True)
        summary_p.write_text(json.dumps(res, indent=2))
    f = res["folds"].values()
    tp, fp, fn, tn = (sum(x[k] for x in f) for k in ("tp", "fp", "fn", "tn"))
    res["pooled"] = {"accuracy": (tp + tn) / max(1, tp + fp + fn + tn), "precision": tp / max(1, tp + fp),
                     "recall": tp / max(1, tp + fn), "frames": tp + fp + fn + tn,
                     "per_video_accuracy_mean": float(np.mean([x["accuracy"] for x in f])),
                     "per_video_accuracy_min": float(np.min([x["accuracy"] for x in f]))}
    summary_p.write_text(json.dumps(res, indent=2))
    return res


# ---- image classifiers (fouling severity, paint quality, leak) -------------------------------------------
def evaluate_cls(name: str, root: Path, split: str = "val", imgsz: int = 224) -> dict:
    """Per-class precision / recall / F1, confusion matrix, macro F1 and quadratic-weighted kappa
    (the labels are ordinal grades). Cached in <run>/eval_<split>.json."""
    import numpy as np
    from .train import _setup
    _setup()
    from ultralytics import YOLO
    d = EXT / name
    out = d / f"eval_{split}.json"
    if out.is_file():
        return json.loads(out.read_text())
    m = YOLO(str(d / "weights" / "best.pt"))
    classes = sorted(p.name for p in (Path(root) / split).iterdir() if p.is_dir())
    y, yhat = [], []
    for c in classes:
        files = sorted((Path(root) / split / c).glob("*.jpg"))
        for i in range(0, len(files), 64):
            for r in m.predict([str(f) for f in files[i:i + 64]], imgsz=imgsz, verbose=False):
                y.append(c)
                yhat.append(r.names[int(r.probs.top1)])
    k = len(classes)
    cm = np.zeros((k, k), int)
    for a, b in zip(y, yhat):
        cm[classes.index(a), classes.index(b)] += 1
    per = {}
    for i, c in enumerate(classes):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": float(p_), "recall": float(r_), "f1": float(2 * p_ * r_ / (p_ + r_)) if p_ + r_ else 0.0,
                  "support": int(cm[i].sum())}
    n = cm.sum()
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / max(1, (k - 1) ** 2)
    E = np.outer(cm.sum(1), cm.sum(0)) / n
    qwk = 1 - (W * cm).sum() / (W * E).sum() if (W * E).sum() else None
    res = {"name": name, "split": split, "classes": classes, "confusion": cm.tolist(), "accuracy": float(np.trace(cm) / n),
           "macro_f1": float(np.mean([v["f1"] for v in per.values()])), "quadratic_weighted_kappa": None if qwk is None else float(qwk),
           "per_class": per, "majority_class_accuracy": float(cm.sum(1).max() / n)}
    out.write_text(json.dumps(res, indent=2))
    return res
