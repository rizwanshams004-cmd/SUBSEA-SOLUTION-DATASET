"""Model registry: which trained models the platform uses, and how well each was validated.

Every entry points at a training run. A model is AVAILABLE when its weights exist, and VALIDATED when its
validation-split evaluation file exists; reports print that evaluation next to the findings it produced.
Selection among candidates for the same role is by the VALIDATION score only (never the test split):
  liaci_seg  the grouped-split LIACi segmentation run with the highest validation inspection-class mAP
Roles
  liaci_seg      instance masks: corrosion, paint peel, marine growth, generic defect + hull components
  crack_seg      instance masks: crack                         (real underwater cracks)
  leak_cls       frame label: leak / noleak                    (tank data: unvalidated on real structures)
  fouling_cls    frame label: SLoF0 / SLoF1 / SLoF2            (fouling severity, real hull surveys)
  paint_cls      frame label: paint1 / paint2 / paint3         (coating quality, real hull surveys)
  anode_det      boxes: sacrificial anode                      (re-inspection setting, see dataset survey)
  corrosion_cs   masks: fair / poor / severe corrosion state   (IN-AIR training data: transfer only)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..paths import RUNS


@dataclass
class Model:
    role: str
    name: str
    run: Path
    task: str            # seg | det | cls
    environment: str
    note: str = ""

    @property
    def weights(self) -> Path:
        return self.run / "weights" / "best.pt"

    @property
    def available(self) -> bool:
        return self.weights.is_file()

    def evaluation(self) -> dict | None:
        for f in ("eval_val.json", "eval_val_liaci.json", "eval_val_real.json"):
            p = self.run / f
            if p.is_file():
                return json.loads(p.read_text())
        lovo = self.run / "lovo.json"
        return json.loads(lovo.read_text()) if lovo.is_file() else None

    @property
    def validated(self) -> bool:
        return self.evaluation() is not None

    def headline(self) -> str:
        e = self.evaluation()
        if not e:
            return "not validated"
        if "criteria_mask_map50_95" in e:
            return f"val mask mAP50-95 {e['mask_map50_95']:.3f} (inspection classes {e['criteria_mask_map50_95']:.3f})"
        if "seg" in e:
            return f"val mask mAP50-95 {e['seg']['map50_95']:.3f}, mAP50 {e['seg']['map50']:.3f}"
        if "box" in e:
            return f"val box mAP50-95 {e['box']['map50_95']:.3f}, mAP50 {e['box']['map50']:.3f}"
        if "macro_f1" in e:
            return (f"val accuracy {e['accuracy']:.2f} (majority {e['majority_class_accuracy']:.2f}), macro F1 "
                    f"{e['macro_f1']:.2f}, QWK {e['quadratic_weighted_kappa']}")
        if "pooled" in e:
            p = e["pooled"]
            return f"leave-one-video-out accuracy {p['accuracy']:.2f}, recall {p['recall']:.2f}, precision {p['precision']:.2f}"
        return "validated"


CANDIDATES = [
    Model("liaci_seg", "G1 baseline", RUNS / "phase0" / "G1_baseline", "seg", "underwater-real (LIACi, grouped split)"),
    Model("liaci_seg", "G3b from in-air corrosion", RUNS / "phase0" / "G3b_from_inair_corrosion", "seg",
          "underwater-real, pre-trained on in-air corrosion"),
    Model("crack_seg", "G4a crack (COCO init)", RUNS / "ext" / "G4a_crack_coco", "seg", "underwater-real cracks"),
    Model("crack_seg", "G4b crack (from LIACi)", RUNS / "ext" / "G4b_crack_from_liaci", "seg", "underwater-real cracks"),
    Model("leak_cls", "G5 leak (tank)", RUNS / "ext" / "G5_leak_lovo", "cls", "underwater-tank",
          "trained on tank releases only; not validated on real structures"),
    Model("fouling_cls", "G10 fouling severity", RUNS / "ext" / "G10_fouling_slof", "cls", "underwater-real hull surveys"),
    Model("paint_cls", "G11 paint quality", RUNS / "ext" / "G11_paint_quality", "cls", "underwater-real hull surveys"),
    Model("anode_det", "G12 anode", RUNS / "ext" / "G12_anode_det", "det", "underwater-real (sea) + pool",
          "same buoy in train and test sessions: optimistic for new structures"),
    Model("dent_det", "G13 dent (in-air)", RUNS / "ext" / "G13_dent_det", "det", "in-air car body panels",
          "in-air training data: underwater accuracy unknown (no underwater dent data exists); opt-in only"),
    Model("corrosion_cs", "G6 corrosion states", RUNS / "ext" / "G6_corrosion_states", "seg", "in-air bridge steel",
          "in-air training data: transfer to underwater images unvalidated"),
]


def _score(m: Model) -> float:
    e = m.evaluation() or {}
    if "criteria_mask_map50_95" in e:
        return e["criteria_mask_map50_95"]
    if "seg" in e:
        return e["seg"]["map50_95"]
    if "box" in e:
        return e["box"]["map50_95"]
    if "macro_f1" in e:
        return e["macro_f1"]
    return -1.0


def select(role: str) -> Model | None:
    """The available, validated candidate for a role with the best VALIDATION score."""
    c = [m for m in CANDIDATES if m.role == role and m.available and m.validated]
    if role == "leak_cls":   # leave-one-video-out folds: use the model trained on all videos if present
        full = RUNS / "ext" / "G5_leak_full"
        if (full / "weights" / "best.pt").is_file():
            return Model("leak_cls", "G5 leak (all tank videos)", full, "cls", "underwater-tank",
                         "trained on tank releases only; not validated on real structures")
        return None
    return max(c, key=_score) if c else None


EXTERNAL = [   # integrated external models (docs/CORROSION_MODELS.md); opt-in, EXPERIMENTAL
    {"role": "corrosion_yolo26", "name": "YOLO26-M LIACi (Bulnes Jimenez et al. 2026, CC BY-NC 4.0)",
     "headline": "reproduced their OOF mAP50 0.1665; our test box AP50 0.148 but scene overlap with its training folds",
     "environment": "underwater LIACi (env yolo26_845, Ultralytics 8.4.5)", "flag": "--corrosion-ensemble"},
    {"role": "corrosion_states_vt", "name": "DeepLabV3+ L2 (Bianchi & Hebdon 2022, CC0)",
     "headline": "reproduced F1 88.2 % (published 86.67 %) in air; underwater pixel IoU 0.086 (val)",
     "environment": "IN-AIR bridge steel", "flag": "--corrosion-states"},
]


def registry() -> list[dict]:
    out = []
    for m in CANDIDATES:
        out.append({"role": m.role, "name": m.name, "available": m.available, "validated": m.validated,
                    "headline": m.headline() if m.available else "not trained yet", "environment": m.environment,
                    "note": m.note, "selected": (select(m.role) or Model("", "", Path("."), "", "")).run == m.run})
    from .corrosion_ext import available
    av = available()
    for e in EXTERNAL:
        ok = av["yolo26"] if e["role"] == "corrosion_yolo26" else av["vt_states"]
        out.append({"role": e["role"], "name": e["name"], "available": ok, "validated": False, "headline": e["headline"],
                    "environment": e["environment"], "note": f"experimental, opt-in ({e['flag']})", "selected": False})
    return out
