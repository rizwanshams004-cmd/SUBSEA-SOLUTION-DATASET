"""How far do the model-based assessments agree with the same rules applied to the experts' masks?

    uwinspect assess-validate --model <best.pt> --split val        (CPU; grouped LIACi split)

For every image, the assessment rules (assessment.py) run twice: on the model's masks and on the expert
masks. Predicted and expert findings of the same defect class are matched one-to-one by mask IoU >= 0.5.
Reported, per defect class and overall:
  detection   matched / expert findings (recall at IoU 0.5) and matched / predicted findings (precision)
  component   agreement of the assigned component on matched findings
  severity    confusion matrix, accuracy and Cohen's kappa on matched findings
  priority    confusion matrix, accuracy and kappa on matched findings
  condition   per (image, component) condition state CS1..CS4: exact agreement and within one state
This measures the agreement of the AUTOMATED rule pipeline with an expert-mask reference, i.e. how much the
detector's errors change the report. It does not validate the rules themselves against engineering judgement.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import assessment as A
from .run import ModelMasks, expert_masks, liaci_images

SEV = ["Light", "Moderate", "Heavy"]
PRI = ["P1", "P2", "P3"]
CS = ["CS1", "CS2", "CS3", "CS4"]


def validate(model: Path, split: str = "val", scheme: str = "grouped", out: Path | None = None, progress=print) -> dict:
    imgs, lab = liaci_images(split, scheme)
    get = ModelMasks(Path(model))
    pairs, n_pred, n_gt = [], {d: 0 for d in A.DEFECTS}, {d: 0 for d in A.DEFECTS}
    n_match = {d: 0 for d in A.DEFECTS}
    cond = []
    for k, p in enumerate(imgs):
        img = cv2.imread(str(p))
        pm, gm = get(img), expert_masks(lab(p), img.shape[:2])
        rp, rg = A.assess_image(p.name, pm), A.assess_image(p.name, gm)
        for f in rp["findings"]:
            n_pred[f.defect] += 1
        for f in rg["findings"]:
            n_gt[f.defect] += 1
        mp = {f.index: pm[f.index][1] for f in rp["findings"]}
        mg = {f.index: gm[f.index][1] for f in rg["findings"]}
        pr = A.match(rp["findings"], mp, rg["findings"], mg)
        for a, b in pr:
            n_match[a.defect] += 1
        pairs += pr
        for comp in set(rp["components"]) | set(rg["components"]):
            if comp == "unassigned":
                continue
            cp = rp["components"].get(comp, {}).get("condition_state", "CS1")
            cg = rg["components"].get(comp, {}).get("condition_state", "CS1")
            cond.append((cg, cp))
        if (k + 1) % 40 == 0:
            progress(f"  {k + 1}/{len(imgs)} images")
    res = {"model": str(model), "split": f"{scheme}/{split}", "images": len(imgs), "iou_match": 0.5,
           "per_defect": {}, "overall": {}}
    for d in A.DEFECTS:
        sub = [(a, b) for a, b in pairs if a.defect == d]
        res["per_defect"][d] = {
            "expert_findings": n_gt[d], "predicted_findings": n_pred[d], "matched": n_match[d],
            "recall_iou50": n_match[d] / n_gt[d] if n_gt[d] else None,
            "precision_iou50": n_match[d] / n_pred[d] if n_pred[d] else None,
            "component_agreement": float(np.mean([a.component == b.component for a, b in sub])) if sub else None,
            "severity": A.agreement(sub, "severity", SEV), "priority": A.agreement(sub, "priority", PRI)}
    res["overall"] = {
        "matched": len(pairs),
        "component_agreement": float(np.mean([a.component == b.component for a, b in pairs])) if pairs else None,
        "severity": A.agreement(pairs, "severity", SEV), "priority": A.agreement(pairs, "priority", PRI)}
    if cond:
        cm = np.zeros((4, 4), int)
        for g, p in cond:
            cm[CS.index(g), CS.index(p)] += 1
        res["condition_state"] = {"pairs": len(cond), "labels": CS, "matrix": cm.tolist(),
                                  "exact": float(np.trace(cm) / cm.sum()),
                                  "within_one": float(sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) <= 1) / cm.sum())}
    if out:
        Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
