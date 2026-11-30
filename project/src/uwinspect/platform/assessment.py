"""Component-aware assessment: which component a finding is on, how severe it is, how urgent.

Input per image: the predicted (or expert) instance masks, each (class, mask, confidence).
Output per FINDING (an instance of an inspection class: corrosion, paint_peel, marine_growth, defect):
  component     the LIACi component class (anode, propeller, sea_chest_grating, over_board_valve, bilge_keel,
                ship_hull) that overlaps the finding most, after dilating the finding by DILATE px so that
                defects on a component's edge still count; "unassigned" if nothing overlaps
  area_pct      finding area / inspected surface (hull UNION all masks, as in detection/findings.py)
  component_pct finding area / area of the component it is on (how much of that component is affected)
  severity      Light / Moderate / Heavy from component_pct when a component is known, else from area_pct
  risk score    consequence(defect type) x criticality(component) x severity weight (1..3) -> 1..27
  priority      P1 (>= 18), P2 (>= 8), P3; findings with confidence < LOW_CONF are flagged "verify"
Per COMPONENT per image: a visual condition state CS1..CS4 (by analogy with the AASHTO/BIRM condition
states used in the Virginia Tech corrosion dataset): CS1 no finding, CS2 only Light, CS3 any Moderate,
CS4 any Heavy or any generic 'defect'.

IMPORTANT for the thesis: every threshold and weight here is a transparent PROJECT RULE for decision
support, not a validated engineering standard; outputs are image-based (pixels, not calibrated m^2) and
must be reviewed by a qualified inspector. Agreement with expert-mask-based assessments is measured by
validate() and reported; no structural-integrity or fitness-for-service claim is made.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

DEFECTS = ("corrosion", "paint_peel", "marine_growth", "defect", "crack", "dent")
COMPONENTS = ("over_board_valve", "sea_chest_grating", "propeller", "anode", "bilge_keel", "ship_hull")
DEFECT_CONSEQUENCE = {"defect": 3, "crack": 3, "dent": 3, "corrosion": 3, "paint_peel": 2, "marine_growth": 1}
COMPONENT_CRITICALITY = {   # consequence if this component fails / is impaired
    "over_board_valve": 3,     # hull opening: watertight integrity
    "sea_chest_grating": 3,    # cooling-water intake: blockage or loss of grating
    "propeller": 3,            # propulsion
    "ship_hull": 2,            # plating: local, usually redundant
    "bilge_keel": 2,           # welded appendage: cracks can propagate into the shell
    "anode": 1,                # sacrificial: its own corrosion is expected (checked as depletion instead)
    "unassigned": 2,
}
# special cases where the general product is misleading
OVERRIDES = {("marine_growth", "sea_chest_grating"): 3}   # fouling on an intake grating restricts flow
SEVERITY_WEIGHT = {"Light": 1, "Moderate": 2, "Heavy": 3}
SEV_BANDS_PCT = (1.0, 5.0)          # area share: < 1 % Light, 1-5 % Moderate, > 5 % Heavy (of the surface)
SEV_BANDS_COMPONENT_PCT = (5.0, 25.0)   # share of the component affected
PRIORITY_BANDS = (18, 8)
LOW_CONF = 0.5
DILATE = 7


@dataclass
class Finding:
    image: str
    index: int
    defect: str
    confidence: float
    area_px: int
    area_pct: float
    component: str
    component_pct: float | None
    severity: str
    risk_score: int
    priority: str
    verify: bool
    bbox: tuple[int, int, int, int]

    def row(self) -> dict:
        d = asdict(self)
        d["bbox"] = ",".join(map(str, d["bbox"]))
        return d


def severity_from(pct: float, bands: tuple[float, float]) -> str:
    return "Light" if pct < bands[0] else ("Moderate" if pct <= bands[1] else "Heavy")


def risk(defect: str, component: str, severity: str) -> tuple[int, str]:
    c = OVERRIDES.get((defect, component), COMPONENT_CRITICALITY.get(component, 2))
    score = DEFECT_CONSEQUENCE[defect] * c * SEVERITY_WEIGHT[severity]
    pr = "P1" if score >= PRIORITY_BANDS[0] else ("P2" if score >= PRIORITY_BANDS[1] else "P3")
    return score, pr


def _bbox(m: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, 0, 0)


def assess_image(image: str, masks: list[tuple[str, np.ndarray, float]]) -> dict:
    """masks: (class name, boolean HxW mask, confidence). Returns findings and per-component condition."""
    if not masks:
        return {"image": image, "findings": [], "components": {}, "surface_px": 0}
    shape = masks[0][1].shape
    surface = np.zeros(shape, bool)
    comp_masks: dict[str, np.ndarray] = {}
    for cls, m, _ in masks:
        surface |= m
        if cls in COMPONENTS:
            comp_masks[cls] = comp_masks.get(cls, np.zeros(shape, bool)) | m
    hull = comp_masks.get("ship_hull", np.zeros(shape, bool))
    ref = float(surface.sum()) if hull.sum() >= 0.05 * hull.size else float(hull.size)
    kernel = np.ones((2 * DILATE + 1, 2 * DILATE + 1), np.uint8)
    findings = []
    for i, (cls, m, conf) in enumerate(masks):
        if cls not in DEFECTS or not m.any():
            continue
        grown = cv2.dilate(m.astype(np.uint8), kernel) > 0
        # a specific component (valve, grating, ...) wins over the hull plating it sits on
        overlap = {c: int((grown & cm).sum()) for c, cm in comp_masks.items()}
        specific = {c: v for c, v in overlap.items() if v and c != "ship_hull"}
        if specific:
            best = max(specific, key=specific.get)
        elif overlap.get("ship_hull"):
            best = "ship_hull"
        else:
            best = "unassigned"
        area = int(m.sum())
        area_pct = 100.0 * area / ref
        comp_pct = None
        if best != "unassigned":
            comp_area = float((comp_masks[best] | m).sum())   # union: finding may extend past the outline
            comp_pct = 100.0 * area / comp_area
            sev = severity_from(comp_pct, SEV_BANDS_COMPONENT_PCT) if best != "ship_hull" \
                else severity_from(area_pct, SEV_BANDS_PCT)
        else:
            sev = severity_from(area_pct, SEV_BANDS_PCT)
        score, pr = risk(cls, best, sev)
        findings.append(Finding(image, i, cls, round(float(conf), 3), area, round(area_pct, 3), best,
                                None if comp_pct is None else round(comp_pct, 2), sev, score, pr,
                                bool(conf < LOW_CONF), _bbox(m)))
    components = {}
    for comp in set(comp_masks) | {f.component for f in findings}:
        fs = [f for f in findings if f.component == comp]
        if not fs:
            cs = "CS1"
        elif any(f.severity == "Heavy" or f.defect in ("defect", "crack", "dent") for f in fs):
            cs = "CS4"
        elif any(f.severity == "Moderate" for f in fs):
            cs = "CS3"
        else:
            cs = "CS2"
        components[comp] = {"condition_state": cs, "findings": len(fs),
                            "affected_pct": round(sum(f.component_pct or f.area_pct for f in fs), 2)}
    return {"image": image, "findings": findings, "components": components, "surface_px": int(surface.sum())}


def match(pred: list[Finding], pmasks: dict[int, np.ndarray], gt: list[Finding], gmasks: dict[int, np.ndarray],
          iou_min: float = 0.5) -> list[tuple[Finding, Finding]]:
    """Greedy one-to-one matching of predicted and expert findings of the same defect class by mask IoU."""
    pairs, used = [], set()
    cand = []
    for p in pred:
        for g in gt:
            if p.defect != g.defect:
                continue
            a, b = pmasks[p.index], gmasks[g.index]
            inter = int((a & b).sum())
            if inter:
                cand.append((inter / int((a | b).sum()), p, g))
    for iou, p, g in sorted(cand, key=lambda t: -t[0]):
        if iou < iou_min:
            break
        if p.index in used or ("g", g.index) in used:
            continue
        used.add(p.index)
        used.add(("g", g.index))
        pairs.append((p, g))
    return pairs


def agreement(pairs: list[tuple[Finding, Finding]], attr: str, labels: list[str]) -> dict:
    """Confusion matrix and Cohen's kappa between model and expert-mask assessments of matched findings."""
    k = len(labels)
    cm = np.zeros((k, k), int)
    for p, g in pairs:
        cm[labels.index(getattr(g, attr)), labels.index(getattr(p, attr))] += 1
    n = cm.sum()
    if n == 0:
        return {"n": 0, "labels": labels, "matrix": cm.tolist(), "accuracy": None, "kappa": None}
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n ** 2
    return {"n": int(n), "labels": labels, "matrix": cm.tolist(), "accuracy": float(po),
            "kappa": float((po - pe) / (1 - pe)) if pe < 1 else 1.0}
