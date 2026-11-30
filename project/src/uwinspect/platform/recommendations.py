"""Maintenance recommendations: a transparent rule table, (defect, component, severity) -> action.

Every rule states its BASIS. The bases are the documents that define the concepts used (rust grade, coating
breakdown, fouling, cathodic protection, ship survey); the specific thresholds and time frames are PROJECT
RULES chosen for this prototype, not values copied from those documents. Each recommendation therefore
carries the flag "engineer review required" and is decision support only.

Bases referred to:
  ISO 4628-3   Paints and varnishes - evaluation of degradation of coatings - part 3: degree of rusting (Ri)
  ISO 12944    Paints and varnishes - corrosion protection of steel structures by protective paint systems
  IMO 2023     IMO Guidelines for the control and management of ships' biofouling (MEPC.378(80))
  DNV-RP-B401  Cathodic protection design (sacrificial anodes)
  Class survey In-water survey / dry-dock survey practice of classification societies
"""
from __future__ import annotations

from dataclasses import dataclass

from .assessment import Finding


@dataclass(frozen=True)
class Rule:
    defect: str
    component: str          # "*" = any component
    severity: str           # "*" = any severity
    action: str
    timeframe: str
    basis: str


RULES: list[Rule] = [
    # generic structural damage: always a close look first
    Rule("defect", "*", "*", "Close visual inspection by a diver/ROV pass at short range; if damage is confirmed, "
         "notify the classification society and plan repair", "before next voyage", "Class survey"),
    # cracks: never graded by area alone (length and depth matter, and are not measured from one image)
    Rule("crack", "*", "*", "Close visual inspection; measure crack length with a scale reference and check for "
         "growth against earlier inspections; notify the classification society if confirmed in structural "
         "members", "before next voyage", "Class survey"),
    Rule("dent", "*", "*", "Measure dent depth and extent against a straight edge (diver) or by laser profile; "
         "assess against the class society's permanent-set limits", "next in-water survey", "Class survey"),
    # corrosion
    Rule("corrosion", "anode", "*", "Assess anode depletion (remaining anode volume); replace anodes that are "
         "largely consumed", "next dry dock", "DNV-RP-B401"),
    Rule("corrosion", "over_board_valve", "*", "Inspect valve and seating; check wall thickness (UT) around "
         "the opening", "before next voyage", "Class survey"),
    Rule("corrosion", "sea_chest_grating", "*", "Inspect grating fastenings and bars; renew corroded bars",
         "next in-water survey", "Class survey"),
    Rule("corrosion", "propeller", "*", "Inspect blades and hub for pitting / erosion by a specialist",
         "next in-water survey", "Class survey"),
    Rule("corrosion", "*", "Heavy", "Ultrasonic thickness measurement of the affected plating; spot repair "
         "and recoat", "next dry dock (earlier if thickness is below the allowance)", "ISO 4628-3; Class survey"),
    Rule("corrosion", "*", "Moderate", "Record and monitor; spot blast and recoat at next dry dock; check "
         "cathodic protection (anode condition)", "next dry dock", "ISO 4628-3; ISO 12944"),
    Rule("corrosion", "*", "Light", "Record as baseline; re-inspect at the next survey", "next survey", "ISO 4628-3"),
    # coating degradation
    Rule("paint_peel", "*", "Heavy", "Plan coating repair (surface preparation and recoat) of the affected area",
         "next dry dock", "ISO 12944"),
    Rule("paint_peel", "*", "Moderate", "Monitor coating breakdown; include in dry-dock coating specification",
         "next dry dock", "ISO 12944"),
    Rule("paint_peel", "*", "Light", "Record as baseline", "next survey", "ISO 12944"),
    # biofouling
    Rule("marine_growth", "sea_chest_grating", "*", "Clean the sea chest grating; check cooling-water flow",
         "as soon as practical", "IMO 2023"),
    Rule("marine_growth", "propeller", "*", "Propeller polishing / cleaning", "next in-water cleaning", "IMO 2023"),
    Rule("marine_growth", "*", "Heavy", "In-water cleaning with capture of removed material (where permitted); "
         "review anti-fouling coating condition", "as soon as practical", "IMO 2023"),
    Rule("marine_growth", "*", "Moderate", "Plan in-water cleaning; review anti-fouling performance",
         "next in-water cleaning", "IMO 2023"),
    Rule("marine_growth", "*", "Light", "Record (micro-/light fouling)", "next survey", "IMO 2023"),
]
FLAG = "Decision support only - engineer review required."


def recommend(f: Finding) -> dict:
    """First matching rule (rules are ordered from specific to general)."""
    for r in RULES:
        if r.defect == f.defect and r.component in ("*", f.component) and r.severity in ("*", f.severity):
            out = {"action": r.action, "timeframe": r.timeframe, "basis": r.basis, "flag": FLAG}
            if f.verify:
                out["action"] = "Low-confidence detection: confirm on the video before acting. " + out["action"]
            return out
    return {"action": "Record and review", "timeframe": "next survey", "basis": "project rule", "flag": FLAG}
