"""Sensitivity of the priority rule to its thresholds (the rule is a project choice, so show how much it matters).

    python -m uwinspect.platform.sensitivity --inspection 1

For each stored finding, severity and priority are recomputed with the severity bands and the priority bands
scaled by 0.8 and 1.2 (one at a time and together). Reported: share of findings whose priority changes and
the P1/P2/P3 counts per variant.
"""
from __future__ import annotations

import argparse
import itertools
import json

from . import assessment as A
from . import db as DB


def recompute(rows, sev_scale=1.0, pri_scale=1.0):
    out = []
    for r in rows:
        if r["component"] not in ("ship_hull", "unassigned") and r["component_pct"] is not None:
            b = tuple(x * sev_scale for x in A.SEV_BANDS_COMPONENT_PCT)
            sev = A.severity_from(r["component_pct"], b)
        else:
            sev = A.severity_from(r["area_pct"], tuple(x * sev_scale for x in A.SEV_BANDS_PCT))
        c = A.OVERRIDES.get((r["defect"], r["component"]), A.COMPONENT_CRITICALITY.get(r["component"], 2))
        score = A.DEFECT_CONSEQUENCE[r["defect"]] * c * A.SEVERITY_WEIGHT[sev]
        p1, p2 = (x * pri_scale for x in A.PRIORITY_BANDS)
        out.append("P1" if score >= p1 else ("P2" if score >= p2 else "P3"))
    return out


def run(inspection_id: int, db_path=DB.DEFAULT_DB) -> dict:
    con = DB.connect(db_path)
    rows = [dict(r) for r in con.execute("SELECT * FROM finding WHERE inspection_id=?", (inspection_id,))]
    base = recompute(rows)
    res = {"inspection": inspection_id, "findings": len(rows), "variants": []}
    for s, p in itertools.product((0.8, 1.0, 1.2), repeat=2):
        v = recompute(rows, s, p)
        res["variants"].append({"severity_bands_x": s, "priority_bands_x": p,
                                "changed_share": sum(a != b for a, b in zip(base, v)) / max(1, len(v)),
                                "counts": {k: v.count(k) for k in ("P1", "P2", "P3")}})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspection", type=int, required=True)
    print(json.dumps(run(ap.parse_args().inspection), indent=1))
