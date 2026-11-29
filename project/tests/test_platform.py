"""Platform layer: component-aware assessment, recommendations, database round trip, PDF report."""
from __future__ import annotations

import json

import numpy as np
import pytest

from uwinspect.platform import assessment as A
from uwinspect.platform import db as DB
from uwinspect.platform.recommendations import RULES, recommend


def box(shape, y0, y1, x0, x1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


S = (200, 200)


def test_specific_component_wins_over_hull_and_component_share_sets_severity():
    hull = box(S, 0, 200, 0, 200)
    valve = box(S, 50, 100, 50, 100)                    # 2 500 px
    rust = box(S, 60, 80, 60, 80)                       # 400 px = 16 % of the valve -> Moderate (5-25 %)
    r = A.assess_image("x", [("ship_hull", hull, 1.0), ("over_board_valve", valve, 1.0), ("corrosion", rust, 0.9)])
    f = r["findings"][0]
    assert f.component == "over_board_valve"
    assert f.severity == "Moderate"
    assert f.risk_score == 3 * 3 * 2 and f.priority == "P1"     # 18 -> P1
    assert r["components"]["over_board_valve"]["condition_state"] == "CS3"
    assert r["components"]["ship_hull"]["condition_state"] == "CS1"


def test_hull_plating_uses_surface_share_and_anode_corrosion_is_low_risk():
    hull = box(S, 0, 200, 0, 200)
    anode = box(S, 0, 40, 0, 40)
    small = box(S, 150, 160, 150, 160)                  # 100 px of 40 000 = 0.25 % -> Light
    on_anode = box(S, 0, 30, 0, 30)                     # 900/1600 = 56 % of anode -> Heavy
    r = A.assess_image("x", [("ship_hull", hull, 1.0), ("anode", anode, 1.0),
                             ("paint_peel", small, 0.8), ("corrosion", on_anode, 0.3)])
    plate, ano = r["findings"]
    assert plate.component == "ship_hull" and plate.severity == "Light" and plate.priority == "P3"
    assert ano.component == "anode" and ano.severity == "Heavy" and ano.verify
    assert ano.risk_score == 3 * 1 * 3 and ano.priority == "P2"   # anode criticality 1
    assert "depletion" in recommend(ano)["action"] and recommend(ano)["action"].startswith("Low-confidence")


def test_override_fouling_on_sea_chest_and_unassigned():
    grating = box(S, 0, 50, 0, 50)
    growth = box(S, 0, 10, 0, 10)
    far = box(S, 150, 190, 150, 190)
    r = A.assess_image("x", [("sea_chest_grating", grating, 1.0), ("marine_growth", growth, 0.9),
                             ("defect", far, 0.9)])
    g, d = r["findings"]
    assert g.component == "sea_chest_grating" and g.risk_score == 1 * 3 * 1
    assert "sea chest" in recommend(g)["action"]
    assert d.component == "unassigned" and r["components"]["unassigned"]["condition_state"] == "CS4"


def test_every_defect_has_a_fallback_rule():
    for d in A.DEFECTS:
        for sev in ("Light", "Moderate", "Heavy"):
            f = A.Finding("x", 0, d, 0.9, 1, 1.0, "ship_hull", None, sev, 1, "P3", False, (0, 0, 1, 1))
            assert recommend(f)["basis"] != "project rule"
    assert all(r.basis for r in RULES)


def test_agreement_kappa():
    mk = lambda i, sev: A.Finding("x", i, "corrosion", 1, 1, 1, "ship_hull", None, sev, 1, "P3", False, (0, 0, 1, 1))
    pairs = [(mk(0, "Light"), mk(0, "Light")), (mk(1, "Heavy"), mk(1, "Heavy")), (mk(2, "Light"), mk(2, "Heavy"))]
    a = A.agreement(pairs, "severity", ["Light", "Moderate", "Heavy"])
    assert a["n"] == 3 and abs(a["accuracy"] - 2 / 3) < 1e-9 and a["kappa"] is not None


def test_database_round_trip(tmp_path):
    img = tmp_path / "f.jpg"
    img.write_bytes(b"not really a jpeg")
    hull = box(S, 0, 200, 0, 200)
    res = A.assess_image("f.jpg", [("ship_hull", hull, 1.0), ("corrosion", box(S, 0, 50, 0, 50), 0.9),
                                   ("marine_growth", box(S, 100, 110, 100, 110), 0.7)])
    con = DB.connect(tmp_path / "t.sqlite")
    aid = DB.asset(con, "hull A")
    assert DB.asset(con, "hull A") == aid                       # idempotent
    i1 = DB.inspection(con, aid, "2026-01-01", "test", "expert", "grouped")
    m1 = DB.media(con, i1, img)
    ids = DB.add_assessment(con, i1, m1, res)
    con.commit()
    wl = DB.worklist(con, i1)
    assert [r["id"] for r in wl] and set(ids) == {r["id"] for r in wl}
    assert wl[0]["priority"] <= wl[-1]["priority"]
    assert all(r["action"] and r["flag"] for r in wl)
    assert wl[0]["media_sha256"] == DB.sha256(img)
    s = DB.summary(con, i1)
    assert s["by_defect"] == {"corrosion": 1, "marine_growth": 1} and s["potentially_optimistic"] == 0
    # second inspection of the same asset: historical comparison
    i2 = DB.inspection(con, aid, "2027-01-01", "test", "R1", "official")
    DB.add_assessment(con, i2, DB.media(con, i2, img), {"findings": res["findings"][:1], "components": {}})
    ch = {(c["component"], c["defect"]): c["change"] for c in DB.compare(con, i1, i2)}
    assert ch[("ship_hull", "marine_growth")] == -1 and ch[("ship_hull", "corrosion")] == 0
    assert DB.summary(con, i2)["potentially_optimistic"] == 1
    assert json.loads(DB.export_json(con, i1))["summary"]["id"] == i1
    # cascade delete keeps the database consistent
    con.execute("DELETE FROM inspection WHERE id=?", (i1,))
    assert con.execute("SELECT COUNT(*) FROM recommendation r JOIN finding f ON f.id=r.finding_id "
                       "WHERE f.inspection_id=?", (i1,)).fetchone()[0] == 0


def test_pdf_report(tmp_path):
    from uwinspect.platform import report_pdf
    try:
        report_pdf.browser()
    except RuntimeError:
        pytest.skip("no Chrome/Edge to print PDF")
    import cv2
    img = tmp_path / "f.jpg"
    cv2.imwrite(str(img), np.full((200, 200, 3), 90, np.uint8))
    res = A.assess_image("f.jpg", [("ship_hull", box(S, 0, 200, 0, 200), 1.0), ("defect", box(S, 0, 50, 0, 50), 0.9)])
    con = DB.connect(tmp_path / "t.sqlite")
    iid = DB.inspection(con, DB.asset(con, "h"), "2026-01-01", "test", "expert", "grouped")
    DB.add_assessment(con, iid, DB.media(con, iid, img), res)
    con.commit()
    pdf = report_pdf.build(iid, tmp_path / "t.sqlite")
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert DB.connect(tmp_path / "t.sqlite").execute("SELECT COUNT(*) FROM report").fetchone()[0] == 1
