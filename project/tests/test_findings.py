"""Findings rule: severity bands, priority, ISO 4628-3 Ri bands, reference-area choice."""
import numpy as np

from uwinspect.detection.findings import grade_image, priority, ri_grade, severity


def test_severity_bands():
    assert severity(0.5) == "Light" and severity(1.0) == "Moderate"
    assert severity(5.0) == "Moderate" and severity(5.01) == "Heavy"


def test_priority_combines_consequence_and_severity():
    assert priority("corrosion", "Heavy") == "P1"      # 3 x 3 = 9
    assert priority("corrosion", "Moderate") == "P1"   # 3 x 2 = 6
    assert priority("paint_peel", "Moderate") == "P2"  # 2 x 2 = 4
    assert priority("marine_growth", "Heavy") == "P2"  # 1 x 3 = 3
    assert priority("marine_growth", "Light") == "P3"  # 1 x 1 = 1


def test_ri_bands_follow_iso_4628_3_areas():
    assert ri_grade(0.0) == "Ri0"
    assert ri_grade(0.05) == "Ri1" and ri_grade(0.06) == "Ri2"
    assert ri_grade(0.5) == "Ri2" and ri_grade(1.0) == "Ri3"
    assert ri_grade(8.0) == "Ri4" and ri_grade(9.0) == "Ri5"


def test_rust_measured_against_hull_when_hull_is_visible():
    shape = (100, 100)
    hull = np.zeros(shape, bool)
    hull[:50] = True                      # hull = half the image
    rust = np.zeros(shape, bool)
    rust[:5, :10] = True                  # 50 px
    g = grade_image([("ship_hull", hull), ("corrosion", rust)], shape)
    assert g["reference"] == "hull" and abs(g["rust_pct"] - 1.0) < 1e-9 and g["ri"] == "Ri3"
    g2 = grade_image([("corrosion", rust)], shape)   # no hull -> whole image
    assert g2["reference"] == "image" and abs(g2["rust_pct"] - 0.5) < 1e-9


def test_finding_outside_hull_never_exceeds_100_percent():
    shape = (100, 100)
    hull = np.zeros(shape, bool)
    hull[:10] = True                      # small hull: 1000 px (10 % of image)
    rust = np.zeros(shape, bool)
    rust[5:60] = True                     # rust mostly OUTSIDE the hull outline: 5500 px
    g = grade_image([("ship_hull", hull), ("corrosion", rust)], shape)
    assert g["reference"] == "hull" and g["rust_pct"] <= 100.0
    assert abs(g["ref_area"] - 6000) < 1e-9   # hull union rust
