"""Defect localisation on a 3D model: lifting 2D findings to 3D points and merging views."""
from types import SimpleNamespace as NS

import numpy as np

from uwinspect.recon.localize import localize


def _p2d(xy, pid):
    return NS(xy=np.array(xy, float), point3D_id=pid, has_point3D=lambda: pid >= 0)


def _rec():
    pts = {i: NS(xyz=np.array([i * 0.1, 0.0, 5.0])) for i in range(20)}
    # view A sees points 0-9 at x = 10*i, view B sees the same points shifted by 50 px, view C sees 10-19
    a = NS(name="a.jpg", has_pose=True, projection_center=lambda: np.zeros(3),
           points2D=[_p2d((10 * i + 5, 50), i) for i in range(10)])
    b = NS(name="b.jpg", has_pose=True, projection_center=lambda: np.array([0.5, 0, 0]),
           points2D=[_p2d((10 * i + 55, 50), i) for i in range(10)])
    c = NS(name="c.jpg", has_pose=True, projection_center=lambda: np.array([1.0, 0, 0]),
           points2D=[_p2d((10 * (i - 10) + 5, 50), i) for i in range(10, 20)])
    return NS(images={1: a, 2: b, 3: c}, points3D=pts)


def _mask(x0, x1):
    m = np.zeros((100, 200), bool)
    m[40:60, x0:x1] = True
    return m


def test_same_defect_in_two_views_is_one_physical_defect():
    masks = {"a.jpg": [("corrosion", _mask(0, 60), 0.9)],          # points 0-5
             "b.jpg": [("corrosion", _mask(50, 110), 0.8)],        # points 0-5 again
             "c.jpg": [("corrosion", _mask(0, 40), 0.7), ("marine_growth", _mask(50, 100), 0.6)]}   # 10-13; 15-19
    r = localize(_rec(), masks)
    assert r["findings_2d"] == 4 and r["physical_defects"] == 3 and r["seen_in_several_views"] == 1
    d = r["defects"][0]
    assert d["class"] == "corrosion" and d["views"] == 2 and d["points"] == 6
    assert d["view_consistency"] is not None and d["view_consistency"] < 0.01
    assert r["per_class"]["marine_growth"] == 1


def test_different_classes_are_not_merged():
    masks = {"a.jpg": [("corrosion", _mask(0, 60), 0.9)], "b.jpg": [("paint_peel", _mask(50, 110), 0.9)]}
    assert localize(_rec(), masks)["physical_defects"] == 2
