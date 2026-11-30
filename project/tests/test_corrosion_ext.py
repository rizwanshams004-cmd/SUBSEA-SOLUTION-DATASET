"""External corrosion integration: box fusion with G1 masks, condition-state lookup (no external weights needed)."""
import numpy as np
import pytest

pytest.importorskip("ensemble_boxes")
from uwinspect.platform import corrosion_ext as CX  # noqa: E402


def _mask(y0, y1, x0, x1, shape=(200, 300)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_fusion_keeps_g1_masks_and_adds_only_uncovered_boxes():
    g1 = [("corrosion", _mask(20, 60, 20, 80), 0.8), ("ship_hull", _mask(0, 200, 0, 300), 0.9)]
    y26 = {"boxes": [[22, 21, 78, 59], [200, 120, 260, 180]], "scores": [0.7, 0.9]}   # one agrees with G1, one new
    out = CX.fuse(g1, y26, (200, 300))
    assert out[:2] == g1                                   # G1 masks untouched
    extra = out[2:]
    assert len(extra) == 1 and extra[0][0] == "corrosion"
    ys, xs = np.nonzero(extra[0][1])
    assert 195 <= xs.min() <= 205 and 115 <= ys.min() <= 125 and extra[0][2] >= CX.WBF_THR


def test_fusion_without_any_detection_is_a_no_op():
    g1 = [("ship_hull", _mask(0, 200, 0, 300), 0.9)]
    assert CX.fuse(g1, {"boxes": [], "scores": []}, (200, 300)) == g1


def test_dominant_state_needs_enough_pixels():
    vt = CX.VTStates.__new__(CX.VTStates)                  # no weights: test the lookup only
    smap = np.zeros((50, 50), np.uint8)
    smap[:10, :10] = 2
    smap[10:12, :10] = 3
    assert vt.dominant(smap, _mask(0, 12, 0, 10, (50, 50))) == "poor"
    assert vt.dominant(smap, _mask(40, 42, 40, 42, (50, 50))) is None
