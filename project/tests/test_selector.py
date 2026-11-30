"""The approach's selective rule: condition -> candidate order -> safety checks -> choice."""
import cv2
import numpy as np

from uwinspect.config import PipelineConfig
from uwinspect.enhance.branches import Branch
from uwinspect.enhance.selector import PREFERENCE, image_condition, select_for_image


def _scene(cast=(1.0, 1.0, 1.0), contrast=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = cv2.resize(rng.random((48, 64)).astype(np.float32), (640, 480), interpolation=cv2.INTER_CUBIC)
    t = 0.75 * (t - t.min()) / (t.max() - t.min()) + 0.25 * rng.random((480, 640)).astype(np.float32)
    t = (t - 0.5) * contrast + 0.5
    return (np.clip(np.dstack([t, t, t]) * np.array(cast, np.float32), 0, 1) * 255).astype(np.uint8)


class _Fake(Branch):
    def __init__(self, name, fn):
        super().__init__(None)
        self.name, self.fn = name, fn

    def enhance_image(self, img):
        return self.fn(img)


def test_clear_image_is_left_untouched():
    cfg = PipelineConfig()
    img = _scene()
    cond = image_condition(img, cfg)
    assert cond["condition"] == "clear" and cond["hint"] == "original"
    out, d = select_for_image(img, {"conservative": _Fake("conservative", lambda x: 255 - x)}, cfg)
    assert d["selected"] == "original" and out is img


def test_cast_image_goes_to_conservative_and_unsafe_branch_is_rejected():
    cfg = PipelineConfig()
    img = _scene(cast=(0.95, 0.9, 0.45), contrast=0.6)
    cond = image_condition(img, cfg)
    assert cond["hint"] in ("conservative", "uvenet")
    destroy = _Fake("conservative", lambda x: cv2.GaussianBlur(x, (0, 0), 8))      # texture destroyed
    gentle = _Fake("conservative_fusion", lambda x: np.clip(x.astype(int) + 10, 0, 255).astype(np.uint8))
    out, d = select_for_image(img, {"conservative": destroy, "conservative_fusion": gentle}, cfg)
    if cond["hint"] == "conservative":           # rule v2: uvenet_s (absent here) -> fusion -> conservative
        assert d["trace"][0].startswith("uvenet_s: not available")
        assert d["selected"] == "conservative_fusion"


def test_nothing_passes_falls_back_to_original_with_review_flag():
    cfg = PipelineConfig()
    img = _scene(cast=(0.95, 0.9, 0.45), contrast=0.6)
    bad = {n: _Fake(n, lambda x: cv2.GaussianBlur(x, (0, 0), 8)) for n in
           ("conservative", "conservative_fusion", "uvenet", "uvenet_s", "undive")}
    out, d = select_for_image(img, bad, cfg)
    assert d["selected"] == "original" and d["needs_human_review"]
    assert out is img


def test_rule_matches_approach_table():
    assert PREFERENCE["original"] == ["original"]
    # rule v2 (validated on LSUI validation, docs/RESULTS_SELECTIVE_RULE.md): moderate images try UVE-Net-s first
    assert PREFERENCE["conservative"][0] == "uvenet_s" and PREFERENCE["conservative"][-1] == "original"
    assert PREFERENCE["uvenet"][0] == "uvenet" and PREFERENCE["uvenet"][-1] == "original"
