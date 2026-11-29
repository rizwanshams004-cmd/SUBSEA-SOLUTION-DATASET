"""Stage C: enhancement branches, safety checks and selection."""
import cv2
import numpy as np
import pytest

from uwinspect.config import EnhanceConfig, PipelineConfig, SafetyConfig, SegmentationConfig
from uwinspect.enhance import checks as chk
from uwinspect.enhance.branches import FusionBranch, clahe_luminance, fuse
from uwinspect.enhance.colour import (apply_gains, channel_means_linear, greyworld_gains,
                                      linear_to_srgb, smooth_gains, srgb_to_linear)
from uwinspect.provenance import read_json
from uwinspect.quality.segmentation import find_hard_cuts
from uwinspect.quality.temporal import ssim_structure
from uwinspect.stage_a_ingest import ingest
from uwinspect.stage_b_quality import analyze
from uwinspect.stage_c_enhance import enhance
from uwinspect.synthetic import make_synthetic_video


def _scene(seed=0, cast=(0.9, 1.0, 0.35)):
    rng = np.random.default_rng(seed)
    t = cv2.resize(rng.random((30, 40)).astype(np.float32), (320, 240), interpolation=cv2.INTER_CUBIC)
    t = 0.3 + 0.5 * (t - t.min()) / (t.max() - t.min())
    img = np.dstack([t, t, t]) * np.array(cast, np.float32)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 101)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-9)


def test_greyworld_neutralises_cast_and_keeps_luminance():
    img = _scene(cast=(0.9, 1.0, 0.6))  # moderate cast: correctable within the 2x gain cap
    m = channel_means_linear(img, 5)
    g, notes = greyworld_gains(m, EnhanceConfig())
    out_m = channel_means_linear(apply_gains(img, g), 5)
    assert np.ptp(out_m) < 0.35 * np.ptp(m)            # channels much closer to grey
    luma = np.array([0.0722, 0.7152, 0.2126])
    assert luma @ out_m == pytest.approx(luma @ m, rel=0.08)


def test_red_gain_is_capped_when_red_missing():
    img = _scene(cast=(0.9, 0.8, 0.02))                 # almost no red
    g, notes = greyworld_gains(channel_means_linear(img, 5), EnhanceConfig())
    assert g[2] <= EnhanceConfig().red_unreliable_max_gain + 1e-9
    assert any("red channel unreliable" in n for n in notes)


def test_gain_smoothing_removes_jitter_but_follows_trend():
    rng = np.random.default_rng(0)
    n, fps = 300, 30
    trend = np.linspace(1.0, 1.5, n)
    raw = np.stack([trend * np.exp(rng.normal(0, 0.05, n))] * 3, axis=1)
    sm = smooth_gains(raw, fps, 1.0)
    assert np.std(np.diff(np.log(sm[:, 0]))) < 0.1 * np.std(np.diff(np.log(raw[:, 0])))
    assert abs(sm[150, 0] - trend[150]) < 0.03


def test_clahe_changes_luminance_not_hue():
    img = _scene()
    out = clahe_luminance(img, 2.0, 8, 1.0)
    lab_i = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab_o = cv2.cvtColor(out.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    hue = lambda lab: np.degrees(np.arctan2(lab[..., 2].mean(), lab[..., 1].mean()))  # noqa: E731
    assert abs(hue(lab_i) - hue(lab_o)) < 3.0
    assert lab_o[..., 0].std() > lab_i[..., 0].std()     # contrast increased


def test_clahe_no_new_clipping_on_deep_blue_scene():
    """Regression: Lab-L CLAHE clipped ~30 % of the red channel on a deep-blue wreck."""
    img = _scene(seed=4, cast=(1.0, 0.75, 0.12))
    out = clahe_luminance(img, 2.0, 8, 1.0)
    # the original bug: the dim red channel forced to 0
    assert (out[..., 2] <= 1).mean() - (img[..., 2] <= 1).mean() < 0.005
    # highlights: compressed by the shoulder, bounded (this scene is extreme: blue ~190/255)
    assert max(0.0, chk.clipped_fraction(out) - chk.clipped_fraction(img)) < 0.05
    lab = lambda x: cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)  # noqa: E731
    assert lab(out)[..., 0].std() > lab(img)[..., 0].std()


def test_clahe_contrast_limit_matches_8bit_definition():
    """Regression: 16-bit CLAHE silently removed the contrast limit."""
    img = _scene()
    gentle = clahe_luminance(img, 1.0, 8, 1.0)
    strong = clahe_luminance(img, 4.0, 8, 1.0)
    std = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).std()  # noqa: E731
    assert std(img) < std(gentle) < std(strong)


def test_fusion_of_identical_inputs_is_identity():
    img = _scene().astype(np.float32) / 255
    w = np.ones(img.shape[:2], np.float32)
    assert np.allclose(fuse([img, img], [w, w], 5), img, atol=1e-4)


def test_gain_cap_limits_correction_of_severe_cast():
    """Safety by design: a 30x weaker red channel is NOT fully corrected."""
    img = _scene(cast=(0.9, 1.0, 0.35))
    g, notes = greyworld_gains(channel_means_linear(img, 5), EnhanceConfig())
    assert g.max() <= EnhanceConfig().wb_max_gain + 1e-9
    assert "gain clamped to safety limits" in notes


def test_structure_check_detects_destroyed_texture_not_brightness():
    rng = np.random.default_rng(5)
    fine = (rng.random((240, 320)) * 120 + 60).astype(np.uint8)
    img = cv2.merge([fine, fine, fine])
    brighter = np.clip(img.astype(int) * 1.3 + 10, 0, 255).astype(np.uint8)
    smeared = cv2.GaussianBlur(img, (0, 0), 6)
    assert chk.structure_similarity(img, brighter) > 0.95
    assert chk.structure_similarity(img, smeared) < chk.structure_similarity(img, brighter) - 0.1


def test_edge_recall_drops_when_crack_removed():
    img = np.full((200, 300, 3), 140, np.uint8)
    cv2.line(img, (20, 100), (280, 120), (40, 40, 40), 2)
    erased = np.full_like(img, 140)
    assert chk.edge_stats(img, img)["edge_recall"] == pytest.approx(1.0)
    assert chk.edge_stats(img, erased)["edge_recall"] < 0.1


def test_extra_flicker_ignores_real_changes():
    orig = np.stack([np.linspace(40, 60, 50), np.zeros(50), np.zeros(50)], 1)
    same_trend = orig + 5
    flicker = orig + np.tile([0, 3], 25)[:, None] * np.array([1, 0, 0])
    assert chk.extra_flicker(orig, same_trend)["extra_flicker_l"] < 1e-9
    assert chk.extra_flicker(orig, flicker)["extra_flicker_l"] > 2.5


def test_cut_detector_rejects_lighting_change_accepts_hazy_cut():
    a, b = _scene(1), _scene(2)
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    dim = (ga * 0.6).astype(np.uint8)
    assert ssim_structure(ga, dim) > 0.9          # lighting change: same structure
    assert ssim_structure(ga, gb) < 0.5           # different scene
    cfg = SegmentationConfig()
    hist = np.r_[np.nan, np.full(40, 0.01), 0.6, np.full(40, 0.01)]
    struct_cut = np.r_[np.nan, np.full(40, 0.99), 0.05, np.full(40, 0.99)]
    struct_light = np.r_[np.nan, np.full(40, 0.99), 0.95, np.full(40, 0.99)]
    assert find_hard_cuts(hist, struct_cut, cfg) == [41]
    assert find_hard_cuts(hist, struct_light, cfg) == []


@pytest.fixture(scope="module")
def stage_c(tmp_path_factory):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():     # Stage C runs every branch, including the GPU-only UnDIVE
        pytest.skip("Stage C end-to-end test needs a CUDA GPU")
    work = tmp_path_factory.mktemp("c")
    video = work / "synthetic.mp4"
    make_synthetic_video(video)
    cfg = PipelineConfig()
    root = ingest(video, work / "insp", cfg, inspection_id="insp_c")
    analyze(root, cfg)
    return root, enhance(root, cfg)


def test_stage_c_runs_and_records_everything(stage_c):
    root, res = stage_c
    assert all(c["passed"] for c in res["checks"]), res["checks"]
    for r in res["results"]:
        b = r["branches"]
        assert b["original"]["passed"] and b["original"]["metrics"]["structure"] == pytest.approx(1.0)
        for deep in ("ucolor", "uvenet", "undive"):
            assert b[deep]["available"] or b[deep]["unavailable_reason"]  # never silent
        assert (root / "clips" / r["clip"]["clip_id"] / "conservative" / "clip.mkv").is_file()
        assert (root / "clips" / r["clip"]["clip_id"] / "comparison.jpg").is_file()
    steps = read_json(root / "manifests" / "processing.json")["steps"]
    assert [s["step"] for s in steps] == ["stage_a_ingest", "stage_b_quality", "stage_c_enhance"]
    assert (root / "report" / "stage_c_report.html").is_file()


def test_selection_follows_hint_and_safety(stage_c):
    _, res = stage_c
    for r in res["results"]:
        s = r["selection"]
        hint = r["clip"]["initial_branch_hint"]
        if hint.startswith("original"):
            assert s["selected_branch"] == "original"
        if hint == "uvenet":                      # video model is tried first, outcome recorded
            assert s["trace"][0].startswith("uvenet:")
        chosen = r["branches"][s["selected_branch"]]
        assert chosen["passed"]
