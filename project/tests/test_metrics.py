"""Unit tests: each metric must respond in the direction the literature predicts."""
import cv2
import numpy as np
import pytest

from uwinspect.config import AnalysisConfig
from uwinspect.quality import indicators as ind
from uwinspect.quality import temporal as tmp
from uwinspect.quality import uw_metrics as uw


@pytest.fixture
def textured():
    rng = np.random.default_rng(1)
    base = cv2.resize(rng.random((40, 60)).astype(np.float32), (480, 320),
                      interpolation=cv2.INTER_CUBIC)
    img = np.clip(base * 255, 0, 255).astype(np.uint8)
    return cv2.merge([img, img, img])


def test_focus_drops_with_blur(textured):
    g = cv2.cvtColor(textured, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.GaussianBlur(g, (0, 0), 3)
    assert ind.focus_lapv(gb) < 0.5 * ind.focus_lapv(g)
    assert ind.focus_tenengrad(gb) < 0.5 * ind.focus_tenengrad(g)


def test_immerkaer_recovers_known_sigma():
    rng = np.random.default_rng(0)
    flat = np.full((512, 512), 128, np.float32)
    for sigma in (2.0, 5.0, 10.0):
        est = ind.noise_sigma_immerkaer(flat + rng.normal(0, sigma, flat.shape).astype(np.float32))
        assert est == pytest.approx(sigma, rel=0.05)


def test_cast_label_and_lab_units():
    blue = np.zeros((64, 64, 3), np.uint8); blue[...] = (200, 90, 20)       # BGR
    green = np.zeros((64, 64, 3), np.uint8); green[...] = (60, 170, 30)
    grey = np.full((64, 64, 3), 128, np.uint8)
    for img, expected in ((blue, "blue"), (green, "green"), (grey, "neutral")):
        lab = ind.to_lab(img)
        assert 0 <= lab[..., 0].max() <= 100  # physical L units, not OpenCV uint8 scaling
        assert ind.cast_label(float(lab[..., 1].mean()), float(lab[..., 2].mean()), 8.0) == expected


def test_udcp_higher_for_hazy(textured):
    f = textured.astype(np.float32) / 255
    hazy = 0.4 * f + 0.6 * np.array([0.7, 0.6, 0.2], np.float32)
    assert ind.underwater_dark_channel(hazy, 15) > ind.underwater_dark_channel(f, 15)


def test_frame_indicators_keys(textured):
    cfg = AnalysisConfig()
    out = ind.frame_indicators(textured, textured, cfg)
    for key in ("focus_lapv", "noise_sigma", "mean_l", "cast_strength", "udcp_mean",
                "clip_high_frac", "rms_contrast", "local_contrast"):
        assert np.isfinite(out[key])


def test_uciqe_rewards_colour_and_contrast(textured):
    grey = uw.uciqe(textured)
    assert grey["uciqe_sigma_c"] == pytest.approx(0.0, abs=1e-3)
    colourful = textured.copy()
    colourful[..., 2] = np.clip(colourful[..., 2].astype(int) + 60, 0, 255)
    assert uw.uciqe(colourful)["uciqe"] > grey["uciqe"]
    flat = (textured.astype(np.float32) * 0.3 + 90).astype(np.uint8)
    assert uw.uciqe(flat)["uciqe_con_l"] < grey["uciqe_con_l"]


def _edges_plus_fine_texture():
    rng = np.random.default_rng(1)
    g = np.full((320, 480), 0.4, np.float32)
    cv2.rectangle(g, (50, 50), (200, 200), 0.9, -1)
    cv2.line(g, (0, 300), (480, 20), 0.1, 2)
    g = 0.6 * g + 0.4 * rng.random(g.shape).astype(np.float32)
    u8 = np.clip(g * 255, 1, 255).astype(np.uint8)
    return cv2.merge([u8, u8, u8])


def test_uism_drops_with_blur_on_textured_surface():
    img = _edges_plus_fine_texture()
    base = uw.uiqm(img)
    blurred = uw.uiqm(cv2.GaussianBlur(img, (0, 0), 3))
    assert blurred["uiqm_uism"] < 0.5 * base["uiqm_uism"]
    assert np.isfinite(base["uiqm"])


def test_uism_known_limitation_on_smooth_surfaces(textured):
    """Documented limitation (found while validating): EME = log(max/min) per
    block ignores blocks whose minimum edge value is 0, so on smooth,
    low-texture surfaces (e.g. a clean painted pipe) UISM is NOT monotonic
    with blur. Focus is therefore measured with LAPV/Tenengrad, not UISM."""
    s0 = uw.uiqm(textured)["uiqm_uism"]
    s1 = uw.uiqm(cv2.GaussianBlur(textured, (0, 0), 1.5))["uiqm_uism"]
    assert s1 > s0 * 0.95  # blur did not reduce UISM on this smooth texture


def test_uicm_penalises_colour_cast():
    rng = np.random.default_rng(3)
    vals = rng.integers(60, 200, (128, 128)).astype(np.float32)
    balanced = np.dstack([vals, vals + rng.normal(0, 20, vals.shape), vals])
    cast = balanced.copy(); cast[..., 1] += 80                  # strong green shift (RGB order)
    assert uw.uicm(cast) < uw.uicm(balanced)


def test_ssim_identity_and_noise(textured):
    g = cv2.cvtColor(textured, cv2.COLOR_BGR2GRAY)
    assert tmp.ssim(g, g) == pytest.approx(1.0, abs=1e-6)
    noisy = np.clip(g + np.random.default_rng(0).normal(0, 25, g.shape), 0, 255).astype(np.uint8)
    assert tmp.ssim(g, noisy) < 0.8


def test_flow_detects_translation(textured):
    g = cv2.cvtColor(textured, cv2.COLOR_BGR2GRAY)
    shifted = np.roll(g, 6, axis=1)
    st = tmp.flow_stats(g, shifted)
    assert st["motion_global"] * g.shape[1] == pytest.approx(6, abs=1.0)
