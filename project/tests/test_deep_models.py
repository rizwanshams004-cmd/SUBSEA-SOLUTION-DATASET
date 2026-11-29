"""Official deep models: exact weight loading and correct input/output handling.

Skipped automatically when PyTorch or the official weights are not installed."""
import numpy as np
import pytest

from uwinspect.config import EnhanceConfig
from uwinspect.enhance.deep import (THIRD_PARTY, UnDIVEBranch, UVENetBranch, UVENetSmallBranch,
                                    load_slowtv, load_undive, load_uvenet, sha256, WEIGHT_HASHES)

torch = pytest.importorskip("torch")
have = lambda *p: all((THIRD_PARTY / x).exists() for x in p)  # noqa: E731


@pytest.mark.skipif(not have("uvenet/repo/UVE-Net/pretrained/large_net_g.pth"), reason="UVE-Net weights")
@pytest.mark.parametrize("variant,feat,params", [("large", 24, 4_525_254), ("small", 12, 526_374)])
def test_uvenet_loads_strictly(variant, feat, params):
    net, _ = load_uvenet(variant)                     # load_state_dict(strict=True) inside
    assert net.num_feat_loaded == feat
    assert sum(p.numel() for p in net.parameters()) == params


@pytest.mark.skipif(not have("uvenet/repo/UVE-Net/pretrained/samll_net_g.pth"), reason="UVE-Net weights")
def test_uvenet_handles_sizes_not_divisible_by_16():
    br = UVENetSmallBranch(EnhanceConfig())
    state = br.prepare(None)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (101, 133, 3), dtype=np.uint8) for _ in range(3)]
    out = br.apply_window(frames, state)
    assert out.shape == (101, 133, 3) and out.dtype == np.uint8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UnDIVE / SlowTV need a CUDA GPU")
@pytest.mark.skipif(not have("undive/weights/UnDIVE_100.pth", "slowtv/weights/kbr.ckpt"), reason="weights")
def test_undive_and_slowtv_load_exactly():
    _, _, report = load_undive()
    assert report["missing"] == [] and report["unexpected"] == []
    net, _ = load_slowtv()                              # strict=True inside
    assert sum(p.numel() for p in net.parameters()) == 92_652_500
    ok, why = UnDIVEBranch(EnhanceConfig()).available()
    assert ok, why


@pytest.mark.parametrize("rel", [k for k, v in WEIGHT_HASHES.items() if v])
def test_weight_files_match_recorded_hashes(rel):
    p = THIRD_PARTY / rel
    if not p.exists():
        pytest.skip("not downloaded")
    assert sha256(str(p)) == WEIGHT_HASHES[rel]
