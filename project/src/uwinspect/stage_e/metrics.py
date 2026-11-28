"""Full-reference image quality metrics (enhanced output vs dataset reference).

PSNR      10 log10(255^2 / MSE) on 8-bit RGB. Higher = closer pixel values.
SSIM      Wang et al. (2004) with an 11x11 Gaussian window, sigma 1.5, population
          covariance (the paper's settings), averaged over RGB. Higher = closer structure.
LPIPS     Zhang et al. (2018), AlexNet features, inputs in [-1, 1]. LOWER = more similar
          as perceived by people.
CIEDE2000 Sharma et al. (2005) colour difference in CIELab, mean over pixels.
          LOWER = closer colours (about 1 = just noticeable, 5-10 = clearly different).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def psnr(ref: np.ndarray, out: np.ndarray) -> float:
    mse = np.mean((ref.astype(np.float64) - out.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(ref: np.ndarray, out: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(ref, out, channel_axis=2, data_range=255,
                                       gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def ciede2000(ref_bgr: np.ndarray, out_bgr: np.ndarray) -> float:
    from skimage.color import deltaE_ciede2000, rgb2lab
    return float(deltaE_ciede2000(rgb2lab(ref_bgr[..., ::-1]), rgb2lab(out_bgr[..., ::-1])).mean())


@lru_cache(maxsize=1)
def _lpips_model():
    from ..paths import use_data_drive_for_caches
    use_data_drive_for_caches()
    import lpips
    import torch
    net = lpips.LPIPS(net="alex", verbose=False).eval()
    return net.to("cuda" if torch.cuda.is_available() else "cpu")


def lpips_distance(ref_bgr: np.ndarray, out_bgr: np.ndarray) -> float:
    import torch
    net = _lpips_model()
    dev = next(net.parameters()).device
    to_t = lambda x: (torch.from_numpy(x[..., ::-1].astype(np.float32) / 127.5 - 1)  # noqa: E731
                      .permute(2, 0, 1)[None].to(dev))
    with torch.no_grad():
        return float(net(to_t(ref_bgr), to_t(out_bgr)).item())


def all_reference_metrics(ref: np.ndarray, out: np.ndarray) -> dict[str, float]:
    return {"psnr": psnr(ref, out), "ssim": ssim(ref, out), "lpips": lpips_distance(ref, out),
            "ciede2000": ciede2000(ref, out)}
