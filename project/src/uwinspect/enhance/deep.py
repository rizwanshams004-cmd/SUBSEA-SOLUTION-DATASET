"""Adapters for the published deep models: UVE-Net, UnDIVE, Ucolor.

Rule: only the OFFICIAL code and weights are run, never a re-implementation
from the paper. Code is imported directly from the cloned repositories
(pinned commits) and the weights are checked against recorded SHA-256 hashes,
so the thesis can state exactly which model produced each result.

third_party/<model>/repo/      official repository (git clone, commit recorded)
third_party/<model>/weights/   official weights (hash recorded below)
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np

from .branches import Branch

from ..paths import CACHE, THIRD_PARTY, use_data_drive_for_caches

# SHA-256 of the official weight files as downloaded (2026-11-29).
WEIGHT_HASHES = {
    "uvenet/repo/UVE-Net/pretrained/large_net_g.pth":
        "68114f50e48e400f9affbeaf6ad640745a2e7733bcd8c6b40821425e4e1c31bc",
    "uvenet/repo/UVE-Net/pretrained/samll_net_g.pth":
        "aacaa9f6f3b9345c1b768f3f2c9e1896eb35fe62409091ef83d04b8a308f5c3b",
    "slowtv/weights/kbr.ckpt": "2190baabf951de7be36ee4c3038dac59325c60ef08870fee320431b778c80433",
    "undive/weights/UnDIVE_100.pth": "a629132d6c2ef4d69309edaabbe86d3f148e61c7dc5d7c58ec1f82ae57859d7f",
    "undive/weights/DDPM_100.pth": "9f88445975c5eb284c64bfcfa325088122010590eb7204da09177d009a7c54da",
}


@lru_cache(maxsize=None)
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit(repo: Path) -> str | None:
    head = repo / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return (repo / ".git" / ref.split()[1]).read_text().strip()
        return ref
    except OSError:
        return None


def torch_status() -> tuple[bool, str]:
    if importlib.util.find_spec("torch") is None:
        return False, "PyTorch is not installed"
    import torch
    if not torch.cuda.is_available():
        return True, f"torch {torch.__version__} (CPU only: slow)"
    return True, f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}"


class DeepBranch(Branch):
    source_url = ""
    paper = ""
    window = 1
    repo_dir = ""
    weight_files: tuple[str, ...] = ()

    def _missing(self) -> str | None:
        ok, msg = torch_status()
        if not ok:
            return msg
        repo = THIRD_PARTY / self.repo_dir
        if not repo.is_dir():
            return f"official code not found at {repo} (source: {self.source_url})"
        for w in self.weight_files:
            p = THIRD_PARTY / w
            if not p.is_file():
                return f"official weights not found: {p}"
            expected = WEIGHT_HASHES.get(w)
            if expected and sha256(str(p)) != expected:
                return f"weights hash mismatch for {p.name} (file changed or wrong file)"
        return None

    def available(self):
        why = self._missing()
        return (why is None), (why or "")

    def describe(self):
        repo = THIRD_PARTY / self.repo_dir
        return {"name": self.name, "paper": self.paper, "source": self.source_url,
                "window": self.window, "repo_commit": _git_commit(repo),
                "weights": {w: sha256(str(THIRD_PARTY / w)) if (THIRD_PARTY / w).is_file() else None
                            for w in self.weight_files},
                "runtime": torch_status()[1]}


# ----------------------------------------------------------------------------------
# UVE-Net (Xie et al., CVPR 2024)
# ----------------------------------------------------------------------------------
def _install_basicsr_stubs(archs_dir: Path) -> None:
    """Import ONLY the official architecture files, not the whole BasicSR training
    framework (which needs cupy, mmcv, lmdb, ...). The architecture files use just
    three things from it: a logger, a registry decorator, and their own package path."""
    if getattr(sys.modules.get("basicsr"), "_uwinspect_stub", False):
        return
    pkg = types.ModuleType("basicsr")
    pkg.__path__ = []
    pkg._uwinspect_stub = True
    utils = types.ModuleType("basicsr.utils")
    utils.__path__ = []
    utils.get_root_logger = lambda *a, **k: logging.getLogger("basicsr")
    registry = types.ModuleType("basicsr.utils.registry")

    class _Registry:
        def register(self, obj=None):
            return (lambda o: o) if obj is None else obj

    registry.ARCH_REGISTRY = _Registry()
    archs = types.ModuleType("basicsr.archs")
    archs.__path__ = [str(archs_dir)]
    sys.modules.update({"basicsr": pkg, "basicsr.utils": utils,
                        "basicsr.utils.registry": registry, "basicsr.archs": archs})


@lru_cache(maxsize=2)
def load_uvenet(variant: str = "large"):
    import torch
    repo = THIRD_PARTY / "uvenet" / "repo" / "UVE-Net"
    _install_basicsr_stubs(repo / "basicsr" / "archs")
    if variant == "large":
        cls = importlib.import_module("basicsr.archs.deblur_arch").Deblur
        weights = repo / "pretrained" / "large_net_g.pth"
    else:
        cls = importlib.import_module("basicsr.archs.deblur_arch_small").Deblur_samll
        weights = repo / "pretrained" / "samll_net_g.pth"
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    state = ckpt.get("params", ckpt.get("params_ema", ckpt)) if isinstance(ckpt, dict) else ckpt
    # num_feat is read from the checkpoint itself (bias has 16 * num_feat entries):
    # large = 24 (matches the official configs), small = 12 (no official config given).
    num_feat = int(state["bias"].shape[0]) // 16
    net = cls(num_feat=num_feat, num_block=15)
    net.load_state_dict(state, strict=True)  # strict: every weight must match exactly
    net.num_feat_loaded = num_feat
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.eval().to(device), device


class UVENetBranch(DeepBranch):
    """Official UVE-Net. Window of 3 frames (t-1, t, t+1): the official training
    config uses num_frame 3; the dynamic kernels are generated from the centre
    frame and applied to all frames, and the centre output is kept.
    Input RGB in [0, 1]; height and width are reflect-padded to a multiple of 16
    (two PixelUnshuffle(4) stages need it) and cropped back afterwards."""
    name = "uvenet"
    paper = "Xie et al., CVPR 2024"
    source_url = "https://github.com/yzbouc/UVEB"
    repo_dir = "uvenet/repo"
    weight_files = ("uvenet/repo/UVE-Net/pretrained/large_net_g.pth",)
    window = 3
    variant = "large"

    def prepare(self, ctx):
        net, device = load_uvenet(self.variant)
        return {"ctx": ctx, "net": net, "device": device}

    def apply_window(self, frames: list[np.ndarray], state) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        h, w = frames[0].shape[:2]
        ph, pw = (-h) % 16, (-w) % 16
        x = np.stack([f[..., ::-1] for f in frames]).astype(np.float32) / 255.0  # BGR->RGB
        t = torch.from_numpy(x).permute(0, 3, 1, 2)                              # T,C,H,W
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), mode="reflect")
        t = t.unsqueeze(0).to(state["device"])
        with torch.no_grad():
            out, _ = state["net"](t)
        centre = out[0, len(frames) // 2, :, :h, :w].clamp(0, 1)
        rgb = (centre.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        return np.ascontiguousarray(rgb[..., ::-1])

    def apply(self, frame, local_idx, state):
        return self.apply_window([frame] * self.window, state)


class UVENetSmallBranch(UVENetBranch):
    name = "uvenet_s"
    weight_files = ("uvenet/repo/UVE-Net/pretrained/samll_net_g.pth",)
    variant = "small"


# ----------------------------------------------------------------------------------
# UnDIVE (Srinath et al., WACV 2025)
# ----------------------------------------------------------------------------------
def _set_cache_dirs() -> None:
    """Keep every library cache on the data drive (the system drive is full)."""
    use_data_drive_for_caches()


@lru_cache(maxsize=1)
def load_slowtv():
    """Official SlowTV 'KBR' depth network (Spencer et al., ICCV 2023), loaded exactly as
    api/quickstart/run.py does, except pretrained=False: the ImageNet initialisation
    would be downloaded and then fully overwritten by the KBR weights anyway
    (strict loading below proves every tensor comes from kbr.ckpt)."""
    _set_cache_dirs()
    import torch
    repo = str(THIRD_PARTY / "slowtv" / "repo")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import src.networks as N
    import src.networks.decoders  # noqa: F401  (registers the 'monodepth' decoder)
    ckpt = torch.load(THIRD_PARTY / "slowtv" / "weights" / "kbr.ckpt", map_location="cpu",
                      weights_only=True)
    cfg = dict(ckpt["hyper_parameters"]["cfg"]["net"]["depth"])
    cfg["pretrained"] = False
    state = {k.replace("nets.depth.", ""): v for k, v in ckpt["state_dict"].items() if "nets.depth" in k}
    net = N.DepthNet(**cfg).eval()
    net.load_state_dict(state, strict=True)
    for p in net.parameters():
        p.requires_grad = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return net.to(device), device


def slowtv_disparity(frame_bgr: np.ndarray, width: int = 640, height: int = 384) -> np.ndarray:
    """Disparity at frame resolution, preprocessing identical to SlowTV run.py
    (RGB [0,1], landscape -> width 640, sides rounded to multiples of 32, ImageNet norm)."""
    import torch
    import torch.nn.functional as F
    net, device = load_slowtv()
    img = torch.from_numpy(frame_bgr[..., ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    h, w = img.shape[-2:]
    nh, nw = (int(width * h / w), width) if w >= h else (height, int(height * w / h))
    nh, nw = round(nh / 32) * 32, round(nw / 32) * 32
    img = F.interpolate(img, size=(nh, nw), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        disp = net(((img - mean) / std).to(device))["disp"][0]
        disp = F.interpolate(disp, size=(h, w), mode="bilinear", align_corners=False)
    return disp[0, 0].cpu().numpy()


@lru_cache(maxsize=1)
def _undive_modules():
    """Import the official UnDIVE modules. 'rawpy' is only used by load_raw_image()
    for camera RAW files, which this pipeline never calls, so a stub is installed."""
    _set_cache_dirs()
    repo = THIRD_PARTY / "undive" / "repo"
    sys.modules.setdefault("rawpy", types.ModuleType("rawpy"))
    added = [str(repo / "BackScatterRemoval"), str(repo)]
    sys.path[:0] = added
    try:
        bsr_est = importlib.import_module("estimate_backscatter")
        bsr_load = importlib.import_module("load_raw")
        model_depth = importlib.import_module("model_depth")
    finally:
        for p in added:
            sys.path.remove(p)
    return bsr_est, bsr_load, model_depth


UNDIVE_PARAMS = {  # defaults of the official inference_per_video.py
    "luma_bins": 8, "channel_multiplier": 1, "spatial_bin": 16, "guide_complexity": 16,
    "batch_norm": False, "net_input_size": 256, "net_output_size": 512,
}


@lru_cache(maxsize=1)
def load_undive():
    import torch
    _, _, model_depth = _undive_modules()
    w = THIRD_PARTY / "undive" / "weights"
    np_core = getattr(np, "_core", None) or np.core
    rec = np_core.multiarray._reconstruct
    # data-only NumPy rebuild helpers (same allow-list as checkpoint_inspect); the old
    # NumPy-1 module path is registered explicitly because the file was saved with it
    safe = [rec, (rec, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
            type(np.dtype("float64")), __import__("codecs").encode]
    with torch.serialization.safe_globals(safe):  # DDPM checkpoint stores numpy arrays
        model = model_depth.HDRPointwiseNN_depth(params=dict(UNDIVE_PARAMS, ddpm_ckpt=str(w / "DDPM_100.pth")),
                                                 ckpt=str(w / "DDPM_100.pth"))
    state = torch.load(w / "UnDIVE_100.pth", map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)  # official inference uses strict=False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.eval().to(device), device, {"missing": list(result.missing_keys),
                                             "unexpected": list(result.unexpected_keys)}


def undive_backscatter_removal(frame_bgr: np.ndarray, seed: int, tmp_dir: Path) -> tuple[np.ndarray, dict]:
    """Official UnDIVE BackScatterRemoval/bsr_per_video.py steps, in memory:
    load_image (PIL thumbnail to max side 1024, /255) -> depth PNG -> load_depthmap ->
    preprocess_depthmap -> estimate_backscatter (Sea-thru style fit) -> clip(I - B) -> uint8.
    The repository does not include the depth-map export; the loader expects DEPTH
    (its disparity->depth line is commented out), so SlowTV disparity is converted
    with depth = 1/disparity and stored as a full-range 16-bit PNG (our assumption)."""
    import cv2
    from PIL import Image
    bsr_est, bsr_load, _ = _undive_modules()
    pil = Image.fromarray(np.ascontiguousarray(frame_bgr[..., ::-1]))
    pil.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    image = np.float64(pil) / 255.0
    disp = slowtv_disparity(np.ascontiguousarray(np.asarray(pil)[..., ::-1]))
    depth = 1.0 / np.maximum(disp, 1e-6)
    depth_u16 = np.round(depth / depth.max() * 65535).astype(np.uint16)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    depth_png = tmp_dir / f"depth_{seed}.png"
    cv2.imwrite(str(depth_png), depth_u16)
    depths = bsr_load.preprocess_depthmap(image, bsr_load.load_depthmap(str(depth_png),
                                                                        (image.shape[1], image.shape[0])))
    depth_png.unlink(missing_ok=True)
    np.random.seed(seed)  # the official fit uses random restarts: seeded for reproducibility
    Ba, coefs = bsr_est.estimate_backscatter(image, depths)
    D = np.uint8(np.clip(image - Ba, 0, 1) * 255.0)
    return D, {"backscatter_coefs": [list(map(float, c)) for c in coefs],
               "disparity_range": [float(disp.min()), float(disp.max())]}


class UnDIVEBranch(DeepBranch):
    """Official UnDIVE: SlowTV depth -> official backscatter removal -> official
    network and output steps (inference_per_video.py): res = clip(net(low, full), full, 1),
    out = full / (res + 0.001), then skimage rescale_intensity to 0-255 PER FRAME.
    UnDIVE is applied frame by frame at inference; its temporal consistency comes
    from its training loss, not from a window of frames."""
    name = "undive"
    paper = "Srinath et al., WACV 2025"
    source_url = "https://github.com/suhas-srinath/undive"
    repo_dir = "undive/repo"
    weight_files = ("undive/weights/UnDIVE_100.pth", "undive/weights/DDPM_100.pth",
                    "slowtv/weights/kbr.ckpt")

    def _missing(self):
        why = super()._missing()
        if why:
            return why
        if not (THIRD_PARTY / "slowtv" / "repo").is_dir():
            return "SlowTV repository (depth for backscatter removal) not found"
        return None

    def describe(self):
        d = super().describe()
        d["depth_model"] = {"name": "SlowTV KBR", "repo_commit": _git_commit(THIRD_PARTY / "slowtv" / "repo"),
                            "licence": "GPL-3.0 + Commons Clause (academic use OK, no selling)"}
        d["assumption"] = "depth = 1/SlowTV disparity, saved as full-range 16-bit PNG for the official loader"
        return d

    def prepare(self, ctx):
        model, device, load_report = load_undive()
        return {"ctx": ctx, "model": model, "device": device, "load_report": load_report,
                "tmp": CACHE / "tmp" / "undive"}

    def apply(self, frame, local_idx, state):
        import cv2
        import skimage.exposure
        import torch
        bsr, _ = undive_backscatter_removal(frame, seed=state["ctx"].frame_range[0] + local_idx,
                                            tmp_dir=state["tmp"])
        dev = state["device"]
        low_np = cv2.resize(bsr, (256, 256), interpolation=cv2.INTER_NEAREST)  # official resize(strict)
        low = torch.from_numpy(low_np.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
        full = torch.from_numpy(bsr.astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            res, _ = state["model"](low, full)
            res = torch.clip(res, min=full, max=torch.ones(full.shape, device=dev))
            img = torch.div(full, torch.add(res, 0.001))
        img = img.cpu().numpy().transpose(0, 2, 3, 1)[0]
        img = skimage.exposure.rescale_intensity(img, out_range=(0.0, 255.0)).astype(np.uint8)
        out = np.ascontiguousarray(img[..., ::-1])  # RGB -> BGR
        h, w = frame.shape[:2]
        if out.shape[:2] != (h, w):  # official loader caps the long side at 1024
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        return out


# ----------------------------------------------------------------------------------
# Ucolor (Li et al., TIP 2021)
# ----------------------------------------------------------------------------------
class UcolorBranch(DeepBranch):
    name = "ucolor"
    paper = "Li et al., IEEE TIP 2021"
    source_url = "https://github.com/Li-Chongyi/Ucolor"
    repo_dir = "ucolor/repo"

    def available(self):
        return False, ("official code is TensorFlow 1.6 / Python 3.5 / CUDA 9.0 and needs MATLAB "
                       "GDCP transmission maps; not runnable in this environment")


DEEP_BRANCHES = [UcolorBranch, UVENetBranch, UVENetSmallBranch, UnDIVEBranch]
