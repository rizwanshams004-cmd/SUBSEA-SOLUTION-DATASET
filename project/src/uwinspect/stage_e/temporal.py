"""Stage E temporal + structural evaluation on REAL video (approach report, Stage E).

Input: an inspection already processed by Stages A-C (`uwinspect run` + `enhance`),
so the branch outputs are the actual pipeline outputs, including the clip-level
SELECTIVE choice of Stage C.

Temporal stability (approach: "estimate motion, align, compare"):
  flow     RAFT (Teed & Deng, ECCV 2020; torchvision raft_large, C+T+S+K+H weights)
           computed ONCE on the ORIGINAL frames, so every branch is aligned with the
           same, method-independent motion.
  mask     forward-backward consistency check (occluded / unreliable pixels removed)
  E_warp   mean |E_t - warp(E_{t-1})| over valid pixels (RGB in [0, 1])
  tLPIPS   LPIPS(E_t, warp(E_{t-1})), perceptual version of the same comparison
  extra    branch value minus the original video's value. The original also has a
           small residual (flow errors, real lighting change); only the EXTRA part is
           caused by the enhancement method.

Structure for 3D (approach: "feature matches and reprojection behaviour"):
  SIFT matches between frames t and t+5, Lowe ratio test 0.75, RANSAC fundamental
  matrix. More INLIERS = more reliable geometry for the later 3D model.

Reference fidelity: PSNR / SSIM against the dataset's reference video, when one is given.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .. import video_io
from ..paths import use_data_drive_for_caches
from ..provenance import read_json, software_versions, utc_now, write_json
from .metrics import lpips_distance, psnr, ssim


@lru_cache(maxsize=1)
def _raft():
    use_data_drive_for_caches()
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    w = Raft_Large_Weights.DEFAULT
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return raft_large(weights=w).eval().to(dev), w.transforms(), dev


def _to_t(bgr):
    import torch
    return torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1)[None]


def flow_pair(prev_bgr: np.ndarray, cur_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward flow cur->prev and validity mask (forward-backward check)."""
    import torch
    net, tf, dev = _raft()
    h, w = cur_bgr.shape[:2]
    H, W = (h // 8) * 8, (w // 8) * 8
    a = _to_t(cv2.resize(cur_bgr, (W, H)))
    b = _to_t(cv2.resize(prev_bgr, (W, H)))
    a, b = tf(a, b)
    with torch.no_grad():
        fb = net(a.to(dev), b.to(dev))[-1][0].cpu().numpy().transpose(1, 2, 0)   # cur -> prev
        ff = net(b.to(dev), a.to(dev))[-1][0].cpu().numpy().transpose(1, 2, 0)   # prev -> cur
    fb = cv2.resize(fb, (w, h)) * [w / W, h / H]
    ff = cv2.resize(ff, (w, h)) * [w / W, h / H]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + fb[..., 0], gy + fb[..., 1]
    ff_at = cv2.remap(ff.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    diff = np.sum((fb + ff_at) ** 2, axis=2)
    mag = np.sum(fb ** 2, axis=2) + np.sum(ff_at ** 2, axis=2)
    valid = (diff < 0.01 * mag + 0.5) & (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1)
    return np.dstack([mx, my]).astype(np.float32), valid


def warp(img: np.ndarray, maps: np.ndarray) -> np.ndarray:
    return cv2.remap(img, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


_SIFT = None


def sift_inliers(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    global _SIFT
    _SIFT = _SIFT or cv2.SIFT_create(nfeatures=4000)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ka, da = _SIFT.detectAndCompute(ga, None)
    kb, db = _SIFT.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return len(good), 0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0, 0.999)
    return len(good), int(mask.sum()) if mask is not None else 0


def _frames(path: Path, w: int, h: int, start: int, end: int):
    for i, f in video_io.VideoDecoder(path, w, h, 0):
        if i >= end:
            break
        if i >= start:
            yield f.copy()


def evaluate_inspection(root: str | Path, reference_dir: Path | None = None, sift_gap: int = 5,
                        sift_every: int = 10, max_frames: int | None = None, progress=print) -> dict:
    root = Path(root)
    src = read_json(root / "metadata" / "source.json")
    table = read_json(root / "clips" / "clips.json")
    v = src["video"]
    W, H = v["width"], v["height"]
    # only real image files: the UVE-38K 'dive' reference folder contains a stray
    # '0130.jpg.baiduyun.uploading.cfg' that would shift every pairing by one frame
    refs = sorted(p for p in reference_dir.iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if reference_dir else None
    rows = []
    for clip in table["clips"]:
        cid = clip["clip_id"]
        cs, ce = clip["context_start_frame"], clip["context_end_frame"]
        if max_frames:  # quick checks only
            ce = min(ce, cs + max_frames)
        sel = read_json(root / "clips" / cid / "selection.json")["selected_branch"]
        orig = list(_frames(root / src["original_relpath"], W, H, cs, ce))
        flows = [None] + [flow_pair(orig[k - 1], orig[k]) for k in range(1, len(orig))]
        progress(f"{cid}: {len(orig)} frames, flow done, selected = {sel}")
        branches = sorted(p.parent.name for p in (root / "clips" / cid).glob("*/branch.json"))
        for name in branches:
            bj = read_json(root / "clips" / cid / name / "branch.json")
            if not bj.get("available"):
                continue
            seq = orig if name == "original" else list(_frames(root / bj["video"], W, H, 0, ce - cs))
            ew, tl, inl, good, ps, ss = [], [], [], [], [], []
            for k in range(1, len(seq)):
                maps, valid = flows[k]
                wp = warp(seq[k - 1], maps)
                d = np.abs(seq[k].astype(np.float32) - wp.astype(np.float32)).mean(axis=2) / 255.0
                ew.append(float(d[valid].mean()) if valid.any() else np.nan)
                if k % 2 == 0:
                    tl.append(lpips_distance(seq[k], wp))
            for k in range(0, len(seq) - sift_gap, sift_every):
                g, i = sift_inliers(seq[k], seq[k + sift_gap])
                good.append(g)
                inl.append(i)
            if refs:
                for k in range(0, len(seq), 5):
                    ref = cv2.imread(str(refs[cs + k]))
                    if ref is not None:
                        ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_AREA)
                        ps.append(psnr(ref, seq[k]))
                        ss.append(ssim(ref, seq[k]))
            rows.append({"clip": cid, "branch": name, "selected_for_clip": name == sel, "frames": len(seq),
                         "warp_error": float(np.nanmean(ew)), "tlpips": float(np.mean(tl)) if tl else np.nan,
                         "sift_matches": float(np.mean(good)), "sift_inliers": float(np.mean(inl)),
                         "ref_psnr": float(np.mean(ps)) if ps else np.nan,
                         "ref_ssim": float(np.mean(ss)) if ss else np.nan})
            progress(f"  {name:20s} warp {rows[-1]['warp_error']:.4f}  tLPIPS {rows[-1]['tlpips']:.4f}  "
                     f"inliers {rows[-1]['sift_inliers']:.0f}")
    out = root / "metrics" / "temporal_structure.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_json(root / "metrics" / "temporal_structure.json", {
        "created_utc": utc_now(), "software": software_versions(), "flow": "torchvision raft_large DEFAULT",
        "sift_gap": sift_gap, "sift_every": sift_every, "reference_dir": str(reference_dir) if reference_dir else None,
        "rows": rows})
    return {"rows": rows, "csv": str(out)}
