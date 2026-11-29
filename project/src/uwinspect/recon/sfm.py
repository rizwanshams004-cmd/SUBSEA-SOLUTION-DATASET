"""3D reconstruction from inspection video: keyframes -> COLMAP structure-from-motion (pycolmap, CPU).

    uwinspect reconstruct --video <file> --start 60 --seconds 40 --out D:\\FYP\\workspace\\recon\\vessel1_2
    (add --enhance conservative to reconstruct from enhanced keyframes: same frames, same settings)

Steps
  1. keyframes: one frame every EVERY_S seconds, the sharpest (variance of the Laplacian) in each window,
     resized to WIDTH px; windows whose best frame is still blurry (< MIN_SHARP) are skipped
  2. SIFT features (COLMAP defaults, CPU), sequential matching (video order, overlap 10 + loop detection off),
     incremental mapping (single camera, shared intrinsics)
  3. quality: registered / total keyframes, number of 3D points, mean reprojection error (px), mean track
     length, number of separate models (a broken reconstruction splits into several)
Output: <out>/sparse/<k>/ (COLMAP model), points.ply (largest model), recon.json (all numbers).

Limitations (stated in the thesis): no metric scale without a reference of known size (the result is
relative geometry); the standard pinhole model ignores refraction at a flat port (cf. refractive COLMAP);
there is no ground truth for these videos, so quality is reported through internal consistency only.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

EVERY_S = 0.5
WIDTH = 960
MIN_SHARP = 15.0


def sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def keyframes(video: Path, out: Path, start: float, seconds: float, every_s: float = EVERY_S, enhance=None) -> list[dict]:
    from ..acquisition.sources import FileSource
    out.mkdir(parents=True, exist_ok=True)
    rows, best, window = [], None, 0
    for f in FileSource(video, start_s=start, max_width=WIDTH).frames():
        if f.t > seconds:
            break
        w = int(f.t // every_s)
        if w != window and best is not None:
            rows.append(best)
            best = None
        window = w
        s = sharpness(f.image)
        if best is None or s > best["sharpness"]:
            best = {"t": f.t, "sharpness": s, "image": f.image}
    if best is not None:
        rows.append(best)
    kept = []
    for i, r in enumerate(rows):
        if r["sharpness"] < MIN_SHARP:
            continue
        img = enhance(r["image"]) if enhance else r["image"]
        name = f"k{i:04d}_{r['t']:07.2f}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        kept.append({"name": name, "t": round(r["t"], 3), "sharpness": round(r["sharpness"], 1)})
    return kept


def reconstruct(images: Path, work: Path, threads: int = 4) -> dict:
    import pycolmap
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        db.unlink()
    t0 = time.time()
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = threads
    reader = pycolmap.ImageReaderOptions()
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=ext, device=pycolmap.Device.cpu)
    t_feat = time.time() - t0
    pair = pycolmap.SequentialPairingOptions()
    pair.overlap = 10
    pair.num_threads = threads
    pycolmap.match_sequential(db, pairing_options=pair, device=pycolmap.Device.cpu)
    t_match = time.time() - t0 - t_feat
    sparse = work / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    recs = pycolmap.incremental_mapping(db, images, sparse, options=opts)
    t_map = time.time() - t0 - t_feat - t_match
    n_img = len(list(Path(images).glob("*.jpg")))
    models = []
    for k, r in recs.items():
        pts = r.points3D
        tracks = [len(p.track.elements) for p in pts.values()]
        models.append({"id": int(k), "registered": int(r.num_reg_images()), "points": len(pts),
                       "mean_reprojection_error_px": float(r.compute_mean_reprojection_error()),
                       "mean_track_length": float(np.mean(tracks)) if tracks else 0.0})
    models.sort(key=lambda m: -m["registered"])
    best = models[0] if models else None
    if best:
        r = recs[best["id"]]
        xyz = np.array([p.xyz for p in r.points3D.values()])
        rgb = np.array([p.color for p in r.points3D.values()])
        with open(work / "points.ply", "w") as fh:
            fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                     "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for (x, y, z), (cr, cg, cb) in zip(xyz, rgb):
                fh.write(f"{x:.4f} {y:.4f} {z:.4f} {int(cr)} {int(cg)} {int(cb)}\n")
    return {"keyframes": n_img, "models": models,
            "registered_share_largest": (best["registered"] / n_img) if best and n_img else 0.0,
            "registered_total": sum(m["registered"] for m in models),
            "timing_s": {"features": round(t_feat, 1), "matching": round(t_match, 1), "mapping": round(t_map, 1)}}


def run(video: Path, out: Path, start: float, seconds: float, enhance_name: str | None = None) -> dict:
    enhance = None
    if enhance_name:
        from ..config import PipelineConfig
        from ..enhance.branches import ConservativeBranch, FusionBranch     # CPU branches only
        cfg = PipelineConfig.load(None).enhance
        br = {"conservative": ConservativeBranch, "conservative_fusion": FusionBranch}[enhance_name](cfg)
        enhance = br.enhance_image
    kf = keyframes(video, out / "images", start, seconds, enhance=enhance)
    res = {"video": str(video), "start_s": start, "seconds": seconds, "enhancement": enhance_name or "original",
           "keyframe_rule": {"every_s": EVERY_S, "width": WIDTH, "min_sharpness": MIN_SHARP},
           "keyframes_kept": len(kf), **reconstruct(out / "images", out)}
    (out / "keyframes.json").write_text(json.dumps(kf, indent=1))
    (out / "recon.json").write_text(json.dumps(res, indent=2))
    return res
