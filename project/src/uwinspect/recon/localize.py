"""Defect localisation on the 3D model (digital-twin groundwork).

For every registered keyframe of a reconstruction, a detector (or expert masks) gives 2D findings. A finding
is lifted to 3D as the set of reconstructed points whose 2D observation in that keyframe lies inside its mask.
Findings of the SAME class from different keyframes are merged into one physical defect when their 3D point
sets overlap (shared points >= MIN_SHARED, or Jaccard >= MIN_JACCARD), by union-find.

Output per physical defect: class, number of keyframes it was seen in, 3D points, centroid, robust extent
(10th-90th percentile box) and VIEW CONSISTENCY = median distance of the per-view centroids from the merged
centroid, divided by the scene size (median camera-to-point distance). Small = the same defect lands at the
same place from different views. Units are relative (no metric scale).

This answers "how many distinct defects are there?" (the 2D report counts one defect once per image) and
gives each defect a 3D location for the twin viewer. It is an internal-consistency measure only: there is no
ground truth of defect positions for this footage.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MIN_SHARED = 3
MIN_JACCARD = 0.10
DEFECT_CLASSES = ("corrosion", "paint_peel", "marine_growth", "defect", "crack")


def lift(rec, masks_by_image: dict[str, list[tuple[str, np.ndarray, float]]]) -> list[dict]:
    """2D findings -> sets of 3D point ids."""
    out = []
    for im in rec.images.values():
        if not im.has_pose or im.name not in masks_by_image:
            continue
        obs = [(p.xy, p.point3D_id) for p in im.points2D if p.has_point3D()]
        if not obs:
            continue
        xy = np.array([o[0] for o in obs])
        ids = np.array([o[1] for o in obs])
        for k, (cls, m, conf) in enumerate(masks_by_image[im.name]):
            if cls not in DEFECT_CLASSES:
                continue
            h, w = m.shape
            x = np.clip(xy[:, 0].round().astype(int), 0, w - 1)
            y = np.clip(xy[:, 1].round().astype(int), 0, h - 1)
            inside = ids[m[y, x]]
            out.append({"image": im.name, "k": k, "cls": cls, "conf": conf, "points": set(int(i) for i in inside)})
    return out


def merge(findings: list[dict]) -> list[list[int]]:
    par = list(range(len(findings)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i in range(len(findings)):
        for j in range(i + 1, len(findings)):
            a, b = findings[i], findings[j]
            if a["cls"] != b["cls"] or a["image"] == b["image"] or not a["points"] or not b["points"]:
                continue
            sh = len(a["points"] & b["points"])
            if sh >= MIN_SHARED or sh / len(a["points"] | b["points"]) >= MIN_JACCARD:
                par[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(findings)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def localize(rec, masks_by_image, out: Path | None = None) -> dict:
    fs = lift(rec, masks_by_image)
    xyz = {i: p.xyz for i, p in rec.points3D.items()}
    cams = np.array([im.projection_center() for im in rec.images.values() if im.has_pose])
    allp = np.array(list(xyz.values()))
    scale = float(np.median(np.linalg.norm(allp[:, None, :] - cams[None, ::max(1, len(cams) // 20), :], axis=2))) \
        if len(allp) and len(cams) else 1.0
    defects = []
    for g in merge(fs):
        pts = set().union(*(fs[i]["points"] for i in g))
        if not pts:
            continue
        P = np.array([xyz[i] for i in pts if i in xyz])
        c = P.mean(0)
        per_view = [np.array([xyz[i] for i in fs[k]["points"] if i in xyz]).mean(0) for k in g if fs[k]["points"]]
        spread = float(np.median([np.linalg.norm(v - c) for v in per_view])) / scale if len(per_view) > 1 else None
        defects.append({"class": fs[g[0]]["cls"], "views": len({fs[k]["image"] for k in g}), "findings_2d": len(g),
                        "points": len(P), "centroid": c.round(4).tolist(),
                        "extent": [np.percentile(P, 10, 0).round(4).tolist(), np.percentile(P, 90, 0).round(4).tolist()],
                        "view_consistency": spread, "max_confidence": max(fs[k]["conf"] for k in g),
                        "members": [[fs[k]["image"], fs[k]["k"]] for k in g], "point_ids": sorted(pts)})
    defects.sort(key=lambda d: (-d["views"], -d["points"]))
    multi = [d for d in defects if d["views"] > 1]
    res = {"findings_2d": len(fs), "findings_2d_with_3d_points": sum(1 for f in fs if f["points"]),
           "physical_defects": len(defects), "seen_in_several_views": len(multi),
           "median_view_consistency": float(np.median([d["view_consistency"] for d in multi])) if multi else None,
           "scene_scale": scale, "rule": {"min_shared_points": MIN_SHARED, "min_jaccard": MIN_JACCARD},
           "per_class": {c: sum(d["class"] == c for d in defects) for c in DEFECT_CLASSES}, "defects": defects}
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def run(recon_dir: Path, weights: Path, conf: float = 0.25) -> dict:
    """Detect on every registered keyframe (CPU) and localise. Writes <recon>/defects3d.json."""
    import cv2
    import pycolmap
    from ..platform.run import ModelMasks
    r = json.loads((recon_dir / "recon.json").read_text())
    rec = pycolmap.Reconstruction(str(recon_dir / "sparse" / str(r["models"][0]["id"])))
    get = ModelMasks(weights, conf=conf, threads=4)
    masks = {}
    for im in rec.images.values():
        img = cv2.imread(str(recon_dir / "images" / im.name))
        masks[im.name] = get(img)
    res = localize(rec, masks, recon_dir / "defects3d.json")
    res["model"] = str(weights)
    (recon_dir / "defects3d.json").write_text(json.dumps(res, indent=1))
    return res
