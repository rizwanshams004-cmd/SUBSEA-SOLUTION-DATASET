"""The integrated SUBSEA SOLUTION inspection: one command from ROV video to report and 3D model.

    uwinspect inspect-video --video <file> --asset "Vessel A hull" --date 2026-12-01 --start 60 --seconds 30

 1. EVIDENCE   Stage A: read-only evidence copy of the video, SHA-256, frame timestamps (unchanged pipeline)
 2. KEYFRAMES  the sharpest frame in every 0.5 s window (recon/sfm.py rule), kept as JPEG evidence
 3. MODELS     every role in the model registry (platform/models.py) that has a validated model:
               defect + component masks (liaci_seg), crack masks (crack_seg), anode boxes (anode_det),
               frame grades (fouling_cls, paint_cls), leak flag (leak_cls)
               Detection runs on the ORIGINAL keyframes: the models were trained on original images, and
               the enhancement-for-detection studies decide whether that should change.
 4. ASSESS     component-aware severity, condition state, risk, recommendation (platform/assessment.py)
 5. RECORD     inspection database: media with SHA-256, findings, observations, models used + validation
 6. 3D         structure-from-motion on CONSERVATIVELY ENHANCED keyframes (it helped registration on real ROV
               footage, see docs/PLATFORM.md), then 2D findings lifted to 3D and merged into physical defects
 7. REPORT     PDF with all of the above
Everything runs on the CPU. Steps whose model is not available are skipped and listed in the report.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from ..paths import WORKSPACE
from . import db as DB
from . import models as M
from .assessment import assess_image
from .run import ModelLabel, ModelMasks, draw


def inspect_video(video: Path, asset: str, date: str, start: float = 0.0, seconds: float = 30.0,
                  reconstruct: bool = True, recon_enhance: str | None = "conservative", operator: str | None = None,
                  db_path: Path = DB.DEFAULT_DB, report: bool = True, include_inair: bool = False,
                  corrosion_ensemble: bool = False, corrosion_states: bool = False, progress=print) -> int:
    t0 = time.time()
    video = Path(video)
    from ..config import PipelineConfig
    from ..stage_a_ingest import ingest
    from ..recon import sfm
    cfg = PipelineConfig.load(None)
    tag = f"{video.parent.name}_{video.stem}_s{int(start)}_{int(seconds)}"
    ev_root = ingest(video, WORKSPACE / "inspections_video", cfg, f"insp_{tag}_{time.strftime('%Y%m%d_%H%M%S')}")
    progress(f"evidence: {ev_root}")

    con = DB.connect(db_path)
    seg = M.select("liaci_seg")
    if seg is None:
        raise RuntimeError("no validated defect segmentation model in the registry")
    iid = DB.inspection(con, DB.asset(con, asset), date, f"{video} [{start:.0f}-{start + seconds:.0f} s]",
                        str(seg.weights), "grouped", operator=operator,
                        notes=f"integrated video inspection; evidence {ev_root}")
    base = Path(db_path).parent / "inspections" / str(iid)
    kdir = base / "keyframes"
    kf = sfm.keyframes(video, kdir, start, seconds)
    progress(f"{len(kf)} keyframes")

    role_list = ["liaci_seg", "crack_seg", "anode_det", "fouling_cls", "paint_cls", "leak_cls"]
    if include_inair:                      # opt-in: models trained only on in-air data
        role_list.append("dent_det")
    roles = {r: M.select(r) for r in role_list}
    for m in roles.values():
        if m:
            DB.add_model(con, iid, m)
    seg_models = [ModelMasks(m.weights) for r, m in roles.items() if m and r in ("liaci_seg", "crack_seg", "anode_det", "dent_det")]
    cls_models = {r: ModelLabel(m.weights) for r, m in roles.items() if m and r in ("fouling_cls", "paint_cls", "leak_cls")}
    (base / "evidence").mkdir(parents=True, exist_ok=True)
    masks_by_image = {}
    from . import corrosion_ext as CX
    y26 = {}
    if corrosion_ensemble and CX.available()["yolo26"]:          # one call into the Ultralytics 8.4.5 environment
        progress("corrosion second opinion: YOLO26 LIACi (experimental)")
        y26 = CX.yolo26_boxes([kdir / k["name"] for k in kf])
        con.execute("INSERT OR REPLACE INTO model_used VALUES (?,?,?,?,?,?,?)",
                    (iid, "corrosion_yolo26", "YOLO26-M LIACi (Bulnes Jimenez et al. 2026)", str(CX.YOLO26_W),
                     "experimental: LIACi scores not leak-free (scene overlap); see CORROSION_MODELS.md",
                     "underwater LIACi corrosion", "fused with G1 by WBF; box-only findings have box-based area"))
    vt = CX.VTStates() if corrosion_states and CX.available()["vt_states"] else None
    if vt is not None:
        con.execute("INSERT OR REPLACE INTO model_used VALUES (?,?,?,?,?,?,?)",
                    (iid, "corrosion_states_vt", "DeepLabV3+ L2 (Bianchi & Hebdon 2022)", str(CX.VT_W),
                     "reproduced F1 88.2 % on its in-air test set; not validated underwater", "IN-AIR bridge steel",
                     "condition state fair/poor/severe inside detected corrosion only"))
    for k in kf:
        p = kdir / k["name"]
        img = cv2.imread(str(p))
        masks = [x for g in seg_models for x in g(img)]
        n_model = len(masks)
        if y26:
            masks = CX.fuse(masks, y26.get(str(p), {}), img.shape[:2])
        masks_by_image[p.name] = masks
        res = assess_image(p.name, masks)
        mid = DB.media(con, iid, p, "keyframe", img.shape[1], img.shape[0], k["t"] + start)
        fids = DB.add_assessment(con, iid, mid, res)
        smap = vt.state_map(img) if vt is not None and any(f.defect == "corrosion" for f in res["findings"]) else None
        for f, fid in zip(res["findings"], fids):
            src = "yolo26_box (area from box)" if f.index >= n_model else "model"
            cs = vt.dominant(smap, masks[f.index][1]) if smap is not None and f.defect == "corrosion" else None
            con.execute("UPDATE finding SET source=?, cs_estimate=? WHERE id=?", (src, cs, fid))
        if res["findings"]:
            cv2.imwrite(str(base / "evidence" / p.name), draw(img, masks, res, fids), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for role, f in cls_models.items():
            label, prob = f(img)
            DB.add_observation(con, iid, mid, roles[role].name, label, prob)
    con.commit()
    progress(f"assessed {len(kf)} keyframes, {time.time() - t0:.0f} s")

    recon = None
    if reconstruct and len(kf) >= 3:
        rdir = base / "recon"
        rimg = rdir / "images"
        rimg.mkdir(parents=True, exist_ok=True)
        enh = None
        if recon_enhance:
            from ..enhance.branches import ConservativeBranch, FusionBranch
            enh = {"conservative": ConservativeBranch, "conservative_fusion": FusionBranch}[recon_enhance](cfg.enhance)
        for k in kf:
            img = cv2.imread(str(kdir / k["name"]))
            cv2.imwrite(str(rimg / k["name"]), enh.enhance_image(img) if enh else img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        try:
            r = sfm.reconstruct(rimg, rdir)
            r.update({"video": str(video), "start_s": start, "seconds": seconds, "enhancement": recon_enhance or "original"})
            (rdir / "recon.json").write_text(json.dumps(r, indent=2))
            progress(f"3D: {r['models'][0]['registered'] if r['models'] else 0}/{len(kf)} keyframes registered")
            if r["models"]:
                import pycolmap
                from ..recon.localize import localize
                rec = pycolmap.Reconstruction(str(rdir / "sparse" / str(r["models"][0]["id"])))
                loc = localize(rec, masks_by_image, rdir / "defects3d.json")
                for d in loc["defects"]:
                    con.execute("INSERT INTO defect3d (inspection_id, defect, views, points, cx, cy, cz, consistency, "
                                "recon_dir) VALUES (?,?,?,?,?,?,?,?,?)",
                                (iid, d["class"], d["views"], d["points"], *d["centroid"], d["view_consistency"], str(rdir)))
                con.commit()
                recon = {"recon": r, "localisation": {k: v for k, v in loc.items() if k != "defects"}}
        except Exception as exc:                       # reconstruction can fail on poor footage: report it
            recon = {"error": repr(exc)}
            progress(f"3D failed: {exc!r}")
    (base / "pipeline.json").write_text(json.dumps({
        "video": str(video), "start": start, "seconds": seconds, "evidence": str(ev_root), "keyframes": len(kf),
        "models": {r: (m.name if m else None) for r, m in roles.items()}, "recon": recon,
        "seconds_total": round(time.time() - t0, 1)}, indent=2, default=str))
    (base / "inspection.json").write_text(DB.export_json(con, iid), encoding="utf-8")
    if report:
        from .report_pdf import build
        seg_eval = seg.run / "eval_val.json"
        progress(f"report: {build(iid, db_path, seg_eval if seg_eval.is_file() else None)}")
    progress(f"inspection {iid} done in {time.time() - t0:.0f} s")
    return iid
