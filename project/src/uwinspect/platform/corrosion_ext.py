"""Integrated external corrosion models (docs/CORROSION_MODELS.md). Both are OPT-IN and EXPERIMENTAL.

YOLO26 second opinion (Bulnes Jimenez et al. 2026, Zenodo 23338086, CC BY-NC 4.0)
    Underwater LIACi corrosion detector (boxes). Runs in its own environment (Ultralytics 8.4.5) through
    scripts/yolo26_infer.py. Its boxes are fused with G1's corrosion detections by weighted box fusion; a fused box
    that does not overlap any G1 corrosion mask becomes an extra finding whose area comes from the BOX (an upper
    bound). Why experimental: on LIACi it could not be evaluated leak-free (its training folds contain frames of
    221 / 239 of our validation and 248 / 251 of our test scene groups), so its higher LIACi scores do not prove
    better generalisation. On footage outside LIACi this concern does not apply, but there are no labels to measure it.
Condition-state estimate (Bianchi & Hebdon 2022, 10.7294/16628668, CC0)
    DeepLabV3+ trained IN AIR on bridge steel with AASHTO/BIRM condition states (fair / poor / severe). Applied only
    INSIDE corrosion masks already found by the platform, it gives the dominant state of those pixels. Not validated
    underwater (no underwater condition-state labels exist).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

EXT = Path(r"D:\FYP\external_models")
YOLO26_ENV = Path(r"D:\FYP\envs\yolo26_845\Scripts\python.exe")
YOLO26_W = EXT / "_models/yolo26_liaci/ckpt/revision_nested_cv/out/runs/direct_r0_f0_m/weights/best.pt"
VT_W = EXT / "_official/vt_corrosion_model/Corrosion Condition State Classification - Trained Model/l2_loss/weights_35.pt"
VT_CODE = EXT / "beric7_corrosion_cs_classification/Training - Testing"
WBF_THR = 0.05        # chosen on the grouped VALIDATION split (box F1), docs/CORROSION_MODELS.md
STATES = {1: "fair", 2: "poor", 3: "severe"}


def available() -> dict:
    return {"yolo26": YOLO26_ENV.is_file() and YOLO26_W.is_file(), "vt_states": VT_W.is_file() and VT_CODE.is_dir()}


def yolo26_boxes(paths: list[Path]) -> dict[str, dict]:
    script = Path(__file__).resolve().parents[3] / "scripts" / "yolo26_infer.py"
    with tempfile.TemporaryDirectory(dir=r"D:\FYP\.cache") as td:
        req, resp = Path(td) / "req.json", Path(td) / "resp.json"
        req.write_text(json.dumps({"weights": str(YOLO26_W), "images": [str(p) for p in paths]}), encoding="utf-8")
        env = {**__import__("os").environ, "YOLO_CONFIG_DIR": r"D:\FYP\envs\yolo26_845\ultra_cfg"}
        subprocess.run([str(YOLO26_ENV), str(script), str(req), str(resp)], check=True, capture_output=True, env=env, timeout=3600)
        return json.loads(resp.read_text(encoding="utf-8"))


def fuse(masks: list[tuple[str, np.ndarray, float]], y26: dict, shape) -> list[tuple[str, np.ndarray, float]]:
    """G1 masks + YOLO26 boxes -> G1 masks unchanged, plus fused corrosion boxes that G1 did not cover."""
    from ensemble_boxes import weighted_boxes_fusion
    h, w = shape
    g1 = [(m, s) for c, m, s in masks if c == "corrosion"]
    gb = []
    for m, s in g1:
        ys, xs = np.nonzero(m)
        gb.append([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h])
    yb = (np.asarray(y26.get("boxes", []), float).reshape(-1, 4) / [w, h, w, h]).clip(0, 1).tolist()
    if not gb and not yb:
        return masks
    fb, fs, _ = weighted_boxes_fusion([gb, yb], [[s for _, s in g1], y26.get("scores", [])], [[0] * len(gb), [0] * len(yb)],
                                      iou_thr=0.5, skip_box_thr=0.001)
    union = np.any([m for m, _ in g1], axis=0) if g1 else np.zeros((h, w), bool)
    extra = []
    for (x1, y1, x2, y2), s in zip(np.asarray(fb) * [w, h, w, h], fs):
        if s < WBF_THR:
            continue
        box = np.zeros((h, w), bool)
        box[int(y1):int(y2), int(x1):int(x2)] = True
        covered = float(union[box].mean()) if box.any() else 1.0
        if covered > 0.3:                                    # already covered by a G1 corrosion mask
            continue
        extra.append(("corrosion", box, float(s)))
    return masks + extra


class VTStates:
    def __init__(self, device: str | None = None):
        import torch
        sys.path.insert(0, str(VT_CODE))
        shim = types.ModuleType("torchvision.models.utils")
        shim.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules["torchvision.models.utils"] = shim
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(str(VT_W), map_location=self.dev, weights_only=False).eval()

    def state_map(self, img: np.ndarray) -> np.ndarray:
        """0..3 per pixel; two overlapping squares cover a wide frame, each processed as in the authors' code."""
        h, w = img.shape[:2]
        s = min(h, w)
        prob = np.zeros((4, h, w), np.float32)
        cnt = np.zeros((h, w), np.float32)
        for x0 in sorted({0, w - s}):
            for y0 in sorted({0, h - s}):
                crop = cv2.resize(img[y0:y0 + s, x0:x0 + s], (512, 512))
                x = self.torch.from_numpy(crop.transpose(2, 0, 1)[None]).float().to(self.dev)
                with self.torch.no_grad():
                    out = self.torch.softmax(self.model(x), 1)[0].cpu().numpy()
                prob[:, y0:y0 + s, x0:x0 + s] += np.stack([cv2.resize(o, (s, s)) for o in out])
                cnt[y0:y0 + s, x0:x0 + s] += 1
        return (prob / np.maximum(cnt, 1)).argmax(0).astype(np.uint8)

    def dominant(self, smap: np.ndarray, mask: np.ndarray) -> str | None:
        v = smap[mask]
        v = v[v > 0]
        return STATES[int(np.bincount(v, minlength=4)[1:].argmax()) + 1] if len(v) >= 20 else None
