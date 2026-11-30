"""Run every corrosion model in the main environment on the benchmark images and store predictions.

    python scripts/corrosion_bench_predict.py --split val --variants original conservative uvenet [--models ...]

Main-environment models (Ultralytics, PyTorch): our G1; uw_nriqa LIACi YOLOs; TheShreyanshiDwivedi YOLO26m-seg
(VT states); SpiderBot YOLO11s (rust boxes); YOLO26 LIACi corrosion folds (Bulnes Jimenez et al.);
Bianchi & Hebdon DeepLabV3+ (VT states). The Ostrava UNet++ runs in its own Python 3.10 environment
(scripts/corrosion_bench_ostrava.py) and writes the same format.
Settings: each Ultralytics model at its own training image size, conf 0.001 for AP curves, binary mask = instances
with score >= 0.25 (Ultralytics' default deployment threshold). No model is tuned on these images.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.benchmark import corrosion as B  # noqa: E402
from uwinspect.paths import RUNS  # noqa: E402

EXT = Path(r"D:\FYP\external_models")
SHOW_CONF = 0.25
UW = EXT / "_models/uw_nriqa/uw_nriqa/segmentation_benchmark/assets/weights"
SR = EXT / "TheShreyanshiDwivedi_corrosion-detection/runs/segment"
ULTRA = {   # name -> (weights, class names counted as corrosion, environment of training data)
    "G1_ours": (RUNS / "phase0/G1_baseline/weights/best.pt", {"corrosion"}, "underwater LIACi (grouped train)"),
    "uwnriqa_v8nseg_pre": (UW / "pretrained/liaci_yolov8n_seg_best.pt", {"corrosion"}, "underwater LIACi (official train)"),
    "uwnriqa_v8nseg_scratch": (UW / "from_scratch/liaci_yolov8n_seg_best.pt", {"corrosion"}, "underwater LIACi (official train)"),
    "uwnriqa_v10ndet_pre": (UW / "pretrained/liaci_yolov10n_det_best.pt", {"corrosion"}, "underwater LIACi (official train)"),
    "vt_yolo26m_seg": (SR / "runs/segment/retrained/corrosion_yolo26m_proper/weights/best.pt", {"Fair", "Poor", "Severe"}, "in-air bridge steel (VT)"),
    "spiderbot_v3_yolo11s": (EXT / "aziz-hizem_spiderbot-rust-detection/models/v3_yolo11s.pt", None, "in-air (Roboflow CorrosionLabNEO)"),
}
STATE = {"Fair": 1, "Poor": 2, "Severe": 3}


def run_ultra(name, split, variants):
    from ultralytics import YOLO
    w, keep, _ = ULTRA[name]
    m = YOLO(str(w))
    imgsz = int((m.overrides or {}).get("imgsz") or 640)
    names = m.names
    keep = keep or set(names.values())          # single-class rust detector: every class is corrosion
    for v in variants:
        for n, p in B.images(split, v):
            if (B.pred_dir(name, split, v) / (Path(n).stem + ".npz")).is_file():
                continue
            img = cv2.imread(str(p))
            h, wd = img.shape[:2]
            t0 = time.time()
            r = m.predict(img, conf=0.001, imgsz=imgsz, retina_masks=True, verbose=False, max_det=300)[0]
            ms = 1000 * (time.time() - t0)
            sem = np.zeros((h, wd), np.uint8)
            inst, sc, boxes, bsc = [], [], [], []
            cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
            conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
            masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
            for k, (c, s) in enumerate(zip(cls, conf)):
                if names[int(c)] not in keep:
                    continue
                boxes.append(xyxy[k]); bsc.append(float(s))
                if masks is not None:
                    mk = masks[k]
                    if mk.shape != (h, wd):
                        mk = cv2.resize(mk.astype(np.uint8), (wd, h), interpolation=cv2.INTER_NEAREST) > 0
                    inst.append(mk); sc.append(float(s))
                    if s >= SHOW_CONF:
                        sem[mk] = np.maximum(sem[mk], STATE.get(names[int(c)], 1))
                elif s >= SHOW_CONF:                    # box-only detector: filled boxes (pixel metrics not reported)
                    x1, y1, x2, y2 = xyxy[k].astype(int)
                    sem[max(0, y1):y2, max(0, x1):x2] = 1
            B.save(name, split, v, n, sem, ms, inst if masks is not None else None, sc if masks is not None else None,
                   boxes, bsc)
        print(f"{name} {split}/{v} done", flush=True)


def run_vt_deeplab(split, variants, ckpt="l2_loss/weights_35.pt"):
    """Bianchi & Hebdon DeepLabV3+ (their published L2 model). Their preprocessing (square centre crop -> 512) would
    discard the sides of a 16:9 frame, so the frame is covered by two overlapping squares (left- and right-aligned),
    each processed exactly as theirs (resize to 512, BGR uint8, no normalisation), argmax over 4 states."""
    code = EXT / "beric7_corrosion_cs_classification/Training - Testing"
    sys.path.insert(0, str(code))
    shim = types.ModuleType("torchvision.models.utils")
    shim.load_state_dict_from_url = torch.hub.load_state_dict_from_url
    sys.modules["torchvision.models.utils"] = shim
    model = torch.load(str(EXT / "_official/vt_corrosion_model/Corrosion Condition State Classification - Trained Model" / ckpt),
                       map_location="cuda", weights_only=False).eval()
    name = "vt_deeplabv3p_l2"
    for v in variants:
        for n, p in B.images(split, v):
            if (B.pred_dir(name, split, v) / (Path(n).stem + ".npz")).is_file():
                continue
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            s = min(h, w)
            t0 = time.time()
            prob = np.zeros((4, h, w), np.float32)
            cnt = np.zeros((h, w), np.float32)
            for x0 in sorted({0, w - s}):
                for y0 in sorted({0, h - s}):
                    crop = cv2.resize(img[y0:y0 + s, x0:x0 + s], (512, 512))
                    x = torch.from_numpy(crop.transpose(2, 0, 1)[None]).float().cuda()
                    with torch.no_grad():
                        out = torch.softmax(model(x), 1)[0].cpu().numpy()
                    out = np.stack([cv2.resize(o, (s, s)) for o in out])
                    prob[:, y0:y0 + s, x0:x0 + s] += out
                    cnt[y0:y0 + s, x0:x0 + s] += 1
            sem = (prob / np.maximum(cnt, 1)).argmax(0).astype(np.uint8)
            B.save(name, split, v, n, sem, 1000 * (time.time() - t0))
        print(f"{name} {split}/{v} done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--variants", nargs="+", default=["original", "conservative", "uvenet"])
    ap.add_argument("--models", nargs="+", default=list(ULTRA) + ["vt_deeplabv3p_l2"])
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.92)
    for v in a.variants:
        B.write_manifest(a.split, v)
    for mname in a.models:
        if mname in ULTRA:
            run_ultra(mname, a.split, a.variants)
        elif mname == "vt_deeplabv3p_l2":
            run_vt_deeplab(a.split, a.variants)
    (B.BENCH / "models.json").write_text(json.dumps({k: {"weights": str(v[0]), "environment": v[2]} for k, v in ULTRA.items()}, indent=1))
