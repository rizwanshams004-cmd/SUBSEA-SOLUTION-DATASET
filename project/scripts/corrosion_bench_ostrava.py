"""Frič's Ostrava UNet++ (EfficientNet-B3) on the corrosion benchmark images, in ITS OWN environment.

    D:/FYP/envs/ostrava310/Scripts/python.exe scripts/corrosion_bench_ostrava.py --split val --variants original conservative uvenet

Standalone (numpy, OpenCV, the authors' code; no import of our package, which needs Python >= 3.11). Reads the
benchmark manifests and writes the common .npz format (sem = corrosion mask at the original size, ms).
Preprocessing = the authors' test transform: whole frame resized to 256x256 with nearest interpolation, ToTensorV2,
model-internal normalisation, sigmoid > 0.5; the mask is resized back to the frame (nearest).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlflow.pytorch
import numpy as np
import torch

REPO = Path(r"D:\FYP\external_models\matejfric_corrosion-segmentation")
sys.path.insert(0, str(REPO))
from corrosion.augmentation import compose_transforms, post_transforms, pre_transforms  # noqa: E402

import cv2  # noqa: E402

BENCH = Path(r"D:\FYP\workspace\benchmarks\corrosion")
MODEL = Path(r"D:\FYP\external_models\_models\ostrava\pytorch-unetplusplus-efficientnet-b3-imagenet-with-augmentation")
NAME = "ostrava_unetpp_effb3"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--variants", nargs="+", default=["original", "conservative", "uvenet"])
    a = ap.parse_args()
    torch.set_num_threads(6)
    model = mlflow.pytorch.load_model(str(MODEL)).eval()
    tf = compose_transforms([pre_transforms(image_size=256), post_transforms()])
    for v in a.variants:
        out = BENCH / "predictions" / NAME / f"{a.split}_{v}"
        out.mkdir(parents=True, exist_ok=True)
        for row in json.loads((BENCH / "manifests" / f"{a.split}_{v}.json").read_text()):
            dst = out / (Path(row["name"]).stem + ".npz")
            if dst.is_file():
                continue
            bgr = cv2.imread(row["path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # the authors load with PIL .convert('RGB')
            h, w = rgb.shape[:2]
            t0 = time.time()
            x = tf(image=rgb)["image"].unsqueeze(0).float()
            with torch.no_grad():
                m = (model(x).sigmoid() > 0.5).numpy()[0, 0].astype(np.uint8)
            sem = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            np.savez_compressed(dst, sem=sem.astype(np.uint8), ms=np.float32(1000 * (time.time() - t0)))
        print(f"{NAME} {a.split}/{v} done", flush=True)
