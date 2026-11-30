"""Quick demo: our YOLO model (G1) detecting corrosion on real underwater LIACi images it never trained on.

    python scripts/demo_g1_corrosion.py            (desktop GPU if free, else CPU)
    python scripts/demo_g1_corrosion.py --cpu      (force CPU, e.g. while training uses the GPU)
Writes D:/FYP/workspace/demo/g1_corrosion_demo.jpg: left = original image with expert corrosion outline (green),
right = G1's predicted corrosion masks (red) with confidence. Images = grouped validation/test scenes (unseen).
"""
import os
import sys
import time
from pathlib import Path

if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import cv2  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.benchmark import corrosion as B  # noqa: E402
from uwinspect.paths import RUNS, WORKSPACE  # noqa: E402
from ultralytics import YOLO  # noqa: E402

N, CONF = 6, 0.25
DEV = 0 if torch.cuda.is_available() else "cpu"
print("device:", torch.cuda.get_device_name(0) if DEV == 0 else "CPU", flush=True)
T0 = time.time()
m = YOLO(str(RUNS / "phase0/G1_baseline/weights/best.pt"))
corr = [k for k, v in m.names.items() if v == "corrosion"][0]
cands = []
for split in ("val", "test"):
    for n, p in B.images(split):
        img = cv2.imread(str(p))
        g = B.gt(n, img.shape[:2])
        if not g["inst"]:
            continue
        r = m.predict(img, conf=CONF, imgsz=640, retina_masks=True, verbose=False, device=DEV)[0].cpu()
        if r.masks is None:
            continue
        keep = [i for i, c in enumerate(r.boxes.cls.numpy().astype(int)) if c == corr]
        if not keep:
            continue
        pm = np.any(r.masks.data.numpy()[keep] > 0.5, axis=0)
        if pm.shape != img.shape[:2]:
            pm = cv2.resize(pm.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        iou = (pm & g["union"]).sum() / max(1, (pm | g["union"]).sum())
        cands.append((iou, n, img, g["union"], pm, r.boxes.xyxy.numpy()[keep], r.boxes.conf.numpy()[keep]))
cands.sort(key=lambda c: -c[0])
rows = []
W = 640
for iou, n, img, gu, pm, boxes, sc in cands[:N]:
    s = W / img.shape[1]
    a = cv2.resize(img, None, fx=s, fy=s)
    gu = cv2.resize(gu.astype(np.uint8), a.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    pm = cv2.resize(pm.astype(np.uint8), a.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    left = a.copy()
    cs, _ = cv2.findContours(gu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left, cs, -1, (0, 255, 0), 2)
    right = a.copy()
    ov = right.copy()
    ov[pm] = (0, 0, 255)
    right = cv2.addWeighted(ov, 0.45, right, 0.55, 0)
    for (x1, y1, x2, y2), c in zip(boxes * s, sc):
        cv2.rectangle(right, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(right, f"corrosion {c:.2f}", (int(x1), max(14, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2)
    for im, t in ((left, "Original + expert corrosion (green)"), (right, f"G1 YOLO prediction (red)  IoU {iou:.2f}")):
        cv2.rectangle(im, (0, 0), (W, 24), (0, 0, 0), -1)
        cv2.putText(im, t, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    rows.append(np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right]))
out = WORKSPACE / "demo"
out.mkdir(parents=True, exist_ok=True)
sheet = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows])
cv2.imwrite(str(out / "g1_corrosion_demo.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
for i, r in enumerate(rows):
    cv2.imwrite(str(out / f"g1_corrosion_demo_{i + 1}.jpg"), r, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(len(cands), "images with G1 corrosion detections; top", len(rows), "written to", out,
      f"({time.time() - T0:.0f} s)")
for c in cands[:N]:
    print(c[1], round(float(c[0]), 3))
