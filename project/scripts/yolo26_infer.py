"""YOLO26 LIACi corrosion detector as a service for the platform (runs in D:/FYP/envs/yolo26_845, Ultralytics 8.4.5).

    <yolo26_845 python> scripts/yolo26_infer.py request.json response.json

request  {"weights": "<best.pt>", "images": ["<path>", ...]}
response {"<path>": {"boxes": [[x1, y1, x2, y2], ...], "scores": [...]}}   (original pixel coordinates)
Preprocessing as in the authors' study: frame resized to 640 x 640 (PIL LANCZOS), imgsz 640, conf 0.001.
Model: Bulnes Jimenez et al., Zenodo 23338086 (CC BY-NC 4.0). Ultralytics 8.4.5 is required: other versions decode
YOLO26 differently (checked: only 9 / 48 confident boxes agree under 8.4.220).
"""
import json
import sys

import numpy as np
from PIL import Image
from ultralytics import YOLO

if __name__ == "__main__":
    req = json.load(open(sys.argv[1], encoding="utf-8"))
    m = YOLO(req["weights"])
    out = {}
    for p in req["images"]:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        r = m.predict(np.array(im.resize((640, 640), Image.Resampling.LANCZOS))[:, :, ::-1], imgsz=640, conf=0.001, verbose=False)[0]
        b = (r.boxes.xyxyn.cpu().numpy() * [w, h, w, h]).tolist() if r.boxes is not None and len(r.boxes) else []
        s = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None and len(r.boxes) else []
        out[p] = {"boxes": b, "scores": s}
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
