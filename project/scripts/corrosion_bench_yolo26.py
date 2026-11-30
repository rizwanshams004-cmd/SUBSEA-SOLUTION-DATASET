"""YOLO26 LIACi corrosion models (Bulnes Jimenez et al., Zenodo 23338086, CC BY-NC 4.0) on the corrosion benchmark.

    D:/FYP/envs/yolo26_845/Scripts/python.exe scripts/corrosion_bench_yolo26.py --split val
    (YOLO_CONFIG_DIR set to a private folder; Ultralytics 8.4.5 is a hard requirement of these checkpoints)

Their headline model: YOLO26-Medium, direct transfer, single pass (out-of-fold mAP@50 0.167 in their paper).
Leakage control: their 261-image pool was split 3 x 5 (results/splits.json). An image of OUR evaluation set that is
in their pool is predicted by the repeat-0 fold model whose outer TEST fold contains it (never trained on it);
an image outside their pool (never used by them) is predicted by the repeat-0 fold-0 model.
Preprocessing = theirs: the frame is resized to 640 x 640 (PIL LANCZOS, as their dataset_yolo), predicted at
imgsz 640, conf 0.001, and the normalised boxes are scaled back to the original frame.
Standalone: writes the common .npz format (sem = filled boxes at score >= 0.25; boxes + scores).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

BENCH = Path(r"D:\FYP\workspace\benchmarks\corrosion")
CK = Path(r"D:\FYP\external_models\_models\yolo26_liaci\ckpt")
SPLITS = Path(r"D:\FYP\data\external\yolo26_liaci_code\raw\paper_code_release-v3.0\LuisBulJim-paper_code_release-9fa1997\results\splits.json")
NAME = "yolo26_liaci_m_direct_oof"


def find_weights(fold: int) -> Path:
    c = sorted(p for p in CK.rglob("best.pt") if "direct" in str(p).lower() and "_m" in str(p).lower()
               and f"r0_f{fold}" in str(p).lower().replace("\\", "/").replace("/", "_"))
    if not c:
        raise FileNotFoundError(f"no direct / medium / r0 / f{fold} checkpoint under {CK}")
    return c[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--variants", nargs="+", default=["original", "conservative", "uvenet"])
    a = ap.parse_args()
    sp = json.loads(SPLITS.read_text())["0"]
    test_fold = {n: k for k, f in enumerate(sp) for n in f["test"]}
    models = {k: YOLO(str(find_weights(k))) for k in range(5)}
    used = {}
    for v in a.variants:
        out = BENCH / "predictions" / NAME / f"{a.split}_{v}"
        out.mkdir(parents=True, exist_ok=True)
        for row in json.loads((BENCH / "manifests" / f"{a.split}_{v}.json").read_text()):
            n = row["name"]
            k = test_fold.get(n, 0)
            used[n] = {"fold": k, "in_their_pool": n in test_fold}
            dst = out / (Path(n).stem + ".npz")
            if dst.is_file():
                continue
            im = Image.open(row["path"]).convert("RGB")
            w, h = im.size
            x = np.array(im.resize((640, 640), Image.Resampling.LANCZOS))[:, :, ::-1]   # BGR for Ultralytics
            t0 = time.time()
            r = models[k].predict(x, imgsz=640, conf=0.001, verbose=False)[0]
            ms = 1000 * (time.time() - t0)
            b = r.boxes.xyxyn.cpu().numpy() * [w, h, w, h] if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
            s = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros(0)
            sem = np.zeros((h, w), np.uint8)
            for (x1, y1, x2, y2), c in zip(b.astype(int), s):
                if c >= 0.25:
                    sem[max(0, y1):y2, max(0, x1):x2] = 1
            kw = {"sem": sem, "ms": np.float32(ms)}
            if len(b):
                kw.update(boxes=b.astype(np.float32), box_scores=s.astype(np.float32))
            np.savez_compressed(dst, **kw)
        print(f"{NAME} {a.split}/{v} done", flush=True)
    (BENCH / "predictions" / NAME / f"{a.split}_fold_use.json").write_text(json.dumps(used, indent=0))
    print("images in their pool:", sum(u["in_their_pool"] for u in used.values()), "of", len(used))
