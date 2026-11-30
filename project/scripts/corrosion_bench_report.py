"""Evaluate every corrosion model on the benchmark and write the comparison tables, subsets and visuals.

    python scripts/corrosion_bench_report.py --split val      -> D:/FYP/workspace/benchmarks/corrosion/results_val.json + .md

Condition subsets (definitions fixed before any result was looked at; computed on the ORIGINAL images):
  camera_1920x1080 / camera_1280x720 / camera_640x480   LIACi image resolution = different cameras
  dark            mean HSV value in the lowest quartile of the split
  low_contrast    grey-level standard deviation in the lowest quartile (turbid / hazy water)
  green_cast      mean G - mean B > 10 (BGR, 0-255)        blue_cast  mean B - mean G > 10
  with_paint_peel / with_marine_growth   expert labels of those classes present in the image
Corrosion size is reported per expert instance (small < 32x32 px at 640, extensive > 5 % of the frame).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.benchmark import corrosion as B  # noqa: E402

MODELS = {   # name -> (task, environment of training data, credit)
    "G1_ours": ("instance seg, 10 LIACi classes", "underwater: LIACi grouped train (ours)", "this project"),
    "uwnriqa_v8nseg_pre": ("instance seg, 10 LIACi classes", "underwater: LIACi OFFICIAL train (has seen 206/239 of these val images)", "rukai2574/uw_nriqa (HF)"),
    "uwnriqa_v8nseg_scratch": ("instance seg, 10 LIACi classes", "underwater: LIACi OFFICIAL train (seen)", "rukai2574/uw_nriqa (HF)"),
    "uwnriqa_v10ndet_pre": ("box detector, 10 LIACi classes", "underwater: LIACi OFFICIAL train (seen)", "rukai2574/uw_nriqa (HF)"),
    "yolo26_liaci_m_direct_oof": ("box detector, corrosion", "underwater: LIACi corrosion pool, out-of-fold", "Bulnes Jimenez et al. 2026 (Zenodo 23338086)"),
    "ostrava_unetpp_effb3": ("semantic seg, corrosion", "IN-AIR: industrial steel, Ostrava", "Fric 2024 (matejfric/corrosion-segmentation)"),
    "vt_deeplabv3p_l2": ("semantic seg, fair/poor/severe", "IN-AIR: bridge steel, Virginia DOT", "Bianchi & Hebdon 2022 (10.7294/16628668)"),
    "vt_yolo26m_seg": ("instance seg, fair/poor/severe", "IN-AIR: bridge steel (VT data)", "TheShreyanshiDwivedi/corrosion-detection"),
    "spiderbot_v3_yolo11s": ("box detector, corrosion", "IN-AIR: Roboflow CorrosionLabNEO", "aziz-hizem/spiderbot-rust-detection"),
}
BOX_ONLY = {"uwnriqa_v10ndet_pre", "yolo26_liaci_m_direct_oof", "spiderbot_v3_yolo11s"}


def subsets(split: str) -> dict[str, set]:
    rows = []
    for n, p in B.images(split, "original"):
        img = cv2.imread(str(p))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bb, gg, _ = img.reshape(-1, 3).mean(0)
        other = B.gt(n, img.shape[:2])["other"]
        rows.append({"name": n, "res": f"{img.shape[1]}x{img.shape[0]}", "v": float(hsv[..., 2].mean()),
                     "std": float(g.std()), "gb": float(gg - bb), "other": other})
    vq = np.percentile([r["v"] for r in rows], 25)
    sq = np.percentile([r["std"] for r in rows], 25)
    out = {"all": {r["name"] for r in rows}}
    for res in sorted({r["res"] for r in rows}):
        out[f"camera_{res}"] = {r["name"] for r in rows if r["res"] == res}
    out["dark"] = {r["name"] for r in rows if r["v"] <= vq}
    out["low_contrast"] = {r["name"] for r in rows if r["std"] <= sq}
    out["green_cast"] = {r["name"] for r in rows if r["gb"] > 10}
    out["blue_cast"] = {r["name"] for r in rows if r["gb"] < -10}
    out["with_paint_peel"] = {r["name"] for r in rows if "paint_peel" in r["other"]}
    out["with_marine_growth"] = {r["name"] for r in rows if "marine_growth" in r["other"]}
    return out


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--variants", nargs="+", default=["original", "conservative", "uvenet"])
    a = ap.parse_args()
    subs = subsets(a.split)
    res = {"split": a.split, "subsets": {k: len(v) for k, v in subs.items()}, "models": {}}
    for m in MODELS:
        if not B.pred_dir(m, a.split, "original").is_dir():
            continue
        res["models"][m] = {}
        for v in a.variants:
            if not B.pred_dir(m, a.split, v).is_dir():
                continue
            full = B.evaluate(m, a.split, v)
            full.pop("per_image", None)
            entry = {"all": full}
            if v == "original":
                for k, s in subs.items():
                    if k == "all":
                        continue
                    e = B.evaluate(m, a.split, v, subset=s)
                    entry[k] = {"images": e["images"], "pixel_iou": e["pixel"]["iou"], "region_recall": e["region"]["recall"],
                                "fp_regions_per_image": e["region"]["fp_regions_per_image"],
                                "image_precision": e["image"]["precision"], "image_recall": e["image"]["recall"],
                                "box_ap50": (e.get("box") or {}).get("ap50"), "expert_instances": e["region"]["expert_instances"]}
            res["models"][m][v] = entry
            print(m, v, "done", flush=True)
    out = B.BENCH / f"results_{a.split}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    # ---- markdown tables
    L = [f"## Corrosion benchmark: LIACi grouped {a.split} ({res['subsets']['all']} images)", "",
         "### Original images (all metrics at the model's own threshold; AP from the full score range)", "",
         "| model | task | training data | pixel IoU | pixel F1 | pixel P | pixel R | instance AP50 | AP50-95 | box AP50 | region recall (≥50 %) | FP regions / image | image P / R | ms / image |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        e = d["original"]["all"]
        px = e["pixel"]
        box_only = m in BOX_ONLY
        L.append(f"| {m} | {MODELS[m][0]} | {MODELS[m][1]} | {'n/a' if box_only else fmt(px['iou'])} | "
                 f"{'n/a' if box_only else fmt(px['f1'])} | {'n/a' if box_only else fmt(px['precision'])} | "
                 f"{'n/a' if box_only else fmt(px['recall'])} | {fmt((e.get('instance') or {}).get('ap50'))} | "
                 f"{fmt((e.get('instance') or {}).get('ap50_95'))} | {fmt((e.get('box') or {}).get('ap50'))} | "
                 f"{'n/a' if box_only else fmt(e['region']['recall'])} | {'n/a' if box_only else fmt(e['region']['fp_regions_per_image'], 2)} | "
                 f"{fmt(e['image']['precision'], 2)} / {fmt(e['image']['recall'], 2)} | {fmt(e['ms_per_image'], 0)} |")
    L += ["", "### Recall by corrosion size (expert instances found ≥ 50 %)", "", "| model | small | medium | extensive |", "|---|---|---|---|"]
    for m, d in res["models"].items():
        if m in BOX_ONLY:
            continue
        r = d["original"]["all"]["region"]["recall_by_size"]
        L.append(f"| {m} | " + " | ".join(f"{fmt(r[k]['recall'], 2)} ({r[k]['found']}/{r[k]['n']})" for k in ("small", "medium", "extensive")) + " |")
    L += ["", "### Enhanced images (pixel IoU / box AP50; original → conservative → UVE-Net)", "", "| model | pixel IoU | box AP50 |", "|---|---|---|"]
    for m, d in res["models"].items():
        iou = " → ".join(fmt(d[v]["all"]["pixel"]["iou"]) if m not in BOX_ONLY else "n/a" for v in a.variants if v in d)
        bap = " → ".join(fmt((d[v]["all"].get("box") or {}).get("ap50")) for v in a.variants if v in d)
        L.append(f"| {m} | {iou} | {bap} |")
    keys = [k for k in subs if k != "all"]
    L += ["", "### Conditions (original images): pixel IoU (box AP50 for box-only detectors)", "",
          "| model | " + " | ".join(f"{k} ({len(subs[k])})" for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for m, d in res["models"].items():
        cells = []
        for k in keys:
            e = d["original"].get(k, {})
            cells.append(fmt(e.get("box_ap50") if m in BOX_ONLY else e.get("pixel_iou")))
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    (B.BENCH / f"results_{a.split}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
