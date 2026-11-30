"""Append the benchmark sections (3-8) to docs/CORROSION_MODELS.md from the stored result files."""
import json
from pathlib import Path

B = Path(r"D:\FYP\workspace\benchmarks\corrosion")
DOC = Path(__file__).resolve().parents[1] / "docs" / "CORROSION_MODELS.md"


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


val_md = (B / "results_val.md").read_text(encoding="utf-8").split("\n", 2)[2]
t = json.load(open(B / "results_test.json"))
unseen = json.load(open(B / "official_split_unseen_val.json"))
ov = json.load(open(B / "yolo26_scene_overlap.json"))
ens = json.load(open(B / "ensemble_val.json"))
th = json.load(open(B / "thresholds_val.json"))
u = unseen["results"]

L = ["",
     "Bulnes Jiménez YOLO26 headline: their `r1.nested_eval evaluate` on their released predictions gives YOLO26-M direct, "
     "single-pass out-of-fold mAP50 **0.1706 / 0.1571 / 0.1718** (repeats 0-2), mean **0.1665**, equal to their released "
     "summary (0.1665) and the published 0.167; with TTA 0.194. **Reproduced exactly.**", "",
     "## 3. Leakage check: have the external models seen our evaluation images? (step 4)", "",
     "| Model | Trained on | Overlap with our grouped evaluation images | Consequence |", "|---|---|---|---|",
     f"| uw_nriqa (3 LIACi models) | LIACi **official** train split | **206 / 239** val and **232 / 251** test images were training images; "
     f"all {len(unseen['unseen_images'])} unseen val images have an official-train frame within ±2 | LIACi scores measure memorisation: excluded from selection |",
     f"| YOLO26 LIACi folds | 80 % of their 261-image pool per fold, grouped in runs of at most 15 frames | each of our images is predicted by the fold "
     f"model that did not train on it, but that model trained on other frames of the same scene: "
     f"**{ov['val']['images_whose_scene_group_was_in_the_fold_models_training']} / 239** val and "
     f"**{ov['test']['images_whose_scene_group_was_in_the_fold_models_training']} / 251** test images | scene-level leakage: LIACi scores optimistic "
     "(consistent with the authors' own temporal-buffer result, 0.167 → 0.097 at B = 30 frames) |",
     "| VT DeepLabV3+, VT YOLO26m-seg, Ostrava UNet++, SpiderBot | in-air data only | none | clean; they measure in-air → underwater transfer |",
     "| G1 (ours) | our grouped train split | none (whole scene groups held out) | clean |", "",
     f"On the 33 val images uw_nriqa never trained on (9 expert instances): instance AP50 {f(u['uwnriqa_v8nseg_pre']['inst_ap50'])} (v8n-seg), "
     f"box AP50 {f(u['uwnriqa_v10ndet_pre']['box_ap50'])} (v10n-det), G1 {f(u['G1_ours']['inst_ap50'])}; the full-set 0.467 / 0.808 collapse once the "
     "images were not in training. Nine instances are too few to rank models.", "",
     "## 4. Independent underwater evaluation (steps 4 and 5)", "",
     "Data: LIACi scene-grouped **validation** split (selection) and **test** split (evaluated once). Expert corrosion polygons as ground truth. Every "
     "model at its own training resolution and preprocessing; AP from the full score range (conf 0.001), masks at score ≥ 0.25. Metrics are "
     "task-appropriate: pixel metrics only for mask-producing models, box AP for every model with boxes, region recall = expert instance ≥ 50 % "
     "covered. Code: `src/uwinspect/benchmark/corrosion.py`, `scripts/corrosion_bench_*.py`; raw results in `D:\\FYP\\workspace\\benchmarks\\corrosion\\`.", "",
     val_md, "",
     "### Grouped test split (evaluated once; thresholds chosen on validation)", "",
     "| model | box AP50 | instance AP50 | pixel IoU | region recall | FP regions / image | box F1 @ val threshold (P / R) | leakage-free? |",
     "|---|---|---|---|---|---|---|---|"]
clean = {"G1_ours": "yes", "vt_deeplabv3p_l2": "yes (in-air)", "ostrava_unetpp_effb3": "yes (in-air)", "vt_yolo26m_seg": "yes (in-air)",
         "spiderbot_v3_yolo11s": "yes (in-air)", "yolo26_liaci_m_direct_oof": "**no** (scene overlap)", "wbf_G1_yolo26m": "**no** (via YOLO26)",
         "uwnriqa_v8nseg_pre": "**no** (trained on 232/251)", "uwnriqa_v10ndet_pre": "**no** (trained on 232/251)"}
for m, v in t.items():
    bt = v.get("box_at_val_threshold") or {}
    btxt = f"{f(bt.get('f1'))} ({f(bt.get('precision'), 2)} / {f(bt.get('recall'), 2)}), thr {bt.get('thr')}" if bt else "–"
    L.append(f"| {m} | {f((v.get('box') or {}).get('ap50'))} | {f((v.get('instance') or {}).get('ap50'))} | {f(v['pixel']['iou'])} | "
             f"{f(v['region']['recall'])} | {f(v['region']['fp_regions_per_image'], 2)} | {btxt} | {clean.get(m, '?')} |")
L += ["",
      "Ensemble (WBF of G1 and YOLO26-M boxes), decided on validation with a rule fixed beforehand (box AP50 ≥ best single + 0.01, image false "
      f"positives ≤ 2 × G1): val box AP50 {f(ens['results']['wbf_G1_yolo26m']['box_ap50'])} vs {f(ens['results']['G1_ours']['box_ap50'])}, rule passed; "
      f"operating threshold {th['wbf_G1_yolo26m']['best_thr']} chosen by val box F1 (the lowest value of the grid). Because the YOLO26 validation "
      "images were themselves scene-leaked, **this does not demonstrate a leak-free improvement**; the ensemble is integrated as an experimental option only.", "",
      "Visuals: `visuals/comparison_val.jpg` (10 images chosen from the expert labels only: 4 extensive, 4 small, 2 corrosion-free) and "
      "`visuals/failures_val.jpg` (each model's image with the most missed instances), also on the dashboard page *Corrosion models (external)*.", "",
      "## 5. Findings", "",
      "1. **Published numbers were reproduced** for every model whose authors released test data: VT DeepLabV3+ (88.2 % vs 86.67 % weighted F1), "
      "VT YOLO26m-seg (mask mAP50 0.197 vs 0.195), Ostrava UNet++ B3 (exact), uw_nriqa (0.495 vs 0.493), YOLO26 LIACi (0.1665, exact). Two "
      "Ostrava ResNet runs were not reproduced (pre-release split). SpiderBot could not be checked (its test set needs a Roboflow key).",
      "2. **Headline metrics hide the corrosion class.** VT's 86.67 % is a background-weighted F1 (corrosion classes 0.24–0.65); uw_nriqa's 0.49 "
      "mAP50 averages 10 classes (corrosion alone 0.078).",
      "3. **In-air models do not transfer to underwater hulls.** On grouped validation their pixel precision is 0.05–0.11, with 2–5 false-positive "
      "regions per image (VT DeepLabV3+ 5.4, Ostrava 2.2); box AP of the in-air YOLO models ≤ 0.016. They do find more *small* corrosion "
      "(Ostrava region recall 0.39 vs G1 0.10), but at a false-positive rate an inspector could not use.",
      "4. **Every underwater external model has seen our evaluation scenes**, so none can be shown to beat G1 on LIACi without leakage. Their "
      "high LIACi scores fall sharply on images they did not train on.",
      "5. **G1 stays the validated corrosion detector, and its weakness is confirmed**: grouped val box AP50 0.091, grouped test 0.040 (region "
      "recall 0.18 → 0.05); it does not generalise well to unseen scenes. Enhancement does not fix it (conservative 0.091 → 0.048, UVE-Net neutral).", "",
      "## 6. Integration (step 6)", "",
      "| Component | Status | How to use |", "|---|---|---|",
      "| G1 corrosion masks | **default**, validated leak-free | always on (`liaci_seg` role) |",
      "| YOLO26-M LIACi second opinion, WBF with G1 at threshold 0.05 | **experimental**: improvement not demonstrable leak-free; most useful on footage outside LIACi | "
      "`uwinspect inspect-video ... --corrosion-ensemble` (env `yolo26_845` via `scripts/yolo26_infer.py`; box-only extra findings labelled \"area from box\") |",
      "| VT DeepLabV3+ condition state (fair / poor / severe) inside detected corrosion | **experimental**, in-air model, not validated underwater | "
      "`--corrosion-states`; stored per finding (`cs_estimate`) and shown in the PDF next to the platform's own severity, never replacing it |", "",
      "Both are in the model registry (`uwinspect models`), the database (`model_used`, `finding.source`, `finding.cs_estimate`), the PDF (models-used "
      "table, worklist notes) and the dashboard. Tested end to end on real ROV footage (inspection #5) and by `tests/test_corrosion_ext.py`. "
      "YOLO26 must run under Ultralytics 8.4.5: under our 8.4.220 only 9 / 48 confident boxes agree.", "",
      "## 7. Recommendation (needs your decision)", "",
      "Direct inference did not produce a better *validated* underwater corrosion detector. The evidence points to data, not architecture: LIACi has "
      "218 training corrosion instances in a training split of 31 scene groups. Options, none started:",
      "* **Fine-tune** an external underwater checkpoint (YOLO26-M LIACi, or uw_nriqa v8n-seg) on our grouped *train* split only, then compare on "
      "grouped val / test. Because we control the split, this removes their leakage. About 1 GPU-hour per model. **Needs your approval.**",
      "* Use the in-air segmenters only as a high-recall *candidate generator* for human review of small corrosion (no training).",
      "* Label corrosion on your own ROV footage: the only route to a test set outside LIACi.", "",
      "## 8. Credits", "",
      "Bianchi E., Hebdon M. (2022), corrosion condition-state dataset and trained DeepLabV3+ models, Virginia Tech, 10.7294/16624663 and "
      "10.7294/16628668 (CC0), code beric7/corrosion_cs_classification (Apache-2.0) · Frič M. (2024), Corrosion in Industrial Complexes in "
      "Ostrava, Zenodo 11235637, models matejfric/corrosion-segmentation (DagsHub) · Bulnes Jiménez L. et al. (2026), Underwater Corrosion "
      "Detection with YOLO26, code Zenodo 23337632 (MIT), weights Zenodo 23338086 (CC BY-NC 4.0) · rukai2574, uw_nriqa segmentation benchmark "
      "weights (Apache-2.0) · TheShreyanshiDwivedi/corrosion-detection (YOLO26m-seg) · aziz-hizem/spiderbot-rust-detection (MIT) · Nash W., "
      "SpotRust (MIT) · Waszak M. et al., LIACi dataset (SINTEF, CC BY-NC-SA) · Ultralytics (AGPL-3.0)."]
s = DOC.read_text(encoding="utf-8")
s = s.replace("| Medium direct OOF mAP50 0.167 | *see §2b* | |", "| Medium direct OOF mAP50 0.167 | **0.1665** (exact) | see below |")
if "## 3. Leakage check" not in s:
    s += "\n".join(L) + "\n"
DOC.write_text(s, encoding="utf-8")
print("lines appended:", len(L))
